#!/usr/bin/env python3
"""
For one outer test group (A-E): train ONE model on the other four groups with selected hyperparameters and epoch count, 
then run it once on the held-out group and export, for every patch of every test case:

    a_i = case_weight[stain] * slice_weight[slice] * patch_weight[patch]
    h_i = patch_projector(embedding)          (the patch's projection)
    E_i = a_i * (W1 - W0)^T h_i               (push toward high-grade if > 0)

Because every pooling level in models.py is a plain attention-weighted sum and
the classifier is linear (dropout is off in eval), the logit difference splits exactly:

    logit_high - logit_benign = sum_i E_i + (b1 - b0)

The script checks this identity for every case and stops if it fails.

Reuses nested_cv.py (same folder) for data loading, class weights and the
refit loop, so nothing about training differs from the base code.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

import nested_cv as ncv
from nested_cv import GROUP_NAMES

# Selected hyperparameters per outer fold
HPARAMS = {
    "A": dict(learning_rate=1.119e-3, weight_decay=1.080e-4, classifier_dropout=0.0111,
              projector_dropout=0.0317, entropy_lambda=0.0, epochs=8),
    "B": dict(learning_rate=4.871e-4, weight_decay=0.0, classifier_dropout=0.0735,
              projector_dropout=0.1951, entropy_lambda=0.0, epochs=11),
    "C": dict(learning_rate=7.107e-4, weight_decay=0.2266, classifier_dropout=0.3481,
              projector_dropout=0.1780, entropy_lambda=0.0423, epochs=12),
    "D": dict(learning_rate=4.871e-4, weight_decay=0.0, classifier_dropout=0.0735,
              projector_dropout=0.1951, entropy_lambda=0.0, epochs=5),
    "E": dict(learning_rate=1.303e-4, weight_decay=7.089e-3, classifier_dropout=0.4524,
              projector_dropout=0.1215, entropy_lambda=0.0436, epochs=8),
}


@torch.inference_mode()
def analyze_case(model, case, device):
    """Return (rows, logit_diff, reconstructed_logit_diff) for one case."""
    model.eval()
    logits, info = model(case["stain_slices"], return_attn_weights=True)
    linear = model.classifier[1]  # classifier = Sequential(Dropout, Linear)
    d_w = (linear.weight[1] - linear.weight[0]).to(device)
    d_b = float((linear.bias[1] - linear.bias[0]).item())

    case_w = info["case_weights"]
    order = info["stain_order"]
    rows, total = [], d_b
    for s_idx, stain in enumerate(order):
        s_info = info["stain_weights"][stain]
        slice_w = s_info["slice_weights"]  # (L,)
        for l_idx, patch_w in enumerate(s_info["patch_weights"]):  # each (P,)
            x = case["stain_slices"][stain][l_idx].to(device)
            h = model.patch_projector(x)                        # (P, D), eval
            a = case_w[s_idx] * slice_w[l_idx] * patch_w        # (P,)
            e = a * (h @ d_w)                                   # (P,)
            total += float(e.sum().item())
            paths = case["stain_paths"][stain][l_idx]
            a_cpu, e_cpu = a.cpu().numpy(), e.cpu().numpy()
            pw_cpu = patch_w.cpu().numpy()
            for p_idx in range(len(paths)):
                rows.append({
                    "case_id": int(case["case_id"]),
                    "true_label": int(case["label"].item()),
                    "stain": stain,
                    "slice_idx": l_idx,
                    "patch_idx": p_idx,
                    "patch_path": paths[p_idx],
                    "stain_weight": float(case_w[s_idx].item()),
                    "slice_weight": float(slice_w[l_idx].item()),
                    "patch_weight": float(pw_cpu[p_idx]),
                    "attention": float(a_cpu[p_idx]),
                    "E": float(e_cpu[p_idx]),
                })
    logit_diff = float((logits[1] - logits[0]).item())
    return rows, logit_diff, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer_fold", required=True, choices=list(GROUP_NAMES))
    ap.add_argument("--groups_npz", required=True)
    ap.add_argument("--embeddings_dir", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--patches_dir", required=True)
    ap.add_argument("--output_dir", default="stain_runs")
    ap.add_argument("--per_slice_cap", type=int, default=500)
    ap.add_argument("--max_slices_per_stain", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch, 50 patches per slice: only to catch path/shape bugs")
    args = ap.parse_args()

    outer = args.outer_fold
    outer_index = GROUP_NAMES.index(outer)
    hp = dict(HPARAMS[outer])
    epochs = 1 if args.smoke else hp.pop("epochs")
    hp.pop("epochs", None)
    per_slice_cap = 50 if args.smoke else args.per_slice_cap
    out_dir = os.path.join(args.output_dir + ("_smoke" if args.smoke else ""), f"outer_{outer}")
    os.makedirs(out_dir, exist_ok=True)

    ncv.set_seed(args.seed)
    device = torch.device(ncv.get_device())
    groups = ncv.load_groups(args.groups_npz)
    patches, slice_to_class = ncv.prepare_case_index(args.labels_csv, args.patches_dir)
    pooled_dim = ncv.infer_pooled_dim(args.embeddings_dir)
    print(f"Outer {outer}: epochs={epochs} hparams={hp} pooled_dim={pooled_dim} device={device}")

    test_cases = sorted(groups[outer])
    train_cases = sorted(c for g, cs in groups.items() if g != outer for c in cs)
    assert not set(train_cases) & set(test_cases)

    train_ds, train_labels = ncv.make_dataset(train_cases, patches, slice_to_class, args.embeddings_dir,
                                              per_slice_cap, args.max_slices_per_stain, shuffle_patches=True)
    weights = ncv.class_weights_from_labels(train_labels.values())
    train_loader = ncv.make_loader(train_ds, True, args.seed + outer_index, args.num_workers,
                                   device.type == "cuda")

    # Constant learning rate
    lr_schedule = [float(hp["learning_rate"])] * epochs
    model, _upd, train_epoch_losses, _lrs, _snaps = ncv.refit_model(
        hp, epochs, lr_schedule, train_loader, weights, device, pooled_dim,
        seed=args.seed + outer_index)

    # The held-out group enters only now
    test_ds, _ = ncv.make_dataset(test_cases, patches, slice_to_class, args.embeddings_dir,
                                  per_slice_cap, args.max_slices_per_stain, shuffle_patches=False)
    test_loader = ncv.make_loader(test_ds, False, args.seed, args.num_workers, device.type == "cuda")
    preds = ncv.evaluate_once(model, test_loader, device)
    preds.insert(0, "outer_fold", outer)
    preds.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    all_rows, worst = [], 0.0
    for i in range(len(test_ds)):
        rows, logit_diff, rebuilt = analyze_case(model, test_ds[i], device)
        gap = abs(logit_diff - rebuilt)
        worst = max(worst, gap)
        if gap > 1e-3:
            raise RuntimeError(f"Case {rows[0]['case_id']}: sum(E_i)+(b1-b0)={rebuilt:.6f} "
                               f"but logit diff={logit_diff:.6f}")
        all_rows.extend(rows)
    frame = pd.DataFrame(all_rows)
    frame.insert(0, "outer_fold", outer)
    frame.to_csv(os.path.join(out_dir, "patch_attention.csv.gz"), index=False)

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump({"outer_fold": outer, "hparams": hp, "epochs": epochs,
                   "train_epoch_losses": train_epoch_losses, "max_identity_gap": worst,
                   "accuracy": float(preds["correct"].mean()), "n_test_cases": len(preds),
                   "n_patch_rows": len(frame)}, f, indent=2)
    print(f"Done {outer}: accuracy={preds['correct'].mean():.3f} on {len(preds)} cases; "
          f"max identity gap={worst:.2e}; {len(frame)} patch rows saved to {out_dir}")


if __name__ == "__main__":
    main()
