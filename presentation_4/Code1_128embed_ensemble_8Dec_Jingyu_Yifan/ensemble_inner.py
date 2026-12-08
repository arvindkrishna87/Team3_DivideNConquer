"""Retrain the four inner models for the selected epoch and average their probabilities.

The search did not keep those four models. refit.pth is the model trained on all
four non-test groups, so it is not an ensemble member. This script replays the
winning trial's initialization, loader seeds, lockstep order, and recorded
learning-rate schedule, then stops at selected_epochs.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MultipleLocator

from nested_cv import (
    GROUP_NAMES,
    LockstepTrainer,
    _json_ready,
    _plot_lines,
    attach_loaders,
    build_model,
    class_weights_from_labels,
    classification_metrics,
    configuration_text,
    evaluate_once,
    infer_pooled_dim,
    inner_split_specs,
    load_groups,
    make_dataset,
    make_loader,
    metrics_table,
    prepare_case_index,
)
from plot_deviation import plot_fold
from utils import get_device, set_seed


def average_predictions(frames):
    ids = [tuple(int(case) for case in df["case_id"].tolist()) for df in frames]
    if any(ids[0] != other for other in ids[1:]):
        raise RuntimeError("The four models did not score the same held-out cases.")
    out = frames[0][["case_id", "true_label"]].copy()
    prob_b = sum(df["prob_benign"].to_numpy(dtype=float) for df in frames) / len(frames)
    prob_h = sum(df["prob_high_grade"].to_numpy(dtype=float) for df in frames) / len(frames)
    out["prob_benign"] = prob_b
    out["prob_high_grade"] = prob_h
    # Ties take benign, matching torch.argmax on [prob_benign, prob_high_grade].
    out["predicted_label"] = (prob_h > prob_b).astype(int)
    out["correct"] = out["predicted_label"].to_numpy() == out["true_label"].to_numpy()
    return out


def _member_path(ensemble_dir, member):
    return os.path.join(ensemble_dir, f"member_{member}.pth")


def _resume_ready(ensemble_dir):
    needed = [
        "training_history.csv",
        "training_curves.npz",
        "metadata.json",
    ]
    needed.extend(f"member_{member}.pth" for member in range(4))
    return all(os.path.isfile(os.path.join(ensemble_dir, name)) for name in needed)


def _read_fold_meta(outer_dir):
    meta_path = os.path.join(outer_dir, "best_params.json")
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    hparams = {key: float(value) for key, value in meta["hparams"].items()}
    selected = int(meta["selected_epochs"])
    embed_dim = int(meta["embed_dim"])
    schedule = [float(value) for value in meta["refit_lr_schedule"]]
    if selected < 1 or len(schedule) != selected:
        raise RuntimeError(
            f"{meta_path}: schedule length {len(schedule)} does not match {selected} epochs."
        )
    if not np.isclose(schedule[0], hparams["learning_rate"], rtol=1e-9, atol=0.0):
        raise RuntimeError(
            f"{meta_path}: schedule starts at {schedule[0]:.6g}, "
            f"not the selected learning rate {hparams['learning_rate']:.6g}."
        )
    return meta, hparams, selected, embed_dim, schedule


def _build_folds(args, outer, prepared, test_cases):
    folds = []
    for spec in inner_split_specs(prepared["groups"], outer):
        if set(spec["train_cases"]) & test_cases or set(spec["val_cases"]) & test_cases:
            raise RuntimeError(f"Outer group {outer} leaked into an inner split.")
        train_dataset, train_labels = make_dataset(
            spec["train_cases"],
            prepared["patches"],
            prepared["slice_to_class"],
            args.embeddings_dir,
            args.per_slice_cap,
            args.max_slices_per_stain,
            True,
        )
        val_dataset, _val_labels = make_dataset(
            spec["val_cases"],
            prepared["patches"],
            prepared["slice_to_class"],
            args.embeddings_dir,
            args.per_slice_cap,
            args.max_slices_per_stain,
            False,
        )
        weights = class_weights_from_labels(train_labels.values())
        folds.append(
            {
                **spec,
                "train_dataset": train_dataset,
                "val_dataset": val_dataset,
                "class_weights": weights,
            }
        )
    return folds


def _train_lockstep(trainers, folds, schedule):
    """Same per-epoch member order as run_lockstep, with the plateau scheduler left unused."""
    selected = len(schedule)
    mean_curve = []
    for epoch, learning_rate in enumerate(schedule):
        fold_losses = []
        for trainer, fold in zip(trainers, folds):
            trainer.set_learning_rate(learning_rate)
            trainer.train_epoch(fold["train_loader"])
            fold_losses.append(trainer.validate(fold["val_loader"]))
        mean_loss = float(np.mean(fold_losses))
        mean_curve.append(mean_loss)
        print(
            f"  epoch {epoch + 1}/{selected} "
            + " ".join(f"{fold['val_group']}={loss:.4f}" for fold, loss in zip(folds, fold_losses))
            + f" mean={mean_loss:.4f} lr={learning_rate:.3g}"
        )
    for trainer in trainers:
        if len(trainer.lr_epochs) != selected or len(trainer.train_epochs) != selected:
            raise RuntimeError("A member stopped before the selected epoch.")
        if any(not np.isclose(used, wanted, rtol=1e-12, atol=0.0) for used, wanted in zip(trainer.lr_epochs, schedule)):
            raise RuntimeError("A member trained at a learning rate outside refit_lr_schedule.")
    return mean_curve


def _history_frame(trainers, folds, seeds):
    rows = []
    for member, (trainer, fold, seed) in enumerate(zip(trainers, folds, seeds)):
        train_groups = "".join(fold["train_groups"])
        for epoch in range(len(trainer.train_epochs)):
            rows.append(
                {
                    "epoch": epoch + 1,
                    "member": member,
                    "val_group": fold["val_group"],
                    "train_groups": train_groups,
                    "seed": seed,
                    "lr": float(trainer.lr_epochs[epoch]),
                    "train_loss": float(trainer.train_epochs[epoch]),
                    "val_loss": float(trainer.val_epochs[epoch]),
                }
            )
    return pd.DataFrame(rows)


def _save_curves(path, trainers, folds, mean_curve, selected):
    payload = {
        "selected_epochs": np.array([selected], dtype=np.int64),
        "mean_curve": np.asarray(mean_curve, dtype=np.float32),
    }
    for trainer, fold in zip(trainers, folds):
        name = fold["val_group"]
        payload[f"train_updates_{name}"] = np.asarray(trainer.train_updates, dtype=np.float32)
        payload[f"train_epochs_{name}"] = np.asarray(trainer.train_epochs, dtype=np.float32)
        payload[f"val_epochs_{name}"] = np.asarray(trainer.val_epochs, dtype=np.float32)
        payload[f"lr_epochs_{name}"] = np.asarray(trainer.lr_epochs, dtype=np.float64)
    np.savez_compressed(path, **payload)


def _member_record(trainer, fold, seed, hparams, embed_dim, schedule, selected):
    weight_b, weight_h, n_b, n_h = fold["class_weights"]
    return {
        "model_state_dict": {key: value.detach().cpu() for key, value in trainer.model.state_dict().items()},
        "member": None,
        "seed": seed,
        "val_group": fold["val_group"],
        "train_groups": list(fold["train_groups"]),
        "embed_dim": embed_dim,
        "hparams": hparams,
        "selected_epochs": selected,
        "lr_schedule": schedule,
        "class_weights": {
            "benign": weight_b,
            "high_grade": weight_h,
            "n_benign": n_b,
            "n_high": n_h,
        },
    }


def _write_training_artifacts(ensemble_dir, trainers, folds, seeds, hparams, embed_dim, schedule, selected, outer_meta, base_seed, widened, mean_curve, stored_mean):
    os.makedirs(ensemble_dir, exist_ok=True)
    members = []
    for member, (trainer, fold, seed) in enumerate(zip(trainers, folds, seeds)):
        record = _member_record(trainer, fold, seed, hparams, embed_dim, schedule, selected)
        record["member"] = member
        torch.save(record, _member_path(ensemble_dir, member))
        members.append(
            {
                "member": member,
                "seed": seed,
                "val_group": fold["val_group"],
                "train_groups": list(fold["train_groups"]),
                "class_weights": record["class_weights"],
            }
        )
    history = _history_frame(trainers, folds, seeds)
    history_path = os.path.join(ensemble_dir, "training_history.csv")
    history.to_csv(history_path, index=False)
    curves_path = os.path.join(ensemble_dir, "training_curves.npz")
    _save_curves(curves_path, trainers, folds, mean_curve, selected)
    metadata = {
        "outer_test_fold": outer_meta["outer_test_fold"],
        "embed_dim": embed_dim,
        "widened": bool(widened),
        "base_seed": base_seed,
        "hparams": hparams,
        "selected_epochs": selected,
        "refit_lr_schedule": schedule,
        "members": members,
        "replay_mean_val_at_selected": float(mean_curve[-1]),
        "stored_mean_val_at_selected": float(stored_mean),
    }
    metadata_path = os.path.join(ensemble_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(_json_ready(metadata), handle, indent=2)
    print(f"Wrote {history_path}")
    return curves_path


def _plot_inner_curves(curves_path, plot_dir, outer):
    stored = np.load(curves_path)
    selected = int(stored["selected_epochs"][0])
    train_updates = {}
    train_epochs = {}
    val_epochs = {}
    for name in GROUP_NAMES:
        update_key = f"train_updates_{name}"
        if update_key not in stored:
            continue
        train_updates[f"val {name}"] = stored[update_key]
        train_epochs[f"val {name}"] = stored[f"train_epochs_{name}"]
        val_epochs[f"val {name}"] = stored[f"val_epochs_{name}"]
    os.makedirs(plot_dir, exist_ok=True)
    _plot_lines(
        os.path.join(plot_dir, "inner_train_loss_per_update.png"),
        train_updates,
        "update",
        "training loss",
        "Ensemble retrain: inner training loss per update",
    )
    _plot_lines(
        os.path.join(plot_dir, "inner_train_loss_per_epoch.png"),
        train_epochs,
        "epoch",
        "training loss",
        "Ensemble retrain: inner training loss per epoch",
        vline=selected,
    )
    _plot_ensemble_val_loss(
        os.path.join(plot_dir, "inner_val_loss_per_epoch.png"),
        val_epochs,
        stored["mean_curve"],
        selected,
        outer,
    )


def _plot_ensemble_val_loss(path, val_epochs, mean_curve, selected, outer_name):
    """Same axes as the search val plot, labeled as the ensemble retrain."""
    figure, axis = plt.subplots(figsize=(8, 5))
    length = 0
    for name, values in val_epochs.items():
        values = np.asarray(values, dtype=np.float32)
        length = max(length, len(values))
        axis.plot(np.arange(1, len(values) + 1), values, label=name)
    mean = np.asarray(mean_curve, dtype=np.float32)
    length = max(length, len(mean))
    axis.plot(
        np.arange(1, len(mean) + 1),
        mean,
        color="black",
        linewidth=2.0,
        label="mean validation loss",
    )
    axis.axvline(selected, color="0.4", linestyle="--", linewidth=1, label=f"selected epoch {selected}")
    axis.set_xlim(0.5, length + 0.5)
    axis.xaxis.set_major_locator(MultipleLocator(1))
    axis.set_xlabel("epoch")
    axis.set_ylabel("balanced validation loss")
    axis.set_title(f"Ensemble retrain: inner validation loss per epoch\nOuter {outer_name}")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _load_members(ensemble_dir, pooled_dim, device):
    models = []
    for member in range(4):
        checkpoint = torch.load(_member_path(ensemble_dir, member), map_location="cpu")
        model = build_model(
            checkpoint["hparams"],
            seed=int(checkpoint["seed"]),
            pooled_dim=pooled_dim,
            embed_dim=int(checkpoint["embed_dim"]),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        models.append(model)
    return models


def _predict(models, test_loader, device):
    frames = [evaluate_once(model, test_loader, device) for model in models]
    return average_predictions(frames)


def ensemble_one_outer(args, outer, prepared, device):
    outer_index = GROUP_NAMES.index(outer)
    outer_dir = os.path.join(args.run_dir, f"outer_{outer}")
    ensemble_dir = os.path.join(outer_dir, "ensemble")
    meta, hparams, selected, embed_dim, schedule = _read_fold_meta(outer_dir)
    widened = bool(meta.get("widened"))
    base_seed = args.seed + (1000 if widened else 0)
    stored_mean = float(meta["mean_val_at_selected"])
    test_cases = set(prepared["groups"][outer])
    # Same process-level switch as main(). The numeric seed is replaced by each build_model.
    set_seed(args.seed)

    print(
        f"Outer {outer}: four inner models, {selected} epochs, embed_dim={embed_dim}, "
        f"widened={widened}, base_seed={base_seed}"
    )
    if _resume_ready(ensemble_dir):
        print(f"Outer {outer}: loading saved members and skipping training.")
        with open(os.path.join(ensemble_dir, "metadata.json"), encoding="utf-8") as handle:
            saved = json.load(handle)
        if int(saved["selected_epochs"]) != selected or int(saved["embed_dim"]) != embed_dim:
            raise RuntimeError(f"Outer {outer}: saved ensemble metadata does not match best_params.json.")
        models = _load_members(ensemble_dir, prepared["pooled_dim"], device)
        curves_path = os.path.join(ensemble_dir, "training_curves.npz")
    else:
        folds = _build_folds(args, outer, prepared, test_cases)
        attach_loaders(folds, base_seed, outer_index, args.num_workers, device.type == "cuda")
        trainers = []
        seeds = []
        for inner_index, fold in enumerate(folds):
            seed = base_seed + outer_index * 10 + inner_index
            seeds.append(seed)
            model = build_model(
                hparams,
                seed=seed,
                pooled_dim=prepared["pooled_dim"],
                embed_dim=embed_dim,
            )
            weight_b, weight_h, _n_b, _n_h = fold["class_weights"]
            trainers.append(
                LockstepTrainer(
                    model=model,
                    device=device,
                    learning_rate=schedule[0],
                    weight_decay=hparams["weight_decay"],
                    class_weight_benign=weight_b,
                    class_weight_high=weight_h,
                    entropy_lambda=hparams["entropy_lambda"],
                )
            )
        mean_curve = _train_lockstep(trainers, folds, schedule)
        replay_mean = float(mean_curve[-1])
        print(f"Outer {outer}: replay mean val {replay_mean:.6f}, stored mean val {stored_mean:.6f}")
        if not np.isclose(replay_mean, stored_mean, rtol=1e-4, atol=1e-4):
            print(
                f"Outer {outer}: replay mean val differs from the stored value. "
                "The selected epoch and learning-rate schedule were not changed."
            )
        curves_path = _write_training_artifacts(
            ensemble_dir,
            trainers,
            folds,
            seeds,
            hparams,
            embed_dim,
            schedule,
            selected,
            meta,
            base_seed,
            widened,
            mean_curve,
            stored_mean,
        )
        models = [trainer.model for trainer in trainers]

    _plot_inner_curves(curves_path, ensemble_dir, outer)
    test_dataset, _test_labels = make_dataset(
        sorted(test_cases),
        prepared["patches"],
        prepared["slice_to_class"],
        args.embeddings_dir,
        args.per_slice_cap,
        args.max_slices_per_stain,
        False,
    )
    test_loader = make_loader(test_dataset, False, base_seed, args.num_workers, device.type == "cuda")
    predictions = _predict(models, test_loader, device)
    pred_path = os.path.join(outer_dir, "ensemble_predictions.csv")
    predictions.to_csv(pred_path, index=False)
    plot_dir = os.path.join(outer_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_fold(
        predictions,
        f"Ensemble deviation: true label vs mean predicted probability\nOuter {outer}",
        os.path.join(plot_dir, "ensemble_deviation_true_vs_pred.png"),
    )
    print(f"Wrote {pred_path}")
    metrics = classification_metrics(predictions["true_label"], predictions["predicted_label"])
    return {
        "outer_test_fold": outer,
        "selected_configuration": configuration_text(hparams, selected),
        "y_true": predictions["true_label"].tolist(),
        "y_pred": predictions["predicted_label"].tolist(),
        "embed_dim": embed_dim,
        "predictions": predictions,
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Inner-model ensemble from a finished nested CV run.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--groups_npz", required=True)
    parser.add_argument("--embeddings_dir", required=True)
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--patches_dir", required=True)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--per_slice_cap", type=int, default=500)
    parser.add_argument("--max_slices_per_stain", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_workers != 0:
        raise ValueError("num_workers must be 0.")
    if args.max_slices_per_stain < 0:
        args.max_slices_per_stain = None
    device = torch.device(get_device())
    groups = load_groups(args.groups_npz)
    patches, slice_to_class = prepare_case_index(args.labels_csv, args.patches_dir)
    prepared = {
        "groups": groups,
        "patches": patches,
        "slice_to_class": slice_to_class,
        "pooled_dim": infer_pooled_dim(args.embeddings_dir),
    }
    print(f"pooled_dim={prepared['pooled_dim']} device={device}")
    fold_rows = []
    pieces = []
    embed_dims = set()
    for outer in GROUP_NAMES:
        row = ensemble_one_outer(args, outer, prepared, device)
        embed_dims.add(row.pop("embed_dim"))
        predictions = row.pop("predictions")
        fold_rows.append(row)
        piece = predictions.copy()
        piece.insert(0, "outer_test_fold", outer)
        pieces.append(piece)
    if len(embed_dims) != 1:
        raise RuntimeError(f"Outer folds disagree on embed_dim: {sorted(embed_dims)}")
    table = metrics_table(fold_rows)
    results_path = os.path.join(args.run_dir, "ensemble_results.csv")
    table.to_csv(results_path, index=False)
    pd.concat(pieces, ignore_index=True).to_csv(
        os.path.join(args.run_dir, "ensemble_predictions.csv"),
        index=False,
    )
    print(f"embed_dim={embed_dims.pop()}")
    print(f"Wrote {results_path}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
