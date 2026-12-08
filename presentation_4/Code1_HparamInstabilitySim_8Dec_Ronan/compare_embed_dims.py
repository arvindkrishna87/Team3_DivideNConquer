#!/usr/bin/env python3
"""
Compare two nested-CV runs that differ only in the patch embedding length D
(Presentation 4, Analysts choice 2: D = 128 vs the D = 512 baseline).

Reads the output folders written by nested_cv.py (one per D) and writes, into --out_dir:
    metrics_by_fold.csv        accuracy, recalls, balanced accuracy, AUC, log loss per outer fold + pooled
    selected_configs.csv       chosen hyperparameters, refit epochs, inner validation loss, widened?
    case_changes.csv           every test case: P(high-grade) and prediction under each D, and what changed
    curve_diagnostics.csv      per fold: fit and gap at the reported epoch, curve fluctuation
    summary.txt                pooled comparison, prediction flips with an exact McNemar test,
                               and the diagnostics averaged over folds
    fig_refit_curves.png       refit balanced training loss (eval, post hoc) and held-out test loss per epoch
    fig_inner_val_curves.png   selected trial's mean inner validation loss per epoch
    fig_probabilities.png      each test case's P(high-grade) at D = 512 vs D = 128
    fig_metrics.png            pooled metrics, with per-fold values

Training losses logged during training (weighted CE minus entropy, dropout on) are NOT on the
same scale as the validation/test losses (balanced CE, dropout off). Over-/under-fitting is read
from the refit's post-hoc balanced training loss, which is on the same scale as the test loss.

Usage:
    python compare_embed_dims.py --run_a nested_cv_runs_D512 --run_b nested_cv_runs_D128 \
        --label_a 512 --label_b 128 --out_dir compare_D512_vs_D128
Needs numpy, pandas, matplotlib (no scipy or scikit-learn).
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

GROUPS = ("A", "B", "C", "D", "E")
COLORS = ("#4E2A84", "#D85A30")          # run A (512), run B (128)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 11})


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def selected_trial_curves(fold_dir, meta):
    """Curves of the trial that nested_cv.py selected (best value in the study it used)."""
    study_dir = os.path.join(fold_dir, "study_widened" if meta.get("widened") else "study")
    trials = pd.read_csv(os.path.join(study_dir, "trials.csv"))
    done = trials[trials["state"] == "COMPLETE"]
    best = int(done.loc[done["value"].idxmin(), "number"])
    path = os.path.join(study_dir, "curves", f"trial_{best:04d}.npz")
    if not os.path.isfile(path):
        return None
    data = np.load(path)
    val = {k[len("val_epochs_"):]: data[k] for k in data.files if k.startswith("val_epochs_")}
    return {"mean_curve": data["mean_curve"], "val": val, "selected": int(data["selected_epochs"][0]),
            "trial": best, "n_trials": int(len(done))}


def load_run(run_dir):
    folds = {}
    for g in GROUPS:
        fold_dir = os.path.join(run_dir, f"outer_{g}")
        meta_path = os.path.join(fold_dir, "best_params.json")
        if not os.path.isfile(meta_path):
            print(f"[warn] {meta_path} missing; fold {g} skipped for this run")
            continue
        meta = json.load(open(meta_path))
        preds = pd.read_csv(os.path.join(fold_dir, "predictions.csv"))
        curves = np.load(os.path.join(fold_dir, "refit_curves.npz"))
        folds[g] = {
            "meta": meta,
            "preds": preds,
            "refit_train_eval": curves["train_eval_epochs"] if "train_eval_epochs" in curves.files else None,
            "refit_train_logged": curves["train_epochs"],
            "refit_test": curves["test_epochs"],
            "inner": selected_trial_curves(fold_dir, meta),
        }
    return folds


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def auc(y, p):
    """Probability a random high-grade case scores above a random benign case (ties count 1/2)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def metrics(df):
    y, yhat, p = df["true_label"].to_numpy(), df["predicted_label"].to_numpy(), df["prob_high_grade"].to_numpy()
    rec_b = float(np.mean(yhat[y == 0] == 0)) if (y == 0).any() else float("nan")
    rec_h = float(np.mean(yhat[y == 1] == 1)) if (y == 1).any() else float("nan")
    p_true = np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1.0)
    return {"n": int(len(y)), "accuracy": float(np.mean(y == yhat)), "benign_recall": rec_b,
            "high_grade_recall": rec_h, "balanced_accuracy": 0.5 * (rec_b + rec_h),
            "auc": auc(y, p), "log_loss": float(-np.mean(np.log(p_true)))}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def fluctuation(curve):
    """Mean absolute epoch-to-epoch change: how much a loss curve wobbles."""
    curve = np.asarray(curve, dtype=float)
    return float(np.mean(np.abs(np.diff(curve)))) if len(curve) > 1 else float("nan")


def param_count(pooled_dim, d, hidden=128, classes=2):
    projector = pooled_dim * d + d
    pools = 3 * (2 * (d * hidden + hidden) + hidden + 1)
    return projector + pools + d * classes + classes


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_a", default="nested_cv_runs_D512")
    ap.add_argument("--run_b", default="nested_cv_runs_D128")
    ap.add_argument("--label_a", default="512")
    ap.add_argument("--label_b", default="128")
    ap.add_argument("--out_dir", default="compare_D512_vs_D128")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    runs = {args.label_a: load_run(args.run_a), args.label_b: load_run(args.run_b)}
    labels = [args.label_a, args.label_b]
    folds = [g for g in GROUPS if all(g in runs[l] for l in labels)]
    if not folds:
        raise SystemExit("No outer fold is finished in both runs yet.")
    lines = [f"Comparison D = {labels[0]} (baseline) vs D = {labels[1]}; folds in both runs: {', '.join(folds)}"]
    pooled_dim = runs[labels[0]][folds[0]]["meta"].get("pooled_dim") or 1536
    for l in labels:
        lines.append(f"  trainable parameters at D = {l}: {param_count(1536, int(l)):,} (UNI2 input 1536)")

    # 1. metrics by fold and pooled
    rows = []
    for l in labels:
        for g in folds:
            rows.append({"D": l, "outer_test_fold": g, **metrics(runs[l][g]["preds"])})
        pooled = pd.concat([runs[l][g]["preds"] for g in folds])
        rows.append({"D": l, "outer_test_fold": "pooled", **metrics(pooled)})
    mtab = pd.DataFrame(rows)
    mtab.to_csv(os.path.join(args.out_dir, "metrics_by_fold.csv"), index=False)
    lines.append("\nPooled test metrics (0.5 threshold; AUC and log loss from the probabilities):")
    pool = mtab[mtab["outer_test_fold"] == "pooled"].set_index("D")
    for col in ("accuracy", "benign_recall", "high_grade_recall", "balanced_accuracy", "auc", "log_loss"):
        a, b = pool.loc[labels[0], col], pool.loc[labels[1], col]
        lines.append(f"  {col:18s} D={labels[0]}: {a:.3f}   D={labels[1]}: {b:.3f}   change {b - a:+.3f}")
    per_fold = mtab[mtab["outer_test_fold"] != "pooled"].pivot(index="outer_test_fold", columns="D",
                                                                values="balanced_accuracy")
    lines.append("  balanced accuracy by fold: " + "; ".join(
        f"{g} {per_fold.loc[g, labels[0]]:.2f}->{per_fold.loc[g, labels[1]]:.2f}" for g in folds))

    # 2. selected configurations
    crow = []
    for l in labels:
        for g in folds:
            m, inner = runs[l][g]["meta"], runs[l][g]["inner"]
            crow.append({"D": l, "outer_test_fold": g, **m["hparams"], "refit_epochs": m["selected_epochs"],
                         "inner_mean_val_loss": m["mean_val_at_selected"], "widened": m.get("widened"),
                         "completed_trials": inner["n_trials"] if inner else None})
    ctab = pd.DataFrame(crow)
    ctab.to_csv(os.path.join(args.out_dir, "selected_configs.csv"), index=False)
    lines.append("\nSelected configuration, median over folds:")
    for l in labels:
        sub = ctab[ctab["D"] == l]
        lines.append(f"  D={l}: refit epochs {sub['refit_epochs'].median():.0f} "
                     f"(range {sub['refit_epochs'].min()}-{sub['refit_epochs'].max()}), inner val loss "
                     f"{sub['inner_mean_val_loss'].median():.3f}, lr {sub['learning_rate'].median():.2g}, "
                     f"weight decay {sub['weight_decay'].median():.2g}, dropout proj/clf "
                     f"{sub['projector_dropout'].median():.2f}/{sub['classifier_dropout'].median():.2f}, "
                     f"widened in {int(sub['widened'].sum())} of {len(sub)} folds")

    # 3. case-by-case changes
    a = pd.concat([runs[labels[0]][g]["preds"].assign(fold=g) for g in folds])
    b = pd.concat([runs[labels[1]][g]["preds"].assign(fold=g) for g in folds])
    case = a[["case_id", "fold", "true_label", "prob_high_grade", "predicted_label", "correct"]].merge(
        b[["case_id", "prob_high_grade", "predicted_label", "correct"]], on="case_id", suffixes=("_a", "_b"))
    case.columns = [c.replace("_a", f"_D{labels[0]}").replace("_b", f"_D{labels[1]}") for c in case.columns]
    ca, cb = case[f"correct_D{labels[0]}"], case[f"correct_D{labels[1]}"]
    case["change"] = np.select([ca & cb, ~ca & ~cb, ca & ~cb], ["both right", "both wrong",
                               f"wrong only at {labels[1]}"], f"right only at {labels[1]}")
    pa, pb = case[f"prob_high_grade_D{labels[0]}"], case[f"prob_high_grade_D{labels[1]}"]
    y = case["true_label"]
    case["prob_true_class_change"] = np.where(y == 1, pb - pa, pa - pb)
    case.sort_values(["change", "fold", "case_id"]).to_csv(os.path.join(args.out_dir, "case_changes.csv"), index=False)
    n_fix = int(((~ca) & cb).sum())
    n_break = int((ca & ~cb).sum())
    lines.append(f"\nCase-by-case ({len(case)} test cases, each tested once per run):")
    for k, v in case["change"].value_counts().items():
        lines.append(f"  {k}: {v}")
    lines.append(f"  exact McNemar test on the {n_fix + n_break} cases that changed: p = {mcnemar_exact(n_fix, n_break):.3f}")
    for lab, name in ((0, "benign"), (1, "high-grade")):
        sub = case[y == lab]
        lines.append(f"  {name}: mean change in P(true class) {sub['prob_true_class_change'].mean():+.3f}; "
                     f"fixed {int(((~sub[f'correct_D{labels[0]}']) & sub[f'correct_D{labels[1]}']).sum())}, "
                     f"broken {int((sub[f'correct_D{labels[0]}'] & ~sub[f'correct_D{labels[1]}']).sum())}")

    # 4. curve diagnostics
    drow = []
    for l in labels:
        for g in folds:
            f = runs[l][g]
            te, tr = np.asarray(f["refit_test"], float), f["refit_train_eval"]
            inner = f["inner"]
            drow.append({
                "D": l, "outer_test_fold": g, "refit_epochs": len(te),
                "train_eval_at_reported": float(tr[-1]) if tr is not None else float("nan"),
                "test_at_reported": float(te[-1]),
                "gap_at_reported": float(te[-1] - tr[-1]) if tr is not None else float("nan"),
                "test_min": float(te.min()), "test_min_epoch": int(np.argmin(te)) + 1,
                "test_fluctuation": fluctuation(te),
                "inner_mean_val_at_selected": float(inner["mean_curve"][inner["selected"] - 1]) if inner else float("nan"),
                "inner_mean_val_fluctuation": fluctuation(inner["mean_curve"]) if inner else float("nan"),
                "inner_val_fold_spread": float(np.mean(np.std(np.vstack([v[:len(inner["mean_curve"])]
                    for v in inner["val"].values()]), axis=0))) if inner else float("nan"),
            })
    dtab = pd.DataFrame(drow)
    dtab.to_csv(os.path.join(args.out_dir, "curve_diagnostics.csv"), index=False)
    lines.append("\nLoss-curve diagnostics, mean over folds (balanced CE, eval mode):")
    for col, what in (("train_eval_at_reported", "refit training loss at the reported epoch (higher = more bias)"),
                      ("test_at_reported", "refit held-out test loss at the reported epoch"),
                      ("gap_at_reported", "gap test - training (larger = more overfitting)"),
                      ("test_fluctuation", "test-loss wobble per epoch"),
                      ("inner_mean_val_fluctuation", "inner mean validation-loss wobble per epoch"),
                      ("inner_val_fold_spread", "spread of the four inner validation curves")):
        m = dtab.groupby("D")[col].mean()
        lines.append(f"  {what}: D={labels[0]} {m[labels[0]]:.3f}, D={labels[1]} {m[labels[1]]:.3f}")

    # 5. figures
    fig, axes = plt.subplots(1, len(folds), figsize=(3.6 * len(folds), 4.2), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], folds):
        for l, col in zip(labels, COLORS):
            f = runs[l][g]
            ep = np.arange(1, len(f["refit_test"]) + 1)
            if f["refit_train_eval"] is not None:
                ax.plot(ep, f["refit_train_eval"], color=col, lw=2.2, label=f"D={l} training")
            ax.plot(ep, f["refit_test"], color=col, lw=2.2, ls="--", label=f"D={l} test")
        ax.set_title(f"Outer fold {g}")
        ax.set_xlabel("refit epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("balanced loss (eval mode)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(os.path.join(args.out_dir, "fig_refit_curves.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(folds), figsize=(3.6 * len(folds), 4.2), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], folds):
        for l, col in zip(labels, COLORS):
            inner = runs[l][g]["inner"]
            if inner is None:
                continue
            ep = np.arange(1, len(inner["mean_curve"]) + 1)
            for v in inner["val"].values():
                ax.plot(np.arange(1, len(v) + 1), v, color=col, lw=0.8, alpha=0.25)
            ax.plot(ep, inner["mean_curve"], color=col, lw=2.4, label=f"D={l} mean of 4")
            ax.axvline(inner["selected"], color=col, ls=":", lw=1.2)
        ax.set_title(f"Outer fold {g}")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("inner balanced validation loss")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(os.path.join(args.out_dir, "fig_inner_val_curves.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 6))
    for lab, name, mk in ((0, "benign", "o"), (1, "high-grade", "^")):
        sub = case[case["true_label"] == lab]
        ax.scatter(sub[f"prob_high_grade_D{labels[0]}"], sub[f"prob_high_grade_D{labels[1]}"], s=55, marker=mk,
                   color="#BA7517" if lab else "#1D9E75", alpha=0.8, label=f"true {name}")
    ax.plot([0, 1], [0, 1], color="0.5", lw=1)
    ax.axhline(0.5, color="0.6", ls=":", lw=1)
    ax.axvline(0.5, color="0.6", ls=":", lw=1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(f"P(high-grade), D = {labels[0]}")
    ax.set_ylabel(f"P(high-grade), D = {labels[1]}")
    ax.set_title("Each test case under both models")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_probabilities.png"), dpi=200)
    plt.close(fig)

    names = ["accuracy", "benign_recall", "high_grade_recall", "balanced_accuracy", "auc"]
    nice = ["accuracy", "benign\nrecall", "high-grade\nrecall", "balanced\naccuracy", "AUC"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(names))
    for i, (l, col) in enumerate(zip(labels, COLORS)):
        vals = [pool.loc[l, n] for n in names]
        ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=col, label=f"D = {l} (pooled)")
        fold_vals = mtab[(mtab["D"] == l) & (mtab["outer_test_fold"] != "pooled")]
        for j, n in enumerate(names):
            ax.scatter(np.full(len(fold_vals), x[j] + (i - 0.5) * 0.38), fold_vals[n], color="black", s=12, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(nice)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("held-out value (dots: outer folds)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_metrics.png"), dpi=200)
    plt.close(fig)

    text = "\n".join(lines)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(text + "\n")
    print(text)
    print(f"\nWrote tables and figures to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
