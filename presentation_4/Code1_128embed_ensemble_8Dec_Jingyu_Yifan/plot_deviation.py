"""One deviation plot per outer test fold that already has predictions.csv."""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

OUTER_NAMES = ["A", "B", "C", "D", "E"]


def plot_fold(data: pd.DataFrame, title: str, out_path: str) -> None:
    data = data.sort_values(["true_label", "case_id"]).reset_index(drop=True)
    n = len(data)
    fig_h = max(4.5, 0.38 * n)
    fig, ax = plt.subplots(figsize=(8, fig_h))

    for i, row in data.iterrows():
        true_x = float(row["true_label"])
        pred_x = float(row["prob_high_grade"])
        ax.plot([true_x, pred_x], [i, i], color="0.65", linewidth=1.0, zorder=1)
        ax.scatter(true_x, i, s=42, c="#2ca02c", zorder=3)
        ax.scatter(pred_x, i, s=42, c="black", marker="x", linewidths=1.3, zorder=4)

    ax.axvline(0.5, color="#2ca02c", linestyle="--", linewidth=1, zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels(data["case_id"].astype(str), fontsize=9)
    ax.set_ylim(-1, n)
    ax.set_xlim(-0.08, 1.08)
    ax.set_xlabel("True Label (0 or 1)  <->  Predicted Probability (High-grade)")
    ax.set_ylabel("Case (sorted by True Label)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deviation plots from nested CV predictions.")
    parser.add_argument("--run_dir", type=str, required=True)
    args = parser.parse_args()
    found = 0
    for name in OUTER_NAMES:
        path = os.path.join(args.run_dir, f"outer_{name}", "predictions.csv")
        if not os.path.isfile(path):
            continue
        data = pd.read_csv(path)
        data["case_id"] = data["case_id"].astype(int)
        data["true_label"] = data["true_label"].astype(int)
        out_dir = os.path.join(args.run_dir, f"outer_{name}", "plots")
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "deviation_true_vs_pred.png")
        correct = data["true_label"] == data["predicted_label"].astype(int)
        print(f"outer {name}: n={len(data)} acc={correct.mean():.4f} -> {out}")
        plot_fold(
            data,
            f"Deviation Plot: True Label vs Predicted Probability\nOuter {name}",
            out,
        )
        found += 1
    if found == 0:
        print(f"No predictions.csv under {args.run_dir}")


if __name__ == "__main__":
    main()
