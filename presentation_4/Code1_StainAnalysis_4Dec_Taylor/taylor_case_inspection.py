#!/usr/bin/env python3
"""
Inspect individual test cases (default: every misclassified case).

Reads   <runs_dir>/outer_{A..E}/patch_attention.csv.gz and predictions.csv
Writes  <out_dir>/ tables, a figure, and (optionally) copies of each case's most influential patches.

For each inspected case it reports
  - true label, predicted label, predicted probability of high-grade
  - attention share per stain, next to the average share of CORRECTLY classified cases
    of the same true class, and the case's percentile within that reference group
  - signed push per stain: sum of E_i (positive = toward high-grade, negative = toward benign)
  - the top patches by |E_i| (path, stain, attention, E_i)

Usage
  python3 taylor_case_inspection.py                    # misclassified cases
  python3 taylor_case_inspection.py --cases 14 62 93   # chosen cases
  python3 taylor_case_inspection.py --copy_patches     # also copy top patches to look at them
"""
import argparse
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDS = ["A", "B", "C", "D", "E"]
LABEL_NAME = {0: "benign", 1: "high-grade"}


def pretty(stain: str) -> str:
    s = stain.lower()
    if "h&e" in s or s in ("he", "h_e"):
        return "H&E"
    if "melan" in s:
        return "Melan-A"
    if "sox" in s:
        return "SOX10"
    return stain


def color(stain: str) -> str:
    return {"H&E": "#b9b9b9", "Melan-A": "#cfc4e3", "SOX10": "#4f2d82"}.get(stain, "#7a7a7a")


def load(runs_dir):
    frames, preds = [], []
    for f in FOLDS:
        pa = os.path.join(runs_dir, f"outer_{f}", "patch_attention.csv.gz")
        pr = os.path.join(runs_dir, f"outer_{f}", "predictions.csv")
        if os.path.isfile(pa) and os.path.isfile(pr):
            frames.append(pd.read_csv(pa))
            preds.append(pd.read_csv(pr))
        else:
            print(f"WARNING: outer_{f} missing; skipped")
    if not frames:
        raise SystemExit(f"No finished folds under {runs_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["stain_name"] = df["stain"].map(pretty)
    return df, pd.concat(preds, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="stain_runs")
    ap.add_argument("--out_dir", default="case_inspection")
    ap.add_argument("--cases", type=int, nargs="*", default=None,
                    help="case ids to inspect; default is every misclassified case")
    ap.add_argument("--top_k", type=int, default=8, help="top patches (by |E|) listed per case")
    ap.add_argument("--copy_patches", action="store_true",
                    help="copy each case's top patches into <out_dir>/case_<id>/ so you can view them")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df, preds = load(args.runs_dir)
    pref = ["H&E", "Melan-A", "SOX10"]
    stains = [s for s in pref if s in set(df["stain_name"])] + \
             [s for s in df["stain_name"].unique() if s not in pref]

    chosen = args.cases if args.cases else sorted(preds.loc[~preds["correct"], "case_id"].astype(int))
    if not chosen:
        raise SystemExit("No misclassified cases found.")
    print(f"Inspecting cases: {chosen}")

    share = (df.groupby(["case_id", "stain_name"])["stain_weight"].first()
               .unstack("stain_name").reindex(columns=stains).fillna(0.0))
    pr = preds.set_index("case_id")
    ref_ok = pr[pr["correct"]]

    rows, patch_rows = [], []
    for c in chosen:
        if c not in pr.index:
            print(f"Case {c} is not in the predictions; skipped"); continue
        y = int(pr.loc[c, "true_label"]); yhat = int(pr.loc[c, "predicted_label"])
        ref_ids = ref_ok.index[(ref_ok["true_label"] == y) & (ref_ok.index != c)]
        d = df[df["case_id"] == c]
        info = {"case_id": c, "outer_fold": pr.loc[c, "outer_fold"], "true": LABEL_NAME[y],
                "predicted": LABEL_NAME[yhat], "prob_high_grade": float(pr.loc[c, "prob_high_grade"]),
                "n_patches": len(d)}
        for st in stains:
            ds = d[d["stain_name"] == st]
            ref = share.loc[ref_ids, st]
            info[f"{st}_share"] = float(share.loc[c, st])
            info[f"{st}_share_ref_mean"] = float(ref.mean())
            info[f"{st}_share_percentile_in_ref"] = float((ref < share.loc[c, st]).mean() * 100)
            info[f"{st}_n_patches"] = len(ds)
            info[f"{st}_sum_E"] = float(ds["E"].sum())
            info[f"{st}_pct_patches_toward_high"] = float((ds["E"] > 0).mean() * 100) if len(ds) else np.nan
        info["sum_E_all"] = float(d["E"].sum())
        rows.append(info)

        top = d.reindex(d["E"].abs().sort_values(ascending=False).index).head(args.top_k).copy()
        top.insert(0, "rank_by_absE", range(1, len(top) + 1))
        patch_rows.append(top[["case_id", "rank_by_absE", "stain_name", "slice_idx", "attention", "E", "patch_path"]])

        if args.copy_patches:
            cdir = os.path.join(args.out_dir, f"case_{c}")
            os.makedirs(cdir, exist_ok=True)
            for _, r in top.iterrows():
                if os.path.isfile(r["patch_path"]):
                    name = f"{int(r['rank_by_absE']):02d}_{r['stain_name'].replace('&','')}_E{r['E']:+.3f}_" \
                           f"{os.path.basename(r['patch_path'])}"
                    shutil.copy(r["patch_path"], os.path.join(cdir, name))
                else:
                    print(f"  (patch file not found: {r['patch_path']})")

    summary = pd.DataFrame(rows).set_index("case_id")
    summary.to_csv(os.path.join(args.out_dir, "table_case_summary.csv"))
    tops = pd.concat(patch_rows, ignore_index=True)
    tops.to_csv(os.path.join(args.out_dir, "table_case_top_patches.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== Case overview ===")
    print(summary[["outer_fold", "true", "predicted", "prob_high_grade", "n_patches"]].round(3).to_string())
    for c in summary.index:
        print(f"\n--- case {c} ({summary.loc[c, 'true']}, predicted {summary.loc[c, 'predicted']}) ---")
        t = pd.DataFrame({
            "share": [summary.loc[c, f"{s}_share"] for s in stains],
            "ref_mean_share": [summary.loc[c, f"{s}_share_ref_mean"] for s in stains],
            "percentile_in_ref": [summary.loc[c, f"{s}_share_percentile_in_ref"] for s in stains],
            "n_patches": [summary.loc[c, f"{s}_n_patches"] for s in stains],
            "sum_E (+ = toward high)": [summary.loc[c, f"{s}_sum_E"] for s in stains],
            "% patches toward high": [summary.loc[c, f"{s}_pct_patches_toward_high"] for s in stains],
        }, index=stains)
        print(t.round(3).to_string())
        print("top patches by |E|:")
        print(tops[tops["case_id"] == c][["rank_by_absE", "stain_name", "attention", "E", "patch_path"]]
              .round(4).to_string(index=False))
    print("\n(ref = correctly classified cases of the same true class, excluding this case)")

    # figure: per case, attention share vs reference, and signed push per stain
    n = len(summary)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7), squeeze=False)
    x = np.arange(len(stains))
    for j, c in enumerate(summary.index):
        ax = axes[0, j]
        ax.bar(x - 0.2, [summary.loc[c, f"{s}_share"] for s in stains], 0.4,
               color=[color(s) for s in stains], edgecolor="k", label="this case")
        ax.bar(x + 0.2, [summary.loc[c, f"{s}_share_ref_mean"] for s in stains], 0.4,
               color="white", edgecolor="k", hatch="//", label="same-class correct avg")
        ax.set_xticks(x); ax.set_xticklabels(stains); ax.set_ylim(0, 1)
        ax.set_title(f"case {c}: {summary.loc[c, 'true']}\npredicted {summary.loc[c, 'predicted']} "
                     f"(p_high={summary.loc[c, 'prob_high_grade']:.2f})", fontsize=10)
        if j == 0:
            ax.set_ylabel("attention share"); ax.legend(fontsize=8, frameon=False)
        ax = axes[1, j]
        vals = [summary.loc[c, f"{s}_sum_E"] for s in stains]
        ax.bar(x, vals, color=[color(s) for s in stains], edgecolor="k")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(stains)
        if j == 0:
            ax.set_ylabel("sum of E  (+ toward high-grade)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_case_inspection.png"), dpi=200)
    plt.close(fig)
    print(f"\nSaved tables and figure to {args.out_dir}/")


if __name__ == "__main__":
    main()
