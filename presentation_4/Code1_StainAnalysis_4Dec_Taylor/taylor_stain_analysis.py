#!/usr/bin/env python3
"""
Stain analysis from the per-patch exports written by taylor_train_fixed_folds.py.

Reads   <runs_dir>/outer_{A..E}/patch_attention.csv.gz and predictions.csv
Writes  <out_dir>/ figures (PNG) and tables (CSV), and prints key numbers.

Three analyses
  attention_share_by_stain  how the model splits its attention across the stains
  push_by_stain             which way, and how hard, each stain's patches push the prediction
  rank_by_stain             where each stain's patches fall when a case's patches are ranked by attention

Definitions
  stain share of a case   = case-level attention weight of that stain (sums to 1 over stains)
  E_i                     = a_i (W1 - W0)^T h_i, >0 pushes toward high-grade
  correct push            = E_i > 0 on a high-grade case, E_i < 0 on a benign case
  push total / per patch  = sum of |E_i| in one direction / that stain's patch count
  rank                    = position of a patch when its case's patches are sorted by attention
                            (0 = highest attention, 1 = lowest)
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDS = ["A", "B", "C", "D", "E"]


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
    return {"H&E": "#b9b9b9", "Melan-A": "#cfc4e3", "SOX10": "#4f2d82"}.get(pretty(stain), "#7a7a7a")


def load(runs_dir):
    frames, preds = [], []
    for f in FOLDS:
        pa = os.path.join(runs_dir, f"outer_{f}", "patch_attention.csv.gz")
        pr = os.path.join(runs_dir, f"outer_{f}", "predictions.csv")
        if not os.path.isfile(pa) or not os.path.isfile(pr):
            print(f"WARNING: outer_{f} not finished yet (missing files); skipping it")
            continue
        frames.append(pd.read_csv(pa))
        preds.append(pd.read_csv(pr))
    if not frames:
        raise SystemExit(f"No finished folds found under {runs_dir}")
    df = pd.concat(frames, ignore_index=True)
    pr = pd.concat(preds, ignore_index=True)
    df["stain_name"] = df["stain"].map(pretty)
    return df, pr


def order_stains(df):
    pref = ["H&E", "Melan-A", "SOX10"]
    present = list(df["stain_name"].unique())
    return [s for s in pref if s in present] + [s for s in present if s not in pref]


def sanity_checks(df):
    # Slice and patch weights each sum to 1, so a stain's patch attentions add up to its case weight.
    g = df.groupby(["case_id", "stain_name"]).agg(att=("attention", "sum"), w=("stain_weight", "first"))
    gap = (g["att"] - g["w"]).abs().max()
    print(f"[check] max |sum(attention) - stain_weight| per case/stain = {gap:.2e}")
    per_case = df.groupby("case_id")["attention"].sum()
    print(f"[check] total attention per case: min={per_case.min():.6f} max={per_case.max():.6f}")


# attention share by stain
def attention_share_by_stain(df, stains, out):
    share = (df.groupby(["case_id", "stain_name"])["stain_weight"].first()
               .unstack("stain_name").reindex(columns=stains).fillna(0.0))
    labels = df.groupby("case_id")["true_label"].first()
    share["true_label"] = labels
    share.to_csv(os.path.join(out, "table_attention_share_per_case.csv"))
    s = share[stains]

    dominant = s.idxmax(axis=1).value_counts().reindex(stains).fillna(0).astype(int)
    summary = pd.DataFrame({
        "mean_share": s.mean(), "median_share": s.median(),
        "share_gt_0.7_of_cases": (s > 0.7).mean(), "share_lt_0.3_of_cases": (s < 0.3).mean(),
        "dominant_in_n_cases": dominant, "dominant_in_fraction": dominant / len(s),
    })
    for lab, name in ((0, "benign"), (1, "high"), ):
        summary[f"mean_share_{name}"] = s[share["true_label"] == lab].mean()
    summary.to_csv(os.path.join(out, "table_attention_share_summary.csv"))
    print("\n=== Attention share by stain ===")
    print(summary.round(3).to_string())

    # (a) one stacked bar per case, sorted by the last stain's share
    key = stains[-1]
    srt = s.sort_values(key, ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(6, 0.11 * len(srt))))
    left = np.zeros(len(srt))
    for st in stains:
        ax.barh(range(len(srt)), srt[st].values, left=left, color=color(st), label=st, height=1.0)
        left += srt[st].values
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_yticks([])
    ax.set_xlabel("attention share"); ax.set_ylabel(f"test cases (sorted by {key} share)")
    ax.set_title("Attention share by stain, every test case")
    ax.legend(ncol=len(stains), loc="upper center", bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_attention_share_per_case.png"), dpi=200); plt.close(fig)

    # (b) distribution per stain
    fig, ax = plt.subplots(figsize=(6, 4.5))
    data = [s[st].values for st in stains]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    ax.set_xticklabels(stains)
    for patch, st in zip(bp["boxes"], stains):
        patch.set_facecolor(color(st)); patch.set_alpha(0.8)
    rng = np.random.default_rng(0)
    for i, st in enumerate(stains, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s[st].values, s=8, color="k", alpha=0.35, zorder=3)
    ax.set_ylabel("attention share of the case"); ax.set_title("Distribution of attention share over test cases")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_attention_share_distribution.png"), dpi=200); plt.close(fig)


# push by stain
def push_by_stain(df, stains, out):
    df = df.copy()
    df["correct_push"] = np.where(df["true_label"] == 1, df["E"] > 0, df["E"] < 0)
    df["absE"] = df["E"].abs()

    def table(sub):
        rows = []
        for st in stains:
            d = sub[sub["stain_name"] == st]
            n = len(d)
            if n == 0:
                rows.append({"stain": st, "n_patches": 0}); continue
            tc = d.loc[d["correct_push"], "absE"].sum()
            ti = d.loc[~d["correct_push"], "absE"].sum()
            rows.append({"stain": st, "n_patches": n,
                         "pct_patches_correct": 100 * d["correct_push"].mean(),
                         "total_toward_correct": tc, "total_toward_incorrect": ti,
                         "per_patch_toward_correct": tc / n, "per_patch_toward_incorrect": ti / n})
        return pd.DataFrame(rows).set_index("stain")

    pooled = table(df)
    pooled.to_csv(os.path.join(out, "table_push_pooled.csv"))
    print("\n=== Push by stain (all test cases pooled) ===")
    print(pooled.round(3).to_string())
    for lab, name in ((0, "benign"), (1, "highgrade")):
        t = table(df[df["true_label"] == lab])
        t.to_csv(os.path.join(out, f"table_push_{name}_cases.csv"))
        print(f"\n--- only {name} cases ---")
        print(t.round(3).to_string())

    # per-case share of patches pushing the right way
    per_case = (df.groupby(["case_id", "stain_name"])["correct_push"].mean()
                  .unstack("stain_name").reindex(columns=stains))
    per_case.to_csv(os.path.join(out, "table_push_per_case_pct_correct.csv"))
    print("\nper-case spread of the share of correct-direction patches (std over cases):")
    print((100 * per_case.std()).round(1).to_string())

    # (a) share of patches pushing toward the correct class
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    ax.barh(stains, pooled["pct_patches_correct"], color=[color(s) for s in stains])
    ax.axvline(50, color="k", lw=0.8, ls="--")
    for i, v in enumerate(pooled["pct_patches_correct"]):
        ax.text(v + 0.5, i, f"{v:.0f}%", va="center")
    ax.set_xlim(0, 100); ax.invert_yaxis()
    ax.set_xlabel("% of patches pushing toward the correct class"); ax.set_title("How many push the right way")

    # (b) per-case distribution
    ax = axes[1]
    bp = ax.boxplot([100 * per_case[s].dropna().values for s in stains],
                    patch_artist=True, showfliers=False)
    ax.set_xticklabels(stains)
    for patch, st in zip(bp["boxes"], stains):
        patch.set_facecolor(color(st)); patch.set_alpha(0.8)
    ax.axhline(50, color="k", lw=0.8, ls="--")
    ax.set_ylabel("% correct-direction patches, per case"); ax.set_title("Variation across cases")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_push_share_correct.png"), dpi=200); plt.close(fig)

    # (c) diverging bars: total and per patch
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (c_col, i_col, title) in zip(axes, [
            ("total_toward_correct", "total_toward_incorrect", "Total push (sum of |E|)"),
            ("per_patch_toward_correct", "per_patch_toward_incorrect", "Push per patch")]):
        y = np.arange(len(stains))
        ax.barh(y, pooled[c_col], color=[color(s) for s in stains])
        ax.barh(y, -pooled[i_col], color=[color(s) for s in stains], alpha=0.55, hatch="//")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(stains); ax.invert_yaxis()
        ax.set_title(title); ax.set_xlabel("left: toward incorrect class   |   right: toward correct class")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_push_size.png"), dpi=200); plt.close(fig)


# rank by stain
def rank_by_stain(df, stains, out, n_slots=120, n_bins=10):
    df = df[["case_id", "true_label", "stain_name", "attention"]].copy()
    df["rank"] = df.groupby("case_id")["attention"].rank(method="first", ascending=False)
    df["n"] = df.groupby("case_id")["attention"].transform("size")
    df["nrank"] = (df["rank"] - 0.5) / df["n"]          # 0 = highest attention, 1 = lowest
    df["bin"] = np.minimum((df["nrank"] * n_bins).astype(int), n_bins - 1)

    mean_rank = df.groupby("stain_name")["nrank"].agg(["mean", "median"]).reindex(stains)
    patch_share = df["stain_name"].value_counts(normalize=True).reindex(stains)
    top = df[df["bin"] == 0]["stain_name"].value_counts(normalize=True).reindex(stains).fillna(0)
    bottom = df[df["bin"] == n_bins - 1]["stain_name"].value_counts(normalize=True).reindex(stains).fillna(0)
    summary = pd.DataFrame({"mean_norm_rank": mean_rank["mean"], "median_norm_rank": mean_rank["median"],
                            "share_of_all_patches": patch_share,
                            "share_of_top_10pct": top, "share_of_bottom_10pct": bottom,
                            "top_enrichment": top / patch_share})
    summary.to_csv(os.path.join(out, "table_rank_summary.csv"))
    print("\n=== Rank by stain: where each stain's patches rank (0=top attention) ===")
    print(summary.round(3).to_string())
    print("(enrichment > 1 means a stain is over-represented among each case's top-10% patches)")

    # (a) composition by rank decile, averaged over cases, with the base rate
    comp = (df.groupby(["case_id", "bin", "stain_name"]).size().unstack("stain_name").reindex(columns=stains)
              .fillna(0))
    comp = comp.div(comp.sum(axis=1), axis=0).groupby("bin").mean()
    comp.to_csv(os.path.join(out, "table_rank_composition_by_decile.csv"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom_ = np.zeros(len(comp))
    for st in stains:
        ax.bar(comp.index, comp[st], bottom=bottom_, color=color(st), label=st, width=0.9)
        bottom_ += comp[st].values
    ax.set_xticks(range(n_bins)); ax.set_xticklabels([f"{10*i}-{10*(i+1)}%" for i in range(n_bins)], rotation=30)
    ax.set_xlabel("rank within case (left = highest attention)"); ax.set_ylabel("share of patches in that decile")
    ax.set_title("Stain mix across the attention ranking (mean over cases)")
    ax.legend(ncol=len(stains), loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_rank_composition.png"), dpi=200); plt.close(fig)

    # (b) rank strips: one row per case, patches downsampled to n_slots by rank
    stain_idx = {st: i for i, st in enumerate(stains)}
    cases = sorted(df["case_id"].unique())
    # order cases by the share of top-decile patches that are the last stain, for readability
    key = stains[-1]
    topfrac = (df[df["bin"] == 0].groupby("case_id")["stain_name"]
                 .apply(lambda x: (x == key).mean()).reindex(cases).fillna(0))
    cases = list(topfrac.sort_values().index)
    img = np.full((len(cases), n_slots), np.nan)
    for r, c in enumerate(cases):
        d = df[df["case_id"] == c].sort_values("rank")
        pos = np.linspace(0, len(d) - 1, n_slots).round().astype(int)
        img[r] = d["stain_name"].map(stain_idx).values[pos]
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(9, max(6, 0.1 * len(cases))))
    ax.imshow(img, aspect="auto", cmap=ListedColormap([color(s) for s in stains]),
              vmin=-0.5, vmax=len(stains) - 0.5, interpolation="nearest")
    ax.set_yticks([]); ax.set_xticks([0, n_slots - 1]); ax.set_xticklabels(["highest attention", "lowest attention"])
    ax.set_ylabel(f"test cases (sorted by {key} share of top-10% patches)")
    ax.set_title("Each case's patches ranked by attention (colored by stain)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color(s)) for s in stains]
    ax.legend(handles, stains, ncol=len(stains), loc="upper center", bbox_to_anchor=(0.5, -0.05), frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_rank_strips.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="stain_runs")
    ap.add_argument("--out_dir", default="analysis_out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df, preds = load(args.runs_dir)
    stains = order_stains(df)
    print(f"Folds loaded: {sorted(df['outer_fold'].unique())} | cases: {df['case_id'].nunique()} | "
          f"patches: {len(df)} | stains: {stains}")
    acc = preds["correct"].mean()
    print(f"Pooled accuracy on loaded folds: {acc:.3f} ({int((~preds['correct']).sum())} errors of {len(preds)})")

    sanity_checks(df)
    attention_share_by_stain(df, stains, args.out_dir)
    push_by_stain(df, stains, args.out_dir)
    rank_by_stain(df, stains, args.out_dir)
    print(f"\nSaved figures and tables to {args.out_dir}/")


if __name__ == "__main__":
    main()
