#!/usr/bin/env python3
"""
--------------------------------------------------------------------------------------------
CODED WITH CLAUDE OPUS 5.5
--------------------------------------------------------------------------------------------

Question: the five outer folds pick different hyperparameters. Is that a flat basin
(spread = noise), a ridge (a trade-off between hyperparameters) or a data-dependent
optimum (each data set prefers different settings)? Only the first and second are harmless.

The script simulates the nested CV search on three known loss surfaces and checks that a
diagnostic which uses ONLY the outer training set D_k (its trial history H_k and a few seed
replicates of its best trial) recovers the truth, while "are the five posteriors similar?"
does not.

Model of one inner validation loss (trial t, inner fold j validating on group G_j)
    l_{t,j} = b_{G_j} + f(theta_t - u_{G_j}) + eta_{j}(theta_t; seed)
      f       shared loss surface on the unit square (x = log learning rate, y = log weight decay,
              both rescaled to [0, 1]); f = 0.45 + 0.35 (1 - exp(-q / 0.35)),
              q = 1/2 (theta - theta*)' H (theta - theta*): quadratic near the optimum.
      b_G     group difficulty offset, N(0, 0.03^2). Cancels in paired differences.
      u_G     group-specific shift of the optimum, N(0, tau^2 I). tau > 0 only in the
              data-dependent scenario, so g_j(theta) = f(theta - u_{G_j}) - f(theta).
      eta     seed noise, sd sigma. nested_cv.py uses the SAME seeds for every trial of a study
              (common random numbers), so eta is a smooth random function of theta
              (random Fourier features, correlation length --noise_length); a fresh seed
              gives an independent function. Default --noise_length 0 (independent): small
              changes to a training run decorrelate it about as much as a new seed (Summers &
              Dinneen, ICML 2021). --noise_length 0.1 is the sensitivity check.

Scenarios (semi-axes a_i of the level set {f <= f_min + 0.03}; a_i = sqrt(2 * 0.03 / lambda_i))
    flat        a = (0.35, 0.35)                         tau = 0
    ridge       a = (inf, 0.08), long axis along (1, -1)   tau = 0
                (AdamW decays weights by lr * wd per step, so log lr + log wd = const is a
                natural trade-off direction)
    datadep     a = (0.10, 0.10)                          tau = --tau (default 0.10)

Search, per outer fold k (5 folds, groups A-E, any two training sets share 3 of 4 groups):
    Optuna TPE as in nested_cv.py: 16 scrambled Sobol points enqueued, then TPE with
    n_startup_trials=0, gamma = max(6, ceil(0.15 n)); 40 trials; objective = mean of the four
    inner losses. Then R fresh-seed replicates of the best trial (--replicates, default 3).

Diagnostic for fold k (uses H_k and the replicates only, never the outer test group)
    0. Seed noise: sigma_hat^2 = pooled within-fold variance of the R replicates, df = 4(R - 1).
    1. Near-optimal set S_k: trials whose paired mean difference from the best trial,
       mean_j (l_{t,j} - l_{best,j}), is within 2 SE (SE = sigma_hat sqrt(2/4)), padded to the
       --min_set best trials (default 10). The SE assumes independent noise between the two
       trials; with common seeds (--noise_length > 0) the true SE is smaller, so S_k is wider
       than intended. The crn setting is therefore a sensitivity check, not a calibrated rule.
    2. Shape. GP (Matern-5/2 ARD + white noise) on (theta_t, mean loss); level set
       R_k = {mu_k <= min mu_k + 2 SE}. PCA of R_k gives semi-axes a_1 >= a_2 (uniform ellipse:
       variance along an axis = a^2 / 4). For a quadratic surface a_i = sqrt(2 delta / lambda_i).
       Rule: a_1 < 0.2 -> "sharp"; else a_2 / a_1 < 0.4 -> "ridge"; else "flat".
    3. Data dependence = trial x fold interaction. Two-way layout on S_k (m trials x 4 folds):
           MS_int = sum_{t,j} (l_tj - l_t. - l_.j + l_..)^2 / (3 (m - 1)),
           E MS_int = sigma^2 + sum (g_tj - g_t. - g_.j + g_..)^2 / (3 (m - 1)).
       Fold offsets b_G cancel. Under H0 (g_j = 0, Gaussian homoscedastic independent noise)
           F = MS_int / sigma_hat^2 ~ F(3 (m - 1), 4 (R - 1))   exactly.
       Flag "data-dependent" when p < 0.05. With common seeds and positively correlated noise
       (--noise_length > 0), E MS_int = tr(P K)/(m - 1) < sigma^2 under H0, so the test was
       conservative in this simulation; that is not guaranteed for every correlated-noise process.
       Exactness also survives TPE's adaptive choices and the near-set selection: both use only
       row means, which are independent of the interaction contrasts under Gaussian noise.

Also recorded (for the slides, not used by the diagnostic)
    spread    mean distance of the five selected theta_k from their centroid (the instability)
    regret    test loss of theta_k on the held-out group minus the best achievable test loss
    overlap   similarity of the five GP posteriors p(theta* | H_k) (Thompson samples of the argmin
              on a 41 x 41 grid; mean pairwise histogram overlap on a 10 x 10 grid; 1 = identical)

Usage
    python hparam_instability_sim.py --scenario flat --repeats 100 --outdir results_sim/flat
    python hparam_instability_sim.py --merge results_sim         # tables + figures

Requires numpy, scipy, scikit-learn, matplotlib, optuna (same environment as Presentation 3).
"""

import argparse
import glob
import itertools
import json
import math
import os
import time
import warnings

import numpy as np
import optuna
from scipy.stats import f as f_dist, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

GROUPS = ["A", "B", "C", "D", "E"]
THETA_STAR = np.array([0.5, 0.5])
DELTA0 = 0.03                       # loss tolerance that defines the scenario semi-axes
F_MIN, F_RANGE = 0.45, 0.35
SCENARIOS = {                       # semi-axes (along v1, along v2), v1 direction, data-dependent?
    "flat": ((0.35, 0.35), (1.0, 0.0), False),
    "ridge": ((math.inf, 0.08), (1.0, -1.0), False),
    "datadep": ((0.10, 0.10), (1.0, 0.0), True),
}
LABELS = {"flat": "Flat basin", "ridge": "Ridge", "datadep": "Data-dependent optimum"}
COLORS = {"flat": "#1D9E75", "ridge": "#4E2A84", "datadep": "#D85A30"}
FOLD_COLORS = ["#4E2A84", "#D85A30", "#1D9E75", "#BA7517", "#3B82C4"]
GRID_SAMPLE = np.linspace(0.0, 1.0, 41)     # posterior samples
GRID_FINE = np.linspace(0.0, 1.0, 101)      # level set


# ----------------------------------------------------------------------------
# Loss surface
# ----------------------------------------------------------------------------
def hessian(scenario):
    axes, v1, _ = SCENARIOS[scenario]
    v1 = np.asarray(v1, float) / np.linalg.norm(v1)
    v2 = np.array([-v1[1], v1[0]])
    lam = [0.0 if math.isinf(a) else 2 * DELTA0 / a ** 2 for a in axes]
    return lam[0] * np.outer(v1, v1) + lam[1] * np.outer(v2, v2)


def f_surface(theta, H, shift=np.zeros(2)):
    """f(theta - shift); theta has shape (..., 2)."""
    z = np.asarray(theta, float) - THETA_STAR - shift
    q = 0.5 * np.einsum("...i,ij,...j->...", z, H, z)
    return F_MIN + F_RANGE * (1.0 - np.exp(-q / F_RANGE))


class SeedNoise:
    """Seed noise eta(theta) for one (inner model, seed). Smooth (random Fourier features)
    when length > 0, so nearby trials with the same seed get similar noise; independent per
    call when length == 0."""

    def __init__(self, rng, sigma, length, n_features=300):
        self.rng, self.sigma, self.length = rng, sigma, length
        if length > 0:
            self.w = rng.normal(0.0, 1.0 / length, (n_features, 2))
            self.phase = rng.uniform(0.0, 2 * np.pi, n_features)
            self.scale = sigma * math.sqrt(2.0 / n_features)

    def __call__(self, theta):
        if self.length <= 0:
            return float(self.rng.normal(0.0, self.sigma))
        return float(self.scale * np.cos(self.w @ np.asarray(theta) + self.phase).sum())


def good_set_size(n):                       # as in nested_cv.py
    return max(6, int(math.ceil(0.15 * n)))


# ----------------------------------------------------------------------------
# One outer fold: search, replicates
# ----------------------------------------------------------------------------
def run_search(inner_groups, H, shifts, offsets, noise_fns, n_trials, n_sobol, seed):
    """TPE on the mean of the four inner losses. Returns trial thetas (n, 2) and losses (n, 4)."""
    records = []

    def inner_losses(theta):
        return np.array([offsets[g] + f_surface(theta, H, shifts[g]) + noise_fns[j](theta)
                         for j, g in enumerate(inner_groups)])

    def objective(trial):
        theta = np.array([trial.suggest_float("x", 0.0, 1.0), trial.suggest_float("y", 0.0, 1.0)])
        losses = inner_losses(theta)
        records.append((theta, losses))
        return float(losses.mean())

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=0, gamma=good_set_size)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    for row in qmc.Sobol(2, scramble=True, seed=seed).random(n_sobol):
        study.enqueue_trial({"x": float(row[0]), "y": float(row[1])})
    study.optimize(objective, n_trials=n_trials)
    thetas = np.array([r[0] for r in records])
    losses = np.array([r[1] for r in records])
    return thetas, losses, inner_losses


# ----------------------------------------------------------------------------
# Diagnostic (uses the fold's own trials and replicates only)
# ----------------------------------------------------------------------------
def fit_gp(X, y, rng):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(X.shape[1]), (0.03, 100.0), nu=2.5)
              + WhiteKernel(1e-2, (1e-6, 10.0)))
    return GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=True,
                                    n_restarts_optimizer=3, random_state=rng).fit(X, y)


def level_set_axes(gp, delta):
    """Semi-axes (a1 >= a2), leading direction and mask of {mu <= min mu + delta} on a grid."""
    gx, gy = np.meshgrid(GRID_FINE, GRID_FINE)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    mu = gp.predict(pts)
    inside = mu <= mu.min() + delta
    sel = pts[inside]
    if len(sel) < 3:
        return np.array([0.0, 0.0]), np.array([1.0, 0.0]), inside.reshape(gx.shape)
    vals, vecs = np.linalg.eigh(np.cov(sel.T))
    order = np.argsort(vals)[::-1]
    axes = 2.0 * np.sqrt(np.maximum(vals[order], 0.0))
    return axes, vecs[:, order[0]], inside.reshape(gx.shape)


def classify_shape(axes, long_cut=0.2, ratio_cut=0.4):
    if axes[0] < long_cut:
        return "sharp"
    return "ridge" if axes[1] / max(axes[0], 1e-12) < ratio_cut else "flat"


def posterior_argmin_samples(gp, n_samples, rng):
    """Thompson samples of argmin f from the GP posterior of the noise-free (latent) loss."""
    gx, gy = np.meshgrid(GRID_SAMPLE, GRID_SAMPLE)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    latent = gp.kernel_.k1                      # ConstantKernel * Matern, no white noise
    Ks = latent(pts, gp.X_train_)
    v = np.linalg.solve(gp.L_, Ks.T)
    cov = latent(pts) - v.T @ v
    mean = Ks @ gp.alpha_                        # normalised units; argmin is unchanged by scaling
    chol = np.linalg.cholesky(cov + 1e-8 * np.eye(len(pts)))
    draws = mean[:, None] + chol @ rng.standard_normal((len(pts), n_samples))
    return pts[np.argmin(draws, axis=0)]


def diagnose(thetas, losses, replicate_losses, rng, z=2.0, min_set=10):
    """Part 1 diagnostic for one outer fold, from its own trial history only.

    thetas (n, d), losses (n, 4) = inner validation losses of each trial,
    replicate_losses (R, 4) = the best trial retrained with R fresh seeds.
    """
    mean_loss = losses.mean(axis=1)
    best = int(np.argmin(mean_loss))
    R = replicate_losses.shape[0]
    # seed-noise variance of one inner loss: pooled within-fold variance, df = 4 (R - 1)
    sigma2 = float(replicate_losses.var(axis=0, ddof=1).mean())
    df_noise = 4 * (R - 1)
    se = math.sqrt(sigma2 * 2.0 / 4.0)            # sd of a difference of two 4-fold means

    # 1. near-optimal set: paired mean difference within z SE of the best, at least min_set trials
    dbar = (losses - losses[best]).mean(axis=1)
    near = set(np.flatnonzero(dbar <= z * se)) | set(np.argsort(mean_loss)[:min_set])
    near = np.array(sorted(near))

    # 3. data dependence = trial x fold interaction (two-way layout, trials in the near set)
    Y = losses[near]
    resid = Y - Y.mean(axis=1, keepdims=True) - Y.mean(axis=0, keepdims=True) + Y.mean()
    df_int = (len(near) - 1) * (Y.shape[1] - 1)
    ms_int = float((resid ** 2).sum() / df_int)
    F = ms_int / sigma2
    p = float(f_dist.sf(F, df_int, df_noise))

    # 2. shape of the near-optimal region from the GP posterior mean
    gp = fit_gp(thetas, mean_loss, rng)
    axes, direction, mask = level_set_axes(gp, z * se)
    return {
        "best": best, "theta_best": thetas[best], "near": near, "sigma2_hat": sigma2,
        "F": F, "p": p, "df": (df_int, df_noise), "flag_datadep": p < 0.05,
        "excess_var": ms_int - sigma2,
        "axes": axes, "direction": direction, "shape": classify_shape(axes),
        "gp": gp, "mask": mask,
    }


def histogram_overlap(samples_a, samples_b, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    ha, _, _ = np.histogram2d(samples_a[:, 0], samples_a[:, 1], [edges, edges])
    hb, _, _ = np.histogram2d(samples_b[:, 0], samples_b[:, 1], [edges, edges])
    return float(np.minimum(ha / ha.sum(), hb / hb.sum()).sum())


# ----------------------------------------------------------------------------
# One repeat = one full nested CV (5 outer folds) on a fresh draw of groups and noise
# ----------------------------------------------------------------------------
def run_repeat(scenario, r, args):
    rng = np.random.RandomState(1000 * (list(SCENARIOS).index(scenario) + 1) + r)
    H = hessian(scenario)
    datadep = SCENARIOS[scenario][2]
    shifts = {g: (rng.normal(0.0, args.tau, 2) if datadep else np.zeros(2)) for g in GROUPS}
    offsets = {g: rng.normal(0.0, 0.03) for g in GROUPS}

    rows, examples, post = [], [], []
    for k, outer in enumerate(GROUPS):
        inner = [g for g in GROUPS if g != outer]
        noise = [SeedNoise(rng, args.sigma, args.noise_length) for _ in inner]
        thetas, losses, _ = run_search(inner, H, shifts, offsets, noise,
                                       args.n_trials, args.n_sobol, seed=10_000 * r + k)
        best = int(np.argmin(losses.mean(axis=1)))
        reps = []
        for _ in range(args.replicates):                       # fresh seeds, same inner splits
            fresh = [SeedNoise(rng, args.sigma, args.noise_length) for _ in inner]
            reps.append([offsets[g] + f_surface(thetas[best], H, shifts[g]) + fresh[j](thetas[best])
                         for j, g in enumerate(inner)])
        diag = diagnose(thetas, losses, np.array(reps), rng, min_set=args.min_set)

        # Not available to the diagnostic: the held-out group's own optimum
        test_curve = f_surface(np.stack(np.meshgrid(GRID_FINE, GRID_FINE), -1), H, shifts[outer])
        regret = float(f_surface(diag["theta_best"], H, shifts[outer]) - test_curve.min())
        samples = posterior_argmin_samples(diag["gp"], args.posterior_samples, rng)
        post.append(samples)
        rows.append({
            "scenario": scenario, "repeat": r, "outer": outer,
            "theta_x": float(diag["theta_best"][0]), "theta_y": float(diag["theta_best"][1]),
            "shape": diag["shape"], "a1": float(diag["axes"][0]), "a2": float(diag["axes"][1]),
            "dir_x": float(diag["direction"][0]), "dir_y": float(diag["direction"][1]),
            "near_size": int(len(diag["near"])), "sigma_hat": math.sqrt(diag["sigma2_hat"]),
            "F": diag["F"], "df_int": diag["df"][0], "df_noise": diag["df"][1], "p": diag["p"], "flag_datadep": bool(diag["flag_datadep"]),
            "excess_var": diag["excess_var"], "regret": regret,
        })
        if r == 0:
            examples.append({"thetas": thetas, "losses": losses, "near": diag["near"],
                             "best": diag["best"], "mask": diag["mask"], "samples": samples,
                             "shift_mean": np.mean([shifts[g] for g in inner], axis=0)})

    sel = np.array([[row["theta_x"], row["theta_y"]] for row in rows])
    spread = float(np.linalg.norm(sel - sel.mean(axis=0), axis=1).mean())
    overlap = float(np.mean([histogram_overlap(a, b) for a, b in itertools.combinations(post, 2)]))
    for row in rows:
        row["spread"], row["posterior_overlap"] = spread, overlap
    return rows, examples


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
EXPECTED = {"flat": ("flat", False), "ridge": ("ridge", False), "datadep": ("sharp", True)}


def correct(row):
    """Both parts of the verdict right: shape and data-dependence flag."""
    shape, flag = EXPECTED[row["scenario"]]
    return row["shape"] == shape and bool(row["flag_datadep"]) == flag


def summarise(rows):
    n = len(rows)
    shapes = {s: sum(r["shape"] == s for r in rows) / n for s in ("sharp", "flat", "ridge")}
    by_rep = {}
    for r in rows:
        by_rep[r["repeat"]] = (r["spread"], r["posterior_overlap"])
    spreads = np.array([v[0] for v in by_rep.values()])
    overlaps = np.array([v[1] for v in by_rep.values()])
    return {
        "n_folds": n, "n_repeats": len(by_rep), "shape_share": shapes,
        "flag_datadep_rate": float(np.mean([r["flag_datadep"] for r in rows])),
        "median_p": float(np.median([r["p"] for r in rows])),
        "mean_F": float(np.mean([r["F"] for r in rows])),
        "correct_rate": float(np.mean([correct(r) for r in rows])),
        "mean_regret": float(np.mean([r["regret"] for r in rows])),
        "median_regret": float(np.median([r["regret"] for r in rows])),
        "mean_spread": float(spreads.mean()),
        "mean_posterior_overlap": float(overlaps.mean()),
        "mean_axes": [float(np.mean([r["a1"] for r in rows])), float(np.mean([r["a2"] for r in rows]))],
        "mean_sigma_hat": float(np.mean([r["sigma_hat"] for r in rows])),
    }


def write_csv(rows, path):
    keys = list(rows[0].keys())
    with open(path, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")


def run_scenario(scenario, args):
    os.makedirs(args.outdir, exist_ok=True)
    rows, examples = [], None
    t0 = time.time()
    for r in range(args.repeats):
        rep_rows, rep_examples = run_repeat(scenario, r, args)
        rows.extend(rep_rows)
        if r == 0:
            examples = rep_examples
        if (r + 1) % 10 == 0 or r == 0:
            print(f"[{scenario}] repeat {r + 1}/{args.repeats}  {time.time() - t0:.0f}s", flush=True)
    write_csv(rows, os.path.join(args.outdir, "per_fold.csv"))
    np.savez_compressed(
        os.path.join(args.outdir, "example.npz"),
        **{f"{key}_{k}": np.asarray(ex[key]) for k, ex in enumerate(examples) for key in ex})
    summary = {"scenario": scenario, "settings": vars(args).copy(), "summary": summarise(rows)}
    summary["settings"].pop("merge", None)
    with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print_table({scenario: summary["summary"]})


def print_table(summaries):
    head = (f"{'scenario':<10}{'sharp':>7}{'flat':>7}{'ridge':>7}{'flag DD':>9}{'median p':>10}"
            f"{'correct':>9}{'spread':>8}{'regret':>8}{'post. overlap':>15}")
    print(head)
    print("-" * len(head))
    for name, s in summaries.items():
        sh = s["shape_share"]
        print(f"{name:<10}{sh['sharp']:>7.2f}{sh['flat']:>7.2f}{sh['ridge']:>7.2f}"
              f"{s['flag_datadep_rate']:>9.2f}{s['median_p']:>10.3f}{s['correct_rate']:>9.2f}"
              f"{s['mean_spread']:>8.3f}"
              f"{s['mean_regret']:>8.3f}{s['mean_posterior_overlap']:>15.2f}")


# ----------------------------------------------------------------------------
# Figures (merge step)
# ----------------------------------------------------------------------------
def load_example(directory, k=0):
    data = np.load(os.path.join(directory, "example.npz"))
    return {key.rsplit("_", 1)[0]: data[key] for key in data.files if key.endswith(f"_{k}")}


def plot_shapes(dirs, path):
    fig, axs = plt.subplots(1, len(dirs), figsize=(4.2 * len(dirs), 4.2))
    gx, gy = np.meshgrid(GRID_FINE, GRID_FINE)
    pts = np.stack([gx, gy], -1)
    for ax, (name, directory) in zip(np.atleast_1d(axs), dirs.items()):
        ex = load_example(directory)
        H = hessian(name)
        surface = f_surface(pts, H, ex["shift_mean"])
        ax.contourf(gx, gy, surface, levels=12, cmap="Greys_r", alpha=0.55)
        ax.contour(gx, gy, ex["mask"].astype(float), levels=[0.5], colors=COLORS[name], linewidths=2)
        th = ex["thetas"]
        ax.scatter(th[:, 0], th[:, 1], s=14, c="white", edgecolors="#555555", linewidths=0.6, zorder=3)
        near = ex["near"].astype(int)
        ax.scatter(th[near, 0], th[near, 1], s=30, c=COLORS[name], edgecolors="black",
                   linewidths=0.5, zorder=4)
        b = int(ex["best"])
        ax.scatter(th[b, 0], th[b, 1], s=160, marker="*", c="gold", edgecolors="black", zorder=5)
        ax.set_title(LABELS[name], fontsize=13)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
        ax.set_xlabel("log learning rate (scaled)")
        ax.set_ylabel("log weight decay (scaled)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_posteriors(dirs, summaries, path):
    fig, axs = plt.subplots(1, len(dirs), figsize=(4.2 * len(dirs), 4.4))
    for ax, (name, directory) in zip(np.atleast_1d(axs), dirs.items()):
        for k in range(len(GROUPS)):
            s = load_example(directory, k)["samples"]
            jitter = np.random.RandomState(k).normal(0, 0.006, s.shape)
            ax.scatter(s[:, 0] + jitter[:, 0], s[:, 1] + jitter[:, 1], s=8, alpha=0.35,
                       c=FOLD_COLORS[k], label=f"D without {GROUPS[k]}")
        ov = summaries[name]["mean_posterior_overlap"]
        ax.set_title(f"{LABELS[name]}\noverlap = {ov:.2f}", fontsize=12)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
        ax.set_xlabel("log learning rate (scaled)")
        ax.set_ylabel("log weight decay (scaled)")
    np.atleast_1d(axs)[-1].legend(loc="upper right", fontsize=7, markerscale=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_decision(summaries, rows_by, path):
    names = list(summaries)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(names))
    rates = [summaries[n]["flag_datadep_rate"] for n in names]
    axs[0].bar(x, rates, color=[COLORS[n] for n in names])
    axs[0].axhline(0.05, color="black", ls="--", lw=1)
    axs[0].text(len(names) - 0.58, 0.058, "5% level", ha="left", va="bottom", fontsize=9)
    axs[0].set_xlim(-0.6, len(names) - 0.6 + 0.55)
    for xi, v in zip(x, rates):
        axs[0].text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=11)
    axs[0].set_ylim(0, 1.08)
    axs[0].set_ylabel("share of outer folds flagged")
    axs[0].set_title("Interaction test flags data dependence")
    data = [[r["regret"] for r in rows_by[n]] for n in names]
    bp = axs[1].boxplot(data, positions=x, widths=0.55, patch_artist=True, showfliers=False)
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(COLORS[n]), patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    axs[1].set_ylabel("test-loss regret of the selected setting")
    axs[1].set_title("Only data dependence costs test loss")
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[n].replace(" optimum", "\noptimum") for n in names])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def read_csv(path):
    with open(path) as fh:
        keys = fh.readline().strip().split(",")
        out = []
        for line in fh:
            vals = line.strip().split(",")
            row = {}
            for k, v in zip(keys, vals):
                if v in ("True", "False"):
                    row[k] = v == "True"
                else:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            out.append(row)
    return out


def merge(root):
    dirs, summaries, rows_by = {}, {}, {}
    for name in SCENARIOS:
        directory = os.path.join(root, name)
        if not os.path.exists(os.path.join(directory, "summary.json")):
            print(f"missing {directory}; skipped")
            continue
        dirs[name] = directory
        with open(os.path.join(directory, "summary.json")) as fh:
            summaries[name] = json.load(fh)["summary"]
        rows_by[name] = read_csv(os.path.join(directory, "per_fold.csv"))
    print_table(summaries)
    with open(os.path.join(root, "summary_all.json"), "w") as fh:
        json.dump(summaries, fh, indent=2)
    plot_shapes(dirs, os.path.join(root, "fig_p1_shapes.png"))
    plot_posteriors(dirs, summaries, os.path.join(root, "fig_p1_posteriors.png"))
    plot_decision(summaries, rows_by, os.path.join(root, "fig_p1_decision.png"))
    print(f"figures written to {root}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS))
    ap.add_argument("--repeats", type=int, default=100, help="full nested CVs per scenario")
    ap.add_argument("--n_trials", type=int, default=40)
    ap.add_argument("--n_sobol", type=int, default=16)
    ap.add_argument("--replicates", type=int, default=3, help="fresh-seed reruns of the best trial")
    ap.add_argument("--sigma", type=float, default=0.02, help="seed-noise sd of one inner loss")
    ap.add_argument("--noise_length", type=float, default=0.0,
                    help="correlation length of the seed noise across trials (0 = independent)")
    ap.add_argument("--tau", type=float, default=0.10, help="sd of the group shifts (datadep only)")
    ap.add_argument("--min_set", type=int, default=10, help="near-optimal set has at least this many trials")
    ap.add_argument("--posterior_samples", type=int, default=200)
    ap.add_argument("--outdir", default="results_sim")
    ap.add_argument("--merge", metavar="ROOT", help="combine ROOT/<scenario>/ into tables and figures")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge)
    elif args.scenario:
        run_scenario(args.scenario, args)
    else:
        ap.error("give --scenario or --merge")


if __name__ == "__main__":
    main()
