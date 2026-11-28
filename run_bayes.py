"""Part 6: Bayesian posterior for Pe, checked three ways.

Rules and predictions fixed 2026-11-28, before the first run (not to be moved after seeing results):

Design: the same data as part 5 (Pe = 10, 20 points, sigma = 0.02, realisations 0-99 = noise seeds
1000-1099). Priors: Pe log-uniform on [1, 100] (main); Pe uniform on [1, 100] (sensitivity);
sigma, when unknown, log-uniform on [0.001, 1]. Sampler: 4 chains started from the prior, 3000
warm-up and 5000 kept iterations each. Variants:
  V1  sigma known,   Pe log-uniform   (main)
  V2  sigma known,   Pe uniform       (prior sensitivity)
  V3  sigma unknown, Pe log-uniform   (realistic: noise level not known in advance)

R1 convergence, every fit: rank-normalised split-R-hat < 1.01 and bulk ESS > 400 for every parameter
   (Vehtari et al. 2021). Fits that fail are counted and reported, never dropped.
R2 agreement with the exact grid posterior, every realisation, V1 and V3:
   |mean_MCMC - mean_grid| < 4 MCSE and both 95% interval ends within 0.1 posterior sd of the grid.
   Rule: at least 95% of realisations pass, per variant.
R3 simulation-based calibration (V1 model; Talts et al. 2018): 500 data sets, each with Pe drawn from
   the prior; rank of the true log Pe among 99 thinned posterior draws; 20 bins of 5 ranks.
   Rule: chi-square test of uniformity, p > 0.01.
R4 coverage of the 95% credible interval at Pe = 10 over realisations 0-99 (no pass mark).
   Predictions: V1, V2 and V3 all give Wilson intervals that contain 0.95 (the problem is close to
   linear and the data dominate the prior); the exact grid interval for V1 covers the same
   realisations as the MCMC interval in at least 98 of 100; V2 interval ends differ from V1 by
   less than 0.1 posterior sd in the median realisation.

v1 outcome (realisations 0-99): R1 pass (all fits); R2 FAIL for V3 (92/100; V1 98/100); R3 pass
(p = 0.94); R4 as predicted (V1 95, V2 94, V3 93 of 100; grid and MCMC same verdict 100/100; prior shift
0.066 sd). v1 stays on record unchanged.

Diagnosis (diag_part6.py, 2026-11-28): the V3 disagreements are Monte Carlo error. Across all 100
realisations they are centred on zero with mixed signs and a spread equal to the predicted Monte Carlo
sd of an interval end (0.040-0.058 against 0.056 sd); refining the grid moved the interval ends by 0.0000 sd;
with 10 times more draws the failed cases shrank from up to 0.108 sd to at most 0.038 sd (RMS 0.019 sd,
predicted 0.018). The v1 rule fixed a 0.1 sd tolerance without enough draws to meet it in two dimensions.

Addendum v2 (2026-11-28, post-hoc, written after the diagnosis and before the v2 run):
  The accuracy target (0.1 posterior sd) is kept; the draws are increased so that the Monte Carlo sd of
  an interval end is at most a quarter of it: bulk ESS >= (2.67 / 0.025)^2, about 11,400, which for V3
  needs about 25,000 kept draws per chain. v2: V1 and V3 with --n-keep 25000 on realisations 100-199
  (noise seeds 1100-1199, not used before). Also simulation-based calibration of the two-parameter
  model V3 (300 data sets; Pe and sigma both drawn from their priors; ranks of log Pe and of log sigma,
  each tested at p > 0.005, i.e. 0.01 shared between the two tests).
  Predictions: R1 all fits pass; R2 V1 and V3 at least 95/100 each; R3 both V3 rank tests pass;
  R4 V1 and V3 Wilson intervals contain 0.95.

Usage
    python run_bayes.py --outdir results/part6_bayes_v1
    python run_bayes.py --first-real 100 --variants V1,V3 --n-keep 25000 --sbc-variant V3 --n-sbc 300 \
        --outdir results/part6_bayes_v2
    python run_bayes.py --quick --outdir /tmp/part6_smoke      # small smoke test, not a result
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
from scipy import stats

from bayes import PE_BOUNDS, SIGMA_BOUNDS, Model, fit, forward, grid_posterior, sbc_rank
from benchmark import N_OBS, PE_TRUE, SIGMA, make_observations, wilson_interval
from common import prepare_outdir, write_json, write_manifest

RHAT_MAX, ESS_MIN = 1.01, 400.0
VARIANTS = {"V1": dict(sigma=SIGMA, prior_pe="loguniform"),
            "V2": dict(sigma=SIGMA, prior_pe="uniform"),
            "V3": dict(sigma=None, prior_pe="loguniform")}


def coverage_block(rows, key):
    k = sum(r[key] for r in rows)
    lo, hi = wilson_interval(k, len(rows))
    return {"covered": k, "n": len(rows), "coverage": k / len(rows), "wilson": [lo, hi],
            "contains_0.95": lo <= 0.95 <= hi}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-real", type=int, default=100)
    ap.add_argument("--n-sbc", type=int, default=500)
    ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--first-real", type=int, default=0)
    ap.add_argument("--variants", default="V1,V2,V3")
    ap.add_argument("--n-keep", type=int, default=5000)
    ap.add_argument("--sbc-variant", default="V1", choices=["V1", "V3"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 5 realisations, 40 SBC data sets")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.n_real, args.n_sbc = 5, 40
    out = prepare_outdir(args.outdir, args.overwrite)
    write_manifest(out, {**vars(args), "pe_true": PE_TRUE, "n_obs": N_OBS, "sigma": SIGMA,
                         "pe_bounds": PE_BOUNDS, "rhat_max": RHAT_MAX, "ess_min": ESS_MIN,
                         "variants": {k: {**v, "sigma": v["sigma"]} for k, v in VARIANTS.items()}})
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    variants = {k: VARIANTS[k] for k in args.variants.split(",")}
    reals = list(range(args.first_real, args.first_real + args.n_real))

    # ---- R1, R2, R4 on the chosen realisations
    rows, fig_data = [], {}
    for r in reals:
        x, y = make_observations(PE_TRUE, N_OBS, SIGMA, 1000 + r)
        row = {"realisation": r}
        for name, kw in variants.items():
            model = Model(x, y, **kw)
            f = fit(model, rng, n_keep=args.n_keep)
            g = grid_posterior(model)
            gq = (g.quantile_pe(0.025), g.quantile_pe(0.975))
            gmean, gsd = g.mean_pe(), g.sd_pe()
            row.update({
                f"{name}_mean": f["mean"], f"{name}_sd": f["sd"], f"{name}_q025": f["q025"], f"{name}_q975": f["q975"],
                f"{name}_rhat": f["rhat"], f"{name}_ess_bulk": f["ess_bulk"],
                f"{name}_converged": bool(f["rhat"] < RHAT_MAX and f["ess_bulk"] > ESS_MIN),
                f"{name}_grid_mean": gmean, f"{name}_grid_sd": gsd,
                f"{name}_grid_q025": gq[0], f"{name}_grid_q975": gq[1],
                f"{name}_agree": bool(abs(f["mean"] - gmean) < 4 * f["mcse_mean"]
                                      and abs(f["q025"] - gq[0]) < 0.1 * gsd
                                      and abs(f["q975"] - gq[1]) < 0.1 * gsd),
                f"{name}_covered": bool(f["q025"] <= PE_TRUE <= f["q975"]),
                f"{name}_grid_covered": bool(gq[0] <= PE_TRUE <= gq[1]),
            })
            if r == reals[0]:
                fig_data[name] = (np.exp(f["draws_theta"]).ravel(), g)
        rows.append(row)
        k = len(rows)
        if k % 10 == 0 or k == len(reals):
            print(f"  realisations: {k}/{len(reals)} done, {time.perf_counter() - t0:.0f} s", flush=True)

    with open(out / "realisations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- R3 simulation-based calibration (all parameters drawn from their priors)
    x = np.linspace(0.0, 1.0, N_OBS + 2)[1:-1]
    lo, hi = np.log(PE_BOUNDS)
    slo, shi = np.log(SIGMA_BOUNDS)
    sbc_kw = VARIANTS[args.sbc_variant]
    two = sbc_kw["sigma"] is None
    ranks, ranks_s, sbc_conv = [], [], 0
    for i in range(args.n_sbc):
        th_true = rng.uniform(lo, hi)
        s_true = rng.uniform(slo, shi) if two else np.log(SIGMA)
        y = forward(x, np.array([np.exp(th_true)]))[0] + np.exp(s_true) * rng.standard_normal(N_OBS)
        f = fit(Model(x, y, **sbc_kw), rng)
        sbc_conv += int(f["rhat"] < RHAT_MAX and f["ess_bulk"] > ESS_MIN)
        ranks.append(sbc_rank(th_true, f["draws_theta"]))
        if two:
            ranks_s.append(sbc_rank(s_true, f["draws"][:, :, 1]))
        if (i + 1) % 50 == 0 or i + 1 == args.n_sbc:
            print(f"  SBC: {i + 1}/{args.n_sbc} done, {time.perf_counter() - t0:.0f} s", flush=True)
    alpha = 0.005 if two else 0.01
    sbc = {}
    for label, rk in (("log_pe", ranks), ("log_sigma", ranks_s)):
        if not rk:
            continue
        counts = np.bincount(np.array(rk) // 5, minlength=20)
        chi2, pv = stats.chisquare(counts)
        sbc[label] = {"chi2": float(chi2), "p": float(pv), "bins": counts.tolist(), "pass": bool(pv > alpha)}
    np.savetxt(out / "sbc_ranks.csv", np.column_stack([ranks] + ([ranks_s] if two else [])).astype(int), fmt="%d",
               delimiter=",", header="rank_log_pe" + (",rank_log_sigma" if two else ""), comments="")

    # ---- summary
    n = len(rows)
    r2_vars = [v for v in ("V1", "V3") if v in variants]
    summ = {"realisations": [reals[0], reals[-1]], "n_keep": args.n_keep, "sbc_variant": args.sbc_variant,
            "R1_converged": {k: sum(r[f"{k}_converged"] for r in rows) for k in variants},
            "R1_sbc_converged": sbc_conv,
            "R2_agree": {k: sum(r[f"{k}_agree"] for r in rows) for k in r2_vars},
            "R3": {**sbc, "alpha_each": alpha, "pass": all(v["pass"] for v in sbc.values())},
            "R4": {k: coverage_block(rows, f"{k}_covered") for k in variants},
            "median_half_width": {k: float(np.median([(r[f"{k}_q975"] - r[f"{k}_q025"]) / 2 for r in rows]))
                                  for k in variants}}
    if "V1" in variants:
        summ["R4_grid_V1"] = coverage_block(rows, "V1_grid_covered")
        summ["R4_same_verdict_V1_mcmc_vs_grid"] = sum(r["V1_covered"] == r["V1_grid_covered"] for r in rows)
    if "V1" in variants and "V2" in variants:
        summ["R4_prior_shift_in_sd"] = float(np.median([max(abs(r["V2_q025"] - r["V1_q025"]),
                                                            abs(r["V2_q975"] - r["V1_q975"])) / r["V1_grid_sd"]
                                                        for r in rows]))
    summ["R2_pass"] = bool(all(v >= 0.95 * n for v in summ["R2_agree"].values()))
    summ["seconds"] = time.perf_counter() - t0
    write_json(out / "bayes_summary.json", summ)

    print(f"\nR1 convergence (R-hat < {RHAT_MAX}, bulk ESS > {ESS_MIN:.0f}):",
          ", ".join(f"{k} {v}/{n}" for k, v in summ["R1_converged"].items()), f"| SBC {sbc_conv}/{args.n_sbc}")
    print("R2 agreement with exact grid posterior:", ", ".join(f"{k} {v}/{n}" for k, v in summ["R2_agree"].items()),
          f"-> {'PASS' if summ['R2_pass'] else 'FAIL'} (rule: at least 95% each)")
    for label, v in sbc.items():
        print(f"R3 SBC ({args.sbc_variant}, {label}): chi2 = {v['chi2']:.1f} on 19 df, p = {v['p']:.3f} -> "
              f"{'PASS' if v['pass'] else 'FAIL'} (rule p > {alpha})")
        print(f"   rank counts in 20 bins: {v['bins']}")
    print(f"R4 coverage of 95% credible intervals at Pe = {PE_TRUE:g}:")
    for k in variants:
        c = summ["R4"][k]
        print(f"   {k}: {c['covered']}/{n}  Wilson [{c['wilson'][0]:.3f}, {c['wilson'][1]:.3f}]  "
              f"contains 0.95: {'yes' if c['contains_0.95'] else 'no'}  median half-width {summ['median_half_width'][k]:.4f}")
    if "R4_grid_V1" in summ:
        cg = summ["R4_grid_V1"]
        print(f"   V1 exact grid interval: {cg['covered']}/{n}; same verdict as MCMC in "
              f"{summ['R4_same_verdict_V1_mcmc_vs_grid']}/{n}")
    if "R4_prior_shift_in_sd" in summ:
        print(f"   prior sensitivity (V2 vs V1), median shift of interval ends: {summ['R4_prior_shift_in_sd']:.3f} posterior sd")
    print(f"time {summ['seconds']:.0f} s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        panels = [v for v in ("V1", "V3") if v in fig_data]
        fig, axs = plt.subplots(1, len(panels) + 1, figsize=(4.4 * (len(panels) + 1), 3.8))
        for ax, name in zip(axs, panels):
            pe_draws, g = fig_data[name]
            ax.hist(pe_draws, bins=80, density=True, alpha=0.5, label="MCMC draws")
            ax.plot(np.exp(g.theta), g.dens / np.exp(g.theta), "k-", lw=1.2, label="exact (grid)")
            ax.axvline(PE_TRUE, color="r", ls="--", lw=1, label="true Pe")
            ax.set_xlim(np.quantile(pe_draws, [0.0005, 0.9995]) + np.array([-0.2, 0.2]))
            ax.set_xlabel("Pe")
            ax.set_title(f"Posterior, realisation {reals[0]}, {'sigma known' if name == 'V1' else 'sigma unknown'} ({name})")
            ax.legend(fontsize=8)
        v = sbc["log_pe"]
        axs[-1].bar(np.arange(20), v["bins"], width=0.9)
        axs[-1].axhline(args.n_sbc / 20, color="k", lw=1)
        axs[-1].set_xlabel("rank bin (5 ranks each)")
        axs[-1].set_title(f"SBC ranks of log Pe ({args.sbc_variant}), {args.n_sbc} sets, p = {v['p']:.2f}")
        fig.tight_layout()
        fig.savefig(out / "part6_bayes.png", dpi=130)
        print(f"Figure: {out}/part6_bayes.png")
    except ImportError:
        print("matplotlib not available: no figure")
    print(f"Written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
