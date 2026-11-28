"""Part 5: 95% intervals for Pe, and their coverage measured over repeated noise realisations.

Three interval methods on the same realisations (fixed 2026-11-28, before the first run):
  A  init-only deep ensemble: M_A = 5 inverse PINNs on the same data, different init seeds
     (Lakshminarayanan et al. 2017); interval mean +/- 1.96 sd.
  B  perturbed-data ensemble: M_B = 10 inverse PINNs, member m trained on the data plus fresh
     N(0, sigma^2) noise and init seed m (randomise-then-optimise, Bardsley et al. 2014,
     SIAM J. Sci. Comput. 36, A1895); interval mean +/- 1.96 sd.
  C  weighted nonlinear least squares with known sigma: Pe_NLS +/- 1.96 SE (classical reference).
  Coverage = share of N = 50 realisations whose interval contains Pe = 10, with a Wilson 95% interval.

Predictions written before the run (reported whatever the outcome; no tuning after seeing them):
  A under-covers badly: its spread reflects optimisation from different starts on one dataset,
    not the noise in the data, and this problem has a single well-defined optimum;
  B and C give coverage compatible with 0.95 (Wilson interval contains 0.95); B may sit a little
    low because sd is estimated from 10 members.
  If C fails, suspect the data generation or the reference itself before anything else.

v1 outcome (realisations 0-49): A 6/50, B 44/50 (Wilson [0.762, 0.944]), C 47/50. A and C as
predicted; B's Wilson interval excludes 0.95, so the prediction for B was not met.

Addendum v2 (2026-11-28, post-hoc, written after the v1 result and before the v2 run):
  Explanation proposed for B: mean +/- 1.96 sd with M = 10 members ignores two finite-ensemble effects,
  the sampling error of sd (9 degrees of freedom) and the scatter of the ensemble mean itself. For an
  ideal perturbed-data ensemble (linear-Gaussian case) the expected coverage of that interval is
  P(|t_9| <= 1.96 / sqrt(1 + 1/M)) = 0.906, consistent with 44/50.
  Corrected interval (standard prediction interval for one further draw):
      mean +/- t_{0.975, M-1} * sqrt(1 + 1/M) * sd   (= 2.373 sd for M = 10).
  Because this correction was chosen after seeing v1, it is tested on realisations not yet used:
  r = 50-99 (noise seeds 1050-1099). Predictions for v2: B with the corrected interval gives a Wilson
  interval that contains 0.95; B with the plain interval sits near 0.91; C contains 0.95.
  v1 results stay on record unchanged.

Usage
    python run_uq.py --n-real 2 --outdir results/part5_uq_trial --workers 6     # timing trial
    python run_uq.py --outdir results/part5_uq_v1 --workers 6                    # v1 full run
    python run_uq.py --first-real 50 --methods rml,nls --outdir results/part5_uq_v2_confirm --workers 6
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import time

import numpy as np
from scipy import stats

from common import prepare_outdir, write_json, write_manifest
from benchmark import N_OBS, PE_TRUE, SIGMA, make_observations, nls_fit, wilson_interval
from inverse import INVERSE_SCHEDULE, N_COL, uq_job

Z = 1.959964


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-real", type=int, default=50)
    ap.add_argument("--first-real", type=int, default=0)
    ap.add_argument("--methods", default="init,rml,nls", help="comma list from init, rml, nls")
    ap.add_argument("--m-init", type=int, default=5)
    ap.add_argument("--m-rml", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = prepare_outdir(args.outdir, args.overwrite)
    write_manifest(out, {**vars(args), "pe_true": PE_TRUE, "n_obs": N_OBS, "sigma": SIGMA,
                         "schedule": INVERSE_SCHEDULE, "n_col": N_COL, "z": Z})

    methods = [m.strip() for m in args.methods.split(",")]
    reals = list(range(args.first_real, args.first_real + args.n_real))
    sizes = {"init": args.m_init, "rml": args.m_rml}
    ens = [m for m in ("init", "rml") if m in methods]
    jobs = [(meth, r, m) for meth in ens for r in reals for m in range(sizes[meth])]
    print(f"{len(jobs)} trainings on {args.workers} workers")
    t0 = time.perf_counter()
    results = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(uq_job, jobs, chunksize=1), 1):
            results.append(res)
            if k % 25 == 0 or k == len(jobs):
                el = time.perf_counter() - t0
                print(f"  {k}/{len(jobs)} done, {el:.0f} s elapsed, about {el / k * (len(jobs) - k):.0f} s left",
                      flush=True)
    secs = time.perf_counter() - t0

    with open(out / "members.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "realisation", "member", "pe_hat"])
        w.writeheader()
        w.writerows(sorted(results, key=lambda d: (d["method"], d["realisation"], d["member"])))

    rows = []
    for r in reals:
        row = {"realisation": r}
        for method in ens:
            v = np.array([d["pe_hat"] for d in results if d["method"] == method and d["realisation"] == r])
            mu, sd, m = float(v.mean()), float(v.std(ddof=1)), len(v)
            k_corr = float(stats.t.ppf(0.975, m - 1) * np.sqrt(1.0 + 1.0 / m))
            row.update({f"{method}_mean": mu, f"{method}_sd": sd,
                        f"{method}_covered": bool(abs(mu - PE_TRUE) <= Z * sd),
                        f"{method}_corr_covered": bool(abs(mu - PE_TRUE) <= k_corr * sd)})
        if "nls" in methods:
            x, y = make_observations(PE_TRUE, N_OBS, SIGMA, 1000 + r)
            pe_nls, se_nls = nls_fit(x, y, SIGMA)
            row.update({"nls_pe": pe_nls, "nls_se": se_nls,
                        "nls_covered": bool(abs(pe_nls - PE_TRUE) <= Z * se_nls)})
        rows.append(row)

    with open(out / "realisations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    print("\nmethod                                      coverage   Wilson 95%          median half-width")
    lines = []
    for meth, label in (("init", "A init-only ensemble (M=%d)" % args.m_init),
                        ("rml", "B perturbed-data ensemble (M=%d)" % args.m_rml)):
        if meth in ens:
            m = sizes[meth]
            k_corr = float(stats.t.ppf(0.975, m - 1) * np.sqrt(1.0 + 1.0 / m))
            lines.append((meth, label + " plain", f"{meth}_covered", f"{meth}_sd", Z))
            lines.append((meth + "_corr", label + " corrected", f"{meth}_corr_covered", f"{meth}_sd", k_corr))
    if "nls" in methods:
        lines.append(("nls", "C least squares", "nls_covered", "nls_se", Z))
    for key, label, cov, width, mult in lines:
        k = sum(row[cov] for row in rows)
        lo, hi = wilson_interval(k, len(rows))
        hw = float(np.median([mult * row[width] for row in rows]))
        summary[key] = {"covered": k, "n": len(rows), "coverage": k / len(rows), "wilson": [lo, hi],
                        "median_half_width": hw, "contains_0.95": lo <= 0.95 <= hi}
        print(f"{label:43s} {k:3d}/{len(rows):<3d}    [{lo:.3f}, {hi:.3f}]     {hw:.4f}")
    print(f"\ntime {secs:.0f} s")
    write_json(out / "uq_summary.json", {"summary": summary, "seconds": secs,
                                         "realisations": [reals[0], reals[-1]]})
    print(f"Written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
