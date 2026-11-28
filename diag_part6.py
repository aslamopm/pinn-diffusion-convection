"""Diagnostic for the part 6 R2 failure (V3: 92/100 against the 95% rule). Writes nothing to results/.

Question: are the V3 disagreements with the grid Monte Carlo error (expected to shrink as 1/sqrt(draws)),
grid error (expected to change when the grid is refined) or a sampler bias (expected to persist and to
show one sign across realisations)?

Usage
    python diag_part6.py results/part6_bayes_v1
"""
from __future__ import annotations

import csv
import math
import sys

import numpy as np

from bayes import Model, fit, grid_posterior
from benchmark import N_OBS, PE_TRUE, SIGMA, make_observations

Z = 1.959964
PHI_Z = math.exp(-0.5 * Z * Z) / math.sqrt(2 * math.pi)
K_Q = math.sqrt(0.025 * 0.975) / PHI_Z     # normal-approximation MCSE of a 2.5% quantile = K_Q * sd / sqrt(ESS)

rows = list(csv.DictReader(open(f"{sys.argv[1]}/realisations.csv")))
fl = lambda r, k: float(r[k])  # noqa: E731

print(f"1. Size of the disagreement, in posterior sd, over all {len(rows)} realisations")
for v in ("V1", "V3"):
    zlo = np.array([(fl(r, f"{v}_q025") - fl(r, f"{v}_grid_q025")) / fl(r, f"{v}_grid_sd") for r in rows])
    zhi = np.array([(fl(r, f"{v}_q975") - fl(r, f"{v}_grid_q975")) / fl(r, f"{v}_grid_sd") for r in rows])
    zm = np.array([(fl(r, f"{v}_mean") - fl(r, f"{v}_grid_mean")) / fl(r, f"{v}_grid_sd") for r in rows])
    ess = np.array([fl(r, f"{v}_ess_bulk") for r in rows])
    fails = [r["realisation"] for r in rows if r[f"{v}_agree"] == "False"]
    print(f"  {v}: lower end  mean {zlo.mean():+.4f}  sd {zlo.std(ddof=1):.4f} | upper end  mean {zhi.mean():+.4f}  "
          f"sd {zhi.std(ddof=1):.4f} | posterior mean  mean {zm.mean():+.4f}  sd {zm.std(ddof=1):.4f}")
    print(f"      median bulk ESS {np.median(ess):.0f}; expected Monte Carlo sd of an interval end "
          f"about {K_Q / math.sqrt(np.median(ess)):.4f} sd; failures: {fails}")

print("\n2. Failed V3 realisations: rerun with 5,000 and 50,000 kept draws per chain, and refine the grid")
rng = np.random.default_rng(777)
for rid in [int(r["realisation"]) for r in rows if r["V3_agree"] == "False"]:
    x, y = make_observations(PE_TRUE, N_OBS, SIGMA, 1000 + rid)
    m = Model(x, y, sigma=None)
    g = grid_posterior(m)
    g2 = grid_posterior(m, n_fine=4001, n_fine_sigma=1601)
    sd = g.sd_pe()
    out = [f"r={rid:3d}", f"grid refine shift: lo {(g2.quantile_pe(0.025) - g.quantile_pe(0.025)) / sd:+.4f} "
                          f"hi {(g2.quantile_pe(0.975) - g.quantile_pe(0.975)) / sd:+.4f} sd"]
    for n_keep in (5000, 50000):
        f = fit(m, rng, n_keep=n_keep)
        out.append(f"n_keep {n_keep:5d}: lo {(f['q025'] - g2.quantile_pe(0.025)) / sd:+.4f} "
                   f"hi {(f['q975'] - g2.quantile_pe(0.975)) / sd:+.4f} sd (ESS {f['ess_bulk']:.0f})")
    print("  " + " | ".join(out), flush=True)
