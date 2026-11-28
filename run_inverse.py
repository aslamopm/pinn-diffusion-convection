"""Part 4: inverse problem. Recover Pe from sparse samples with the PINN, check against least squares.

Rules fixed 2026-11-28, before the first run:
  method check  : noise-free data (sigma = 0), Pe started at 1.0: |Pe_hat - 10| / 10 < 0.01;
  agreement     : noisy data (realisation 0, sigma = 0.02): |Pe_PINN - Pe_NLS| < SE_NLS, where
                  Pe_NLS and SE_NLS come from weighted nonlinear least squares of the exact solution
                  family (scipy curve_fit, known sigma), an independent classical reference.

Training schedule: INVERSE_SCHEDULE in inverse.py (Adam 3000, L-BFGS 5000), chosen post-hoc after the
noise-free unit test failed with the shorter schedule; see the addendum there. The rules above are unchanged.

Usage
    python run_inverse.py --outdir results/part4_inverse_v1
"""
from __future__ import annotations

import argparse

import numpy as np

from common import prepare_outdir, write_json, write_manifest
from benchmark import N_OBS, PE_TRUE, SIGMA, make_observations, nls_fit
from inverse import INVERSE_SCHEDULE, N_COL, fit_inverse
from pinn import predict
from reference import analytic


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = prepare_outdir(args.outdir, args.overwrite)
    write_manifest(out, {"pe_true": PE_TRUE, "n_obs": N_OBS, "sigma": SIGMA, "schedule": INVERSE_SCHEDULE,
                         "n_col": N_COL, "pe_init": 1.0, "init_seed": 0, "noise_seed": 1000})
    xe = np.linspace(0.0, 1.0, 1001)

    # 1. noise-free method check
    x0, y0 = make_observations(PE_TRUE, N_OBS, 0.0, 1000)
    pe0, m0, log0 = fit_inverse(x0, y0, seed=0)
    rel0 = abs(pe0 - PE_TRUE) / PE_TRUE
    ok0 = rel0 < 0.01
    print(f"Noise-free: Pe_hat = {pe0:.6f} (true {PE_TRUE:g}), relative error {rel0:.2e} "
          f"-> {'PASS' if ok0 else 'FAIL'} (rule < 1e-2); training {log0['seconds']:.0f} s")

    # 2. noisy data, compared with least squares on the same data
    x1, y1 = make_observations(PE_TRUE, N_OBS, SIGMA, 1000)
    pe1, m1, log1 = fit_inverse(x1, y1, seed=0)
    pe_nls, se_nls = nls_fit(x1, y1, SIGMA)
    ok1 = abs(pe1 - pe_nls) < se_nls
    f_err = float(np.max(np.abs(predict(m1, xe) - analytic(xe, PE_TRUE))))
    print(f"Noisy (sigma = {SIGMA:g}): Pe_PINN = {pe1:.4f}, Pe_NLS = {pe_nls:.4f} +/- {se_nls:.4f} (1 SE)")
    print(f"  |Pe_PINN - Pe_NLS| = {abs(pe1 - pe_nls):.4f} -> {'PASS' if ok1 else 'FAIL'} (rule < SE_NLS)")
    print(f"  max |f_PINN - f_exact| = {f_err:.3e}; training {log1['seconds']:.0f} s")

    write_json(out / "inverse_results.json", {
        "noise_free": {"pe_hat": pe0, "relative_error": rel0, "pass": ok0, "history": log0["history"]},
        "noisy": {"pe_pinn": pe1, "pe_nls": pe_nls, "se_nls": se_nls, "pass": ok1,
                  "max_f_error": f_err, "history": log1["history"]}})
    print(f"Written to {out}/")
    return 0 if (ok0 and ok1) else 1


if __name__ == "__main__":
    raise SystemExit(main())
