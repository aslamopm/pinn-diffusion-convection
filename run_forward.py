"""Part 2: forward PINN for Pe = 1, 10, 50, compared with the exact solution.

Rules fixed on 2026-11-28, before the first run (not to be moved after seeing results):
  * method check: at Pe = 1 the max error on 1001 evaluation points must be below 1e-3;
  * Pe = 10 and Pe = 50 are reported as measured, with no pass mark. A thin boundary layer
    forms near x = 1 as Pe grows, and difficulty there is reported as a limitation;
  * the finite-difference solution (n = 1024) is reported alongside as a second reference.

Usage
    python run_forward.py --outdir results/part2_forward_v1
"""
from __future__ import annotations

import argparse

import numpy as np

from common import prepare_outdir, write_json, write_manifest
from pinn import collocation_points, make_model, physics_loss, predict, residual_rms, train
from reference import analytic, fd_solve

PASS_PE, PASS_MAX_ERR = 1.0, 1e-3


def run_one(pe: float, args) -> tuple[dict, np.ndarray]:
    model = make_model(args.seed, args.width, args.depth)
    x_col = collocation_points(args.n_col)
    log = train(model, lambda: physics_loss(model, x_col, pe, args.w_bc),
                adam_steps=args.adam_steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps)
    x = np.linspace(0.0, 1.0, 1001)
    f_pinn, f_true = predict(model, x), analytic(x, pe)
    err = f_pinn - f_true
    xf, ff = fd_solve(1024, pe)
    res = {"pe": pe, "max_error": float(np.max(np.abs(err))), "rms_error": float(np.sqrt(np.mean(err ** 2))),
           "x_at_max_error": float(x[np.argmax(np.abs(err))]),
           "residual_rms_eval": residual_rms(model, x, pe),
           "fd1024_max_error": float(np.max(np.abs(ff - analytic(xf, pe)))),
           "train_seconds": log["seconds"], "history": log["history"]}
    return res, np.column_stack([x, f_pinn, f_true])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pe", type=float, nargs="+", default=[1.0, 10.0, 50.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-col", type=int, default=256)
    ap.add_argument("--adam-steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lbfgs-steps", type=int, default=1000)
    ap.add_argument("--w-bc", type=float, default=1.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = prepare_outdir(args.outdir, args.overwrite)
    write_manifest(out, vars(args))

    print("   Pe   max_error   rms_error   x_at_max   residual_rms   FD(n=1024)_max   seconds")
    results, ok = [], True
    for pe in args.pe:
        r, table = run_one(pe, args)
        results.append(r)
        np.savetxt(out / f"prediction_pe{pe:g}.csv", table, delimiter=",",
                   header="x,f_pinn,f_exact", comments="")
        print(f"{pe:5g}   {r['max_error']:.3e}   {r['rms_error']:.3e}   {r['x_at_max_error']:.3f}"
              f"      {r['residual_rms_eval']:.3e}      {r['fd1024_max_error']:.3e}      {r['train_seconds']:.0f}")
        if pe == PASS_PE:
            ok = r["max_error"] < PASS_MAX_ERR
            print(f"Method check at Pe = {PASS_PE:g} (max error < {PASS_MAX_ERR:g}): {'PASS' if ok else 'FAIL'}")

    write_json(out / "forward_results.json", {"rule": {"pe": PASS_PE, "max_error_below": PASS_MAX_ERR},
                                              "results": results})
    print(f"\nWritten to {out}/")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
