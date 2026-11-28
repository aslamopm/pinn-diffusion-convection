"""Part 1: check the finite-difference reference against the exact solution.

Pass rule (fixed on 2026-11-28, before the first run; not to be moved after seeing results):
  for each Pe in {1, 10, 50}, on grids n = 64, 128, 256, 512, 1024 (all with cell Peclet < 1),
  the observed order p = log2(e_n / e_2n) of the max-norm error must lie in [1.9, 2.1]
  for the last two refinements (256 -> 512 and 512 -> 1024).

Usage
    python run_convergence.py --outdir results/part1_fd_convergence_v1
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from common import prepare_outdir, write_json, write_manifest
from reference import analytic, cell_peclet, fd_solve

PES = [1.0, 10.0, 50.0]
GRIDS = [64, 128, 256, 512, 1024]
ORDER_BAND = (1.9, 2.1)


def convergence(pe: float, grids: list[int]) -> dict:
    errors = []
    for n in grids:
        x, f = fd_solve(n, pe)
        errors.append(float(np.max(np.abs(f - analytic(x, pe)))))
    orders = [math.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    return {"pe": pe, "grids": grids, "cell_peclet": [cell_peclet(n, pe) for n in grids],
            "max_error": errors, "observed_order": orders}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = prepare_outdir(args.outdir, args.overwrite)

    lo, hi = ORDER_BAND
    rows, all_pass = [], True
    print(f"Pass rule: last two observed orders in [{lo}, {hi}], all cell Peclet < 1")
    for pe in PES:
        r = convergence(pe, GRIDS)
        ok_cells = all(c < 1.0 for c in r["cell_peclet"])
        ok_order = all(lo <= p <= hi for p in r["observed_order"][-2:])
        r["pass"] = bool(ok_cells and ok_order)
        all_pass &= r["pass"]
        rows.append(r)
        print(f"\nPe = {pe:g}")
        print("     n   cell_Pe    max_error   order")
        for k, n in enumerate(r["grids"]):
            order = f"{r['observed_order'][k - 1]:.3f}" if k > 0 else "   -"
            print(f"{n:6d}   {r['cell_peclet'][k]:.3f}   {r['max_error'][k]:.3e}   {order}")
        print("PASS" if r["pass"] else "FAIL")

    write_json(out / "fd_convergence.json", {"pass_rule": {"order_band": ORDER_BAND, "last_k": 2},
                                             "results": rows, "all_pass": all_pass})
    write_manifest(out, {"pes": PES, "grids": GRIDS, "order_band": ORDER_BAND})
    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}   (written to {out}/)")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
