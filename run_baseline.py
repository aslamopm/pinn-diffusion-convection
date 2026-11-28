"""Part 3: PINN with known physics against the same network fitted to the data only.

Fixed 2026-11-28, before the first run:
  20 noise realisations of the common design (see inverse.py); both models use init seed 0 and the
  same schedule; error measured against the exact solution on 1001 points.
  Prediction (reported whatever the outcome): the physics-informed fit has the lower RMS error in at
  least 18 of 20 realisations. Caveat stated in advance: with Pe and both boundary values known, the
  equation alone fixes the solution, so this comparison shows what an exactly known equation adds;
  part 4 (Pe unknown) is the realistic case.

Usage
    python run_baseline.py --outdir results/part3_baseline_v1 --workers 6
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np

from common import prepare_outdir, write_json, write_manifest
from benchmark import N_OBS, PE_TRUE, SIGMA
from inverse import N_COL, SCHEDULE, baseline_job

N_REAL_DEFAULT, PREDICTED_WINS = 20, 18


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-real", type=int, default=N_REAL_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = prepare_outdir(args.outdir, args.overwrite)
    write_manifest(out, {**vars(args), "pe_true": PE_TRUE, "n_obs": N_OBS, "sigma": SIGMA,
                         "schedule": SCHEDULE, "n_col": N_COL})

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = sorted(pool.map(baseline_job, range(args.n_real)), key=lambda d: d["realisation"])
    secs = time.perf_counter() - t0

    phys = np.array([d["physics_rms"] for d in rows])
    data = np.array([d["data_only_rms"] for d in rows])
    wins = int(np.sum(phys < data))
    print("realisation   data_only_rms   physics_rms")
    for d in rows:
        print(f"{d['realisation']:11d}   {d['data_only_rms']:.3e}       {d['physics_rms']:.3e}")
    print(f"\nmedian RMS error: data only {np.median(data):.3e}, physics-informed {np.median(phys):.3e}")
    print(f"physics-informed lower in {wins} of {len(rows)} realisations "
          f"(prediction: at least {PREDICTED_WINS} of {N_REAL_DEFAULT}) -> "
          f"{'as predicted' if wins >= PREDICTED_WINS else 'NOT as predicted'}")
    print(f"time {secs:.0f} s")
    write_json(out / "baseline_results.json", {"rows": rows, "wins": wins, "n": len(rows),
                                               "predicted_wins": PREDICTED_WINS, "seconds": secs})
    print(f"Written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
