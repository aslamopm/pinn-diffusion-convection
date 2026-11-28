"""Build results.md from the JSON outputs in results/. Every number in results.md comes from a file.

Usage
    python make_results.py            # writes results.md
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

R = Path("results")


def load(rel: str):
    p = R / rel
    return json.loads(p.read_text()) if p.exists() else None


def e(v: float) -> str:
    return f"{v:.3e}"


def part1(lines: list[str]) -> None:
    d = load("part1_fd_convergence_v1/fd_convergence.json")
    if d is None:
        return
    lines += ["## Part 1: finite-difference reference",
              f"Rule (fixed before the run): last two observed orders in {d['pass_rule']['order_band']}.", "",
              "| Pe | max error, n = 64 | max error, n = 1024 | last two observed orders | verdict |",
              "|---|---|---|---|---|"]
    for r in d["results"]:
        o = ", ".join(f"{x:.3f}" for x in r["observed_order"][-2:])
        lines.append(f"| {r['pe']:g} | {e(r['max_error'][0])} | {e(r['max_error'][-1])} | {o} | "
                     f"{'pass' if r['pass'] else 'FAIL'} |")
    lines.append("")


def part2(lines: list[str]) -> None:
    runs = [("v1, soft BC, seed 0", "part2_forward_v1"),
            ("v2, soft BC, seed 0 (regression check)", "part2_forward_v2_soft_regress"),
            ("v2, soft BC, seed 1", "part2_forward_v2_soft_seed1"),
            ("v2, hard BC, seed 0", "part2_forward_v2_hardbc")]
    rows = []
    for label, folder in runs:
        d = load(f"{folder}/forward_results.json")
        if d is None:
            continue
        for r in d["results"]:
            bc = r.get("bc_loss_final")
            rows.append(f"| {label} | {r['pe']:g} | {e(r['max_error'])} | {e(r['rms_error'])} | "
                        f"{e(r['fd1024_max_error'])} | {'-' if bc is None else f'{bc:.1e}'} |")
    if rows:
        lines += ["## Part 2: forward PINN",
                  "Rule (fixed before the first run): max error below 1e-3 at Pe = 1. Pe = 10 and 50 reported "
                  "as measured.", "",
                  "| run | Pe | max error | RMS error | FD (n = 1024) max error | final BC loss |",
                  "|---|---|---|---|---|---|"] + rows + [""]


def part3(lines: list[str]) -> None:
    d = load("part3_baseline_v1/baseline_results.json")
    if d is None:
        return
    rows = d["rows"]
    m_data, m_phys = median(r["data_only_rms"] for r in rows), median(r["physics_rms"] for r in rows)
    lines += ["## Part 3: physics-informed against data-only",
              f"Prediction (before the run): physics-informed lower RMS error in at least {d['predicted_wins']} "
              f"of {d['n']} realisations.", "",
              f"- physics-informed lower in **{d['wins']} of {d['n']}** realisations",
              f"- median RMS error: data only {e(m_data)}, physics-informed {e(m_phys)}", ""]


def part4(lines: list[str]) -> None:
    d = load("part4_inverse_v1/inverse_results.json")
    if d is None:
        return
    nf, nz = d["noise_free"], d["noisy"]
    lines += ["## Part 4: inverse problem (Pe unknown, true value 10)",
              "Rules (before the run): noise-free relative error below 1%; noisy estimate within one "
              "standard error of least squares.", "",
              f"- noise-free: Pe = {nf['pe_hat']:.4f}, relative error {nf['relative_error']:.2e} "
              f"({'pass' if nf['pass'] else 'FAIL'})",
              f"- noisy (sigma = 0.02): PINN {nz['pe_pinn']:.4f}; least squares {nz['pe_nls']:.4f} "
              f"+/- {nz['se_nls']:.4f}; difference {abs(nz['pe_pinn'] - nz['pe_nls']):.4f} "
              f"({'pass' if nz['pass'] else 'FAIL'})", ""]


def part5(lines: list[str]) -> None:
    labels = {"init": "A init-only ensemble, plain", "init_corr": "A init-only ensemble, corrected",
              "rml": "B perturbed-data ensemble, plain", "rml_corr": "B perturbed-data ensemble, corrected",
              "nls": "C least squares"}
    for folder, title in (("part5_uq_v1", "v1, realisations 0-49"),
                          ("part5_uq_v2_confirm", "v2 confirmation, realisations 50-99 (not used before)")):
        d = load(f"{folder}/uq_summary.json")
        if d is None:
            continue
        lines += [f"## Part 5: 95% intervals for Pe, {title}", "",
                  "| method | covered | coverage | Wilson 95% interval | contains 0.95 | median half-width |",
                  "|---|---|---|---|---|---|"]
        for k, s in d["summary"].items():
            lo, hi = s["wilson"]
            lines.append(f"| {labels.get(k, k)} | {s['covered']}/{s['n']} | {s['coverage']:.2f} | "
                         f"[{lo:.3f}, {hi:.3f}] | {'yes' if s['contains_0.95'] else 'no'} | "
                         f"{s['median_half_width']:.4f} |")
        lines.append("")


def part6(lines: list[str]) -> None:
    names = {"V1": "V1 sigma known, Pe log-uniform", "V2": "V2 sigma known, Pe uniform",
             "V3": "V3 sigma unknown, Pe log-uniform"}
    for folder, title in (("part6_bayes_v1", "v1, realisations 0-99, 5,000 draws per chain"),
                          ("part6_bayes_v2", "v2, realisations 100-199 (not used before), 25,000 draws per chain")):
        d = load(f"{folder}/bayes_summary.json")
        if d is None:
            continue
        n = next(iter(d["R4"].values()))["n"]
        r3 = d["R3"]
        tests = {k: v for k, v in r3.items() if isinstance(v, dict)} or {"log_pe": r3}
        r3_txt = "; ".join(f"{k} p = {v['p']:.3f} ({'pass' if v['pass'] else 'FAIL'})" for k, v in tests.items())
        lines += [f"## Part 6: Bayesian posterior for Pe, {title}",
                  "Rules (before each run): R1 R-hat < 1.01 and bulk ESS > 400; R2 agreement with the exact grid "
                  "posterior in at least 95% of realisations; R3 simulation-based calibration chi-square test. "
                  "R4 coverage reported as measured.", "",
                  "- R1 converged: " + ", ".join(f"{k} {v}/{n}" for k, v in d["R1_converged"].items())
                  + f"; calibration fits {d['R1_sbc_converged']}",
                  "- R2 agreement with grid: " + ", ".join(f"{k} {v}/{n}" for k, v in d["R2_agree"].items())
                  + f" ({'pass' if d['R2_pass'] else 'FAIL'})",
                  f"- R3 simulation-based calibration ({d.get('sbc_variant', 'V1')}): {r3_txt}"]
        if "R4_prior_shift_in_sd" in d:
            lines.append(f"- prior sensitivity: median shift of interval ends {d['R4_prior_shift_in_sd']:.3f} posterior sd")
        lines += ["", "| variant | covered | Wilson 95% interval | contains 0.95 | median half-width |",
                  "|---|---|---|---|---|"]
        for k, c in d["R4"].items():
            lo, hi = c["wilson"]
            lines.append(f"| {names[k]} | {c['covered']}/{c['n']} | [{lo:.3f}, {hi:.3f}] | "
                         f"{'yes' if c['contains_0.95'] else 'no'} | {d['median_half_width'][k]:.4f} |")
        lines.append("")


def main() -> int:
    lines = ["# Results", "",
             "Generated by `make_results.py` from the JSON files in `results/`. Synthetic benchmark: "
             "method checks against a known answer, not research results.", ""]
    for f in (part1, part2, part3, part4, part5, part6):
        f(lines)
    Path("results.md").write_text("\n".join(lines))
    print(f"results.md written ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
