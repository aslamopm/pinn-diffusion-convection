# pinn-diffusion-convection

Physics-informed neural networks (PINNs) for a steady convection–diffusion boundary-value problem with a known exact solution: the forward problem, the inverse problem of recovering the Péclet number from sparse noisy samples, and 95% intervals for that number whose coverage is measured over repeated noise realisations.

This is a method demonstration on a synthetic benchmark. Every number below is a check against a known answer, not a research result.

## Problem

On 0 ≤ x ≤ 1,

    f''(x) − Pe f'(x) = 0,    f(0) = 0,   f(1) = 1,

with exact solution f(x) = (exp(Pe x) − 1) / (exp(Pe) − 1). For large Pe a boundary layer of width about 1/Pe forms at x = 1.

## Methods

| Part | What | Reference used for the check |
|---|---|---|
| 1 | Central finite differences, sparse solve | exact solution; observed order of convergence |
| 2 | Forward PINN: 3 × 32 tanh network, float64, residual by automatic differentiation, Adam then L-BFGS | exact solution and finite differences |
| 3 | PINN with known Pe against the same network fitted to the data only | exact solution |
| 4 | Inverse PINN: Pe trained together with the network | weighted nonlinear least squares of the exact solution family |
| 5 | 95% intervals for Pe from (A) an ensemble that differs only in initialisation, (B) an ensemble trained on perturbed copies of the data, (C) least squares | coverage over 50 noise realisations, with Wilson intervals |
| 6 | Bayesian posterior for Pe by adaptive random-walk Metropolis (σ known or unknown; two priors) | exact posterior on a grid; R-hat and effective sample size; simulation-based calibration; coverage over 100 realisations |

Benchmark data for parts 3–5: 20 equally spaced interior points, exact solution at Pe = 10 plus Gaussian noise with σ = 0.02.

Every pass rule and prediction was written into the scripts, dated, before the run it applies to. Changes made after seeing a result are labelled post-hoc in the code, with the reason, and earlier results stay in `results/` unchanged.

## Results

The full tables are in [`results.md`](results.md), generated from the JSON files in `results/` by `make_results.py`.

- **Part 1.** The finite-difference error falls at second order for Pe = 1, 10 and 50 (observed orders 2.000–2.005; rule [1.9, 2.1]).
- **Part 2.** With the boundary conditions as loss terms (v1), the PINN met the rule at Pe = 1 (max error 6.2 × 10⁻⁶) and reached 3.9 × 10⁻⁵ at Pe = 10, but failed at Pe = 50 (max error 0.50). The diagnosis: the network settled on the constant f = 0.5, which has zero residual and the smallest possible boundary loss (0.25, as measured), for two different seeds. With the boundary conditions built into the network (f = x + x(1 − x)N(x), Lagaris et al. 1998; v2), the max error at Pe = 50 was 2.7 × 10⁻⁴, against 7.3 × 10⁻⁵ for finite differences on 1,024 intervals.
- **Part 3.** With Pe known, the physics-informed fit had the lower error in 20 of 20 noise realisations (prediction: at least 18). Median RMS error: 1.1 × 10⁻⁵ physics-informed, 4.4 × 10⁻² data only. Because Pe and both boundary values are known, the equation alone fixes the solution here; part 4 is the realistic case.
- **Part 4.** On noise-free data the inverse PINN recovered Pe = 9.980 (rule: within 1%). On noisy data it gave 10.329, against 10.331 ± 0.291 from least squares (rule: within one standard error). The first training schedule stopped too early (Pe = 5.66 on noise-free data); the schedule now used was chosen by a rule fixed in advance and checked at Pe = 5 and 20 as well.
- **Part 5.** Coverage of nominal 95% intervals for Pe.
  - v1, realisations 0–49:
    - A, ensemble differing only in initialisation: 6/50. Its spread reflects optimisation, not the noise in the data, as predicted.
    - B, perturbed-data ensemble of 10: 44/50 (Wilson interval 0.76–0.94). Below 0.95, so the prediction for B was not met.
    - C, least squares: 47/50.
  - v2, realisations 50–99, which no earlier run used. A finite-ensemble correction for B, mean ± t₀.₉₇₅,₉ √(1 + 1/10) sd, was chosen after v1 and tested here:
    - B corrected: 48/50 (Wilson 0.87–0.99).
    - B plain: 45/50.
    - C: 48/50.

    All three came out as predicted before the run. The corrected interval is about 20% wider than least squares (median half-width 0.67 against 0.55), which is the cost of a 10-member ensemble.
  - With 50 realisations the check has 80% power only against coverage below about 0.84, so it rules out large shortfalls, not small ones.
- **Part 6.** Bayesian posterior for Pe by adaptive random-walk Metropolis, 4 chains started from the prior. Three variants: V1 with σ known, V2 with σ known and a uniform rather than log-uniform prior, V3 with σ unknown.
  - v1, realisations 0–99, 5,000 draws per chain:
    - All 300 fits converged (R-hat < 1.01, bulk ESS > 400).
    - Agreement with the exact grid posterior: V1 98/100, V3 92/100. The rule was at least 95, so **R2 failed for V3**.
    - Simulation-based calibration (V1, 500 data sets): p = 0.94.
    - Coverage: V1 95/100, V2 94/100, V3 93/100. The choice of prior moved the interval ends by 0.066 posterior sd.
  - Diagnosis (`diag_part6.py`): Monte Carlo error. The disagreements were centred on zero with mixed signs and the predicted spread. Refining the grid changed nothing, and ten times more draws shrank the failed cases about √10-fold. The v1 rule set a 0.1 sd accuracy target without enough draws to meet it in two dimensions.
  - v2, realisations 100–199, not used before; post-hoc, with 25,000 draws per chain and the same 0.1 sd target:
    - Agreement with the grid: V1 100/100, V3 100/100.
    - Calibration of the two-parameter model (300 data sets, Pe and σ both drawn from their priors): p = 0.74 for Pe, 0.84 for σ.
    - Coverage: V1 94/100, V3 95/100.
    - 297 of 300 calibration fits met the convergence rule; the prediction was all of them. The three that did not are kept in the calibration test.

![Part 6: posterior against the exact grid, and calibration ranks](results/part6_bayes_v2/part6_bayes.png)

## Limitations

- One-dimensional, linear, with a closed-form solution; one noise level and one sampling design.
- The hard boundary conditions (part 2), the inverse training schedule (part 4) and the ensemble correction (part 5) were adopted after seeing earlier results. Each is labelled post-hoc in the code and was checked on cases not used to choose it.
- Coverage is estimated from 50–100 realisations per check, so small departures from 95% would go undetected.
- The posterior-agreement tolerance in part 6 (0.1 posterior sd) was met only after the number of draws was increased; this change was made post-hoc and checked on new realisations.
- A PINN is not the efficient way to solve this problem; finite differences and least squares are faster and as accurate. The point is to test the machine-learning methods where the answer is known.

## How to run

Python 3.10 or later, CPU only.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q
python run_convergence.py --outdir results/part1_fd_convergence_v1
python run_forward.py --outdir results/part2_forward_v1
python run_forward.py --bc hard --outdir results/part2_forward_v2_hardbc
python run_baseline.py --outdir results/part3_baseline_v1 --workers 6
python run_inverse.py --outdir results/part4_inverse_v1
python run_uq.py --outdir results/part5_uq_v1 --workers 6
python run_uq.py --first-real 50 --methods rml,nls --outdir results/part5_uq_v2_confirm --workers 6
python run_bayes.py --outdir results/part6_bayes_v1
python make_results.py
```

Each run writes a `manifest.json` with the command, settings, package versions and Git commit, and refuses to overwrite an existing results folder. Part 5 takes about 80 minutes on 6 CPU workers; part 6 takes a few minutes and needs only NumPy and SciPy.

Code written with AI assistance; design, review and testing by the author.

## References

- Raissi, M., Perdikaris, P. & Karniadakis, G. E. (2019). Physics-informed neural networks. *J. Comput. Phys.* 378, 686–707.
- Karniadakis, G. E. et al. (2021). Physics-informed machine learning. *Nat. Rev. Phys.* 3, 422–440.
- Lagaris, I. E., Likas, A. & Fotiadis, D. I. (1998). Artificial neural networks for solving ordinary and partial differential equations. *IEEE Trans. Neural Netw.* 9(5), 987–1000. doi:10.1109/72.712178
- Wang, S., Teng, Y. & Perdikaris, P. (2021). Understanding and mitigating gradient flow pathologies in physics-informed neural networks. *SIAM J. Sci. Comput.* 43(5), A3055–A3081. doi:10.1137/20M1318043
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS* 30.
- Bardsley, J. M., Solonen, A., Haario, H. & Laine, M. (2014). Randomize-then-optimize: a method for sampling from posterior distributions in nonlinear inverse problems. *SIAM J. Sci. Comput.* 36(4), A1895–A1910. doi:10.1137/140964023
- Haario, H., Saksman, E. & Tamminen, J. (2001). An adaptive Metropolis algorithm. *Bernoulli* 7(2), 223–242.
- Andrieu, C. & Thoms, J. (2008). A tutorial on adaptive MCMC. *Stat. Comput.* 18, 343–373. doi:10.1007/s11222-008-9110-y
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved R̂ for assessing convergence of MCMC. *Bayesian Anal.* 16(2), 667–718. doi:10.1214/20-BA1221
- Talts, S., Betancourt, M., Simpson, D., Vehtari, A. & Gelman, A. (2018). Validating Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *J. Am. Stat. Assoc.* 22, 209–212.
- Glorot, X. & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, PMLR 9, 249–256.

## Licence

MIT. See `LICENSE`.
