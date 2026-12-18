# SENS results — load-definition sensitivity + assumptions of the RB-ME bound (18 Dec 2026)
Rules: pilot_SENS_prereg.md (written before running; L1 deviation added after smoke test, before full run).
Run: Kaggle notebook paper8-sens (kaggle.com/code/shaon5775/paper8-sens), CPU, 325 s; dataset paper8-bme-data.
Caliper numbers 0.10/0.25 re-read from a local real-data re-run (identical code; sens_results_real_local.json),
because the Kaggle log line was cut; values match Kaggle to 3 decimals.

## Part L — definitions of mental load (Δ = decoder AUC − bound; p one-sided Wilcoxon; n = people)
| Definition | n-back (S1) | MATB (S2) | Digit span (S4) |
|---|---|---|---|
| L0 difficulty (3 levels) | −0.175 (p 1.00, n 29) | **+0.305 (p 5e-5, n 21)** | −0.036 (p 1.00, n 65) |
| L1 extremes only | −0.102 (p .97, n 11) | not testable (n 0: behaviour separates the levels completely) | +0.060 (p .043, n 44) |
| L1b extremes, ≥5 pairs (exploratory) | −0.123 (n 21) | n 1 | +0.060 (p .046, n 49) |
| L2 adjacent levels only | −0.165 (p 1.00) | **+0.305 (p 5e-5)** | −0.042 (p 1.00) |
| L3 felt workload, RSME tertiles | −0.153 (p 1.00) | +0.030 (p .27) | — |
| L4 blocks where felt = difficulty (77 % MATB units) | −0.202 (p 1.00) | **+0.295 (p .0015, n 11)** | — |
| L5 felt workload, rank of 9 blocks | −0.151 (p 1.00) | +0.021 (p .30) | — |
Decisions (pre-registered): MATB robust to difficulty-based definitions ✅ (L0, L2); MATB NOT beyond the bound with
felt-workload definitions (L3, L5) → the extra EEG information is specific to the difficulty manipulation; no memory
definition beyond the bound (digit-span extremes +0.06, p .04, does not meet p < .01).

## Part A — assumptions
| Check | n-back | MATB | Digit span |
|---|---|---|---|
| Split-half reliability (95 % bootstrap CI) | 0.28 [0.20, 0.35] | 0.77 [0.72, 0.81] | 0.74 [0.72, 0.76] |
| A1 Δ with lower reliability limit | −0.202 | **+0.303 (p 7e-5)** | −0.038 |
| A2a BLOCK halves (first vs second half) | −0.200 (rel .22) | **+0.179 (p .0009, rel .47)** | −0.189 (rel .36) |
| A4 match A / test B | −0.142 | +0.300 (p 2e-5) | +0.012 (p .28) |
| A4 match B / test A | −0.209 | +0.294 (p 1e-4) | −0.084 |
| A5 caliper 0.05 / 0.10 / 0.15 / 0.25 | −0.147 / −0.177 / −0.175 / −0.184 | n 5 / +0.297 (p .002) / +0.305 / +0.283 (p 4e-5) | −0.028 / −0.051 / −0.036 / −0.068 |

NULL simulations (fake brain reads only true performance; 20 seeds; rate of false "beyond the bound" claims):
| Violation | n-back-like | MATB-like |
|---|---|---|
| none (Gaussian, independent halves) | 0 % | 0 % |
| correlated half errors r = 0.1 / 0.2 / 0.3 | 0 / 5 / **15 %** | 0 / 0 / 10 % |
| skewed true performance | 0 % | 0 % |
| Laplace (heavy-tailed) half errors | 0 % | 0 % |
| nonlinear (tanh) performance reader | 0 % | 0 % |
| POS detection (true extra signal), independent / r 0.3 | 100 / 100 % | 85 / 100 % |
Verdict: the probit/binormal form, skew, heavy tails and a nonlinear reader are harmless (0 %); the one assumption that
matters is independence of the two halves' errors (r 0.3 → 10–15 %), consistent with RV2. Real MATB result stays
beyond the bound with BLOCK halves (different error-sharing structure) and with the lower reliability limit.

## Lesson
The two questions raised in editorial feedback are answerable with data: (1) the MATB result depends on WHAT load means — robust across
difficulty-based definitions, absent for felt workload; (2) the bound is robust to its distributional assumptions but
not to correlated half errors, which users must check (we give BLOCK-halves and reliability-CI checks as the recipe).
