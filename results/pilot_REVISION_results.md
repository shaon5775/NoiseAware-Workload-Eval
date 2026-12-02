# Revision checks RV1–RV3 (2 Dec 2026, laptop, rules pilot_REVISION_prereg.md) — RV1a ✅, RV2 ❌ (honest), RV3 descriptive

## RV1 difficulty vs felt workload (COG-BCI RSME)
| Family | median ρ(level, RSME) | people ρ > 0 | p | units relabelled same as difficulty |
|---|---|---|---|---|
| n-back | 0.76 | 97 % | 1.4e-6 | 68 % |
| MATB | 0.82 | 100 % | 1.3e-6 | 77 % |
RV1a ✅ difficulty tracks felt workload in both tasks.
With FELT-workload labels (RSME tertiles within person): balanced accuracy behaviour / brain / fused =
n-back 0.543 / 0.347 / 0.430; MATB 0.709 / 0.534 / 0.655 → behaviour still beats the brain, fusion adds nothing.
RB-ME with felt-workload labels: n-back Δ −0.153 (p 1.0); MATB Δ +0.030 (p 0.27, reliability 0.91) → no
beyond-performance EEG information even in MATB when "workload" means felt workload.

## RV2 validity of the bound (near-perfect fake performance reader, brain = T + N(0, 0.2²))
| Setting | errors | reliability | mean Δ | false claims |
|---|---|---|---|---|
| n-back | Gaussian | 0.17 / 0.30 / 0.47 / 0.74 | +0.033 / +0.034 / +0.032 / +0.013 | 25 / 35 / 25 / 5 % |
| MATB | Gaussian | 0.14 / 0.21 / 0.29 / 0.56 | +0.064 / +0.049 / +0.005 / −0.012 | 60 / 40 / 0 / 0 % |
| n-back / MATB | Laplace (ρ≈0.48/0.27) | | +0.035 / −0.005 | 35 / 0 % |
| n-back / MATB | heteroscedastic | | +0.021 / −0.048 | 10 / 0 % |
| n-back / MATB | correlated half errors (r=0.3) | | +0.089 / +0.073 | 100 / 85 % |
RV2 ❌: the bound is only calibrated when split-half reliability is moderate–high (≳ 0.55 here) AND the two halves'
errors are independent. With low reliability and a decoder that tracks performance almost perfectly, or with
correlated half errors (e.g. shared slow drift), RB-ME gives false claims. Earlier validations passed because the fake
brain tracked performance more weakly. → Paper must state these conditions, report reliability, and treat RB-ME as a
conditional safeguard, not a guarantee. (MATB alternating halves: ρ 0.77 but possible shared drift → extra caution.)

## RV3 decoding context — within-person balanced accuracy (upper reference) vs cross-subject LOSO
n-back 0.394 (vs 0.467 LOSO); MATB 0.516 (vs 0.655); Pavlov 0.498 (vs 0.457). Within-person decoding is not better than
cross-subject → limited accuracy reflects the signal/features on these tasks, not a cross-subject penalty.
