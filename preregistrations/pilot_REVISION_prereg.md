# Paper 8 — revision checks RV1–RV3 after peer review (AE points 1–3). Rules written 2 Dec 2026 BEFORE running. Never change.
Light laptop jobs (seconds to a few minutes). Same features, LOSO logistic decoders and RB-ME code as the paper.

## RV1 — difficulty vs actual (subjective) workload (AE point 1). COG-BCI RSME rating per task × session.
(a) Manipulation check: per person and task family, Spearman ρ between difficulty level and RSME over the 9 recordings;
    report the median ρ and the share of people with ρ > 0; group test Wilcoxon on ρ.
(b) Re-label by felt workload: within each person and family, rank the 9 recordings by RSME; ranks 1–3 → 0, 4–6 → 1,
    7–9 → 2 (ties broken by difficulty level). Re-run the audit (BEH / BRAIN / FUSED balanced accuracy) and RB-ME
    with these labels (behaviour halves, caliper 0.15, ≥ 20 pairs).
Rules: **RV1a ✓** if median ρ > 0.5 and Wilcoxon p < 0.01 in both families (difficulty tracks felt workload).
**RV1b** reported: does the trap pattern (behaviour ≥ brain; RB-ME verdicts) hold with felt-workload labels?

## RV2 — validity of the performance bound (AE point 2). Simulation on real levels/behaviour of COG-BCI n-back and MATB.
True performance T = (A+B)/2 (real halves). Fake brain = T + N(0, 0.2²) per unit, i.e. a near-perfect reader of
performance with no extra load information. Fake halves A', B' = T + e_A, T + e_B.
Grid: noise SD giving split-half reliability ≈ 0.3, 0.5, 0.7, 0.9 (Gaussian, independent errors = model assumptions);
violations: Laplace errors; heteroscedastic errors (SD ∝ 1 + level); correlated half errors (corr(e_A, e_B) = 0.3).
20 seeds each. Metrics: mean Δ and false-claim rate (p < 0.01).
Rules: **RV2 ✓** if under the assumptions (Gaussian, independent) mean Δ ≤ +0.02 and false-claim rate ≤ 10 % at every
reliability in both settings. Violations are reported honestly (correlated errors are expected to bias the bound).

## RV3 — decoding performance context (AE point 3).
Within-person decoding as an upper reference: per person, leave-one-session-out (COG-BCI) or 5-fold CV (Pavlov) logistic
regression on the same brain features; balanced accuracy vs the cross-subject LOSO value. Descriptive, no rule.
