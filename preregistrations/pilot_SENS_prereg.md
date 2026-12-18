# Pre-registration — SENS: sensitivity of RB-ME to the definition of mental load + tests of the bound's assumptions
Written 18 Dec 2026, BEFORE running. Reason: editorial feedback on an earlier version asked us to examine the assumptions underlying
the RB-ME bound and the sensitivity of the results to the definition of mental load.
Script: paper8/kaggle/sens_body.py (Kaggle notebook paper8-sens; dataset paper8-bme-data; small inputs embedded).
Fixed settings: LOSO logistic (brain C 0.05, behaviour C 1.0), caliper 0.15, ALT halves unless stated, Wilcoxon one-sided.
"Beyond the bound" = mean Δ > 0 and p < .01.

## Part L — definitions of mental load (real data; decoders retrained for every definition)
Datasets: S1 COG-BCI n-back, S2 COG-BCI MATB (RSME available), S4 Pavlov digit span (difficulty only).
- L0 difficulty level (3 levels; the paper's main analysis) — must reproduce the paper (MATB ≈ +0.31).
- L1 extremes only: easiest vs hardest level (middle level removed).
- L2 adjacent levels only: comparisons limited to pairs one level apart (harder, finer distinction).
- L3 felt workload: RSME tertiles within person (S1, S2 only; earlier RV1: MATB +0.03 n.s.).
- L4 agreement subset: only blocks whose RSME tertile equals their difficulty level (S1, S2).
- L5 felt workload, fine-grained: within-person rank of RSME over the 9 blocks as an ordinal label (S1, S2).
Decision rule (stated now): the claim "EEG carries information beyond performance in multitasking" is called
ROBUST TO THE DEFINITION if MATB is beyond the bound under L0, L1 and L2 (difficulty-based definitions); it is called
SPECIFIC TO DIFFICULTY if it fails under L3/L5 (felt workload). Memory tasks: we expect Δ ≤ 0 under all definitions;
any memory definition beyond the bound is reported as a new finding.

## Part A — assumptions of the bound
- A1 reliability uncertainty: bootstrap people (300 reps) → 95 % CI of split-half reliability; recompute Δ with the
  LOWER reliability limit (most generous bound). MATB claim is "robust to reliability uncertainty" if still beyond the bound.
- A2 independent half errors: (a) real data with BLOCK halves (first vs second half of each block); (b) NULL simulation
  (fake brain reads only true performance) with half-error correlation r = 0, 0.1, 0.2, 0.3.
- A3 binormal link (probit formula): NULL simulations with (a) skewed true performance (exp), (b) Laplace half errors,
  (c) a nonlinear monotone performance reader (tanh). 
- A4 equal half reliabilities: real Δ reported separately for match-A/test-B and match-B/test-A.
- A5 caliper: real Δ for calipers 0.05, 0.10, 0.15, 0.25.
Simulation rule: an assumption violation is called HARMLESS if the NULL false-claim rate (Δ > 0, p < .01) is ≤ 10 %
over 20 seeds; otherwise it is reported as a condition the user must check. POS check (true extra signal 0.3) reported
as detection rate.
All results reported whatever they show; nothing is dropped.

## Deviation (added 18 Dec after the laptop smoke test, BEFORE the full Kaggle run)
Smoke test (MATB only, 2 seeds) showed L1 is untestable under the fixed rule: with easiest vs hardest blocks, behaviour
separates the two levels so completely that no person keeps ≥ 20 matched pairs (n = 0). L1 is therefore reported as
"not testable", and an EXPLORATORY L1b with ≥ 5 matched pairs per person is added (not used for the decision). The
decision "robust to difficulty-based definitions" then rests on L0 and L2.
