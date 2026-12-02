# Paper 8 — ARTEFACT3: standard ICLabel cleaning + cleaning validation (revision after peer review, AE point 4)
Rules written 2 Dec 2026 BEFORE running. Never change. Kaggle.

Why: the journal reviewer judged artefact-removal validation inadequate. Our earlier cleaning (FastICA, EOG by
correlation with Fp1/Fp2, MNE muscle detector) removed ≈ half of all components and was not validated. Here we use the
field-standard ICLabel classifier and report quantitative before/after evidence.

## Pipeline (fixed)
COG-BCI MATB, all 29 people × 3 sessions × 3 levels; 1–40 Hz, common average reference; extended-infomax ICA,
20 components, decim 4, seed 0; ICLabel (mne-icalabel). Two cleaning levels:
- **icl80:** remove components labelled eye blink or muscle artifact with probability ≥ 0.80 (conservative standard).
- **iclnb:** remove every component whose top label is not brain or other (aggressive standard).
Features, 1-min units, LOSO logistic decoder and RB-ME exactly as before (ALT halves, caliper 0.15, ≥ 20 pairs).

## Cleaning validation (median % power change vs uncleaned, per unit)
eye_FpDelta = Fp1/Fp2 1–4 Hz; muscle_TGamma = T7/T8 30–40 Hz; brain_OAlpha = O1/O2 8–13 Hz.

## Rules
- **S0 sanity:** uncleaned (average reference) Δ within 0.08 of +0.305.
- **K1 cleaning is valid:** icl80 lowers eye_FpDelta by ≥ 20 % while brain_OAlpha falls by < 20 %.
- **K2 main:** icl80 Δ > 0 with Wilcoxon p < 0.01 → MATB beyond-performance EEG signal survives standard cleaning.
- K3 (reported): iclnb Δ > 0, p < 0.01.
Reading: K1 ✓ + K2 ✓ → paper may state that the MATB signal survives validated standard cleaning (and that the earlier
loss came from over-aggressive removal). K2 ✗ → keep "not robust to artefact removal". Either way report all numbers.
