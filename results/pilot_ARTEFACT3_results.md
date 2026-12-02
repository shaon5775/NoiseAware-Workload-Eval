# ARTEFACT3 — standard ICLabel cleaning + validation — RESULT: S0 ✅ K1 ✅ K2 ✅ K3 ✅ (2 Dec 2026, Kaggle paper8-artefact3, 5,716 s)
Rules: pilot_ARTEFACT3_prereg.md. COG-BCI MATB, 21 people with enough pairs, reliability 0.774, bound 0.555.

ICLabel per recording (20 components): brain 6.95, other 5.46, eye blink 3.85, muscle 3.36, channel noise 0.30, heart 0.07.
icl80 removed 3.85 (all eye; no muscle component reached p ≥ 0.80); iclnb removed 7.59.

Cleaning validation (median % power change vs uncleaned):
| | Fp1/Fp2 1–4 Hz (eye) | T7/T8 30–40 Hz (muscle) | O1/O2 8–13 Hz (brain) |
|---|---|---|---|
| icl80 | −87.6 % | −4.6 % | −5.8 % |
| iclnb | −93.5 % | −38.8 % | −11.8 % |

| MATB variant | brain AUC | Δ | p | bal. acc |
|---|---|---|---|---|
| Uncleaned, average reference (S0) | 0.881 | +0.326 | < 1e-4 | 0.679 |
| icl80 (eye removed, validated) — K2 | 0.863 | **+0.308** | < 1e-4 | 0.694 |
| iclnb (eye + muscle + noise removed) — K3 | 0.798 | **+0.243** | 3e-4 | 0.681 |
(earlier non-standard cleaning, FastICA + correlation/muscle detectors removing ~10 of 20 components: +0.077, p .15)

Reading: with field-standard, validated cleaning (eye power −88–94 %, muscle power −39 %, occipital alpha kept within
6–12 %), the MATB beyond-performance EEG signal survives (+0.24 to +0.31). The earlier loss came from an over-aggressive,
unvalidated detector removing ~half of all components. Caveats remain (RV1: not with felt-workload labels, Δ +0.03;
RV2: bound needs independent half errors — alternating 5-s chunks may share drift; block split still gave +0.15–0.23).
