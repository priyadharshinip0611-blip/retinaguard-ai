# Novelty assessment — RetinaGuard AI

## Verdict
**Moderate, defensible — as an integration + evaluation contribution, not a new-architecture one.**
Every individual ingredient already exists in your own survey: ensembles/model comparison [1,2,3], Grad-CAM [4,5,11,12],
uncertainty + rejection [6,7], quality scoring [8,9,11], cross-dataset testing [8]. Pitching "multiple CNNs + Grad-CAM + uncertainty" as new would not survive a
sharp examiner. Pitch the four things below instead. (I have not run an exhaustive literature search; before claiming "first", search
"conformal prediction diabetic retinopathy" on Google Scholar/arXiv.)

## What is actually new here (all implemented)
| # | Contribution | Gap it closes (from your survey) |
|---|---|---|
| 1 | **Ordinal conformal grade ranges** ("Grade 2–3", ≥90% coverage guarantee, contiguous so they are clinically readable) | [6] fixed 0.7 reject threshold, no guarantee; [7] no OOD handling. No surveyed paper gives a coverage guarantee |
| 2 | **One learned reliability score** P(correct) fused from quality, entropy, ensemble disagreement, conformal width, Grad-CAM focus; ACCEPT threshold *tuned to a target accuracy* | [6] hand-set threshold; [8] quality scored separately from confidence |
| 3 | **Label-free quality model** trained on synthetic degradations of good images, and quality *feeds the decision* (RETAKE) | [11] needs labelled poor images; [7] filters only at training time; [9] enhances instead of flagging |
| 4 | **Grad-CAM focus as a signal** (is the heat inside the retina and concentrated?) rather than only a picture | [4] coarse Grad-CAM; [5] heatmaps never used to judge reliability |
| 5 | **Protocol**: train APTOS → unseen IDRiD; risk–coverage vs max-prob baseline; does the system refer *more* under shift? | [1],[3],[4],[7] single dataset or pooled-then-split |

Closest competitor: DRetNet (your [11]) — single backbone, enhances rather than flags, no guarantee. State this difference explicitly.

## Claims you must be able to back with experiments (hypotheses, not facts yet)
1. Reliability score beats max-probability for error detection (AUROC, AURC) — `evaluate.py` reports both.
2. Conformal coverage ≈ target on APTOS test; stays near target (or widens) on IDRiD.
3. Referral rate rises on IDRiD vs APTOS (shift is *noticed*).
4. Ablation: drop each signal and show which matters (not yet scripted — add 4 lines in `evaluate.py`; good viva material).
If a hypothesis fails, report it: "reliability layer did not help" with analysis is still an acceptable project; fabricated gains are not.

## Weaknesses to pre-empt in the viva
- Conformal guarantee is marginal and assumes calibration data ≈ deployment data; under shift it is not guaranteed (say so, show IDRiD).
- Calibration split (~370 images) is small; temperature, conformal and reliability model share it.
- APTOS labels are noisy; exact-grade accuracy ceiling is ~85%; report QWK and within-1-grade.
- Ensemble members share preprocessing; disagreement understates true epistemic uncertainty.
- Grad-CAM from one backbone only; coarse; not a lesion localiser.

## Issues in the source documents (fix before submitting)
- Al-ahmadi et al. 2024: abstract reports 97/96/95/94% but the introduction reports 0.82/0.87/0.85/0.73 for the same models; it calls the task "retinitis pigmentosa"; testing images come from the same Kaggle pools. Do **not** cite its 97% as a benchmark.
- Your survey: entry [3]'s "Drawback" repeats its "Method" text; reference numbers in the text are offset from the reference list (e.g. [7] El Bellaj vs Akram, [9]/[11] swapped); several authors are "not retrieved"; the abstract says "Existing System" where it describes the proposed one.
- Proposal text says "CNN, ResNet50, … ViT" but the build uses 4 CNN backbones (ViT dropped to keep the ensemble cheap); either add it back (`timm`) or update the text.

## Verified so far
- Quality gate on 50 real APTOS photos (model fit on 150 others, no labelled bad images): 96% of clean pass; blur σ=2.5/6 and over-exposure 0% pass; darkening 14% pass.
- Conformal coverage ≥ target on simulated calibrated probabilities (unit test). Real-data coverage: see `artifacts/results.json` after evaluation.
