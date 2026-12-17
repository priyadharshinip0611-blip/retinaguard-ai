# RetinaGuard AI — 3-minute pitch

**Hook.** "Published DR models claim 90–97% accuracy. But a screening tool that is 85% right and *doesn't know which 15%* is dangerous. RetinaGuard grades the eye **and tells you when not to trust itself**."

**Problem.** DR is a leading cause of preventable blindness; specialists are scarce. Existing deep-learning papers compare backbones on one dataset with random splits. In a clinic the camera changes, photos are blurry or dark, and borderline grades are common — models fail silently and confidently.

**Solution — a reliability layer around the grader**
1. *Quality gate* — learned from synthetically degraded images (no labelled bad photos needed) → RETAKE.
2. *Ensemble* of EfficientNet-B0, ResNet50, DenseNet121, MobileNetV3, temperature-calibrated; disagreement = epistemic uncertainty.
3. *Ordinal conformal prediction* — outputs a grade range ("Grade 2–3") with a ≥90% coverage guarantee.
4. *Grad-CAM + focus check* — is the heat inside the retina and concentrated?
5. *Learned reliability score* = P(grade correct) from 6 signals; threshold tuned to a target accuracy (not a hand-set 0.7).
6. *Triage*: **ACCEPT / REFER / RETAKE.**

**Novelty (honest).** Components exist; the contribution is the integrated, guarantee-bearing reliability layer: conformal ordinal ranges + one learned score + label-free quality gate + CAM-focus signal, evaluated train-on-APTOS → test on unseen IDRiD and Messidor-2 and on corrupted photos.

**Efficiency.** 256 px images cached once; small ensemble (~170 MB total weights); inference ≈ sub-second on a laptop; runs on CPU/MPS/CUDA; no extra training for uncertainty (post-hoc calibration on a 10% split).

**Evidence to show (from `artifacts/results.json`, `evaluation.png`).** accuracy/QWK with 95% CIs; risk–coverage vs max-probability baseline; conformal coverage; referral rate rising on external/corrupted data; ablation of each signal.

**Demo (60 s).** `ARTIFACTS=artifacts streamlit run app.py` → upload a clean image (ACCEPT) → upload a blurred one (RETAKE) → upload a borderline/external one (REFER, grade range + heatmap).

**Limits.** Public data, noisy labels, not clinically validated, not a medical device. Next: lesion masks (IDRiD), DME, mobile deployment, prospective study.
