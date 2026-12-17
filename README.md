# RetinaGuard AI

Reliability-aware diabetic-retinopathy grading: quality gate → multi-backbone ensemble → ordinal conformal grade range →
Grad-CAM → learned reliability score → **ACCEPT / REFER / RETAKE** triage. Research prototype, not a medical device.

## Status
- Code is complete and was smoke-tested end-to-end on **synthetic** images (`retinaguard/synthetic.py`) — that only proves the plumbing.
- **No real results exist yet.** APTOS 2019 / IDRiD need a Kaggle / IEEE-DataPort login, so train on real data (below) before quoting any number.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export PYTHONPATH=$PWD
```

## Run on real data (≈ APTOS 3,662 images; Apple-silicon MPS / CUDA / Colab all work)
```bash
# 1. download APTOS 2019 (kaggle competitions download -c aptos2019-blindness-detection) -> data/aptos/train.csv + train_images/
# 2. train the ensemble, one backbone at a time (same split for all)
for a in resnet50 densenet121 efficientnet_b0 mobilenet_v3_large; do
  python -m retinaguard.train --csv data/aptos/train.csv --img-dir data/aptos/train_images --arch $a --epochs 12 --size 256 --out artifacts
done
# 3. IDRiD (external, unseen): data/idrid/labels.csv (columns "Image name","Retinopathy grade") + images
python -m retinaguard.evaluate --artifacts artifacts --ext-csv data/idrid/labels.csv --ext-dir data/idrid/images
# 4. app + pitch deck with your real numbers
ARTIFACTS=artifacts streamlit run app.py
python make_deck.py artifacts ../docs/RetinaGuard_pitch.pptx
```
Outputs in `artifacts/`: `results.json`, `evaluation.png` (risk-coverage, score histograms, confusion matrix), `gradcam_gallery.png`, `calibration.json`.

## Layout
`data.py` loading/preprocessing · `quality.py` label-free quality model · `models.py` backbones · `train.py` · `uncertainty.py` temperature + ensemble stats + ordinal conformal · `gradcam.py` · `reliability.py` meta-model + triage · `evaluate.py` · `infer.py` · `app.py`.

## Splits
Stratified 70/10/10/10 → train / val (checkpoint selection) / cal (temperature, conformal quantile, reliability model, triage threshold) / test. IDRiD is never touched during training or calibration.

## v2 improvements (see `notebooks/colab_train_v2.ipynb`)
Ordinal soft-label loss, colour/camera domain augmentation, class-conditional (Mondrian) conformal ranges, and distillation of the ensemble
into one MobileNetV3 student; `python -m retinaguard.benchmark` reports accuracy, size and CPU latency. v1 results are kept in `artifacts/` for before/after comparison.
