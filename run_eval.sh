#!/bin/bash
# Waits for all four backbones, then evaluates (APTOS test + IDRiD + Messidor-2 + corrupted APTOS), then builds the deck.
cd "$(dirname "$0")"; export PYTHONPATH=$PWD
while [ $(ls logs/*.done 2>/dev/null | wc -l) -lt 4 ]; do sleep 60; done
python3 -m retinaguard.evaluate --artifacts artifacts --ext idrid data/cache/idrid.csv data/cache/idrid --ext messidor2 data/cache/messidor2.csv data/cache/messidor2 2>&1 | tee logs/evaluate.log
python3 make_deck.py artifacts ../docs/RetinaGuard_pitch.pptx 2>&1 | tee -a logs/evaluate.log
touch logs/eval.done
