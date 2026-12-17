#!/bin/bash
# Trains the 4-backbone ensemble on cached APTOS (256px). Resumable: skips backbones whose checkpoint exists.
cd "$(dirname "$0")"; export PYTHONPATH=$PWD
for a in efficientnet_b0 resnet50 densenet121 mobilenet_v3_large; do
  [ -f artifacts/$a.pt ] && [ -f logs/$a.done ] && continue
  python3 -m retinaguard.train --csv data/cache/aptos.csv --img-dir data/cache/aptos --arch $a --epochs 15 --size 256 --bs 32 --out artifacts 2>&1 | tee logs/train_$a.log && touch logs/$a.done
done
