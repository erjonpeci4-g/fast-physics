#!/bin/bash
# The networks with one family left out (for the warning), then the final ones. Each takes its own turn on the card.
cd "$(dirname "$0")"; mkdir -p logs
for f in ellipse rectangle triangle polygon blob; do ./gpu_run.sh python -m ml.train --name no-$f --leave-out $f --seeds 0 1 2 --epochs 150 >> logs/train.log 2>&1; done
./gpu_run.sh python -m ml.train --name final --seeds 0 1 2 --epochs 150 >> logs/train.log 2>&1
