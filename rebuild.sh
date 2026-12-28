#!/bin/bash
# Everything from nothing to the final numbers. Each part skips what is already done, so it can be stopped and started again.
# Needs Docker and the two images (see README.md). About a day of computing on a busy laptop, a few hours on a quiet one.
set -e
cd "$(dirname "$0")"
sims() { until ./solvers.sh python -u -m sim.run_cases "$@" 2>&1 | tee -a sims.log | grep -q '^done'; do sleep 5; done; }
./solvers.sh python -m sim.validate
sims
sims --examples
sims --check
./solvers.sh python -m sim.compare
./gpu_run.sh python -m ml.baselines
for f in ellipse rectangle triangle polygon blob; do ./gpu_run.sh python -m ml.train --name no-$f --leave-out $f --seeds 0 1 2; done
./gpu_run.sh python -m ml.train --name final --seeds 0 1 2
./gpu_run.sh python -m ml.trust
./gpu_run.sh python -m ml.score
python -m ml.export
