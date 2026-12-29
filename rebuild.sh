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
sims --hard
sims --coarse .5 .35 .25 .18
./solvers.sh python -m sim.compare
./gpu_run.sh python -m ml.baselines
./train_all.sh
./gpu_run.sh python -m ml.trust
./gpu_run.sh python -m ml.score
./gpu_run.sh python -m ml.hard
python -m ml.export
# does a second run agree?
./gpu_run.sh python -m ml.train --name repeat --seeds 0 --epochs 150
./gpu_run.sh python -m ml.repeat
./solvers.sh python -m ml.repeat --simulations
