#!/bin/bash
# Runs a command inside the solver container, with the project folder mounted. Example: ./solvers.sh python -m sim.validate
cd "$(dirname "$0")"
MSYS_NO_PATHCONV=1 exec docker run ${FP_PIN:+--cpuset-cpus $FP_PIN} --rm --name "fast-physics-${FP_NAME:-run}-$RANDOM" --cpus "${FP_CPUS:-3}" --memory 2500m --shm-size 1g --network none \
  -v "$(pwd -W 2>/dev/null || pwd):/work" fast-physics-solvers:1 micromamba run -n sim "$@"
