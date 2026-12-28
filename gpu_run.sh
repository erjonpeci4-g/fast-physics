#!/bin/bash
# Runs a command in the JAX container with the graphics card, in the shared queue. Example: ./gpu_run.sh python -m ml.train --name final
cd "$(dirname "$0")"
D="$(pwd -W 2>/dev/null || pwd)"
export MSYS_NO_PATHCONV=1
RUN=(docker run --rm --name "fast-physics-gpu-$RANDOM" --gpus all --cpus 3 --memory 4g --network none -v "$D:/work" -v fast-physics-xla:/root/.cache fast-physics-jax:1 "$@")
Q="$D/../gpu.py"
if [ -f "$Q" ]; then exec python "$Q" fast-physics "${RUN[@]}"; else exec "${RUN[@]}"; fi
