# JAX with the graphics card. JAX has no Windows build that uses the card, so training runs in this Linux container.
FROM python:3.12-slim
RUN pip install --no-cache-dir "jax[cuda12]==0.12.2" optax==0.2.6 numpy==2.3.5 scipy==1.16.3
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
WORKDIR /work
