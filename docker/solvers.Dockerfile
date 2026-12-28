# All four physics tools in one image: OpenFOAM, SU2, FEniCSx, Elmer (plus Gmsh for the meshes).
FROM opencfd/openfoam-run:2512@sha256:707421ab7d1e5201d86723945a6649490e292a0c46ed03d36982449e6b3b7243
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates gnupg bzip2 \
 && . /etc/os-release \
 && curl -4 -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x$(curl -4 -fsSL https://api.launchpad.net/1.0/~elmer-csc-ubuntu/+archive/ubuntu/elmer-csc-ppa | grep -o '"signing_key_fingerprint": "[A-F0-9]*"' | cut -d'"' -f4)" | gpg --dearmor -o /usr/share/keyrings/elmer.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/elmer.gpg] http://ppa.launchpad.net/elmer-csc-ubuntu/elmer-csc-ppa/ubuntu $VERSION_CODENAME main" > /etc/apt/sources.list.d/elmer.list \
 && apt-get update && apt-get install -y --no-install-recommends elmerfem-csc && rm -rf /var/lib/apt/lists/*
RUN curl -4 -fsSL https://github.com/mamba-org/micromamba-releases/releases/download/2.3.3-0/micromamba-linux-64 -o /usr/local/bin/micromamba && chmod +x /usr/local/bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/mamba OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN micromamba create -y -n sim -c conda-forge python=3.12 fenics-dolfinx=0.11.0 python-gmsh=4.15 scipy=1.16 numpy matplotlib-base && micromamba clean -afy
RUN micromamba create -y -n su2 -c conda-forge su2=8.5.0 && micromamba clean -afy
COPY sim/velocity_from_file.f90 /opt/elmer/
RUN cd /opt/elmer && elmerf90 -o velocity_from_file.so velocity_from_file.f90
WORKDIR /work
ENTRYPOINT []
CMD ["bash"]
