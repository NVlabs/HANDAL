# HANDAL (IROS 2023) replication image: CPU-only, headless.
#
# Build:
#   docker build -t osrr/nvlabs__handal:demo .
# Run the demo (Table II recount, mask regeneration check, pipeline front end):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/nvlabs__handal:demo
# Keep outputs / downloads (about 0.3 GB) on the host and choose stages:
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <out>:/data \
#     -e HANDAL_OUT=/data -e DEMO_STAGES="table2 masks frontend" osrr/nvlabs__handal:demo
#
# Data are read from the authors' public Google Drive (dataset CC BY-NC-SA 4.0):
# only ZIP directories and a few scene files are fetched with HTTP range requests.
# The Instant-NGP stages of run.sh (per-scene neural field optimisation) and the
# interactive Open3D GUI steps are not run; see docker/REPLICATION_LOG.md.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MAKEFLAGS=-j3 \
    EGL_PLATFORM=surfaceless \
    PYOPENGL_PLATFORM=egl \
    HANDAL_ROOT=/opt/handal \
    NGP_SCRIPTS=/opt/ngp_scripts

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates unzip \
        colmap libgl1 libegl1 libegl-mesa0 libgles2 libgbm1 libglib2.0-0 libgomp1 \
        libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Python deps of requirements.txt, pinned to the toolkit's era (early 2024).
# bop_toolkit pins PyOpenGL==3.1.0, whose EGL support is incomplete: install it
# without deps and add a newer PyOpenGL / vispy for the headless EGL renderer.
RUN pip3 install "numpy<2" scipy==1.12.0 tqdm==4.66.2 rich==13.7.1 \
        opencv-python-headless==4.9.0.80 decord==0.6.0 open3d==0.18.0 \
        "trimesh[easy]==4.3.1" "flask>=2.2.5" \
        PyOpenGL==3.1.7 vispy==0.14.2 pypng==0.20220715.0 pytz cython imageio==2.34.0 \
    && pip3 install --no-deps \
        "git+https://github.com/thodan/bop_toolkit.git@2fe516b04173dba5c19d34af3b671af2ff130f7c" \
    && pip3 uninstall -y opencv-python 2>/dev/null; \
    python3 -c "import cv2, decord, open3d, trimesh, bop_toolkit_lib; print('deps ok', cv2.__version__)"

# instant-ngp's COLMAP front end (colmap2nerf.py), pinned; run.sh calls it from
# $CONFIG_NGP_PATH/scripts. Only this script is needed (no CUDA build).
RUN mkdir -p $NGP_SCRIPTS && curl -fsSL -o $NGP_SCRIPTS/colmap2nerf.py \
    https://raw.githubusercontent.com/NVlabs/instant-ngp/cc749144b0665ff7adeee6c57787573fa3b45787/scripts/colmap2nerf.py

COPY docker/colmap_cpu.sh /usr/local/bin/colmap
COPY . /opt/handal

RUN useradd -m -u 1000 handal
USER handal
WORKDIR /home/handal
CMD ["bash", "/opt/handal/docker/demo/run_demo.sh"]
