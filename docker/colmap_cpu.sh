#!/bin/bash
# COLMAP wrapper installed as /usr/local/bin/colmap: Ubuntu's COLMAP has no
# CUDA, and its OpenGL SiftGPU path needs a display. Force the CPU SIFT
# extractor/matcher so instant-ngp's colmap2nerf.py runs headless.
set -e
sub="$1"
case "$sub" in
  feature_extractor) exec /usr/bin/colmap "$@" --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads "${COLMAP_THREADS:-3}" ;;
  *_matcher) exec /usr/bin/colmap "$@" --SiftMatching.use_gpu 0 --SiftMatching.num_threads "${COLMAP_THREADS:-3}" ;;
  mapper) exec /usr/bin/colmap "$@" --Mapper.num_threads "${COLMAP_THREADS:-3}" ;;
  *) exec /usr/bin/colmap "$@" ;;
esac
