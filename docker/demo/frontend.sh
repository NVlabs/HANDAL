#!/bin/bash
# Run the non-neural front end of the HANDAL annotation pipeline (run.sh) on
# the authors' drill_reference example: sharpest-frame selection, COLMAP
# camera poses (with run.sh's own >=90 % registration check), object masking
# and the initial BOP camera/pose files. The Instant-NGP stages that follow in
# run.sh optimise a neural field per scene (network training), which is out
# of scope here, so the pipeline is stopped before them.
#
# Pass criterion (fixed before the first run): COLMAP poses for >= 90 % of the
# extracted frames (run.sh's check), and masked images plus initial BOP
# annotations written for every posed frame.
set -o pipefail
ROOT=${HANDAL_ROOT:-/opt/handal}
OUT=${HANDAL_OUT:?set HANDAL_OUT}
NGP=${NGP_SCRIPTS:-/opt/ngp_scripts}
SCENE="$OUT/drill_reference"
EXAMPLE_ID=1aqENczlzK8dRPh8wf-VTkQqgkLMA7zOQ   # drill_reference.zip (README example)

fail() { echo "[frontend] $*"; echo "[frontend] RESULT: FAIL"; exit 1; }

if [ ! -f "$SCENE/input.mov" ]; then
  mkdir -p "$OUT/download" || fail "cannot create $OUT/download"
  curl -fsSL --retry 5 -o "$OUT/download/drill_reference.zip" \
    "https://drive.usercontent.google.com/download?id=${EXAMPLE_ID}&export=download&confirm=t" \
    || fail "example download failed"
  (cd "$OUT" && unzip -q -o download/drill_reference.zip) || fail "unzip failed"
fi
# same configuration chain as run.sh
# shellcheck disable=SC1091
source "$ROOT/config/default_config.sh"
# shellcheck disable=SC1091
[ -f "$SCENE/config.sh" ] && source "$SCENE/config.sh"
echo "[frontend] CONFIG_FRAME_COUNT=$CONFIG_FRAME_COUNT CONFIG_AABB_SCALE=$CONFIG_AABB_SCALE CONFIG_MASK_DIR=$CONFIG_MASK_DIR CONFIG_BOP_ID=$CONFIG_BOP_ID"

t0=$(date +%s)
if ! ls "$SCENE"/images_scene/*.jpg >/dev/null 2>&1; then
  python3 "$ROOT/scripts/extract_sharpest_frames.py" "$SCENE/input.mov" "$SCENE/images_scene" \
    --min_sharpness_window_size -1 --max_frame_count "$CONFIG_FRAME_COUNT" --image_ext jpg \
    || fail "frame extraction failed"
fi
if [ ! -f "$SCENE/n_extracted.txt" ]; then
  find "$SCENE/images_scene" -name '*.jpg' | wc -l > "$SCENE/n_extracted.txt"
fi
n_images=$(cat "$SCENE/n_extracted.txt")
n_video=$(python3 -c "import sys; from decord import VideoReader; print(len(VideoReader(sys.argv[1])))" "$SCENE/input.mov")
echo "[frontend] frames: $n_images sharpest frames selected from $n_video video frames ($(( $(date +%s) - t0 )) s)"

# COLMAP with run.sh's matcher loop: sequential first; if fewer than 90 % of the
# frames are posed, keep that result as transforms_scene_sequential.json and
# retry with the exhaustive matcher.
pose_ok=0
for matcher in sequential exhaustive; do
  t1=$(date +%s)
  if [ -f "$SCENE/transforms_scene_$matcher.json" ]; then
    n_posed=$(grep -c transform_matrix "$SCENE/transforms_scene_$matcher.json")
    echo "[frontend] COLMAP ($matcher matcher): earlier run kept, $n_posed / $n_images frames posed"
    continue
  fi
  if [ ! -f "$SCENE/transforms_scene.json" ]; then
    mkdir -p "$SCENE/colmap_$matcher"
    (cd "$SCENE" && python3 "$NGP/colmap2nerf.py" --run_colmap --images images_scene \
        --out transforms_scene.json --overwrite --aabb_scale "$CONFIG_AABB_SCALE" \
        --colmap_matcher "$matcher" --colmap_db "colmap_$matcher/colmap.db" \
        --text "colmap_$matcher/colmap_text") > "$SCENE/colmap_$matcher.log" 2>&1 \
      || { tail -20 "$SCENE/colmap_$matcher.log"; fail "COLMAP ($matcher) failed"; }
    python3 "$ROOT/scripts/edit_transforms_file.py" "$SCENE/transforms_scene.json" --sort_frames \
      || fail "edit_transforms_file failed"
  fi
  n_posed=$(grep -c transform_matrix "$SCENE/transforms_scene.json")
  echo "[frontend] COLMAP ($matcher matcher, CPU): $n_posed / $n_images frames posed ($(( $(date +%s) - t1 )) s)"
  if [ $(( n_posed * 10 )) -ge $(( n_images * 9 )) ]; then
    pose_ok=1
    break
  fi
  mv "$SCENE/transforms_scene.json" "$SCENE/transforms_scene_$matcher.json"
done
if [ "$pose_ok" != 1 ]; then
  # same as run.sh: keep the exhaustive result for the remaining (reported) steps
  cp "$SCENE/transforms_scene_exhaustive.json" "$SCENE/transforms_scene.json"
  echo "[frontend] COLMAP posed fewer than 90 % of the frames with both matchers (run.sh would stop here)"
fi
python3 "$ROOT/scripts/edit_transforms_file.py" "$SCENE/transforms_scene.json" \
  --remove_omitted_frames_from_dir "$SCENE/images_scene" || fail "edit_transforms_file failed"

python3 "$ROOT/scripts/mask_images.py" "$SCENE/images_scene" "$SCENE/$CONFIG_MASK_DIR" \
  "$SCENE/images_object" --standardized_masks_dir "$SCENE/masks_object" || fail "mask_images failed"
python3 "$ROOT/scripts/edit_transforms_file.py" "$SCENE/transforms_scene.json" \
  --output_file "$SCENE/transforms_object.json" --set_aabb_scale 1 \
  --edit_frame_file_path "images_scene/" "images_object/" --edit_frame_file_path ".jpg" ".png" \
  || fail "transforms_object failed"
python3 "$ROOT/scripts/generate_gt_bop.py" "$SCENE/bop_raw" \
  --camera_poses_fn "$SCENE/transforms_scene.json" --bop_object_id "$CONFIG_BOP_ID" \
  --output_fn_tag "_initial" || fail "generate_gt_bop failed"

python3 "$(dirname "$0")/frontend_summary.py" "$SCENE" "$n_images" "$pose_ok"
