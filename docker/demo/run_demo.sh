#!/bin/bash
# HANDAL replication demo (CPU only, headless). Stages (DEMO_STAGES, default all):
#   table2   - recount Table II (instances / videos / frames per category) from
#              the ZIP central directories of the 17 released archives
#   masks    - rerun scripts/generate_bop_masks.py on two released test scenes
#              and compare the masks with the released ones (IoU)
#   frontend - non-neural front end of run.sh on the drill_reference example
#              (sharpest frames, COLMAP poses, masking, initial BOP files)
# Outputs go to $HANDAL_OUT (default: a new temporary directory).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
HANDAL_OUT=${HANDAL_OUT:-$(mktemp -d -t handal_demo.XXXXXX)}
export HANDAL_OUT
STAGES=${DEMO_STAGES:-table2 masks frontend}
echo "[demo] stages: $STAGES; outputs in $HANDAL_OUT"
declare -A RES
for st in $STAGES; do
  t0=$(date +%s)
  case $st in
    table2) python3 "$HERE/table2_stats.py" --out "$HANDAL_OUT" ;;
    masks) python3 "$HERE/mask_check.py" --out "$HANDAL_OUT" ;;
    frontend) bash "$HERE/frontend.sh" ;;
    *) echo "[demo] unknown stage $st"; false ;;
  esac
  if [ $? -eq 0 ]; then RES[$st]=PASS; else RES[$st]=FAIL; fi
  echo "[demo] stage $st: ${RES[$st]} ($(( $(date +%s) - t0 )) s)"
done
overall=PASS
summary=""
for st in $STAGES; do
  summary="$summary $st=${RES[$st]}"
  [ "${RES[$st]}" = PASS ] || overall=FAIL
done
echo "[demo] RESULT: $overall ($summary )"
[ "$overall" = PASS ]
