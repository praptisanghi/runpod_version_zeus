#!/usr/bin/env bash
# Score checkpoints of a run on the firmware estimator under the pass-bar conditions,
# on SELECTION starts (seeds 1000..1095), never on the pass bar's own starts (100..195).
#   RUN=z2_hwobs_ft3M bash select_ckpt.sh 1000000 2000000 3000000
# Output: eval/select_<run>.tsv  (steps, full walks /96, mean alive s)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/zeusvenv/bin/python}
DEPLOY=${ZEUS_DEPLOY:-$(cd ../../.. && pwd)/zeus_8dof_deploy}
FIRMWARE=${FIRMWARE:-$(dirname "$DEPLOY")/stm32_zeuss}
export ZEUS_MESHDIR=${ZEUS_MESHDIR:-$DEPLOY/zeus_description/meshes}
RUN=${RUN:?set RUN}
OUT=eval/select_${RUN}.tsv
mkdir -p eval
for step in "$@"; do
  b=$(mktemp -d)/bundle
  $PY export_bundle.py --run "$RUN" --name sel --checkpoint "$step" --out "$b" \
      --baseline "$DEPLOY/zeus_control_interface/policy/z1_softland_tol05" > /dev/null
  line=$($PY "$DEPLOY/zeus_control_interface/sim_check/estimator_loop.py" --firmware "$FIRMWARE" \
      --policy "$b" --starts 96 --modes est --imu-noise measured --mount-deg 2 --switch-gap 0.5:3 \
      --floor-offset 0 --seed-base 1000 --json "eval/select_${RUN}_${step}.json" | grep -E '^est ')
  full=$(echo "$line" | sed -E 's/^est +([0-9]+)\/.*/\1/'); mean=$(echo "$line" | sed -E 's/.*mean alive ([0-9.]+) s/\1/')
  printf '%s\t%s\t%s\n' "$step" "$full" "$mean" | tee -a "$OUT"
  rm -rf "$(dirname "$b")"
done
