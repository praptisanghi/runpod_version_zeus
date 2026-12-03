#!/usr/bin/env bash
# One-time setup: Python packages, headless-rendering libraries, and a self-test.
#   ./setup.sh                     # into the current Python (RunPod / GCP images)
#   VENV=1 ./setup.sh              # into ./.venv  (then: source .venv/bin/activate)
#   PYTHON=/path/to/python ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

if [ "${VENV:-0}" = "1" ]; then
  "$PY" -m venv .venv && . .venv/bin/activate && PY=python
fi

# Libraries MuJoCo needs to render without a screen (--video). Only as root with apt.
if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" = "0" ]; then
  echo "[setup] installing rendering libraries (libegl1, libgl1, libosmesa6)"
  apt-get update -qq >/dev/null && \
    apt-get install -y -qq --no-install-recommends libegl1 libgl1 libosmesa6 >/dev/null || \
    echo "[setup] WARNING: apt-get failed; --video may not work (everything else will)"
fi

"$PY" -c "import torch" 2>/dev/null || { echo "[setup] installing torch"; "$PY" -m pip install -q torch; }
"$PY" -m pip install -q -r requirements.txt

"$PY" - <<'PY'
import torch, mujoco, stable_baselines3 as sb3
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (training uses the CPU only)"
print(f"[setup] torch {torch.__version__}  mujoco {mujoco.__version__}  sb3 {sb3.__version__}  GPU: {gpu}")
PY
"$PY" run.py --selftest
echo "[setup] ok. Next: python run.py --robot examples/simple_biped.urdf"
