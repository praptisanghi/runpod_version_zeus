#!/usr/bin/env bash
# One-time setup of Isaac Sim 5.1 + Isaac Lab 2.3.2 (pip, Python 3.11) for isaac/ on a Linux GPU box.
#   bash isaac/setup_isaac.sh                 # installs into /workspace if it exists, else $HOME
#   ISAAC_ROOT=/some/dir bash isaac/setup_isaac.sh
# Afterwards, in every new terminal:  source isaac/env.sh
# Takes ~20-40 min and ~40 GB the first time; re-running skips what is already installed.
set -euo pipefail
cd "$(dirname "$0")/.."
# install root: $ISAAC_ROOT, else /workspace (RunPod volume) if it exists, else $HOME (e.g. /root)
if [ -n "${ISAAC_ROOT:-}" ]; then ROOT=$ISAAC_ROOT; elif [ -d /workspace ]; then ROOT=/workspace; else ROOT=$HOME; fi
VENV=$ROOT/isaac-env
LAB=$ROOT/IsaacLab
LAB_TAG=v2.3.2
export PIP_CACHE_DIR=$ROOT/.cache/pip UV_CACHE_DIR=$ROOT/.cache/uv
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y

say() { echo -e "\n[isaac-setup] $*"; }

# ---- 1. checks that save an hour of confusion later ----
glibc=$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$')
if [ "$(printf '%s\n' 2.35 "$glibc" | sort -V | head -1)" != 2.35 ]; then
  echo "[isaac-setup] STOP: GLIBC $glibc < 2.35. Use an Ubuntu 22.04+ image (e.g. RunPod PyTorch, ubuntu2204)."; exit 1
fi
command -v nvidia-smi >/dev/null || { echo "[isaac-setup] STOP: no nvidia-smi: this needs an NVIDIA GPU pod."; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$gpu" in *A100*|*H100*|*H200*|*B200*|*V100*)
  echo "[isaac-setup] WARNING: $gpu has no RT cores; Isaac Sim needs an RTX GPU (RTX 4090, L40S, A6000, RTX 6000 Ada...)";;
esac
if ! ldconfig -p | grep -q libGLX_nvidia.so.0; then
  cat <<'EOF'
[isaac-setup] STOP: the NVIDIA graphics/Vulkan driver libraries are not in this container
  (libGLX_nvidia.so.0 missing). Isaac Sim needs them even headless.
  Fix on RunPod: Edit Pod (or the template) -> Environment Variables -> add
      NVIDIA_DRIVER_CAPABILITIES = all
  then restart the pod and run this script again.
EOF
  exit 1
fi

mkdir -p "$ROOT"
free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
echo "[isaac-setup] installing into $ROOT ($free_gb GB free)"
if [ ! -x "$VENV/bin/python" ] && [ "${free_gb:-0}" -lt 40 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "[isaac-setup] STOP: about 40 GB is needed in $ROOT, only $free_gb GB free."
  echo "  Give the pod a bigger container disk / volume, or ISAAC_ROOT=<dir with space> (FORCE=1 to try anyway)."
  exit 1
fi

# ---- 2. system packages ----
if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
  say "apt packages"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    git cmake build-essential libglu1-mesa libgl1 libegl1 libxt6 libxrandr2 libxinerama1 \
    libxcursor1 libxi6 libsm6 libice6 libxext6 libxrender1 libvulkan1 vulkan-tools ffmpeg >/dev/null
fi
# Vulkan loader needs an ICD file pointing at the driver; some images lack it
if [ "$(id -u)" = 0 ] && [ ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -e /etc/vulkan/icd.d/nvidia_icd.json ]; then
  say "adding /usr/share/vulkan/icd.d/nvidia_icd.json"
  mkdir -p /usr/share/vulkan/icd.d
  cat > /usr/share/vulkan/icd.d/nvidia_icd.json <<'EOF'
{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}
EOF
fi

# ---- 3. Python 3.11 venv (uv fetches the interpreter) ----
if [ ! -x "$VENV/bin/python" ]; then
  say "Python 3.11 venv at $VENV"
  python3 -m pip install -q uv 2>/dev/null || pip install -q uv
  uv venv --seed --python 3.11 "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip

# ---- 4. torch + Isaac Sim (versions from the Isaac Lab 2.3 install guide) ----
if ! python -c "import isaacsim" 2>/dev/null; then
  say "torch 2.7.0 (cu128)"
  python -m pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
  say "Isaac Sim 5.1.0 (large download)"
  python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
fi

# ---- 5. Isaac Lab 2.3.2 + rsl_rl ----
if [ ! -d "$LAB/.git" ]; then
  say "Isaac Lab $LAB_TAG -> $LAB"
  git clone --depth 1 --branch "$LAB_TAG" https://github.com/isaac-sim/IsaacLab.git "$LAB"
fi
# find_spec only: importing isaaclab_* needs the running simulator (pxr)
have() { python -c "import importlib.util as u, sys; m=[x for x in sys.argv[1:] if u.find_spec(x) is None]; print('missing:', *m) if m else None; sys.exit(1 if m else 0)" "$@"; }
if ! have isaaclab isaaclab_assets isaaclab_rl isaaclab_tasks rsl_rl >/dev/null; then
  say "installing Isaac Lab (rsl_rl)"
  # build helpers first: some Isaac Lab deps (e.g. flatdict) still need pkg_resources to build
  python -m pip install -q "setuptools<81" wheel
  python -m pip install -q --no-build-isolation flatdict==4.0.1 || true
  (cd "$LAB" && ./isaaclab.sh --install rsl_rl) || true
  # isaaclab.sh can skip a package without failing: install any that is still missing, one by
  # one, so pip prints the real error
  for pkg in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl; do
    if ! have "$pkg" >/dev/null; then
      say "installing $pkg"
      extra=""; [ "$pkg" = isaaclab_rl ] && extra="[rsl-rl]"
      python -m pip install --no-build-isolation -e "$LAB/source/$pkg$extra"
    fi
  done
fi
python -m pip install -q tensorboard
# rsl_rl pulls the newest tensordict, which needs a newer torch than Isaac Lab 2.3's 2.7
python -m pip install -q "tensordict>=0.8,<0.9"
# MP4 recording (play.py --video)
python -m pip install -q moviepy imageio-ffmpeg

python - <<'PY'
import importlib.metadata as md
for p in ("isaacsim", "isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "rsl-rl-lib", "torch"):
    try: print(f"[isaac-setup] {p} {md.version(p)}")
    except md.PackageNotFoundError: print(f"[isaac-setup] {p} NOT INSTALLED")
PY
if ! have isaacsim isaaclab isaaclab_assets isaaclab_rl isaaclab_tasks rsl_rl torch || ! python -c "from rsl_rl.runners import OnPolicyRunner"; then
  echo "[isaac-setup] FAILED: a package above does not import; send the last 40 lines of the log"; exit 1
fi
say "ok. Next:  bash isaac/run.sh check"
