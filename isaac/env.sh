# source isaac/env.sh  -- activate the Isaac Sim / Isaac Lab environment made by isaac/setup_isaac.sh
# install root: $ISAAC_ROOT, else /workspace (RunPod volume) if it exists, else $HOME (e.g. /root)
if [ -n "${ISAAC_ROOT:-}" ]; then ROOT=$ISAAC_ROOT; elif [ -d /workspace ]; then ROOT=/workspace; else ROOT=$HOME; fi
# shellcheck disable=SC1091
source "$ROOT/isaac-env/bin/activate"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export PIP_CACHE_DIR=$ROOT/.cache/pip
echo "[isaac] $(python --version), Isaac Lab at $ROOT/IsaacLab"
