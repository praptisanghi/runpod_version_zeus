#!/usr/bin/env bash
# One entry point for the Isaac Lab path. Run from anywhere, one command per line:
#
#   bash isaac/run.sh setup     install Isaac Sim 5.1 + Isaac Lab 2.3.2 (once, ~30 min)
#   bash isaac/run.sh check     robot loads and stands (no window)          -> PASS
#   bash isaac/run.sh see       same, in an Isaac Sim window (desktop pods)
#   bash isaac/run.sh smoke     10 training iterations                       -> PASS
#   bash isaac/run.sh train     full training in the background (1500 iterations)
#   bash isaac/run.sh status    is it training? progress so far
#   bash isaac/run.sh stop      stop training (resume later with: train)
#   bash isaac/run.sh play      walking verdict + MP4 video (no window)
#   bash isaac/run.sh watch     watch the trained robots walk in a window (desktop pods)
#   bash isaac/run.sh export    trained policy -> folder + zip for the robot (run_policy.py)
#   bash isaac/run.sh zip       pack results into isaac_results.zip for download
#   bash isaac/run.sh send      send results to your PC with a one-time code (send video / send policy)
#   bash isaac/run.sh doctor    print everything needed to diagnose a problem
#
# Nothing to source or activate first: this script does it.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
if [ -n "${ISAAC_ROOT:-}" ]; then ROOT=$ISAAC_ROOT; elif [ -d /workspace ]; then ROOT=/workspace; else ROOT=$HOME; fi
VENV=$ROOT/isaac-env
PY=$VENV/bin/python
LOG=$REPO/isaac_train.log
PIDF=$REPO/isaac/.train.pid
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PIP_CACHE_DIR=$ROOT/.cache/pip PYTHONUNBUFFERED=1

ok()   { echo -e "\n\033[1;32m[zeus] $*\033[0m"; }
bad()  { echo -e "\n\033[1;31m[zeus] $*\033[0m"; }
next() { echo -e "\033[1;36m[zeus] NEXT:  bash isaac/run.sh $*\033[0m"; }

need_env() {
  if [ ! -x "$PY" ]; then bad "Isaac is not installed in $VENV yet."; next setup; exit 1; fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  # known breakage: a newer tensordict than torch 2.7 supports (rsl_rl imports it)
  if ! "$PY" -c "from rsl_rl.runners import OnPolicyRunner" >/dev/null 2>&1; then
    echo "[zeus] repairing rsl_rl dependencies (tensordict)..."
    "$PY" -m pip install -q "tensordict>=0.8,<0.9" >/dev/null 2>&1
    if ! "$PY" -c "from rsl_rl.runners import OnPolicyRunner"; then
      bad "rsl_rl does not import (error above)."; next "setup   (then try again)"; exit 1
    fi
  fi
}

training_pid() {
  local p; p=$(cat "$PIDF" 2>/dev/null) || return 1
  kill -0 "$p" 2>/dev/null && echo "$p"
}

need_display() {
  if [ -z "${DISPLAY:-}" ]; then
    for x in /tmp/.X11-unix/X*; do [ -S "$x" ] && export DISPLAY=":${x##*/X}" && break; done
  fi
  if [ -z "${DISPLAY:-}" ]; then
    bad "No desktop on this pod, so no window can open. Use the video instead:"; next play; exit 1
  fi
  echo "[zeus] window on DISPLAY=$DISPLAY (look at the KasmVNC desktop tab)"
  if p=$(training_pid); then
    echo "[zeus] note: training (pid $p) is running; the window will be slow and slow it down"
  fi
}

# logs of the active robot only (isaac/logs/<urdf name>_walk), smoke runs excluded
ROBOT=$(sed -n 's/^URDF *= *"\(.*\)".*/\1/p' isaac/zeus_lab/robot_settings.py); ROBOT=$(basename "${ROBOT%.*}")
EXP=isaac/logs/${ROBOT}_walk
latest_ckpt() { ls -t "$EXP"/*/model_*.pt 2>/dev/null | grep -v "_smoke/" | head -1; }

cmd=${1:-help}; shift || true
case "$cmd" in
  setup)
    bash isaac/setup_isaac.sh 2>&1 | tee isaac_setup.log
    if [ "${PIPESTATUS[0]}" = 0 ]; then ok "setup PASS"; next check; else bad "setup FAILED: send a screenshot of the lines above"; next doctor; exit 1; fi
    ;;
  check)
    need_env
    if "$PY" isaac/check_robot.py --headless "$@" 2>&1 | tee isaac_check.log | grep -E "^\[(check|zeus)\]|Error|error:|Traceback"; then :; fi
    if grep -q "^\[check\] PASS" isaac_check.log; then ok "check PASS"; next smoke; else bad "check FAILED: send isaac_check.log (or a screenshot of the lines above)"; exit 1; fi
    ;;
  see)
    need_env; need_display
    "$PY" isaac/check_robot.py --seconds "${1:-30}" 2>&1 | grep -E "^\[(check|zeus)\]|Error|Traceback"
    ;;
  smoke)
    need_env
    if p=$(training_pid); then bad "full training is running (pid $p); smoke is not needed"; next status; exit 0; fi
    rm -rf "$EXP"/*_smoke
    "$PY" isaac/train.py --headless --num_envs 256 --max_iterations 10 --run_name smoke 2>&1 | tee isaac_smoke.log \
      | grep -E "Learning iteration|Mean reward|\[train\]|Error|Traceback"
    if ls "$EXP"/*_smoke/model_*.pt >/dev/null 2>&1 && grep -q "\[train\] done" isaac_smoke.log; then
      rm -rf "$EXP"/*_smoke
      ok "smoke PASS (training loop works)"; next train
    else bad "smoke FAILED: send isaac_smoke.log (or a screenshot)"; exit 1; fi
    ;;
  train)
    need_env
    if p=$(training_pid); then ok "already training (pid $p)"; next status; exit 0; fi
    extra=(); [ -n "$(latest_ckpt)" ] && extra=(--resume) && echo "[zeus] resuming from $(latest_ckpt)"
    hl=--headless                     # VIEW=1: train in an Isaac window (all robots learning, KasmVNC desktop)
    if [ -n "${VIEW:-}" ]; then
      if [ -z "${DISPLAY:-}" ]; then
        for x in /tmp/.X11-unix/X*; do [ -S "$x" ] && export DISPLAY=":${x##*/X}" && break; done
      fi
      if [ -n "${DISPLAY:-}" ]; then hl=""; echo "[zeus] training WITH a window on DISPLAY=$DISPLAY: look at the KasmVNC desktop"
      else echo "[zeus] no desktop on this pod: training without a window"; fi
    fi
    nohup "$PY" isaac/train.py $hl "${extra[@]}" "$@" > "$LOG" 2>&1 &
    echo $! > "$PIDF"
    sleep 5
    if p=$(training_pid); then
      ok "training started (pid $p), log: $LOG. It keeps running if you close this tab."
      echo "[zeus] progress any time:  bash isaac/run.sh status      live log:  tail -f $LOG"
    else bad "training stopped at once:"; tail -20 "$LOG"; exit 1; fi
    ;;
  status)
    if p=$(training_pid); then echo "[zeus] TRAINING (pid $p)"; else echo "[zeus] not training"; fi
    [ -f "$LOG" ] || { echo "[zeus] no training log yet"; next train; exit 0; }
    grep -E "Learning iteration" "$LOG" | tail -1
    grep -E "Mean episode length|Episode_Reward/track_lin_vel|Episode_Termination/fell" "$LOG" | tail -3
    echo "[zeus] newest checkpoint: $(latest_ckpt)"
    echo "[zeus] good signs: Mean episode length -> 1000 (20 s, no fall), track_lin_vel -> ~1.4"
    grep -qE "Traceback|Error" "$LOG" && { bad "errors in the log:"; grep -E "Traceback|Error" "$LOG" | tail -5; }
    ;;
  stop)
    if p=$(training_pid); then kill "$p"; rm -f "$PIDF"; ok "stopped (checkpoints are saved every 100 iterations)"; next "train   (resumes)"
    else echo "[zeus] not training"; fi
    ;;
  play)
    need_env
    [ -n "$(latest_ckpt)" ] || { bad "no checkpoint yet: train first"; next train; exit 1; }
    "$PY" isaac/play.py --headless --video --vx "${1:-0.3}" 2>&1 | tee isaac_play.log | grep -E "^\[play\]|Error|Traceback"
    if grep -q "WALKING\|not walking" isaac_play.log; then ok "video: isaac/logs/*/<run>/videos/"; next "send video   (to your PC)"
    else
      # rendering can crash (segfault) on some pods: measure without the camera
      echo "[zeus] video run crashed; measuring again without video"
      "$PY" isaac/play.py --headless --vx "${1:-0.3}" --record "motion_vx${1:-0.3}.npz" 2>&1 | tee isaac_play.log | grep -E "^\[play\]|Error|Traceback"
      grep -q "WALKING\|not walking" isaac_play.log || { bad "play FAILED: send isaac_play.log"; exit 1; }
    fi
    ;;
  watch)
    need_env; need_display
    [ -n "$(latest_ckpt)" ] || { bad "no checkpoint yet: train first"; next train; exit 1; }
    "$PY" isaac/play.py --num_envs 16 --vx "${1:-0.3}" --seconds "${2:-60}" 2>&1 | tee isaac_watch.log | grep -E "^\[play\]|Error|Traceback"
    if ! grep -q "WALKING\|not walking" isaac_watch.log; then
      # the window crashed (GPU rendering, e.g. ECC errors): record without rendering, view it on the PC
      echo "[zeus] window crashed (this GPU can't render); recording the motion instead"
      "$PY" isaac/play.py --headless --vx "${1:-0.3}" --record "motion_vx${1:-0.3}.npz" 2>&1 | tee isaac_play.log | grep -E "^\[play\]|Error|Traceback"
      grep -q "WALKING\|not walking" isaac_play.log || { bad "play FAILED: send isaac_play.log"; exit 1; }
      ok "motion saved: motion_vx${1:-0.3}.npz"; next "send motion_vx${1:-0.3}.npz   (then on the PC: python isaac/render_motion.py motion_vx${1:-0.3}.npz)"
    fi
    ;;
  export)
    need_env
    [ -n "$(latest_ckpt)" ] || { bad "no checkpoint yet: train first"; next train; exit 1; }
    "$PY" isaac/export_policy.py "$@" 2>&1 | tee isaac_export.log
    if grep -q "^\[export\] PASS" isaac_export.log; then ok "export PASS: this folder/zip is what runs on the robot"; next "send policy   (to your PC)"
    else bad "export FAILED: send isaac_export.log"; exit 1; fi
    ;;
  zip)
    [ -d isaac/logs ] || { bad "nothing to pack yet (no isaac/logs): train first"; next train; exit 1; }
    "${PY:-python3}" -m zipfile -c isaac_results.zip isaac/logs 2>/dev/null || python3 -m zipfile -c isaac_results.zip isaac/logs
    ok "$(ls -lh isaac_results.zip | awk '{print $5}')  ->  $REPO/isaac_results.zip  "; next "send   (to your PC)"
    ;;
  send)
    bash "$REPO/send.sh" "${1:-isaac}"
    ;;
  doctor)
    echo "== robot: $ROBOT   logs: $EXP"
    echo "== repo:  $REPO  commit $(git rev-parse --short HEAD 2>/dev/null)  root $ROOT"
    echo "== gpu:   $(nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>&1)"
    echo "== libGLX_nvidia: $(ldconfig -p | grep -c libGLX_nvidia.so.0) found   DISPLAY=${DISPLAY:-none}   X sockets: $(ls /tmp/.X11-unix 2>/dev/null | tr '\n' ' ')"
    echo "== disk:  $(df -h "$ROOT" | tail -1 | awk '{print $4" free of "$2}')"
    echo "== venv:  $PY  $("$PY" --version 2>&1)"
    if [ -x "$PY" ]; then
      "$PY" - <<'PYEOF'
import importlib.metadata as md, importlib.util as u
for p in ("isaacsim", "isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "rsl-rl-lib", "tensordict", "torch", "moviepy"):
    try: v = md.version(p)
    except Exception: v = "MISSING"
    print(f"== {p:16s} {v}")
try:
    from rsl_rl.runners import OnPolicyRunner; print("== rsl_rl runners import: ok")
except Exception as e: print("== rsl_rl runners import: FAIL", e)
PYEOF
    fi
    if p=$(training_pid); then echo "== training: running (pid $p)"; else echo "== training: not running"; fi
    for f in isaac_setup.log isaac_check.log isaac_smoke.log isaac_train.log isaac_play.log isaac_export.log; do
      [ -f "$f" ] && { echo "== last error lines in $f:"; grep -E "Error|error:|Traceback|FAIL|STOP" "$f" | tail -4; }
    done
    echo "== send a screenshot of all of this"
    ;;
  *)
    sed -n 2,16p "$0" | sed 's/^# \{0,1\}//'
    ;;
esac
