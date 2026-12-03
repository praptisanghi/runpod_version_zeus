#!/usr/bin/env bash
# Container entrypoint for RunPod (also fine for plain `docker run`).
#
# Why not just run train_cloud.sh as the container command: RunPod restarts a pod's container
# whenever its main process exits, so a finished (or crashed) run would relaunch forever, bill the
# whole time, and leave no shell to collect results from. This script instead:
#   1. starts sshd when RunPod injects PUBLIC_KEY (Connect -> SSH over exposed TCP works),
#   2. checks that runs land on a persistent volume and warns loudly if not,
#   3. trains (resuming automatically), forwarding SIGTERM so Stop/spot-reclaim checkpoints,
#   4. afterwards keeps the pod alive for download, or stops it to end GPU billing.
#
# Environment (set them in the RunPod template / pod "Environment Variables"):
#   MODE=train|idle     idle = only sshd + keep-alive, for interactive work   (default train)
#   RUN, STEPS, ENVS, DEVICE, ROLLOUT, BATCH   forwarded to scripts/train_cloud.sh
#   TRAIN_ARGS="..."    extra train.py flags, e.g. "--v-cmd 0.5 --save-every 2000000"
#   ON_EXIT=sleep|stop|exit   after training: keep pod up (default) | stop the pod via
#                       runpodctl (stops GPU billing; volume is kept) | let the container exit
#   RUNS_DIR            output root (default /workspace/runs)
set -uo pipefail
cd "$(dirname "$0")/.."

log() { echo "[runpod] $*"; }
MODE="${MODE:-train}"
ON_EXIT="${ON_EXIT:-sleep}"
export RUNS_DIR="${RUNS_DIR:-/workspace/runs}"
export RUN="${RUN:-zeus_pure}"

# ---- 1. SSH (RunPod puts the account's public key in $PUBLIC_KEY) -------------------------
if [ -n "${PUBLIC_KEY:-}" ] && command -v sshd >/dev/null 2>&1; then
  mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh
  grep -qxF "$PUBLIC_KEY" /root/.ssh/authorized_keys 2>/dev/null || echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1
  /usr/sbin/sshd && log "sshd started (expose TCP port 22 in the template to use it)"
fi

# ---- 2. Persistent storage check -------------------------------------------------------
mkdir -p "$RUNS_DIR"
if ! awk '{print $2}' /proc/mounts 2>/dev/null | grep -qx "/workspace"; then
  log "WARNING: /workspace is not a mounted volume. Checkpoints in $RUNS_DIR live on the"
  log "WARNING: container disk and are LOST when the pod is terminated or migrated."
fi
log "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)"
log "cpus: $(nproc)   shm: $(df -h /dev/shm 2>/dev/null | awk 'NR==2{print $2}')   runs: $RUNS_DIR/$RUN"

keep_alive() { log "keeping the pod alive (ctrl-C / Stop to end)"; exec sleep infinity; }

if [ "$MODE" = "idle" ]; then keep_alive; fi

# ---- 3. Train, with SIGTERM forwarded to python so it checkpoints ----------------------
mkdir -p "$RUNS_DIR/$RUN"
LOG="$RUNS_DIR/$RUN/train.log"
# shellcheck disable=SC2086
bash scripts/train_cloud.sh ${TRAIN_ARGS:-} > >(tee -a "$LOG") 2>&1 &
child=$!
stopping=0
on_term() {
  stopping=1
  log "SIGTERM received: asking the trainer to checkpoint..."
  kill -TERM "$child" 2>/dev/null
}
trap on_term TERM INT
wait "$child"; rc=$?
while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done   # wait again after a trap
trap - TERM INT
log "trainer exited with code $rc (log: $LOG)"
[ "$stopping" = 1 ] && exit "$rc"   # pod is being stopped; don't linger

# ---- 4. What to do once training ends ----------------------------------------------------
case "$ON_EXIT" in
  stop)
    if [ "$rc" = 0 ] && command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
      log "stopping pod $RUNPOD_POD_ID (volume kept, GPU billing ends)"
      runpodctl stop pod "$RUNPOD_POD_ID" && exec sleep infinity
      log "runpodctl stop failed"
    elif [ "$rc" != 0 ]; then
      log "not stopping: the trainer failed, keeping the pod up for debugging"
    else
      log "runpodctl or RUNPOD_POD_ID unavailable; cannot stop the pod from inside"
    fi
    keep_alive ;;
  exit) exit "$rc" ;;
  *) keep_alive ;;
esac
