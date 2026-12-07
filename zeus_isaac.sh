#!/usr/bin/env bash
# =============================================================================================
#  Zeus walking in Isaac Lab -- ONE command does everything:
#
#      bash ~/zeus-pure-rl/zeus_isaac.sh            (or /workspace/zeus-pure-rl/zeus_isaac.sh)
#
#  install (once) -> robot check -> 10-iteration test -> full training -> walking test + video
#  -> robot policy export (isaac/export/<robot>_<it>.zip: run_policy.py for the Raspberry Pi).
#  The robot is the one in isaac/zeus_lab/robot_settings.py (progress is kept per robot).
#  Runs in the background: closing the terminal does not stop it. Safe to run again at any time:
#  finished stages are skipped and training resumes from its last checkpoint.
#
#  Other commands (same file):
#      bash zeus_isaac.sh status     where is it, training progress
#      bash zeus_isaac.sh log        follow the live output (Ctrl-C stops watching only)
#      bash zeus_isaac.sh watch      robots walking in an Isaac Sim window (KasmVNC desktop)
#      bash zeus_isaac.sh send       results to your PC with a one-time code (runpodctl)
#      bash zeus_isaac.sh send policy   only the robot policy zip (what goes on the Raspberry Pi)
#      bash zeus_isaac.sh stop       stop everything (run again later to continue)
#      bash zeus_isaac.sh restart    forget progress markers and start again (keeps the install)
#      bash zeus_isaac.sh doctor     diagnosis to send when something fails
#
#  Settings (optional, before the command):  ITERS=1500  ENVS=4096
#      VIEW=1   train in an Isaac window on the KasmVNC desktop (if it crashes: continues without)
# =============================================================================================
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
RUN="bash $REPO/isaac/run.sh"
LOG=$REPO/zeus_isaac.log
ROBOT=$(sed -n 's/^URDF *= *"\(.*\)".*/\1/p' isaac/zeus_lab/robot_settings.py); ROBOT=$(basename "${ROBOT%.*}")
EXP=isaac/logs/${ROBOT}_walk
SETUP_OK=$REPO/isaac/.state/setup.ok          # the install is shared by all robots
STATE=$REPO/isaac/.state/$ROBOT
PIDF=$REPO/isaac/.state/pipeline.pid
ITERS=${ITERS:-1500}
ENVS=${ENVS:-4096}
mkdir -p "$STATE"

say()  { echo -e "\n\033[1;36m===== [zeus_isaac] $* =====\033[0m"; }
good() { echo -e "\033[1;32m[zeus_isaac] $*\033[0m"; }
fail() { echo -e "\n\033[1;31m[zeus_isaac] FAILED at stage: $1\033[0m"
         echo "[zeus_isaac] send a screenshot of:  bash zeus_isaac.sh doctor"; echo "$1" > "$STATE/failed"; exit 1; }
running() { local p; p=$(cat "$PIDF" 2>/dev/null) && kill -0 "$p" 2>/dev/null && echo "$p"; }
last_iter() { local f; f=$(ls -t "$EXP"/*/model_*.pt 2>/dev/null | grep -v "_smoke/" | head -1)
              [ -n "$f" ] && basename "$f" .pt | tr -dc 0-9 || echo 0; }

wait_train() {
  local tp; tp=$(cat isaac/.train.pid 2>/dev/null)
  while [ -n "$tp" ] && kill -0 "$tp" 2>/dev/null; do
    sleep 60
    echo "[zeus_isaac] $(date +%H:%M) $(grep -E 'Learning iteration' isaac_train.log | tail -1 | tr -s ' ')" \
         "| $(grep -E 'Mean episode length' isaac_train.log | tail -1 | tr -s ' ')"
  done
}

pipeline() {
  rm -f "$STATE/failed"
  good "robot: $ROBOT  (isaac/zeus_lab/robot_settings.py)   logs: $EXP"
  say "1/6 install Isaac Sim + Isaac Lab (once, ~30 min; skipped when done)"
  if [ ! -f "$SETUP_OK" ]; then $RUN setup || fail setup; touch "$SETUP_OK"; else good "already installed"; fi

  say "2/6 robot check (loads the robot, stands 4 s)"
  if [ ! -f "$STATE/check.ok" ]; then $RUN check || fail check; touch "$STATE/check.ok"; else good "passed before"; fi

  say "3/6 training test (10 iterations)"
  if [ ! -f "$STATE/smoke.ok" ]; then $RUN smoke || fail smoke; touch "$STATE/smoke.ok"; else good "passed before"; fi

  say "4/6 training ($ITERS iterations, $ENVS robots; ~1-2 h on an RTX 4090)"
  if [ ! -f "$STATE/train.ok" ]; then
    done_it=$(last_iter); left=$((ITERS - done_it - 1))
    if [ "$left" -gt 0 ]; then
      [ "$done_it" -gt 0 ] && good "resuming at iteration $done_it, $left to go"
      $RUN train --max_iterations "$left" --num_envs "$ENVS" || fail train
      wait_train
      if [ -n "${VIEW:-}" ] && [ "$(last_iter)" -lt $((ITERS - 2)) ]; then
        good "the training window closed or crashed at iteration $(last_iter): continuing WITHOUT a window"
        left=$((ITERS - $(last_iter) - 1))
        VIEW= $RUN train --max_iterations "$left" --num_envs "$ENVS" || fail train
        wait_train
      fi
    fi
    [ "$(last_iter)" -ge $((ITERS - 2)) ] || { tail -30 isaac_train.log; fail train; }
    touch "$STATE/train.ok"
  else good "finished before"; fi

  say "5/6 walking test + video"
  $RUN play 0.3 || fail play
  $RUN play 0.5 || true
  grep -hE "^\[play\] (v_cmd|gait|symmetry)" isaac_play.log
  say "6/6 export the policy for the robot (Raspberry Pi)"
  $RUN export || fail export
  say "DONE"
  good "watch it:   bash zeus_isaac.sh watch      (KasmVNC desktop)"
  good "robot file: bash zeus_isaac.sh send policy   (then on your PC: runpodctl receive <code>)"
  good "all results: bash zeus_isaac.sh send"
  touch "$STATE/all.ok"
}

cmd=${1:-all}
case "$cmd" in
  all)
    if [ -n "${ZEUS_DETACHED:-}" ]; then pipeline; exit $?; fi
    if p=$(running); then good "already running (pid $p)"; exec bash "$0" status; fi
    if [ -f "$STATE/all.ok" ]; then good "everything finished already"; exec bash "$0" status; fi
    ZEUS_DETACHED=1 nohup bash "$REPO/zeus_isaac.sh" all > "$LOG" 2>&1 &
    echo $! > "$PIDF"
    good "started in the background (pid $!). Closing this terminal does NOT stop it."
    good "showing live output now; Ctrl-C only stops watching. Later: bash zeus_isaac.sh status"
    sleep 2; tail -n +1 -f --pid="$(cat "$PIDF")" "$LOG"
    ;;
  status)
    if p=$(running); then good "pipeline RUNNING (pid $p)"; else echo "[zeus_isaac] pipeline not running"; fi
    echo "  robot: $ROBOT"
    [ -f "$SETUP_OK" ] && echo "  [x] setup" || echo "  [ ] setup"
    for s in check smoke train all; do
      [ -f "$STATE/$s.ok" ] && echo "  [x] $s" || echo "  [ ] $s"; done
    ls -t isaac/export/*.zip 2>/dev/null | head -1 | sed 's/^/  robot policy: /' 
    [ -f "$STATE/failed" ] && echo -e "\033[1;31m  FAILED at: $(cat "$STATE/failed")  -> bash zeus_isaac.sh doctor\033[0m"
    echo "  training: iteration $(last_iter) of $ITERS"
    [ -f isaac_train.log ] && grep -E "Mean episode length|Episode_Reward/track_lin_vel" isaac_train.log | tail -2
    [ -f isaac_play.log ] && grep -hE "^\[play\] (v_cmd|gait|symmetry)" isaac_play.log
    echo "  good signs: Mean episode length -> 1000, track_lin_vel -> ~1.4, play -> WALKING"
    ;;
  log)   tail -n 40 -f "$LOG" ;;
  watch) $RUN watch "${2:-0.3}" ;;
  send)  bash "$REPO/send.sh" "${2:-isaac}" ;;
  stop)
    p=$(running) && kill "$p"; $RUN stop; rm -f "$PIDF"; good "stopped. Continue later: bash zeus_isaac.sh" ;;
  restart)
    bash "$0" stop >/dev/null 2>&1; rm -f "$STATE"/{check,smoke,train,all}.ok "$STATE/failed"
    good "progress markers cleared (install kept)"; exec bash "$0" all ;;
  doctor)
    $RUN doctor; echo "== pipeline log tail:"; tail -15 "$LOG" 2>/dev/null ;;
  *)    sed -n 2,25p "$0" | sed 's/^# \{0,1\}//' ;;
esac
