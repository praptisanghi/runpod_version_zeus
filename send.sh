#!/usr/bin/env bash
# Send results from the pod to your PC with a one-time code (runpodctl send/receive, no Jupyter).
#
#   bash send.sh isaac      Isaac results  (isaac/logs: checkpoints, videos, logs) as one zip
#   bash send.sh video      only the newest Isaac MP4
#   bash send.sh policy     the newest exported robot policy zip (bash isaac/run.sh export)
#   bash send.sh mujoco     MuJoCo results (run.py --export zip, newest)
#   bash send.sh <file>     any file
#
# It prints a code like 8338-galileo-collect-fidel. Keep this terminal open, and on your PC run
#   runpodctl receive 8338-galileo-collect-fidel
# (Windows: see QUICKSTART.md, "Download to your PC").
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
PYZ=python3; [ -x "$(command -v python3)" ] || PYZ=python

what=${1:-isaac}
case "$what" in
  isaac)
    [ -d isaac/logs ] || { echo "[send] no isaac/logs yet: train first"; exit 1; }
    $PYZ -m zipfile -c isaac_results.zip isaac/logs isaac_*.log 2>/dev/null || $PYZ -m zipfile -c isaac_results.zip isaac/logs
    file=isaac_results.zip ;;
  video)
    file=$(ls -t isaac/logs/*/*/videos/*.mp4 2>/dev/null | head -1)
    [ -n "$file" ] || { echo "[send] no video yet: bash isaac/run.sh play"; exit 1; } ;;
  policy)
    file=$(ls -t isaac/export/*.zip 2>/dev/null | head -1)
    [ -n "$file" ] || { echo "[send] no exported policy yet: bash isaac/run.sh export"; exit 1; } ;;
  mujoco)
    file=$(ls -t results/*.zip 2>/dev/null | head -1)
    [ -n "$file" ] || { echo "[send] no MuJoCo export yet: python run.py --robot zeus --export"; exit 1; } ;;
  *)
    file=$what
    [ -f "$file" ] || { echo "[send] no such file: $file"; exit 1; } ;;
esac

if ! command -v runpodctl >/dev/null 2>&1; then
  echo "[send] installing runpodctl (official binary from github.com/runpod/runpodctl)"
  dest=/usr/local/bin; [ -w "$dest" ] || { dest=$HOME/.local/bin; mkdir -p "$dest"; export PATH=$dest:$PATH; }
  arch=amd64; [ "$(uname -m)" = aarch64 ] && arch=arm64
  if ! curl -fsSL -o "$dest/runpodctl" "https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-$arch" \
     && ! wget -qO "$dest/runpodctl" "https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-$arch"; then
    echo "[send] could not download runpodctl (no internet?)"; exit 1
  fi
  chmod +x "$dest/runpodctl"
fi

echo "[send] sending $file ($(du -h "$file" | cut -f1))"
echo "[send] on your PC run:  runpodctl receive <the code printed below>"
echo "[send] keep this terminal open until your PC says the file is received"
runpodctl send "$file"
