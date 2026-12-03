#!/usr/bin/env bash
# RunPod pod preflight: run in the Web Terminal before spending GPU time.
#   bash zeus_team_pipeline_v1/zeus_team_pipeline/tools/pod_preflight.sh
# Prints the environment and ends with PASS/WARN lines; exits 1 if a hard requirement is missing.
set -uo pipefail
fail=0; warn() { echo "WARN: $*"; }; bad() { echo "FAIL: $*"; fail=1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"

printf '\n== GPU ==\n'
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || bad "nvidia-smi failed"
else bad "nvidia-smi not found: this pod has no GPU attached"; fi

printf '\n== Runtime ==\n'; head -4 /etc/os-release; echo "DISPLAY=${DISPLAY:-unset}  RUNPOD_POD_ID=${RUNPOD_POD_ID:-unset}"
echo "CPUs: $(nproc)   RAM: $(free -h 2>/dev/null | awk '/Mem:/{print $2}')"
[ -n "${DISPLAY:-}" ] || warn "DISPLAY unset in this shell (normal in Web Terminal; use the KasmVNC desktop terminal for --viz kit)"

printf '\n== Storage ==\n'
for d in / /root /workspace /runpod-volume; do [ -d "$d" ] && df -h "$d" | tail -1 | awk -v d="$d" '{print d": "$4" free of "$2}'; done
avail_gb=$(df -BG --output=avail /root 2>/dev/null | tail -1 | tr -dc 0-9)
[ -n "$avail_gb" ] && [ "$avail_gb" -lt 30 ] && warn "only ${avail_gb} GB free under /root; Isaac Lab + logs want ~30 GB+"
awk '{print $2}' /proc/mounts | grep -qxE '/workspace|/runpod-volume' \
  || warn "no persistent volume mounted: everything is lost on Terminate, so download results first"

printf '\n== Repository ==\n'
echo "repo: $REPO  commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
for f in model/zeus_fast.xml zeus_team_pipeline_v1/zeus_team_pipeline/tools/intake_robot.py; do
  [ -f "$REPO/$f" ] && echo "ok: $f" || bad "missing $REPO/$f"
done
if grep -lq $'\r' "$HERE"/*.sh 2>/dev/null; then
  bad "CRLF line endings in tools/*.sh (checked out on Windows?). Fix: sed -i 's/\r\$//' $HERE/*.sh"
fi

printf '\n== Isaac installations ==\n'; command -v python3; command -v uv || warn "uv not on PATH (Isaac Lab 3 uses uv)"
find /opt /root /isaac-sim -maxdepth 6 \( -name 'isaaclab.sh' -o -name 'isaac-sim.sh' \) 2>/dev/null | head -20
printf '\n== Existing scene processes ==\n'; pgrep -af 'isaac-sim|kit|isaaclab' 2>/dev/null | head -15 || echo "none"

printf '\n'; if [ "$fail" = 0 ]; then echo "PREFLIGHT PASS (read any WARN lines above)"; else echo "PREFLIGHT FAILED"; fi
exit "$fail"
