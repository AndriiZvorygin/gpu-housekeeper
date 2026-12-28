#!/usr/bin/env bash
# Sync the housekeeper service to macstudio and restart its LaunchDaemon.
#
# This repo is the single source of truth for the housekeeper service.
# Macstudio runs a native copy under /Library/LaunchDaemons, so a plain
# restart there never picks up repo changes. This script copies
# service/server.py, service/state.py, service/housekeeper_policy/*.py
# and service/comfyui_templates/ atomically, then restarts the daemon.
#
# Safety: refuses to run unless the macstudio queue is idle, backs up the
# previous files first, and verifies health after the restart. server.py
# imports housekeeper_policy, so the two are always synced together.
#
# Usage:
#   command/sync-macstudio.sh
#
# Overrides (env): GPU_HOUSEKEEPER_MACSTUDIO_HOST (default ai@macstudio),
# GPU_HOUSEKEEPER_MACSTUDIO_URL (default http://[eb22:3b21:3111:aca8::1]:18886),
# GPU_HOUSEKEEPER_MACSTUDIO_SUDO_PASSWORD (used with sudo -S when
# passwordless sudo is unavailable; otherwise sudo -n is tried first).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${GPU_HOUSEKEEPER_MACSTUDIO_HOST:-ai@macstudio}"
BASE_URL="${GPU_HOUSEKEEPER_MACSTUDIO_URL:-http://[eb22:3b21:3111:aca8::1]:18886}"
INSTALL_DIR="/Users/ai/.local/share/pyash-gpu-housekeeper"
LABEL="com.pyash.gpu-housekeeper"
SSH_OPTS=(-o IdentitiesOnly=yes -i ~/.ssh/id_ed25519 -o ConnectTimeout=15)
TIMESTAMP="$(date +%Y%m%dT%H%M%S)"

for f in "$ROOT_DIR/service/server.py" \
         "$ROOT_DIR/service/state.py" \
         "$ROOT_DIR/service/housekeeper_policy/__init__.py" \
         "$ROOT_DIR/service/housekeeper_policy/models.py" \
         "$ROOT_DIR/service/housekeeper_policy/routing.py" \
         "$ROOT_DIR/service/housekeeper_policy/routing_table.py" \
         "$ROOT_DIR/service/housekeeper_policy/compaction.py" \
         "$ROOT_DIR/service/housekeeper_policy/metrics.py" \
         "$ROOT_DIR/service/housekeeper_policy/tiering.py" \
         "$ROOT_DIR/service/comfyui_templates/t2i.json"; do
  if [[ ! -f "$f" ]]; then
    echo "missing source file: $f" >&2
    exit 2
  fi
done

echo "== pre-flight: macstudio health and queue =="
health="$(curl -fsS -m 10 "$BASE_URL/health")" || {
  echo "macstudio /health unreachable at $BASE_URL" >&2
  exit 1
}
ready="$(printf '%s' "$health" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("ready") is True)')"
if [[ "$ready" != "True" ]]; then
  echo "macstudio housekeeper is not ready; aborting" >&2
  exit 1
fi
queue="$(curl -fsS -m 10 "$BASE_URL/queue")" || {
  echo "macstudio /queue unreachable at $BASE_URL" >&2
  exit 1
}
read -r running queued < <(printf '%s' "$queue" | python3 -c \
  'import json,sys; d=json.load(sys.stdin); print(d.get("localRunningCount", -1), d.get("localQueuedCount", -1))')
if [[ "$running" != "0" || "$queued" != "0" ]]; then
  echo "macstudio queue is not idle (running=$running queued=$queued); aborting" >&2
  exit 1
fi
echo "queue idle (running=0 queued=0)"

echo "== back up current files on macstudio =="
ssh "${SSH_OPTS[@]}" "$HOST" "set -euo pipefail
cp $INSTALL_DIR/server.py $INSTALL_DIR/server.py.before-sync-$TIMESTAMP
if [[ -f $INSTALL_DIR/state.py ]]; then
  cp $INSTALL_DIR/state.py $INSTALL_DIR/state.py.before-sync-$TIMESTAMP
fi
cp -r $INSTALL_DIR/housekeeper_policy $INSTALL_DIR/housekeeper_policy.before-sync-$TIMESTAMP
mkdir -p $INSTALL_DIR/comfyui_templates
if [[ -f $INSTALL_DIR/comfyui_templates/t2i.json ]]; then
  cp $INSTALL_DIR/comfyui_templates/t2i.json $INSTALL_DIR/comfyui_templates/t2i.json.before-sync-$TIMESTAMP
fi"
echo "backup: server.py.before-sync-$TIMESTAMP, housekeeper_policy.before-sync-$TIMESTAMP"

echo "== copy new files =="
scp "${SSH_OPTS[@]}" "$ROOT_DIR/service/server.py" "$HOST:$INSTALL_DIR/server.py"
scp "${SSH_OPTS[@]}" "$ROOT_DIR/service/state.py" "$HOST:$INSTALL_DIR/state.py"
scp "${SSH_OPTS[@]}" "$ROOT_DIR/service/housekeeper_policy/"*.py "$HOST:$INSTALL_DIR/housekeeper_policy/"
scp "${SSH_OPTS[@]}" "$ROOT_DIR/service/comfyui_templates/t2i.json" "$HOST:$INSTALL_DIR/comfyui_templates/t2i.json"

echo "== restart LaunchDaemon $LABEL =="
if [[ -n "${GPU_HOUSEKEEPER_MACSTUDIO_SUDO_PASSWORD:-}" ]]; then
  # sudo -S reads the password from stdin; feed it through the ssh session.
  printf '%s\n' "$GPU_HOUSEKEEPER_MACSTUDIO_SUDO_PASSWORD" | \
    ssh "${SSH_OPTS[@]}" "$HOST" "sudo -S launchctl kickstart -k system/$LABEL"
else
  ssh "${SSH_OPTS[@]}" "$HOST" "sudo -n launchctl kickstart -k system/$LABEL"
fi || {
  echo "restart failed; new files are deployed but the old service is still running" >&2
  echo "restart manually: sudo launchctl kickstart -k system/$LABEL" >&2
  echo "rollback: restore $INSTALL_DIR/server.py.before-sync-$TIMESTAMP and housekeeper_policy.before-sync-$TIMESTAMP" >&2
  exit 1
}

echo "== verify health after restart =="
for _ in $(seq 1 12); do
  sleep 5
  if health="$(curl -fsS -m 10 "$BASE_URL/health" 2>/dev/null)" \
     && [[ "$(printf '%s' "$health" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("ready") is True)')" == "True" ]]; then
    echo "macstudio housekeeper ready"
    exit 0
  fi
done
echo "macstudio housekeeper did not become ready within 60s; check the daemon log" >&2
exit 1
