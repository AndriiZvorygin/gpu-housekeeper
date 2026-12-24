#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE_FILE="$ROOT_DIR/service/compose.gpu.yaml"
DEFAULT_ENV_FILE="$ROOT_DIR/service/.env"
HOUSEKEEPER_ENV_FILE="${GPU_HOUSEKEEPER_ENV_FILE:-$DEFAULT_ENV_FILE}"
ENV_BACKUP_FILE="${GPU_HOUSEKEEPER_ENV_BACKUP:-$HOME/.config/pyash/gpu-housekeeper.env}"

# Host configuration is gitignored and carries the runtime registry. If the
# default file went missing, restore the last known-good backup instead of
# starting with built-in defaults (which silently drops managed runtimes).
if [[ ! -f "$HOUSEKEEPER_ENV_FILE" && "$HOUSEKEEPER_ENV_FILE" == "$DEFAULT_ENV_FILE" && -f "$ENV_BACKUP_FILE" ]]; then
  mkdir -p "$(dirname "$HOUSEKEEPER_ENV_FILE")"
  cp "$ENV_BACKUP_FILE" "$HOUSEKEEPER_ENV_FILE"
  echo "restored $HOUSEKEEPER_ENV_FILE from $ENV_BACKUP_FILE"
fi

COMPOSE_ENV_ARGS=(--env-file /dev/null)

if [[ -f "$HOUSEKEEPER_ENV_FILE" ]]; then
  COMPOSE_ENV_ARGS=(--env-file "$HOUSEKEEPER_ENV_FILE")
fi

# Fail closed on redeploy: an existing Housekeeper was configured by the env
# file. Restarting without it would recreate the service with defaults only.
if docker inspect gpu-housekeeper >/dev/null 2>&1 && [[ ! -f "$HOUSEKEEPER_ENV_FILE" ]]; then
  echo "refusing to restart gpu-housekeeper: $HOUSEKEEPER_ENV_FILE is missing (and no backup at $ENV_BACKUP_FILE); restore the host configuration first" >&2
  exit 1
fi

# A malformed registry must stop the deploy before any container is touched.
if [[ -f "$HOUSEKEEPER_ENV_FILE" ]]; then
  python3 - "$HOUSEKEEPER_ENV_FILE" <<'PY'
import json
import sys
from pathlib import Path

values = {}
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
  value = line.strip()
  if value.startswith("export "):
    value = value[7:].lstrip()
  if not value or value.startswith("#") or "=" not in value:
    continue
  key, raw = value.split("=", 1)
  values.setdefault(key.strip(), raw.strip())

raw = values.get("GPU_HOUSEKEEPER_RUNTIME_REGISTRY", "")
if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
  raw = raw[1:-1]
if raw:
  registry = json.loads(raw)
  if not isinstance(registry, list):
    raise SystemExit("GPU_HOUSEKEEPER_RUNTIME_REGISTRY must be a JSON array")

# Peers are host=url pairs separated by ';' (see parse_peer_registry). A
# comma-separated list parses as one malformed endpoint and quarantines
# every peer, forcing all work onto this host.
raw_peers = values.get("GPU_HOUSEKEEPER_PEERS", "")
if raw_peers:
  if "," in raw_peers:
    raise SystemExit("GPU_HOUSEKEEPER_PEERS must use ';' as separator (not ','): " + raw_peers[:120])
  for entry in raw_peers.split(";"):
    entry = entry.strip()
    if not entry:
      continue
    host, sep, url = entry.partition("=")
    if (not sep or not host.strip() or " " in host
        or not url.strip().startswith(("http://", "https://"))):
      raise SystemExit(
        f"invalid GPU_HOUSEKEEPER_PEERS entry {entry!r}: expected host=http://... pairs separated by ';'"
      )
PY
fi

if [[ -z "${GPU_HOUSEKEEPER_HOST_ID:-}" ]]; then
  export GPU_HOUSEKEEPER_HOST_ID="$(hostname | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9._-' || true)"
  if [[ -z "${GPU_HOUSEKEEPER_HOST_ID:-}" ]]; then
    export GPU_HOUSEKEEPER_HOST_ID="gpu-housekeeper"
  fi
fi

# Codex external overflow: only a host holding a Codex login may execute
# overflowed jobs, so mount its auth file into the container only when the
# host actually has one. Other hosts forward overflow jobs to it instead of
# holding credentials themselves.
COMPOSE_FILE_ARGS=(-f "$COMPOSE_FILE")
CODEX_AUTH_HOST_PATH="${GPU_HOUSEKEEPER_CODEX_AUTH_HOST_PATH:-$HOME/.codex/auth.json}"
CODEX_OVERRIDE_FILE="$ROOT_DIR/service/compose.codex.yaml"
if [[ -f "$CODEX_AUTH_HOST_PATH" ]]; then
  printf '%s\n' \
    'services:' \
    '  gpu-housekeeper:' \
    '    environment:' \
    '      - GPU_HOUSEKEEPER_CODEX_AUTH_FILE=/run/pyash/codex/auth.json' \
    '    volumes:' \
    '      - type: bind' \
    '        source: ${GPU_HOUSEKEEPER_CODEX_AUTH_HOST_PATH:-${HOME}/.codex/auth.json}' \
    '        target: /run/pyash/codex/auth.json' \
    '        bind:' \
    '          create_host_path: false' \
    > "$CODEX_OVERRIDE_FILE"
  COMPOSE_FILE_ARGS+=(-f "$CODEX_OVERRIDE_FILE")
  echo "mounting host Codex auth file for external overflow ($CODEX_AUTH_HOST_PATH)"
else
  rm -f "$CODEX_OVERRIDE_FILE"
fi

bridge_ipv6_ipam="$(docker network inspect bridge --format '{{json .IPAM.Config}}')"
export GPU_HOUSEKEEPER_IPV6_SUBNET="$(
  printf '%s' "$bridge_ipv6_ipam" \
    | python3 "$ROOT_DIR/command/housekeeper_ipv6_subnet.py"
)"
echo "gpu-housekeeper IPv6 subnet: $GPU_HOUSEKEEPER_IPV6_SUBNET"

network_migration_needed=false
if existing_network="$(docker network inspect gpu-housekeeper_default --format '{{json .}}' 2>/dev/null)"; then
  if ! printf '%s' "$existing_network" | GPU_HOUSEKEEPER_EXPECTED_IPV6_SUBNET="$GPU_HOUSEKEEPER_IPV6_SUBNET" python3 -c '
import ipaddress
import json
import os
import sys

network = json.load(sys.stdin)
expected = ipaddress.ip_network(os.environ["GPU_HOUSEKEEPER_EXPECTED_IPV6_SUBNET"])
configured = network.get("IPAM", {}).get("Config", [])
actual = next((
  ipaddress.ip_network(item["Subnet"], strict=False)
  for item in configured
  if ":" in item.get("Subnet", "")
), None)
sys.exit(0 if network.get("EnableIPv6") and actual == expected else 1)
'; then
    network_migration_needed=true
    if [[ "$(docker inspect --format '{{.State.Running}}' gpu-housekeeper 2>/dev/null || true)" == "true" ]]; then
      queue_payload="$(curl -fsS --max-time 3 "http://127.0.0.1:${GPU_HOUSEKEEPER_PUBLISH_PORT:-18886}/queue" 2>/dev/null || true)"
      if [[ -z "$queue_payload" ]]; then
        queue_payload="$(docker exec gpu-housekeeper python3 -c '
import json
import urllib.request

with urllib.request.urlopen("http://127.0.0.1:18886/queue", timeout=3) as response:
  print(json.dumps(json.load(response)))
' 2>/dev/null || true)"
      fi
      if [[ -z "$queue_payload" ]]; then
        echo "refusing IPv6 network migration: cannot verify the running Housekeeper queue through host or container API" >&2
        exit 1
      fi
      running_jobs="$(printf '%s' "$queue_payload" | python3 -c '
import json
import sys

queue = json.load(sys.stdin)
count = queue.get("localRunningCount")
if not isinstance(count, int):
  count = sum(
    1 for job in queue.get("jobs", [])
    if str(job.get("status", "")).lower() == "running" and not job.get("forwarded", False)
  )
print(count)
')"
      if (( running_jobs > 0 )); then
        echo "refusing IPv6 network migration: $running_jobs local Housekeeper jobs are running; retry after they finish (queued jobs are durable and will resume)" >&2
        exit 1
      fi
    fi
  fi
fi

if [[ "$network_migration_needed" == "true" ]]; then
  echo "recreating Housekeeper project network with IPv6 subnet $GPU_HOUSEKEEPER_IPV6_SUBNET"
  docker compose "${COMPOSE_ENV_ARGS[@]}" -p gpu-housekeeper "${COMPOSE_FILE_ARGS[@]}" down
fi

glimmer_registered=false
if [[ -f "$HOUSEKEEPER_ENV_FILE" ]]; then
  glimmer_registered="$(python3 - "$HOUSEKEEPER_ENV_FILE" <<'PY'
import json
import sys
from pathlib import Path

raw = None
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
  value = line.strip()
  if value.startswith("export "):
    value = value[7:].lstrip()
  if not value or value.startswith("#") or "=" not in value:
    continue
  key, raw_value = value.split("=", 1)
  if key.strip() == "GPU_HOUSEKEEPER_RUNTIME_REGISTRY":
    raw = raw_value.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
      raw = raw[1:-1]
    break

if raw is None:
  print("false")
else:
  registry = json.loads(raw)
  # Only the original Glimmer image is built here; a host-local glimmer
  # entry backed by betelgeuse-glimmer is created by its own block below.
  print(str(any(
    isinstance(item, dict)
    and str(item.get("runtimeName", "")).lower() == "glimmer"
    and str(item.get("containerName", "")).lower() == "glimmer"
    for item in registry
  )).lower())
PY
)"
fi

if [[ "$glimmer_registered" == "true" ]]; then
  # Native disk spill may contain private prompt state. Never create it on Docker's root partition.
  (umask 077; mkdir -p "${GPU_HOUSEKEEPER_GLIMMER_CACHE_DIR:-$HOME/.cache/pyash/glimmer}")
  echo "recreating configured Glimmer container without starting it"
  docker compose "${COMPOSE_ENV_ARGS[@]}" -p gpu-housekeeper "${COMPOSE_FILE_ARGS[@]}" \
    --profile managed-runtimes create --force-recreate --pull never --no-build glimmer
fi

# Betelgeuse Glimmer is host-local: create (do not start) its container only
# when this host has a Betelgeuse install configured. Runtime start/stop is
# then owned by Housekeeper through the glimmer registry entry.
if [[ -f "$HOUSEKEEPER_ENV_FILE" ]] && grep -Eq '^(export )?GPU_HOUSEKEEPER_BETELGEUSE_DIR=.+' "$HOUSEKEEPER_ENV_FILE"; then
  echo "recreating configured Betelgeuse Glimmer container without starting it"
  docker compose "${COMPOSE_ENV_ARGS[@]}" -p gpu-housekeeper "${COMPOSE_FILE_ARGS[@]}" \
    --profile managed-runtimes create --force-recreate --pull never --no-build betelgeuse-glimmer
fi

docker compose "${COMPOSE_ENV_ARGS[@]}" -p gpu-housekeeper "${COMPOSE_FILE_ARGS[@]}" \
  up -d --build --force-recreate --remove-orphans
echo "gpu-housekeeper service started"

# Keep an out-of-repo backup of the host configuration so a future
# checkout reset cannot silently strip the runtime registry again.
if [[ -f "$HOUSEKEEPER_ENV_FILE" ]]; then
  mkdir -p "$(dirname "$ENV_BACKUP_FILE")"
  cp -p "$HOUSEKEEPER_ENV_FILE" "$ENV_BACKUP_FILE"
  chmod 600 "$ENV_BACKUP_FILE"
fi
