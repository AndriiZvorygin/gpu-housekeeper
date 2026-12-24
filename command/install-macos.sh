#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This installer requires Apple Silicon macOS." >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE_SERVER="$ROOT_DIR/service/server.py"
SOURCE_STATE="$ROOT_DIR/service/state.py"
SOURCE_KUBERNETES_RUNTIME="$ROOT_DIR/service/kubernetes_runtime.py"
SOURCE_PYAC_WIRE="$ROOT_DIR/service/pyac_wire.py"
APP_DIR="$HOME/Applications/Ollama.app"
OLLAMA_BIN="$APP_DIR/Contents/Resources/ollama"
INSTALL_DIR="$HOME/.local/share/pyash-gpu-housekeeper"
SERVER_PATH="$INSTALL_DIR/server.py"
STATE_DIR="$INSTALL_DIR/state"
LOG_DIR="$HOME/Library/Logs/pyash-gpu-housekeeper"
LAUNCH_AGENTS="$HOME/Library/LaunchAgents"
HOUSEKEEPER_LABEL="com.pyash.gpu-housekeeper"
SYSTEM_SERVICE_PLIST="/Library/LaunchDaemons/$HOUSEKEEPER_LABEL.plist"
SYSTEM_INSTALL=false
SYSTEM_PLIST_BACKUP=""
HOUSEKEEPER_USER="${GPU_HOUSEKEEPER_SERVICE_USER:-${SUDO_USER:-$(stat -f '%Su' "$HOME")}}"
SERVICE_UID="$(id -u)"
HOUSEKEEPER_PLIST="$LAUNCH_AGENTS/$HOUSEKEEPER_LABEL.plist"
USER_DOMAIN="user/$SERVICE_UID"
if [[ -f "$SYSTEM_SERVICE_PLIST" ]]; then
  if [[ "$EUID" -ne 0 ]]; then
    echo "A system Housekeeper LaunchDaemon exists at $SYSTEM_SERVICE_PLIST; rerun this installer as root with HOME set to the service user's home." >&2
    exit 2
  fi
  SYSTEM_INSTALL=true
  HOUSEKEEPER_PLIST="$SYSTEM_SERVICE_PLIST"
  USER_DOMAIN="system"
  SERVICE_UID="$(id -u "$HOUSEKEEPER_USER")"
  SYSTEM_PLIST_BACKUP="$SYSTEM_SERVICE_PLIST.before-$(date +%Y%m%d%H%M%S)"
fi
HOUSEKEEPER_PID_FILE="$INSTALL_DIR/housekeeper.pid"
HOUSEKEEPER_PORT="${GPU_HOUSEKEEPER_PORT:-18886}"
HOUSEKEEPER_HOST_ID="${GPU_HOUSEKEEPER_HOST_ID:-macstudio}"
IDLE_GRACE_SEC="${GPU_HOUSEKEEPER_IDLE_GRACE_SEC:-60}"
BIND_HOST="${GPU_HOUSEKEEPER_BIND_HOST:-127.0.0.1}"
STRATA_RUNTIME_URL="${GPU_HOUSEKEEPER_STRATA_RUNTIME_URL:-}"
STRATA_BIN="${GPU_HOUSEKEEPER_STRATA_BIN:-$HOME/.local/bin/strata}"
STRATA_FAMILY="${GPU_HOUSEKEEPER_STRATA_FAMILY:-deepseek41}"
STRATA_MODEL="${GPU_HOUSEKEEPER_STRATA_MODEL:-ist-das-2.00bpw}"
STRATA_CONTEXT_LENGTH="${GPU_HOUSEKEEPER_STRATA_DEFAULT_CONTEXT_LENGTH:-8192}"
STRATA_KV_FORMAT="${GPU_HOUSEKEEPER_STRATA_KV_FORMAT:-int8}"
STRATA_VISION="${GPU_HOUSEKEEPER_STRATA_VISION:-off}"
STRATA_MTP="${GPU_HOUSEKEEPER_STRATA_MTP:-}"
STRATA_EFFORT="${GPU_HOUSEKEEPER_STRATA_EFFORT:-}"
STRATA_PORT="${GPU_HOUSEKEEPER_STRATA_PORT:-8080}"
STRATA_MEMORY_FLOOR_MB="${GPU_HOUSEKEEPER_STRATA_VRAM_REQUIRED_MB:-50000}"
STRATA_ACTION_TIMEOUT_SEC="${GPU_HOUSEKEEPER_STRATA_ACTION_TIMEOUT_SEC:-1800}"
STRATA_KEEP_WARM="${GPU_HOUSEKEEPER_STRATA_KEEP_WARM:-false}"
LLAMACPP_RUNTIME_URL="${GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL:-}"
LLAMACPP_COMMAND="${GPU_HOUSEKEEPER_LLAMACPP_COMMAND:-}"
LLAMACPP_MODEL_ID="${GPU_HOUSEKEEPER_LLAMACPP_MODEL_ID:-}"
LLAMACPP_ARGS="${GPU_HOUSEKEEPER_LLAMACPP_ARGS:-[]}"
LLAMACPP_VRAM_REQUIRED_MB="${GPU_HOUSEKEEPER_LLAMACPP_VRAM_REQUIRED_MB:-0}"
LLAMACPP_READY_TIMEOUT_SEC="${GPU_HOUSEKEEPER_LLAMACPP_READY_TIMEOUT_SEC:-1800}"
LLAMACPP_CONTEXT_LENGTH="${GPU_HOUSEKEEPER_LLAMACPP_CONTEXT_LENGTH:-32768}"
COMFYUI_RUNTIME_URL="${GPU_HOUSEKEEPER_COMFYUI_RUNTIME_URL:-}"
COMFYUI_COMMAND="${GPU_HOUSEKEEPER_COMFYUI_COMMAND:-}"
COMFYUI_ARGS="${GPU_HOUSEKEEPER_COMFYUI_ARGS:-[]}"
COMFYUI_WORKING_DIRECTORY="${GPU_HOUSEKEEPER_COMFYUI_WORKING_DIRECTORY:-}"
if [[ "$BIND_HOST" == *:* ]]; then
  HOUSEKEEPER_URL="http://[$BIND_HOST]:$HOUSEKEEPER_PORT"
else
  HOUSEKEEPER_URL="http://$BIND_HOST:$HOUSEKEEPER_PORT"
fi

mkdir -p "$HOME/Applications" "$INSTALL_DIR" "$STATE_DIR" "$LOG_DIR" "$LAUNCH_AGENTS"

if [[ ! -x "$OLLAMA_BIN" ]]; then
  temp_dir="$(mktemp -d)"
  trap 'rm -rf "$temp_dir"' EXIT
  echo "Downloading official Ollama macOS bundle..."
  curl --fail --show-error --location \
    --output "$temp_dir/Ollama-darwin.zip" \
    https://ollama.com/download/Ollama-darwin.zip
  unzip -q "$temp_dir/Ollama-darwin.zip" -d "$temp_dir"
  rm -rf "$APP_DIR"
  ditto "$temp_dir/Ollama.app" "$APP_DIR"
  rm -rf "$temp_dir"
  trap - EXIT
fi

install -m 755 "$SOURCE_SERVER" "$SERVER_PATH"
install -m 644 "$SOURCE_STATE" "$INSTALL_DIR/state.py"
install -m 644 "$SOURCE_KUBERNETES_RUNTIME" "$INSTALL_DIR/kubernetes_runtime.py"
install -m 644 "$SOURCE_PYAC_WIRE" "$INSTALL_DIR/pyac_wire.py"
mkdir -p "$INSTALL_DIR/housekeeper_policy"
install -m 644 "$ROOT_DIR/service/housekeeper_policy/"*.py "$INSTALL_DIR/housekeeper_policy/"

OLLAMA_BIN="$OLLAMA_BIN" \
HOUSEKEEPER_PLIST="$HOUSEKEEPER_PLIST" \
SERVER_PATH="$SERVER_PATH" \
STATE_DIR="$STATE_DIR" \
LOG_DIR="$LOG_DIR" \
HOME_DIR="$HOME" \
HOUSEKEEPER_USER="$HOUSEKEEPER_USER" \
SERVICE_UID="$SERVICE_UID" \
SYSTEM_INSTALL="$SYSTEM_INSTALL" \
SYSTEM_PLIST_BACKUP="$SYSTEM_PLIST_BACKUP" \
HOUSEKEEPER_LABEL="$HOUSEKEEPER_LABEL" \
HOUSEKEEPER_HOST_ID="$HOUSEKEEPER_HOST_ID" \
BIND_HOST="$BIND_HOST" \
BIND_PORT="$HOUSEKEEPER_PORT" \
STRATA_RUNTIME_URL="$STRATA_RUNTIME_URL" \
STRATA_BIN="$STRATA_BIN" \
STRATA_FAMILY="$STRATA_FAMILY" \
STRATA_MODEL="$STRATA_MODEL" \
STRATA_CONTEXT_LENGTH="$STRATA_CONTEXT_LENGTH" \
STRATA_KV_FORMAT="$STRATA_KV_FORMAT" \
STRATA_VISION="$STRATA_VISION" \
STRATA_MTP="$STRATA_MTP" \
STRATA_EFFORT="$STRATA_EFFORT" \
STRATA_PORT="$STRATA_PORT" \
STRATA_MEMORY_FLOOR_MB="$STRATA_MEMORY_FLOOR_MB" \
STRATA_ACTION_TIMEOUT_SEC="$STRATA_ACTION_TIMEOUT_SEC" \
STRATA_KEEP_WARM="$STRATA_KEEP_WARM" \
LLAMACPP_RUNTIME_URL="$LLAMACPP_RUNTIME_URL" \
LLAMACPP_COMMAND="$LLAMACPP_COMMAND" \
LLAMACPP_MODEL_ID="$LLAMACPP_MODEL_ID" \
LLAMACPP_ARGS="$LLAMACPP_ARGS" \
LLAMACPP_VRAM_REQUIRED_MB="$LLAMACPP_VRAM_REQUIRED_MB" \
LLAMACPP_READY_TIMEOUT_SEC="$LLAMACPP_READY_TIMEOUT_SEC" \
LLAMACPP_CONTEXT_LENGTH="$LLAMACPP_CONTEXT_LENGTH" \
IDLE_GRACE_SEC="$IDLE_GRACE_SEC" \
COMFYUI_RUNTIME_URL="$COMFYUI_RUNTIME_URL" \
COMFYUI_COMMAND="$COMFYUI_COMMAND" \
COMFYUI_ARGS="$COMFYUI_ARGS" \
COMFYUI_WORKING_DIRECTORY="$COMFYUI_WORKING_DIRECTORY" \
/usr/bin/python3 - <<'PY'
import json
import os
import plistlib
import shutil

home = os.environ["HOME_DIR"]
housekeeper_label = os.environ["HOUSEKEEPER_LABEL"]
bind_host = os.environ["BIND_HOST"]
bind_port = os.environ["BIND_PORT"]
host_id = os.environ.get("HOUSEKEEPER_HOST_ID", "macstudio").strip() or "macstudio"
state_dir = os.environ["STATE_DIR"]
log_dir = os.environ["LOG_DIR"]
server_path = os.environ["SERVER_PATH"]

registry = [{
    "runtimeName": "ollama",
    "containerName": "",
    "runtimeMode": "native-ollama",
    "actionDriver": "native-process",
    "runtimeCommand": os.environ["OLLAMA_BIN"],
    "runtimeLogPath": os.path.join(log_dir, "ollama.log"),
    "defaultContextLength": 32768,
    "runtimeEnvironment": {
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_CONTEXT_LENGTH": "32768",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1"
    },
    "gpuExpected": True,
    "activityProbe": "ollama-housekeeper",
    "dischargeKind": "ollama",
    "concurrencySafe": False,
    "modelStorePath": os.path.join(home, ".ollama", "models")
}]

strata_url = os.environ["STRATA_RUNTIME_URL"].strip()
if strata_url:
    strata_bin = os.environ["STRATA_BIN"]
    if not os.path.isfile(strata_bin) or not os.access(strata_bin, os.X_OK):
        raise SystemExit(f"Strata is configured at {strata_url}, but its CLI is not executable: {strata_bin}")
    strata_model = os.environ["STRATA_MODEL"]
    strata_context_length = os.environ["STRATA_CONTEXT_LENGTH"]
    strata_kv_format = os.environ["STRATA_KV_FORMAT"]
    strata_port = os.environ["STRATA_PORT"]
    begin_action = [
        "launch", "--family", os.environ["STRATA_FAMILY"], "--model", strata_model,
        "--context", strata_context_length, "--kv", strata_kv_format,
        "--vision", os.environ["STRATA_VISION"], "--yes", "--no-tui",
        "--access", "local", "--port", strata_port
    ]
    for option, value in (("--mtp", os.environ["STRATA_MTP"]), ("--effort", os.environ["STRATA_EFFORT"])):
        if value:
            begin_action.extend([option, value])
    registry.append({
        "runtimeName": "strata",
        "containerName": "",
        "actionDriver": "strata-cli",
        "runtimeCommand": strata_bin,
        "runtimeActionTimeoutSec": int(os.environ["STRATA_ACTION_TIMEOUT_SEC"]),
        "beginAction": begin_action,
        "stopAction": ["launch", "--stop"],
        "defaultContextLength": int(strata_context_length),
        "deviceId": "apple0",
        "minimumVramRequiredMb": int(os.environ["STRATA_MEMORY_FLOOR_MB"]),
        "gpuExpected": True,
        "activityProbe": "strata-status",
        "dischargeKind": "strata",
        "concurrencySafe": False,
        "keepWarm": os.environ["STRATA_KEEP_WARM"].lower() in {"1", "true", "yes", "on"}
    })

llamacpp_url = os.environ["LLAMACPP_RUNTIME_URL"].strip()
if llamacpp_url:
    llamacpp_command = os.environ["LLAMACPP_COMMAND"].strip()
    try:
        llamacpp_args = json.loads(os.environ["LLAMACPP_ARGS"])
    except json.JSONDecodeError as err:
        raise SystemExit(f"GPU_HOUSEKEEPER_LLAMACPP_ARGS must be a JSON array: {err}")
    if not isinstance(llamacpp_args, list) or not all(isinstance(value, str) for value in llamacpp_args):
        raise SystemExit("GPU_HOUSEKEEPER_LLAMACPP_ARGS must be a JSON array of strings")
    if llamacpp_command and (not os.path.isfile(llamacpp_command) or not os.access(llamacpp_command, os.X_OK)):
        raise SystemExit(f"llama.cpp is configured with a start command that is not executable: {llamacpp_command}")
    llamacpp_entry = {
        "runtimeName": "llama.cpp",
        "containerName": "",
        "runtimeMode": "llama.cpp-openai",
        "actionDriver": "native-process" if llamacpp_command else "",
        "runtimeCommand": llamacpp_command,
        "runtimeUrl": llamacpp_url,
        "runtimeLogPath": os.path.join(log_dir, "llama-cpp.log"),
        "defaultContextLength": int(os.environ["LLAMACPP_CONTEXT_LENGTH"]),
        "runtimeReadyTimeoutSec": int(os.environ["LLAMACPP_READY_TIMEOUT_SEC"]),
        "minimumVramRequiredMb": int(os.environ["LLAMACPP_VRAM_REQUIRED_MB"]),
        "exclusiveHostGpu": True,
        "gpuExpected": True,
        "activityProbe": "llama.cpp-housekeeper",
        "dischargeKind": "llama.cpp",
        "concurrencySafe": False
    }
    if llamacpp_command:
        llamacpp_entry["beginAction"] = llamacpp_args
    registry.append(llamacpp_entry)

comfyui_url = os.environ["COMFYUI_RUNTIME_URL"].strip()
if comfyui_url:
    comfyui_command = os.environ["COMFYUI_COMMAND"].strip()
    if not comfyui_command or not os.path.isfile(comfyui_command) or not os.access(comfyui_command, os.X_OK):
        raise SystemExit("GPU_HOUSEKEEPER_COMFYUI_COMMAND must name an executable when ComfyUI is configured")
    try:
        comfyui_args = json.loads(os.environ["COMFYUI_ARGS"])
    except json.JSONDecodeError as err:
        raise SystemExit(f"GPU_HOUSEKEEPER_COMFYUI_ARGS must be a JSON array: {err}")
    if not isinstance(comfyui_args, list) or not all(isinstance(value, str) for value in comfyui_args):
        raise SystemExit("GPU_HOUSEKEEPER_COMFYUI_ARGS must be a JSON array of strings")
    comfyui_directory = os.environ["COMFYUI_WORKING_DIRECTORY"].strip()
    if not comfyui_directory or not os.path.isdir(comfyui_directory):
        raise SystemExit("GPU_HOUSEKEEPER_COMFYUI_WORKING_DIRECTORY must name the ComfyUI directory")
    registry.append({
        "runtimeName": "comfyui",
        "containerName": "",
        "runtimeMode": "native-comfyui",
        "runtimeUrl": comfyui_url,
        "actionDriver": "native-process",
        "runtimeCommand": comfyui_command,
        "beginAction": comfyui_args,
        "workingDirectory": comfyui_directory,
        "runtimeLogPath": os.path.join(log_dir, "comfyui.log"),
        "defaultContextLength": 0,
        "deviceId": "apple0",
        "gpuExpected": True,
        "activityProbe": "comfyui-queue",
        "dischargeKind": "comfyui",
        "concurrencySafe": False
    })

housekeeper = {
    "Label": housekeeper_label,
    "ProgramArguments": [
        "/usr/bin/python3", server_path,
        "--host", bind_host, "--also-host", "127.0.0.1",
        "--port", bind_port, "--host-id", host_id
    ],
    "RunAtLoad": True,
    "KeepAlive": True,
    "EnvironmentVariables": {
        "GPU_HOUSEKEEPER_HOST_ID": host_id,
        "GPU_HOUSEKEEPER_DEVICE_BACKEND": "apple-unified",
        "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": json.dumps(registry, separators=(",", ":")),
        "GPU_HOUSEKEEPER_STRATA_MODEL_ALIASES": os.environ.get("GPU_HOUSEKEEPER_STRATA_MODEL_ALIASES", ""),
        "GPU_HOUSEKEEPER_ACCEPT_FORWARDED": "true",
        "GPU_HOUSEKEEPER_FORWARD_SUBMIT_RETRY_SECONDS": os.environ.get("GPU_HOUSEKEEPER_FORWARD_SUBMIT_RETRY_SECONDS", "3"),
        "GPU_HOUSEKEEPER_FORWARD_SUBMIT_TIMEOUT_MS": os.environ.get("GPU_HOUSEKEEPER_FORWARD_SUBMIT_TIMEOUT_MS", "1500"),
        "GPU_HOUSEKEEPER_APPLE_MEMORY_RESERVE_MB": "8192",
        "GPU_HOUSEKEEPER_IDLE_GRACE_SEC": os.environ["IDLE_GRACE_SEC"],
        "GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC": "300",
        "GPU_HOUSEKEEPER_STRATA_METRICS_INTERVAL_SEC": os.environ.get("GPU_HOUSEKEEPER_STRATA_METRICS_INTERVAL_SEC", "15"),
        "GPU_HOUSEKEEPER_OLLAMA_MODEL_STORE_PATH": os.path.join(home, ".ollama", "models"),
        "GPU_HOUSEKEEPER_ALLOW_MODEL_PULL": "true",
        "GPU_HOUSEKEEPER_MODEL_ALLOWLIST": "*",
        "GPU_HOUSEKEEPER_PYA_DIR": state_dir,
        "OLLAMA_RUNTIME_URL": "http://127.0.0.1:11434",
        "OLLAMA_RUNTIME_TIMEOUT_SEC": "1800"
    },
    "StandardOutPath": os.path.join(log_dir, "housekeeper.log"),
    "StandardErrorPath": os.path.join(log_dir, "housekeeper.error.log")
}
if os.environ["SYSTEM_INSTALL"].lower() == "true":
    housekeeper["UserName"] = os.environ["HOUSEKEEPER_USER"]
    housekeeper["EnvironmentVariables"]["HOME"] = home
    housekeeper["EnvironmentVariables"]["USER"] = os.environ["HOUSEKEEPER_USER"]

if strata_url:
    housekeeper["EnvironmentVariables"].update({
        "GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": strata_url,
        "GPU_HOUSEKEEPER_STRATA_DEVICE_ID": "apple0",
        "GPU_HOUSEKEEPER_STRATA_VRAM_REQUIRED_MB": os.environ["STRATA_MEMORY_FLOOR_MB"],
        "GPU_HOUSEKEEPER_STRATA_DEFAULT_CONTEXT_LENGTH": os.environ["STRATA_CONTEXT_LENGTH"],
        "GPU_HOUSEKEEPER_STRATA_KEEP_WARM": os.environ["STRATA_KEEP_WARM"],
        "GPU_HOUSEKEEPER_STRATA_READY_TIMEOUT_SEC": "120"
    })

if llamacpp_url:
    llamacpp_env = {
        "GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL": llamacpp_url,
        "GPU_HOUSEKEEPER_LLAMACPP_DEFAULT_CONTEXT_LENGTH": os.environ["LLAMACPP_CONTEXT_LENGTH"],
        "GPU_HOUSEKEEPER_LLAMACPP_MODEL_ID": os.environ["LLAMACPP_MODEL_ID"],
    }
    if llamacpp_command:
        llamacpp_env["GPU_HOUSEKEEPER_LLAMACPP_CONTAINER"] = ""
    housekeeper["EnvironmentVariables"].update(llamacpp_env)

if comfyui_url:
    housekeeper["EnvironmentVariables"]["COMFYUI_RUNTIME_URL"] = comfyui_url

for path, value in ((os.environ["HOUSEKEEPER_PLIST"], housekeeper),):
    if os.environ["SYSTEM_INSTALL"].lower() == "true" and os.path.exists(path):
        shutil.copy2(path, os.environ["SYSTEM_PLIST_BACKUP"])
    with open(path, "wb") as handle:
        plistlib.dump(value, handle)
    os.chmod(path, 0o644 if os.environ["SYSTEM_INSTALL"].lower() == "true" else 0o600)
    if os.environ["SYSTEM_INSTALL"].lower() == "true":
        os.chown(path, 0, 0)
PY

if [[ "$SYSTEM_INSTALL" == true && -f "$LAUNCH_AGENTS/$HOUSEKEEPER_LABEL.plist" ]]; then
  launchctl bootout "user/$SERVICE_UID/$HOUSEKEEPER_LABEL" >/dev/null 2>&1 || true
  launchctl bootout "gui/$SERVICE_UID/$HOUSEKEEPER_LABEL" >/dev/null 2>&1 || true
  mv "$LAUNCH_AGENTS/$HOUSEKEEPER_LABEL.plist" "$LAUNCH_AGENTS/$HOUSEKEEPER_LABEL.plist.system-disabled"
fi

launchctl bootout "$USER_DOMAIN/$HOUSEKEEPER_LABEL" >/dev/null 2>&1 || true
if [[ "$SYSTEM_INSTALL" == true ]]; then
  for _ in $(seq 1 20); do
    if ! lsof -nP -iTCP:"$HOUSEKEEPER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  if lsof -nP -iTCP:"$HOUSEKEEPER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "The existing system Housekeeper listener did not stop after bootout; leaving its process intact." >&2
    exit 1
  fi
fi
if launchctl bootstrap "$USER_DOMAIN" "$HOUSEKEEPER_PLIST" >/dev/null 2>&1; then
  rm -f "$HOUSEKEEPER_PID_FILE"
  launchctl kickstart -k "$USER_DOMAIN/$HOUSEKEEPER_LABEL" >/dev/null 2>&1 || true
else
  if [[ "$SYSTEM_INSTALL" == true ]]; then
    cp -p "$SYSTEM_PLIST_BACKUP" "$HOUSEKEEPER_PLIST"
    launchctl bootstrap "$USER_DOMAIN" "$HOUSEKEEPER_PLIST" >/dev/null 2>&1 || true
    echo "Could not bootstrap the system Housekeeper LaunchDaemon; restored its previous plist." >&2
    exit 1
  fi
  echo "User launchd bootstrap unavailable; starting headless Housekeeper supervisor."
  stop_housekeeper_pid() {
    local candidate_pid="$1"
    local candidate_command
    candidate_command="$(ps -p "$candidate_pid" -o command= 2>/dev/null || true)"
    if [[ "$candidate_command" == *"$SERVER_PATH"* && "$candidate_command" == *"--port $HOUSEKEEPER_PORT"* ]]; then
      kill "$candidate_pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$candidate_pid" 2>/dev/null || break
        sleep 1
      done
    fi
  }
  if [[ -s "$HOUSEKEEPER_PID_FILE" ]]; then
    old_pid="$(cat "$HOUSEKEEPER_PID_FILE")"
    stop_housekeeper_pid "$old_pid"
    rm -f "$HOUSEKEEPER_PID_FILE"
  fi
  if command -v lsof >/dev/null 2>&1; then
    while IFS= read -r listener_pid; do
      [[ -n "$listener_pid" ]] && stop_housekeeper_pid "$listener_pid"
    done < <(lsof -t -nP -iTCP:"$HOUSEKEEPER_PORT" -sTCP:LISTEN 2>/dev/null || true)
  fi
  runner='import os,plistlib,sys;p=plistlib.load(open(sys.argv[1],"rb"));e=os.environ.copy();e.update(p.get("EnvironmentVariables",{}));a=p["ProgramArguments"];os.execvpe(a[0],a,e)'
  nohup /usr/bin/python3 -c "$runner" "$HOUSEKEEPER_PLIST" \
    </dev/null >>"$LOG_DIR/housekeeper.log" 2>&1 &
  echo "$!" > "$HOUSEKEEPER_PID_FILE"
fi

# Keep production readiness within 60 seconds and confirm the requested Strata
# registration instead of accepting a stale Housekeeper listener.
housekeeper_ready=false
for _ in $(seq 1 60); do
  strata_registered=true
  if [[ -n "$STRATA_RUNTIME_URL" ]]; then
    strata_catalog="$(curl -fsS --max-time 2 "http://127.0.0.1:$HOUSEKEEPER_PORT/runtime/strata/models" 2>/dev/null || true)"
    [[ "$strata_catalog" == *'"status": "missing"'* ]] && strata_registered=false
  fi
  if curl -fsS http://127.0.0.1:11434/api/version >/dev/null 2>&1 \
    && curl -fsS "http://127.0.0.1:$HOUSEKEEPER_PORT/health" >/dev/null 2>&1 \
    && lsof -nP -iTCP:"$HOUSEKEEPER_PORT" -sTCP:LISTEN 2>/dev/null | grep -F "$BIND_HOST" >/dev/null \
    && [[ "$strata_registered" == true ]]; then
    housekeeper_ready=true
    break
  fi
  sleep 1
done

if [[ "$housekeeper_ready" != true ]]; then
  echo "Housekeeper did not become ready with its requested runtime registry within 60 seconds." >&2
  tail -40 "$LOG_DIR/housekeeper.log" "$LOG_DIR/housekeeper.error.log" >&2 2>/dev/null || true
  exit 1
fi

curl -fsS http://127.0.0.1:11434/api/version >/dev/null
curl -fsS "http://127.0.0.1:$HOUSEKEEPER_PORT/health" >/dev/null
if ! lsof -nP -iTCP:"$HOUSEKEEPER_PORT" -sTCP:LISTEN 2>/dev/null | grep -F "$BIND_HOST" >/dev/null; then
  echo "Housekeeper did not listen on the configured address: $BIND_HOST:$HOUSEKEEPER_PORT" >&2
  tail -40 "$LOG_DIR/housekeeper.log" "$LOG_DIR/housekeeper.error.log" >&2 2>/dev/null || true
  exit 1
fi
echo "Native Ollama and Pyash GPU Housekeeper are running."
echo "Ollama is started and supervised by the Housekeeper process."
echo "Ollama API: loopback only at http://127.0.0.1:11434"
echo "Housekeeper peer: $HOUSEKEEPER_URL; host id $HOUSEKEEPER_HOST_ID"
echo "Model pulls require explicit queued provisioning and host capacity checks."
if [[ -n "$STRATA_RUNTIME_URL" ]]; then
  echo "Strata API: $STRATA_RUNTIME_URL; Housekeeper runtime registered on apple0"
  echo "Strata admission floor: $STRATA_MEMORY_FLOOR_MB MiB unified memory"
fi
if [[ -n "$LLAMACPP_RUNTIME_URL" ]]; then
  echo "llama.cpp API: $LLAMACPP_RUNTIME_URL; Housekeeper runtime registered as exclusiveHostGpu"
  if [[ -n "$LLAMACPP_COMMAND" ]]; then
    echo "llama.cpp start command: $LLAMACPP_COMMAND"
  else
    echo "llama.cpp start command: none (Housekeeper queries the externally managed server only)"
  fi
fi
if [[ -n "$COMFYUI_RUNTIME_URL" ]]; then
  echo "ComfyUI API: $COMFYUI_RUNTIME_URL; native Apple Metal/MPS runtime registered on apple0"
fi
