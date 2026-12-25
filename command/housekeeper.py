#!/usr/bin/env python3
"""Operator client for one local GPU Housekeeper (stdlib only).

Usage:
  python3 command/housekeeper.py status [--host host=http://...] [--json]
  python3 command/housekeeper.py restart | deploy
  python3 command/housekeeper.py model disable|load|verify MODEL

Mutations (restart/deploy/model) always target the local Housekeeper at
GPU_HOUSEKEEPER_URL (default http://127.0.0.1:18886) and require an idle,
ready service. `status` queries the local host plus any --host peers.
This replaces the fleet-specific Node client for day-to-day operation;
the full multi-host status report stays in the parent Pyash checkout.
"""
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USAGE = "usage: housekeeper status | restart | deploy | model disable|load|verify MODEL"

STRATA_DISABLED = "GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS"
STRATA_WARM = "GPU_HOUSEKEEPER_STRATA_KEEP_WARM"
LLAMA_DISABLED = "GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS"
LLAMA_WARM = "GPU_HOUSEKEEPER_LLAMACPP_KEEP_WARM"


class HousekeeperError(RuntimeError):
    pass


def runtime_for_model(state, runtime_name, model):
    for row in state.get("runtimes") or []:
        if row.get("runtimeName") == runtime_name and (row.get("model") == model or row.get("openaiModelId") == model):
            return row
    return None


def has_disabled_id(disabled, model):
    return any(str(item).lower() == model.lower() for item in disabled or [])


def block_config(text, model, runtime_name):
    """Set the disabled list and keep-warm=false for one runtime in .env text."""
    lines = text.rstrip("\n").split("\n")
    disabled_key, warm_key = (LLAMA_DISABLED, LLAMA_WARM) if runtime_name == "llama.cpp" else (STRATA_DISABLED, STRATA_WARM)
    for key in (disabled_key, warm_key):
        hits = [line for line in lines if re.match(rf"^\s*(?:export\s+)?{key}\b", line)]
        if len(hits) > 1 or (hits and not hits[0].startswith(f"{key}=")):
            raise HousekeeperError(f"ambiguous {key}")
        value = hits[0][len(key) + 1:] if hits else ""
        if not re.fullmatch(r"[\w./:, -]*", value):
            raise HousekeeperError(f"unsupported {key} syntax")
        ids = [item.strip() for item in value.split(",") if item.strip()]
        rendered = f"{key}={'false' if key == warm_key else ','.join(dict.fromkeys(ids + [model]))}"
        if hits:
            lines[lines.index(hits[0])] = rendered
        else:
            lines.append(rendered)
    return "\n".join(lines) + "\n"


class LocalIO:
    """HTTP + host actions against the local Housekeeper."""

    def __init__(self, base_url=None, env_file=None, restart_script=None):
        self.base_url = (base_url or os.environ.get("GPU_HOUSEKEEPER_URL") or "http://127.0.0.1:18886").rstrip("/")
        self.host = platform.node().lower()
        self.file = Path(env_file) if env_file else ROOT / "service" / ".env"
        self.restart_script = Path(restart_script) if restart_script else ROOT / "command" / "soft-restart.sh"

    def request(self, path, body=None):
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("GPU_HOUSEKEEPER_OPENAI_API_KEY")
        if key and path.startswith("/v1/"):
            headers["Authorization"] = f"Bearer {key}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data, headers=headers,
            method="POST" if body is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=60 if body is not None else 5) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            raise HousekeeperError(f"{path}: HTTP {err.code}") from err
        except urllib.error.URLError as err:
            raise HousekeeperError(f"{path}: {err.reason}") from err

    def restart(self):
        # soft-restart drains before calling begin.sh (compose up --build).
        env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""),
               "DOCKER_CONTEXT": "default", "GPU_HOUSEKEEPER_DRAIN_TIMEOUT_SEC": "60"}
        result = subprocess.run(
            [str(self.restart_script)], env=env, capture_output=True, text=True, timeout=3600,
        )
        if result.returncode != 0:
            raise HousekeeperError(result.stderr.strip() or "soft-restart failed")
        if result.stdout.strip():
            print(result.stdout.strip())

    def blocked(self, model, runtime_name="strata"):
        disabled_key, warm_key = (LLAMA_DISABLED, LLAMA_WARM) if runtime_name == "llama.cpp" else (STRATA_DISABLED, STRATA_WARM)
        result = subprocess.run(
            ["docker", "--context", "default", "exec", "gpu-housekeeper", "printenv", disabled_key, warm_key],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            raise HousekeeperError(f"docker exec printenv failed: {result.stderr.strip()}")
        ids, _, keep_warm = result.stdout.partition("\n")
        return model in [item.strip() for item in ids.split(",")] and keep_warm.strip() == "false"


def inspect(io, mutate):
    health = io.request("/health")
    state = io.request("/snapshot")
    if health.get("status") != "ok" or health.get("ready") is not True:
        raise HousekeeperError("local Housekeeper is not ready")
    if state.get("hostId") != io.host:
        raise HousekeeperError("local Housekeeper host mismatch")
    if mutate:
        queue = io.request("/queue")
        jobs = queue.get("jobs")
        if (state.get("executionSlotBusy") is not False
                or queue.get("localRunningCount") != 0
                or queue.get("localQueuedCount") != 0
                or queue.get("dispatchPaused") is not False
                or queue.get("acceptingJobs") is not True
                or not isinstance(jobs, list)
                or any(job.get("forwarded") is not True or not job.get("executionHostId")
                       or job.get("executionHostId") == io.host for job in jobs)):
            raise HousekeeperError("local queue active, paused or unknown")
    return state


def disable(io, state, runtime, model):
    if not model:
        raise HousekeeperError("disable requires an exact model ID")
    runtime_name = runtime["runtimeName"]
    if runtime_name == "strata":
        if runtime.get("status") != "running" or not isinstance(runtime.get("loaded"), bool):
            raise HousekeeperError("unknown Strata state")
    elif runtime_name == "llama.cpp":
        if runtime.get("status") not in ("running", "stopped") or not isinstance(runtime.get("loaded"), bool):
            raise HousekeeperError("unknown llama.cpp state")
    else:
        raise HousekeeperError(f"unsupported runtime for disable: {runtime_name}")
    original = io.file.read_text(encoding="utf-8")
    updated = block_config(original, model, runtime_name)
    # The in-memory profile may disappear on redeploy. Never send a blanket discharge.
    if runtime.get("loaded"):
        profiles = [row for row in state.get("profiles") or [] if row.get("profileName") == model]
        if runtime_name == "strata" and (len(profiles) != 1 or profiles[0].get("runtimeName") != runtime_name):
            raise HousekeeperError(f"no unique {runtime_name} profile")
        result = io.request("/discharge", {"profileName": model})
        if result.get("success") is not True or result.get("discharged") is not True or result.get("runtimeName") != runtime_name:
            raise HousekeeperError(f"Housekeeper did not confirm {runtime_name} discharge")
        after = inspect(io, True)
        if not any(row.get("runtimeName") == runtime_name and row.get("loaded") is False
                   and (not row.get("model") or row.get("model") == model)
                   and (not row.get("openaiModelId") or row.get("openaiModelId") == model)
                   for row in after.get("runtimes") or []):
            raise HousekeeperError(f"{runtime_name} discharge not visible in snapshot")
    if original != updated:
        if io.file.read_text(encoding="utf-8") != original:
            raise HousekeeperError("host settings changed during disable")
        fd, temp = tempfile.mkstemp(dir=io.file.parent, prefix=io.file.name + ".", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(updated)
        os.chmod(temp, 0o600)
        os.replace(temp, io.file)
    io.restart()


def admin(args, io=None):
    io = io or LocalIO()
    command, action, model = (list(args) + [None, None])[:3]
    if len(args) == 1 and command == "status":
        return render_status(io)
    if len(args) == 1 and command in ("restart", "deploy"):
        inspect(io, True)
        io.restart()
        inspect(io, False)
        print(f"{io.host}: {command} complete")
        return 0
    if command != "model" or len(args) != 3 or action not in ("disable", "load", "verify") \
            or not re.fullmatch(r"[\w][\w./:-]*", model or ""):
        raise HousekeeperError(USAGE)
    state = inspect(io, action != "verify")
    strata = runtime_for_model(state, "strata", model)
    llama = runtime_for_model(state, "llama.cpp", model)
    if not llama and any(row.get("runtimeName") == "llama.cpp" and not row.get("model") and not row.get("openaiModelId")
                         for row in state.get("runtimes") or []):
        if any(row.get("id") == model for row in io.request("/v1/models").get("data") or []):
            llama = next(row for row in state.get("runtimes") if row.get("runtimeName") == "llama.cpp")
    if action == "disable":
        runtime = strata or llama
        if not runtime:
            raise HousekeeperError("expected exact local model ID")
        disable(io, state, runtime, model)
    elif action == "load":
        if strata or not llama or (llama.get("model") and llama["model"] != model) \
                or not any(row.get("id") == model for row in io.request("/v1/models").get("data") or []):
            raise HousekeeperError("expected exact configured llama.cpp model ID")
        result = io.request("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": "Reply OK"}],
            "max_tokens": 1, "stream": False,
        })
        if not result.get("choices") or not result["choices"][0].get("message"):
            raise HousekeeperError("managed load did not complete")
    live = state if action == "verify" else inspect(io, False)
    if action == "load":
        runtime = runtime_for_model(live, "llama.cpp", model)
        if not runtime or runtime.get("status") != "running" or runtime.get("loaded") is not True:
            raise HousekeeperError("llama.cpp not loaded")
        print(f"{io.host}: llama.cpp {model} loaded")
        return 0
    live_strata = runtime_for_model(live, "strata", model)
    if live_strata:
        if (live_strata.get("status") != "running" or live_strata.get("loaded") is not False
                or not has_disabled_id(live.get("strataDisabledModels"), model)
                or not io.blocked(model, "strata")):
            raise HousekeeperError("Strata not verified disabled and unloaded")
        print(f"{io.host}: strata {model} disabled and unloaded")
        return 0
    live_llama = runtime_for_model(live, "llama.cpp", model)
    if live_llama:
        if (live_llama.get("status") not in ("running", "stopped") or live_llama.get("loaded") is not False
                or not has_disabled_id(live.get("llamaCppDisabledModels"), model)
                or not io.blocked(model, "llama.cpp")):
            raise HousekeeperError("llama.cpp not verified disabled and unloaded")
        print(f"{io.host}: llama.cpp {model} disabled and unloaded")
        return 0
    raise HousekeeperError("unknown or unavailable local model")


def render_status(io, hosts=None, as_json=False):
    """Local (and optionally --host peer) health/snapshot/queue summary."""
    targets = [{"id": io.host, "base_url": io.base_url}]
    for spec in hosts or []:
        if "=" not in spec:
            raise HousekeeperError(f"--host expects host=http://...: {spec}")
        host_id, url = spec.split("=", 1)
        targets.append({"id": host_id, "base_url": url.rstrip("/")})
    report = {"checkedAt": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
              "hosts": []}
    for target in targets:
        entry = {"id": target["id"], "baseUrl": target["base_url"], "errors": {}}
        for endpoint in ("health", "queue", "snapshot"):
            try:
                entry[endpoint] = fetch_json(target["base_url"] + "/" + endpoint)
            except Exception as err:  # noqa: BLE001 - report per-endpoint, keep going
                entry["errors"][endpoint] = str(err)
        report["hosts"].append(entry)
    if as_json:
        print(json.dumps(report, indent=2))
        return 0
    for entry in report["hosts"]:
        health, queue, snapshot = entry.get("health") or {}, entry.get("queue") or {}, entry.get("snapshot") or {}
        print(f"{entry['id']} · {'ok' if health.get('ready') else 'unavailable'}"
              + (f" · {entry['errors']}" if entry["errors"] else ""))
        print(f"  queued: {queue.get('localQueuedCount', '?')} · running: {queue.get('localRunningCount', '?')}"
              + (f" · dispatch {'paused' if queue.get('dispatchPaused') else 'active'}" if 'dispatchPaused' in queue else ""))
        for row in snapshot.get("runtimes") or []:
            model = row.get("model") or row.get("openaiModelId") or "-"
            print(f"  {row.get('runtimeName')}: {row.get('status')} · loaded={row.get('loaded')} · {model}"
                  + (f" · ctx {row.get('contextLength')}" if row.get("contextLength") else ""))
    return 0


def fetch_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "status":
            rest = args[1:]
            hosts, as_json = [], False
            index = 0
            while index < len(rest):
                if rest[index] == "--json":
                    as_json = True
                elif rest[index] == "--host" and index + 1 < len(rest):
                    hosts.append(rest[index + 1])
                    index += 1
                else:
                    raise HousekeeperError(USAGE)
                index += 1
            return render_status(LocalIO(), hosts, as_json)
        return admin(args)
    except HousekeeperError as err:
        print(f"housekeeper: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
