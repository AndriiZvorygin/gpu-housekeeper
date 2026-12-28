#!/usr/bin/env python3
"""Fleet-wide status report for GPU Housekeeper (stdlib only).

Usage:
  python3 command/fleet_status.py [--host id=http://...] [--config PATH] [--json]

Hosts come from --host flags, else from a JSON config file, in this
order: --config PATH, then ~/.config/gpu-housekeeper/hosts.json, then
auto-discovery from the local seed (its /snapshot federation.peers),
then the fleet shipped in this repo (command/hosts.json), then the
local Housekeeper only (GPU_HOUSEKEEPER_URL or http://127.0.0.1:18886).
The config file is either a list of {"id", "label", "baseUrl"} objects or a
{"hosts": ..., "precedence": [...]} wrapper. A "precedence" list is
printed as the routing-precedence line; without it that line is omitted.

This is the standalone, reproducible fleet report: it reads only the
/health, /queue and /snapshot endpoints of each host, and exits 1 when
any host reports an error. External-provider health (CommandCode /
OpenAI credential probes) is a consuming-checkout concern and is not
part of this report.
"""
import json
import os
import platform
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REQUEST_TIMEOUT_SECONDS = 5.0
ENDPOINTS = ("health", "queue", "snapshot")
USER_CONFIG_PATH = Path(os.path.expanduser("~/.config/gpu-housekeeper/hosts.json"))
REPO_DEFAULT_CONFIG = Path(__file__).resolve().parent / "hosts.json"


def is_record(value):
    return isinstance(value, dict)


def text_or_none(value):
    return value if isinstance(value, str) and value else None


def number_or_none(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def boolean_or_none(value):
    return value if isinstance(value, bool) else None


def fmt_number(value):
    if value is None:
        return "?"
    if isinstance(value, float) and value == int(value):
        value = int(value)
    return f"{value:,}"


def fmt_mb(value):
    return fmt_number(value)


def get_json(url, timeout_seconds=REQUEST_TIMEOUT_SECONDS):
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(f"HTTP {response.status}")
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"unreachable: {err.reason}") from err
    except (TimeoutError, OSError) as err:
        raise RuntimeError(f"timed out after {timeout_seconds:g}s") from err
    except json.JSONDecodeError as err:
        raise RuntimeError(f"invalid JSON response: {err}") from err
    if not is_record(payload):
        raise RuntimeError("invalid JSON response: expected an object")
    return payload


def normalize_prompt_progress(progress):
    if not is_record(progress):
        return None
    fields = [number_or_none(progress.get(name)) for name in
              ("promptTokens", "cachedTokens", "uncachedTokens", "uncachedLeft", "progressPercent")]
    if any(value is None for value in fields):
        return None
    return {
        "promptTokens": fields[0], "cachedTokens": fields[1], "uncachedTokens": fields[2],
        "uncachedLeft": fields[3], "progressPercent": fields[4],
    }


def normalize_health(payload):
    startup = payload.get("startup") if is_record(payload.get("startup")) else {}
    return {
        "status": text_or_none(payload.get("status")) or "unknown",
        "ready": boolean_or_none(payload.get("ready")),
        "acceptingJobs": boolean_or_none(payload.get("acceptingJobs")),
        "dispatchPaused": boolean_or_none(payload.get("dispatchPaused")),
        "startupPhase": text_or_none(startup.get("phase")) or "",
        "startupState": text_or_none(startup.get("state")) or "",
    }


def _usage_row(row):
    return {
        "runtimeName": text_or_none(row.get("runtimeName")) or "unknown",
        "jobCount": number_or_none(row.get("jobCount")),
        "promptTokens": number_or_none(row.get("promptTokens")),
        "cachedPromptTokens": number_or_none(row.get("cachedPromptTokens")),
        "outputTokens": number_or_none(row.get("outputTokens")),
        "totalTokens": number_or_none(row.get("totalTokens")),
    }


def normalize_token_usage_24h(payload):
    if not is_record(payload):
        return None
    numbers = [number_or_none(payload.get(name)) for name in
               ("windowHours", "jobCount", "promptTokens", "cachedPromptTokens",
                "cachedPromptShare", "outputTokens", "totalTokens")]
    if numbers[0] is None or numbers[1] is None or numbers[2] is None or numbers[5] is None or numbers[6] is None:
        return None
    rows = lambda value: [row for row in (value if isinstance(value, list) else []) if is_record(row)]
    return {
        "windowHours": numbers[0], "jobCount": numbers[1], "promptTokens": numbers[2],
        "cachedPromptTokens": numbers[3], "cachedPromptShare": numbers[4],
        "outputTokens": numbers[5], "totalTokens": numbers[6],
        "byRuntime": [_usage_row(row) for row in rows(payload.get("byRuntime"))],
        "byModel": [{**_usage_row(row), "modelName": text_or_none(row.get("modelName"))}
                    for row in rows(payload.get("byModel"))],
    }


def normalize_snapshot(payload):
    devices = payload.get("devices") if isinstance(payload.get("devices"), list) else []
    slots = payload.get("executionSlots") if isinstance(payload.get("executionSlots"), list) else []
    runtimes = payload.get("runtimes") if isinstance(payload.get("runtimes"), list) else []
    federation = payload.get("federation") if is_record(payload.get("federation")) else {}
    peers = federation.get("peers") if isinstance(federation.get("peers"), list) else []
    return {
        "tokenUsage24h": normalize_token_usage_24h(payload.get("tokenUsage24h")),
        "peers": [
            {"hostId": text_or_none(peer.get("hostId")), "url": text_or_none(peer.get("url"))}
            for peer in peers if is_record(peer) and peer.get("hostId") and peer.get("url")
        ],
        "devices": [
            {
                "deviceId": text_or_none(device.get("deviceId")) or "unknown",
                "vramTotalMb": number_or_none(device.get("vramTotalMb")),
                "vramUsedMb": number_or_none(device.get("vramUsedMb")),
                "vramFreeMb": number_or_none(device.get("vramFreeMb")),
                "gpuUtilization": number_or_none(device.get("gpuUtilization")),
                "utilizationProxy": text_or_none(device.get("utilizationProxy")),
            }
            for device in devices if is_record(device)
        ],
        "executionSlots": [
            {
                "deviceId": text_or_none(slot.get("deviceId")) or "unknown",
                "busy": boolean_or_none(slot.get("busy")),
                "jobCount": len(slot["jobs"]) if isinstance(slot.get("jobs"), list) else None,
            }
            for slot in slots if is_record(slot)
        ],
        "runtimes": [
            {
                "runtimeName": text_or_none(runtime.get("runtimeName")) or "unknown",
                "status": text_or_none(runtime.get("status")) or "unknown",
                "loaded": boolean_or_none(runtime.get("loaded")),
                "model": text_or_none(runtime.get("model")),
                "gpuObserved": boolean_or_none(runtime.get("gpuObserved")),
                "stage": text_or_none(runtime.get("stage")),
                "promptProgress": normalize_prompt_progress(runtime.get("promptProgress")),
                "slotCount": number_or_none(runtime.get("slotCount")),
                "cacheRamMb": number_or_none(runtime.get("cacheRamMb")),
                "cacheRamKnown": boolean_or_none(runtime.get("cacheRamKnown")),
                "snapshotCache": boolean_or_none(runtime.get("snapshotCache")),
                "cacheDiskMb": number_or_none(runtime.get("cacheDiskMb")),
                "snapshotSummary": {
                    "lastAction": text_or_none(runtime["snapshotSummary"].get("lastAction")),
                    "count": number_or_none(runtime["snapshotSummary"].get("count")),
                    "mostRecentTag": text_or_none(runtime["snapshotSummary"].get("mostRecentTag")) or "",
                } if is_record(runtime.get("snapshotSummary")) else None,
            }
            for runtime in runtimes if is_record(runtime)
        ],
    }


def normalize_queue(payload, host_id, runtimes):
    if not isinstance(payload.get("jobs"), list):
        raise RuntimeError("invalid queue response: jobs must be an array")
    local_jobs = [job for job in payload["jobs"] if is_record(job) and job.get("executionHostId") == host_id]
    offloads = payload.get("recentOffloads") if isinstance(payload.get("recentOffloads"), list) else []
    jobs = []
    for job in local_jobs:
        runtime_name = text_or_none(job.get("runtimeName")) or "unknown"
        runtime_model = next(
            (runtime.get("model") for runtime in runtimes if runtime["runtimeName"] == runtime_name), None)
        source = text_or_none(job["source"].get("hostId")) if is_record(job.get("source")) else None
        route = job.get("route") if is_record(job.get("route")) else {}
        jobs.append({
            "id": (text_or_none(job.get("remoteJobId")) or text_or_none(job.get("jobId"))
                   or text_or_none(job.get("id")) or "unknown"),
            "status": text_or_none(job.get("status")) or "unknown",
            "runtimeName": runtime_name,
            "model": (text_or_none(job.get("model")) or text_or_none(job.get("modelName"))
                      or runtime_model or text_or_none(job.get("profileName"))),
            "executionHostId": host_id,
            "sourceHostId": source or text_or_none(job.get("originHostId")),
            "sessionTag": text_or_none(job.get("sessionTag")) or "",
            "poolFamily": text_or_none(job.get("poolFamily")) or "",
            "submittedAt": text_or_none(job.get("submittedAt")) or "",
            "firstSubmittedAt": (
                text_or_none(job.get("firstSubmittedAt"))
                or text_or_none(job.get("submittedAt")) or ""),
            "startedAt": text_or_none(job.get("startedAt")) or "",
            "snapshotRestore": (text_or_none(job["snapshotRestore"].get("outcome")) or ""
                                if is_record(job.get("snapshotRestore")) else ""),
            "offload": runtime_name == "commandcode"
                       or text_or_none(route.get("selectionPolicy")) == "commandcode-overflow",
        })
    return {
        "localQueuedCount": number_or_none(payload.get("localQueuedCount")),
        "localRunningCount": number_or_none(payload.get("localRunningCount")),
        "dispatchPaused": boolean_or_none(payload.get("dispatchPaused")),
        "recentOffloads": [
            {
                "jobId": text_or_none(offload.get("jobId")) or "",
                "model": text_or_none(offload.get("model")) or "",
                "status": text_or_none(offload.get("status")) or "",
                "seconds": number_or_none(offload.get("seconds")),
                "startedAt": text_or_none(offload.get("startedAt")) or "",
                "finishedAt": text_or_none(offload.get("finishedAt")) or "",
            }
            for offload in offloads if is_record(offload)
        ][:3],
        "jobs": jobs,
    }


def _read_endpoint(host, endpoint):
    payload = get_json(f"{host['baseUrl']}/{endpoint}")
    if endpoint == "health":
        return normalize_health(payload)
    if endpoint == "queue":
        return payload
    return normalize_snapshot(payload)


def collect_status(hosts, timeout_seconds=REQUEST_TIMEOUT_SECONDS):
    collected = []
    for host in hosts:
        errors, values = {}, {}
        with ThreadPoolExecutor(max_workers=len(ENDPOINTS)) as pool:
            futures = {endpoint: pool.submit(_read_endpoint, host, endpoint) for endpoint in ENDPOINTS}
        for endpoint, future in futures.items():
            try:
                values[endpoint] = future.result()
            except Exception as err:  # per-endpoint failure is reported, not fatal
                errors[endpoint] = str(err)
        snapshot = values.get("snapshot")
        runtimes = snapshot["runtimes"] if snapshot else []
        queue = None
        if values.get("queue") is not None:
            try:
                queue = normalize_queue(values["queue"], host["id"], runtimes)
            except Exception as err:
                errors["queue"] = str(err)
        collected.append({
            "id": host["id"], "label": host.get("label") or host["id"],
            "health": values.get("health"), "queue": queue, "snapshot": snapshot,
            "errors": errors,
        })
    return {"checkedAt": datetime.now(timezone.utc).isoformat(), "hosts": collected}


def host_state(host):
    if host["health"] and host["health"]["ready"] is False:
        return "NOT READY"
    if host["health"] and host["health"]["acceptingJobs"] is False:
        return "NOT READY"
    if host["errors"]:
        return "PARTIAL"
    if not host["queue"] or host["queue"]["localQueuedCount"] is None or host["queue"]["localRunningCount"] is None:
        return "UNKNOWN"
    if host["queue"]["localQueuedCount"] > 0 or host["queue"]["localRunningCount"] > 0:
        return "QUEUE BUSY"
    return "QUEUE IDLE"


def format_health(host):
    if host["errors"].get("health"):
        return f"unavailable ({host['errors']['health']})"
    if not host["health"]:
        return "unavailable"
    parts = [host["health"]["status"]]
    if host["health"]["ready"] is not None:
        parts.append("ready" if host["health"]["ready"] else "not ready")
    if host["health"]["acceptingJobs"] is not None:
        parts.append("accepting jobs" if host["health"]["acceptingJobs"] else "not accepting jobs")
    if not host["health"]["ready"] and host["health"]["startupPhase"]:
        parts.append(f"starting: {host['health']['startupPhase']}")
    elif not host["health"]["ready"] and host["health"]["startupState"]:
        parts.append(f"starting: {host['health']['startupState']}")
    return " · ".join(parts)


def format_duration(seconds):
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    minutes, remainder = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{remainder:02d}s"
    hours, remainder = divmod(minutes, 60)
    return f"{hours}h{remainder:02d}m"


def format_local_clock(iso):
    try:
        parsed = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return ""
    return parsed.astimezone().strftime("%H:%M:%S")


def job_age_suffix(job, now):
    first_submitted = job.get("firstSubmittedAt") or job["submittedAt"]
    stamp = (job["startedAt"] or first_submitted) if job["status"] == "running" else (first_submitted or job["startedAt"])
    if not stamp:
        return ""
    try:
        started = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return f" {format_duration(max(0, round((now - started).total_seconds())))}"


def render_queue(host, lines, now):
    if host["errors"].get("queue"):
        lines.append(f"  Queue: unavailable ({host['errors']['queue']})")
        return
    if not host["queue"]:
        lines.append("  Queue: unavailable")
        return
    queue = host["queue"]
    dispatch = "" if queue["dispatchPaused"] is None else f" · dispatch {'paused' if queue['dispatchPaused'] else 'active'}"
    lines.append(f"  Queued: {fmt_number(queue['localQueuedCount'])} · running: {fmt_number(queue['localRunningCount'])}{dispatch}")
    offload_count = sum(1 for job in queue["jobs"] if job["offload"])
    if offload_count:
        lines.append(f"  Offload: {offload_count} commandcode job{'s' if offload_count != 1 else ''} active")
    for offload in queue["recentOffloads"]:
        model = f" → {offload['model']}" if offload["model"] else ""
        seconds = f" · {offload['seconds']:.1f}s" if offload["seconds"] is not None else ""
        when = (f" · start {format_local_clock(offload['startedAt'])}" if offload["startedAt"]
                else f" · finished {format_local_clock(offload['finishedAt'])}" if offload["finishedAt"] else "")
        lines.append(f"  Recent offload: {offload['jobId']}{model} · {offload['status']}{seconds}{when}")
    if not queue["jobs"]:
        lines.append("  Jobs: none assigned locally")
        return
    running_by_runtime = {}
    for job in queue["jobs"]:
        if job["status"] == "running":
            running_by_runtime[job["runtimeName"]] = running_by_runtime.get(job["runtimeName"], 0) + 1
    predecessor = {}
    for job in queue["jobs"]:
        previous = predecessor.get(job["runtimeName"])
        hint = ""
        if (job["status"] == "queued" and previous and previous["status"] == "running"
                and running_by_runtime.get(job["runtimeName"]) == 1
                and previous["sessionTag"] and job["sessionTag"]):
            hint = " · same session" if previous["sessionTag"] == job["sessionTag"] else " · session change"
        session = f" · session #{job['sessionTag']}" if job["sessionTag"] else ""
        start_stamp = job.get("firstSubmittedAt") or job["submittedAt"]
        start = f" · start {format_local_clock(start_stamp)}" if start_stamp else ""
        pool = f" · pool {job['poolFamily']}" if job["poolFamily"] else " · direct"
        model = f"{job['runtimeName']} {job['model']}" if job["model"] else job["runtimeName"]
        restore = f" · restore {job['snapshotRestore']}" if job["snapshotRestore"] and job["snapshotRestore"] != "none" else ""
        route = (f" · from {job['sourceHostId']} → {job['executionHostId']}"
                 if job["sourceHostId"] and job["sourceHostId"] != "unknown"
                 and job["sourceHostId"] != job["executionHostId"] else "")
        offload = " · offload commandcode" if job["offload"] else ""
        lines.append(f"  {job['id']} · {job['status']}{job_age_suffix(job, now)}{session}{start}{pool}{hint}{restore}{route}{offload} · {model}")
        predecessor[job["runtimeName"]] = job


def render_snapshot(host, lines):
    if host["errors"].get("snapshot"):
        lines.append(f"  Snapshot: unavailable ({host['errors']['snapshot']})")
        return
    if not host["snapshot"]:
        lines.append("  Snapshot: unavailable")
        return
    for device in host["snapshot"]["devices"]:
        if device["gpuUtilization"] is None:
            gpu = "GPU n/a"
        elif device["utilizationProxy"] == "cpu":
            gpu = f"GPU {fmt_number(device['gpuUtilization'])}% (cpu proxy)"
        else:
            gpu = f"GPU {fmt_number(device['gpuUtilization'])}%"
        lines.append(f"  {device['deviceId']}: VRAM {fmt_mb(device['vramUsedMb'])}/{fmt_mb(device['vramTotalMb'])} MB"
                     f" · {fmt_mb(device['vramFreeMb'])} MB free · {gpu}")
    for slot in host["snapshot"]["executionSlots"]:
        busy = "state unknown" if slot["busy"] is None else ("busy" if slot["busy"] else "idle")
        jobs = "" if slot["jobCount"] is None else f" · {slot['jobCount']} slot jobs"
        lines.append(f"  Slot {slot['deviceId']}: {busy}{jobs}")
    for runtime in host["snapshot"]["runtimes"]:
        parts = [runtime["runtimeName"], runtime["status"]]
        if runtime["loaded"] is not None:
            parts.append("loaded" if runtime["loaded"] else "not loaded")
        if runtime["model"]:
            parts.append(f"model {runtime['model']}")
        if runtime["gpuObserved"] is not None:
            parts.append("GPU observed" if runtime["gpuObserved"] else "GPU not observed")
        lines.append(f"  Runtime: {' · '.join(parts)}")
        detail = []
        if runtime["stage"]:
            detail.append(f"stage {runtime['stage']}")
        progress = runtime["promptProgress"]
        if progress:
            detail.append(f"prefill {fmt_number(progress['progressPercent'])}% · cached {fmt_number(progress['cachedTokens'])}/"
                          f"{fmt_number(progress['promptTokens'])} · {fmt_number(progress['uncachedLeft'])} uncached left")
        if runtime["slotCount"]:
            detail.append(f"slots {fmt_number(runtime['slotCount'])}")
        if runtime["cacheRamKnown"] is True:
            detail.append(f"cache RAM {fmt_number(runtime['cacheRamMb'])} MB" if runtime["cacheRamMb"] else "cache RAM off")
        if runtime["cacheDiskMb"]:
            detail.append(f"disk limit {fmt_number(runtime['cacheDiskMb'])} MiB")
        if runtime["snapshotCache"] is True:
            detail.append(f"snapshots {runtime['snapshotSummary']['lastAction'] if runtime['snapshotSummary'] and runtime['snapshotSummary']['lastAction'] else 'configured'}")
        if runtime["snapshotSummary"] and runtime["snapshotSummary"]["count"]:
            detail.append(f"snapshot index: {fmt_number(runtime['snapshotSummary']['count'])} saved"
                          + (f" · latest #{runtime['snapshotSummary']['mostRecentTag']}" if runtime["snapshotSummary"]["mostRecentTag"] else ""))
        for row in detail:
            lines.append(f"    {row}")
    render_token_usage(host, lines)


def _usage_summary(usage, cached_known=True):
    summary = [f"{fmt_number(usage['jobCount'])} job{'s' if usage['jobCount'] != 1 else ''}",
               f"{fmt_number(usage['totalTokens'])} tokens"]
    if usage["promptTokens"] is not None:
        input_tokens = max(0, usage["promptTokens"] - (usage["cachedPromptTokens"] or 0))
        summary.append(f"input {fmt_number(input_tokens)}")
    if usage["outputTokens"] is not None:
        summary.append(f"output {fmt_number(usage['outputTokens'])}")
    if usage["cachedPromptTokens"] is not None:
        share = ""
        if cached_known and usage["cachedPromptShare"] is not None:
            share = f" ({usage['cachedPromptShare'] * 100:.1f}%)"
        summary.append(f"cached {fmt_number(usage['cachedPromptTokens'])}{share}")
    return summary


def fmt_hours(value):
    if isinstance(value, (int, float)) and value == int(value):
        return int(value)
    return value


def render_token_usage(host, lines):
    usage = host["snapshot"]["tokenUsage24h"] if host["snapshot"] else None
    if not usage:
        return
    hours = fmt_hours(usage["windowHours"]) if isinstance(usage["windowHours"], (int, float)) else 24
    lines.append(f"  Usage {hours}h: {' · '.join(_usage_summary(usage))}")
    for row in usage["byRuntime"]:
        lines.append(f"    {row['runtimeName']} · {fmt_number(row['jobCount'] or 0)} jobs · {fmt_number(row['totalTokens'] or 0)} tokens")
    for row in usage["byModel"]:
        model = f"{row['runtimeName']}/{row['modelName']}" if row["modelName"] else row["runtimeName"]
        lines.append(f"    model {model} · {fmt_number(row['jobCount'] or 0)} jobs · {fmt_number(row['totalTokens'] or 0)} tokens")


def fleet_totals_line(hosts):
    total_queued = total_running = 0
    unreported = 0
    for host in hosts:
        if not host["queue"] or host["queue"]["localQueuedCount"] is None or host["queue"]["localRunningCount"] is None:
            unreported += 1
            continue
        total_queued += host["queue"]["localQueuedCount"]
        total_running += host["queue"]["localRunningCount"]
    line = f"Fleet totals · queued: {total_queued} · running: {total_running}"
    if unreported:
        line += f" · {unreported} host{'s' if unreported != 1 else ''} unavailable"
    return line


def fleet_usage_lines(hosts):
    windows = [host["snapshot"]["tokenUsage24h"] for host in hosts
               if host["snapshot"] and host["snapshot"]["tokenUsage24h"]]
    if not windows:
        return []
    hours = fmt_hours(windows[0]["windowHours"]) if isinstance(windows[0]["windowHours"], (int, float)) else 24
    job_count = prompt_tokens = cached_prompt_tokens = output_tokens = total_tokens = 0
    cached_known = False
    by_runtime, by_model = {}, {}
    for usage in windows:
        job_count += usage["jobCount"] or 0
        prompt_tokens += usage["promptTokens"] or 0
        output_tokens += usage["outputTokens"] or 0
        total_tokens += usage["totalTokens"] or 0
        if usage["cachedPromptTokens"] is not None:
            cached_known = True
            cached_prompt_tokens += usage["cachedPromptTokens"]
        for row in usage["byRuntime"]:
            bucket = by_runtime.setdefault(row["runtimeName"], {
                "runtimeName": row["runtimeName"], "jobCount": 0, "totalTokens": 0})
            bucket["jobCount"] += row["jobCount"] or 0
            bucket["totalTokens"] += row["totalTokens"] or 0
        for row in usage["byModel"]:
            key = (row["runtimeName"], row["modelName"] or "")
            bucket = by_model.setdefault(key, {
                "runtimeName": row["runtimeName"], "modelName": row["modelName"], "jobCount": 0, "totalTokens": 0})
            bucket["jobCount"] += row["jobCount"] or 0
            bucket["totalTokens"] += row["totalTokens"] or 0
    summary = [f"{fmt_number(job_count)} job{'s' if job_count != 1 else ''}",
               f"{fmt_number(total_tokens)} tokens",
               f"input {fmt_number(max(0, prompt_tokens - cached_prompt_tokens))}",
               f"output {fmt_number(output_tokens)}"]
    if cached_known:
        share = f" ({cached_prompt_tokens / prompt_tokens * 100:.1f}%)" if prompt_tokens > 0 else ""
        summary.append(f"cached {fmt_number(cached_prompt_tokens)}{share}")
    lines = [f"Fleet usage {hours}h: {' · '.join(summary)}"]
    for row in sorted(by_runtime.values(), key=lambda item: (-item["totalTokens"], item["runtimeName"])):
        lines.append(f"    {row['runtimeName']} · {fmt_number(row['jobCount'])} jobs · {fmt_number(row['totalTokens'])} tokens")
    for row in sorted(by_model.values(), key=lambda item: (-item["totalTokens"], item["runtimeName"], item["modelName"] or "")):
        model = f"{row['runtimeName']}/{row['modelName']}" if row["modelName"] else row["runtimeName"]
        lines.append(f"    model {model} · {fmt_number(row['jobCount'])} jobs · {fmt_number(row['totalTokens'])} tokens")
    return lines


def render_status(result, precedence=None, now=None):
    now = now or datetime.now(timezone.utc)
    lines = [f"Housekeeper fleet status · {now.isoformat()}"]
    if precedence:
        lines.append(f"Routing precedence · {' → '.join(precedence)}")
    lines.append(fleet_totals_line(result["hosts"]))
    lines.extend(fleet_usage_lines(result["hosts"]))
    for host in result["hosts"]:
        lines.append(f"\n{host['label']} ({host['id']}) · {host_state(host)}")
        lines.append(f"  Health: {format_health(host)}")
        render_queue(host, lines, now)
        render_snapshot(host, lines)
        for endpoint, message in host["errors"].items():
            if endpoint not in ENDPOINTS:
                lines.append(f"  {endpoint}: {message}")
    return "\n".join(lines)


def _parse_hosts_config(data):
    """Parse a hosts config: a list of objects, or a {"hosts": ..., "precedence": [...]} wrapper."""
    if isinstance(data, list):
        hosts = [{"id": item["id"], "label": item.get("label") or item["id"],
                  "baseUrl": item["baseUrl"].rstrip("/")} for item in data]
        return hosts, None
    if isinstance(data, dict):
        hosts_spec = data.get("hosts")
        if isinstance(hosts_spec, list):
            hosts = [{"id": item["id"], "label": item.get("label") or item["id"],
                      "baseUrl": item["baseUrl"].rstrip("/")} for item in hosts_spec]
        elif isinstance(hosts_spec, dict):
            hosts = [{"id": host_id, "label": host_id, "baseUrl": url.rstrip("/")}
                     for host_id, url in hosts_spec.items()]
        else:
            hosts = []
        return hosts, data.get("precedence")
    raise ValueError("hosts config must be a list or an object")


def discover_hosts(seed_base_url, fetch_snapshot=None):
    """Discover the fleet from the seed host's /snapshot federation.peers.

    Returns the seed plus its configured peers, deduplicated by id and
    URL, or None when the seed is unreachable or reports no peers. The
    registry is meshed, so one hop from any host yields the whole fleet.
    """
    fetch = fetch_snapshot or get_json
    try:
        snapshot = normalize_snapshot(fetch(f"{seed_base_url.rstrip('/')}/snapshot"))
    except Exception:
        return None
    seed_id = platform.node().lower()
    hosts = [{"id": seed_id, "label": seed_id, "baseUrl": seed_base_url.rstrip("/")} ]
    seen = {seed_id.lower(), seed_base_url.rstrip("/").lower()}
    for peer in snapshot["peers"]:
        host_id = str(peer["hostId"])
        url = str(peer["url"]).rstrip("/")
        if host_id.lower() in seen or url.lower() in seen:
            continue
        seen.add(host_id.lower())
        seen.add(url.lower())
        hosts.append({"id": host_id, "label": host_id, "baseUrl": url})
    return hosts if len(hosts) > 1 else None


def load_hosts(config_path, host_flags, discover=None):
    if host_flags:
        hosts = []
        for flag in host_flags:
            if "=" not in flag:
                raise ValueError(f"--host expects id=http://..., got {flag!r}")
            host_id, base_url = flag.split("=", 1)
            hosts.append({"id": host_id, "label": host_id, "baseUrl": base_url.rstrip("/")})
        return hosts, None
    # Precedence: explicit --config / user config, then auto-discovery
    # from the local seed, then the fleet shipped in this repo, then the
    # local host only.
    for path in ([Path(config_path)] if config_path else []) + [USER_CONFIG_PATH]:
        if path.is_file():
            return _parse_hosts_config(json.loads(path.read_text()))
    seed_url = (os.environ.get("GPU_HOUSEKEEPER_URL") or "http://127.0.0.1:18886").rstrip("/")
    discovered = (discover or discover_hosts)(seed_url)
    if discovered:
        return discovered, None
    if REPO_DEFAULT_CONFIG.is_file():
        return _parse_hosts_config(json.loads(REPO_DEFAULT_CONFIG.read_text()))
    host_id = platform.node().lower()
    return [{"id": host_id, "label": host_id, "baseUrl": seed_url}], None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    host_flags, config_path, as_json = [], None, False
    index = 0
    while index < len(args):
        if args[index] == "--host" and index + 1 < len(args):
            host_flags.append(args[index + 1])
            index += 1
        elif args[index] == "--config" and index + 1 < len(args):
            config_path = args[index + 1]
            index += 1
        elif args[index] == "--json":
            as_json = True
        else:
            print("usage: fleet_status.py [--host id=http://...] [--config PATH] [--json]", file=sys.stderr)
            return 2
        index += 1
    try:
        hosts, precedence = load_hosts(config_path, host_flags)
    except (ValueError, KeyError, json.JSONDecodeError, OSError) as err:
        print(f"fleet_status: {err}", file=sys.stderr)
        return 2
    result = collect_status(hosts)
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print(render_status(result, precedence))
    return 1 if any(host["errors"] for host in result["hosts"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
