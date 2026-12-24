#!/usr/bin/env python3
"""Bounded stress probes for a live Housekeeper fleet.

Each subcommand submits a small, bounded number of jobs through the
public API only (/submit, /v1) and reports latency, status, and (for
load balancing) the execution-host distribution. Nothing here restarts
runtimes, unloads models, or bypasses admission.

Prerequisite: confirm the fleet queue is idle before running (see
./housekeeper status in the Pyash checkout, or `python3 command/hk.py
status`). Queues are re-checked here and the run aborts if the entry
host reports queued or running jobs.

Usage:
    python3 benchmarks/stress.py embeddings --count 6
    python3 benchmarks/stress.py comfyui --count 3
    python3 benchmarks/stress.py loadbalance --count 6

Environment: GPU_HOUSEKEEPER_URL (default http://mriczo:18886),
GPU_HOUSEKEEPER_API_KEY (optional /v1 bearer token).
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request

TERMINAL = {"success", "fail", "cancelled"}


def base_url():
    return os.environ.get("GPU_HOUSEKEEPER_URL", "http://mriczo:18886").rstrip("/")


def request_json(url, payload=None, timeout=30):
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("GPU_HOUSEKEEPER_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode("utf-8", "replace"))
        except ValueError:
            return err.code, {"error": err.reason}


def assert_entry_idle():
    status, queue = request_json(f"{base_url()}/queue", timeout=10)
    if status != 200:
        raise SystemExit(f"entry /queue returned HTTP {status}; aborting stress run")
    queued = queue.get("localQueuedCount", 0)
    running = queue.get("localRunningCount", 0)
    if queued or running:
        raise SystemExit(f"entry host is not idle (queued={queued}, running={running}); aborting stress run")


def report(name, records):
    ok = [r for r in records if r.get("ok")]
    bad = [r for r in records if not r.get("ok")]
    latencies = sorted(r["latency_s"] for r in records if "latency_s" in r)
    print(f"{name}: {len(ok)} ok, {len(bad)} not ok, {len(records)} total")
    if latencies:
        print(f"  latency s: min {latencies[0]:.2f} median {latencies[len(latencies) // 2]:.2f} "
              f"p90 {latencies[min(len(latencies) - 1, int(len(latencies) * 0.9))]:.2f} max {latencies[-1]:.2f}")
    for record in bad:
        print(f"  not ok: {json.dumps(record)[:240]}")
    return 0 if not bad else 1


def run_embeddings(args):
    # /v1/embeddings is a direct API proxy, not a queued job, so the
    # idle-queue guard does not apply here.
    print(f"embeddings: {args.count} concurrent /v1/embeddings on {base_url()} model={args.model}")

    def one(index):
        started = time.monotonic()
        status, body = request_json(
            f"{base_url()}/v1/embeddings",
            {"model": args.model, "input": f"stress probe {index}: the quick brown fox jumps over the lazy dog"},
            timeout=args.timeout,
        )
        latency = time.monotonic() - started
        if status == 200:
            data = body.get("data") or []
            vector_len = len((data[0].get("embedding") or [])) if data else 0
            return {"index": index, "ok": True, "latency_s": round(latency, 2), "vector_len": vector_len}
        return {"index": index, "ok": False, "latency_s": round(latency, 2), "http": status,
                "error": str(body.get("error"))[:160]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.count) as pool:
        records = list(pool.map(one, range(args.count)))
    return report("embeddings", records)


def run_comfyui(args):
    assert_entry_idle()
    print(f"comfyui: {args.count} concurrent comfyui-draw on {base_url()} ({args.width}x{args.height}, {args.steps} steps)")

    def one(index):
        started = time.monotonic()
        envelope = {
            "handleId": f"stress-comfyui-{int(time.time())}-{index}",
            "runtimeName": "comfyui",
            "profileName": "comfyui-draw",
            "jobSpec": {
                "kind": "comfyui-draw",
                "prompt": {"positive": f"a red kite against a clear sky, stress probe {index}",
                           "width": args.width, "height": args.height,
                           "steps": args.steps, "seed": 42 + index},
            },
        }
        status, accepted = request_json(f"{base_url()}/submit", envelope, timeout=30)
        if status != 200 or not accepted.get("accepted"):
            return {"index": index, "ok": False, "latency_s": round(time.monotonic() - started, 2),
                    "stage": "submit", "http": status, "error": str(accepted)[:160]}
        job_id = accepted["remoteJobId"]
        deadline = started + args.timeout
        while time.monotonic() < deadline:
            status, current = request_json(f"{base_url()}/job/{job_id}/wait?timeoutMs=20000", timeout=30)
            if status == 200 and (current.get("status") or "") in TERMINAL:
                record = {"index": index, "ok": current.get("status") == "success",
                          "latency_s": round(time.monotonic() - started, 2),
                          "executionHostId": current.get("executionHostId"),
                          "timings": current.get("timings")}
                if current.get("status") != "success":
                    record["error"] = str(current.get("error") or current.get("message"))[:160]
                return record
            time.sleep(1)
        return {"index": index, "ok": False, "latency_s": round(time.monotonic() - started, 2),
                "stage": "wait-timeout", "job_id": job_id}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.count) as pool:
        records = list(pool.map(one, range(args.count)))
    hosts = {}
    for record in records:
        hosts[record.get("executionHostId") or "unknown"] = hosts.get(record.get("executionHostId") or "unknown", 0) + 1
    print(f"  execution hosts: {hosts}")
    return report("comfyui", records)


def run_loadbalance(args):
    assert_entry_idle()
    print(f"loadbalance: {args.count} concurrent llm-chat jobs via {base_url()} pool")

    def one(index):
        started = time.monotonic()
        envelope = {
            "handleId": f"stress-llm-{int(time.time())}-{index}",
            "runtimeName": "llm",
            "profileName": "llm",
            "jobSpec": {"kind": "llm-chat",
                        "payload": {"messages": [{"role": "user", "content": f"Reply with one short sentence about probe {index}."}]}},
        }
        status, accepted = request_json(f"{base_url()}/submit", envelope, timeout=30)
        if status != 200 or not accepted.get("accepted"):
            return {"index": index, "ok": False, "latency_s": round(time.monotonic() - started, 2),
                    "stage": "submit", "http": status, "error": str(accepted)[:160]}
        job_id = accepted["remoteJobId"]
        deadline = started + args.timeout
        while time.monotonic() < deadline:
            status, current = request_json(f"{base_url()}/job/{job_id}/wait?timeoutMs=20000", timeout=30)
            if status == 200 and (current.get("status") or "") in TERMINAL:
                record = {"index": index, "ok": current.get("status") == "success",
                          "latency_s": round(time.monotonic() - started, 2),
                          "executionHostId": current.get("executionHostId"),
                          "timings": current.get("timings")}
                if current.get("status") != "success":
                    record["error"] = str(current.get("error") or current.get("message"))[:160]
                return record
            time.sleep(1)
        return {"index": index, "ok": False, "latency_s": round(time.monotonic() - started, 2),
                "stage": "wait-timeout", "job_id": job_id}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.count) as pool:
        records = list(pool.map(one, range(args.count)))
    hosts = {}
    for record in records:
        hosts[record.get("executionHostId") or "unknown"] = hosts.get(record.get("executionHostId") or "unknown", 0) + 1
    print(f"  execution hosts: {hosts}")
    for record in records:
        timings = record.get("timings") or {}
        print(f"  probe {record['index']}: {record.get('status') or ('ok' if record.get('ok') else 'fail')} "
              f"host={record.get('executionHostId')} latency={record.get('latency_s')}s "
              f"route={timings.get('routeMs')}ms queue={timings.get('queueWaitMs')}ms runtime={timings.get('runtimeMs')}ms")
    return report("loadbalance", records)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bounded Housekeeper stress probes (live fleet).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("embeddings", help="Concurrent /v1/embeddings requests.")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--model", default="bespoke-minicheck:latest")
    p.add_argument("--timeout", type=float, default=60)
    p.set_defaults(func=run_embeddings)

    p = sub.add_parser("comfyui", help="Concurrent comfyui-draw jobs.")
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=432)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--timeout", type=float, default=600)
    p.set_defaults(func=run_comfyui)

    p = sub.add_parser("loadbalance", help="Concurrent llm-chat jobs through the llm pool.")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--timeout", type=float, default=600)
    p.set_defaults(func=run_loadbalance)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
