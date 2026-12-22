#!/usr/bin/env python3
"""GPU Housekeeper benchmark harness.

Submits N jobs of one scenario to a Housekeeper, measures wall latency,
queue wait, runtime execution and the executing host, and prints a
markdown summary. Standard library only.

Scenarios:
  llm      generic llm pool (qwen4 destinations first, glimmer fallback)
  glimmer  direct glimmer-chat on the local Housekeeper
  comfyui  comfyui-draw with a user-provided ComfyUI API-format graph

Usage:
  python3 benchmarks/bench.py --scenario llm --jobs 6 --prompt "..."
  python3 benchmarks/bench.py --scenario glimmer --jobs 3
  python3 benchmarks/bench.py --scenario comfyui --workflow graph.json --jobs 2

Recorded per job: status, wall time, queue wait, runtime time, host.
Aggregate: success count, p50/p95 wall latency, mean queue wait and
runtime time, hosts used. JSON detail is written to --out.
"""

import argparse
import json
import statistics
import time
import urllib.request
import uuid

TERMINAL = {"success", "fail", "cancelled"}


def request_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = int(fraction * (len(ordered) - 1))
    return ordered[index]


def build_job(scenario, args):
    handle_id = f"bench-{scenario}-{uuid.uuid4().hex[:8]}"
    messages = [{"role": "user", "content": args.prompt}]
    if scenario == "llm":
        return {
            "handleId": handle_id,
            "runtimeName": "llm",
            "profileName": "llm-chat",
            "jobSpec": {
                "kind": "llm-chat",
                "payload": {"model": args.model, "messages": messages},
            },
        }
    if scenario == "glimmer":
        return {
            "handleId": handle_id,
            "runtimeName": "glimmer",
            "profileName": "glimmer-chat",
            "jobSpec": {"kind": "glimmer-chat", "payload": {"messages": messages}},
        }
    if scenario == "comfyui":
        with open(args.workflow, encoding="utf-8") as handle:
            graph = json.load(handle)
        return {
            "handleId": handle_id,
            "runtimeName": "comfyui",
            "profileName": "comfyui-draw",
            "jobSpec": {"kind": "comfyui-draw", "workflow": graph},
        }
    raise ValueError(f"unknown scenario: {scenario}")


def run_one(url, job, wait_timeout_s):
    record = {
        "handleId": job["handleId"],
        "status": "timeout",
        "wallMs": None,
        "queueWaitMs": None,
        "runtimeMs": None,
        "host": "",
        "error": "",
    }
    started = time.time()
    try:
        accepted = request_json(f"{url}/submit", job)
    except Exception as err:  # submission itself failed
        record["status"] = "submit-failed"
        record["error"] = str(err)
        return record
    if not accepted.get("accepted"):
        record["status"] = "rejected"
        record["error"] = accepted.get("error", "")
        return record
    job_id = accepted.get("remoteJobId") or job["handleId"]
    deadline = started + wait_timeout_s
    while time.time() < deadline:
        try:
            status = request_json(
                f"{url}/job/{job_id}/wait?timeoutMs=20000", timeout=30
            )
        except Exception as err:
            record["status"] = "poll-failed"
            record["error"] = str(err)
            return record
        state = (status.get("status") or "").lower()
        if state in TERMINAL:
            timings = status.get("timings") or {}
            record["status"] = state
            record["wallMs"] = round((time.time() - started) * 1000, 1)
            record["queueWaitMs"] = timings.get("queueWaitMs")
            record["runtimeMs"] = timings.get("runtimeMs")
            record["host"] = status.get("executionHostId") or ""
            record["error"] = status.get("error") or status.get("message") or ""
            return record
        time.sleep(0.5)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:18886")
    parser.add_argument("--scenario", required=True,
                        choices=["llm", "glimmer", "comfyui"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--prompt", default="Reply with one short sentence saying you are ready.")
    parser.add_argument("--model", default="qwen4",
                        help="model alias for the llm scenario")
    parser.add_argument("--workflow", help="ComfyUI API-format graph for comfyui")
    parser.add_argument("--wait-timeout", type=float, default=600.0)
    parser.add_argument("--out", help="write JSON detail to this path")
    args = parser.parse_args()

    if args.scenario == "comfyui" and not args.workflow:
        parser.error("the comfyui scenario needs --workflow <graph.json>")

    records = []
    for index in range(args.jobs):
        job = build_job(args.scenario, args)
        record = run_one(args.url, job, args.wait_timeout)
        records.append(record)
        print(
            f"[{index + 1}/{args.jobs}] {record['status']} "
            f"wall={record['wallMs']}ms queue={record['queueWaitMs']}ms "
            f"runtime={record['runtimeMs']}ms host={record['host']}",
            flush=True,
        )

    ok = [r for r in records if r["status"] == "success"]
    walls = [r["wallMs"] for r in ok if r["wallMs"] is not None]
    queues = [r["queueWaitMs"] for r in ok if r["queueWaitMs"] is not None]
    runtimes = [r["runtimeMs"] for r in ok if r["runtimeMs"] is not None]
    hosts = sorted({r["host"] for r in records if r["host"]})

    print("\n| job | status | wall ms | queue ms | runtime ms | host |")
    print("| --- | --- | ---: | ---: | ---: | --- |")
    for index, record in enumerate(records, 1):
        print(f"| {index} | {record['status']} | {record['wallMs']} | "
              f"{record['queueWaitMs']} | {record['runtimeMs']} | {record['host']} |")
    print(f"\nsuccess {len(ok)}/{len(records)} · "
          f"p50 wall {percentile(walls, 0.5)} ms · "
          f"p95 wall {percentile(walls, 0.95)} ms · "
          f"mean queue {round(statistics.mean(queues), 1) if queues else 'n/a'} ms · "
          f"mean runtime {round(statistics.mean(runtimes), 1) if runtimes else 'n/a'} ms · "
          f"hosts {', '.join(hosts) or 'none'}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "scenario": args.scenario,
                    "model": args.model,
                    "jobs": args.jobs,
                    "url": args.url,
                    "records": records,
                },
                handle,
                indent=2,
            )
        print(f"wrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
