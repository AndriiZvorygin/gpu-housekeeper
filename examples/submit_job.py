#!/usr/bin/env python3
"""Reference client: submit one llama.cpp-chat job, wait, print the result.

Usage:
    python3 examples/submit_job.py [--url http://localhost:18886] [--model my-model.gguf] "prompt"

Standard library only. The Housekeeper accepts jobs at POST /submit and
reports progress at GET /job/<remoteJobId>/wait. The remoteJobId is
issued by the Housekeeper on acceptance; the client-chosen handleId
is only the deduplication key.
"""

import argparse
import json
import sys
import time
import urllib.request
import uuid


def request_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def job_url(base_url, remote_job_id, wait=True):
    url = f"{base_url.rstrip('/')}/job/{remote_job_id}"
    return f"{url}/wait?timeoutMs=20000" if wait else url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:18886")
    parser.add_argument("--model", default="my-model.gguf")
    parser.add_argument("prompt", nargs="?", default="Say hello in one sentence.")
    args = parser.parse_args()

    handle_id = f"example-{uuid.uuid4().hex[:12]}"
    job = {
        "handleId": handle_id,
        "runtimeName": "llama.cpp",
        "profileName": "llama.cpp-chat",
        "jobSpec": {
            "kind": "llama.cpp-chat",
            "payload": {
                "model": args.model,
                "messages": [{"role": "user", "content": args.prompt}],
            },
        },
    }
    accepted = request_json(f"{args.url}/submit", job)
    if not accepted.get("accepted"):
        print(f"rejected: {accepted}", file=sys.stderr)
        return 1
    remote_job_id = accepted.get("remoteJobId")
    if not remote_job_id:
        print(f"accepted without remoteJobId: {accepted}", file=sys.stderr)
        return 1

    deadline = time.time() + 300
    while time.time() < deadline:
        status = request_json(job_url(args.url, remote_job_id), timeout=30)
        state = status.get("status") or status.get("state")
        if state in {"completed", "done", "success"}:
            result = status.get("result") or {}
            print(json.dumps(result, indent=2))
            return 0
        if state in {"failed", "error", "cancelled"}:
            print(f"job {remote_job_id} {state}: {status}", file=sys.stderr)
            return 1
        time.sleep(1)
    print("timed out waiting for the job", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
