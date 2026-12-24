#!/usr/bin/env python3
"""Housekeeper operator client (stdlib only).

Usage:
    python3 command/hk.py status [--url http://127.0.0.1:18886] [--json]
    python3 command/hk.py submit job.json [--wait]
    python3 command/hk.py models
    python3 command/hk.py chat [model] "prompt"

The URL defaults to $GPU_HOUSEKEEPER_URL or http://127.0.0.1:18886;
the /v1 bearer token comes from $GPU_HOUSEKEEPER_API_KEY.
For disabling a model, edit the *_DISABLED_MODELS variable in .env
and redeploy with command/begin.sh (see .env.example); there is no
hot-disable endpoint by design.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "service"))

from hk_client import HousekeeperClient, HousekeeperError  # noqa: E402


def build_client(args):
    url = getattr(args, "url", None) or os.environ.get("GPU_HOUSEKEEPER_URL", "http://127.0.0.1:18886")
    return HousekeeperClient(url, api_key=os.environ.get("GPU_HOUSEKEEPER_API_KEY", ""))


def cmd_status(client, args):
    health = client.health()
    queue = client.queue()
    snapshot = client.snapshot()
    if args.json:
        print(json.dumps({"health": health, "queue": queue, "snapshot": snapshot}, indent=2))
        return 0
    print(f"health: {health.get('status')} ready={health.get('ready')} accepting={health.get('acceptingJobs')}")
    print(f"queue: queued={queue.get('localQueuedCount')} running={queue.get('localRunningCount')} "
          f"dispatchPaused={queue.get('dispatchPaused')}")
    for runtime in snapshot.get("runtimes") or []:
        print(f"  {runtime.get('runtimeName')}: {runtime.get('status')} loaded={runtime.get('loaded')} "
              f"model={runtime.get('model') or ''}")
    return 0


def cmd_submit(client, args):
    with open(args.file, encoding="utf-8") as handle:
        envelope = json.load(handle)
    accepted = client.submit(envelope)
    if not args.wait:
        print(json.dumps(accepted, indent=2))
        return 0
    status = client.wait(accepted["remoteJobId"])
    print(json.dumps(status, indent=2))
    return 0 if status.get("status") == "success" else 1


def cmd_models(client, args):
    data = client.models()
    for row in data.get("data") or []:
        print(row.get("id"))
    return 0


def cmd_chat(client, args):
    model = args.model or "llm"
    print(client.chat(model, [{"role": "user", "content": args.prompt}]))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Housekeeper operator client (stdlib only).")
    parser.add_argument("--url", help="Housekeeper base URL (default $GPU_HOUSEKEEPER_URL or http://127.0.0.1:18886).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Health, queue, and runtimes for one Housekeeper.")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_submit = sub.add_parser("submit", help="Submit a job envelope from a JSON file.")
    p_submit.add_argument("file")
    p_submit.add_argument("--wait", action="store_true", help="Wait for a terminal status.")
    p_submit.set_defaults(func=cmd_submit)

    p_models = sub.add_parser("models", help="List advertised /v1 models.")
    p_models.set_defaults(func=cmd_models)

    p_chat = sub.add_parser("chat", help="One chat completion through /v1.")
    p_chat.add_argument("prompt")
    p_chat.add_argument("--model", default="llm")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    try:
        return args.func(build_client(args), args)
    except (HousekeeperError, OSError, ValueError) as err:
        print(f"hk: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
