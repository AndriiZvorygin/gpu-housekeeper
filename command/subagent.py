#!/usr/bin/env python3
"""Delegate one bounded task to a Housekeeper-managed model.

This is the Housekeeper-native alternative to DSH subagents: instead of
asking DSH to spawn a child agent on an allowlisted model, submit one
chat request to the Housekeeper's OpenAI-compatible endpoint and let
Housekeeper pick the host and model (the `llm` pool is idle-first).

Usage:
    python3 command/subagent.py "Summarize the README in three bullets."
    python3 command/subagent.py --model qwen4 --effort high "Refactor plan?"
    python3 command/subagent.py --task-file brief.md --json

Environment: GPU_HOUSEKEEPER_URL (default http://localhost:18886),
GPU_HOUSEKEEPER_API_KEY (optional /v1 bearer token).

Exit status is 0 on a completed assistant reply, nonzero otherwise.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

MODELS = ("llm", "qwen4", "glimmer")
EFFORTS = ("low", "high", "xhigh")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Delegate one bounded task through the GPU Housekeeper."
    )
    parser.add_argument("task", nargs="*", help="Task prompt (or use --task-file).")
    parser.add_argument("--task-file", help="Read the task prompt from a file.")
    parser.add_argument(
        "--model", default="llm", choices=MODELS,
        help="Housekeeper model alias; llm is the capability-aware pool (default).",
    )
    parser.add_argument(
        "--effort", default="low", choices=EFFORTS,
        help="Reasoning effort. The llm pool promotes high to xhigh.",
    )
    parser.add_argument("--system", help="Optional system message.")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="Seconds to wait for the reply (default 600).")
    parser.add_argument("--json", action="store_true",
                        help="Print the full /v1 response instead of just the reply.")
    args = parser.parse_args()

    if args.task_file:
        with open(args.task_file, encoding="utf-8") as handle:
            prompt = handle.read().strip()
    else:
        prompt = " ".join(args.task).strip()
    if not prompt:
        parser.error("a task prompt is required (positional or --task-file)")

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})

    base_url = os.environ.get("GPU_HOUSEKEEPER_URL", "http://localhost:18886").rstrip("/")
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.effort,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("GPU_HOUSEKEEPER_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            body = json.load(response)
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:500]
        print(f"housekeeper subagent failed: HTTP {err.code}: {detail}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        print(f"housekeeper subagent failed: {err}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(body, indent=2))
        return 0
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        print(f"housekeeper subagent: unexpected response shape: {json.dumps(body)[:500]}",
              file=sys.stderr)
        return 1
    if not isinstance(content, str) or not content.strip():
        print("housekeeper subagent: empty assistant reply", file=sys.stderr)
        return 1
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
