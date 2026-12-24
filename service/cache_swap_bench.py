#!/usr/bin/env python3
"""Cache-swap benchmark for Glimmer session hot-swapping.

Runs a fixed cold/warm/restore sequence against a Housekeeper pinned
to one host via /submit (targetHostId) and measures time-to-first
token, total time, output hash and best-effort /slots cache state
after each run. The point is to measure whether RAM prompt caching
(--cache-ram) actually restores conversations cheaply, per
documentation/agent/glimmer-session-visibility.md section 7.
Prompts are synthetic filler; the report stores token counts and
output hashes only, never prompt or completion text.

The transport is injectable so orchestration can be unit-tested
offline. Live runs must go through the Housekeeper and must not be
pointed at production mriczo.
"""

import argparse
import hashlib
import json
import threading
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Protocol


class BenchTransport(Protocol):
    def submit(self, payload: Dict[str, Any]) -> Dict[str, Any]: ...
    def wait(self, job_id: str, after: int, timeout_ms: int) -> Optional[Dict[str, Any]]: ...
    def slots(self, url: str) -> Any: ...


def make_prefix(label: str, approx_tokens: int) -> str:
    """Deterministic filler prefix; ~4 characters per token."""
    sentence = (
        f"Session {label} reference note: the quick brown fox jumps "
        "over the lazy dog near the river bank. "
    )
    repeats = max(1, (approx_tokens * 4) // len(sentence))
    return sentence * repeats


def build_workload(prefix_tokens: int) -> List[Dict[str, Any]]:
    """Cold A, warm A, cold B, then A again to test cache restore."""
    prefix_a = make_prefix("A", prefix_tokens)
    prefix_b = make_prefix("B", prefix_tokens)
    return [
        {"session": "A", "kind": "cold", "messages": [
            {"role": "user", "content": prefix_a + "Summarize this note in one sentence."}]},
        {"session": "A", "kind": "warm", "messages": [
            {"role": "user", "content": prefix_a + "Summarize this note in one sentence."}]},
        {"session": "B", "kind": "cold", "messages": [
            {"role": "user", "content": prefix_b + "Summarize this note in one sentence."}]},
        {"session": "A", "kind": "restore", "messages": [
            {"role": "user", "content": prefix_a + "Summarize this note in one sentence."}]},
    ]


def chunk_content(chunk: Any) -> Optional[str]:
    """Visible delta from a published OpenAI chunk dict, if any.

    Glimmer streams reasoning into delta.reasoning_content; treat it as
    output for timing and hashing purposes.
    """
    if not isinstance(chunk, dict):
        return None
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    delta = choices[0].get("delta") or choices[0].get("message") or {}
    if not isinstance(delta, dict):
        return None
    for key in ("content", "reasoning_content"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
    return None


class SlotsSampler:
    """Poll /slots during a run; idle slots reset cache counters."""

    def __init__(self, transport: BenchTransport, slots_url: Optional[str]) -> None:
        self.transport = transport
        self.slots_url = slots_url
        self.peak_cached = 0
        self.peak_processed = 0
        self._stop = False
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "SlotsSampler":
        if self.slots_url:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop = True
        if self._thread:
            self._thread.join(timeout=2)

    def _poll(self) -> None:
        while not self._stop:
            try:
                slots = self.transport.slots(self.slots_url or "")
                if isinstance(slots, list) and slots and isinstance(slots[0], dict) \
                        and slots[0].get("is_processing"):
                    self.peak_cached = max(self.peak_cached, int(slots[0].get("n_prompt_tokens_cache") or 0))
                    self.peak_processed = max(self.peak_processed, int(slots[0].get("n_prompt_tokens_processed") or 0))
            except Exception:
                pass
            time.sleep(0.2)


def run_pinned(transport: BenchTransport, *, target_host: str,
               model: str, messages: List[Dict[str, Any]], max_tokens: int,
               slots_url: Optional[str] = None,
               session: Optional[str] = None,
               runtime_name: str = "glimmer",
               job_kind: str = "glimmer-chat") -> Dict[str, Any]:
    """One pinned Glimmer submission; TTFT from the first content chunk."""
    started = time.monotonic()
    payload: Dict[str, Any] = {
        "handleId": f"cache-swap-bench-{uuid.uuid4().hex[:12]}",
        "runtimeName": runtime_name,
        "profileName": "glimmer",
        "targetHostId": target_host,
        "priority": 100,
        **({"sessionAffinityKey": f"cache-swap-bench-{session}"} if session else {}),
        "jobSpec": {
            "kind": job_kind,
            "payload": {
                "model": model, "messages": messages,
                "temperature": 0, "max_tokens": max_tokens, "stream": True,
            },
        },
    }
    accepted = transport.submit(payload)
    if not accepted.get("accepted"):
        raise RuntimeError(f"submit rejected: {accepted.get('error') or 'unknown error'}")
    job_id = accepted["remoteJobId"]
    first_token_at: Optional[float] = None
    parts: List[str] = []
    cursor = 0
    with SlotsSampler(transport, slots_url) as sampler:
        while True:
            status = transport.wait(job_id, after=cursor, timeout_ms=25000)
            if status is None:
                raise RuntimeError(f"job {job_id} lost while waiting")
            for chunk in status.get("chunks") or []:
                content = chunk_content(chunk)
                if content is not None:
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    parts.append(content)
            cursor += len(status.get("chunks") or [])
            if normalize_status(status.get("status")) in {"success", "fail", "cancelled"}:
                break
    total = time.monotonic() - started
    # Client TTFT includes routing, transport and snapshot I/O even after
    # subtracting the server-reported queue time. It is not prefill time.
    ttft = first_token_at - started if first_token_at is not None else None
    timings = status.get("timings") or {}
    queue_ms = timings.get("queueWaitMs")
    runtime_ms = timings.get("runtimeMs")
    snapshot = status.get("snapshotRestore")
    output = "".join(parts)
    record: Dict[str, Any] = {
        "jobId": job_id,
        "executionHostId": status.get("executionHostId") or "",
        "status": normalize_status(status.get("status")),
        "ttftSeconds": round(ttft, 3) if ttft is not None else None,
        "queueWaitSeconds": queue_ms / 1000 if queue_ms is not None else None,
        "runtimeSeconds": runtime_ms / 1000 if runtime_ms is not None else None,
        "queueAdjustedTtftSeconds": round(ttft - queue_ms / 1000, 3)
        if ttft is not None and queue_ms is not None and ttft >= queue_ms / 1000 else None,
        "snapshotRestore": snapshot,
        "totalSeconds": round(total, 3),
        "outputTokens": len(output.split()),
        "outputSha256": hashlib.sha256(output.encode("utf-8")).hexdigest()[:16],
    }
    if slots_url:
        record["slotsPeak"] = {
            "cachedTokens": sampler.peak_cached,
            "processedTokens": sampler.peak_processed,
        }
    return record


def normalize_status(value: Any) -> str:
    return str(value or "").lower()


def sample_slots(transport: BenchTransport, slots_url: str) -> Optional[Dict[str, Any]]:
    """Best-effort /slots read; None when unavailable (never fatal)."""
    try:
        slots = transport.slots(slots_url)
    except Exception:
        return None
    if not isinstance(slots, list) or not slots or not isinstance(slots[0], dict):
        return None
    slot = slots[0]
    try:
        next_token = slot.get("next_token")
        decoded = int(next_token[0].get("n_decoded") or 0) if isinstance(next_token, list) and next_token and isinstance(next_token[0], dict) else 0
        return {
            "promptTokens": int(slot.get("n_prompt_tokens") or 0),
            "cachedTokens": int(slot.get("n_prompt_tokens_cache") or 0),
            "processedTokens": int(slot.get("n_prompt_tokens_processed") or 0),
            "decodedTokens": decoded,
        }
    except (TypeError, ValueError, OverflowError):
        return None


def run_benchmark(transport: BenchTransport, *, target_host: str,
                  model: str, slots_url: Optional[str] = None,
                  prefix_tokens: int = 20000, max_tokens: int = 64,
                  runtime_name: str = "glimmer",
                  job_kind: str = "glimmer-chat") -> Dict[str, Any]:
    """Run the cold/warm/restore sequence pinned to one host."""
    runs: List[Dict[str, Any]] = []
    run_id = uuid.uuid4().hex
    for step in build_workload(prefix_tokens):
        # Isolate both the Housekeeper snapshot key and the runtime prefix
        # cache from earlier benchmarks while keeping A identical within a run.
        step["messages"][0]["content"] = f"Run {run_id}. " + step["messages"][0]["content"]
        result = run_pinned(
            transport, target_host=target_host, model=model,
            messages=step["messages"], max_tokens=max_tokens,
            slots_url=slots_url, session=f"{run_id}-{step['session']}",
            runtime_name=runtime_name, job_kind=job_kind)
        record = {"session": step["session"], "kind": step["kind"], **result}
        if slots_url:
            record["slotsAfter"] = sample_slots(transport, slots_url)
        runs.append(record)

    first_cold = next((run for run in runs if run["kind"] == "cold"), None)
    warm = next((run for run in runs if run["kind"] == "warm"), None)
    restore = next((run for run in runs if run["kind"] == "restore"), None)
    return {
        "model": model,
        "targetHostId": target_host,
        "prefixTokensTarget": prefix_tokens,
        "runs": runs,
        "summary": {
            "coldTtftSeconds": first_cold.get("ttftSeconds") if first_cold else None,
            "warmTtftSeconds": warm.get("ttftSeconds") if warm else None,
            "restoreTtftSeconds": restore.get("ttftSeconds") if restore else None,
            "snapshotRestoreOutcome": (restore.get("snapshotRestore") or {}).get("outcome") if restore else None,
            "restoreMatchesWarm": bool(
                warm and restore and warm["status"] == restore["status"] == "success"
                and warm["ttftSeconds"] is not None and warm["outputSha256"] == restore["outputSha256"]),
            "allOnTargetHost": all(
                run.get("executionHostId") == target_host for run in runs),
        },
    }


class HttpBenchTransport:
    """Housekeeper HTTP transport for pinned submissions and /slots."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, payload: Dict[str, Any], timeout: int = 60) -> Dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=json.dumps(payload).encode("utf-8"),
            method="POST", headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def submit(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._post("/submit", payload)

    def wait(self, job_id: str, after: int, timeout_ms: int) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/job/{job_id}/wait?timeoutMs={timeout_ms}&after={after}"
        try:
            with urllib.request.urlopen(url, timeout=timeout_ms / 1000.0 + 10) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            return None

    def slots(self, url: str) -> Any:
        with urllib.request.urlopen(url, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True,
                        help="Housekeeper base URL, e.g. http://swac:18886")
    parser.add_argument("--target-host", required=True,
                        help="Host to pin every run to, e.g. swac")
    parser.add_argument("--model", default="glimmer")
    parser.add_argument("--runtime-name", default="glimmer",
                        help="Housekeeper runtime name, e.g. llama.cpp on Mac Studio")
    parser.add_argument("--job-kind", default="glimmer-chat",
                        help="Job kind, e.g. llama.cpp-chat on Mac Studio")
    parser.add_argument("--slots-url", default=None,
                        help="Optional runtime /slots base URL for cache sampling")
    parser.add_argument("--prefix-tokens", type=int, default=20000)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--out", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    report = run_benchmark(
        HttpBenchTransport(args.base_url),
        target_host=args.target_host, model=args.model,
        slots_url=args.slots_url, prefix_tokens=args.prefix_tokens,
        max_tokens=args.max_tokens,
        runtime_name=args.runtime_name, job_kind=args.job_kind,
    )
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
