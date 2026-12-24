"""Stdlib-only client for the GPU Housekeeper HTTP API.

Used by command/hk.py and by tests. No third-party dependencies: the
same file runs on a bare host with Python 3.11+.
"""

import json
import time
import urllib.error
import urllib.request

TERMINAL_STATUSES = frozenset({"success", "fail", "cancelled"})


class HousekeeperError(RuntimeError):
    """A Housekeeper request failed or returned an unusable response."""


class HousekeeperClient:
    def __init__(self, base_url="http://127.0.0.1:18886", api_key="", timeout=30):
        self.base_url = str(base_url).rstrip("/")
        self.api_key = str(api_key or "")
        self.timeout = timeout

    def request_json(self, path, payload=None, timeout=None):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data,
            method="POST" if payload is not None else "GET",
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:300]
            raise HousekeeperError(f"{path}: HTTP {err.code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            raise HousekeeperError(f"{path}: {err}") from err

    def health(self):
        return self.request_json("/health")

    def snapshot(self):
        return self.request_json("/snapshot")

    def queue(self):
        return self.request_json("/queue")

    def models(self):
        return self.request_json("/v1/models")

    def submit(self, envelope):
        result = self.request_json("/submit", envelope)
        if not isinstance(result, dict) or result.get("accepted") is not True:
            raise HousekeeperError(f"/submit rejected: {result}")
        if not result.get("remoteJobId"):
            raise HousekeeperError(f"/submit accepted without remoteJobId: {result}")
        return result

    def job_status(self, remote_job_id):
        return self.request_json(f"/job/{remote_job_id}")

    def wait(self, remote_job_id, timeout_ms=20000, deadline_s=300.0, poll_interval_s=1.0):
        """Long-poll /job/<remoteJobId>/wait until a terminal status."""
        deadline = time.monotonic() + deadline_s
        while True:
            status = self.request_json(
                f"/job/{remote_job_id}/wait?timeoutMs={timeout_ms}", timeout=timeout_ms / 1000.0 + 10
            )
            if isinstance(status, dict) and str(status.get("status") or "").lower() in TERMINAL_STATUSES:
                return status
            if time.monotonic() >= deadline:
                raise HousekeeperError(f"timed out waiting for job {remote_job_id}")
            time.sleep(poll_interval_s)

    def submit_and_wait(self, envelope, deadline_s=300.0):
        accepted = self.submit(envelope)
        return self.wait(accepted["remoteJobId"], deadline_s=deadline_s)

    def chat(self, model, messages, max_tokens=4096, stream=False):
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        result = self.request_json("/v1/chat/completions", payload, timeout=max(60, self.timeout))
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as err:
            raise HousekeeperError(f"unexpected chat response shape: {json.dumps(result)[:300]}") from err
