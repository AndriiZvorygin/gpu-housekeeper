"""Tests for command/fleet_status.py (stdlib fleet status client)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "command"))

import fleet_status  # noqa: E402


HEALTH = {"status": "ok", "ready": True, "acceptingJobs": True, "dispatchPaused": False,
          "startup": {"phase": "idle", "state": "ready"}}
QUEUE = {
    "localQueuedCount": 1, "localRunningCount": 0, "dispatchPaused": False,
    "jobs": [
        {"remoteJobId": "job-1", "status": "queued", "runtimeName": "llama.cpp",
         "model": "alpha", "executionHostId": "mriczo", "source": {"hostId": "swac"},
         "sessionTag": "s1", "poolFamily": "llm", "submittedAt": "2026-12-26T12:00:00Z"},
        {"remoteJobId": "job-2", "status": "running", "runtimeName": "commandcode",
         "executionHostId": "mriczo"},
    ],
    "recentOffloads": [
        {"jobId": "job-2", "model": "gpt-5", "status": "running", "seconds": 12.5,
         "startedAt": "2026-12-26T12:00:05Z"},
    ],
}
SNAPSHOT = {
    "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 8192,
                 "vramFreeMb": 4096, "gpuUtilization": 42.0, "utilizationProxy": "gpu"}],
    "executionSlots": [{"deviceId": "gpu0", "busy": False, "jobs": []}],
    "runtimes": [
        {"runtimeName": "llama.cpp", "status": "running", "loaded": True, "model": "alpha",
         "gpuObserved": True, "stage": "idle", "slotCount": 2, "cacheRamMb": 1024,
         "cacheRamKnown": True, "snapshotCache": True,
         "snapshotSummary": {"lastAction": "saved", "count": 3, "mostRecentTag": "3"}},
    ],
    "tokenUsage24h": {
        "windowHours": 24, "jobCount": 5, "promptTokens": 1000, "cachedPromptTokens": 400,
        "cachedPromptShare": 0.4, "outputTokens": 500, "totalTokens": 1500,
        "byRuntime": [{"runtimeName": "llama.cpp", "jobCount": 5, "promptTokens": 1000,
                       "cachedPromptTokens": 400, "outputTokens": 500, "totalTokens": 1500}],
        "byModel": [{"runtimeName": "llama.cpp", "modelName": "alpha", "jobCount": 5,
                     "promptTokens": 1000, "cachedPromptTokens": 400, "outputTokens": 500,
                     "totalTokens": 1500}],
    },
}


class NormalizeTests(unittest.TestCase):
    def test_normalize_queue_filters_foreign_jobs_and_marks_offload(self):
        queue = fleet_status.normalize_queue(QUEUE, "mriczo", SNAPSHOT["runtimes"])
        self.assertEqual(len(queue["jobs"]), 2)
        self.assertTrue(queue["jobs"][0]["offload"] is False)
        self.assertTrue(queue["jobs"][1]["offload"])
        self.assertEqual(queue["jobs"][0]["sourceHostId"], "swac")
        self.assertEqual(queue["recentOffloads"][0]["jobId"], "job-2")

    def test_normalize_queue_rejects_non_array_jobs(self):
        with self.assertRaises(RuntimeError):
            fleet_status.normalize_queue({"jobs": "nope"}, "mriczo", [])

    def test_normalize_snapshot_extracts_usage_and_detail(self):
        snapshot = fleet_status.normalize_snapshot(SNAPSHOT)
        runtime = snapshot["runtimes"][0]
        self.assertEqual(runtime["model"], "alpha")
        self.assertEqual(runtime["snapshotSummary"]["count"], 3)
        usage = snapshot["tokenUsage24h"]
        self.assertEqual(usage["byModel"][0]["modelName"], "alpha")

    def test_normalize_usage_requires_core_fields(self):
        self.assertIsNone(fleet_status.normalize_token_usage_24h({"windowHours": 24}))
        self.assertIsNone(fleet_status.normalize_token_usage_24h(
            {"windowHours": 24, "jobCount": 1, "outputTokens": 1, "totalTokens": 2,
             "cachedPromptShare": 0.5}))  # promptTokens missing


class RenderTests(unittest.TestCase):
    def _host(self, host_id="mriczo", label="mriczo"):
        return {"id": host_id, "label": label,
                "health": fleet_status.normalize_health(HEALTH),
                "queue": fleet_status.normalize_queue(QUEUE, host_id, SNAPSHOT["runtimes"]),
                "snapshot": fleet_status.normalize_snapshot(SNAPSHOT), "errors": {}}

    def test_render_contains_totals_usage_and_host_section(self):
        result = {"checkedAt": "2026-12-26T12:00:00+00:00", "hosts": [self._host()]}
        text = fleet_status.render_status(result, ["mriczo", "swac"])
        self.assertIn("Routing precedence · mriczo → swac", text)
        self.assertIn("Fleet totals · queued: 1 · running: 0", text)
        self.assertIn("Fleet usage 24h: 5 jobs · 1,500 tokens · input 600 · output 500 · cached 400 (40.0%)", text)
        self.assertIn("mriczo (mriczo) · QUEUE BUSY", text)
        self.assertIn("Runtime: llama.cpp · running · loaded · model alpha", text)
        self.assertIn("Recent offload: job-2 → gpt-5 · running · 12.5s", text)

    def test_fleet_usage_aggregates_across_hosts(self):
        second = self._host("swac", "SWAC")
        second["snapshot"]["tokenUsage24h"]["jobCount"] = 2
        second["snapshot"]["tokenUsage24h"]["totalTokens"] = 300
        second["snapshot"]["tokenUsage24h"]["promptTokens"] = 200
        second["snapshot"]["tokenUsage24h"]["outputTokens"] = 100
        second["snapshot"]["tokenUsage24h"]["cachedPromptTokens"] = 50
        second["snapshot"]["tokenUsage24h"]["byRuntime"] = [
            {"runtimeName": "ollama", "jobCount": 2, "promptTokens": 200,
             "cachedPromptTokens": 50, "outputTokens": 100, "totalTokens": 300}]
        second["snapshot"]["tokenUsage24h"]["byModel"] = []
        result = {"hosts": [self._host(), second]}
        lines = fleet_status.fleet_usage_lines(result["hosts"])
        self.assertIn("Fleet usage 24h: 7 jobs · 1,800 tokens · input 750 · output 600 · cached 450 (37.5%)", lines[0])
        self.assertEqual(len(lines), 4)  # summary + 2 runtime rows + 1 model row

    def test_error_host_renders_partial_and_reports_error(self):
        host = self._host()
        host["errors"] = {"snapshot": "timed out"}
        host["snapshot"] = None
        text = fleet_status.render_status({"hosts": [host]})
        self.assertIn("PARTIAL", text)
        self.assertIn("Snapshot: unavailable (timed out)", text)

    def test_totals_count_unavailable_hosts(self):
        host = self._host()
        host["queue"] = None
        host["errors"] = {"queue": "HTTP 500"}
        line = fleet_status.fleet_totals_line([host])
        self.assertEqual(line, "Fleet totals · queued: 0 · running: 0 · 1 host unavailable")

    def test_queued_age_uses_first_submission_across_forwarding_hops(self):
        now = fleet_status.datetime.fromisoformat("2026-12-26T12:01:30+00:00")
        job = {
            "status": "queued",
            "submittedAt": "2026-12-26T12:00:30Z",
            "firstSubmittedAt": "2026-12-26T12:00:00Z",
            "startedAt": "",
        }
        self.assertEqual(fleet_status.job_age_suffix(job, now), " 1m30s")
        payload = dict(QUEUE)
        payload["jobs"] = [{**QUEUE["jobs"][0], **job}]
        queue = fleet_status.normalize_queue(payload, "mriczo", SNAPSHOT["runtimes"])
        self.assertEqual(queue["jobs"][0]["firstSubmittedAt"], "2026-12-26T12:00:00Z")


class LoadHostsTests(unittest.TestCase):
    def test_flags_take_precedence(self):
        hosts, precedence = fleet_status.load_hosts(None, ["swac=http://swac:18886/"])
        self.assertEqual(hosts, [{"id": "swac", "label": "swac", "baseUrl": "http://swac:18886"}])
        self.assertIsNone(precedence)

    def test_list_config_with_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hosts.json"
            path.write_text(json.dumps({
                "hosts": [{"id": "mriczo", "label": "mriczo", "baseUrl": "http://mriczo:18886"},
                          {"id": "swac", "label": "SWAC", "baseUrl": "http://swac:18886"}],
                "precedence": ["mriczo", "SWAC"],
            }))
            hosts, precedence = fleet_status.load_hosts(str(path), [])
            self.assertEqual([host["id"] for host in hosts], ["mriczo", "swac"])
            self.assertEqual(hosts[1]["label"], "SWAC")
            self.assertEqual(precedence, ["mriczo", "SWAC"])

    def test_mapping_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hosts.json"
            path.write_text(json.dumps({"hosts": {"swac": "http://swac:18886"}}))
            hosts, _ = fleet_status.load_hosts(str(path), [])
            self.assertEqual(hosts, [{"id": "swac", "label": "swac", "baseUrl": "http://swac:18886"}])

    def test_missing_config_falls_back_to_local(self):
        original_user_path = fleet_status.USER_CONFIG_PATH
        original_repo_path = fleet_status.REPO_DEFAULT_CONFIG
        try:
            with tempfile.TemporaryDirectory() as directory:
                missing = Path(directory) / "hosts.json"
                fleet_status.USER_CONFIG_PATH = missing
                fleet_status.REPO_DEFAULT_CONFIG = missing
                hosts, precedence = fleet_status.load_hosts(
                    "/nonexistent/hosts.json", [], discover=lambda url: None)
        finally:
            fleet_status.USER_CONFIG_PATH = original_user_path
            fleet_status.REPO_DEFAULT_CONFIG = original_repo_path
        self.assertEqual(len(hosts), 1)
        self.assertIsNone(precedence)

    def test_repo_default_config_is_used_when_discovery_fails(self):
        original_user_path = fleet_status.USER_CONFIG_PATH
        original_repo_path = fleet_status.REPO_DEFAULT_CONFIG
        try:
            with tempfile.TemporaryDirectory() as directory:
                missing = Path(directory) / "hosts.json"
                fleet_status.USER_CONFIG_PATH = missing
                fleet_status.REPO_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "command" / "hosts.json"
                hosts, precedence = fleet_status.load_hosts(None, [], discover=lambda url: None)
        finally:
            fleet_status.USER_CONFIG_PATH = original_user_path
            fleet_status.REPO_DEFAULT_CONFIG = original_repo_path
        self.assertEqual([host["id"] for host in hosts], ["mriczo", "swac", "macstudio"])
        self.assertEqual(precedence, ["mriczo", "SWAC", "Mac Studio"])

    def test_discovery_wins_over_repo_default(self):
        original_user_path = fleet_status.USER_CONFIG_PATH
        try:
            with tempfile.TemporaryDirectory() as directory:
                missing = Path(directory) / "hosts.json"
                fleet_status.USER_CONFIG_PATH = missing
                hosts, _ = fleet_status.load_hosts(
                    None, [], discover=lambda url: [{"id": "found", "label": "found", "baseUrl": "http://found"}])
        finally:
            fleet_status.USER_CONFIG_PATH = original_user_path
        self.assertEqual([host["id"] for host in hosts], ["found"])


class DiscoverTests(unittest.TestCase):
    def _snapshot(self, peers):
        return {"devices": [], "executionSlots": [], "runtimes": [],
                "federation": {"enabled": True, "peers": peers}}

    def test_discover_returns_seed_plus_peers(self):
        hosts = fleet_status.discover_hosts(
            "http://seed:18886", fetch_snapshot=lambda url: self._snapshot([
                {"hostId": "swac", "url": "http://swac:18886"},
                {"hostId": "macstudio", "url": "http://macstudio:18886"}]))
        self.assertEqual(len(hosts), 3)
        self.assertEqual(hosts[0]["baseUrl"], "http://seed:18886")
        self.assertEqual([host["id"] for host in hosts[1:]], ["swac", "macstudio"])

    def test_discover_deduplicates_self(self):
        hosts = fleet_status.discover_hosts(
            "http://mriczo:18886", fetch_snapshot=lambda url: self._snapshot([
                {"hostId": "mriczo", "url": "http://mriczo:18886"},
                {"hostId": "swac", "url": "http://swac:18886"}]))
        self.assertEqual(len(hosts), 2)

    def test_discover_returns_none_on_error_or_no_peers(self):
        def boom(url):
            raise RuntimeError("unreachable")
        self.assertIsNone(fleet_status.discover_hosts("http://seed:18886", fetch_snapshot=boom))
        self.assertIsNone(fleet_status.discover_hosts(
            "http://seed:18886", fetch_snapshot=lambda url: self._snapshot([])))

    def test_normalize_snapshot_keeps_peers(self):
        snapshot = fleet_status.normalize_snapshot(
            self._snapshot([{"hostId": "swac", "url": "http://swac:18886"}]))
        self.assertEqual(snapshot["peers"], [{"hostId": "swac", "url": "http://swac:18886"}])

    def test_user_config_overrides_repo_default(self):
        with tempfile.TemporaryDirectory() as directory:
            user_path = Path(directory) / "hosts.json"
            user_path.write_text(json.dumps({"hosts": [{"id": "only", "label": "only", "baseUrl": "http://only"}]}))
            original_user_path = fleet_status.USER_CONFIG_PATH
            original_repo_path = fleet_status.REPO_DEFAULT_CONFIG
            try:
                fleet_status.USER_CONFIG_PATH = user_path
                hosts, _ = fleet_status.load_hosts(None, [])
            finally:
                fleet_status.USER_CONFIG_PATH = original_user_path
                fleet_status.REPO_DEFAULT_CONFIG = original_repo_path
        self.assertEqual([host["id"] for host in hosts], ["only"])


if __name__ == "__main__":
    unittest.main()
