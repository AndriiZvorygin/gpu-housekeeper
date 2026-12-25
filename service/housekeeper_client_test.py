"""Tests for command/housekeeper.py (stdlib operator client)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "command"))

import housekeeper  # noqa: E402


class FakeIO:
    def __init__(self, env_file, snapshot, queue):
        self.file = env_file
        self.host = "mriczo"
        self.snapshot = snapshot
        self.queue = queue
        self.effects = []

    def blocked(self, model, runtime_name="strata"):
        return True

    def restart(self):
        self.effects.append("restart")
        text = self.file.read_text(encoding="utf-8")
        for key, snapshot_key in (
            ("GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS", "strataDisabledModels"),
            ("GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS", "llamaCppDisabledModels"),
        ):
            value = next((line[len(key) + 1:] for line in text.splitlines() if line.startswith(f"{key}=")), "")
            self.snapshot[snapshot_key] = [item.strip() for item in value.split(",") if item.strip()]

    def request(self, path, body=None):
        if path == "/snapshot":
            return self.snapshot
        if path == "/health":
            return {"status": "ok", "ready": True}
        if path == "/queue":
            return self.queue
        if path == "/v1/models":
            return {"data": [{"id": "org/beta"}]}
        self.effects.append([path, body])
        if path == "/discharge":
            runtime = next(row for row in self.snapshot["runtimes"] if row.get("model") == body["profileName"])
            runtime["loaded"] = False
            return {"runtimeName": runtime["runtimeName"], "success": True, "discharged": True}
        if path == "/v1/chat/completions":
            next(row for row in self.snapshot["runtimes"] if row.get("runtimeName") == "llama.cpp")["loaded"] = True
            return {"choices": [{"message": {"content": "OK"}}]}
        raise AssertionError(path)


class HousekeeperClientTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.file = Path(self.dir.name) / ".env"
        self.file.write_text(
            "OTHER=value\nGPU_HOUSEKEEPER_STRATA_DISABLED_MODELS=older\nGPU_HOUSEKEEPER_STRATA_KEEP_WARM=true\n",
            encoding="utf-8")
        self.strata = {"runtimeName": "strata", "model": "alpha", "loaded": True, "status": "running"}
        self.llama = {"runtimeName": "llama.cpp", "model": "org/beta", "loaded": False, "status": "running"}
        self.snapshot = {
            "hostId": "mriczo", "executionSlotBusy": False,
            "runtimes": [self.strata, self.llama],
            "profiles": [{"profileName": "alpha", "runtimeName": "strata"}],
            "strataDisabledModels": ["older"], "llamaCppDisabledModels": [],
        }
        self.queue = {"localRunningCount": 0, "localQueuedCount": 0, "dispatchPaused": False,
                      "acceptingJobs": True, "jobs": []}
        self.io = FakeIO(self.file, self.snapshot, self.queue)

    def tearDown(self):
        self.dir.cleanup()

    def test_disable_discharges_only_matching_profile_and_verifies(self):
        housekeeper.admin(["model", "disable", "alpha"], self.io)
        self.assertEqual(self.io.effects, [["/discharge", {"profileName": "alpha"}], "restart"])
        self.assertEqual(
            self.file.read_text(encoding="utf-8"),
            "OTHER=value\nGPU_HOUSEKEEPER_STRATA_DISABLED_MODELS=older,alpha\nGPU_HOUSEKEEPER_STRATA_KEEP_WARM=false\n")

    def test_disable_llama_cpp_exclusion_and_keep_warm_off(self):
        housekeeper.admin(["model", "disable", "org/beta"], self.io)
        self.assertEqual(self.io.effects, ["restart"])
        self.assertIn("GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS=org/beta\n", self.file.read_text(encoding="utf-8"))
        self.assertIn("GPU_HOUSEKEEPER_LLAMACPP_KEEP_WARM=false\n", self.file.read_text(encoding="utf-8"))

    def test_verify_accepts_disabled_unloaded_llama_cpp(self):
        self.llama["loaded"] = False
        self.snapshot["llamaCppDisabledModels"] = ["org/beta"]
        self.io.blocked = lambda model, runtime_name="strata": True
        self.assertEqual(housekeeper.admin(["model", "verify", "org/beta"], self.io), 0)

    def test_load_submits_bounded_request_and_verifies(self):
        housekeeper.admin(["model", "load", "org/beta"], self.io)
        self.assertTrue(self.llama["loaded"])
        self.assertEqual(self.io.effects[0][0], "/v1/chat/completions")
        self.assertEqual(self.io.effects[0][1]["max_tokens"], 1)

    def test_refused_discharge_does_not_rewrite_or_restart(self):
        original_request = self.io.request
        def refused(path, body=None):
            if path == "/discharge":
                return {"success": False, "discharged": False, "runtimeName": "strata"}
            return original_request(path, body)
        self.io.request = refused
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.admin(["model", "disable", "alpha"], self.io)
        self.assertNotIn("restart", self.io.effects)
        self.assertNotIn("alpha", self.file.read_text(encoding="utf-8").splitlines()[1])

    def test_restart_and_deploy_delegate_to_script(self):
        for command in ("restart", "deploy"):
            self.io.effects.clear()
            housekeeper.admin([command], self.io)
            self.assertEqual(self.io.effects, ["restart"])

    def test_active_queue_fails_closed(self):
        self.queue["localRunningCount"] = 1
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.admin(["restart"], self.io)
        self.assertEqual(self.io.effects, [])

    def test_unknown_model_and_bad_usage_fail_closed(self):
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.admin(["model", "disable", "nope"], self.io)
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.admin(["model", "bogus", "alpha"], self.io)
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.admin(["model", "disable"], self.io)


class BlockConfigTests(unittest.TestCase):
    def test_appends_new_key_and_deduplicates(self):
        out = housekeeper.block_config("A=1\n", "beta", "llama.cpp")
        self.assertIn("GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS=beta\n", out)
        self.assertIn("GPU_HOUSEKEEPER_LLAMACPP_KEEP_WARM=false\n", out)
        out2 = housekeeper.block_config(out, "beta", "llama.cpp")
        self.assertEqual(out2.count("beta"), 1)

    def test_ambiguous_or_unsupported_syntax_rejected(self):
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.block_config("GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS=a\nGPU_HOUSEKEEPER_STRATA_DISABLED_MODELS=b\n",
                                     "x", "strata")
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.block_config("export GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS=a\n", "x", "strata")
        with self.assertRaises(housekeeper.HousekeeperError):
            housekeeper.block_config("GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS=a;rm\n", "x", "strata")


if __name__ == "__main__":
    unittest.main()
