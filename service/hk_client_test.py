import importlib.util
import io
import json
import os
import unittest
import urllib.error
from unittest import mock

import hk_client
from hk_client import HousekeeperClient, HousekeeperError


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def _load_example_module():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "submit_job.py")
    spec = importlib.util.spec_from_file_location("submit_job_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.client = HousekeeperClient("http://hk:18886/", api_key="secret")

    def test_submit_returns_remote_job_id_and_sends_bearer(self):
        captured = {}

        def fake_open(request, timeout=None):
            captured["url"] = request.full_url
            captured["auth"] = request.get_header("Authorization")
            return _FakeResponse({"accepted": True, "remoteJobId": "job-abc"})

        with mock.patch.object(hk_client.urllib.request, "urlopen", side_effect=fake_open):
            result = self.client.submit({"handleId": "h1", "runtimeName": "llm", "profileName": "llm",
                                         "jobSpec": {"kind": "llm-chat", "payload": {}}})
        self.assertEqual(result["remoteJobId"], "job-abc")
        self.assertEqual(captured["url"], "http://hk:18886/submit")
        self.assertEqual(captured["auth"], "Bearer secret")

    def test_submit_rejection_raises(self):
        with mock.patch.object(hk_client.urllib.request, "urlopen",
                               return_value=_FakeResponse({"accepted": False, "error": "bad kind"})):
            with self.assertRaises(HousekeeperError):
                self.client.submit({"handleId": "h1"})

    def test_http_error_raises_with_detail(self):
        def fake_open(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, io.BytesIO(b'{"error": "job not found"}'))

        with mock.patch.object(hk_client.urllib.request, "urlopen", side_effect=fake_open):
            with self.assertRaises(HousekeeperError):
                self.client.job_status("job-missing")

    def test_wait_polls_until_terminal(self):
        responses = iter([
            _FakeResponse({"status": "queued"}),
            _FakeResponse({"status": "running"}),
            _FakeResponse({"status": "success", "result": {"ok": True}}),
        ])
        with mock.patch.object(hk_client.urllib.request, "urlopen",
                               side_effect=lambda request, timeout=None: next(responses)):
            status = self.client.wait("job-abc", deadline_s=10, poll_interval_s=0)
        self.assertEqual(status["status"], "success")

    def test_chat_extracts_content(self):
        payload = {"choices": [{"message": {"content": "hello"}}]}
        with mock.patch.object(hk_client.urllib.request, "urlopen", return_value=_FakeResponse(payload)):
            self.assertEqual(self.client.chat("llm", [{"role": "user", "content": "hi"}]), "hello")


class ExampleAndSchemaTest(unittest.TestCase):
    def test_submit_job_polls_by_remote_job_id(self):
        module = _load_example_module()
        self.assertEqual(module.job_url("http://hk:18886/", "job-xyz"),
                         "http://hk:18886/job/job-xyz/wait?timeoutMs=20000")
        self.assertEqual(module.job_url("http://hk:18886", "job-xyz", wait=False),
                         "http://hk:18886/job/job-xyz")

    def test_submit_schema_covers_documented_kinds(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "submit.schema.json")
        with open(path, encoding="utf-8") as handle:
            schema = json.load(handle)
        self.assertIn("handleId", schema["required"])
        self.assertIn("runtimeName", schema["required"])
        job_spec = schema["properties"]["jobSpec"]["anyOf"][0]
        kinds = set(job_spec["properties"]["kind"]["enum"])
        for expected in ("llm-chat", "ollama-chat", "ollama-ensure-model", "llama.cpp-chat",
                         "glimmer-chat", "comfyui-draw", "comfyui-say", "comfyui-hear",
                         "katago-analyze", "huggingface-generate", "pyac-pack-execute"):
            self.assertIn(expected, kinds)


if __name__ == "__main__":
    unittest.main()
