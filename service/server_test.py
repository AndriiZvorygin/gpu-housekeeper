import importlib.util
import base64
import io
import json
import os
import pathlib
import shutil
import struct
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

# Keep service observations produced by tests out of the host's persistent state.
_TEST_PYA_DIR = tempfile.TemporaryDirectory(prefix="gpu-housekeeper-tests-")
os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = _TEST_PYA_DIR.name

SERVER_PATH = pathlib.Path(__file__).with_name("server.py")
spec = importlib.util.spec_from_file_location("gpu_housekeeper_server", SERVER_PATH)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
HELPER_PATH = pathlib.Path(__file__).with_name("strata_context_helper.py")
helper_spec = importlib.util.spec_from_file_location("strata_context_helper", HELPER_PATH)
strata_helper = importlib.util.module_from_spec(helper_spec)
helper_spec.loader.exec_module(strata_helper)


class HousekeeperServerConfigTests(unittest.TestCase):
  def test_macos_installer_copies_local_server_imports(self):
    installer = pathlib.Path(__file__).parents[1] / "command" / "install-macos.sh"
    source = installer.read_text()
    self.assertIn('install -m 644 "$SOURCE_STATE" "$INSTALL_DIR/state.py"', source)
    self.assertIn('install -m 644 "$SOURCE_KUBERNETES_RUNTIME" "$INSTALL_DIR/kubernetes_runtime.py"', source)
    self.assertIn('install -m 644 "$SOURCE_PYAC_WIRE" "$INSTALL_DIR/pyac_wire.py"', source)
    self.assertIn('install -m 644 "$ROOT_DIR/service/housekeeper_policy/"*.py "$INSTALL_DIR/housekeeper_policy/"', source)

  def test_macos_installer_propagates_llamacpp_model_id(self):
    installer = pathlib.Path(__file__).parents[1] / "command" / "install-macos.sh"
    source = installer.read_text()
    self.assertIn('LLAMACPP_MODEL_ID="${GPU_HOUSEKEEPER_LLAMACPP_MODEL_ID:-}"', source)
    self.assertIn('LLAMACPP_MODEL_ID="$LLAMACPP_MODEL_ID" \\', source)
    self.assertIn('"GPU_HOUSEKEEPER_LLAMACPP_MODEL_ID": os.environ["LLAMACPP_MODEL_ID"]', source)

  def test_docker_image_includes_policy_package(self):
    dockerfile = pathlib.Path(__file__).parents[1] / "Dockerfile"
    self.assertIn("COPY service/housekeeper_policy/ /service/housekeeper_policy/", dockerfile.read_text())
    self.assertIn("COPY service/state.py /service/state.py", dockerfile.read_text())

  def test_begin_fails_closed_without_host_env_on_redeploy(self):
    begin = (pathlib.Path(__file__).parents[1] / "command" / "begin.sh").read_text()
    # An existing Housekeeper must never be restarted with defaults only:
    # the gitignored env file carries the runtime registry.
    self.assertIn("refusing to restart gpu-housekeeper", begin)
    self.assertIn("docker inspect gpu-housekeeper", begin)
    self.assertIn("GPU_HOUSEKEEPER_RUNTIME_REGISTRY must be a JSON array", begin)
    # A missing default env file is restored from the out-of-repo backup.
    self.assertIn("restored $HOUSEKEEPER_ENV_FILE from $ENV_BACKUP_FILE", begin)
    self.assertIn("ENV_BACKUP_FILE", begin)

  def test_compose_defines_betelgeuse_glimmer_for_sm86_hosts(self):
    compose = (pathlib.Path(__file__).parents[1] / "service" / "compose.gpu.yaml").read_text()
    self.assertIn("  betelgeuse-glimmer:", compose)
    self.assertIn('image: nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04', compose)
    self.assertIn('entrypoint: ["/opt/betelgeuse/bin/bel-server"]', compose)
    self.assertIn('source: ${GPU_HOUSEKEEPER_BETELGEUSE_DIR:-/tmp}', compose)
    self.assertIn('source: ${GPU_HOUSEKEEPER_BETELGEUSE_MODEL_DIR:-/tmp}', compose)
    self.assertIn("--glimmer-mode", compose)
    begin = (pathlib.Path(__file__).parents[1] / "command" / "begin.sh").read_text()
    self.assertIn("betelgeuse-glimmer", begin)
    self.assertIn("GPU_HOUSEKEEPER_BETELGEUSE_DIR", begin)

  def test_compose_propagates_llamacpp_admission_context_length(self):
    compose = (pathlib.Path(__file__).parents[1] / "service" / "compose.gpu.yaml").read_text()
    self.assertIn(
      "GPU_HOUSEKEEPER_LLAMACPP_CONTEXT_LENGTH=${GPU_HOUSEKEEPER_LLAMACPP_CONTEXT_LENGTH:-}",
      compose
    )

  def test_compose_keeps_hot_prompt_cache_in_ram_not_ssd(self):
    service = pathlib.Path(__file__).parents[1] / "service"
    glimmer_compose = (service / "compose.gpu.yaml").read_text()
    self.assertIn("--cache-ram", glimmer_compose)
    self.assertNotIn("--cache-disk", glimmer_compose)
    self.assertNotIn("--cache-disk-max-size", glimmer_compose)
    self.assertNotIn("--cache-disk-min-tokens", glimmer_compose)
    self.assertIn("--no-cache-disk", glimmer_compose)
    # Betelgeuse keeps explicit slot snapshots for dormant/restart restore,
    # not hot prompt-cache paging.
    self.assertIn("--slot-save-path", glimmer_compose)
    swac_compose = (service / "compose.swac.yaml").read_text()
    self.assertIn("--no-cache-disk", swac_compose)

  def test_server_defaults_to_port_18886_and_allows_explicit_override(self):
    self.assertEqual(server.parse_server_args([]).port, 18886)
    self.assertEqual(server.parse_server_args(["--port", "8090"]).port, 8090)

  def test_housekeeper_serves_many_clients_beyond_the_fd_ceiling(self):
    # A stock container allows 1024 open files. Every stalled client or slow peer
    # holds a socket and a thread, so the ceiling must not be inherited from it.
    source = (pathlib.Path(__file__).parent / "server.py").read_text()
    self.assertIn("def raise_open_file_limit()", source)
    with patch.object(server.resource, "getrlimit", return_value=(1024, 524288)), \
         patch.object(server.resource, "setrlimit") as setrlimit:
      server.raise_open_file_limit()
    soft, _hard = setrlimit.call_args.args[1]
    self.assertGreaterEqual(soft, server.DEFAULT_OPEN_FILE_LIMIT)

  def test_open_file_limit_stays_within_the_hard_ceiling(self):
    with patch.object(server.resource, "getrlimit", return_value=(512, 2048)), \
         patch.object(server.resource, "setrlimit") as setrlimit:
      server.raise_open_file_limit()
    self.assertEqual(setrlimit.call_args.args[1], (2048, 2048))

  def test_request_threads_are_bounded_per_server(self):
    class StubServer:
      def __init__(self, *_args, **_kwargs):
        self.request_slots = None

      def server_bind(self):
        pass

      def server_activate(self):
        pass

      def server_close(self):
        pass

    with patch.object(server, "housekeeper_server_class", return_value=StubServer):
      bounded = server.create_housekeeper_server("127.0.0.1", 18886)
    self.assertIsNotNone(bounded.request_slots)
    self.assertEqual(bounded.request_slots._value, server.MAX_REQUEST_THREADS)

  def test_listener_enlarges_the_backlog_before_activation(self):
    # A backlog of the default 5 drops connections under a burst of probes, and a
    # dropped SYN becomes a silent retry stall that reads as a dead Housekeeper.
    seen = {}

    def fake_class(host):
      class FakeListener:
        def __init__(self, _address, _handler, bind_and_activate=True):
          seen[host] = {"queue": None, "bound": False, "activated": False}
          self.request_queue_size = 5

        def server_bind(self):
          seen[host]["queue"] = self.request_queue_size
          seen[host]["bound"] = True

        def server_activate(self):
          seen[host]["activated"] = True

        def server_close(self):
          pass

      return FakeListener

    with patch.object(server, "housekeeper_server_class", side_effect=fake_class):
      bounded = server.create_housekeeper_server("127.0.0.1", 18886)

    # The enlarged queue must be in place before the socket starts listening.
    self.assertEqual(seen["127.0.0.1"]["queue"], server.REQUEST_BACKLOG)
    self.assertTrue(seen["127.0.0.1"]["activated"])
    bounded.request_slots.release = lambda: None

  def test_peer_timeout_default_allows_snapshot_telemetry_to_finish(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEER_TIMEOUT_MS": ""}, clear=False):
      self.assertEqual(server.peer_timeout_ms(), 5000)

  def test_peer_health_monitor_defaults_to_low_frequency_probes(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEER_HEALTH_INTERVAL_SEC": ""}, clear=False):
      self.assertEqual(server.peer_health_interval_seconds(), 15)

  def test_peer_submit_retries_startup_with_the_original_idempotency_payload(self):
    payload = {"handleId": "forwarded-stable-handle", "runtimeName": "ollama"}
    with patch.object(server, "peer_submit_retry_seconds", return_value=1), \
         patch.object(server.time, "sleep"), \
         patch.object(server, "peer_request_json", side_effect=[
           server.PeerRequestError("peer starting", status_code=503, retryable=True),
           {"accepted": True, "remoteJobId": "job-peer"}
         ]) as peer_request:
      result = server.peer_submit_request_json("http://peer:18886", payload, timeout_ms=100)

    self.assertEqual(result["remoteJobId"], "job-peer")
    self.assertEqual(peer_request.call_count, 2)
    self.assertIs(peer_request.call_args_list[0].args[2], payload)
    self.assertIs(peer_request.call_args_list[1].args[2], payload)

  def test_forwarded_submit_retry_window_and_attempt_timeout_are_short_and_bounded(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_FORWARD_SUBMIT_RETRY_SECONDS": "",
      "GPU_HOUSEKEEPER_FORWARD_SUBMIT_TIMEOUT_MS": ""
    }, clear=False):
      self.assertEqual(server.peer_forward_submit_retry_seconds(), 30)
      self.assertEqual(server.peer_forward_submit_timeout_ms(), 10000)
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_FORWARD_SUBMIT_RETRY_SECONDS": "90",
      "GPU_HOUSEKEEPER_FORWARD_SUBMIT_TIMEOUT_MS": "90000"
    }, clear=False):
      self.assertEqual(server.peer_forward_submit_retry_seconds(), 60)
      self.assertEqual(server.peer_forward_submit_timeout_ms(), 30000)

  def test_peer_submit_confirms_acceptance_after_timeout(self):
    def fake_peer_request(base_url, pathname, payload=None, timeout_ms=1500):
      if pathname == "/submit":
        raise server.PeerRequestError("peer request timed out: timed out", retryable=True)
      if pathname.startswith("/job-by-handle/"):
        return {"remoteJobId": "job-peer-accepted", "executionHostId": "swac"}
      raise AssertionError(f"unexpected pathname {pathname}")
    with patch.object(server, "peer_request_json", side_effect=fake_peer_request):
      result = server.peer_submit_request_json(
        "http://swac:18886", {"handleId": "confirm-me"}, timeout_ms=10, retry_seconds=1)
    self.assertEqual(result["remoteJobId"], "job-peer-accepted")
    self.assertTrue(result["accepted"])

  def test_peer_submit_raises_after_confirmation_misses(self):
    def fake_peer_request(base_url, pathname, payload=None, timeout_ms=1500):
      if pathname == "/submit":
        raise server.PeerRequestError("peer request timed out: timed out", retryable=True)
      raise server.PeerRequestError("peer request failed 404: not accepted", status_code=404)
    with patch.object(server, "peer_request_json", side_effect=fake_peer_request):
      with self.assertRaises(server.PeerRequestError) as raised:
        server.peer_submit_request_json(
          "http://swac:18886", {"handleId": "never-accepted"}, timeout_ms=10, retry_seconds=1)
    self.assertIn("timed out", str(raised.exception))

  def test_job_by_handle_returns_accepted_record(self):
    server._JOBS["job-abc"] = {
      "remoteJobId": "job-abc", "handleId": "h-1", "forwarded": True,
      "executionHostId": "swac", "route": {"selectionPolicy": "peer"}, "source": {"hostId": "mriczo"},
    }
    self.assertEqual(server.job_by_handle("h-1")["remoteJobId"], "job-abc")
    self.assertIsNone(server.job_by_handle("missing"))

  def test_ipv4_and_ipv6_housekeeper_listeners_bind_same_port(self):
    ipv4 = server.create_housekeeper_server("0.0.0.0", 0)
    ipv6 = None
    try:
      port = ipv4.server_address[1]
      ipv6 = server.create_housekeeper_server("::", port)
      for family, address in ((server.socket.AF_INET, "127.0.0.1"), (server.socket.AF_INET6, "::1")):
        probe = server.socket.socket(family, server.socket.SOCK_STREAM)
        try:
          probe.settimeout(1)
          probe.connect((address, port))
        finally:
          probe.close()
    finally:
      ipv4.server_close()
      if ipv6 is not None:
        ipv6.server_close()

  def test_listener_reports_retryable_startup_until_queue_restore_finishes(self):
    previous = server.startup_status()
    server.set_startup_status("restoring", restored_jobs=0)
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{listener.server_address[1]}"
    try:
      with self.assertRaises(HTTPError) as health_error:
        urlopen(f"{root}/health", timeout=2)
      self.assertEqual(health_error.exception.code, 503)
      self.assertEqual(health_error.exception.headers.get("Retry-After"), "2")
      self.assertFalse(json.loads(health_error.exception.read())[
        "ready"
      ])

      request = Request(
        f"{root}/submit",
        data=b'{"handleId":"same-handle"}',
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_STARTUP_WAIT_SEC": "0.1"}), \
           patch.object(server, "submit_job") as submit_job:
        with self.assertRaises(HTTPError) as submit_error:
          urlopen(request, timeout=2)
      self.assertEqual(submit_error.exception.code, 503)
      self.assertEqual(submit_error.exception.headers.get("Retry-After"), "2")
      self.assertEqual(json.loads(submit_error.exception.read())["code"], "housekeeper_starting")
      submit_job.assert_not_called()
    finally:
      listener.shutdown()
      listener.server_close()
      thread.join(timeout=2)
      server.set_startup_status(
        previous["state"],
        restored_jobs=previous["restoredJobs"],
        error=previous["error"]
      )

  def test_model_size_estimate_rounds_up_to_a_whole_mib(self):
    request = server.job_resource_request({
      "jobSpec": {"resourceRequest": {
        "vramRequiredMb": 6000,
        "modelSizeEstimateMb": 4167.2
      }}
    })
    self.assertEqual(request["modelSizeEstimateMb"], 4168)

  def test_ollama_stream_preserves_text_tools_thinking_and_final_metrics(self):
    events = [
      {"message": {"role": "assistant", "thinking": "plan"}, "done": False},
      {"message": {"content": "a", "tool_calls": [{"function": {"name": "lookup"}}]}, "done": False},
      {"message": {"content": " b"}, "done": True, "eval_count": 3, "eval_duration": 100000000}
    ]
    seen = []
    def lines():
      for i, event in enumerate(events):
        self.assertEqual(seen, events[:i])
        yield json.dumps(event).encode()
    result = server.read_ollama_stream(lines(), seen.append)
    self.assertEqual(seen, events)
    self.assertEqual(result["message"], {**events[1]["message"], "content": "a b", "role": "assistant", "thinking": "plan"})
    self.assertEqual(server.ollama_generation_metrics(result)["tokens_per_second"], 30)
    with self.assertRaisesRegex(RuntimeError, "incomplete"):
      server.read_ollama_stream([b'{"response":"partial","done":false}'], seen.append)
    generated = server.read_ollama_stream([b'{"response":"hello"}', b'{"response":"!","done":true}'], seen.append)
    self.assertEqual(generated["response"], "hello!")

  def test_default_ollama_context_is_32k_and_reaches_requests_without_override(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": "",
      "GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": ""
    }, clear=False):
      registry = server.load_runtime_registry()
    context_length = server.runtime_default_context_length(registry)
    payload = server.normalize_ollama_payload(
      {"payload": {"model": "qwen3.5:9b", "messages": []}},
      "qwen3.5:9b",
      context_length
    )
    self.assertEqual(context_length, 32768)
    self.assertEqual(payload["options"]["num_ctx"], 32768)


class HousekeeperOpenAIEndpointTests(unittest.TestCase):
  def setUp(self):
    self.previous_registry = server.state.RUNTIME_REGISTRY
    self.previous_host_id = server.state.HOST_ID
    server.state.RUNTIME_REGISTRY = {
      "llama.cpp": {
        "runtimeName": "llama.cpp",
        "runtimeUrl": "http://llamampere-qwen4:8082",
        "containerName": "llamampere-qwen4",
        "openaiModelId": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
        "minimumVramRequiredMb": 22500,
        "deviceId": "gpu0"
      }
    }
    server.state.HOST_ID = "mriczo"
    self.listener = server.create_housekeeper_server("127.0.0.1", 0)
    self.thread = threading.Thread(target=self.listener.serve_forever, daemon=True)
    self.thread.start()
    self.root = f"http://127.0.0.1:{self.listener.server_address[1]}"

  def tearDown(self):
    self.listener.shutdown()
    self.listener.server_close()
    self.thread.join(timeout=2)
    server.state.RUNTIME_REGISTRY = self.previous_registry
    server.state.HOST_ID = self.previous_host_id

  def test_models_and_chat_completion_use_the_managed_queue(self):
    completion = {
      "id": "chatcmpl-test",
      "object": "chat.completion",
      "model": "backend-name",
      "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}]
    }
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": ""}), \
         patch.object(server, "startup_status", return_value={"ready": True}), \
         patch.object(server, "submit_job", return_value={
           "accepted": True, "remoteJobId": "job-openai", "forwarded": False
         }) as submit_job, \
         patch.object(server, "start_registered_job") as start_job, \
         patch.object(server, "wait_job_status", return_value={
           "status": "success", "result": completion
         }) as wait_job:
      with urlopen(f"{self.root}/v1/models", timeout=2) as response:
        catalog = json.loads(response.read())
      request = Request(
        f"{self.root}/v1/chat/completions",
        data=json.dumps({
          "model": "jakeatx-coding",
          "messages": [{"role": "user", "content": "hello"}],
          "temperature": 0.2
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with urlopen(request, timeout=2) as response:
        result = json.loads(response.read())

    self.assertEqual(catalog["data"][0]["id"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF")
    self.assertEqual(result["model"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF")
    self.assertEqual(result["choices"][0]["message"]["content"], "hello")
    submitted = submit_job.call_args.args[0]
    self.assertEqual(submitted["runtimeName"], "llama.cpp")
    self.assertEqual(submitted["profileName"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF")
    self.assertEqual(submitted["priority"], 100)
    self.assertEqual(submitted["targetHostId"], "mriczo")
    self.assertEqual(submitted["jobSpec"]["kind"], "llama.cpp-chat")
    self.assertEqual(submitted["jobSpec"]["resourceRequest"], {"vramRequiredMb": 22500, "deviceId": "gpu0"})
    self.assertEqual(submitted["jobSpec"]["payload"]["model"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF")
    self.assertFalse(submitted["jobSpec"]["payload"]["stream"])
    self.assertEqual(submitted["jobSpec"]["payload"]["temperature"], 0.2)
    start_job.assert_called_once_with("job-openai", server.state.RUNTIME_REGISTRY)
    wait_job.assert_called_once_with("job-openai", timeout_ms=25000)

  def test_openai_aliases_route_through_pool_runtimes(self):
    completion = {
      "id": "chatcmpl-alias",
      "object": "chat.completion",
      "model": "backend-name",
      "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]
    }
    server.state.RUNTIME_REGISTRY = {
      "llama.cpp": {
        "runtimeName": "llama.cpp",
        "runtimeUrl": "http://llamampere-qwen4:8082",
        "containerName": "llamampere-qwen4",
        "openaiModelId": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
        "minimumVramRequiredMb": 22500,
        "deviceId": "gpu0"
      },
      "glimmer": {
        "runtimeName": "glimmer",
        "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "minimumVramRequiredMb": 20000,
        "deviceId": "gpu0"
      },
      "strata": {"runtimeName": "strata"}
    }
    cases = [
      ("llm", "llm", "llm-chat", "llm"),
      ("glimmer", "glimmer", "glimmer-chat", "glimmer"),
      ("glimmer-mriczo", "glimmer", "glimmer-chat", "glimmer-mriczo"),
      ("meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K", "glimmer", "glimmer-chat", "glimmer"),
      ("qwen4", "strata", "strata-chat", "qwen4"),
      ("qwen4-swac", "strata", "strata-chat", "qwen4-swac"),
    ]
    for model, runtime_name, kind, profile in cases:
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": ""}), \
           patch.object(server, "startup_status", return_value={"ready": True}), \
           patch.object(server, "submit_job", return_value={
             "accepted": True, "remoteJobId": "job-alias", "forwarded": False
           }) as submit_job, \
           patch.object(server, "start_registered_job"), \
           patch.object(server, "wait_job_status", return_value={
             "status": "success", "result": completion
           }):
        request = Request(
          f"{self.root}/v1/chat/completions",
          data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}]
          }).encode(),
          headers={"Content-Type": "application/json"},
          method="POST"
        )
        with urlopen(request, timeout=2) as response:
          result = json.loads(response.read())
      submitted = submit_job.call_args.args[0]
      self.assertEqual(submitted["runtimeName"], runtime_name)
      self.assertEqual(submitted["profileName"], profile)
      self.assertEqual(submitted["jobSpec"]["kind"], kind)
      self.assertNotIn("targetHostId", submitted)
      self.assertEqual(result["model"], model)
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": ""}):
      with urlopen(f"{self.root}/v1/models", timeout=2) as response:
        catalog = json.loads(response.read())
    ids = {item["id"] for item in catalog["data"]}
    self.assertTrue({"llm", "glimmer", "qwen4", "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"} <= ids)

  def test_openai_llm_pool_translates_ollama_member_result(self):
    server.state.RUNTIME_REGISTRY = {
      "llama.cpp": {
        "runtimeName": "llama.cpp",
        "runtimeUrl": "http://llamampere-qwen4:8082",
        "containerName": "llamampere-qwen4",
        "openaiModelId": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
        "minimumVramRequiredMb": 22500,
        "deviceId": "gpu0"
      },
      "ollama": {"runtimeName": "ollama"}
    }
    cases = [
      ("stop", "hello", "We need to answer hello.", "stop"),
      ("length", "hello wor", None, "length"),
    ]
    for done_reason, content, thinking, expected_finish in cases:
      ollama_result = {
        "model": "qwen3.5:9b",
        "created_at": "2026-12-24T11:57:00Z",
        "message": {
          "role": "assistant",
          "content": content,
          **({"thinking": thinking} if thinking is not None else {})
        },
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": 12,
        "eval_count": 5,
      }
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": ""}), \
           patch.object(server, "startup_status", return_value={"ready": True}), \
           patch.object(server, "submit_job", return_value={
             "accepted": True, "remoteJobId": "job-pool", "forwarded": False
           }), \
           patch.object(server, "start_registered_job"), \
           patch.object(server, "wait_job_status", return_value={
             "status": "success", "result": ollama_result
           }):
        request = Request(
          f"{self.root}/v1/chat/completions",
          data=json.dumps({
            "model": "llm",
            "messages": [{"role": "user", "content": "hello"}]
          }).encode(),
          headers={"Content-Type": "application/json"},
          method="POST"
        )
        with urlopen(request, timeout=2) as response:
          result = json.loads(response.read())
      self.assertEqual(result["object"], "chat.completion")
      self.assertEqual(result["model"], "llm")
      choice = result["choices"][0]
      self.assertEqual(choice["index"], 0)
      self.assertEqual(choice["message"]["role"], "assistant")
      self.assertEqual(choice["message"]["content"], content)
      if thinking is not None:
        self.assertEqual(choice["message"]["reasoning_content"], thinking)
      else:
        self.assertNotIn("reasoning_content", choice["message"])
      self.assertEqual(choice["finish_reason"], expected_finish)
      self.assertEqual(result["usage"], {
        "prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17
      })

  def test_disabled_llama_cpp_model_is_not_advertised_or_accepted(self):
    model = "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF"
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_OPENAI_API_KEY": "",
      "GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS": model
    }), patch.object(server, "startup_status", return_value={"ready": True}), \
         patch.object(server, "submit_job") as submit_job:
      with urlopen(f"{self.root}/v1/models", timeout=2) as response:
        catalog = json.loads(response.read())
      request = Request(
        f"{self.root}/v1/chat/completions",
        data=json.dumps({
          "model": model,
          "messages": [{"role": "user", "content": "hello"}]
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with self.assertRaises(HTTPError) as rejected:
        urlopen(request, timeout=2)

    self.assertEqual(catalog["data"], [])
    self.assertEqual(rejected.exception.code, 404)
    self.assertIn("model_not_found", rejected.exception.read().decode())
    submit_job.assert_not_called()

  def test_streaming_completion_forwards_queued_sse_chunks(self):
    chunks = [
      {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
      {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    ]
    statuses = [
      {"status": "running", "chunks": [chunks[0]]},
      {"status": "running", "chunks": []},
      {"status": "success", "chunks": [chunks[1]], "result": {"choices": []}}
    ]
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": ""}), \
         patch.object(server, "startup_status", return_value={"ready": True}), \
         patch.object(server, "submit_job", return_value={
           "accepted": True, "remoteJobId": "job-openai-stream", "forwarded": False
         }) as submit_job, \
         patch.object(server, "start_registered_job"), \
         patch.object(server, "wait_job_status", side_effect=statuses) as wait_job:
      request = Request(
        f"{self.root}/v1/chat/completions",
        data=json.dumps({
          "model": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
          "messages": [{"role": "user", "content": "hello"}],
          "stream": True
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with urlopen(request, timeout=2) as response:
        body = response.read().decode()

    self.assertIn("text/event-stream", response.headers.get("Content-Type", ""))
    events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
    parsed = [json.loads(event) for event in events if event != "[DONE]"]
    self.assertEqual(parsed[0]["choices"][0]["delta"]["role"], "assistant")
    self.assertEqual(parsed[1]["choices"][0]["delta"]["content"], "hi")
    self.assertEqual(parsed[-1]["choices"][0]["finish_reason"], "stop")
    self.assertTrue(all(event["model"] == "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF" for event in parsed))
    self.assertIn(": keep-alive\n\n", body)
    self.assertNotIn("data: : keep-alive", body)
    self.assertTrue(submit_job.call_args.args[0]["jobSpec"]["payload"]["stream"])
    self.assertEqual([call.kwargs["after"] for call in wait_job.call_args_list], [0, 1, 1])
    self.assertEqual(events[-1], "[DONE]")

  def test_openai_endpoint_checks_configured_bearer_token(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": "test-secret"}):
      with self.assertRaises(HTTPError) as rejected:
        urlopen(f"{self.root}/v1/models", timeout=2)
      self.assertEqual(rejected.exception.code, 401)
      self.assertIn("invalid_api_key", rejected.exception.read().decode())
      request = Request(f"{self.root}/v1/models", headers={"Authorization": "Bearer test-secret"})
      with urlopen(request, timeout=2) as response:
        catalog = json.loads(response.read())
    self.assertEqual(catalog["data"][0]["id"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF")

  def test_qwen4_alias_without_strata_is_unavailable_not_unknown(self):
    # `qwen4` is a valid alias (Strata pool); with no Strata runtime in the
    # registry the endpoint reports the runtime as unavailable (503), not
    # the model as unknown (404). Routing with Strata present is covered by
    # test_openai_aliases_route_through_pool_runtimes.
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_OPENAI_API_KEY": ""}), \
         patch.object(server, "startup_status", return_value={"ready": True}), \
         patch.object(server, "submit_job") as submit_job:
      request = Request(
        f"{self.root}/v1/chat/completions",
        data=json.dumps({
          "model": "qwen4",
          "messages": [{"role": "user", "content": "hello"}]
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with self.assertRaises(HTTPError) as rejected:
        urlopen(request, timeout=2)
    self.assertEqual(rejected.exception.code, 503)
    self.assertIn("runtime_unavailable", rejected.exception.read().decode())
    submit_job.assert_not_called()

  def test_embeddings_route_proxies_installed_ollama_model(self):
    server.state.RUNTIME_REGISTRY = {
      "ollama": {
        "runtimeName": "ollama",
        "runtimeMode": "native-ollama",
        "runtimeUrl": "http://127.0.0.1:11434"
      }
    }
    embeddings = {
      "object": "list",
      "model": "mxbai-embed-large",
      "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]
    }
    with patch.dict(os.environ, {"GPU_HHOUSEKEEPER_OPENAI_API_KEY": ""}), \
         patch.object(server, "startup_status", return_value={"ready": True}), \
         patch.object(server, "ollama_model_catalog", return_value={"models": [{"name": "mxbai-embed-large:latest"}]}), \
         patch.object(server, "request_ollama_json", return_value=embeddings) as request_ollama:
      request = Request(
        f"{self.root}/v1/embeddings",
        data=json.dumps({"model": "mxbai-embed-large", "input": "hello"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with urlopen(request, timeout=2) as response:
        result = json.loads(response.read())

    self.assertEqual(result["model"], "mxbai-embed-large")
    self.assertEqual(result["data"][0]["embedding"], [0.1, 0.2])
    self.assertEqual(request_ollama.call_args.args[0], "/v1/embeddings")
    self.assertEqual(request_ollama.call_args.args[1]["model"], "mxbai-embed-large")

  def test_embeddings_route_rejects_models_missing_from_ollama_catalog(self):
    server.state.RUNTIME_REGISTRY = {
      "ollama": {
        "runtimeName": "ollama",
        "runtimeMode": "native-ollama",
        "runtimeUrl": "http://127.0.0.1:11434"
      }
    }
    with patch.dict(os.environ, {"GPU_HHOUSEKEEPER_OPENAI_API_KEY": ""}), \
         patch.object(server, "startup_status", return_value={"ready": True}), \
         patch.object(server, "ollama_model_catalog", return_value={"models": []}), \
         patch.object(server, "request_ollama_json") as request_ollama:
      request = Request(
        f"{self.root}/v1/embeddings",
        data=json.dumps({"model": "missing-model", "input": "hello"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with self.assertRaises(HTTPError) as rejected:
        urlopen(request, timeout=2)
    self.assertEqual(rejected.exception.code, 404)
    self.assertIn("model_not_found", rejected.exception.read().decode())
    request_ollama.assert_not_called()

  def test_terminal_job_still_returns_unread_openai_stream_chunks(self):
    remote_job_id = "job-openai-final-chunk"
    chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    with server._LOCK:
      server._JOBS[remote_job_id] = {
        "remoteJobId": remote_job_id,
        "runtimeName": "llama.cpp",
        "profileName": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
        "status": "success",
        "result": {"choices": []}
      }
      server._JOB_CHUNKS[remote_job_id] = server.OrderedDict([(0, chunk)])
    try:
      status = server.wait_job_status(remote_job_id, timeout_ms=0, after=0)
    finally:
      with server._LOCK:
        server._JOBS.pop(remote_job_id, None)
        server._JOB_CHUNKS.pop(remote_job_id, None)
    self.assertEqual(status["chunks"], [chunk])


class HousekeeperDurableQueueTests(unittest.TestCase):
  def setUp(self):
    self.original_pya_dir = os.environ.get("GPU_HOUSEKEEPER_PYA_DIR")
    self.temp_dir = tempfile.TemporaryDirectory(prefix="gpu-housekeeper-durable-queue-")
    os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.temp_dir.name
    server._JOBS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server.set_dispatch_paused(False)

  def tearDown(self):
    server._JOBS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server.set_dispatch_paused(False)
    if self.original_pya_dir is None:
      os.environ.pop("GPU_HOUSEKEEPER_PYA_DIR", None)
    else:
      os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.original_pya_dir
    self.temp_dir.cleanup()

  def test_soft_drain_accepts_and_persists_new_jobs_in_local_queue(self):
    server.set_dispatch_paused(True)
    payload = {
      "handleId": "queued-during-soft-drain",
      "runtimeName": "test-runtime",
      "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"}
    }
    local = {
      "hostId": "mriczo", "deviceId": "gpu0", "available": True,
      "immediate": True, "score": 1, "reason": "local candidate"
    }
    with patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "select_route") as select_route:
      result = server.submit_job(payload, {"test-runtime": {}}, "mriczo")

    self.assertTrue(result["accepted"])
    self.assertFalse(result["forwarded"])
    self.assertEqual(result["route"]["selectionPolicy"], "maintenance-queue")
    select_route.assert_not_called()
    self.assertEqual(server.queue_view()["localQueuedCount"], 1)
    self.assertTrue(server.queue_view()["dispatchPaused"])
    self.assertTrue(server.queue_view()["acceptingJobs"])
    self.assertTrue(server.durable_job_path(result["remoteJobId"]).is_file())

  def test_queued_job_waits_during_soft_drain_then_executes_after_resume(self):
    remote_job_id = "job-paused-dispatch-test"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id,
      "handleId": "paused-dispatch-handle",
      "runtimeName": "test-runtime",
      "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"},
      "deviceId": "gpu-soft-drain-test",
      "status": "queued",
      "message": "queued",
      "executionHostId": "mriczo",
      "forwarded": False
    }
    server.set_dispatch_paused(True)
    execution = threading.Thread(
      target=server.execute_registered_job,
      args=(remote_job_id, {"test-runtime": {}}),
      daemon=True
    )
    with patch.object(server, "execute_job", return_value={"ok": True}) as execute_job, \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"):
      execution.start()
      time.sleep(0.15)
      self.assertEqual(server._JOBS[remote_job_id]["status"], "queued")
      execute_job.assert_not_called()

      server.set_dispatch_paused(False)
      execution.join(timeout=2)

    self.assertFalse(execution.is_alive(), "queued job did not resume after dispatch reopened")
    self.assertEqual(server._JOBS[remote_job_id]["status"], "success")
    execute_job.assert_called_once()

  def test_cancelled_queued_job_exits_while_dispatch_is_paused(self):
    remote_job_id = "job-cancelled-during-soft-drain"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id,
      "handleId": "cancel-during-drain-handle",
      "runtimeName": "test-runtime",
      "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"},
      "deviceId": "gpu-soft-drain-cancel-test",
      "status": "queued",
      "message": "queued",
      "executionHostId": "mriczo",
      "forwarded": False
    }
    cancel_event = threading.Event()
    server._JOB_CANCEL_EVENTS[remote_job_id] = cancel_event
    server.set_dispatch_paused(True)
    execution = threading.Thread(
      target=server.execute_registered_job,
      args=(remote_job_id, {"test-runtime": {}}),
      daemon=True
    )
    with patch.object(server, "execute_job") as execute_job, \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"):
      execution.start()
      time.sleep(0.1)
      cancel_event.set()
      execution.join(timeout=2)

    self.assertFalse(execution.is_alive(), "cancelled queue waiter did not exit")
    self.assertEqual(server._JOBS[remote_job_id]["status"], "cancelled")
    execute_job.assert_not_called()

  def test_soft_drain_waits_for_active_job_without_starting_the_next_one(self):
    first_id = "job-drain-active-first"
    second_id = "job-drain-active-second"
    for remote_job_id in (first_id, second_id):
      server._JOBS[remote_job_id] = {
        "remoteJobId": remote_job_id,
        "handleId": remote_job_id,
        "runtimeName": "test-runtime",
        "profileName": "test-profile",
        "jobSpec": {"kind": "test-job"},
        "deviceId": "gpu-soft-drain-order-test",
        "status": "queued",
        "message": "queued",
        "executionHostId": "mriczo",
        "forwarded": False
      }
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()

    def execute(job, _runtime_registry, **_callbacks):
      if job["remoteJobId"] == first_id:
        first_started.set()
        self.assertTrue(release_first.wait(2), "active test job did not get released")
      else:
        second_started.set()
      return {"ok": True}

    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"):
      first = threading.Thread(
        target=server.execute_registered_job,
        args=(first_id, {"test-runtime": {}}), daemon=True
      )
      second = threading.Thread(
        target=server.execute_registered_job,
        args=(second_id, {"test-runtime": {}}), daemon=True
      )
      first.start()
      self.assertTrue(first_started.wait(2), "first job did not start")
      second.start()
      server.set_dispatch_paused(True)
      release_first.set()
      first.join(timeout=2)
      second.join(timeout=0.2)

      self.assertFalse(first.is_alive(), "already-running job did not finish")
      self.assertFalse(second_started.is_set(), "queued job started during soft drain")
      self.assertEqual(server.queue_view()["localRunningCount"], 0)
      self.assertEqual(server.queue_view()["localQueuedCount"], 1)

      server.set_dispatch_paused(False)
      second.join(timeout=2)

    self.assertFalse(second.is_alive(), "queued job did not resume")
    self.assertTrue(second_started.is_set())
    self.assertEqual(server._JOBS[first_id]["status"], "success")
    self.assertEqual(server._JOBS[second_id]["status"], "success")

  def test_soft_drain_finishes_active_job_and_holds_next_job_queued(self):
    first_id = "job-active-before-soft-drain"
    second_id = "job-next-after-soft-drain"
    for remote_job_id in (first_id, second_id):
      server._JOBS[remote_job_id] = {
        "remoteJobId": remote_job_id,
        "handleId": remote_job_id,
        "runtimeName": "test-runtime",
        "profileName": "test-profile",
        "jobSpec": {"kind": "test-job"},
        "deviceId": "gpu-soft-drain-shared-test",
        "status": "queued",
        "message": "queued",
        "executionHostId": "mriczo",
        "forwarded": False
      }
    first_started = threading.Event()
    finish_first = threading.Event()
    second_started = threading.Event()

    def execute(job, _runtime_registry, **_callbacks):
      if job["remoteJobId"] == first_id:
        first_started.set()
        self.assertTrue(finish_first.wait(2), "active test job was not released")
      else:
        second_started.set()
      return {"ok": True}

    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"):
      first = threading.Thread(
        target=server.execute_registered_job,
        args=(first_id, {"test-runtime": {}}), daemon=True
      )
      second = threading.Thread(
        target=server.execute_registered_job,
        args=(second_id, {"test-runtime": {}}), daemon=True
      )
      first.start()
      self.assertTrue(first_started.wait(2), "first job did not start")
      second.start()
      server.set_dispatch_paused(True)
      finish_first.set()
      first.join(timeout=2)
      second.join(timeout=0.2)

      self.assertFalse(first.is_alive(), "active job did not finish during soft drain")
      self.assertFalse(second_started.is_set(), "queued job started while dispatch was paused")
      self.assertEqual(server.queue_view()["localRunningCount"], 0)
      self.assertEqual(server.queue_view()["localQueuedCount"], 1)

      server.set_dispatch_paused(False)
      second.join(timeout=2)

    self.assertFalse(second.is_alive(), "held job did not resume after dispatch reopened")
    self.assertTrue(second_started.is_set())
    self.assertEqual(server._JOBS[first_id]["status"], "success")
    self.assertEqual(server._JOBS[second_id]["status"], "success")

  def test_soft_drain_controls_are_loopback_only(self):
    self.assertTrue(server.maintenance_request_is_local(("127.0.0.1", 1234)))
    self.assertTrue(server.maintenance_request_is_local(("::1", 1234, 0, 0)))
    self.assertFalse(server.maintenance_request_is_local(("192.0.2.20", 1234)))

  def test_soft_drain_http_control_keeps_admission_open(self):
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    listener_thread = threading.Thread(target=listener.serve_forever, daemon=True)
    listener_thread.start()
    root = f"http://127.0.0.1:{listener.server_address[1]}"
    try:
      with urlopen(Request(f"{root}/maintenance/drain", data=b"{}", method="POST"), timeout=2) as response:
        drained = json.loads(response.read().decode("utf-8"))
      health = json.loads(urlopen(f"{root}/health", timeout=2).read().decode("utf-8"))
      self.assertTrue(drained["dispatchPaused"])
      self.assertTrue(drained["acceptingJobs"])
      self.assertTrue(health["ready"])
      self.assertTrue(health["dispatchPaused"])
      self.assertTrue(health["acceptingJobs"])

      with urlopen(Request(f"{root}/maintenance/resume", data=b"{}", method="POST"), timeout=2) as response:
        resumed = json.loads(response.read().decode("utf-8"))
      self.assertFalse(resumed["dispatchPaused"])
      self.assertTrue(resumed["acceptingJobs"])
    finally:
      server.set_dispatch_paused(False)
      listener.shutdown()
      listener.server_close()
      listener_thread.join(timeout=2)

  def test_cancel_job_by_handle_sets_the_running_job_cancellation_event(self):
    remote_job_id = "running-cancel-target"
    cancel_event = threading.Event()
    with server._LOCK:
      server._JOBS[remote_job_id] = {
        "remoteJobId": remote_job_id,
        "handleId": "stable-handle",
        "status": "running",
        "message": "running",
        "runtimeName": "ollama",
      }
      server._JOB_CANCEL_EVENTS[remote_job_id] = cancel_event

    with patch.object(server, "persist_durable_job"):
      result = server.cancel_job({"handleId": "stable-handle"})

    self.assertTrue(result["accepted"])
    self.assertEqual(result["status"], "cancelling")
    self.assertTrue(cancel_event.is_set())
    self.assertEqual(server.job_status(remote_job_id)["status"], "running")

  def test_cancel_http_endpoint_accepts_a_running_housekeeper_job(self):
    remote_job_id = "http-running-cancel-target"
    cancel_event = threading.Event()
    with server._LOCK:
      server._JOBS[remote_job_id] = {
        "remoteJobId": remote_job_id,
        "handleId": "http-stable-handle",
        "status": "running",
        "message": "running",
        "runtimeName": "ollama",
      }
      server._JOB_CANCEL_EVENTS[remote_job_id] = cancel_event
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    listener_thread = threading.Thread(target=listener.serve_forever, daemon=True)
    listener_thread.start()
    request = Request(
      f"http://127.0.0.1:{listener.server_address[1]}/cancel",
      data=json.dumps({"remoteJobId": remote_job_id}).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    try:
      with patch.object(server, "persist_durable_job"):
        with urlopen(request, timeout=2) as response:
          result = json.loads(response.read().decode("utf-8"))
      self.assertTrue(result["accepted"])
      self.assertEqual(result["status"], "cancelling")
      self.assertTrue(cancel_event.is_set())
    finally:
      listener.shutdown()
      listener.server_close()
      listener_thread.join(timeout=2)

  def test_cancel_requested_durable_job_is_not_resumed_after_restart(self):
    remote_job_id = "job-cancelled-before-restart"
    job = {
      "remoteJobId": remote_job_id,
      "handleId": "restart-cancel-handle",
      "runtimeName": "test-runtime",
      "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"},
      "deviceId": "gpu0",
      "status": "running",
      "message": "cancellation requested",
      "submittedAt": "now",
      "startedAt": "before restart",
      "finishedAt": "",
      "source": {"hostId": "test-host"},
      "forwarded": False,
      "cancelRequested": True,
    }
    server.persist_durable_job(job)

    resumed = server.restore_persisted_jobs()

    self.assertEqual(resumed, [])
    self.assertNotIn(remote_job_id, server._JOBS)
    archive = server.durable_job_archive_path(remote_job_id)
    self.assertTrue(archive.is_file(), f"cancelled archive missing: {archive}")
    archived_job = server.read_durable_job(archive)
    self.assertIsNotNone(archived_job)
    self.assertEqual(archived_job["status"], "cancelled")
    self.assertEqual(server.job_status(remote_job_id)["status"], "cancelled")

  def test_submit_persists_job_envelope_before_accepting(self):
    payload = {
      "handleId": "durable-handle",
      "runtimeName": "test-runtime",
      "profileName": "test-profile",
      "source": {"hostId": "debtcollecting", "username": "htaf"},
      "jobSpec": {"kind": "test-job", "payload": {"prompt": "persist me"}}
    }
    route = {"selected": {
      "hostId": "mriczo", "deviceId": "gpu0", "score": 1, "reason": "test"
    }}
    with patch.object(server, "select_route", return_value=route):
      accepted = server.submit_job(payload, {"test-runtime": {}}, "mriczo")

    self.assertTrue(accepted["accepted"])
    durable_path = server.durable_job_path(accepted["remoteJobId"])
    self.assertTrue(durable_path.is_file())
    self.assertTrue(durable_path.read_text(encoding="utf-8").startswith(
      "su name gpu housekeeper durable job be json map def\n"
    ))
    persisted = server.read_durable_job(durable_path)
    self.assertEqual(persisted["jobSpec"], payload["jobSpec"])
    self.assertEqual(persisted["source"]["hostId"], "debtcollecting")

  def test_submit_is_rejected_if_durable_write_fails(self):
    payload = {
      "handleId": "unpersisted-handle", "runtimeName": "test-runtime",
      "profileName": "test-profile", "jobSpec": {"kind": "test-job"}
    }
    with patch.object(server, "select_route", return_value={"selected": {"hostId": "mriczo"}}), \
         patch.object(server, "persist_durable_job", side_effect=OSError("disk unavailable")):
      accepted = server.submit_job(payload, {"test-runtime": {}}, "mriczo")
    self.assertFalse(accepted["accepted"])
    self.assertIn("could not persist accepted job", accepted["error"])
    self.assertEqual(server._JOBS, {})

  def test_replayed_handle_returns_same_job_without_duplicate_submission(self):
    payload = {
      "handleId": "idempotent-handle", "runtimeName": "test-runtime",
      "profileName": "test-profile", "jobSpec": {"kind": "test-job", "payload": {"value": 1}}
    }
    route = {"selected": {"hostId": "mriczo", "deviceId": "gpu0", "score": 1}}
    with patch.object(server, "select_route", return_value=route) as select_route:
      first = server.submit_job(payload, {"test-runtime": {}}, "mriczo")
      replayed = server.submit_job(payload, {"test-runtime": {}}, "mriczo")
      mismatched = server.submit_job({
        **payload, "jobSpec": {"kind": "test-job", "payload": {"value": 2}}
      }, {"test-runtime": {}}, "mriczo")

    self.assertTrue(first["accepted"])
    self.assertTrue(replayed["accepted"])
    self.assertTrue(replayed["replayed"])
    self.assertEqual(replayed["remoteJobId"], first["remoteJobId"])
    self.assertEqual(select_route.call_count, 1)
    self.assertFalse(mismatched["accepted"])
    self.assertIn("different job content", mismatched["error"])
    self.assertEqual(len(server._JOBS), 1)

  def test_qwen4_handle_replay_accepts_host_model_variant_only(self):
    handle_id = "qwen4-variant-replay"
    messages = [{"role": "user", "content": "same logical turn"}]
    server._JOBS["qwen4-existing"] = {
      "remoteJobId": "qwen4-existing", "handleId": handle_id, "runtimeName": "strata",
      "profileName": "qwen4", "modelAlias": "qwen4", "sessionAffinityId": "a" * 64,
      "targetHostId": "", "status": "running", "forwarded": False,
      "jobSpec": {"kind": "strata-chat", "resourceRequest": {"vramRequiredMb": 10000},
                  "payload": {"model": "qwen4", "messages": messages}}
    }
    runtime_registry = {"strata": {"modelAliases": {"qwen4": "qwen4-mriczo-variant"}}}
    forwarded_payload = {
      "handleId": handle_id, "runtimeName": "strata", "profileName": "qwen4-mriczo-variant",
      "modelRoutingName": "qwen4", "sessionAffinityId": "b" * 64,
      "jobSpec": {"kind": "strata-chat", "resourceRequest": {"vramRequiredMb": 10000},
                  "payload": {"model": "qwen4-mriczo-variant", "messages": messages}}
    }

    replayed = server.submit_job(forwarded_payload, runtime_registry, "mriczo")
    different_turn = server.submit_job({
      **forwarded_payload,
      "jobSpec": {**forwarded_payload["jobSpec"], "payload": {
        "model": "qwen4-mriczo-variant", "messages": [{"role": "user", "content": "different turn"}]
      }}
    }, runtime_registry, "mriczo")

    self.assertTrue(replayed["accepted"])
    self.assertTrue(replayed["replayed"])
    self.assertEqual(replayed["remoteJobId"], "qwen4-existing")
    self.assertFalse(different_turn["accepted"])
    self.assertIn("different job content", different_turn["error"])
    self.assertEqual(len(server._JOBS), 1)

  def test_submit_retries_transient_retryable_route_until_owner_probe_lands(self):
    payload = {
      "handleId": "transient-route-handle", "runtimeName": "test-runtime",
      "profileName": "test-profile", "jobSpec": {"kind": "test-job"}
    }
    retryable = {
      "selected": None, "retryable": True,
      "reason": "session-affinity owner capacity is still being refreshed"
    }
    resolved = {
      "selected": {"hostId": "mriczo", "deviceId": "gpu0", "score": 1, "reason": "test"},
      "forwarded": False
    }
    with patch.object(server, "select_route", side_effect=[retryable, resolved]) as select_route, \
         patch.object(server, "_ROUTE_RETRY_BUDGET_SEC", 2.0), \
         patch.object(server, "_ROUTE_RETRY_INTERVAL_SEC", 0.01):
      accepted = server.submit_job(payload, {"test-runtime": {}}, "mriczo")

    self.assertTrue(accepted["accepted"])
    self.assertEqual(server._JOBS[accepted["remoteJobId"]]["status"], "queued")
    self.assertGreaterEqual(select_route.call_count, 2)

  def test_submit_gives_up_on_persistently_retryable_route(self):
    payload = {
      "handleId": "stuck-route-handle", "runtimeName": "test-runtime",
      "profileName": "test-profile", "jobSpec": {"kind": "test-job"}
    }
    retryable = {
      "selected": None, "retryable": True,
      "reason": "peer route discovery is still refreshing"
    }
    with patch.object(server, "select_route", return_value=retryable), \
         patch.object(server, "_ROUTE_RETRY_BUDGET_SEC", 0.05), \
         patch.object(server, "_ROUTE_RETRY_INTERVAL_SEC", 0.01):
      result = server.submit_job(payload, {"test-runtime": {}}, "mriczo")

    self.assertFalse(result["accepted"])
    self.assertTrue(result["retryable"])
    self.assertEqual(server._JOBS, {})

  def test_restart_restores_active_jobs_and_keeps_terminal_records_archived(self):
    base = {
      "runtimeName": "test-runtime", "profileName": "test-profile",
      "jobSpec": {"kind": "test-job", "payload": {"value": 7}},
      "submittedAt": "2026-11-08T10:00:00Z", "startedAt": "",
      "finishedAt": "", "source": {"hostId": "debtcollecting"},
      "forwarded": False, "deviceId": "gpu0"
    }
    now_iso = server.utc_now_iso()
    records = [
      {**base, "remoteJobId": "job-queued", "status": "queued", "message": "queued"},
      {**base, "remoteJobId": "job-interrupted", "status": "running", "message": "running", "startedAt": "2026-11-08T10:01:00Z"},
      {**base, "remoteJobId": "job-complete", "status": "success", "message": "completed", "result": {"text": "done"}, "finishedAt": "2026-11-08T10:02:00Z"},
      {**base, "remoteJobId": "job-forwarded", "status": "running", "message": "forwarded", "forwarded": True, "peerUrl": "http://swac:18886", "peerJobId": "job-peer-1", "submittedAt": now_iso}
    ]
    for record in records:
      server.persist_durable_job(record)

    resumed = server.restore_persisted_jobs()

    self.assertEqual(set(resumed), {"job-queued", "job-interrupted"})
    self.assertIn("job-forwarded", server._ACTIVE_FORWARDED_JOB_IDS)
    self.assertNotIn("job-complete", server._ACTIVE_FORWARDED_JOB_IDS)
    self.assertEqual(server._JOBS["job-queued"]["status"], "queued")
    self.assertEqual(server._JOBS["job-interrupted"]["status"], "queued")
    self.assertEqual(server._JOBS["job-interrupted"]["startedAt"], "")
    self.assertIn("resuming interrupted job", server._JOBS["job-interrupted"]["message"])
    self.assertNotIn("job-complete", server._JOBS)
    self.assertEqual(server.job_status("job-complete")["result"], {"text": "done"})
    self.assertTrue(server.durable_job_archive_path("job-complete").is_file())
    self.assertTrue(server._JOBS["job-forwarded"]["forwarded"])
    self.assertEqual(server._JOBS["job-forwarded"]["peerJobId"], "job-peer-1")

  def test_completed_archive_is_not_read_after_active_job_migration(self):
    base = {
      "runtimeName": "test-runtime", "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"}, "submittedAt": "now",
      "startedAt": "", "finishedAt": "", "source": {"hostId": "test"},
      "forwarded": False
    }
    server.persist_durable_job({**base, "remoteJobId": "job-active", "status": "queued"})
    server.persist_durable_job({
      **base, "remoteJobId": "job-terminal", "status": "success", "result": {"text": "kept"}
    })
    active_dir = pathlib.Path(self.temp_dir.name) / "jobs" / "active"
    (active_dir / ".legacy-flat-jobs-migrated-v1").write_text("done\n", encoding="utf-8")
    server._JOBS.clear()
    original_reader = server.read_durable_job
    inspected = []

    def active_only_reader(path):
      inspected.append(path)
      self.assertEqual(path.parent, active_dir)
      return original_reader(path)

    with patch.object(server, "read_durable_job", side_effect=active_only_reader):
      resumed = server.restore_persisted_jobs()

    self.assertEqual(resumed, ["job-active"])
    self.assertEqual(set(server._JOBS), {"job-active"})
    self.assertTrue(server.durable_job_archive_path("job-terminal").is_file())
    self.assertTrue(inspected)

  def test_upgrade_migrates_legacy_active_records_and_leaves_history_in_place(self):
    base = {
      "runtimeName": "test-runtime", "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"}, "submittedAt": "now",
      "startedAt": "", "finishedAt": "", "source": {"hostId": "test"},
      "forwarded": False
    }
    server.persist_durable_job({
      **base, "remoteJobId": "job-legacy-active", "status": "running", "message": "running",
      "startedAt": "before restart"
    })
    legacy_active = server.active_durable_job_path("job-legacy-active")
    legacy_active.replace(server.durable_job_archive_path("job-legacy-active"))
    server.persist_durable_job({
      **base, "remoteJobId": "job-legacy-terminal", "status": "fail", "message": "kept for debug"
    })
    server._JOBS.clear()

    resumed = server.restore_persisted_jobs()

    self.assertEqual(resumed, ["job-legacy-active"])
    self.assertEqual(server._JOBS["job-legacy-active"]["status"], "queued")
    self.assertTrue(server.active_durable_job_path("job-legacy-active").is_file())
    self.assertTrue(server.durable_job_archive_path("job-legacy-terminal").is_file())
    self.assertNotIn("job-legacy-terminal", server._JOBS)

  def test_terminal_execution_state_is_persisted_for_same_remote_id(self):
    job = {
      "remoteJobId": "job-finish", "handleId": "handle-finish",
      "runtimeName": "test-runtime", "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"}, "deviceId": "gpu0",
      "status": "queued", "message": "queued", "submittedAt": "now",
      "startedAt": "", "finishedAt": "", "source": {"hostId": "test"},
      "forwarded": False
    }
    server._JOBS[job["remoteJobId"]] = job
    server.persist_durable_job(job)
    with patch.object(server, "execute_job", return_value={"answer": "complete"}):
      server.execute_registered_job(job["remoteJobId"], {"test-runtime": {}})

    restored = server.read_durable_job(server.durable_job_path(job["remoteJobId"]))
    self.assertEqual(restored["status"], "success")
    self.assertEqual(restored["result"], {"answer": "complete"})

  def test_profile_is_not_marked_loaded_before_capacity_admission(self):
    remote_job_id = "job-capacity-profile-order"
    profile_name = "strata-capacity-profile-order-test"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id, "handleId": "handle-capacity-profile-order",
      "runtimeName": "strata", "profileName": profile_name,
      "jobSpec": {"kind": "strata-chat"}, "deviceId": "gpu0",
      "status": "queued", "message": "queued", "submittedAt": "now",
      "startedAt": "", "finishedAt": "", "source": {"hostId": "test"},
      "forwarded": False
    }
    observed = []

    def execute(_job, _registry, **callbacks):
      observed.append(server._PROFILES.get(profile_name))
      callbacks["on_capacity_ready"]()
      return {"text": "complete"}

    with patch.object(server, "execute_job", side_effect=execute):
      server.execute_registered_job(remote_job_id, {"strata": {"runtimeName": "strata"}})

    self.assertEqual(observed, [None])
    self.assertEqual(server._JOBS[remote_job_id]["status"], "success")

  def test_capacity_wait_releases_device_gate_for_idle_runtime_reaper(self):
    job = {
      "remoteJobId": "job-capacity-wait", "runtimeName": "test-runtime",
      "profileName": "test-profile", "jobSpec": {
        "kind": "test-job", "capacityWaitSec": 2, "sleepMs": 10
      },
      "deviceId": "gpu0", "status": "queued", "message": "queued",
      "submittedAt": "now", "startedAt": "", "finishedAt": "",
      "forwarded": False
    }
    server._JOBS[job["remoteJobId"]] = job
    gate = server.DeviceExecutionGate()
    capacity_checks = iter([RuntimeError("GPU capacity temporarily unavailable"), None])
    reaper_observations = []

    def check_capacity(_job, _registry):
      result = next(capacity_checks)
      if result:
        raise result

    def run_reaper(_registry):
      durable_job = server.read_durable_job(server.durable_job_path(job["remoteJobId"]))
      reaper_observations.append({
        "gateAvailable": gate.try_acquire_exclusive(),
        "jobStatus": server._JOBS[job["remoteJobId"]]["status"],
        "runningIds": set(server._RUNNING_JOB_IDS.get("gpu0", set())),
        "durableStatus": durable_job["status"],
        "durableMessage": durable_job["message"]
      })
      if reaper_observations[-1]["gateAvailable"]:
        gate.release(shared=False)
      return [{"runtimeName": "comfyui", "state": "discharged"}]

    with patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "ensure_capacity_for_job", side_effect=check_capacity), \
         patch.object(server, "run_idle_runtime_reaper_once", side_effect=run_reaper), \
         patch.object(server, "capacity_poll_seconds", return_value=0.1):
      server.execute_registered_job(job["remoteJobId"], {
        "test-runtime": {"runtimeName": "test-runtime", "concurrencySafe": False},
        "comfyui": {"runtimeName": "comfyui", "deviceId": "gpu0"}
      })

    self.assertEqual(len(reaper_observations), 1)
    self.assertTrue(reaper_observations[0]["gateAvailable"])
    self.assertEqual(reaper_observations[0]["jobStatus"], "queued")
    self.assertNotIn(job["remoteJobId"], reaper_observations[0]["runningIds"])
    self.assertEqual(reaper_observations[0]["durableStatus"], "queued")
    self.assertEqual(reaper_observations[0]["durableMessage"], "waiting for GPU capacity")
    self.assertEqual(server._JOBS[job["remoteJobId"]]["status"], "success")
    self.assertEqual(server._JOBS[job["remoteJobId"]]["message"], "completed")
    self.assertFalse(gate.exclusive)

  def test_comfyui_job_completion_starts_a_fresh_idle_grace_period(self):
    job = {
      "remoteJobId": "job-comfy-idle-grace", "runtimeName": "comfyui",
      "profileName": "asr", "jobSpec": {"kind": "comfyui-hear"},
      "deviceId": "gpu0", "status": "queued", "message": "queued",
      "submittedAt": "now", "startedAt": "", "finishedAt": "",
      "forwarded": False
    }
    server._JOBS[job["remoteJobId"]] = job
    registry = {"comfyui": {
      "runtimeName": "comfyui", "activityProbe": "comfyui-queue"
    }}
    started_at = time.time()

    def fake_execute(_job, _registry, **callbacks):
      callbacks["on_capacity_ready"]()
      return {"message": "completed"}

    with patch.object(server, "execute_job", side_effect=fake_execute):
      server.execute_registered_job(job["remoteJobId"], registry)

    activity = server._RUNTIME_ACTIVITY["comfyui"]
    self.assertGreaterEqual(activity["idleSince"], started_at)
    self.assertTrue(activity["lastActivityAt"])
    self.assertEqual(server._JOBS[job["remoteJobId"]]["status"], "success")

  def test_execute_job_starts_external_jobs_for_usage_recording(self):
    # External runtimes return before the GPU capacity loop, so execute_job
    # must call on_capacity_ready itself; otherwise execution_started
    # stays None and the call-observation recorder never runs for offloads.
    started = []
    job = {
      "runtimeName": "commandcode", "profileName": "glimmer",
      "jobSpec": {"kind": "commandcode-chat",
                  "payload": {"model": "glimmer", "messages": []}},
    }
    with patch.object(server, "execute_commandcode_job",
                      return_value={"commandcodeModel": "deepseek/deepseek-v4.1-flash"}), \
         patch.object(server, "execute_codex_overflow_job",
                      return_value={"codexModel": "gpt-6-luna"}):
      server.execute_job(job, {}, on_capacity_ready=lambda: started.append("commandcode"))
      server.execute_job({**job, "runtimeName": "codex-overflow"},
                         {}, on_capacity_ready=lambda: started.append("codex-overflow"))
    self.assertEqual(started, ["commandcode", "codex-overflow"])

  def test_external_job_records_remote_model_usage(self):
    job = {
      "remoteJobId": "job-external-usage", "handleId": "handle-external-usage",
      "runtimeName": "commandcode", "profileName": "glimmer",
      "jobSpec": {"kind": "commandcode-chat", "payload": {
        "model": "glimmer", "messages": [{"role": "user", "content": "hi"}],
      }},
      "deviceId": "commandcode", "status": "queued", "message": "queued",
      "submittedAt": "now", "startedAt": "", "finishedAt": "",
      "forwarded": False
    }
    server._JOBS[job["remoteJobId"]] = job
    recorded = []
    fake_result = {
      "choices": [{"message": {"role": "assistant", "content": "pong"}}],
      "usage": {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290},
      "commandcodeModel": "deepseek/deepseek-v4.1-flash",
    }
    with patch.object(server, "execute_commandcode_job", return_value=fake_result), \
         patch.object(server, "record_runtime_call",
                      side_effect=lambda **kwargs: recorded.append(kwargs)), \
         patch.object(server, "persist_durable_job"):
      server.execute_registered_job(job["remoteJobId"], {})
    self.assertEqual(server._JOBS[job["remoteJobId"]]["status"], "success")
    self.assertEqual(len(recorded), 1)
    self.assertEqual(recorded[0]["runtime_name"], "commandcode")
    self.assertEqual(recorded[0]["model_name"], "deepseek/deepseek-v4.1-flash")
    self.assertEqual(recorded[0]["prompt_tokens"], 1234)
    self.assertEqual(recorded[0]["output_tokens"], 56)
    self.assertEqual(recorded[0]["outcome"], "success")


class StrataContextControlTests(unittest.TestCase):
  def registry(self):
    return {"strata": {
      "contextConfigPath": "/host/strata.json",
      "contextSystemdUnit": "strata.service",
      "contextAgentSocket": "/run/user/1000/strata-context.sock",
      "deviceId": "gpu0"
    }}

  def test_context_options_are_bounded_and_deduplicated(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_STRATA_CONTEXT_OPTIONS": "8192, 32768,32768,999999,not-a-size,65536"
    }, clear=False):
      self.assertEqual(server.strata_context_options(), [8192, 32768, 65536])

  def test_context_change_refuses_while_gpu_gate_is_busy(self):
    gate = server.DeviceExecutionGate()
    self.assertTrue(gate.try_acquire_exclusive())
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_CONTEXT_OPTIONS": "32768,65536"}), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "request_strata_json", return_value={"max_context": 32768, "loaded": False}):
      result = server.change_strata_context(65536, self.registry())
    self.assertTrue(result["busy"])
    self.assertEqual(result["contextLength"], 32768)
    gate.release(shared=False)

  def test_context_change_runs_managed_restart_under_gpu_gate(self):
    gate = server.DeviceExecutionGate()
    statuses = iter([
      {"max_context": 32768, "loaded": False},
      {"max_context": 32768, "loaded": False},
      {"max_context": 65536, "loaded": False}
    ])
    calls = []
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_STRATA_CONTEXT_OPTIONS": "32768,65536",
      "GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE": "test-housekeeper:latest"
    }), patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "request_strata_json", side_effect=lambda *args, **kwargs: next(statuses)), \
         patch.object(server, "run_docker", side_effect=lambda args, timeout_sec: calls.append((args, timeout_sec)) or {"success": True}):
      result = server.change_strata_context(65536, self.registry())
    self.assertTrue(result["changed"])
    self.assertEqual(result["contextLength"], 65536)
    self.assertEqual(len(calls), 1)
    self.assertIn("/service/strata_context_client.py", calls[0][0])
    self.assertIn("/run/pyash-strata-context-agent.sock", calls[0][0])
    self.assertIn("65536", calls[0][0])
    self.assertIn("/run/user/1000/strata-context.sock:/run/pyash-strata-context-agent.sock:rw", calls[0][0])
    self.assertFalse(gate.exclusive)

  def test_context_change_does_not_restart_with_strata_inflight(self):
    gate = server.DeviceExecutionGate()
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_CONTEXT_OPTIONS": "32768,65536"}), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "request_strata_json", return_value={
           "max_context": 32768, "loaded": True, "activity": {"in_flight": 1}
         }), patch.object(server, "run_docker") as run_docker:
      result = server.change_strata_context(65536, self.registry())
    self.assertTrue(result["busy"])
    run_docker.assert_not_called()
    self.assertFalse(gate.exclusive)

  def test_context_argument_replacement_preserves_other_profile_settings(self):
    args = ["--pack", "p", "--max-context", "32768", "--kv", "int8"]
    self.assertEqual(
      strata_helper.replace_context_argument(args, 65536),
      ["--pack", "p", "--max-context", "65536", "--kv", "int8"]
    )
    self.assertEqual(args[3], "32768")
    self.assertEqual(
      strata_helper.replace_context_argument(["--max-context=32768", "--vision"], 65536),
      ["--max-context=65536", "--vision"]
    )

  def test_profile_update_is_atomic_and_changes_only_context(self):
    with tempfile.TemporaryDirectory() as temp_dir:
      path = pathlib.Path(temp_dir) / "strata.json"
      original = {"port": 8081, "args": ["--pack", "p", "--max-context", "32768", "--kv", "int8"]}
      path.write_text(json.dumps(original), encoding="utf-8")
      path.chmod(0o640)
      before, mode, previous = strata_helper.update_profile(path, 65536)
      updated = json.loads(path.read_text(encoding="utf-8"))
      self.assertEqual(previous, 32768)
      self.assertEqual(mode, 0o640)
      self.assertEqual(updated["args"], ["--pack", "p", "--max-context", "65536", "--kv", "int8"])
      self.assertEqual(updated["port"], 8081)
      self.assertEqual(json.loads(before.decode("utf-8")), original)

  def test_context_argument_replacement_rejects_missing_or_ambiguous_profiles(self):
    with self.assertRaisesRegex(ValueError, "exactly one"):
      strata_helper.replace_context_argument(["--kv", "int8"], 65536)
    with self.assertRaisesRegex(ValueError, "exactly one"):
      strata_helper.replace_context_argument(["--max-context", "32768", "--max-context", "65536"], 8192)


class HousekeeperOllamaTests(unittest.TestCase):
  def setUp(self):
    self.original_pya_dir = os.environ.get("GPU_HOUSEKEEPER_PYA_DIR")
    self.observation_dir = tempfile.TemporaryDirectory()
    os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.observation_dir.name
    self.orig_parse_nvidia_smi = server.parse_nvidia_smi
    self.orig_capacity_plan_for_job = server.capacity_plan_for_job
    self.orig_local_execution_slot_busy = server.local_execution_slot_busy
    self.orig_parse_runtime_status = server.parse_runtime_status
    self.orig_runtime_action = server.runtime_action
    self.orig_request_ollama_json = server.request_ollama_json
    self.orig_ollama_model_catalog = server.ollama_model_catalog
    self.orig_request_strata_json = server.request_strata_json
    self.orig_ollama_model_status = server.ollama_running_model_status
    self.orig_memory_available_mb = server.memory_available_mb
    self.orig_container_disk_available_mb = server.container_disk_available_mb
    self.original_pull_env = os.environ.get("GPU_HOUSEKEEPER_ALLOW_MODEL_PULL")
    self.original_allowlist_env = os.environ.get("GPU_HOUSEKEEPER_MODEL_ALLOWLIST")
    self.original_guard_poll_env = os.environ.get("GPU_HOUSEKEEPER_OLLAMA_GPU_GUARD_POLL_SEC")
    self.original_watchdog_interval_env = os.environ.get("GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC")
    server._PROFILES.clear()
    server._JOBS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server.reset_ollama_model_catalog_cache()
    server.reset_strata_model_catalog_cache()

  def tearDown(self):
    if self.original_pya_dir is None:
      os.environ.pop("GPU_HOUSEKEEPER_PYA_DIR", None)
    else:
      os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.original_pya_dir
    self.observation_dir.cleanup()
    server.parse_nvidia_smi = self.orig_parse_nvidia_smi
    server.capacity_plan_for_job = self.orig_capacity_plan_for_job
    server.local_execution_slot_busy = self.orig_local_execution_slot_busy
    server.parse_runtime_status = self.orig_parse_runtime_status
    server.runtime_action = self.orig_runtime_action
    server.request_ollama_json = self.orig_request_ollama_json
    server.ollama_model_catalog = self.orig_ollama_model_catalog
    server.request_strata_json = self.orig_request_strata_json
    server.ollama_running_model_status = self.orig_ollama_model_status
    server.memory_available_mb = self.orig_memory_available_mb
    server.container_disk_available_mb = self.orig_container_disk_available_mb
    if self.original_pull_env is None:
      os.environ.pop("GPU_HOUSEKEEPER_ALLOW_MODEL_PULL", None)
    else:
      os.environ["GPU_HOUSEKEEPER_ALLOW_MODEL_PULL"] = self.original_pull_env
    if self.original_allowlist_env is None:
      os.environ.pop("GPU_HOUSEKEEPER_MODEL_ALLOWLIST", None)
    else:
      os.environ["GPU_HOUSEKEEPER_MODEL_ALLOWLIST"] = self.original_allowlist_env
    if self.original_guard_poll_env is None:
      os.environ.pop("GPU_HOUSEKEEPER_OLLAMA_GPU_GUARD_POLL_SEC", None)
    else:
      os.environ["GPU_HOUSEKEEPER_OLLAMA_GPU_GUARD_POLL_SEC"] = self.original_guard_poll_env
    if self.original_watchdog_interval_env is None:
      os.environ.pop("GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC", None)
    else:
      os.environ["GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC"] = self.original_watchdog_interval_env
    server.reset_ollama_model_catalog_cache()
    server.reset_strata_model_catalog_cache()
    server._PROFILES.clear()
    server._JOBS.clear()
    server._JOB_CANCEL_EVENTS.clear()

  def test_glimmer_stream_completes_normally_and_skips_precancelled_requests(self):
    calls = []
    chunks = []
    cancel = threading.Event()

    class Provider(server.BaseHTTPRequestHandler):
      def do_POST(self):
        calls.append(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

    with server.ThreadingHTTPServer(("127.0.0.1", 0), Provider) as provider:
      thread = threading.Thread(target=provider.serve_forever, daemon=True)
      thread.start()
      try:
        url = f"http://127.0.0.1:{provider.server_port}/v1/chat/completions"
        args = (url, b"{}", {}, 3, chunks.append, cancel)
        result = server.cancellable_llama_cpp_stream(*args)
        self.assertEqual(result["choices"][0]["message"]["content"], "hi")
        self.assertEqual(len(chunks), 1)
        cancel.set()
        with self.assertRaises(server.CancelledJobError):
          server.cancellable_llama_cpp_stream(*args)
        self.assertEqual(calls, [b"{}"])
      finally:
        provider.shutdown()
        thread.join(1)

  def test_glimmer_stream_cancel_disconnects_before_headers_and_between_chunks(self):
    for send_chunk in (False, True):
      with self.subTest(send_chunk=send_chunk):
        ready = threading.Event()
        disconnected = threading.Event()
        cancel = threading.Event()
        errors = []

        class Provider(server.BaseHTTPRequestHandler):
          def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if send_chunk:
              self.send_response(200)
              self.send_header("Content-Type", "text/event-stream")
              self.end_headers()
              self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            else:
              ready.set()
            self.connection.settimeout(4)
            if not self.connection.recv(1):
              disconnected.set()

        def run():
          server._JOB_CONTEXT.cancel_event = cancel
          server._JOB_CONTEXT.on_chunk = lambda chunk: ready.set()
          try:
            server.request_llama_cpp_json("/v1/chat/completions", {"stream": True},
              timeout_sec=3, runtime_entry={"containerName": "glimmer"})
          except Exception as err:
            errors.append(err)

        with server.ThreadingHTTPServer(("127.0.0.1", 0), Provider) as provider:
          thread = threading.Thread(target=provider.serve_forever, daemon=True)
          thread.start()
          worker = threading.Thread(target=run, daemon=True)
          try:
            with patch.object(server, "llama_cpp_runtime_url", return_value=f"http://127.0.0.1:{provider.server_port}"):
              worker.start()
              self.assertTrue(ready.wait(2))
              cancel.set()
              self.assertTrue(disconnected.wait(1))
              worker.join(1)
              self.assertFalse(worker.is_alive())
              self.assertEqual(len(errors), 1)
              self.assertIsInstance(errors[0], server.CancelledJobError)
          finally:
            provider.shutdown()
            worker.join(4)
            thread.join(1)

  def test_cancelled_ollama_request_closes_the_active_provider_socket(self):
    request_started = threading.Event()
    release_provider = threading.Event()
    errors = []

    class SlowProvider(server.BaseHTTPRequestHandler):
      def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        request_started.set()
        release_provider.wait(5)
        try:
          self.send_response(200)
          self.send_header("Content-Type", "application/json")
          self.end_headers()
          self.wfile.write(b'{"message":{"content":"late response"}}')
        except OSError:
          pass

      def log_message(self, _format, *_args):
        pass

    provider = server.ThreadingHTTPServer(("127.0.0.1", 0), SlowProvider)
    provider_thread = threading.Thread(target=provider.serve_forever, daemon=True)
    provider_thread.start()
    cancel_event = threading.Event()

    def make_request():
      try:
        server.request_ollama_json(
          "/api/chat",
          {"model": "test-model", "messages": []},
          timeout_sec=5,
          cancel_event=cancel_event,
        )
      except Exception as err:
        errors.append(err)

    request_thread = threading.Thread(target=make_request, daemon=True)
    try:
      with patch.object(server, "ollama_runtime_url", return_value=f"http://127.0.0.1:{provider.server_address[1]}"):
        request_thread.start()
        self.assertTrue(request_started.wait(2), "mock provider never received the request")
        cancel_event.set()
        request_thread.join(1)
      self.assertFalse(request_thread.is_alive(), "cancel did not interrupt the blocked Ollama request")
      self.assertEqual(len(errors), 1)
      self.assertIsInstance(errors[0], server.CancelledJobError)
    finally:
      release_provider.set()
      provider.shutdown()
      provider.server_close()
      provider_thread.join(timeout=2)

  def test_strata_catalog_reports_only_models_returned_by_managed_runtime(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "runtimeName": "strata", "status": "running", "loaded": False
    }
    def fake_request(pathname, payload=None, timeout_sec=30):
      calls.append((pathname, payload, timeout_sec))
      return {"object": "list", "data": [
        {"id": "qwen3.8-flash-next-coder-iq1_m", "object": "model"},
        {"id": "qwen3.8-flash-next-coder-iq1_m", "object": "model"}
      ]}
    server.request_strata_json = fake_request

    result = server.strata_model_catalog({"strata": {"runtimeName": "strata"}}, force=True)

    self.assertTrue(result["available"])
    self.assertEqual(result["models"], [{"name": "qwen3.8-flash-next-coder-iq1_m"}])
    self.assertFalse(result["runtime"]["loaded"])
    self.assertEqual(calls, [("/v1/models", None, 5)])

  def test_strata_catalog_fails_closed_when_runtime_is_not_running(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "runtimeName": "strata", "status": "stopped", "message": "not running"
    }
    server.request_strata_json = lambda *args, **kwargs: calls.append(args) or {"data": [{"id": "should-not-appear"}]}

    result = server.strata_model_catalog({"strata": {"runtimeName": "strata"}}, force=True)

    self.assertFalse(result["available"])
    self.assertEqual(result["models"], [])
    self.assertEqual(result["error"], "not running")
    self.assertEqual(calls, [])

  def test_submit_accepts_ollama_generate_and_chat_jobs(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 0, "vramFreeMb": 24576}]
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "stopped", "gpuExpected": True, "gpuObserved": None
    }
    server.ollama_model_catalog = lambda force=False: {
      "available": True,
      "models": [{"name": "qwen-test", "size": 1_000_000_000}],
    }
    generate = server.submit_job({
      "handleId": "handle-one",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hi"}}
    })
    chat = server.submit_job({
      "handleId": "handle-two",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "ollama-chat", "payload": {"model": "qwen-test", "messages": []}}
    })
    ensure = server.submit_job({
      "handleId": "handle-ensure",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {
        "kind": "ollama-ensure-model",
        "resourceRequest": {"vramRequiredMb": 7000},
        "payload": {"model": "qwen-test", "pullIfMissing": False}
      }
    })
    bad = server.submit_job({
      "handleId": "handle-three",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "sleep"}
    })

    self.assertTrue(generate["accepted"])
    self.assertTrue(chat["accepted"])
    self.assertTrue(ensure["accepted"])
    self.assertFalse(bad["accepted"])

  def test_ensure_model_reports_an_installed_exact_tag_without_pulling(self):
    model = "qwen3.5:9b"
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 100, "vramFreeMb": 12188}]
    }
    calls = []

    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload))
      if pathname == "/api/ps":
        return {"models": []}
      if pathname == "/api/tags":
        return {"models": [{"name": model, "digest": "sha256:test", "size": 1000}]}
      raise AssertionError(pathname)

    server.request_ollama_json = fake_request
    result = server.execute_ollama_ensure_model({
      "runtimeName": "ollama",
      "profileName": model,
      "dischargeAllowed": False,
      "jobSpec": {
        "kind": "ollama-ensure-model",
        "resourceRequest": {"vramRequiredMb": 7000},
        "payload": {"model": model, "pullIfMissing": False}
      }
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(result["state"], "available")
    self.assertFalse(result["pulled"])
    self.assertEqual(result["metadata"]["name"], model)
    self.assertEqual([item[0] for item in calls], ["/api/ps", "/api/tags"])

  def test_ensure_model_reports_missing_tag_without_pull_budget_requirements(self):
    model = "missing-model:latest"
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 100, "vramFreeMb": 12188}]
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: (
      {"models": []} if pathname in {"/api/ps", "/api/tags"} else AssertionError(pathname)
    )
    result = server.execute_ollama_ensure_model({
      "runtimeName": "ollama",
      "profileName": model,
      "dischargeAllowed": False,
      "jobSpec": {
        "kind": "ollama-ensure-model",
        "resourceRequest": {"vramRequiredMb": 7000},
        "payload": {"model": model, "pullIfMissing": False}
      }
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(result["state"], "not-installed")
    self.assertFalse(result["available"])

  def test_ensure_model_pulls_only_the_allowlisted_exact_tag_with_storage_checks(self):
    model = "qwen3.5:9b"
    catalogs = iter([
      {"available": True, "models": []},
      {"available": True, "models": [{"name": model, "digest": "sha256:pulled", "size": 1234}]}
    ])
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 100, "vramFreeMb": 12188}]
    }
    server.ollama_model_catalog = lambda force=False: next(catalogs)
    server.memory_available_mb = lambda: {"available": True, "availableMb": 16000, "totalMb": 64000}
    server.container_disk_available_mb = lambda _container, path_name: {
      "available": True, "availableMb": 100000, "path": path_name
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: (
      calls.append((pathname, payload)) or ({"models": []} if pathname == "/api/ps" else {"status": "success"})
    )
    os.environ["GPU_HOUSEKEEPER_ALLOW_MODEL_PULL"] = "true"
    os.environ["GPU_HOUSEKEEPER_MODEL_ALLOWLIST"] = model
    result = server.execute_ollama_ensure_model({
      "runtimeName": "ollama",
      "profileName": model,
      "dischargeAllowed": False,
      "jobSpec": {
        "kind": "ollama-ensure-model",
        "resourceRequest": {"vramRequiredMb": 7000, "ramRequiredMb": 8000, "diskRequiredMb": 5000},
        "payload": {"model": model, "pullIfMissing": True}
      }
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True, "containerName": "ollama"}})

    self.assertEqual(result["state"], "available")
    self.assertTrue(result["pulled"])
    self.assertEqual(calls[1][0], "/api/pull")
    self.assertEqual(calls[1][1], {"name": model, "stream": False})

  def test_wildcard_pull_uses_model_size_buffer_and_blocks_low_disk(self):
    model = "hf.co/prometheus-eval/prometheus-7b-v2.0-GGUF:Q4_K_M"
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.ollama_running_model_status = lambda: {"available": True, "models": []}
    server.ollama_model_catalog = lambda force=False: {"available": True, "models": []}
    server.memory_available_mb = lambda: {"available": True, "availableMb": 4096, "totalMb": 16384}
    server.container_disk_available_mb = lambda _container, path_name: {
      "available": True, "availableMb": 5208, "path": path_name
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: (
      calls.append((pathname, payload)) or {"models": []}
    )
    with patch.object(server, "ensure_capacity_for_job", return_value={"decision": "fits"}) as capacity_check, patch.dict(
      os.environ,
      {"GPU_HOUSEKEEPER_ALLOW_MODEL_PULL": "true", "GPU_HOUSEKEEPER_MODEL_ALLOWLIST": "*"}
    ):
      result = server.execute_ollama_ensure_model({
        "runtimeName": "ollama",
        "profileName": model,
        "dischargeAllowed": False,
        "jobSpec": {
          "kind": "ollama-ensure-model",
          "resourceRequest": {"vramRequiredMb": 6120, "modelSizeEstimateMb": 4167},
          "payload": {"model": model, "pullIfMissing": True}
        }
      }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True, "containerName": "ollama"}})

    self.assertEqual(result["state"], "insufficient-capacity")
    self.assertEqual(result["resources"]["disk"]["requiredMb"], 5209)
    self.assertEqual(result["resources"]["disk"]["bufferMb"], 1042)
    self.assertEqual(result["resources"]["ram"]["requiredMb"], 2048)
    capacity_check.assert_not_called()
    self.assertNotIn(("/api/pull", {"name": model, "stream": False}), calls)

  def test_wildcard_pull_succeeds_when_buffered_model_size_fits(self):
    model = "hf.co/prometheus-eval/prometheus-7b-v2.0-GGUF:Q4_K_M"
    catalogs = iter([
      {"available": True, "models": []},
      {"available": True, "models": [{"name": model, "digest": "sha256:pulled", "size": 4_368_440_200}]}
    ])
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.ollama_running_model_status = lambda: {"available": True, "models": []}
    server.ollama_model_catalog = lambda force=False: next(catalogs)
    server.memory_available_mb = lambda: {"available": True, "availableMb": 4096, "totalMb": 16384}
    server.container_disk_available_mb = lambda _container, path_name: {
      "available": True, "availableMb": 5209, "path": path_name
    }
    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload))
      if pathname == "/api/ps":
        return {"models": []}
      if pathname == "/api/pull":
        return {"status": "success"}
      raise AssertionError(pathname)
    server.request_ollama_json = fake_request
    with patch.object(server, "ensure_capacity_for_job", return_value={"decision": "fits"}), patch.dict(
      os.environ,
      {"GPU_HOUSEKEEPER_ALLOW_MODEL_PULL": "true", "GPU_HOUSEKEEPER_MODEL_ALLOWLIST": "*"}
    ):
      result = server.execute_ollama_ensure_model({
        "runtimeName": "ollama",
        "profileName": model,
        "dischargeAllowed": False,
        "jobSpec": {
          "kind": "ollama-ensure-model",
          "resourceRequest": {"vramRequiredMb": 6120, "modelSizeEstimateMb": 4167},
          "payload": {"model": model, "pullIfMissing": True}
        }
      }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True, "containerName": "ollama"}})

    self.assertEqual(result["state"], "available")
    self.assertTrue(result["pulled"])
    self.assertEqual(result["resources"]["disk"]["requiredMb"], 5209)
    self.assertEqual(calls[-1], ("/api/pull", {"name": model, "stream": False}))

  def test_wildcard_model_allowlist_still_requires_pull_opt_in(self):
    model = "some-unlisted-model:Q4_K_M"
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_ALLOW_MODEL_PULL": "true",
      "GPU_HOUSEKEEPER_MODEL_ALLOWLIST": "*"
    }):
      self.assertTrue(server.ollama_model_pull_allowed(model))
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_ALLOW_MODEL_PULL": "false",
      "GPU_HOUSEKEEPER_MODEL_ALLOWLIST": "*"
    }):
      self.assertFalse(server.ollama_model_pull_allowed(model))

  def test_ensure_model_reports_insufficient_vram(self):
    model = "large-model:latest"
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 12000, "vramFreeMb": 288}]
    }
    server.ollama_model_catalog = lambda force=False: {
      "available": True, "models": [{"name": model}]
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: {"models": []}
    result = server.execute_ollama_ensure_model({
      "runtimeName": "ollama",
      "profileName": model,
      "dischargeAllowed": False,
      "jobSpec": {
        "kind": "ollama-ensure-model",
        "resourceRequest": {"vramRequiredMb": 7000},
        "payload": {"model": model, "pullIfMissing": False}
      }
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(result["state"], "insufficient-capacity")
    self.assertIn("discharge is disabled", result["reason"])

  def test_zero_keep_alive_marks_ollama_profile_not_loaded(self):
    model = "qwen3.5:9b"
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: (
      {"models": [{"name": model, "size": 1000, "size_vram": 1000}]} if pathname == "/api/ps" else {"response": "ok"}
    )
    result = server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": model,
      "jobSpec": {
        "kind": "ollama-generate",
        "payload": {"model": model, "prompt": "probe", "keep_alive": 0}
      }
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(result, {"response": "ok"})
    self.assertFalse(server._PROFILES[model]["loaded"])

  def test_cold_model_is_gpu_verified_before_real_prompt_is_sent(self):
    model = "qwen3.5:9b"
    loaded = {"gpu": False}
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      if pathname == "/api/ps":
        models = [{
          "name": model, "size": 6000, "size_vram": 6000
        }] if loaded["gpu"] else []
        return {"available": True, "models": models}
      calls.append(dict(payload))
      if payload.get("prompt") == "":
        self.assertEqual(payload.get("keep_alive"), 300)
        loaded["gpu"] = True
        return {"response": "", "load_duration": 12_500_000_000}
      self.assertTrue(loaded["gpu"], "real prompt must wait for verified GPU residency")
      return {"response": "answer"}

    server.request_ollama_json = fake_request
    result = server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": model,
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": model, "prompt": "teach this"}}
    }, {"ollama": {
      "runtimeName": "ollama", "gpuExpected": True, "defaultContextLength": 8192
    }})

    self.assertEqual(result, {"response": "answer"})
    self.assertEqual([payload["prompt"] for payload in calls], ["", "teach this"])
    self.assertEqual(calls[0]["options"]["num_ctx"], 8192)
    self.assertEqual(calls[1]["options"]["num_ctx"], 8192)
    observations = server.model_loading_observations()
    self.assertEqual(len(observations), 1)
    self.assertEqual(observations[0]["runtime name"], "ollama")
    self.assertEqual(observations[0]["model name"], model)
    self.assertEqual(observations[0]["loading seconds"], 12.5)
    self.assertEqual(observations[0]["load source"], "ollama load_duration")

  def test_cold_gpu_verified_model_can_unload_after_fast_zero_keep_alive_inference(self):
    model = "qwen3.5:9b"
    loaded = {"gpu": False}
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      if pathname == "/api/ps":
        models = [{
          "name": model, "size": 6000, "size_vram": 6000
        }] if loaded["gpu"] else []
        return {"available": True, "models": models}
      calls.append((pathname, dict(payload or {})))
      if pathname == "/api/generate" and payload.get("prompt") == "":
        loaded["gpu"] = True
        return {"response": "", "load_duration": 12_500_000_000}
      if pathname == "/api/generate" and payload.get("prompt") == "quick answer":
        self.assertTrue(loaded["gpu"], "real prompt must start after GPU residency is verified")
        loaded["gpu"] = False
        return {"response": "answer"}
      return {"models": []}

    server.request_ollama_json = fake_request
    result = server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": model,
      "jobSpec": {
        "kind": "ollama-generate",
        "payload": {"model": model, "prompt": "quick answer", "keep_alive": 0}
      }
    }, {"ollama": {
      "runtimeName": "ollama", "gpuExpected": True, "defaultContextLength": 8192
    }})

    self.assertEqual(result, {"response": "answer"})
    self.assertEqual([payload.get("prompt") for _, payload in calls[:2]], ["", "quick answer"])
    self.assertFalse(server._PROFILES[model]["loaded"])

  def test_configured_default_context_preserves_explicit_job_context(self):
    spec = {"payload": {"model": "qwen3.5:9b", "options": {"temperature": 0.2}}}
    defaulted = server.normalize_ollama_payload(spec, "qwen3.5:9b", 8192)
    explicit = server.normalize_ollama_payload({
      "payload": {
        "model": "qwen3.5:9b",
        "options": {"temperature": 0.2, "num_ctx": 4096}
      }
    }, "qwen3.5:9b", 8192)
    self.assertEqual(defaulted["options"], {"temperature": 0.2, "num_ctx": 8192})
    self.assertEqual(explicit["options"]["num_ctx"], 4096)

  def test_cold_cpu_model_is_restarted_without_sending_real_prompt(self):
    actions = []
    model = "qwen3.5:9b"
    loaded = {"cpu": False}
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      if pathname == "/api/ps":
        models = [{
          "name": model, "size": 6000, "size_vram": 0
        }] if loaded["cpu"] else []
        return {"available": True, "models": models}
      calls.append(dict(payload))
      if payload.get("prompt") == "":
        loaded["cpu"] = True
        return {"response": ""}
      self.fail("real prompt was sent before GPU residency was verified")

    server.request_ollama_json = fake_request
    server.runtime_action = lambda _registry, runtime_name, action: actions.append((runtime_name, action)) or {"success": True}

    with self.assertRaisesRegex(RuntimeError, "cold-loaded CPU/partial-offload model"):
      server.execute_ollama_job({
        "runtimeName": "ollama",
        "profileName": model,
        "jobSpec": {"kind": "ollama-generate", "payload": {"model": model, "prompt": "teach this"}}
      }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual([payload["prompt"] for payload in calls], [""])
    self.assertEqual(actions, [("ollama", "restartAction")])

  def test_ollama_execution_preserves_other_gpu_resident_models(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload))
      if pathname == "/api/ps":
        return {"models": [
          {"name": "old-model", "size": 1000, "size_vram": 1000},
          {"name": "qwen-test", "size": 1000, "size_vram": 1000}
        ]}
      if pathname == "/api/generate":
        self.assertEqual(payload.get("model"), "qwen-test")
        self.assertEqual(payload.get("keep_alive"), 300)
        return {"response": "ok"}
      raise AssertionError(pathname)

    server.request_ollama_json = fake_request
    result = server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hi"}}
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(result, {"response": "ok"})
    generation_calls = [payload for pathname, payload in calls if pathname == "/api/generate"]
    self.assertEqual(len(generation_calls), 1)
    self.assertEqual(generation_calls[0]["model"], "qwen-test")
    self.assertFalse(any(payload.get("keep_alive") == 0 for payload in generation_calls))
    self.assertTrue(server._PROFILES["old-model"]["loaded"])
    self.assertTrue(server._PROFILES["qwen-test"]["loaded"])

  def test_warm_target_profile_is_admitted_when_vram_is_full(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24000, "vramFreeMb": 576}],
    }
    server._PROFILES["qwen-test"] = {
      "profileName": "qwen-test",
      "runtimeName": "ollama",
      "loaded": True,
    }
    plan = server.capacity_plan_for_job({
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {
        "kind": "ollama-chat",
        "resourceRequest": {"vramRequiredMb": 12000},
        "payload": {"model": "qwen-test", "messages": []},
      },
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})
    self.assertEqual(plan["decision"], "fits")
    self.assertTrue(plan["targetProfileLoaded"])

  def test_host_pinned_glimmer_job_reuses_loaded_runtime_model(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 16809, "vramFreeMb": 7316}],
    }
    entry = {"runtimeName": "glimmer", "openaiModelId": "muse-glimmer"}
    job = {
      "runtimeName": "glimmer",
      "profileName": "glimmer-mriczo",
      "jobSpec": {
        "kind": "glimmer-chat",
        "resourceRequest": {"vramRequiredMb": 10000},
        "payload": {"model": "glimmer-mriczo", "messages": []},
      },
    }
    with patch.object(server, "llama_cpp_model_names", return_value=["muse-glimmer"]):
      plan = server.capacity_plan_for_job(job, {"glimmer": entry})
    self.assertEqual(plan["decision"], "fits")
    self.assertTrue(plan["targetProfileLoaded"])

  def test_loaded_external_strata_target_is_admitted_after_housekeeper_restart(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24000, "vramFreeMb": 576}],
    }
    server.request_strata_json = lambda pathname, payload=None, timeout_sec=30: {
      "service": "strata", "loaded": True
    }
    plan = server.capacity_plan_for_job({
      "runtimeName": "strata",
      "profileName": "qwen3.8-flash-next-coder-iq1_m",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 20000},
        "payload": {"model": "qwen3.8-flash-next-coder-iq1_m", "messages": []},
      },
    }, {
      "strata": {"runtimeName": "strata", "dischargeKind": "strata"},
      "ollama": {"runtimeName": "ollama", "dischargeKind": "ollama"},
    })
    self.assertEqual(plan["decision"], "fits")
    self.assertTrue(plan["targetProfileLoaded"])

  def test_strata_job_reuses_admission_status_for_readiness_and_inference(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24000, "vramFreeMb": 576}],
    }
    entry = {"runtimeName": "strata", "dischargeKind": "strata"}
    registry = {"strata": entry}
    calls = []

    def fake_request(pathname, payload=None, timeout_sec=30):
      calls.append(pathname)
      if pathname == "/v1/status":
        return {"service": "strata", "status": "running", "loaded": True}
      return {"choices": [{"message": {"content": "warm reply"}}]}

    previous_cache = getattr(server._JOB_CONTEXT, "strata_status_cache", None)
    server._JOB_CONTEXT.strata_status_cache = {}
    server.request_strata_json = fake_request
    try:
      result = server.execute_job({
        "runtimeName": "strata",
        "profileName": "warm-strata-test",
        "jobSpec": {
          "kind": "strata-chat",
          "resourceRequest": {"vramRequiredMb": 20000},
          "payload": {"model": "warm-strata-test", "messages": []},
        },
      }, registry)
    finally:
      if previous_cache is None:
        del server._JOB_CONTEXT.strata_status_cache
      else:
        server._JOB_CONTEXT.strata_status_cache = previous_cache

    self.assertEqual(result["choices"][0]["message"]["content"], "warm reply")
    self.assertEqual(calls.count("/v1/status"), 1)
    self.assertEqual(calls.count("/v1/chat/completions"), 1)

  def test_stale_strata_profile_is_reconciled_against_provider_status(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24000, "vramFreeMb": 576}],
    }
    server.managed_gpu_processes = lambda _registry: {
      "available": True, "runtimes": {"strata": {"usedMemoryMb": 0}}, "unmanagedProcesses": []
    }
    server.request_strata_json = lambda pathname, payload=None, timeout_sec=30: {
      "service": "strata", "loaded": False
    }
    profile_name = "stale-strata-profile-test"
    server._PROFILES[profile_name] = {
      "profileName": profile_name, "runtimeName": "strata", "loaded": True
    }

    plan = server.capacity_plan_for_job({
      "runtimeName": "strata",
      "profileName": profile_name,
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 20000},
        "payload": {"model": profile_name, "messages": []},
      },
    }, {"strata": {"runtimeName": "strata", "dischargeKind": "strata"}})

    self.assertEqual(plan["decision"], "insufficient")
    self.assertFalse(plan.get("targetProfileLoaded", False))

  def test_ollama_residency_probe_distinguishes_cpu_from_gpu_models(self):
    server.request_ollama_json = lambda *_args, **_kwargs: {
      "models": [
        {"name": "cpu-model", "size": 1000, "size_vram": 0},
        {"name": "partial-model", "size": 1000, "size_vram": 950},
        {"name": "gpu-model", "size": 1000, "size_vram": 1000, "context_length": 32768},
        {"name": "unknown-size-model", "size": 0, "size_vram": 900}
      ]
    }
    report = server.ollama_running_model_status()
    server.sync_ollama_profiles(report["models"])

    self.assertTrue(server.ollama_model_residency("cpu-model", report["models"])["loaded"])
    self.assertFalse(server.ollama_model_residency("cpu-model", report["models"])["gpuResident"])
    self.assertFalse(server.ollama_model_residency("partial-model", report["models"])["gpuResident"])
    self.assertTrue(server.ollama_model_residency("gpu-model", report["models"])["gpuResident"])
    self.assertFalse(server.ollama_model_residency("unknown-size-model", report["models"])["gpuResident"])
    self.assertFalse(server._PROFILES["cpu-model"]["loaded"])
    self.assertFalse(server._PROFILES["partial-model"]["loaded"])
    self.assertTrue(server._PROFILES["gpu-model"]["loaded"])
    self.assertEqual(server.ollama_model_residency("gpu-model", report["models"])["contextLength"], 32768)

  def test_single_resident_ollama_model_reports_full_process_vram(self):
    residency = {
      "available": True,
      "models": [{"name": "qwen3.5:9b", "gpuResident": True, "sizeVram": 6_618_370_538}],
    }
    processes = {
      "available": True,
      "runtimes": {"ollama": {
        "usedMemoryMb": 7656,
        "processes": [{"pid": 194212, "processName": "llama-server", "usedMemoryMb": 7656}],
      }},
    }

    annotated = server.annotate_ollama_process_vram(residency, processes, "nvidia-cuda")

    self.assertEqual(annotated["models"][0]["processVramMb"], 7656)
    self.assertEqual(annotated["models"][0]["processVramSource"], "nvidia-smi-compute-processes")
    self.assertNotIn("processVramMb", residency["models"][0])

  def test_multiple_resident_ollama_models_keep_process_vram_unattributed(self):
    residency = {"available": True, "models": [
      {"name": "model-a", "gpuResident": True},
      {"name": "model-b", "gpuResident": True},
    ]}
    processes = {"runtimes": {"ollama": {"usedMemoryMb": 9000, "processes": [{"pid": 1}]}}}

    annotated = server.annotate_ollama_process_vram(residency, processes, "nvidia-cuda")

    self.assertTrue(all("processVramMb" not in model for model in annotated["models"]))

  def test_cpu_resident_model_restarts_ollama_before_request_is_sent(self):
    actions = []
    requests = []
    model = "qwen3.5:9b"
    server.parse_runtime_status = lambda _entry: {"status": "running", "gpuExpected": True, "gpuObserved": True}
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{
        "name": model, "size": 6000, "sizeVram": 0,
        "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]
    }
    server.runtime_action = lambda _registry, runtime_name, action: actions.append((runtime_name, action)) or {"success": True}
    server.request_ollama_json = lambda *args, **kwargs: requests.append((args, kwargs)) or {}

    with self.assertRaisesRegex(RuntimeError, "refused CPU/partial-offload model before inference"):
      server.execute_ollama_job({
        "runtimeName": "ollama",
        "profileName": model,
        "jobSpec": {"kind": "ollama-generate", "payload": {"model": model, "prompt": "must not run"}}
      }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(actions, [("ollama", "restartAction")])
    self.assertEqual(requests, [])

  def test_watchdog_defaults_to_five_minutes_and_interval_is_configurable(self):
    os.environ.pop("GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC", None)
    self.assertEqual(server.ollama_gpu_watchdog_interval_seconds(), 300)
    os.environ["GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC"] = "12"
    self.assertEqual(server.ollama_gpu_watchdog_interval_seconds(), 12)

  def test_periodic_residency_audit_restarts_idle_cpu_resident_model(self):
    actions = []
    model = "qwen3.5:9b"
    server.parse_runtime_status = lambda _entry: {"status": "running"}
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{
        "name": model, "size": 6000, "sizeVram": 0,
        "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]
    }
    server.runtime_action = lambda _registry, runtime_name, action: actions.append((runtime_name, action)) or {"success": True}

    result = server.audit_ollama_gpu_residency({"ollama": {"gpuExpected": True}})

    self.assertTrue(result["restarted"])
    self.assertEqual(result["model"], model)
    self.assertEqual(actions, [("ollama", "restartAction")])
    self.assertFalse(server._PROFILES[model]["gpuResident"])

  def test_periodic_residency_audit_keeps_gpu_resident_model_running(self):
    actions = []
    server.parse_runtime_status = lambda _entry: {"status": "running"}
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{
        "name": "gpu-model", "size": 6000, "sizeVram": 6000,
        "loaded": True, "gpuResident": True,
        "reason": "model weights are resident on GPU"
      }]
    }
    server.runtime_action = lambda *_args: actions.append(_args) or {"success": True}

    result = server.audit_ollama_gpu_residency({"ollama": {"gpuExpected": True}})

    self.assertTrue(result["checked"])
    self.assertFalse(result["restarted"])
    self.assertEqual(actions, [])

  def test_periodic_residency_audit_reports_failed_ollama_restart(self):
    model = "cpu-model"
    server.parse_runtime_status = lambda _entry: {"status": "running"}
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{
        "name": model, "size": 6000, "sizeVram": 0,
        "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]
    }
    server.runtime_action = lambda *_args: {"success": False, "message": "docker socket unavailable"}

    result = server.audit_ollama_gpu_residency({"ollama": {"gpuExpected": True}})

    self.assertFalse(result["restarted"])
    self.assertEqual(result["restartError"], "docker socket unavailable")
    self.assertTrue(server._PROFILES[model]["loaded"])
    self.assertIn("restart failed", server._PROFILES[model]["gpuResidencyReason"])

  def test_mid_inference_cpu_fallback_restarts_ollama(self):
    actions = []
    request_started = threading.Event()
    release_request = threading.Event()
    model = "qwen3.5:9b"
    reports = iter([
      {"available": True, "models": []},
      {"available": True, "models": [{
        "name": model, "size": 6000, "sizeVram": 0,
        "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]},
      {"available": True, "models": [{
        "name": model, "size": 6000, "sizeVram": 0,
        "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]}
    ])
    server.parse_runtime_status = lambda _entry: {"status": "running", "gpuExpected": True, "gpuObserved": True}
    server.ollama_running_model_status = lambda: next(reports, {
      "available": True,
      "models": [{
        "name": model, "size": 6000, "sizeVram": 0,
        "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]
    })

    def fake_action(_registry, runtime_name, action):
      actions.append((runtime_name, action))
      release_request.set()
      return {"success": True}

    def fake_request(pathname, _payload=None, timeout_sec=600):
      self.assertEqual(pathname, "/api/generate")
      request_started.set()
      release_request.wait(2)
      return {"response": "should be discarded"}

    server.runtime_action = fake_action
    server.request_ollama_json = fake_request
    os.environ["GPU_HOUSEKEEPER_OLLAMA_GPU_GUARD_POLL_SEC"] = "0.05"

    with self.assertRaisesRegex(RuntimeError, r"GPU guard rejected CPU/partial-offload inference \(Ollama restarted\)"):
      server.guarded_ollama_request(
        "/api/generate",
        {"model": model, "prompt": "stop if CPU"},
        model,
        {"ollama": {"runtimeName": "ollama", "gpuExpected": True}},
        timeout_sec=60,
        already_gpu_resident=True
      )

    self.assertTrue(request_started.is_set())
    self.assertEqual(actions, [("ollama", "restartAction")])

  def test_mid_inference_transient_zero_vram_report_does_not_restart_ollama(self):
    actions = []
    request_started = threading.Event()
    release_request = threading.Event()
    model = "qwen3.5:9b"
    gpu_model = {
      "name": model, "size": 6000, "sizeVram": 6000,
      "loaded": True, "gpuResident": True,
      "reason": "model weights are resident on GPU"
    }
    cpu_model = {
      "name": model, "size": 6000, "sizeVram": 0,
      "loaded": True, "gpuResident": False,
      "reason": "Ollama loaded the model without GPU VRAM"
    }
    reports = iter([
      {"available": True, "models": [gpu_model]},
      {"available": True, "models": [cpu_model]},
      {"available": True, "models": [gpu_model]}
    ])
    status_calls = {"count": 0}
    server.parse_runtime_status = lambda _entry: {"status": "running", "gpuExpected": True, "gpuObserved": True}

    def model_status():
      status_calls["count"] += 1
      report = next(reports, {"available": True, "models": [gpu_model]})
      if status_calls["count"] >= 3:
        release_request.set()
      return report

    def fake_request(pathname, _payload=None, timeout_sec=600):
      self.assertEqual(pathname, "/api/generate")
      request_started.set()
      self.assertTrue(release_request.wait(2))
      return {"response": "GPU recovered"}

    server.ollama_running_model_status = model_status
    server.runtime_action = lambda _registry, runtime_name, action: actions.append((runtime_name, action)) or {"success": True}
    server.request_ollama_json = fake_request
    os.environ["GPU_HOUSEKEEPER_OLLAMA_GPU_GUARD_POLL_SEC"] = "0.05"

    result = server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": model,
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": model, "prompt": "hello"}}
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertTrue(request_started.is_set())
    self.assertEqual(result["response"], "GPU recovered")
    self.assertEqual(actions, [])

  def test_stopped_runtime_triggers_begin_before_ollama_job(self):
    actions = []
    statuses = iter([
      {"status": "exited", "gpuExpected": True, "gpuObserved": True},
      {"status": "running", "gpuExpected": True, "gpuObserved": True}
    ])
    server.parse_runtime_status = lambda _entry: next(statuses)

    def fake_action(_registry, runtime_name, action_key):
      actions.append((runtime_name, action_key))
      return {"success": True, "status": "running", "message": "started"}

    server.runtime_action = fake_action
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: (
      {"models": [{"name": "qwen-test", "size": 1000, "size_vram": 1000}]} if pathname == "/api/ps" else {"response": "ok"}
    )

    server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hi"}}
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(actions, [("ollama", "beginAction")])

  def test_gpu_not_observed_triggers_restart_before_ollama_job(self):
    actions = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": False
    }
    server.runtime_action = lambda _registry, runtime_name, action_key: actions.append((runtime_name, action_key)) or {
      "success": True,
      "status": "running",
      "message": "restarted"
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600: (
      {"models": [{"name": "qwen-test", "size": 1000, "size_vram": 1000}]} if pathname == "/api/ps" else {"response": "ok"}
    )

    server.execute_ollama_job({
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hi"}}
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(actions, [("ollama", "restartAction")])

  def test_job_status_returns_result_and_error_shapes(self):
    server._JOBS["ok"] = {
      "status": "success",
      "message": "completed",
      "result": {"response": "ok"},
      "error": None,
      "startedAt": "start",
      "finishedAt": "finish"
    }
    server._JOBS["fail"] = {
      "status": "fail",
      "message": "boom",
      "result": None,
      "error": {"message": "boom"},
      "startedAt": "start",
      "finishedAt": "finish"
    }

    self.assertEqual(server.job_status("ok")["result"], {"response": "ok"})
    self.assertEqual(server.job_status("fail")["error"], {"message": "boom"})

  def test_registered_job_executes_without_housekeeper_backlog(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 0, "vramFreeMb": 24576}]
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }
    server.request_ollama_json = lambda pathname, payload=None, timeout_sec=600, cancel_event=None: (
      {"models": [{"name": "qwen-test", "size": 1000, "size_vram": 1000}]} if pathname == "/api/ps" else {"response": "ok"}
    )
    server.ollama_model_catalog = lambda force=False: {
      "available": True,
      "models": [{"name": "qwen-test", "size": 1_000_000_000}],
    }

    submitted = server.submit_job({
      "handleId": "handle-direct",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hi"}}
    })

    self.assertTrue(submitted["accepted"])
    self.assertEqual(server.queue_depth(), 1)
    server.execute_registered_job(submitted["remoteJobId"], {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    status = server.job_status(submitted["remoteJobId"])
    self.assertEqual(status["status"], "success")
    self.assertEqual(status["result"], {"response": "ok"})
    self.assertEqual(server.queue_depth(), 0)

  def test_start_registered_job_returns_without_waiting_for_execution(self):
    started = []
    original = server.execute_registered_job
    with server._LOCK:
      server._JOBS["job-background"] = {
        "remoteJobId": "job-background",
        "runtimeName": "ollama",
        "status": "queued",
        "forwarded": False
      }
    try:
      def fake_execute(remote_job_id, runtime_registry):
        started.append((remote_job_id, runtime_registry))

      server.execute_registered_job = fake_execute
      server.start_registered_job("job-background", {"ollama": {}})
      for _ in range(100):
        if started:
          break
        time.sleep(0.001)
      self.assertEqual(started, [("job-background", {"ollama": {}})])
    finally:
      server.execute_registered_job = original
      with server._LOCK:
        server._JOBS.pop("job-background", None)

  def test_registered_jobs_on_different_devices_run_in_parallel(self):
    original_execute_job = server.execute_job
    started = threading.Event()
    both_started = threading.Event()
    counter_lock = threading.Lock()
    active = 0

    def fake_execute(job, _runtime_registry, **callbacks):
      nonlocal active
      callbacks["on_capacity_ready"]()
      with counter_lock:
        active += 1
        if active == 2:
          both_started.set()
      started.set()
      both_started.wait(1)
      with counter_lock:
        active -= 1
      return {"device": job["deviceId"]}

    try:
      server.execute_job = fake_execute
      server._JOBS.update({
        "parallel-one": {
          "remoteJobId": "parallel-one", "runtimeName": "test", "profileName": "one",
          "deviceId": "gpu-0", "status": "queued", "forwarded": False
        },
        "parallel-two": {
          "remoteJobId": "parallel-two", "runtimeName": "test", "profileName": "two",
          "deviceId": "gpu-1", "status": "queued", "forwarded": False
        }
      })
      registry = {"test": {"runtimeName": "test", "concurrencySafe": False}}
      server.start_registered_job("parallel-one", registry)
      server.start_registered_job("parallel-two", registry)
      self.assertTrue(both_started.wait(1))
      for _ in range(100):
        if all(server._JOBS[item]["status"] == "success" for item in ("parallel-one", "parallel-two")):
          break
        time.sleep(0.01)
      self.assertEqual(server._JOBS["parallel-one"]["status"], "success")
      self.assertEqual(server._JOBS["parallel-two"]["status"], "success")
    finally:
      server.execute_job = original_execute_job
      server._JOBS.clear()
      server._RUNNING_JOB_IDS.clear()
      server.state._RUNNING_JOB_ID = None

  def test_same_device_overlap_requires_concurrency_safe_runtime(self):
    server._JOBS["safe-running"] = {
      "remoteJobId": "safe-running", "runtimeName": "safe", "profileName": "one",
      "deviceId": "gpu-0", "status": "running", "forwarded": False,
      "jobSpec": {"resourceRequest": {"vramRequiredMb": 4000}}
    }
    safe_registry = {"safe": {"runtimeName": "safe", "concurrencySafe": True}}
    unsafe_registry = {"unsafe": {"runtimeName": "unsafe", "concurrencySafe": False}}
    self.assertFalse(server.local_execution_slot_busy({
      "runtimeName": "safe", "deviceId": "gpu-0",
      "jobSpec": {"resourceRequest": {"vramRequiredMb": 4000}}
    }, safe_registry))
    self.assertTrue(server.local_execution_slot_busy({
      "runtimeName": "unsafe", "deviceId": "gpu-0"
    }, unsafe_registry))

  def test_different_devices_do_not_share_the_default_execution_block(self):
    server._JOBS["gpu-zero-running"] = {
      "remoteJobId": "gpu-zero-running", "runtimeName": "unsafe", "profileName": "one",
      "deviceId": "gpu-0", "status": "running", "forwarded": False
    }
    registry = {"unsafe": {"runtimeName": "unsafe", "concurrencySafe": False}}
    self.assertFalse(server.local_execution_slot_busy({
      "runtimeName": "unsafe", "deviceId": "gpu-1"
    }, registry))

  def test_same_device_shared_runtime_can_run_two_jobs(self):
    original_execute_job = server.execute_job
    original_parse_nvidia_smi = server.parse_nvidia_smi
    started = threading.Event()
    both_started = threading.Event()
    counter_lock = threading.Lock()
    active = 0

    def fake_execute(job, _runtime_registry, **callbacks):
      nonlocal active
      callbacks["on_capacity_ready"]()
      with counter_lock:
        active += 1
        if active == 2:
          both_started.set()
      started.set()
      both_started.wait(1)
      with counter_lock:
        active -= 1
      return {"job": job["remoteJobId"]}

    try:
      server.execute_job = fake_execute
      server.parse_nvidia_smi = lambda: {
        "available": True,
        "devices": [{"deviceId": "gpu0", "vramFreeMb": 12000, "vramTotalMb": 24576, "vramUsedMb": 12576}]
      }
      server._JOBS.update({
        "shared-one": {
          "remoteJobId": "shared-one", "runtimeName": "safe", "profileName": "one",
          "deviceId": "gpu-0", "status": "queued", "forwarded": False,
          "jobSpec": {"resourceRequest": {"vramRequiredMb": 4000}}
        },
        "shared-two": {
          "remoteJobId": "shared-two", "runtimeName": "safe", "profileName": "two",
          "deviceId": "gpu-0", "status": "queued", "forwarded": False,
          "jobSpec": {"resourceRequest": {"vramRequiredMb": 4000}}
        }
      })
      registry = {"safe": {"runtimeName": "safe", "concurrencySafe": True}}
      server.start_registered_job("shared-one", registry)
      server.start_registered_job("shared-two", registry)
      self.assertTrue(both_started.wait(1))
      for _ in range(100):
        if (
          all(server._JOBS[item]["status"] == "success" for item in ("shared-one", "shared-two"))
          and server.queue_depth() == 0
        ):
          break
        time.sleep(0.01)
      self.assertEqual(server._JOBS["shared-one"]["status"], "success")
      self.assertEqual(server._JOBS["shared-two"]["status"], "success")
      self.assertEqual(server.queue_depth(), 0)
    finally:
      server.execute_job = original_execute_job
      server.parse_nvidia_smi = original_parse_nvidia_smi
      server._JOBS.clear()
      server._RUNNING_JOB_IDS.clear()
      server.state._RUNNING_JOB_ID = None

  def test_custom_runtime_registry_parses_concurrency_safely(self):
    original_registry = os.environ.get("GPU_HOUSEKEEPER_RUNTIME_REGISTRY")
    os.environ["GPU_HOUSEKEEPER_RUNTIME_REGISTRY"] = json.dumps([{
      "runtimeName": "safe",
      "containerName": "safe-runtime",
      "gpuExpected": "true",
      "concurrencySafe": "true"
    }])
    try:
      registry = server.load_runtime_registry()
    finally:
      if original_registry is None:
        os.environ.pop("GPU_HOUSEKEEPER_RUNTIME_REGISTRY", None)
      else:
        os.environ["GPU_HOUSEKEEPER_RUNTIME_REGISTRY"] = original_registry
    self.assertTrue(registry["safe"]["gpuExpected"])
    self.assertTrue(registry["safe"]["concurrencySafe"])


class KubernetesOllamaRuntimeTests(unittest.TestCase):
  def runtime_entry(self):
    return {
      "runtimeName": "ollama",
      "runtimeMode": "kubernetes-ollama",
      "actionDriver": "kubernetes",
      "kubernetesApiUrl": "https://k3s.example:6443",
      "kubernetesTokenFile": "/run/kubernetes/token",
      "kubernetesCaFile": "/run/kubernetes/ca.crt",
      "kubernetesNamespace": "inference",
      "kubernetesDeployment": "ollama",
      "kubernetesNodeName": "swac",
      "kubernetesReadyTimeoutSec": 45,
      "exclusiveHostGpu": True,
      "gpuExpected": True,
      "dischargeKind": "ollama"
    }

  def test_registry_accepts_kubernetes_ollama_without_docker_container(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": json.dumps([self.runtime_entry()])
    }):
      entry = server.load_runtime_registry()["ollama"]
    self.assertEqual(entry["containerName"], "")
    self.assertEqual(entry["actionDriver"], "kubernetes")
    self.assertEqual(entry["kubernetesNodeName"], "swac")
    self.assertEqual(entry["kubernetesReadyTimeoutSec"], 45)
    self.assertTrue(entry["exclusiveHostGpu"])

  def test_kubernetes_status_requires_ready_gpu_deployment_and_ollama_api(self):
    entry = self.runtime_entry()
    with patch.object(server.kubernetes_runtime, "runtime_status", return_value={
      "status": "running", "gpuObserved": True, "nodeName": "swac"
    }), patch.object(server, "request_ollama_json", return_value={"version": "0.12.0"}), \
         patch.object(server, "ollama_running_model_status", return_value={"available": True, "models": []}):
      status = server.parse_runtime_status(entry)
    self.assertEqual(status["status"], "running")
    self.assertTrue(status["gpuObserved"])
    self.assertEqual(status["nodeName"], "swac")
    self.assertIn("Kubernetes Ollama API running", status["message"])

  def test_kubernetes_status_fails_closed_without_a_gpu_reservation(self):
    entry = self.runtime_entry()
    with patch.object(server.kubernetes_runtime, "runtime_status", return_value={
      "status": "running", "gpuObserved": False, "message": "pod has no GPU claim"
    }), patch.object(server, "request_ollama_json") as ollama_request:
      status = server.parse_runtime_status(entry)
    self.assertEqual(status["status"], "unknown")
    self.assertFalse(status["gpuObserved"])
    self.assertIn("GPU claim", status["message"])
    ollama_request.assert_not_called()

  def test_kubernetes_runtime_actions_scale_only_the_managed_deployment(self):
    entry = self.runtime_entry()
    with patch.object(server.kubernetes_runtime, "set_replicas", return_value={"success": True, "status": "starting"}) as scale, \
         patch.object(server.kubernetes_runtime, "restart", return_value={"success": True, "status": "running"}) as restart, \
         patch.object(server.kubernetes_runtime, "wait_for_replicas", return_value=True) as wait:
      started = server.runtime_action({"ollama": entry}, "ollama", "beginAction")
      stopped = server.runtime_action({"ollama": entry}, "ollama", "stopAction")
      restarted = server.runtime_action({"ollama": entry}, "ollama", "restartAction")
    self.assertTrue(started["success"])
    self.assertTrue(stopped["success"])
    self.assertEqual(stopped["status"], "stopped")
    self.assertTrue(restarted["success"])
    self.assertEqual([call.args[1] for call in scale.call_args_list], [1, 0])
    wait.assert_called_once_with(entry, 0, 1800)
    restart.assert_called_once_with(entry, 1800)

  def test_kubernetes_runtime_is_not_a_local_candidate_without_gpu_readiness(self):
    entry = self.runtime_entry()
    with patch.object(server, "parse_runtime_status", return_value={
      "status": "running", "gpuObserved": False, "message": "pod has no GPU claim"
    }):
      candidate = server.local_route_state(
        {"runtimeName": "ollama", "profileName": "qwen3.5:9b"},
        {"ollama": entry},
        "swac"
      )
    self.assertFalse(candidate["available"])
    self.assertIn("GPU claim", candidate["reason"])

  def test_exclusive_kubernetes_gpu_blocks_other_local_runtimes_until_stopped(self):
    registry = {
      "ollama": self.runtime_entry(),
      "comfyui": {"runtimeName": "comfyui", "containerName": "comfyui"}
    }
    with patch.object(server, "parse_runtime_status", return_value={
      "status": "stopping", "gpuObserved": False
    }):
      candidate = server.local_route_state(
        {"runtimeName": "comfyui", "profileName": "image"}, registry, "swac"
      )
    self.assertFalse(candidate["available"])
    self.assertIn("GPU reserved by ollama", candidate["reason"])

  def test_other_local_runtime_can_be_considered_after_gpu_reservation_stops(self):
    registry = {
      "ollama": self.runtime_entry(),
      "comfyui": {"runtimeName": "comfyui", "containerName": "comfyui"}
    }
    telemetry = {
      "available": True,
      "devices": [{
        "deviceId": "gpu0", "vramTotalMb": 24576,
        "vramUsedMb": 100, "vramFreeMb": 24476
      }]
    }
    with patch.object(server, "parse_runtime_status", return_value={"status": "stopped"}), \
         patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False):
      candidate = server.local_route_state(
        {"runtimeName": "comfyui", "profileName": "image"}, registry, "swac"
      )
    self.assertTrue(candidate["available"])

  def test_peer_route_rejects_kubernetes_ollama_without_gpu_reservation(self):
    snapshot = {
      "runtimes": [{
        "runtimeName": "ollama",
        "runtimeMode": "kubernetes-ollama",
        "status": "running",
        "gpuObserved": False,
        "message": "pod has no GPU claim"
      }]
    }
    job = {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}}
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", job)
    self.assertFalse(candidate["available"])
    self.assertIn("GPU claim", candidate["reason"])

  def test_peer_route_respects_exclusive_kubernetes_gpu_reservation(self):
    snapshot = {
      "gpuReservations": [{
        "runtimeName": "ollama",
        "status": "running",
        "exclusiveHostGpu": True
      }],
      "runtimes": [{"runtimeName": "comfyui", "status": "running"}]
    }
    job = {"runtimeName": "comfyui", "profileName": "image", "jobSpec": {}}
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", job)
    self.assertFalse(candidate["available"])
    self.assertIn("GPU reserved by ollama", candidate["reason"])


  def test_peer_route_glimmer_uses_llama_cpp_reservation_after_fallback(self):
    snapshot = {
      "queueDepth": 2,
      "gpuReservations": [{
        "runtimeName": "llama.cpp",
        "status": "running",
        "deviceId": "apple0",
        "exclusiveHostGpu": True
      }],
      "runtimes": [{
        "runtimeName": "llama.cpp",
        "status": "running",
        "loaded": True,
        "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "contextLength": 262144,
        "visionAvailable": True
      }]
    }
    job = {"runtimeName": "glimmer",
           "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
           "jobSpec": {"kind": "glimmer-chat",
                       "payload": {"messages": [{"role": "user", "content": "ok"}],
                                   "max_tokens": 1}}}

    def fake_peer_request(url, path, payload=None, timeout_ms=None, **kwargs):
      if path == "/capacity/preview":
        return {"feasible": True, "decision": "fits"}
      return snapshot

    with patch.object(server, "peer_request_json", side_effect=fake_peer_request):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", job)
    self.assertTrue(candidate["available"])
    self.assertEqual(candidate["runtimeName"], "llama.cpp")
    self.assertEqual(candidate["queueDepth"], 2)
    self.assertFalse(candidate["immediate"])


class HousekeeperAppleSiliconTests(unittest.TestCase):
  def setUp(self):
    self.original_backend = os.environ.get("GPU_HOUSEKEEPER_DEVICE_BACKEND")
    self.original_registry = os.environ.get("GPU_HOUSEKEEPER_RUNTIME_REGISTRY")
    self.original_strata_url = os.environ.get("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL")
    os.environ["GPU_HOUSEKEEPER_DEVICE_BACKEND"] = "apple-unified"
    os.environ.pop("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL", None)
    server._JOBS.clear()
    server._RUNTIME_ACTIVITY.clear()
    server._NATIVE_RUNTIME_PROCESSES.clear()

  def tearDown(self):
    for name, value in (
      ("GPU_HOUSEKEEPER_DEVICE_BACKEND", self.original_backend),
      ("GPU_HOUSEKEEPER_RUNTIME_REGISTRY", self.original_registry),
      ("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL", self.original_strata_url)
    ):
      if value is None:
        os.environ.pop(name, None)
      else:
        os.environ[name] = value
    server._JOBS.clear()
    server._RUNTIME_ACTIVITY.clear()
    server._NATIVE_RUNTIME_PROCESSES.clear()

  def native_runtime(self):
    return {
      "runtimeName": "ollama",
      "containerName": "",
      "runtimeMode": "native-ollama",
      "defaultContextLength": 8192,
      "gpuExpected": True,
      "actionDriver": "launchd-agent",
      "launchdLabel": "com.pyash.ollama",
      "launchdPlist": "/Users/ai/Library/LaunchAgents/com.pyash.ollama.plist",
      "activityProbe": "ollama-housekeeper",
      "dischargeKind": "ollama"
    }

  def test_macos_memory_pressure_becomes_a_reserved_unified_memory_budget(self):
    class FakeProcess:
      returncode = 0
      stderr = ""

      def __init__(self, stdout):
        self.stdout = stdout

    def fake_run(args, **_kwargs):
      if args[0] == "sysctl":
        return FakeProcess("68719476736\n")
      if args[0] == "memory_pressure":
        return FakeProcess("System-wide memory free percentage: 96%\n")
      raise AssertionError(args)

    with patch.object(server.subprocess, "run", side_effect=fake_run):
      telemetry = server.parse_nvidia_smi()

    self.assertTrue(telemetry["available"])
    self.assertEqual(telemetry["backend"], "apple-unified")
    device = telemetry["devices"][0]
    self.assertEqual(device["deviceId"], "apple0")
    self.assertEqual(device["memoryModel"], "unified")
    self.assertEqual(device["vramTotalMb"], 57344)
    self.assertGreater(device["vramFreeMb"], 50000)

  def test_native_ollama_registry_does_not_require_a_container(self):
    raw = json.dumps([self.native_runtime()])
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_RUNTIME_REGISTRY": raw}):
      registry = server.load_runtime_registry()
    self.assertEqual(registry["ollama"]["runtimeMode"], "native-ollama")
    self.assertEqual(registry["ollama"]["actionDriver"], "launchd-agent")
    self.assertEqual(registry["ollama"]["containerName"], "")
    self.assertEqual(registry["ollama"]["defaultContextLength"], 8192)

  def test_strata_registry_uses_apple_device_and_memory_floor(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": json.dumps([self.native_runtime()]),
      "GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8080",
      "GPU_HOUSEKEEPER_STRATA_DEVICE_ID": "apple0",
      "GPU_HOUSEKEEPER_STRATA_VRAM_REQUIRED_MB": "50000"
    }):
      strata = server.load_runtime_registry()["strata"]
    self.assertEqual(strata["deviceId"], "apple0")
    self.assertEqual(strata["minimumVramRequiredMb"], 50000)

  def test_strata_cli_driver_launches_and_stops_the_configured_local_service(self):
    entry = {
      "runtimeName": "strata",
      "actionDriver": "strata-cli",
      "runtimeCommand": "/Users/ai/.local/bin/strata",
      "beginAction": ["launch", "--family", "deepseek41", "--model", "ist-das-2.00bpw", "--yes", "--no-tui"],
      "stopAction": ["launch", "--stop"],
      "runtimeActionTimeoutSec": 1800
    }
    completed = type("Completed", (), {"returncode": 0, "stdout": "started", "stderr": ""})()
    with patch.object(server, "parse_runtime_status", return_value={"status": "stopped"}), \
         patch.object(server.subprocess, "run", return_value=completed) as run:
      started = server.runtime_action({"strata": entry}, "strata", "beginAction")
      stopped = server.runtime_action({"strata": entry}, "strata", "stopAction")
    self.assertTrue(started["success"])
    self.assertTrue(stopped["success"])
    self.assertEqual(run.call_args_list[0].args[0], [entry["runtimeCommand"], *entry["beginAction"]])
    self.assertEqual(run.call_args_list[1].args[0], [entry["runtimeCommand"], *entry["stopAction"]])

  def test_strata_job_readiness_starts_a_stopped_server_through_housekeeper(self):
    entry = {
      "runtimeName": "strata",
      "actionDriver": "strata-cli",
      "runtimeCommand": "/Users/ai/.local/bin/strata",
      "beginAction": ["launch", "--family", "deepseek41", "--model", "ist-das-2.00bpw"]
    }
    statuses = iter([
      {"status": "unknown"},
      {"status": "unknown"},
      {"status": "running"}
    ])
    completed = type("Completed", (), {"returncode": 0, "stdout": "started", "stderr": ""})()
    with patch.object(server, "parse_runtime_status", side_effect=lambda _entry: next(statuses)), \
         patch.object(server.subprocess, "run", return_value=completed) as run:
      server.ensure_runtime_ready({"strata": entry}, "strata")
    self.assertEqual(run.call_args.args[0], [entry["runtimeCommand"], *entry["beginAction"]])

  def test_housekeeper_listener_supports_an_additional_loopback_bind(self):
    self.assertIs(server.housekeeper_server_class("127.0.0.1"), server.ThreadingHTTPServer)
    ipv6_server_class = server.housekeeper_server_class("eb22::1")
    self.assertEqual(ipv6_server_class.address_family, server.socket.AF_INET6)

  def test_native_process_driver_starts_ollama_as_a_housekeeper_child(self):
    entry = {
      "runtimeName": "ollama",
      "runtimeMode": "native-ollama",
      "actionDriver": "native-process",
      "runtimeCommand": "/Users/ai/Applications/Ollama.app/Contents/Resources/ollama",
      "runtimeEnvironment": {"OLLAMA_HOST": "127.0.0.1:11434"}
    }

    class FakeProcess:
      returncode = None

      def poll(self):
        return self.returncode

    process = FakeProcess()
    original_request = server.request_ollama_json
    server.request_ollama_json = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("not running"))
    try:
      with patch.object(server.subprocess, "Popen", return_value=process) as popen:
        result = server.runtime_action({"ollama": entry}, "ollama", "beginAction")
    finally:
      server.request_ollama_json = original_request

    self.assertTrue(result["success"])
    self.assertIs(server._NATIVE_RUNTIME_PROCESSES["ollama"], process)
    self.assertEqual(popen.call_args.args[0], [entry["runtimeCommand"], "serve"])
    self.assertEqual(popen.call_args.kwargs["env"]["OLLAMA_HOST"], "127.0.0.1:11434")

  def test_native_process_driver_can_stop_its_configured_process_after_restart(self):
    entry = {
      "runtimeName": "ollama",
      "runtimeMode": "native-ollama",
      "actionDriver": "native-process",
      "runtimeCommand": "/Users/ai/Applications/Ollama.app/Contents/Resources/ollama"
    }
    with patch.object(server, "native_runtime_process_id", side_effect=[4321, None, None, None]), \
         patch.object(server.os, "kill") as kill:
      result = server.runtime_action({"ollama": entry}, "ollama", "stopAction")
    self.assertTrue(result["success"])
    self.assertEqual(kill.call_args.args, (4321, server.signal.SIGTERM))

  def test_native_process_restart_replaces_an_adopted_configured_process(self):
    entry = {
      "runtimeName": "ollama",
      "runtimeMode": "native-ollama",
      "actionDriver": "native-process",
      "runtimeCommand": "/Users/ai/Applications/Ollama.app/Contents/Resources/ollama",
      "runtimeEnvironment": {"OLLAMA_HOST": "127.0.0.1:11434"}
    }

    class FakeProcess:
      returncode = None

      def poll(self):
        return self.returncode

    replacement = FakeProcess()
    with patch.object(server, "native_runtime_process_id", side_effect=[4321, None, None, None]), \
         patch.object(server.os, "kill"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "stopped"}), \
         patch.object(server.subprocess, "Popen", return_value=replacement) as popen:
      result = server.runtime_action({"ollama": entry}, "ollama", "restartAction")
    self.assertTrue(result["success"])
    self.assertIs(server._NATIVE_RUNTIME_PROCESSES["ollama"], replacement)
    self.assertEqual(popen.call_args.args[0], [entry["runtimeCommand"], "serve"])

  def test_native_ollama_health_and_launchd_lifecycle_are_provider_aware(self):
    entry = self.native_runtime()
    registry = {"ollama": entry}
    original_request = server.request_ollama_json
    server.request_ollama_json = lambda pathname, _payload=None, timeout_sec=600: (
      {"version": "test"} if pathname == "/api/version" else {"models": []}
    )

    class FakeProcess:
      returncode = 0
      stdout = ""
      stderr = ""

    try:
      status = server.parse_runtime_status(entry)
      with patch.object(server.subprocess, "run", return_value=FakeProcess()) as run:
        action = server.runtime_action(registry, "ollama", "beginAction")
    finally:
      server.request_ollama_json = original_request

    self.assertEqual(status["status"], "running")
    self.assertFalse(status["loaded"])
    self.assertTrue(action["success"])
    self.assertEqual(run.call_args.args[0][:3], ["launchctl", "kickstart", "-k"])

  def test_capacity_admission_uses_the_apple_unified_memory_device(self):
    original = server.parse_apple_unified_memory
    server.parse_apple_unified_memory = lambda: {
      "available": True,
      "backend": "apple-unified",
      "devices": [{
        "deviceId": "apple0", "vramTotalMb": 57344,
        "vramUsedMb": 4096, "vramFreeMb": 53248,
        "memoryModel": "unified"
      }]
    }
    try:
      plan = server.capacity_plan_for_job({
        "runtimeName": "ollama",
        "profileName": "qwen3.5:9b",
        "jobSpec": {
          "kind": "ollama-generate",
          "resourceRequest": {"vramRequiredMb": 12000},
          "payload": {"model": "qwen3.5:9b", "prompt": "health check"}
        }
      }, {"ollama": self.native_runtime()})
    finally:
      server.parse_apple_unified_memory = original
    self.assertEqual(plan["decision"], "fits")
    self.assertEqual(plan["deviceId"], "apple0")

  def test_unified_memory_process_view_tracks_native_ollama_residency(self):
    original = server.ollama_running_model_status
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{
        "name": "qwen3.5:9b", "size": 7 * 1024 * 1024 * 1024,
        "sizeVram": 6 * 1024 * 1024 * 1024
      }]
    }
    try:
      view = server.managed_gpu_processes({"ollama": self.native_runtime()})
    finally:
      server.ollama_running_model_status = original
    self.assertTrue(view["available"])
    self.assertEqual(view["memoryModel"], "unified")
    self.assertEqual(view["runtimes"]["ollama"]["usedMemoryMb"], 6144)

  def test_native_ollama_idle_discharge_unloads_and_verifies_models(self):
    entry = self.native_runtime()
    model = {"name": "qwen3.5:9b", "size": 8 * 1024 * 1024, "size_vram": 8 * 1024 * 1024}
    running = {"value": [model]}
    calls = []
    original_request = server.request_ollama_json

    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload))
      if pathname == "/api/version":
        return {"version": "test"}
      if pathname == "/api/ps":
        return {"models": running["value"]}
      if pathname == "/api/generate" and payload.get("keep_alive") == 0:
        running["value"] = []
      return {"response": ""}

    server._RUNTIME_ACTIVITY["ollama"] = {
      "lastActivityAt": "",
      "idleSince": time.time() - 600
    }
    original_idle_grace = server.idle_grace_seconds
    server.idle_grace_seconds = lambda: 300
    server.request_ollama_json = fake_request
    try:
      result = server.discharge_runtime("ollama", entry)
    finally:
      server.request_ollama_json = original_request
      server.idle_grace_seconds = original_idle_grace

    self.assertTrue(result["success"])
    self.assertIn(("/api/generate", {
      "model": "qwen3.5:9b", "prompt": "", "stream": False, "keep_alive": 0
    }), calls)
    self.assertFalse(running["value"])


class HousekeeperCapacityTests(unittest.TestCase):
  def setUp(self):
    self.orig_parse_nvidia_smi = server.parse_nvidia_smi
    self.orig_parse_nvidia_smi_processes = server.parse_nvidia_smi_processes
    self.orig_managed_gpu_processes = server.managed_gpu_processes
    self.orig_parse_runtime_status = server.parse_runtime_status
    self.orig_request_comfyui_json = server.request_comfyui_json
    self.orig_request_ollama_json = server.request_ollama_json
    self.orig_ollama_model_catalog = server.ollama_model_catalog
    self.orig_request_strata_json = server.request_strata_json
    self.orig_ollama_running_model_status = server.ollama_running_model_status
    self.orig_run_docker = server.run_docker
    self.orig_observe_runtime_activity = server.observe_runtime_activity
    self.orig_idle_grace_seconds = server.idle_grace_seconds
    self.orig_discharge_runtime = server.discharge_runtime
    self.orig_ensure_capacity_for_job = server.ensure_capacity_for_job
    self.orig_capacity_plan_for_job = server.capacity_plan_for_job
    self.orig_capacity_poll_seconds = server.capacity_poll_seconds
    server._RUNTIME_ACTIVITY.clear()
    server._PROFILES.clear()
    server._JOBS.clear()

  def tearDown(self):
    server.parse_nvidia_smi = self.orig_parse_nvidia_smi
    server.parse_nvidia_smi_processes = self.orig_parse_nvidia_smi_processes
    server.managed_gpu_processes = self.orig_managed_gpu_processes
    server.parse_runtime_status = self.orig_parse_runtime_status
    server.request_comfyui_json = self.orig_request_comfyui_json
    server.request_ollama_json = self.orig_request_ollama_json
    server.ollama_model_catalog = self.orig_ollama_model_catalog
    server.request_strata_json = self.orig_request_strata_json
    server.ollama_running_model_status = self.orig_ollama_running_model_status
    server.run_docker = self.orig_run_docker
    server.observe_runtime_activity = self.orig_observe_runtime_activity
    server.idle_grace_seconds = self.orig_idle_grace_seconds
    server.discharge_runtime = self.orig_discharge_runtime
    server.ensure_capacity_for_job = self.orig_ensure_capacity_for_job
    server.capacity_plan_for_job = self.orig_capacity_plan_for_job
    server.capacity_poll_seconds = self.orig_capacity_poll_seconds
    server._RUNTIME_ACTIVITY.clear()
    server._PROFILES.clear()
    server._JOBS.clear()

  def target_job(self, **job_spec):
    return {
      "runtimeName": "huggingface",
      "profileName": "large-model",
      "dischargeAllowed": True,
      "jobSpec": {
        "kind": "huggingface-generate",
        "payload": {"model": "large-model", "input": "hello"},
        "resourceRequest": {"vramRequiredMb": 20000},
        **job_spec
      }
    }

  def test_cold_ollama_inference_estimates_vram_from_host_model_size(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 354, "vramFreeMb": 11934}],
    }
    server.ollama_model_catalog = lambda force=False: {
      "available": True,
      "models": [{"name": "qwen3.5:9b", "size": 6_594_474_711}],
    }
    server.ollama_running_model_status = lambda: {"available": True, "models": []}
    plan = server.capacity_plan_for_job({
      "runtimeName": "ollama",
      "profileName": "qwen3.5:9b",
      "jobSpec": {
        "kind": "ollama-chat",
        "payload": {"model": "qwen3.5:9b", "messages": [], "options": {"num_ctx": 4096}},
      },
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(plan["decision"], "fits")
    self.assertLess(plan["requiredVramMb"], 11934)
    self.assertGreater(plan["requiredVramMb"], 6448)
    self.assertEqual(plan["resourceRequestSource"], "ollama-model-size-estimate")

  def test_ollama_vram_estimate_scales_with_model_size_and_context(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 0, "vramFreeMb": 24576}],
    }
    server.ollama_model_catalog = lambda force=False: {
      "available": True,
      "models": [
        {"name": "qwen3.5:9b", "size": 5_500_000_000},
        {"name": "qwen3.5:27b", "size": 16_000_000_000},
      ],
    }

    def estimate(model, context):
      return server.capacity_plan_for_job({
        "runtimeName": "ollama",
        "profileName": model,
        "jobSpec": {
          "kind": "ollama-generate",
          "payload": {"model": model, "prompt": "test", "options": {"num_ctx": context}},
        },
      }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})["requiredVramMb"]

    nine_b_4k = estimate("qwen3.5:9b", 4096)
    nine_b_16k = estimate("qwen3.5:9b", 16384)
    twenty_seven_b_4k = estimate("qwen3.5:27b", 4096)
    self.assertGreater(nine_b_16k, nine_b_4k)
    self.assertGreater(twenty_seven_b_4k, nine_b_4k)

  def test_ollama_vram_estimate_has_headroom_over_deployed_qwen_measurements(self):
    original_backend = server.accelerator_memory_backend
    server.accelerator_memory_backend = lambda: "nvidia-cuda"
    model = {
      "name": "qwen3.5:9b",
      "size": 6_594_474_711,
      "digest": "6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7",
    }
    server.ollama_model_catalog = lambda force=False: {"available": True, "models": [model]}
    cases = [(4096, 6448), (32768, 7656)]

    try:
      for context_length, observed_process_mb in cases:
        with self.subTest(context_length=context_length):
          request = server.infer_ollama_inference_resource_request({
            "runtimeName": "ollama",
            "profileName": model["name"],
            "jobSpec": {
              "kind": "ollama-chat",
              "payload": {
                "model": model["name"], "messages": [],
                "options": {"num_ctx": context_length},
              },
            },
          }, {"ollama": {"runtimeName": "ollama", "defaultContextLength": 32768}})

          self.assertGreaterEqual(request["vramRequiredMb"], observed_process_mb)
          self.assertLessEqual(request["vramRequiredMb"], int(observed_process_mb * 1.15))
          self.assertEqual(request["contextLength"], context_length)
          self.assertEqual(request["calibration"], "nvidia-deployed-measurements")
    finally:
      server.accelerator_memory_backend = original_backend

  def test_unmeasured_ollama_memory_backend_keeps_conservative_estimate(self):
    original_backend = server.accelerator_memory_backend
    server.accelerator_memory_backend = lambda: "apple-unified"
    server.ollama_model_catalog = lambda force=False: {
      "available": True,
      "models": [{"name": "qwen3.5:9b", "size": 6_594_474_711}],
    }
    try:
      estimate = server.infer_ollama_inference_resource_request({
        "runtimeName": "ollama",
        "profileName": "qwen3.5:9b",
        "jobSpec": {
          "kind": "ollama-chat",
          "payload": {"model": "qwen3.5:9b", "messages": [], "options": {"num_ctx": 32768}},
        },
      }, {"ollama": {"runtimeName": "ollama"}})
    finally:
      server.accelerator_memory_backend = original_backend

    self.assertEqual(estimate["vramRequiredMb"], 12155)
    self.assertEqual(estimate["calibration"], "conservative-unmeasured-backend")

  def test_explicit_ollama_vram_request_overrides_model_estimate(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 0, "vramFreeMb": 12288}],
    }
    server.ollama_model_catalog = lambda force=False: self.fail("explicit request should skip model inference")
    plan = server.capacity_plan_for_job({
      "runtimeName": "ollama",
      "profileName": "qwen3.5:9b",
      "jobSpec": {
        "kind": "ollama-chat",
        "resourceRequest": {"vramRequiredMb": 7000},
        "payload": {"model": "qwen3.5:9b", "messages": []},
      },
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(plan["requiredVramMb"], 7000)
    self.assertEqual(plan["resourceRequestSource"], "declared")

  def test_live_warm_ollama_model_is_recognized_after_housekeeper_restart(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 6448, "vramFreeMb": 5840}],
    }
    server.ollama_model_catalog = lambda force=False: {"available": False, "error": "catalog unavailable", "models": []}
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{"name": "qwen3.5:9b", "size": 6_800_000_000, "sizeVram": 6_800_000_000, "gpuResident": True}],
    }
    plan = server.capacity_plan_for_job({
      "runtimeName": "ollama",
      "profileName": "qwen3.5:9b",
      "jobSpec": {"kind": "ollama-chat", "payload": {"model": "qwen3.5:9b", "messages": []}},
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(plan["decision"], "fits")
    self.assertTrue(plan["targetProfileLoaded"])

  def test_unknown_model_size_fails_closed_for_ollama_inference(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 0, "vramFreeMb": 12288}],
    }
    server.ollama_model_catalog = lambda force=False: {"available": True, "models": []}
    plan = server.capacity_plan_for_job({
      "runtimeName": "ollama",
      "profileName": "missing-model",
      "jobSpec": {"kind": "ollama-chat", "payload": {"model": "missing-model", "messages": []}},
    }, {"ollama": {"runtimeName": "ollama", "gpuExpected": True}})

    self.assertEqual(plan["decision"], "request-unknown")
    self.assertIn("installed model size", plan["reason"])

  def test_process_telemetry_parses_pid_name_and_memory(self):
    class FakeProcess:
      returncode = 0
      stdout = "123, python, 456\n124, /usr/bin/ollama, 789\n"
      stderr = ""

    original_run = server.subprocess.run
    server.subprocess.run = lambda *args, **kwargs: FakeProcess()
    try:
      result = server.parse_nvidia_smi_processes()
    finally:
      server.subprocess.run = original_run

    self.assertTrue(result["available"])
    self.assertEqual(result["processes"][0]["pid"], 123)
    self.assertEqual(result["processes"][1]["usedMemoryMb"], 789)

  def test_capacity_that_fits_does_not_probe_or_discharge(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576}]
    }
    result = server.ensure_capacity_for_job(self.target_job(), {"huggingface": {"runtimeName": "huggingface"}})
    self.assertEqual(result["decision"], "fits")

  def test_strata_memory_floor_discharges_idle_ollama_before_start(self):
    telemetry = iter([
      {"available": True, "devices": [{
        "deviceId": "apple0", "vramTotalMb": 57344, "vramUsedMb": 9344, "vramFreeMb": 48000
      }]},
      {"available": True, "devices": [{
        "deviceId": "apple0", "vramTotalMb": 57344, "vramUsedMb": 3344, "vramFreeMb": 54000
      }]}
    ])
    server.parse_nvidia_smi = lambda: next(telemetry)
    server.request_strata_json = lambda *_args, **_kwargs: {"service": "strata", "loaded": False}
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"ollama": {"usedMemoryMb": 6000}},
      "unmanagedProcesses": []
    }
    server.observe_runtime_activity = lambda *_args, **_kwargs: {"state": "idle"}
    server.idle_grace_seconds = lambda: 0
    discharged = []
    server.discharge_runtime = lambda name, _entry: discharged.append(name) or {"success": True}
    registry = {
      "strata": {
        "runtimeName": "strata", "dischargeKind": "strata",
        "minimumVramRequiredMb": 50000
      },
      "ollama": {"runtimeName": "ollama", "dischargeKind": "ollama"}
    }
    job = {
      "runtimeName": "strata", "profileName": "deepseek-v4.1-flash-2.00bpw",
      "deviceId": "apple0",
      "jobSpec": {"kind": "strata-chat", "resourceRequest": {"vramRequiredMb": 20000}}
    }

    result = server.ensure_capacity_for_job(job, registry)

    self.assertEqual(discharged, ["ollama"])
    self.assertEqual(result["decision"], "reclaimed")
    self.assertEqual(result["requiredVramMb"], 50000)
    self.assertEqual(result["freeBeforeMb"], 54000)

  def test_local_route_selects_an_idle_device_when_device_is_unspecified(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [
        {"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 12000, "vramFreeMb": 12576},
        {"deviceId": "gpu1", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576},
      ]
    }
    server._JOBS["gpu-zero-running"] = {
      "remoteJobId": "gpu-zero-running", "runtimeName": "ollama", "profileName": "one",
      "deviceId": "gpu0", "status": "running", "forwarded": False
    }
    result = server.local_route_state(
      {"runtimeName": "ollama", "profileName": "two", "jobSpec": {}},
      {"ollama": {"runtimeName": "ollama", "concurrencySafe": False}},
      "mriczo"
    )
    self.assertEqual(result["deviceId"], "gpu1")
    self.assertTrue(result["immediate"])

  def test_local_route_declines_comfyui_when_container_is_absent(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 0, "vramFreeMb": 12288}]
    }
    registry = {"comfyui": {"runtimeName": "comfyui", "containerName": "comfyui", "concurrencySafe": False}}
    # parse_runtime_status reports "unknown" only when docker inspect fails,
    # i.e. the container does not exist on this host.
    server.parse_runtime_status = lambda _entry: {
      "status": "unknown", "gpuExpected": True, "gpuObserved": None,
      "message": "no such object: comfyui"
    }
    result = server.local_route_state(
      {"runtimeName": "comfyui", "profileName": "comfyui-draw", "jobSpec": {}},
      registry, "swac"
    )
    self.assertFalse(result["available"])
    self.assertIn("no such object", result["reason"])

  def test_local_route_accepts_comfyui_when_container_exists_but_stopped(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 12288, "vramUsedMb": 0, "vramFreeMb": 12288}]
    }
    registry = {"comfyui": {"runtimeName": "comfyui", "containerName": "comfyui", "concurrencySafe": False}}
    server.parse_runtime_status = lambda _entry: {
      "status": "stopped", "gpuExpected": True, "gpuObserved": None,
      "message": "not running"
    }
    result = server.local_route_state(
      {"runtimeName": "comfyui", "profileName": "comfyui-draw", "jobSpec": {}},
      registry, "swac"
    )
    self.assertTrue(result["available"])

  def test_idle_comfyui_is_reclaimed_through_provider_hooks_without_stop(self):
    telemetry = iter([
      {
        "available": True,
        "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576}]
      },
      {
        "available": True,
        "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576}]
      }
    ])
    server.parse_nvidia_smi = lambda: next(telemetry)
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"comfyui": {"usedMemoryMb": 18000}},
      "unmanagedProcesses": []
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }
    server.idle_grace_seconds = lambda: 0
    calls = []

    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload))
      if pathname == "/queue":
        return {"queue_running": [], "queue_pending": []}
      return {}

    server.request_comfyui_json = fake_request
    result = server.ensure_capacity_for_job(self.target_job(), {
      "huggingface": {"runtimeName": "huggingface"},
      "comfyui": {
        "runtimeName": "comfyui",
        "containerName": "comfyui",
        "gpuExpected": True,
        "activityProbe": "comfyui-queue",
        "dischargeKind": "comfyui"
      }
    })

    self.assertEqual(result["decision"], "reclaimed")
    self.assertEqual(result["discharged"], ["comfyui"])
    self.assertIn(("/interrupt", {}), calls)
    self.assertIn(("/queue", {"clear": True}), calls)
    self.assertIn(("/free", {"unload_models": True, "free_memory": True}), calls)

  def test_active_comfyui_queue_is_never_discharged(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576}]
    }
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"comfyui": {"usedMemoryMb": 18000}},
      "unmanagedProcesses": []
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }
    server.request_comfyui_json = lambda pathname, payload=None, timeout_sec=600: {
      "queue_running": [{"prompt": "active"}],
      "queue_pending": []
    }
    with self.assertRaisesRegex(RuntimeError, "insufficient"):
      server.ensure_capacity_for_job(self.target_job(), {
        "huggingface": {"runtimeName": "huggingface"},
        "comfyui": {
          "runtimeName": "comfyui",
          "containerName": "comfyui",
          "gpuExpected": True,
          "activityProbe": "comfyui-queue",
          "dischargeKind": "comfyui"
        }
      })

  def test_unregistered_provider_cannot_be_automatically_discharged(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576}]
    }
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"other": {"usedMemoryMb": 18000}},
      "unmanagedProcesses": []
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }
    with self.assertRaisesRegex(RuntimeError, "insufficient"):
      server.ensure_capacity_for_job(self.target_job(), {
        "huggingface": {"runtimeName": "huggingface"},
        "other": {"runtimeName": "other", "activityProbe": "unknown", "dischargeKind": ""}
      })

  def test_missing_gpu_process_telemetry_does_not_authorize_reclamation(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576}]
    }
    server.managed_gpu_processes = lambda _registry: {
      "available": False,
      "runtimes": {},
      "unmanagedProcesses": []
    }
    with self.assertRaisesRegex(RuntimeError, "insufficient"):
      server.ensure_capacity_for_job(self.target_job(), {
        "huggingface": {"runtimeName": "huggingface"},
        "comfyui": {
          "runtimeName": "comfyui",
          "containerName": "comfyui",
          "gpuExpected": True,
          "activityProbe": "comfyui-queue",
          "dischargeKind": "comfyui"
        }
      })

  def test_capacity_preview_is_read_only_and_reports_reclaim_candidate(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576}]
    }
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"comfyui": {"usedMemoryMb": 18000}},
      "unmanagedProcesses": []
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }
    server.idle_grace_seconds = lambda: 0
    server.request_comfyui_json = lambda pathname, payload=None, timeout_sec=600: {
      "queue_running": [],
      "queue_pending": []
    }
    result = server.preview_capacity({
      "runtimeName": "huggingface",
      "profileName": "large-model",
      "jobSpec": self.target_job()["jobSpec"]
    }, {
      "huggingface": {"runtimeName": "huggingface"},
      "comfyui": {
        "runtimeName": "comfyui",
        "containerName": "comfyui",
        "gpuExpected": True,
        "activityProbe": "comfyui-queue",
        "dischargeKind": "comfyui"
      }
    })
    self.assertTrue(result["dryRun"])
    self.assertTrue(result["feasible"])
    self.assertEqual(result["decision"], "reclaim-available")

  def test_ollama_probe_requires_quiet_inference_logs_and_no_managed_jobs(self):
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True, "message": "running"
    }
    server.run_docker = lambda *_args, **_kwargs: {
      "success": True, "stdout": '[GIN] POST "/v1/chat/completions"\n'
    }
    activity = server.observe_runtime_activity("ollama", server.DEFAULT_RUNTIME_REGISTRY["ollama"])
    self.assertEqual(activity["state"], "cooldown")

    server._JOBS["ollama-queued"] = {
      "runtimeName": "ollama", "status": "queued", "message": "queued"
    }
    server._JOBS["ollama-waiting"] = {
      "runtimeName": "ollama", "status": "running", "message": "waiting for GPU capacity"
    }
    server._JOBS["ollama-forwarded-active"] = {
      "runtimeName": "ollama", "status": "running", "message": "running",
      "executionHostId": "swac", "forwarded": True
    }
    server.run_docker = lambda *_args, **_kwargs: {"success": True, "stdout": "quiet"}
    with patch.object(server.state, "HOST_ID", "mriczo"):
      activity = server.observe_runtime_activity("ollama", server.DEFAULT_RUNTIME_REGISTRY["ollama"])
    self.assertEqual(activity["state"], "idle")

    server._JOBS["ollama-active"] = {
      "runtimeName": "ollama", "status": "running", "message": "running"
    }
    server.run_docker = lambda *_args, **_kwargs: self.fail("active execution must be checked before logs")
    with patch.object(server.state, "HOST_ID", "mriczo"):
      activity = server.observe_runtime_activity("ollama", server.DEFAULT_RUNTIME_REGISTRY["ollama"])
    self.assertEqual(activity["state"], "active")

  def test_ollama_discharge_unloads_and_verifies_models(self):
    server.observe_runtime_activity = lambda *_args, **_kwargs: {"state": "idle"}
    model_reports = iter([
      {"available": True, "models": [{"name": "qwen3.5:9b"}]},
      {"available": True, "models": []}
    ])
    server.ollama_running_model_status = lambda: next(model_reports)
    requests = []
    server.request_ollama_json = lambda path, payload=None, timeout_sec=600: requests.append((path, payload)) or {}
    result = server.discharge_runtime("ollama", server.DEFAULT_RUNTIME_REGISTRY["ollama"])
    self.assertTrue(result["success"])
    self.assertEqual(requests, [(
      "/api/generate",
      {"model": "qwen3.5:9b", "prompt": "", "stream": False, "keep_alive": 0}
    )])

  def test_ollama_discharge_fails_closed_when_idle_state_is_unknown(self):
    server.observe_runtime_activity = lambda *_args, **_kwargs: {"state": "unknown"}
    server.ollama_running_model_status = lambda: self.fail("must not inspect/unload after unknown activity")
    result = server.discharge_runtime("ollama", server.DEFAULT_RUNTIME_REGISTRY["ollama"])
    self.assertFalse(result["success"])

  def test_explicit_profile_discharge_uses_ollama_provider_hook(self):
    server._PROFILES["qwen-test"] = {
      "profileName": "qwen-test",
      "runtimeName": "ollama",
      "loaded": True,
    }
    calls = []
    server.discharge_runtime = lambda runtime_name, runtime_entry: calls.append((runtime_name, runtime_entry)) or {
      "success": True,
      "runtimeName": runtime_name,
      "reason": "unloaded",
    }

    result = server.discharge({
      "profileName": "qwen-test",
    }, {
      "ollama": {
        "runtimeName": "ollama",
        "dischargeKind": "ollama",
      },
    })

    self.assertTrue(result["discharged"])
    self.assertEqual(calls[0][0], "ollama")

  def test_execution_waits_for_temporarily_unavailable_capacity(self):
    attempts = {"value": 0}

    def fake_ensure(_job, _registry):
      attempts["value"] += 1
      if attempts["value"] == 1:
        raise RuntimeError("GPU capacity remains insufficient after safe managed-runtime discharge")
      return {"decision": "fits"}

    server.ensure_capacity_for_job = fake_ensure
    server.capacity_poll_seconds = lambda: 0.01
    result = server.execute_job({
      "remoteJobId": "capacity-wait",
      "runtimeName": "safe",
      "profileName": "safe",
      "jobSpec": {"kind": "sleep", "sleepMs": 10, "capacityWaitSec": 1},
    }, {"safe": {"runtimeName": "safe"}})

    self.assertEqual(result["message"], "completed")
    self.assertEqual(attempts["value"], 2)

  def test_execution_waits_for_managed_runtime_idle_grace_before_handoff(self):
    plans = iter([
      {
        "decision": "insufficient",
        "waitForCapacity": True,
        "reason": "managed GPU runtime is active or within its safe idle grace",
      },
      {"decision": "fits", "reason": "free VRAM satisfies request"},
    ])
    server.capacity_plan_for_job = lambda *_args, **_kwargs: next(plans)
    server.capacity_poll_seconds = lambda: 0.01

    result = server.execute_job({
      "remoteJobId": "strata-cooldown-capacity-wait",
      "runtimeName": "safe",
      "profileName": "safe",
      "jobSpec": {"kind": "sleep", "sleepMs": 10, "capacityWaitSec": 1},
    }, {"safe": {"runtimeName": "safe"}})

    self.assertEqual(result["message"], "completed")

  def test_strata_cooldown_is_reported_as_waitable_capacity(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24302, "vramFreeMb": 274}],
    }
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"strata": {"usedMemoryMb": 0}},
      "unmanagedProcesses": [],
    }
    server.observe_runtime_activity = lambda *_args, **_kwargs: {
      "state": "cooldown",
      "reason": "Strata request idle grace has not elapsed",
    }
    registry = {
      "huggingface": {"runtimeName": "huggingface"},
      "strata": {
        "runtimeName": "strata",
        "activityProbe": "strata-status",
        "dischargeKind": "strata",
      },
    }

    plan = server.capacity_plan_for_job(self.target_job(), registry)

    self.assertEqual(plan["decision"], "insufficient")
    self.assertTrue(plan["waitForCapacity"])
    self.assertEqual(plan["candidateDiagnostics"][0]["state"], "cooldown")
    with self.assertRaisesRegex(RuntimeError, "GPU capacity temporarily unavailable"):
      server.ensure_capacity_for_job(self.target_job(), registry)

  def test_strata_capacity_admission_reclaims_idle_ollama_through_housekeeper(self):
    telemetry = iter([
      {"available": True, "devices": [{
        "deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576
      }]},
      {"available": True, "devices": [{
        "deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576
      }]},
      {"available": True, "devices": [{
        "deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576
      }]}
    ])
    server.parse_nvidia_smi = lambda: next(telemetry)
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"ollama": {"usedMemoryMb": 18000}},
      "unmanagedProcesses": []
    }
    server.parse_runtime_status = lambda _entry: {
      "status": "running", "gpuExpected": True, "gpuObserved": True, "message": "running"
    }
    server.run_docker = lambda *_args, **_kwargs: {"success": True, "stdout": ""}
    model_reports = iter([
      {"available": True, "models": [{"name": "qwen3.5:9b"}]},
      {"available": True, "models": []}
    ])
    server.ollama_running_model_status = lambda: next(model_reports)
    requests = []
    server.request_ollama_json = lambda path, payload=None, timeout_sec=600: requests.append((path, payload)) or {}

    result = server.prepare_capacity({
      "runtimeName": "strata",
      "jobSpec": {"resourceRequest": {"vramRequiredMb": 20000}}
    }, server.DEFAULT_RUNTIME_REGISTRY)

    self.assertTrue(result["prepared"], result)
    self.assertEqual(result["capacity"]["decision"], "reclaimed")
    self.assertEqual(result["capacity"]["discharged"], ["ollama"])
    self.assertEqual(requests[0][1]["keep_alive"], 0)

  def test_capacity_prepare_fails_fast_when_device_gate_is_busy(self):
    telemetry = {"available": True, "devices": [{
      "deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576
    }]}
    server.parse_nvidia_smi = lambda: telemetry
    gate = server.execution_gate_for("gpu0")
    self.assertTrue(gate.try_acquire_exclusive())
    try:
      result = server.prepare_capacity({
        "runtimeName": "strata",
        "jobSpec": {"resourceRequest": {"vramRequiredMb": 20000}}
      }, server.DEFAULT_RUNTIME_REGISTRY)
    finally:
      gate.release(shared=False)
    self.assertFalse(result["prepared"])
    self.assertTrue(result["busy"])

  def test_capacity_prepare_runs_admission_under_manager_gate(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576}]
    }
    result = server.prepare_capacity({
      "runtimeName": "strata",
      "jobSpec": {"resourceRequest": {"vramRequiredMb": 20000}}
    }, server.DEFAULT_RUNTIME_REGISTRY)
    self.assertTrue(result["prepared"])
    self.assertEqual(result["capacity"]["decision"], "fits")

  def test_strata_probe_requires_idle_grace_and_no_in_flight_request(self):
    now = time.time()
    status = {
      "service": "strata",
      "loaded": True,
      "started": now - 900,
      "activity": {"in_flight": 0, "last_request_at": now - 301}
    }
    server.request_strata_json = lambda *_args, **_kwargs: status
    server.idle_grace_seconds = lambda: 300
    entry = {
      "runtimeName": "strata", "gpuExpected": True,
      "activityProbe": "strata-status", "dischargeKind": "strata"
    }

    self.assertEqual(server.observe_runtime_activity("strata", entry)["state"], "idle")
    status["activity"]["in_flight"] = 1
    self.assertEqual(server.observe_runtime_activity("strata", entry)["state"], "active")
    status["activity"]["in_flight"] = 0
    status["activity"]["last_request_at"] = now - 30
    self.assertEqual(server.observe_runtime_activity("strata", entry)["state"], "cooldown")
    del status["activity"]["in_flight"]
    self.assertEqual(server.observe_runtime_activity("strata", entry)["state"], "unknown")

  def test_strata_discharge_waits_for_idle_and_verifies_unloaded_state(self):
    loaded = {"value": True}
    calls = []
    entry = {
      "runtimeName": "strata", "gpuExpected": True,
      "activityProbe": "strata-status", "dischargeKind": "strata"
    }
    server.idle_grace_seconds = lambda: 0

    def fake_status(pathname, payload=None, timeout_sec=30):
      calls.append((pathname, payload))
      if pathname == "/v1/unload":
        loaded["value"] = False
        return {"loaded": False}
      return {
        "service": "strata", "loaded": loaded["value"], "started": time.time() - 10,
        "activity": {"in_flight": 0, "last_request_at": time.time() - 10}
      }

    server.request_strata_json = fake_status
    result = server.discharge_runtime("strata", entry)
    self.assertTrue(result["success"], result)
    self.assertEqual(calls.count(("/v1/unload", {})), 1)
    self.assertEqual(calls[-1][0], "/v1/status")

  def test_strata_discharge_refuses_active_or_unknown_state(self):
    entry = {
      "runtimeName": "strata", "gpuExpected": True,
      "activityProbe": "strata-status", "dischargeKind": "strata"
    }
    server.observe_runtime_activity = lambda *_args, **_kwargs: {"state": "active"}
    server.request_strata_json = lambda *_args, **_kwargs: self.fail("must not unload an active model")
    result = server.discharge_runtime("strata", entry)
    self.assertFalse(result["success"])
    self.assertIn("active", result["reason"])

  def test_strata_chat_job_loads_through_housekeeper_before_request(self):
    loaded = {"value": False}
    calls = []
    entry = {
      "runtimeName": "strata", "gpuExpected": True,
      "activityProbe": "strata-status", "dischargeKind": "strata"
    }
    registry = {"strata": entry}

    def fake_status(_entry):
      return {
        "service": "strata", "status": "running", "loaded": loaded["value"],
        "gpuObserved": loaded["value"], "gpuExpected": True
      }

    def fake_request(pathname, payload=None, timeout_sec=30):
      calls.append((pathname, payload))
      if pathname == "/v1/load":
        loaded["value"] = True
        return {"loaded": True}
      return {"choices": [{"message": {"content": "queued strata reply"}}]}

    server.parse_runtime_status = fake_status
    server.request_strata_json = fake_request
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {"GPU_HOUSEKEEPER_PYA_DIR": observation_dir}):
      result = server.execute_strata_job({
        "runtimeName": "strata",
        "profileName": "qwen3.8:27b",
        "jobSpec": {
          "kind": "strata-chat",
          "payload": {"model": "qwen3.8:27b", "messages": [], "stream": False}
        }
      }, registry)
      records = server.model_loading_observations()

    self.assertEqual(result["choices"][0]["message"]["content"], "queued strata reply")
    self.assertEqual([item[0] for item in calls], ["/v1/load", "/v1/chat/completions"])
    self.assertTrue(server._PROFILES["qwen3.8:27b"]["loaded"])
    self.assertEqual(len(records), 1)
    self.assertEqual(records[0]["runtime name"], "strata")
    self.assertEqual(records[0]["model name"], "qwen3.8:27b")
    self.assertEqual(records[0]["load source"], "strata /v1/load elapsed")
    self.assertGreater(records[0]["loading seconds"], 0)

  def test_explicit_profile_discharge_dispatches_to_strata_hook(self):
    entry = {
      "runtimeName": "strata", "gpuExpected": True,
      "activityProbe": "strata-status", "dischargeKind": "strata"
    }
    server._PROFILES["strata-profile"] = {
      "profileName": "strata-profile", "runtimeName": "strata", "loaded": True
    }
    original_discharge_runtime = server.discharge_runtime
    calls = []
    server.discharge_runtime = lambda runtime_name, runtime_entry: calls.append((runtime_name, runtime_entry)) or {
      "success": True, "runtimeName": runtime_name, "reason": "verified"
    }
    try:
      result = server.discharge({"profileName": "strata-profile"}, {"strata": entry})
    finally:
      server.discharge_runtime = original_discharge_runtime
    self.assertTrue(result["discharged"])
    self.assertEqual(calls, [("strata", entry)])

  def test_managed_capacity_handoff_reclaims_idle_strata_then_rechecks_vram(self):
    telemetry = iter([
      {"available": True, "devices": [{
        "deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 22000, "vramFreeMb": 2576
      }]},
      {"available": True, "devices": [{
        "deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 4000, "vramFreeMb": 20576
      }]}
    ])
    server.parse_nvidia_smi = lambda: next(telemetry)
    server.managed_gpu_processes = lambda _registry: {
      "available": True,
      "runtimes": {"strata": {"usedMemoryMb": 0}},
      "unmanagedProcesses": []
    }
    server.idle_grace_seconds = lambda: 0
    loaded = {"value": True}

    def fake_strata(pathname, payload=None, timeout_sec=30):
      if pathname == "/v1/unload":
        loaded["value"] = False
        return {"loaded": False}
      return {
        "service": "strata", "loaded": loaded["value"], "started": time.time() - 10,
        "activity": {"in_flight": 0, "last_request_at": time.time() - 10}
      }

    server.request_strata_json = fake_strata
    registry = {
      "huggingface": {"runtimeName": "huggingface"},
      "strata": {
        "runtimeName": "strata", "gpuExpected": True,
        "activityProbe": "strata-status", "dischargeKind": "strata"
      }
    }
    result = server.ensure_capacity_for_job(self.target_job(), registry)
    self.assertEqual(result["decision"], "reclaimed")
    self.assertEqual(result["discharged"], ["strata"])
    self.assertEqual(result["freeBeforeMb"], 20576)

  def test_run_docker_reports_argument_size_limit(self):
    with patch.object(server.subprocess, "run", side_effect=OSError(server.errno.E2BIG, "Argument list too long")):
      result = server.run_docker(["run", "strata-helper"])

    self.assertFalse(result["success"])
    self.assertEqual(result["status"], "argument-too-long")
    self.assertIn("Argument list too long", result["message"])

  def test_strata_loopback_api_streams_large_payload_on_stdin_not_docker_argv(self):
    original_url = os.environ.get("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL")
    original_image = os.environ.get("GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE")
    original_api_key = os.environ.get("STRATA_API_KEY")
    large_prompt = "context-data-" * 24000
    payload = {"messages": [{"role": "user", "content": large_prompt}]}
    os.environ["GPU_HOUSEKEEPER_STRATA_RUNTIME_URL"] = "http://127.0.0.1:8081"
    os.environ["GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE"] = "test-housekeeper:local"
    os.environ.pop("STRATA_API_KEY", None)
    calls = []

    def fake_run_docker(args, timeout_sec=8, **kwargs):
      calls.append((args, timeout_sec, kwargs))
      return {"success": True, "stdout": '{"choices":[]}'}

    server.run_docker = fake_run_docker
    try:
      result = server.request_strata_json("/v1/chat/completions", payload, timeout_sec=45)
    finally:
      server.run_docker = self.orig_run_docker
      for name, value in (
        ("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL", original_url),
        ("GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE", original_image),
        ("STRATA_API_KEY", original_api_key)
      ):
        if value is None:
          os.environ.pop(name, None)
        else:
          os.environ[name] = value

    self.assertEqual(result, {"choices": []})
    self.assertEqual(len(calls), 1)
    args, _timeout, kwargs = calls[0]
    self.assertLess(max(map(len, args)), 4096)
    self.assertNotIn(payload["messages"][0]["content"], args)
    self.assertEqual(kwargs["input_text"], server.json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

  def test_strata_loopback_api_uses_host_network_helper(self):
    original_url = os.environ.get("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL")
    original_image = os.environ.get("GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE")
    original_api_key = os.environ.get("STRATA_API_KEY")
    os.environ["GPU_HOUSEKEEPER_STRATA_RUNTIME_URL"] = "http://127.0.0.1:8081"
    os.environ["GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE"] = "test-housekeeper:local"
    os.environ.pop("STRATA_API_KEY", None)
    calls = []
    server.run_docker = lambda args, timeout_sec=8, input_text=None: calls.append((args, timeout_sec, input_text)) or {
      "success": True, "stdout": '{"service":"strata","loaded":true}'
    }
    try:
      result = server.request_strata_json("/v1/status")
    finally:
      server.run_docker = self.orig_run_docker
      for name, value in (
        ("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL", original_url),
        ("GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE", original_image),
        ("STRATA_API_KEY", original_api_key)
      ):
        if value is None:
          os.environ.pop(name, None)
        else:
          os.environ[name] = value
    self.assertTrue(result["loaded"])
    args = calls[0][0]
    self.assertIn("--network", args)
    self.assertIn("host", args)
    self.assertIn("test-housekeeper:local", args)
    self.assertIn("http://127.0.0.1:8081/v1/status", args)

  def test_strata_runtime_is_added_only_when_loopback_url_is_configured(self):
    original_url = os.environ.get("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL")
    original_registry = os.environ.get("GPU_HOUSEKEEPER_RUNTIME_REGISTRY")
    os.environ.pop("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL", None)
    os.environ.pop("GPU_HOUSEKEEPER_RUNTIME_REGISTRY", None)
    try:
      self.assertNotIn("strata", server.load_runtime_registry())
      os.environ["GPU_HOUSEKEEPER_STRATA_RUNTIME_URL"] = "http://127.0.0.1:8081"
      entry = server.load_runtime_registry()["strata"]
      self.assertEqual(entry["activityProbe"], "strata-status")
      self.assertEqual(entry["dischargeKind"], "strata")
      self.assertEqual(entry["containerName"], "")
    finally:
      for name, value in (
        ("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL", original_url),
        ("GPU_HOUSEKEEPER_RUNTIME_REGISTRY", original_registry)
      ):
        if value is None:
          os.environ.pop(name, None)
        else:
          os.environ[name] = value

  def test_strata_mac_api_calls_use_native_loopback_http_without_docker(self):
    class FakeResponse:
      def __enter__(self):
        return self

      def __exit__(self, *_args):
        return False

      def read(self):
        return b'{"service":"strata","loaded":true}'

    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8080",
      "GPU_HOUSEKEEPER_DEVICE_BACKEND": "apple-unified"
    }), patch.object(server, "urlopen", return_value=FakeResponse()) as urlopen, \
         patch.object(server, "run_docker") as run_docker:
      result = server.request_strata_json("/v1/status")

    self.assertTrue(result["loaded"])
    self.assertEqual(urlopen.call_args.args[0].full_url, "http://127.0.0.1:8080/v1/status")
    run_docker.assert_not_called()


class WebPTranscodeTests(unittest.TestCase):
  def _request_with_image(self, url):
    return {"messages": [
      {"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": url, "detail": "auto"}},
      ]},
    ]}

  def test_non_webp_payload_is_returned_unchanged_without_ffmpeg(self):
    request = self._request_with_image("data:image/png;base64,aGVsbG8=")
    with patch.object(server.subprocess, "run") as run:
      result = server.transcode_webp_images(request)
    self.assertIs(result, request)
    run.assert_not_called()

  def test_invalid_webp_base64_raises(self):
    request = self._request_with_image("data:image/webp;base64,!!!not-base64!!!")
    with self.assertRaises(RuntimeError):
      server.transcode_webp_images(request)

  @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not available")
  def test_webp_data_url_is_rewritten_to_png(self):
    import subprocess as _subprocess
    with tempfile.TemporaryDirectory() as tmp:
      source = os.path.join(tmp, "in.png")
      webp = os.path.join(tmp, "in.webp")
      _subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=4x4",
         "-frames:v", "1", source], check=True, capture_output=True)
      _subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source, webp], check=True, capture_output=True)
      with open(webp, "rb") as handle:
        url = "data:image/webp;base64," + base64.b64encode(handle.read()).decode("ascii")
    request = self._request_with_image(url)
    result = server.transcode_webp_images(request)
    new_url = result["messages"][0]["content"][1]["image_url"]["url"]
    self.assertTrue(new_url.startswith("data:image/png;base64,"))
    decoded = base64.b64decode(new_url.split(",", 1)[1])
    self.assertTrue(decoded.startswith(b"\x89PNG\r\n\x1a\n"))
    # The caller's payload is not mutated.
    self.assertEqual(request["messages"][0]["content"][1]["image_url"]["url"], url)


class HousekeeperLlamaCppTests(unittest.TestCase):
  def test_status_names_only_a_ready_llama_cpp_model(self):
    entry = {"runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai", "openaiModelId": "owner/model"}
    with patch.object(server, "request_llama_cpp_json", side_effect=[{"status": "loading"}, {"status": "ok"}]):
      self.assertFalse(server.parse_runtime_status(entry).get("model"))
      self.assertEqual(server.parse_runtime_status(entry).get("model"), "owner/model")

  def test_strata_runtime_is_not_registered_without_runtime_url(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": "[]",
      "GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": ""
    }, clear=False):
      registry = server.load_runtime_registry()
    self.assertNotIn("strata", registry)

  def test_llama_cpp_runtime_is_registered_only_when_configured(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": "",
      "GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL": ""
    }, clear=False):
      self.assertNotIn("llama.cpp", server.load_runtime_registry())

    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": "",
      "GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL": "http://127.0.0.1:8082",
      "GPU_HOUSEKEEPER_LLAMACPP_VRAM_REQUIRED_MB": "8000"
    }, clear=False):
      entry = server.load_runtime_registry()["llama.cpp"]

    self.assertEqual(entry["runtimeMode"], "llama.cpp-openai")
    self.assertEqual(entry["runtimeUrl"], "http://127.0.0.1:8082")
    self.assertEqual(entry["minimumVramRequiredMb"], 8000)
    self.assertEqual(entry["activityProbe"], "llama.cpp-housekeeper")
    self.assertEqual(entry["dischargeKind"], "")

  def test_llama_cpp_runtime_registers_dedicated_container_actions(self):
    raw = json.dumps([{
      "runtimeName": "llama.cpp",
      "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://llamampere-qwen4:8082",
      "containerName": "llamampere-qwen4",
      "defaultContextLength": 262144
    }])
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": raw,
      "GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL": "http://llamampere-qwen4:8082",
      "GPU_HOUSEKEEPER_LLAMACPP_CONTAINER": "llamampere-qwen4",
      "GPU_HOUSEKEEPER_LLAMACPP_MODEL_ID": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
      "GPU_HOUSEKEEPER_LLAMACPP_KEEP_WARM": "true",
      "GPU_HOUSEKEEPER_LLAMACPP_READY_TIMEOUT_SEC": "300",
      "GPU_HOUSEKEEPER_LLAMACPP_COMMAND": "",
      "GPU_HOUSEKEEPER_LLAMACPP_ARGS": "[]"
    }):
      entry = server.load_runtime_registry()["llama.cpp"]

    self.assertEqual(entry["containerName"], "llamampere-qwen4")
    self.assertEqual(entry["beginAction"], ["start", "llamampere-qwen4"])
    self.assertEqual(entry["stopAction"], ["stop", "llamampere-qwen4"])
    self.assertEqual(entry["openaiModelId"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF")
    self.assertTrue(entry["keepWarm"])
    self.assertEqual(entry["runtimeReadyTimeoutSec"], 60)
    self.assertEqual(entry["defaultContextLength"], 262144)
    self.assertNotEqual(entry.get("actionDriver"), "native-process")

  def test_llama_cpp_env_registers_admission_context_length(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": "[]",
      "GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL": "http://llamampere-qwen4:8082",
      "GPU_HOUSEKEEPER_LLAMACPP_CONTEXT_LENGTH": "65536",
      "GPU_HOUSEKEEPER_LLAMACPP_DEFAULT_CONTEXT_LENGTH": ""
    }, clear=False):
      entry = server.load_runtime_registry()["llama.cpp"]
    self.assertEqual(entry["defaultContextLength"], 65536)

  def test_llama_cpp_json_registry_context_wins_over_env(self):
    raw = json.dumps([{
      "runtimeName": "llama.cpp",
      "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://llamampere-qwen4:8082",
      "containerName": "llamampere-qwen4",
      "defaultContextLength": 262144
    }])
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": raw,
      "GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL": "http://llamampere-qwen4:8082",
      "GPU_HOUSEKEEPER_LLAMACPP_CONTEXT_LENGTH": "65536",
      "GPU_HOUSEKEEPER_LLAMACPP_DEFAULT_CONTEXT_LENGTH": "65536"
    }, clear=False):
      entry = server.load_runtime_registry()["llama.cpp"]
    self.assertEqual(entry["defaultContextLength"], 262144)

  def test_llama_cpp_container_endpoint_uses_compose_network_directly(self):
    class FakeResponse:
      def __enter__(self):
        return self

      def __exit__(self, *_args):
        return None

      def read(self):
        return b'{"status":"ok"}'

    runtime_entry = {
      "runtimeName": "llama.cpp",
      "runtimeUrl": "http://llamampere-qwen4:8082",
      "containerName": "llamampere-qwen4"
    }
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_LLAMACPP_API_KEY": ""}), \
         patch.object(server, "urlopen", return_value=FakeResponse()) as urlopen, \
         patch.object(server, "run_docker") as run_docker:
      result = server.request_llama_cpp_json("/health", None, runtime_entry=runtime_entry)

    self.assertEqual(result, {"status": "ok"})
    self.assertEqual(urlopen.call_args.args[0].full_url, "http://llamampere-qwen4:8082/health")
    run_docker.assert_not_called()

  def test_llama_cpp_container_streams_openai_chunks_to_the_managed_job(self):
    class FakeResponse:
      def __enter__(self):
        return self

      def __exit__(self, *_args):
        return False

      def __iter__(self):
        events = [
          {"id": "upstream", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
          {"id": "upstream", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
          {"id": "upstream", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        ]
        for event in events:
          yield f"data: {json.dumps(event)}\n".encode()
          yield b"\n"
        yield b"data: [DONE]\n"
        yield b"\n"

    seen = []
    runtime_entry = {
      "runtimeName": "llama.cpp",
      "runtimeUrl": "http://llamampere-qwen4:8082",
      "containerName": "llamampere-qwen4"
    }
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_LLAMACPP_API_KEY": ""}), \
         patch.object(server._JOB_CONTEXT, "on_chunk", seen.append, create=True), \
         patch.object(server, "urlopen", return_value=FakeResponse()) as urlopen:
      result = server.request_llama_cpp_json(
        "/v1/chat/completions",
        {"model": "qwen4", "messages": [{"role": "user", "content": "hello"}], "stream": True},
        runtime_entry=runtime_entry
      )

    self.assertEqual(urlopen.call_args.args[0].get_header("Accept"), "text/event-stream")
    sent_payload = json.loads(urlopen.call_args.args[0].data)
    self.assertTrue(sent_payload["stream"])
    self.assertEqual(len(seen), 3)
    self.assertEqual(seen[1]["choices"][0]["delta"]["content"], "hello")
    self.assertEqual(result["choices"][0]["message"]["content"], "hello")
    self.assertEqual(result["choices"][0]["finish_reason"], "stop")

  def test_llama_cpp_catalog_reads_openai_model_ids(self):
    entry = {"runtimeName": "llama.cpp", "runtimeUrl": "http://127.0.0.1:8082"}
    with patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "llama_cpp_model_names", return_value=["qwen3.5:9b", "qwen3.8:9b"]):
      catalog = server.llama_cpp_model_catalog({"llama.cpp": entry})

    self.assertTrue(catalog["available"])
    self.assertEqual(catalog["models"], [{"name": "qwen3.5:9b"}, {"name": "qwen3.8:9b"}])

  def test_llama_cpp_chat_executes_via_managed_endpoint_and_records_profile(self):
    runtime_entry = {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://127.0.0.1:8082", "gpuExpected": True
    }
    registry = {"llama.cpp": runtime_entry}
    job = {
      "runtimeName": "llama.cpp", "profileName": "qwen3.8:9b",
      "jobSpec": {
        "kind": "llama.cpp-chat",
        "payload": {"model": "qwen3.8:9b", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    answer = {"choices": [{"message": {"content": "managed llama answer"}}]}
    previous_profile = server._PROFILES.pop("qwen3.8:9b", None)
    with patch.object(server, "ensure_runtime_ready") as ensure_ready, \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", return_value=answer) as request:
      try:
        result = server.execute_llama_cpp_job(job, registry)
        profile_after = dict(server._PROFILES["qwen3.8:9b"])
      finally:
        server._PROFILES.pop("qwen3.8:9b", None)
        if previous_profile is not None:
          server._PROFILES["qwen3.8:9b"] = previous_profile

    ensure_ready.assert_called_once_with(registry, "llama.cpp")
    request.assert_called_once()
    self.assertEqual(request.call_args.args[0], "/v1/chat/completions")
    self.assertEqual(request.call_args.args[1]["model"], "qwen3.8:9b")
    self.assertFalse(request.call_args.args[1]["stream"])
    self.assertEqual(result, answer)
    self.assertTrue(profile_after["loaded"])

  def test_llama_cpp_chat_retries_no_tool_peg_native_failure_once(self):
    runtime_entry = {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://127.0.0.1:8082", "gpuExpected": True
    }
    registry = {"llama.cpp": runtime_entry}
    job = {
      "runtimeName": "llama.cpp", "profileName": "qwen3.8:9b",
      "jobSpec": {
        "kind": "llama.cpp-chat",
        "payload": {
          "model": "qwen3.8:9b",
          "messages": [{"role": "user", "content": "Summarize this."}]
        }
      }
    }
    peg_error = RuntimeError(
      'llama.cpp API request failed (500): {"error":{"code":500,"message":'
      '"The model produced output that does not match the expected peg-native format"}}')
    ok = {"choices": [{"message": {"role": "assistant", "content": "summary"}}]}
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", side_effect=[peg_error, ok]) as request:
      result = server.execute_llama_cpp_job(job, registry)
    self.assertEqual(result, ok)
    self.assertEqual(request.call_count, 2)
    self.assertEqual(request.call_args_list[1].args[1].get("reasoning_effort"), "none")

  def test_llama_cpp_chat_returns_recoverable_message_on_truncated_tool_call(self):
    runtime_entry = {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://127.0.0.1:8082", "gpuExpected": True
    }
    registry = {"llama.cpp": runtime_entry}
    job = {
      "runtimeName": "llama.cpp", "profileName": "qwen3.8:9b",
      "jobSpec": {
        "kind": "llama.cpp-chat",
        "payload": {
          "model": "qwen3.8:9b",
          "messages": [{"role": "user", "content": "hello"}],
          "tools": [{"type": "function", "function": {"name": "write_file"}}]
        }
      }
    }
    parse_error = (
      "llama.cpp API request failed (500): {\"error\":{\"code\":500,\"message\":"
      "\"Failed to parse tool call arguments as JSON: parse error at line 1, "
      "column 4549: invalid string: missing closing quote; last read: "
      "'\\\"#!/usr/bin/env bash\\\\nphase one'\"}}"
    )
    previous_profile = server._PROFILES.pop("qwen3.8:9b", None)
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", side_effect=RuntimeError(parse_error)) as request:
      try:
        result = server.execute_llama_cpp_job(job, registry)
      finally:
        server._PROFILES.pop("qwen3.8:9b", None)
        if previous_profile is not None:
          server._PROFILES["qwen3.8:9b"] = previous_profile

    self.assertEqual(request.call_count, 2)
    choice = result["choices"][0]
    message = choice["message"]
    self.assertEqual(message["role"], "assistant")
    self.assertNotIn("tool_calls", message)
    self.assertIn("invalid tool-call JSON", message["content"])
    self.assertNotIn("file", message["content"])
    self.assertEqual(choice["finish_reason"], "stop")

    payload = job["jobSpec"]["payload"]
    payload.update(reasoning_effort="high", max_tokens=163840)
    valid = {"choices": [{"message": {"tool_calls": [{"function": {
      "name": "write_file", "arguments": json.dumps({"content": "abc" * 20000})
    }}]}, "finish_reason": "tool_calls"}]}
    with patch.dict(server._PROFILES), patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", side_effect=[RuntimeError(parse_error), valid]) as request:
      self.assertIs(server.execute_llama_cpp_job(job, registry), valid)
      first, second = request.call_args_list
      self.assertEqual(first.args[1]["reasoning_effort"], "high")
      self.assertEqual(second.args[1], dict(first.args[1], reasoning_effort="none"))
      request.reset_mock(side_effect=True)
      request.side_effect = RuntimeError("stream: Failed to parse tool call arguments as JSON")
      server.execute_llama_cpp_job(job, registry)
      request.assert_called_once()

  def test_llama_cpp_history_default_and_retry(self):
    mriczo = "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF"
    default = {"chat_template_kwargs": {"preserve_thinking": False}}
    extra = {"chat_template_kwargs": {"enable_thinking": True}}
    cases = [
      (mriczo, {}, default),
      ("jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF", {}, default),
      ("ukisai/Swift-Qwen4-35B-A3B-GGUF", extra,
       {"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False}}),
      (mriczo + "-other", {}, {}), ("", {}, {})
    ]
    for option in [{"preserve_thinking": True}, {"preserve_thinking": False}, None, "invalid"]:
      opts = {"chat_template_kwargs": option}
      cases.append((mriczo, opts, opts))
    for model, options, expected in cases:
      payload = {"model": "qwen4", "tools": [{"type": "function"}], **options}
      original = json.loads(json.dumps(payload))
      job = {"jobSpec": {"kind": "llama.cpp-chat", "payload": payload}}
      status = {"status": "running", "loaded": True, "model": model}
      error = RuntimeError("llama.cpp API request failed (500): Failed to parse tool call arguments as JSON")
      with self.subTest(model=model, options=options), patch.dict(server._PROFILES), \
           patch.object(server, "ensure_runtime_ready"), patch.object(server, "parse_runtime_status", return_value=status), \
           patch.object(server, "request_llama_cpp_json", side_effect=[error, {"choices": []}]) as send:
        server.execute_llama_cpp_job(job, {"llama.cpp": {}})
        self.assertEqual(payload, original)
        first, retry = send.call_args_list
        self.assertEqual(first.args[1], {**original, **expected, "stream": False})
        self.assertEqual(retry.args[1], dict(first.args[1], reasoning_effort="none"))

  def test_llama_cpp_chat_returns_recoverable_message_on_unsupported_image_input(self):
    runtime_entry = {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://127.0.0.1:8082", "gpuExpected": True
    }
    registry = {"llama.cpp": runtime_entry}
    job = {
      "runtimeName": "llama.cpp", "profileName": "qwen3.8:9b",
      "jobSpec": {
        "kind": "llama.cpp-chat",
        "payload": {
          "model": "qwen3.8:9b",
          "messages": [{
            "role": "user",
            "content": [
              {"type": "text", "text": "what is this?"},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
            ]
          }]
        }
      }
    }
    image_error = (
      "llama.cpp API request failed (500): {\"error\":{\"code\":500,\"message\":"
      "\"image input is not supported - hint: if this is unexpected, you may "
      "need to provide the mmproj\",\"type\":\"server_error\"}}"
    )
    previous_profile = server._PROFILES.pop("qwen3.8:9b", None)
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", side_effect=RuntimeError(image_error)) as request:
      try:
        result = server.execute_llama_cpp_job(job, registry)
      finally:
        server._PROFILES.pop("qwen3.8:9b", None)
        if previous_profile is not None:
          server._PROFILES["qwen3.8:9b"] = previous_profile

    # An image request to a model without a vision projector must not fail the
    # job with an opaque 500. It returns a normal completion with an assistant
    # message so the turn survives and the agent can adapt (continue with text).
    self.assertEqual(request.call_count, 1)
    choice = result["choices"][0]
    message = choice["message"]
    self.assertEqual(message["role"], "assistant")
    self.assertNotIn("tool_calls", message)
    self.assertTrue(message["content"])
    self.assertEqual(choice["finish_reason"], "stop")

  def test_llama_cpp_chat_does_not_retry_unrelated_runtime_failures(self):
    runtime_entry = {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://127.0.0.1:8082", "gpuExpected": True
    }
    registry = {"llama.cpp": runtime_entry}
    job = {
      "runtimeName": "llama.cpp", "profileName": "qwen3.8:9b",
      "jobSpec": {
        "kind": "llama.cpp-chat",
        "payload": {"model": "qwen3.8:9b", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", side_effect=RuntimeError(
           "llama.cpp API request failed (503): model is loading"
         )) as request:
      with self.assertRaises(RuntimeError):
        server.execute_llama_cpp_job(job, registry)

    self.assertEqual(request.call_count, 1)

  def test_llama_cpp_discharge_refuses_an_active_server(self):
    entry = {"runtimeName": "llama.cpp", "dischargeKind": "llama.cpp"}
    with patch.object(server, "observe_runtime_activity", return_value={"state": "active"}), \
         patch.object(server, "runtime_action") as runtime_action:
      result = server.discharge_runtime("llama.cpp", entry)

    self.assertFalse(result["success"])
    self.assertIn("active", result["reason"])
    runtime_action.assert_not_called()


class HousekeeperQwen4FastTests(unittest.TestCase):
  def test_runtime_registry_records_context_and_caps_ready_time_at_sixty_seconds(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": "",
      "GPU_HOUSEKEEPER_QWEN4_FAST_RUNTIME_URL": "http://qwen4-fast:8082",
      "GPU_HOUSEKEEPER_QWEN4_FAST_CONTAINER": "qwen4-fast",
      "GPU_HOUSEKEEPER_QWEN4_FAST_CONTEXT_LENGTH": "1048576",
      "GPU_HOUSEKEEPER_QWEN4_FAST_VRAM_REQUIRED_MB": "22500",
      "GPU_HOUSEKEEPER_QWEN4_FAST_KEEP_WARM": "true",
      "GPU_HOUSEKEEPER_QWEN4_FAST_READY_TIMEOUT_SEC": "600"
    }, clear=False):
      entry = server.load_runtime_registry()["qwen4_fast"]

    self.assertEqual(entry["runtimeMode"], "qwen4-fast-openai")
    self.assertEqual(entry["runtimeUrl"], "http://qwen4-fast:8082")
    self.assertEqual(entry["containerName"], "qwen4-fast")
    self.assertEqual(entry["defaultContextLength"], 1048576)
    self.assertEqual(entry["minimumVramRequiredMb"], 22500)
    self.assertEqual(entry["runtimeReadyTimeoutSec"], 60)
    self.assertTrue(entry["keepWarm"])
    self.assertEqual(entry["dischargeKind"], "qwen4_fast")

  def test_status_and_catalog_read_qwen4_fast_openai_metadata(self):
    entry = {
      "runtimeName": "qwen4_fast", "runtimeMode": "qwen4-fast-openai",
      "runtimeUrl": "http://qwen4-fast:8082", "containerName": "qwen4-fast",
      "defaultContextLength": 1048576, "gpuExpected": True
    }
    with patch.object(server, "request_qwen4_fast_json", side_effect=[
      {"status": "ok", "model": "qwen4-fast-1m-iq3_xxs", "backend": "iq3_xxs (kv=int4, max_seq=1048576, gpu=NVIDIA GeForce RTX 3090)"},
      {"status": "ok", "model": "qwen4-fast-1m-iq3_xxs", "backend": "iq3_xxs (kv=int4, max_seq=1048576, gpu=NVIDIA GeForce RTX 3090)"},
      {"data": [{"id": "qwen4-fast-1m-iq3_xxs"}]}
    ]):
      status = server.parse_runtime_status(entry)
      catalog = server.qwen4_fast_model_catalog({"qwen4_fast": entry})

    self.assertEqual(status["status"], "running")
    self.assertTrue(status["loaded"])
    self.assertEqual(status["contextLength"], 1048576)
    self.assertTrue(status["gpuObserved"])
    self.assertEqual(catalog["models"], [{"name": "qwen4-fast-1m-iq3_xxs"}])

  def test_status_rejects_a_runtime_smaller_than_configured_context(self):
    entry = {
      "runtimeName": "qwen4_fast", "runtimeMode": "qwen4-fast-openai",
      "runtimeUrl": "http://qwen4-fast:8082", "defaultContextLength": 1048576
    }
    with patch.object(server, "request_qwen4_fast_json", return_value={
      "status": "ok", "model": "qwen4-fast-1m-iq3_xxs",
      "backend": "iq3_xxs (kv=int4, max_seq=262144, gpu=NVIDIA GeForce RTX 3090)"
    }):
      status = server.parse_runtime_status(entry)

    self.assertEqual(status["status"], "unknown")
    self.assertEqual(status["contextLength"], 262144)
    self.assertIn("1048576 configured", status["message"])

  def test_qwen4_fast_chat_uses_managed_endpoint_and_records_profile(self):
    entry = {
      "runtimeName": "qwen4_fast", "runtimeMode": "qwen4-fast-openai",
      "runtimeUrl": "http://qwen4-fast:8082", "gpuExpected": True
    }
    registry = {"qwen4_fast": entry}
    profile_name = "qwen4-fast-1m-iq3_xxs"
    job = {
      "runtimeName": "qwen4_fast", "profileName": profile_name,
      "jobSpec": {
        "kind": "qwen4-fast-chat",
        "payload": {"messages": [{"role": "user", "content": "hello"}], "resourceRequest": {"vramRequiredMb": 22500}}
      }
    }
    answer = {"choices": [{"message": {"content": "managed qwen answer"}}]}
    with patch.object(server, "ensure_runtime_ready") as ensure_ready, \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_qwen4_fast_json", return_value=answer) as request:
      result = server.execute_qwen4_fast_job(job, registry)

    ensure_ready.assert_called_once_with(registry, "qwen4_fast")
    request.assert_called_once()
    self.assertEqual(request.call_args.args[0], "/v1/chat/completions")
    self.assertEqual(request.call_args.args[1]["model"], profile_name)
    self.assertNotIn("resourceRequest", request.call_args.args[1])
    self.assertFalse(request.call_args.args[1]["stream"])
    self.assertEqual(result, answer)
    self.assertTrue(server._PROFILES[profile_name]["loaded"])
    server._PROFILES.pop(profile_name, None)

  def test_qwen4_fast_job_requires_its_chat_kind(self):
    result = server.submit_job({
      "handleId": "qwen4-fast-invalid",
      "runtimeName": "qwen4_fast",
      "profileName": "qwen4-fast",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {}}
    })

    self.assertFalse(result["accepted"])
    self.assertIn("qwen4-fast-chat", result["error"])

  def test_qwen4_fast_discharge_refuses_an_active_server(self):
    entry = {"runtimeName": "qwen4_fast", "dischargeKind": "qwen4_fast"}
    with patch.object(server, "observe_runtime_activity", return_value={"state": "active"}), \
         patch.object(server, "runtime_action") as runtime_action:
      result = server.discharge_runtime("qwen4_fast", entry)

    self.assertFalse(result["success"])
    self.assertIn("active", result["reason"])
    runtime_action.assert_not_called()


class HousekeeperComfyuiTests(unittest.TestCase):
  def setUp(self):
    self.orig_parse_runtime_status = server.parse_runtime_status
    self.orig_runtime_action = server.runtime_action
    self.orig_request_comfyui_json = server.request_comfyui_json
    self.orig_poll_comfyui_history = server.poll_comfyui_history
    self.orig_urlopen = server.urlopen
    server._PROFILES.clear()
    server._JOBS.clear()

  def tearDown(self):
    server.parse_runtime_status = self.orig_parse_runtime_status
    server.runtime_action = self.orig_runtime_action
    server.request_comfyui_json = self.orig_request_comfyui_json
    server.poll_comfyui_history = self.orig_poll_comfyui_history
    server.urlopen = self.orig_urlopen
    server._PROFILES.clear()
    server._JOBS.clear()

  def test_submit_accepts_comfyui_teaching_stage_jobs(self):
    server.parse_runtime_status = lambda _entry: {
      "status": "stopped", "gpuExpected": True, "gpuObserved": None
    }
    prompt = {"1": {"inputs": {}}}
    for kind in ["comfyui-draw", "comfyui-say", "comfyui-hear", "comfyui-prompt"]:
      result = server.submit_job({
        "handleId": f"handle-{kind}",
        "runtimeName": "comfyui",
        "profileName": kind,
        "jobSpec": {"kind": kind, "prompt": prompt}
      })
      self.assertTrue(result["accepted"], kind)

    bad = server.submit_job({
      "handleId": "bad",
      "runtimeName": "comfyui",
      "profileName": "draw",
      "jobSpec": {"kind": "comfyui-draw"}
    })
    self.assertFalse(bad["accepted"])

  def test_submit_expands_simple_comfyui_spec_at_acceptance(self):
    server.parse_runtime_status = lambda _entry: {
      "status": "stopped", "gpuExpected": True, "gpuObserved": None
    }
    with tempfile.TemporaryDirectory() as directory:
      path = pathlib.Path(directory) / "t2i.json"
      path.write_text(json.dumps({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "fixture-unet.safetensors"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "fixture-clip.safetensors"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "placeholder", "clip": ["2", 0]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 4, "cfg": 1.0, "model": ["1", 0], "positive": ["3", 0], "latent_image": ["4", 0]}}
      }))
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE": str(path)}):
        result = server.submit_job({
          "handleId": "simple-spec-accept",
          "runtimeName": "comfyui",
          "profileName": "comfyui-draw",
          "jobSpec": {"kind": "comfyui-draw", "prompt": {"positive": "a lantern", "width": 640, "steps": 8}}
        })
    self.assertTrue(result["accepted"], result)
    stored = server._JOBS[result["remoteJobId"]]
    prompt = stored["jobSpec"]["prompt"]
    self.assertEqual(prompt["3"]["inputs"]["text"], "a lantern")
    self.assertEqual(prompt["4"]["inputs"]["width"], 640)
    self.assertEqual(prompt["5"]["inputs"]["steps"], 8)
    self.assertEqual(prompt["1"]["inputs"]["unet_name"], "fixture-unet.safetensors")

  def test_comfyui_execution_posts_prompt_and_returns_history(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload))
      if pathname == "/prompt":
        self.assertEqual(payload["prompt"], {"1": {"inputs": {"text": "hello"}}})
        return {"prompt_id": "prompt-1"}
      if pathname == "/history/prompt-1":
        return {
          "prompt-1": {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"9": {"audio": [{"filename": "voice.wav"}]}}
          }
        }
      raise AssertionError(pathname)

    server.request_comfyui_json = fake_request
    result = server.execute_comfyui_job({
      "runtimeName": "comfyui",
      "profileName": "qwen-say",
      "jobSpec": {
        "kind": "comfyui-say",
        "prompt": {"1": {"inputs": {"text": "hello"}}}
      }
    }, {"comfyui": {"runtimeName": "comfyui", "gpuExpected": True}})

    self.assertEqual(calls[0][0], "/prompt")
    self.assertEqual(calls[1][0], "/history/prompt-1")
    self.assertEqual(result["promptId"], "prompt-1")
    self.assertEqual(result["kind"], "comfyui-say")
    self.assertIn("history", result)
    self.assertTrue(server._PROFILES["qwen-say"]["loaded"])

  def test_comfyui_hear_uploads_audio_from_housekeeper_network(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }

    def fake_urlopen(request, timeout=0):
      calls.append((request.full_url, request.data, request.headers, timeout))
      class Response:
        def __enter__(self):
          return self
        def __exit__(self, *_args):
          return False
        def read(self):
          return b'{"name":"uploaded.opus","subfolder":"input"}'
      return Response()

    def fake_request(pathname, payload=None, timeout_sec=600):
      if pathname == "/prompt":
        self.assertEqual(payload["prompt"]["4"]["inputs"]["audio"], "input/uploaded.opus")
        return {"prompt_id": "prompt-hear-1"}
      if pathname == "/history/prompt-hear-1":
        return {
          "prompt-hear-1": {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"2": {"text": ["heard"], "timestamps": ["timed"]}}
          }
        }
      raise AssertionError(pathname)

    server.urlopen = fake_urlopen
    server.request_comfyui_json = fake_request
    result = server.execute_comfyui_job({
      "runtimeName": "comfyui",
      "profileName": "qwen-hear",
      "jobSpec": {
        "kind": "comfyui-hear",
        "prompt": {"4": {"inputs": {"audio": "__pyash_housekeeper_audio__"}}},
        "audioInput": {
          "filename": "meeting.opus",
          "contentType": "audio/ogg",
          "dataBase64": base64.b64encode(b"audio-bytes").decode("ascii"),
          "promptPath": "4.inputs.audio"
        }
      }
    }, {"comfyui": {"runtimeName": "comfyui", "gpuExpected": True}})

    self.assertEqual(result["promptId"], "prompt-hear-1")
    self.assertEqual(len(calls), 1)
    self.assertEqual(calls[0][0], "http://host.docker.internal:8188/upload/audio")
    self.assertIn(b"audio-bytes", calls[0][1])

  def test_comfyui_hear_falls_back_to_image_upload_route(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }

    def fake_urlopen(request, timeout=0):
      calls.append((request.full_url, request.data, request.headers, timeout))
      if len(calls) < 3:
        raise HTTPError(request.full_url, 405, "Method Not Allowed", {}, None)
      class Response:
        def __enter__(self):
          return self
        def __exit__(self, *_args):
          return False
        def read(self):
          return b'{"name":"uploaded.opus","subfolder":"input"}'
      return Response()

    def fake_request(pathname, payload=None, timeout_sec=600):
      if pathname == "/prompt":
        self.assertEqual(payload["prompt"]["4"]["inputs"]["audio"], "input/uploaded.opus")
        return {"prompt_id": "prompt-hear-fallback"}
      if pathname == "/history/prompt-hear-fallback":
        return {"prompt-hear-fallback": {"status": {"completed": True}, "outputs": {"2": {"text": ["heard"]}}}}
      raise AssertionError(pathname)

    server.urlopen = fake_urlopen
    server.request_comfyui_json = fake_request
    result = server.execute_comfyui_job({
      "runtimeName": "comfyui",
      "profileName": "qwen-hear",
      "jobSpec": {
        "kind": "comfyui-hear",
        "prompt": {"4": {"inputs": {"audio": "__pyash_housekeeper_audio__"}}},
        "audioInput": {
          "filename": "meeting.opus",
          "contentType": "audio/ogg",
          "dataBase64": base64.b64encode(b"audio-bytes").decode("ascii"),
          "promptPath": "4.inputs.audio"
        }
      }
    }, {"comfyui": {"runtimeName": "comfyui", "gpuExpected": True}})

    self.assertEqual(result["promptId"], "prompt-hear-fallback")
    self.assertEqual([call[0] for call in calls], [
      "http://host.docker.internal:8188/upload/audio",
      "http://host.docker.internal:8188/upload/audio",
      "http://host.docker.internal:8188/upload/image",
    ])
    self.assertIn(b"audio-bytes", calls[-1][1])

  def test_comfyui_stopped_runtime_triggers_begin(self):
    actions = []
    statuses = iter([
      {"status": "exited", "gpuExpected": True, "gpuObserved": True},
      {"status": "running", "gpuExpected": True, "gpuObserved": True}
    ])
    server.parse_runtime_status = lambda _entry: next(statuses)
    server.runtime_action = lambda _registry, runtime_name, action_key: actions.append((runtime_name, action_key)) or {
      "success": True,
      "status": "running",
      "message": "started"
    }
    server.request_comfyui_json = lambda pathname, payload=None, timeout_sec=600: (
      {"prompt_id": "prompt-1"} if pathname == "/prompt" else {"prompt-1": {"outputs": {"1": {}}}}
    )

    server.execute_comfyui_job({
      "runtimeName": "comfyui",
      "profileName": "draw",
      "jobSpec": {"kind": "comfyui-draw", "prompt": {"1": {"inputs": {}}}}
    }, {"comfyui": {"runtimeName": "comfyui", "gpuExpected": True}})

    self.assertEqual(actions, [("comfyui", "beginAction")])

  def test_comfyui_cuda_context_error_restarts_idle_provider_and_retries(self):
    actions = []
    prompt_ids = iter(["prompt-first", "prompt-retry"])
    poll_count = {"value": 0}
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running",
    }
    server.runtime_action = lambda _registry, runtime_name, action_key: actions.append((runtime_name, action_key)) or {
      "success": True,
      "status": "running",
      "message": "restarted",
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      if pathname == "/prompt":
        return {"prompt_id": next(prompt_ids)}
      if pathname == "/queue":
        return {"queue_running": [], "queue_pending": []}
      raise AssertionError(pathname)

    def fake_poll(_prompt_id, _timeout_sec=None, **_kwargs):
      poll_count["value"] += 1
      if poll_count["value"] == 1:
        raise RuntimeError("CUDA error: operation not permitted")
      return {"outputs": {"9": {"audio": [{"filename": "voice.wav"}]}}}

    server.request_comfyui_json = fake_request
    server.poll_comfyui_history = fake_poll
    result = server.execute_comfyui_job({
      "runtimeName": "comfyui",
      "profileName": "qwen-say",
      "jobSpec": {
        "kind": "comfyui-say",
        "prompt": {"1": {"inputs": {"text": "hello"}}},
      },
    }, {
      "comfyui": {
        "runtimeName": "comfyui",
        "containerName": "comfyui",
        "gpuExpected": True,
        "activityProbe": "comfyui-queue",
        "dischargeKind": "comfyui",
      },
    })

    self.assertEqual(result["promptId"], "prompt-retry")
    self.assertEqual(actions, [("comfyui", "restartAction")])
    self.assertEqual(poll_count["value"], 2)


class HousekeeperComfyuiWorkloadTests(unittest.TestCase):
  def test_comfyui_workload_estimates_image_tokens_and_megapixels(self):
    graph = {
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "krea2_turbo_fp8_scaled.safetensors"}},
      "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_fp8_scaled.safetensors"}},
      "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red apple on a wooden table"}},
      "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
      "8": {"class_type": "KSampler", "inputs": {"steps": 4, "seed": 0}},
    }
    result = {
      "promptId": "prompt-1",
      "kind": "comfyui-draw",
      "history": {
        "prompt": [0, "prompt-1", graph, {}, ["10"]],
        "outputs": {
          "10": {"images": [{
            "filename": "housekeeper_00003_.png", "subfolder": "", "type": "output",
            "metadata": {"kind": "image", "width": 512, "height": 512},
          }]}
        },
      },
    }
    metrics = server.comfyui_workload_metrics(result)
    self.assertEqual(metrics["output images"], 1)
    self.assertAlmostEqual(metrics["output megapixels"], 0.262144)
    self.assertEqual(metrics["sampler steps"], 4)
    self.assertEqual(metrics["diffusion token steps"], 4096)
    self.assertGreater(metrics["text encoder tokens"], 0)

  def test_comfyui_workload_estimates_video_frames_and_output_counts(self):
    graph = {
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx-2.5-22b-test.safetensors"}},
      "7": {"class_type": "EmptyLTXVLatentVideo", "inputs": {
        "width": 768, "height": 512, "length": 97, "batch_size": 1
      }},
      "8": {"class_type": "KSampler", "inputs": {"steps": 8}},
    }
    result = {"history": {
      "prompt": [0, "p", graph, {}, ["10"]],
      "outputs": {"10": {"images": [{"filename": "clip.mp4", "metadata": {"width": 768, "height": 512}}]}},
    }}
    metrics = server.comfyui_workload_metrics(result)
    self.assertEqual(metrics["output videos"], 1)
    self.assertEqual(metrics["sampler steps"], 8)
    # LTX estimate: 24 x 16 spatial patches x ceil(97/8) frames x 8 steps.
    self.assertEqual(metrics["diffusion token steps"], 24 * 16 * 13 * 8)

  def test_comfyui_workload_observation_is_stored_and_aggregated(self):
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      server.record_runtime_call(
        host_id="mriczo", runtime_name="comfyui", model_name="comfyui-draw",
        job_kind="comfyui-draw", execution_seconds=21.5, outcome="success",
        workload_metrics={
          "output images": 1, "output megapixels": 0.262144,
          "sampler steps": 4, "diffusion token steps": 4096,
          "text encoder tokens": 3,
        },
        observed_at=now.isoformat().replace("+00:00", "Z"),
      )
      window = server.token_usage_window()
    self.assertEqual(window["jobCount"], 1)
    self.assertEqual(window["totalTokens"], 0)
    self.assertEqual(window["gpuSeconds"], 21.5)
    self.assertEqual(window["outputImages"], 1)
    self.assertEqual(window["outputMegapixels"], 0.262144)
    self.assertEqual(window["diffusionTokenSteps"], 4096)
    self.assertEqual(window["workloadTokens"], 4099)
    row = window["byRuntime"][0]
    self.assertEqual(row["runtimeName"], "comfyui")
    self.assertEqual(row["jobCount"], 1)
    self.assertEqual(row["gpuSeconds"], 21.5)
    self.assertEqual(row["outputImages"], 1)
    self.assertEqual(row["diffusionTokenSteps"], 4096)
    model = window["byModel"][0]
    self.assertEqual(model["modelName"], "comfyui-draw")
    self.assertEqual(model["workloadTokens"], 4099)


class HousekeeperKatagoTests(unittest.TestCase):
  def setUp(self):
    self.orig_parse_runtime_status = server.parse_runtime_status
    self.orig_runtime_action = server.runtime_action
    self.orig_docker_exec_json_line = server.docker_exec_json_line
    server.parse_runtime_status = lambda _entry: {
      "status": "stopped", "gpuExpected": True, "gpuObserved": None
    }
    server._PROFILES.clear()
    server._JOBS.clear()

  def tearDown(self):
    server.parse_runtime_status = self.orig_parse_runtime_status
    server.runtime_action = self.orig_runtime_action
    server.docker_exec_json_line = self.orig_docker_exec_json_line
    server._PROFILES.clear()
    server._JOBS.clear()

  def test_submit_accepts_katago_analysis_and_lifecycle_jobs(self):
    query = {"id": "q", "moves": [["B", "pd"]], "rules": "tromp-taylor"}
    analyze = server.submit_job({
      "handleId": "katago-one",
      "runtimeName": "katago",
      "profileName": "default",
      "jobSpec": {"kind": "katago-analyze", "query": query}
    })
    begin = server.submit_job({
      "handleId": "katago-two",
      "runtimeName": "katago",
      "profileName": "default",
      "jobSpec": {"kind": "katago-begin"}
    })
    bad = server.submit_job({
      "handleId": "katago-three",
      "runtimeName": "katago",
      "profileName": "default",
      "jobSpec": {"kind": "katago-analyze"}
    })

    self.assertTrue(analyze["accepted"])
    self.assertTrue(begin["accepted"])
    self.assertFalse(bad["accepted"])

  def test_katago_analysis_executes_inside_runtime_container(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }

    def fake_exec(container_name, args, payload, timeout_sec):
      calls.append((container_name, args, payload, timeout_sec))
      return {"id": payload["id"], "moveInfos": [{"move": "Q16", "visits": 8, "winrate": 0.6}]}

    server.docker_exec_json_line = fake_exec
    result = server.execute_katago_job({
      "runtimeName": "katago",
      "profileName": "default",
      "jobSpec": {
        "kind": "katago-analyze",
        "query": {"id": "q", "moves": [["B", "pd"]]},
        "timeoutSec": 33
      }
    }, {"katago": {"runtimeName": "katago", "containerName": "katago", "gpuExpected": True}})

    self.assertEqual(result["moveInfos"][0]["move"], "Q16")
    self.assertEqual(calls[0][0], "katago")
    self.assertIn("analysis", calls[0][1])
    self.assertEqual(calls[0][2]["id"], "q")
    self.assertEqual(calls[0][3], 33)
    self.assertTrue(server._PROFILES["default"]["loaded"])

  def test_katago_lifecycle_uses_runtime_actions(self):
    actions = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }
    server.runtime_action = lambda _registry, runtime_name, action_key: actions.append((runtime_name, action_key)) or {
      "success": True,
      "status": "running",
      "message": action_key
    }

    registry = {"katago": {"runtimeName": "katago", "containerName": "katago", "gpuExpected": True}}
    begin = server.execute_katago_job({"runtimeName": "katago", "profileName": "default", "jobSpec": {"kind": "katago-begin"}}, registry)
    discharge = server.execute_katago_job({"runtimeName": "katago", "profileName": "default", "jobSpec": {"kind": "katago-discharge"}}, registry)
    restart = server.execute_katago_job({"runtimeName": "katago", "profileName": "default", "jobSpec": {"kind": "katago-restart"}}, registry)

    self.assertEqual(begin["message"], "katago begun")
    self.assertEqual(discharge["message"], "katago discharged")
    self.assertEqual(restart["message"], "katago restarted")
    self.assertEqual(actions, [("katago", "stopAction"), ("katago", "restartAction")])


class HousekeeperHuggingFaceTests(unittest.TestCase):
  def setUp(self):
    self.original_pya_dir = os.environ.get("GPU_HOUSEKEEPER_PYA_DIR")
    self.observation_dir = tempfile.TemporaryDirectory()
    os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.observation_dir.name
    self.orig_parse_runtime_status = server.parse_runtime_status
    self.orig_request_huggingface_json = server.request_huggingface_json
    server._PROFILES.clear()
    server._JOBS.clear()

  def tearDown(self):
    if self.original_pya_dir is None:
      os.environ.pop("GPU_HOUSEKEEPER_PYA_DIR", None)
    else:
      os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.original_pya_dir
    self.observation_dir.cleanup()
    server.parse_runtime_status = self.orig_parse_runtime_status
    server.request_huggingface_json = self.orig_request_huggingface_json
    server._PROFILES.clear()
    server._JOBS.clear()

  def test_submit_accepts_only_huggingface_generation_payloads(self):
    server.parse_runtime_status = lambda _entry: {
      "status": "stopped", "gpuExpected": True, "gpuObserved": None
    }
    accepted = server.submit_job({
      "handleId": "criterion-one",
      "runtimeName": "huggingface",
      "profileName": "model-one",
      "jobSpec": {
        "kind": "huggingface-generate",
        "payload": {"model": "model-one", "input": "hello"}
      }
    })
    rejected = server.submit_job({
      "handleId": "criterion-two",
      "runtimeName": "huggingface",
      "profileName": "model-one",
      "jobSpec": {"kind": "huggingface-generate"}
    })
    self.assertTrue(accepted["accepted"])
    self.assertFalse(rejected["accepted"])

  def test_huggingface_execution_uses_managed_runtime_and_returns_worker_result(self):
    calls = []
    server.parse_runtime_status = lambda _entry: {
      "status": "running",
      "gpuExpected": True,
      "gpuObserved": True,
      "message": "running"
    }

    def fake_request(pathname, payload=None, timeout_sec=600):
      calls.append((pathname, payload, timeout_sec))
      return {
        "text": "summary",
        "timing": {"outputTokens": 4, "loadTimeMs": 2500},
        "metadata": {"device": "cuda"},
        "metadataRecord": {
          "modelDigest": "revision-abc",
          "loadedAt": "2026-10-22T12:00:00Z"
        }
      }

    server.request_huggingface_json = fake_request
    result = server.execute_huggingface_job({
      "runtimeName": "huggingface",
      "profileName": "model-one",
      "jobSpec": {
        "kind": "huggingface-generate",
        "payload": {"model": "model-one", "input": "hello", "timeoutSec": 44}
      }
    }, {"huggingface": {"runtimeName": "huggingface", "containerName": "criterion-huggingface", "gpuExpected": True}})

    self.assertEqual(result["text"], "summary")
    self.assertEqual(calls[0][0], "/generate")
    self.assertEqual(calls[0][1]["model"], "model-one")
    self.assertEqual(calls[0][2], 44)
    self.assertTrue(server._PROFILES["model-one"]["loaded"])
    observations = server.model_loading_observations()
    self.assertEqual(len(observations), 1)
    self.assertEqual(observations[0]["loading seconds"], 2.5)
    self.assertEqual(observations[0]["model digest"], "revision-abc")
    self.assertEqual(observations[0]["observed timestamp"], "2026-10-22T12:00:00Z")
    server._PROFILES.clear()
    server.execute_huggingface_job({
      "runtimeName": "huggingface",
      "profileName": "model-one",
      "jobSpec": {
        "kind": "huggingface-generate",
        "payload": {"model": "model-one", "input": "hello", "timeoutSec": 44}
      }
    }, {"huggingface": {"runtimeName": "huggingface", "containerName": "criterion-huggingface", "gpuExpected": True}})
    self.assertEqual(len(server.model_loading_observations()), 1)


class HousekeeperFederationTests(unittest.TestCase):
  def setUp(self):
    self.orig_configured_peers = server.configured_peers
    self.orig_local_route_state = server.local_route_state
    self.orig_peer_route_candidate = server.peer_route_candidate
    self.orig_peer_route_candidate_quick = server.peer_route_candidate_quick
    self.orig_peer_request_json = server.peer_request_json
    self.orig_ollama_running_model_status = server.ollama_running_model_status
    self.orig_ollama_model_catalog = server.ollama_model_catalog
    self.orig_parse_nvidia_smi = server.parse_nvidia_smi
    self.orig_capacity_plan_for_job = server.capacity_plan_for_job
    self.orig_local_execution_slot_busy = server.local_execution_slot_busy
    self.orig_persist_durable_job = server.persist_durable_job
    self.orig_host_id = server.state.HOST_ID
    self.orig_peer_health = {key: dict(value) for key, value in server._PEER_HEALTH.items()}
    self.orig_discovered_peers = {key: value for key, value in server._DISCOVERED_PEERS.items()}
    self.orig_accept_forwarded = os.environ.get("GPU_HOUSEKEEPER_ACCEPT_FORWARDED")
    self.orig_peer_failure_limit = os.environ.get("GPU_HOUSEKEEPER_PEER_FAILURE_LIMIT")
    self.orig_peer_cooldown = os.environ.get("GPU_HOUSEKEEPER_PEER_COOLDOWN_SEC")
    server._JOBS.clear()
    server._DISCOVERED_PEERS.clear()
    server._PEER_HEALTH.clear()
    server._PEER_ROUTE_CACHE.clear()
    server._PEER_ROUTE_INFLIGHT.clear()
    server.state.HOST_ID = "mriczo"
    # Keep the federation fixtures synchronous and drive them through the same
    # capacity responses that the production async candidate cache consumes.
    def quick_candidate(host_id, urls, job, *, wait_seconds=None):
      endpoints = [server.normalize_text(item) for item in urls.split("|") if server.normalize_text(item)]
      try:
        return server.peer_route_candidate_with_fallback(host_id, urls, job)
      except Exception as err:
        return {
          "hostId": host_id,
          "url": endpoints[0] if endpoints else "",
          "available": False,
          "immediate": False,
          "reason": server.normalize_text(err) or "peer route probe failed"
        }
    server.peer_route_candidate_quick = quick_candidate

  def tearDown(self):
    server.configured_peers = self.orig_configured_peers
    server.local_route_state = self.orig_local_route_state
    server.peer_route_candidate = self.orig_peer_route_candidate
    server.peer_route_candidate_quick = self.orig_peer_route_candidate_quick
    server.peer_request_json = self.orig_peer_request_json
    server.ollama_running_model_status = self.orig_ollama_running_model_status
    server.ollama_model_catalog = self.orig_ollama_model_catalog
    server.parse_nvidia_smi = self.orig_parse_nvidia_smi
    server.capacity_plan_for_job = self.orig_capacity_plan_for_job
    server.local_execution_slot_busy = self.orig_local_execution_slot_busy
    server.persist_durable_job = self.orig_persist_durable_job
    server.state.HOST_ID = self.orig_host_id
    server._PEER_HEALTH.clear()
    server._PEER_HEALTH.update(self.orig_peer_health)
    server._DISCOVERED_PEERS.clear()
    server._DISCOVERED_PEERS.update(self.orig_discovered_peers)
    if self.orig_accept_forwarded is None:
      os.environ.pop("GPU_HOUSEKEEPER_ACCEPT_FORWARDED", None)
    else:
      os.environ["GPU_HOUSEKEEPER_ACCEPT_FORWARDED"] = self.orig_accept_forwarded
    if self.orig_peer_failure_limit is None:
      os.environ.pop("GPU_HOUSEKEEPER_PEER_FAILURE_LIMIT", None)
    else:
      os.environ["GPU_HOUSEKEEPER_PEER_FAILURE_LIMIT"] = self.orig_peer_failure_limit
    if self.orig_peer_cooldown is None:
      os.environ.pop("GPU_HOUSEKEEPER_PEER_COOLDOWN_SEC", None)
    else:
      os.environ["GPU_HOUSEKEEPER_PEER_COOLDOWN_SEC"] = self.orig_peer_cooldown
    server._JOBS.clear()
    server._ACTIVE_FORWARDED_JOB_IDS.clear()

  def test_status_reads_do_not_poll_a_quarantined_peer(self):
    server._JOBS["job-quarantined"] = {
      "remoteJobId": "job-quarantined",
      "forwarded": True,
      "peerUrl": "http://swac:18886",
      "peerJobId": "peer-quarantined",
      "executionHostId": "swac",
      "status": "running",
      "submittedAt": server.utc_now_iso(),
      "submittedEpoch": time.time()
    }
    server._ACTIVE_FORWARDED_JOB_IDS.add("job-quarantined")
    with patch.object(server, "peer_is_quarantined", side_effect=lambda host: host == "swac"), \
         patch.object(server, "peer_request_json") as peer_request, \
         patch.object(server, "peer_health_snapshot", return_value={"swac": {"retryInSeconds": 42}}):
      server.refresh_forwarded_job("job-quarantined")

    peer_request.assert_not_called()
    self.assertEqual(server._JOBS["job-quarantined"]["status"], "running")
    self.assertIn("retry in 42s", server._JOBS["job-quarantined"]["message"])
    self.assertIn("job-quarantined", server._ACTIVE_FORWARDED_JOB_IDS)

  def test_watchdog_reconciles_proxy_whose_client_walked_away(self):
    # The forwarding origin keeps the only record of this job; nothing polls it.
    for job_id, peer_status in (("job-orphan-done", "success"), ("job-orphan-running", "running")):
      server._JOBS[job_id] = {
        "remoteJobId": job_id,
        "forwarded": True,
        "peerUrl": "http://swac:18886",
        "peerJobId": f"peer-{job_id}",
        "executionHostId": "swac",
        "status": "queued",
        "message": "forwarded to swac",
        "submittedAt": server.utc_now_iso(),
        "submittedEpoch": time.time()
      }
      server._ACTIVE_FORWARDED_JOB_IDS.add(job_id)

    def fake_peer(_url, pathname, *_args, **_kwargs):
      if "job-orphan-done" in pathname:
        return {"status": "success", "result": {"text": "answer"}}
      return {"status": "running", "message": "generating"}

    with patch.object(server, "peer_request_json", side_effect=fake_peer), \
         patch.object(server, "persist_durable_job"):
      polled = server.run_forwarded_job_watchdog_once()

    self.assertCountEqual(polled, ["job-orphan-done", "job-orphan-running"])
    self.assertEqual(server._JOBS["job-orphan-done"]["status"], "success")
    self.assertEqual(server._JOBS["job-orphan-done"]["result"], {"text": "answer"})
    self.assertNotIn("job-orphan-done", server._ACTIVE_FORWARDED_JOB_IDS)
    # A still-running peer job stays watched instead of being failed or forgotten.
    self.assertEqual(server._JOBS["job-orphan-running"]["status"], "running")
    self.assertIn("job-orphan-running", server._ACTIVE_FORWARDED_JOB_IDS)

  def test_watchdog_records_a_peer_loss_after_the_grace_window(self):
    server._JOBS["job-orphan-lost"] = {
      "remoteJobId": "job-orphan-lost",
      "forwarded": True,
      "peerUrl": "http://swac:18886",
      "peerJobId": "peer-gone",
      "executionHostId": "swac",
      "status": "running",
      "submittedAt": server.utc_now_iso(),
      "submittedEpoch": time.time() - 3600
    }
    server._ACTIVE_FORWARDED_JOB_IDS.add("job-orphan-lost")
    error = server.PeerRequestError("peer returned HTTP 404", status_code=404)
    with patch.object(server, "peer_request_json", side_effect=error), \
         patch.object(server, "persist_durable_job"):
      server.run_forwarded_job_watchdog_once()

    job = server._JOBS["job-orphan-lost"]
    self.assertEqual(job["status"], "fail")
    self.assertIn("no longer has job peer-gone", job["message"])
    self.assertEqual(job["error"]["executionHostId"], "swac")
    self.assertNotIn("job-orphan-lost", server._ACTIVE_FORWARDED_JOB_IDS)

  def test_watchdog_pulls_back_forwarded_job_from_unreachable_peer(self):
    # A peer that is down (not 404) must not strand the proxy forever:
    # after peer_failure_limit() unreachable polls past the grace window
    # the job is reclaimed into the local queue so the rehome/overflow
    # sweeps can relocate it. A single transient failure does not.
    server._JOBS["job-down-peer"] = {
      "remoteJobId": "job-down-peer",
      "forwarded": True,
      "peerUrl": "http://macstudio:18886",
      "peerJobId": "peer-down",
      "executionHostId": "macstudio",
      "status": "running",
      "deviceId": "apple0",
      "route": {"executionHostId": "macstudio", "deviceId": "apple0"},
      "submittedAt": server.utc_now_iso(),
      "submittedEpoch": time.time() - 3600,
    }
    server._ACTIVE_FORWARDED_JOB_IDS.add("job-down-peer")
    error = server.PeerRequestError("peer request failed")
    with patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "peer_request_json", side_effect=error), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "start_registered_job", return_value=True) as start:
      server.refresh_forwarded_job("job-down-peer")
      self.assertTrue(server._JOBS["job-down-peer"]["forwarded"])
      self.assertIn("job-down-peer", server._ACTIVE_FORWARDED_JOB_IDS)
      for _ in range(server.peer_failure_limit() - 1):
        server.refresh_forwarded_job("job-down-peer")
    job = server._JOBS["job-down-peer"]
    self.assertFalse(job["forwarded"])
    self.assertEqual(job["status"], "queued")
    self.assertEqual(job.get("peerJobId"), "")
    self.assertEqual(job.get("peerUrl"), "")
    self.assertEqual(job.get("deviceId"), "")
    self.assertEqual(job.get("route"), {})
    self.assertEqual(job.get("executionHostId"), server.state.HOST_ID)
    self.assertNotIn("job-down-peer", server._ACTIVE_FORWARDED_JOB_IDS)
    start.assert_called_once_with("job-down-peer", server.state.RUNTIME_REGISTRY)

  def test_publish_job_chunk_records_progress(self):
    remote_job_id = "job-progress-chunk"
    server._JOBS[remote_job_id] = {"remoteJobId": remote_job_id, "status": "running"}
    try:
      server.publish_job_chunk(remote_job_id, {"choices": [{"index": 0, "delta": {"content": "hi"}}]})
      record = server._JOB_PROGRESS[remote_job_id]
      self.assertEqual(record["chunks"], 1)
      self.assertLessEqual(abs(time.monotonic() - record["lastProgress"]), 5)
    finally:
      server._JOBS.pop(remote_job_id, None)
      server._JOB_PROGRESS.pop(remote_job_id, None)
      server._JOB_CHUNKS.pop(remote_job_id, None)

  def test_stalled_job_watchdog_cancels_streaming_job_without_progress(self):
    remote_job_id = "job-stalled-stream"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id, "status": "running", "runtimeName": "ollama",
      "profileName": "qwen3.5:27b", "jobSpec": {"kind": "ollama-chat"},
      "startedEpoch": time.time() - 60,
    }
    server._JOB_PROGRESS[remote_job_id] = {"lastProgress": time.monotonic() - 900, "chunks": 12}
    try:
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_JOB_STALL_SECONDS": "300"}), \
           patch.object(server, "persist_durable_job"):
        cancelled = server.run_stalled_job_watchdog_once()
      self.assertEqual(cancelled, [remote_job_id])
      self.assertTrue(server._JOBS[remote_job_id]["cancelRequested"])
      self.assertIn("no streaming progress", server._JOBS[remote_job_id]["watchdogCancel"])
    finally:
      server._JOBS.pop(remote_job_id, None)
      server._JOB_PROGRESS.pop(remote_job_id, None)

  def test_stalled_job_watchdog_ignores_job_with_recent_progress(self):
    remote_job_id = "job-fresh-stream"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id, "status": "running", "runtimeName": "ollama",
      "profileName": "qwen3.5:27b", "jobSpec": {"kind": "ollama-chat"},
      "startedEpoch": time.time() - 60,
    }
    server._JOB_PROGRESS[remote_job_id] = {"lastProgress": time.monotonic(), "chunks": 3}
    try:
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_JOB_STALL_SECONDS": "300"}), \
           patch.object(server, "persist_durable_job"):
        cancelled = server.run_stalled_job_watchdog_once()
      self.assertEqual(cancelled, [])
      self.assertNotIn("cancelRequested", server._JOBS[remote_job_id])
    finally:
      server._JOBS.pop(remote_job_id, None)
      server._JOB_PROGRESS.pop(remote_job_id, None)

  def test_stalled_job_watchdog_cancels_overrun_chat_job_without_chunks(self):
    remote_job_id = "job-overrun-chat"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id, "status": "running", "runtimeName": "ollama",
      "profileName": "prometheus-7b", "jobSpec": {"kind": "ollama-chat"},
      "startedEpoch": time.time() - 4000,
    }
    try:
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_JOB_MAX_SECONDS": "3600"}), \
           patch.object(server, "persist_durable_job"):
        cancelled = server.run_stalled_job_watchdog_once()
      self.assertEqual(cancelled, [remote_job_id])
      self.assertIn("exceeds job limit", server._JOBS[remote_job_id]["watchdogCancel"])
    finally:
      server._JOBS.pop(remote_job_id, None)
      server._JOB_PROGRESS.pop(remote_job_id, None)

  def test_stalled_job_watchdog_uses_longer_limit_for_comfyui(self):
    remote_job_id = "job-comfyui-long"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id, "status": "running", "runtimeName": "comfyui",
      "profileName": "draw", "jobSpec": {"kind": "comfyui-draw"},
      "startedEpoch": time.time() - 4000,
    }
    try:
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_JOB_MAX_SECONDS": "3600"}), \
           patch.object(server, "persist_durable_job"):
        cancelled = server.run_stalled_job_watchdog_once()
      self.assertEqual(cancelled, [])
      self.assertNotIn("cancelRequested", server._JOBS[remote_job_id])
    finally:
      server._JOBS.pop(remote_job_id, None)
      server._JOB_PROGRESS.pop(remote_job_id, None)

  def test_stalled_job_watchdog_skips_forwarded_and_queued_jobs(self):
    forwarded_id = "job-forwarded-stale"
    queued_id = "job-queued-stale"
    server._JOBS[forwarded_id] = {
      "remoteJobId": forwarded_id, "status": "running", "forwarded": True,
      "runtimeName": "ollama", "jobSpec": {"kind": "ollama-chat"},
      "startedEpoch": time.time() - 99999,
    }
    server._JOBS[queued_id] = {
      "remoteJobId": queued_id, "status": "queued",
      "runtimeName": "ollama", "jobSpec": {"kind": "ollama-chat"},
      "startedEpoch": time.time() - 99999,
    }
    try:
      with patch.object(server, "persist_durable_job"):
        cancelled = server.run_stalled_job_watchdog_once()
      self.assertEqual(cancelled, [])
    finally:
      server._JOBS.pop(forwarded_id, None)
      server._JOBS.pop(queued_id, None)

  def test_peer_is_quarantined_after_repeated_probe_failures(self):
    server.configured_peers = lambda: {"macstudio": "http://macstudio:18886"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False
    }
    calls = []

    def unavailable(host_id, url, _job):
      calls.append((host_id, url))
      raise RuntimeError("network unreachable")

    server.peer_route_candidate = unavailable
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PEER_FAILURE_LIMIT": "2",
      "GPU_HOUSEKEEPER_PEER_COOLDOWN_SEC": "60"
    }, clear=False):
      for _ in range(3):
        route = server.select_route(
          {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}},
          {"ollama": {}}, "mriczo"
        )
        self.assertEqual(route["selected"]["hostId"], "mriczo")

    self.assertEqual(len(calls), 2)
    health = server.peer_health_snapshot()["macstudio"]
    self.assertEqual(health["status"], "unavailable")
    self.assertGreater(health["retryInSeconds"], 0)

  def test_missing_forwarded_job_status_does_not_change_peer_health(self):
    job_id = "forwarded-stale"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "running",
      "peerUrl": "http://swac:18886",
      "peerJobId": "remote-missing",
      "executionHostId": "swac",
      "peerFailureCount": 0,
      "submittedAt": server.utc_now_iso(),
    }
    server._PEER_HEALTH["swac"] = {
      "consecutiveFailures": 3,
      "lastError": "previous route timeout",
      "unavailableUntilEpoch": time.time() + 60,
    }

    def missing_forward(*_args, **_kwargs):
      raise server.PeerRequestError("peer request failed 404: job not found", status_code=404)

    server.peer_request_json = missing_forward
    server.persist_durable_job = lambda _job: None

    server.refresh_forwarded_job(job_id)

    # The peer is already quarantined here, so the poll is deferred rather than
    # repeated per client, and the job-scoped failure count stays untouched.
    self.assertEqual(server._JOBS[job_id]["status"], "running")
    self.assertEqual(server._JOBS[job_id]["peerFailureCount"], 0)
    self.assertIn("peer swac unavailable", server._JOBS[job_id]["message"])
    health = server.peer_health_snapshot()["swac"]
    self.assertEqual(health["status"], "unavailable")
    self.assertEqual(health["consecutiveFailures"], 3)
    self.assertEqual(health["lastError"], "previous route timeout")

  def test_missing_forwarded_job_fails_once_the_peer_lost_it(self):
    job_id = "forwarded-lost"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "running",
      "peerUrl": "http://swac:18886",
      "peerJobId": "remote-restarted",
      "executionHostId": "swac",
      "peerFailureCount": 0,
      "submittedAt": server.utc_now_iso(),
    }

    def missing_forward(*_args, **_kwargs):
      raise server.PeerRequestError("peer request failed 404: job not found", status_code=404)

    server.peer_request_json = missing_forward
    server.persist_durable_job = lambda _job: None

    # A peer keeps its own terminal records, so one bounded grace window separates a
    # "job not found yet" race from a peer that restarted and lost the job.
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_FORWARD_MISSING_GRACE_SEC": "0"}, clear=False):
      server.refresh_forwarded_job(job_id)

    job = server._JOBS[job_id]
    self.assertEqual(job["status"], "fail")
    self.assertIn("lost", job["error"]["message"])
    self.assertTrue(job["finishedAt"])
    self.assertNotIn(job_id, server._ACTIVE_FORWARDED_JOB_IDS)
    health = server.peer_health_snapshot().get("swac") or {"consecutiveFailures": 0}
    self.assertEqual(health["consecutiveFailures"], 0)

  def test_missing_forwarded_job_waits_out_its_grace_window(self):
    job_id = "forwarded-grace"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "queued",
      "peerUrl": "http://swac:18886",
      "peerJobId": "remote-racing",
      "executionHostId": "swac",
      "peerFailureCount": 0,
      "submittedAt": server.utc_now_iso(),
    }

    def missing_forward(*_args, **_kwargs):
      raise server.PeerRequestError("peer request failed 404: job not found", status_code=404)

    server.peer_request_json = missing_forward
    server.persist_durable_job = lambda _job: None

    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_FORWARD_MISSING_GRACE_SEC": "3600"}, clear=False):
      server.refresh_forwarded_job(job_id)

    job = server._JOBS[job_id]
    self.assertEqual(job["status"], "queued")
    self.assertEqual(job["peerFailureCount"], 1)
    self.assertIn("404", job["message"])

  def test_forwarded_job_without_peer_job_id_is_not_polled(self):
    job_id = "forwarded-unsubmitted"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "queued",
      "peerUrl": "http://swac:18886",
      "peerJobId": "",
      "executionHostId": "swac",
      "peerFailureCount": 0,
      "submittedAt": server.utc_now_iso(),
    }
    calls = []
    server.peer_request_json = lambda *_args, **_kwargs: calls.append(1) or {}
    server.persist_durable_job = lambda _job: None

    server.refresh_forwarded_job(job_id)

    self.assertEqual(calls, [])
    self.assertEqual(server._JOBS[job_id]["peerFailureCount"], 0)

  def test_expired_forwarded_job_is_failed_without_polling_the_peer(self):
    job_id = "forwarded-expired"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "running",
      "peerUrl": "http://swac:18886",
      "peerJobId": "remote-old",
      "executionHostId": "swac",
      "peerFailureCount": 0,
      "submittedAt": "2026-12-14T01:00:00Z",
    }
    calls = []
    server.peer_request_json = lambda *_args, **_kwargs: calls.append(1) or {}
    server.persist_durable_job = lambda _job: None

    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_FORWARD_MAX_LIFETIME_SEC": "60"}, clear=False):
      server.refresh_forwarded_job(job_id)

    self.assertEqual(calls, [])
    self.assertEqual(server._JOBS[job_id]["status"], "fail")
    self.assertIn("expired", server._JOBS[job_id]["error"]["message"])

  def test_forwarded_job_status_timeout_does_not_quarantine_peer(self):
    job_id = "forwarded-timeout"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "running",
      "peerUrl": "http://swac:18886",
      "peerJobId": "remote-running",
      "executionHostId": "swac",
      "peerFailureCount": 0,
    }
    server._PEER_HEALTH["swac"] = {
      "consecutiveFailures": 2,
      "lastError": "prior probe failure",
      "unavailableUntilEpoch": 0,
    }

    def timeout(*_args, **_kwargs):
      raise TimeoutError("peer request timed out")

    server.peer_request_json = timeout
    server.persist_durable_job = lambda _job: None

    server.refresh_forwarded_job(job_id)

    self.assertEqual(server._JOBS[job_id]["peerFailureCount"], 1)
    health = server.peer_health_snapshot()["swac"]
    self.assertEqual(health["consecutiveFailures"], 2)
    self.assertEqual(health["lastError"], "prior probe failure")

  def test_forwarded_job_status_success_does_not_clear_peer_failures(self):
    job_id = "forwarded-status-success"
    server._JOBS[job_id] = {
      "remoteJobId": job_id,
      "forwarded": True,
      "status": "running",
      "peerUrl": "http://swac:18886",
      "peerJobId": "remote-running",
      "executionHostId": "swac",
      "peerFailureCount": 2,
    }
    server._PEER_HEALTH["swac"] = {
      "consecutiveFailures": 2,
      "lastError": "prior probe failure",
      "unavailableUntilEpoch": 0,
    }
    server.peer_request_json = lambda *_args, **_kwargs: {
      "status": "running",
      "message": "running",
    }
    server.persist_durable_job = lambda _job: None

    server.refresh_forwarded_job(job_id)

    health = server.peer_health_snapshot()["swac"]
    self.assertEqual(health["consecutiveFailures"], 2)
    self.assertEqual(health["lastError"], "prior probe failure")

  def test_peer_health_probe_preserves_forwarded_jobs_assigned_to_down_host(self):
    server._JOBS.update({
      job_id: {
        "remoteJobId": job_id,
        "forwarded": True,
        "executionHostId": "macstudio",
        "peerUrl": "http://macstudio:18886",
        "peerJobId": f"remote-{job_id}",
        "status": "running",
        "message": "forwarded",
        "runtimeName": "ollama",
        "profileName": "qwen",
        "jobSpec": {"kind": "ollama-chat"}
      }
      for job_id in ("job-proxy-a", "job-proxy-b")
    })
    server.persist_durable_job = lambda _job: pathlib.Path("/tmp/housekeeper-test-job.pya")
    server.peer_request_json = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("connection refused"))

    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEER_FAILURE_LIMIT": "1"}, clear=False):
      result = server.probe_peer_health("macstudio", "http://macstudio:18886")

    self.assertEqual(result["status"], "unavailable")
    for job_id in ("job-proxy-a", "job-proxy-b"):
      self.assertEqual(server._JOBS[job_id]["status"], "running")
      self.assertEqual(server._JOBS[job_id]["message"], "forwarded")
      self.assertIsNone(server._JOBS[job_id].get("error"))
      self.assertNotIn("finishedAt", server._JOBS[job_id])
    self.assertEqual(server.peer_health_snapshot()["macstudio"]["status"], "unavailable")

  def test_parse_peer_registry_uses_host_url_pairs(self):
    self.assertEqual(
      server.parse_peer_registry(
        "swac=http://swac:8090;macstudio=http://[eb22::1]:18886|http://host-gateway:18887"
      ),
      {
        "swac": "http://swac:8090",
        "macstudio": "http://[eb22::1]:18886|http://host-gateway:18887"
      }
    )

  def test_configured_peers_merge_seed_hints_with_discovered_peers(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEERS": "seed=http://seed:18886"}, clear=False):
      server._DISCOVERED_PEERS.update({
        "swac": "http://swac:18886",
        "macstudio": "http://macstudio:18886",
        "seed": "http://seed:18886|http://seed-alt:18886"
      })
      peers = server.configured_peers()
    self.assertEqual(peers["seed"], "http://seed:18886|http://seed-alt:18886")
    self.assertEqual(peers["swac"], "http://swac:18886")
    self.assertEqual(peers["macstudio"], "http://macstudio:18886")

  def test_learn_peers_from_snapshot_is_transitive_and_filters_invalid_entries(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEERS": "seed=http://seed:18886"}, clear=False):
      added = server.learn_peers_from_snapshot("seed", {
        "federation": {"peers": [
          {"hostId": "swac", "url": "http://swac:18886"},
          {"hostId": "mriczo", "url": "http://mriczo:18886"},
          {"hostId": "macstudio", "url": "http://macstudio:18886/"},
          {"hostId": "bad host", "url": "http://bad:18886"},
          {"hostId": "evil", "url": "ftp://evil"},
          {"hostId": "swac", "url": "http://swac:18886"}
        ]}
      })
      self.assertEqual(added, ["swac", "macstudio"])
      self.assertNotIn("mriczo", server._DISCOVERED_PEERS)
      self.assertNotIn("bad host", server._DISCOVERED_PEERS)
      self.assertNotIn("evil", server._DISCOVERED_PEERS)
      # A peer discovered in the first hop advertises another peer in its own
      # snapshot; the seed-only host then learns it transitively.
      second = server.learn_peers_from_snapshot("swac", {
        "federation": {"peers": [
          {"hostId": "peer3", "url": "http://peer3:18886"},
          {"hostId": "macstudio", "url": "http://macstudio:18886"}
        ]}
      })
      self.assertEqual(second, ["peer3"])
      peers = server.configured_peers()
    self.assertEqual(set(peers), {"seed", "swac", "macstudio", "peer3"})
    self.assertEqual(peers["macstudio"], "http://macstudio:18886")

  def test_peer_health_response_teaches_discovered_peers(self):
    server._DISCOVERED_PEERS.clear()
    server.peer_request_json = lambda *_args, **_kwargs: {
      "status": "ok",
      "peerHealth": [],
      "federation": {"enabled": True, "peers": [
        {"hostId": "swac", "url": "http://swac:18886"},
        {"hostId": "mriczo", "url": "http://mriczo:18886"}
      ]}
    }
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEERS": "seed=http://seed:18886"}, clear=False):
      result = server.probe_peer_health("seed", "http://seed:18886")
      peers = server.configured_peers()
    self.assertEqual(result["status"], "available")
    self.assertIn("swac", peers)
    self.assertNotIn("mriczo", server._DISCOVERED_PEERS)

  def test_health_endpoint_advertises_seed_and_discovered_peers(self):
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    listener_thread = threading.Thread(target=listener.serve_forever, daemon=True)
    listener_thread.start()
    root = f"http://127.0.0.1:{listener.server_address[1]}"
    try:
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PEERS": "seed=http://seed:18886"}, clear=False), \
           patch.object(server, "parse_nvidia_smi", return_value={"available": True, "backend": "nvidia", "devices": []}):
        server._DISCOVERED_PEERS.update({"swac": "http://swac:18886"})
        health = json.loads(urlopen(f"{root}/health", timeout=2).read().decode("utf-8"))
    finally:
      listener.shutdown()
      listener.server_close()
      listener_thread.join(timeout=2)
    peers = {item["hostId"]: item["url"] for item in health["federation"]["peers"]}
    self.assertEqual(peers["seed"], "http://seed:18886")
    self.assertEqual(peers["swac"], "http://swac:18886")

  def test_peer_route_tries_ipv6_endpoint_before_ipv4_fallback(self):
    ipv6_url = "http://[eb22:3b21:3111:aca8::1]:18886"
    ipv4_url = "http://172.17.0.1:18887"
    calls = []
    server.configured_peers = lambda: {"macstudio": f"{ipv6_url}|{ipv4_url}"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": False, "immediate": False
    }

    def probe(host_id, url, _job):
      calls.append(url)
      if url == ipv6_url:
        raise RuntimeError("IPv6 peer request timed out")
      return {
        "hostId": host_id,
        "url": url,
        "available": True,
        "immediate": True,
        "score": 10
      }

    server.peer_route_candidate = probe
    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertEqual(calls, [ipv6_url, ipv4_url])
    self.assertEqual(route["selected"]["url"], ipv4_url)
    self.assertEqual(route["selected"]["hostId"], "macstudio")

  def test_peer_capacity_result_does_not_trigger_endpoint_fallback(self):
    ipv6_url = "http://[eb22:3b21:3111:aca8::1]:18886"
    calls = []
    server.configured_peers = lambda: {
      "macstudio": f"{ipv6_url}|http://172.17.0.1:18887"
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False
    }

    def probe(host_id, url, _job):
      calls.append(url)
      return {"hostId": host_id, "url": url, "available": False, "reason": "peer busy"}

    server.peer_route_candidate = probe
    server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )
    self.assertEqual(calls, [ipv6_url])

  def test_busy_local_host_routes_to_idle_peer(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False, "busy": True, "score": 100
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True, "busy": False, "score": 20
    }
    route = server.select_route({}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}}, {"ollama": {}}, "mriczo")
    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")

  def test_local_route_defers_when_capacity_can_become_available(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 14000, "vramFreeMb": 10576}],
    }
    server.capacity_plan_for_job = lambda *_args, **_kwargs: {
      "decision": "insufficient",
      "reason": "free VRAM plus safely reclaimable idle VRAM is insufficient",
      "requiredVramMb": 12000,
      "deviceId": "gpu0",
    }
    server.local_execution_slot_busy = lambda *_args, **_kwargs: False
    candidate = server.local_route_state({
      "runtimeName": "comfyui",
      "profileName": "qwen3-asr-timestamps-attn2",
      "dischargeAllowed": True,
      "jobSpec": {"kind": "comfyui-hear", "resourceRequest": {"vramRequiredMb": 12000}},
    }, {"comfyui": {"runtimeName": "comfyui"}}, "mriczo")

    self.assertTrue(candidate["available"])
    self.assertFalse(candidate["immediate"])
    self.assertTrue(candidate["deferable"])

  def test_forwarded_request_cannot_forward_again(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "swac", "available": True, "immediate": True, "score": 20
    }
    server.peer_route_candidate = lambda *_args: self.fail("forwarded jobs must not probe another peer")
    route = server.select_route(
      {"routing": {"forwardDepth": 1, "visitedHosts": ["mriczo"]}},
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}},
      {"ollama": {}},
      "swac"
    )
    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")

  def test_forwarded_job_status_mirrors_peer_without_resubmitting(self):
    server._JOBS["job-proxy"] = {
      "remoteJobId": "job-proxy",
      "forwarded": True,
      "peerUrl": "http://swac:8090",
      "peerJobId": "job-peer",
      "status": "running",
      "message": "forwarded",
      "result": None,
      "error": None,
      "startedAt": "",
      "finishedAt": ""
    }
    calls = []

    def fake_peer_request(url, pathname, payload=None, timeout_ms=1500):
      calls.append((url, pathname, payload))
      return {
        "status": "success",
        "message": "completed",
        "result": {"response": "ok"},
        "error": None,
        "startedAt": "start",
        "finishedAt": "finish"
      }

    server.peer_request_json = fake_peer_request
    result = server.job_status("job-proxy")
    self.assertEqual(result["status"], "success")
    self.assertEqual(result["result"], {"response": "ok"})
    self.assertEqual(calls, [("http://swac:8090", "/job/job-peer", None)])

  def test_peer_route_uses_execution_slot_reservation_not_only_running_queue(self):
    responses = iter([
      {
        "runtimes": [{"runtimeName": "ollama", "status": "running"}],
        "profiles": [],
        "executionSlotBusy": True,
        "queueDepth": 0,
      },
      {"feasible": True, "decision": "fits"},
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "swac",
      "http://swac:8090",
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}}
    )

    self.assertTrue(candidate["available"])
    self.assertTrue(candidate["busy"])
    self.assertFalse(candidate["immediate"])

  def test_peer_route_queue_depth_reconciles_underreported_peer_total(self):
    responses = iter([
      {
        "runtimes": [{"runtimeName": "ollama", "status": "running"}],
        "profiles": [],
        "executionSlotBusy": True,
        "queueDepth": 1,
        "queuedCount": 1,
        "runningCount": 1,
      },
      {"feasible": True, "decision": "fits"},
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "macstudio", "http://macstudio:18886",
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}}
    )

    self.assertEqual(candidate["queueDepth"], 2)

  def test_peer_reclaim_available_capacity_is_deferred_not_immediate(self):
    responses = iter([
      {
        "capabilities": {"ollamaGpuResidencyGuard": True},
        "runtimes": [{"runtimeName": "ollama", "status": "running"}],
        "ollamaRunningModels": {"available": True, "models": []},
        "ollamaModelCatalog": {"available": True, "models": [{"name": "qwen"}]},
        "profiles": [],
        "executionSlots": [],
        "devices": [{"deviceId": "gpu0", "vramFreeMb": 1000}],
        "queueDepth": 0,
      },
      {"feasible": True, "decision": "reclaim-available"},
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "swac", "http://swac:8090",
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {
        "kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "hi"}
      }}
    )

    self.assertTrue(candidate["available"])
    self.assertTrue(candidate["deferable"])
    self.assertFalse(candidate["immediate"])
    self.assertEqual(candidate["reason"], "peer waiting for GPU capacity")

  def test_peer_can_accept_model_provisioning_when_model_is_not_installed(self):
    responses = iter([
      {
        "capabilities": {"ollamaModelProvisioning": True},
        "runtimes": [{"runtimeName": "ollama", "status": "running"}],
        "ollamaModelCatalog": {"available": True, "models": []},
        "profiles": [],
        "modelLoadEstimates": [],
        "modelCallEstimates": [],
        "executionSlots": [],
        "devices": [{"deviceId": "gpu0"}],
        "queueDepth": 0,
      },
      {"feasible": True, "decision": "fits"},
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "swac", "http://swac:18886", {
        "runtimeName": "ollama", "profileName": "new-model:Q4_K_M", "jobSpec": {
          "kind": "ollama-ensure-model",
          "resourceRequest": {"vramRequiredMb": 6000},
          "payload": {"model": "new-model:Q4_K_M", "pullIfMissing": True},
        }
      }
    )

    self.assertTrue(candidate["available"])
    self.assertTrue(candidate["immediate"])
    self.assertEqual(candidate["hostId"], "swac")

  def test_explicit_target_host_overrides_normal_fastest_host_selection(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 200
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": False,
      "deferable": True, "score": 10
    }

    route = server.select_route(
      {"targetHostId": "SWAC"},
      {"runtimeName": "ollama", "profileName": "new-model", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "explicit-target")

  def test_explicit_target_rejects_unknown_hosts_instead_of_falling_back(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True
    }
    server.peer_route_candidate = lambda *_args: self.fail("unknown target must not probe peers")

    route = server.select_route(
      {"targetHostId": "unknown"},
      {"runtimeName": "ollama", "profileName": "new-model", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertIsNone(route["selected"])
    self.assertEqual(route["reason"], "unknown target host: unknown")

  def test_route_uses_an_immediate_local_host_over_a_deferred_peer(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 30
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": False,
      "deferable": True, "score": -50, "reason": "peer waiting for GPU capacity"
    }

    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "mriczo")

  def test_local_capacity_wait_routes_peer_capable_work_to_busy_peer_queue(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server._JOBS["strata-waiting"] = {
      "remoteJobId": "strata-waiting",
      "runtimeName": "strata",
      "status": "queued",
      "message": "waiting for GPU capacity",
      "executionHostId": "mriczo",
      "forwarded": False
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False,
      "score": 30, "reason": "local execution slot occupied"
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": False,
      "deferable": True, "busy": True, "queueDepth": 1, "score": 120,
      "reason": "peer execution slot occupied"
    }

    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "local-capacity-reservation")
    self.assertEqual(route["reason"], "local GPU capacity reserved for a pinned job")

  def test_pinned_local_job_reserves_capacity_during_capacity_check(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server._JOBS["strata-checking"] = {
      "remoteJobId": "strata-checking",
      "runtimeName": "strata",
      "status": "running",
      "message": "checking GPU capacity",
      "targetHostId": "mriczo",
      "executionHostId": "mriczo",
      "route": {"selectionPolicy": "explicit-target"},
      "forwarded": False
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False,
      "score": 30, "reason": "local execution slot occupied"
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": False,
      "deferable": True, "busy": True, "queueDepth": 2, "score": 120,
      "reason": "peer execution slot occupied"
    }

    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "local-capacity-reservation")

  def test_forwarded_flexible_job_can_take_one_more_hop_around_pinned_host(self):
    server.configured_peers = lambda: {
      "debtcollecting": "http://debtcollecting:18886",
      "swac": "http://swac:18886"
    }
    server._JOBS["strata-checking"] = {
      "remoteJobId": "strata-checking",
      "runtimeName": "strata",
      "status": "running",
      "message": "checking GPU capacity",
      "targetHostId": "mriczo",
      "executionHostId": "mriczo",
      "route": {"selectionPolicy": "explicit-target"},
      "forwarded": False
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False,
      "score": 30, "reason": "local execution slot occupied"
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": False,
      "deferable": True, "busy": True, "queueDepth": 2, "score": 120,
      "reason": "peer execution slot occupied"
    }

    route = server.select_route(
      {"routing": {"originHostId": "debtcollecting", "forwardDepth": 1, "visitedHosts": ["debtcollecting"]}},
      {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "local-capacity-reservation")

  def test_pinned_reservation_stops_forwarding_after_second_hop(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server._JOBS["strata-checking"] = {
      "remoteJobId": "strata-checking",
      "runtimeName": "strata",
      "status": "running",
      "message": "checking GPU capacity",
      "targetHostId": "mriczo",
      "executionHostId": "mriczo",
      "route": {"selectionPolicy": "explicit-target"},
      "forwarded": False
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False,
      "score": 30, "reason": "local execution slot occupied"
    }
    server.peer_route_candidate = lambda *_args: self.fail("second-hop work must not be forwarded again")

    route = server.select_route(
      {"routing": {"forwardDepth": 2, "visitedHosts": ["debtcollecting", "mriczo"]}},
      {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "local-queued")

  def _glimmer_depth_cap_route(self, local_depth, peer_depth, cap=3):
    local = {
      "hostId": "mriczo", "available": True, "immediate": False,
      "queueDepth": local_depth, "score": 30, "reason": "local execution slot occupied"
    }
    peer = {
      "hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
      "immediate": False, "queueDepth": peer_depth, "score": 30,
      "reason": "peer execution slot occupied"
    }
    with patch.object(server, "configured_peers", return_value={"macstudio": "http://macstudio:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=peer), \
         patch.object(server, "routing_config", return_value={"maxQueueDepth": cap}):
      return server.select_route(
        {}, {"runtimeName": "glimmer", "profileName": "glimmer-30b", "jobSpec": {}},
        {"glimmer": {}}, "mriczo"
      )

  def test_glimmer_at_queue_depth_cap_forwards_to_shallower_peer(self):
    route = self._glimmer_depth_cap_route(local_depth=3, peer_depth=1)
    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "macstudio")
    self.assertEqual(route["selectionPolicy"], "glimmer-depth-cap")

  def test_glimmer_below_queue_depth_cap_queues_locally(self):
    route = self._glimmer_depth_cap_route(local_depth=2, peer_depth=1)
    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "local-queued")

  def test_glimmer_at_cap_stays_local_when_peer_is_no_shallower(self):
    route = self._glimmer_depth_cap_route(local_depth=3, peer_depth=3)
    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "local-queued")

  def test_glimmer_llama_cpp_model_detects_llama_cpp_glimmer(self):
    self.assertEqual(
      server.runtime_glimmer_model({
        "runtimeName": "llama.cpp", "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
      }),
      "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    )
    self.assertEqual(server.runtime_glimmer_model({
      "runtimeName": "llama.cpp", "model": "jakeatx/Swift-Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF"
    }), "")
    self.assertEqual(server.runtime_glimmer_model({
      "runtimeName": "glimmer", "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    }), "")
    self.assertEqual(server.runtime_glimmer_model(None), "")

  def test_glimmer_llama_cpp_model_skips_disabled(self):
    runtimes = [{
      "runtimeName": "llama.cpp", "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    }]
    self.assertEqual(server.glimmer_llama_cpp_model(runtimes), "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")
    self.assertEqual(
      server.glimmer_llama_cpp_model(runtimes, ["meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"]), ""
    )
    self.assertEqual(server.glimmer_llama_cpp_model([]), "")

  def test_glimmer_pool_job_for_llama_cpp_remaps_job(self):
    job = {
      "runtimeName": "glimmer", "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"messages": [{"role": "user", "content": "hi"}]}}
    }
    remapped = server.glimmer_pool_job_for_llama_cpp(
      job, "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    )
    self.assertEqual(remapped["runtimeName"], "llama.cpp")
    self.assertEqual(remapped["jobSpec"]["kind"], "llama.cpp-chat")
    self.assertEqual(remapped["profileName"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")
    self.assertEqual(remapped["jobSpec"]["payload"]["model"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")
    self.assertEqual(remapped["jobSpec"]["payload"]["messages"], job["jobSpec"]["payload"]["messages"])
    self.assertEqual(job["runtimeName"], "glimmer")
    self.assertEqual(job["jobSpec"]["kind"], "glimmer-chat")

  def test_local_route_state_serves_glimmer_via_llama_cpp(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}}}
    registry = {"llama.cpp": {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "defaultContextLength": 262144,
      "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    }}
    with patch.object(server, "parse_nvidia_smi", return_value={"available": True, "devices": []}), \
         patch.object(server, "routing_estimate_snapshot", return_value={
           "loadingEstimates": {}, "loadingObservations": {}, "callEstimates": {}}):
      state = server.local_route_state(job, registry, "macstudio")
    self.assertTrue(state["available"], state.get("reason"))

  def _glimmer_llama_cpp_peer_snapshot(self, **extra):
    snapshot = {
      "capabilities": {"strataModelAliases": 1},
      "gpuReservations": [],
      "runtimes": [{
        "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
        "status": "running",
        "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
      }],
      "profiles": [],
      "modelLoadEstimates": [],
      "modelCallEstimates": [],
      "routePriority": 300,
      "routeThroughputPrior": {},
      "executionSlots": [],
      "devices": [{"deviceId": "gpu0"}],
      "queueDepth": 0,
      **extra
    }
    return snapshot

  def _glimmer_job(self):
    return {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}}}

  def test_peer_route_candidate_serves_glimmer_via_llama_cpp(self):
    snapshot = self._glimmer_llama_cpp_peer_snapshot()
    responses = iter([snapshot, {"feasible": True, "decision": "fits"}])
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)), \
         patch.object(server, "device_candidates_for_job", return_value=["gpu0"]), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", self._glimmer_job())
    self.assertTrue(candidate["available"], candidate.get("reason"))
    self.assertEqual(candidate["runtimeName"], "llama.cpp")
    self.assertEqual(candidate["resolvedModel"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")

  def test_peer_route_candidate_rejects_glimmer_when_llama_cpp_glimmer_disabled(self):
    snapshot = self._glimmer_llama_cpp_peer_snapshot(
      llamaCppDisabledModels=["meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"]
    )
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", self._glimmer_job())
    self.assertFalse(candidate["available"])
    self.assertIn("runtime not advertised: glimmer", candidate["reason"])

  def _llama_cpp_glimmer_peer_snapshot(self, **extra):
    # A peer like mriczo: llama.cpp stopped and configured for Qwen4, but a
    # dedicated Glimmer runtime loaded.
    snapshot = {
      "capabilities": {"strataModelAliases": 1},
      "gpuReservations": [],
      "runtimes": [
        {
          "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
          "status": "stopped", "loaded": False,
          "openaiModelId": "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
          "contextLength": 0,
        },
        {
          "runtimeName": "glimmer", "status": "running", "loaded": True,
          "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
          "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
          "contextLength": 524288,
        },
      ],
      "profiles": [],
      "modelLoadEstimates": [],
      "modelCallEstimates": [],
      "routePriority": 300,
      "routeThroughputPrior": {},
      "executionSlots": [],
      "devices": [{"deviceId": "gpu0"}],
      "queueDepth": 0,
      **extra
    }
    return snapshot

  def _llama_cpp_glimmer_job(self):
    return {
      "runtimeName": "llama.cpp",
      "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}},
    }

  def test_peer_route_candidate_serves_llama_cpp_glimmer_via_peer_glimmer_runtime(self):
    snapshot = self._llama_cpp_glimmer_peer_snapshot()
    responses = iter([snapshot, {"feasible": True, "decision": "fits"}])
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)), \
         patch.object(server, "device_candidates_for_job", return_value=["gpu0"]), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}):
      candidate = server.peer_route_candidate("mriczo", "http://mriczo:18886", self._llama_cpp_glimmer_job())
    self.assertTrue(candidate["available"], candidate.get("reason"))
    self.assertEqual(candidate["runtimeName"], "glimmer")
    self.assertEqual(candidate["resolvedModel"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")

  def test_peer_route_candidate_drops_foreign_device_and_vram_for_llama_cpp_glimmer(self):
    snapshot = self._llama_cpp_glimmer_peer_snapshot()
    snapshot["devices"] = [{"deviceId": "gpu0"}]
    job = self._llama_cpp_glimmer_job()
    job["deviceId"] = "apple0"
    job["jobSpec"]["resourceRequest"] = {"vramRequiredMb": 38912, "deviceId": "apple0"}
    preview_requests = []

    def peer_request(_url, path, payload=None, **_kwargs):
      if path == "/snapshot":
        return snapshot
      preview_requests.append(payload)
      return {"feasible": True, "decision": "fits"}

    with patch.object(server, "peer_request_json", side_effect=peer_request), \
         patch.object(server, "device_candidates_for_job", return_value=["gpu0"]), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}):
      candidate = server.peer_route_candidate("mriczo", "http://mriczo:18886", job)
    self.assertTrue(candidate["available"], candidate.get("reason"))
    self.assertEqual(candidate["runtimeName"], "glimmer")
    self.assertEqual(preview_requests[0]["deviceId"], "gpu0")
    self.assertNotIn("resourceRequest", preview_requests[0]["jobSpec"])

  def test_peer_route_candidate_prefers_llama_cpp_glimmer_over_glimmer_runtime(self):
    snapshot = self._llama_cpp_glimmer_peer_snapshot()
    snapshot["runtimes"][0] = {
      "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
      "status": "running", "loaded": True,
      "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "contextLength": 524288,
    }
    responses = iter([snapshot, {"feasible": True, "decision": "fits"}])
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)), \
         patch.object(server, "device_candidates_for_job", return_value=["gpu0"]), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}):
      candidate = server.peer_route_candidate("mriczo", "http://mriczo:18886", self._llama_cpp_glimmer_job())
    self.assertTrue(candidate["available"], candidate.get("reason"))
    self.assertEqual(candidate["runtimeName"], "llama.cpp")

  def test_remote_pinned_job_does_not_reserve_this_local_host(self):
    server._JOBS["remote-strata"] = {
      "remoteJobId": "remote-strata",
      "runtimeName": "strata",
      "status": "running",
      "message": "checking GPU capacity",
      "targetHostId": "swac",
      "executionHostId": "swac",
      "route": {"selectionPolicy": "explicit-target"},
      "forwarded": False
    }

    self.assertFalse(server.local_capacity_wait_active("mriczo"))

  def test_local_capacity_wait_falls_back_locally_when_no_peer_can_run_job(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server._JOBS["strata-waiting"] = {
      "remoteJobId": "strata-waiting",
      "runtimeName": "strata",
      "status": "queued",
      "message": "waiting for GPU capacity",
      "executionHostId": "mriczo",
      "forwarded": False
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False,
      "score": 30, "reason": "local execution slot occupied"
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": False,
      "reason": "runtime not managed on peer"
    }

    route = server.select_route(
      {}, {"runtimeName": "strata", "profileName": "qwen4", "jobSpec": {}},
      {"strata": {}}, "mriczo"
    )

    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-queue")

  def test_peer_route_includes_its_model_load_estimate(self):
    responses = iter([
      {
        "capabilities": {"ollamaGpuResidencyGuard": True},
        "runtimes": [{"runtimeName": "ollama", "status": "running"}],
        "ollamaRunningModels": {"available": True, "models": []},
        "ollamaModelCatalog": {"available": False, "models": []},
        "profiles": [],
        "modelLoadEstimates": [{
          "runtimeName": "ollama", "modelName": "qwen", "sampleCount": 3,
          "medianLoadSeconds": 18.5, "lastObservedAt": "2026-10-22T10:00:00Z"
        }],
        "modelCallEstimates": [{
          "runtimeName": "ollama", "modelName": "qwen", "jobKind": "ollama-chat",
          "sampleCount": 4, "averageExecutionSeconds": 12.25,
          "throughputSampleCount": 4, "averageTokensPerSecond": 58.5
        }],
        "routePriority": 100,
        "routeThroughputPrior": {"modelName": "qwen", "tokensPerSecond": 43.2859},
        "executionSlots": [],
        "devices": [{"deviceId": "gpu0"}],
        "queueDepth": 0,
      },
      {"feasible": True, "decision": "fits"},
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "swac", "http://swac:8090",
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {
        "kind": "ollama-chat", "payload": {"model": "qwen", "messages": []}
      }}
    )

    self.assertEqual(candidate["estimatedLoadSeconds"], 18.5)
    self.assertEqual(candidate["loadEstimateSamples"], 3)
    self.assertEqual(candidate["estimatedCallSeconds"], 12.25)
    self.assertEqual(candidate["callEstimateSamples"], 4)
    self.assertEqual(candidate["measuredTokensPerSecond"], 58.5)
    self.assertEqual(candidate["throughputSampleCount"], 4)
    self.assertEqual(candidate["benchmarkTokensPerSecond"], 43.2859)
    self.assertEqual(candidate["routePriority"], 100)

  def test_route_prefers_shorter_measured_load_when_candidates_are_otherwise_equal(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True,
      "score": 30, "warm": False, "estimatedLoadSeconds": 42.0
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True,
      "score": 30, "warm": False, "estimatedLoadSeconds": 11.0
    }

    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")

  def test_route_uses_call_duration_only_as_equal_score_tie_breaker(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True,
      "score": 30, "estimatedCallSeconds": 25.0, "callEstimateSamples": 4
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True,
      "score": 30, "estimatedCallSeconds": 8.0, "callEstimateSamples": 5
    }
    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {"kind": "ollama-chat"}},
      {"ollama": {}}, "mriczo"
    )
    self.assertEqual(route["selected"]["hostId"], "swac")

    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True,
      "score": 40, "estimatedCallSeconds": 100.0, "callEstimateSamples": 4
    }
    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {"kind": "ollama-chat"}},
      {"ollama": {}}, "mriczo"
    )
    self.assertEqual(route["selected"]["hostId"], "mriczo")

  def test_benchmark_throughput_prefers_fastest_idle_host_then_falls_back_for_parallelism(self):
    server.configured_peers = lambda: {
      "swac": "http://swac:8090",
      "macstudio": "http://macstudio:8090"
    }
    busy_hosts = set()
    benchmark_tps = {"mriczo": 104.5806, "macstudio": 61.1725, "swac": 43.2859}

    def candidate(host_id, url=""):
      return {
        "hostId": host_id, "url": url, "available": True,
        "immediate": host_id not in busy_hosts,
        "score": 130 if host_id == "macstudio" else 30,
        "benchmarkTokensPerSecond": benchmark_tps[host_id],
        "routePriority": {"mriczo": 300, "macstudio": 200, "swac": 100}[host_id]
      }

    server.local_route_state = lambda _job, _registry, _host: candidate("mriczo")
    server.peer_route_candidate = lambda host_id, url, _job: candidate(host_id, url)
    job = {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}}
    first = server.select_route({}, job, {"ollama": {}}, "mriczo")
    self.assertEqual(first["selected"]["hostId"], "mriczo")
    self.assertEqual(first["selectionPolicy"], "benchmark-throughput-prior")

    busy_hosts.add("mriczo")
    second = server.select_route({}, job, {"ollama": {}}, "mriczo")
    self.assertEqual(second["selected"]["hostId"], "macstudio")
    self.assertTrue(second["forwarded"])

    busy_hosts.add("macstudio")
    third = server.select_route({}, job, {"ollama": {}}, "mriczo")
    self.assertEqual(third["selected"]["hostId"], "swac")
    self.assertTrue(third["forwarded"])

  def test_measured_model_throughput_overrides_benchmark_prior(self):
    server.configured_peers = lambda: {"macstudio": "http://macstudio:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 30,
      "routePriority": 300, "benchmarkTokensPerSecond": 104.5806,
      "measuredTokensPerSecond": 72.0, "throughputSampleCount": 5
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True, "score": 30,
      "routePriority": 200, "benchmarkTokensPerSecond": 61.1725,
      "measuredTokensPerSecond": 89.0, "throughputSampleCount": 4
    }

    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertEqual(route["selected"]["hostId"], "macstudio")
    self.assertEqual(route["selectionPolicy"], "measured-throughput")

  def test_configured_host_priority_ranks_non_calibrated_models(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 30,
      "routePriority": 300
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True,
      "score": 130, "routePriority": 100
    }

    route = server.select_route(
      {}, {"runtimeName": "ollama", "profileName": "another-model", "jobSpec": {}},
      {"ollama": {}}, "mriczo"
    )

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "configured-host-priority")

  def test_fallback_routes_to_an_immediate_peer_when_local_slot_is_busy(self):
    server.configured_peers = lambda: {
      "swac": "http://swac:8090",
      "macstudio": "http://macstudio:8090"
    }
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 30
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True,
      "score": 130 if host_id == "macstudio" else 30
    }
    job = {"runtimeName": "ollama", "profileName": "qwen3.5:9b", "jobSpec": {}}
    first = server.select_route({}, job, {"ollama": {}}, "mriczo")
    self.assertEqual(first["selected"]["hostId"], "macstudio")

    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False, "score": 0
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True,
      "immediate": host_id == "swac", "score": 130 if host_id == "macstudio" else 30
    }
    next_route = server.select_route({}, job, {"ollama": {}}, "mriczo")

    self.assertEqual(next_route["selected"]["hostId"], "swac")
    self.assertEqual(next_route["selectionPolicy"], "capacity-score")

  def test_call_duration_observations_are_durable_and_aggregated_by_call_type(self):
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      for seconds, outcome in ((10, "success"), (20, "success"), (100, "fail")):
        server.record_runtime_call(
          host_id="swac", runtime_name="ollama", model_name="qwen3.5:9b",
          job_kind="ollama-chat", execution_seconds=seconds, outcome=outcome,
          output_tokens=100 if outcome == "success" else None,
          generation_seconds=2 if seconds == 10 else 10 if outcome == "success" else None,
          prompt_tokens=200 if seconds == 10 else 100 if outcome == "success" else None,
          prompt_seconds=0.5 if seconds == 10 else 1 if outcome == "success" else None
        )
      files = list(pathlib.Path(observation_dir).glob("call-*.pya"))
      estimate = server.model_call_estimate("ollama", "qwen3.5:9b", "ollama-chat")
      artifacts = [path.read_text(encoding="utf-8") for path in files]

    self.assertEqual(len(files), 3)
    self.assertEqual(estimate["sampleCount"], 2)
    self.assertEqual(estimate["failedCount"], 1)
    self.assertEqual(estimate["averageExecutionSeconds"], 15)
    self.assertEqual(estimate["throughputSampleCount"], 2)
    self.assertEqual(estimate["averageTokensPerSecond"], 30)
    self.assertEqual(estimate["promptThroughputSampleCount"], 2)
    self.assertEqual(estimate["averagePromptTokensPerSecond"], 250)
    self.assertTrue(any("su name generation tokens per second" in item for item in artifacts))
    self.assertTrue(any("su name prompt tokens per second" in item for item in artifacts))
    self.assertTrue(all("su name gpu runtime call observation be json map def" in item for item in artifacts))
    self.assertEqual(server.model_call_estimate("ollama", "qwen3.5:9b", "ollama-generate"), None)

  def test_impossible_decode_rates_do_not_affect_routing(self):
    self.assertEqual(server.ollama_generation_metrics({"eval_count": 1000, "eval_duration": 764739}), {})
    with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"GPU_HOUSEKEEPER_PYA_DIR": folder}):
      record = server.record_runtime_call(
        host_id="local", runtime_name="ollama", model_name="test", job_kind="ollama-chat",
        execution_seconds=6, outcome="success", output_tokens=1000, generation_seconds=0.000764739
      )
    self.assertNotIn("generation tokens per second", record)
    estimate, = server.model_call_estimates([
      {**record, "generation tokens per second": 1307636},
      {**record, "generation tokens per second": 50}
    ])
    self.assertEqual(estimate["sampleCount"], 2)
    self.assertEqual(estimate["throughputSampleCount"], 1)
    self.assertEqual(estimate["averageTokensPerSecond"], 50)

  def test_rolling_24h_token_usage_window_counts_successful_calls_only(self):
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      server.record_runtime_call(
        host_id="mriczo", runtime_name="strata", model_name="qwen4-35b-a3b-ud-iq4_xs",
        job_kind="strata-chat", execution_seconds=2, outcome="success",
        output_tokens=40, generation_seconds=2.0,
        prompt_tokens=100, cached_prompt_tokens=25, prompt_seconds=0.5,
        observed_at=(now - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
      )
      server.record_runtime_call(
        host_id="mriczo", runtime_name="glimmer", model_name="glimmer",
        job_kind="glimmer-chat", execution_seconds=3, outcome="success",
        output_tokens=90,
        prompt_tokens=200,
        observed_at=(now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
      )
      server.record_runtime_call(
        host_id="mriczo", runtime_name="llama.cpp", model_name="qwen4-swac",
        job_kind="llama-chat", execution_seconds=5, outcome="success",
        output_tokens=999, generation_seconds=5.0, prompt_tokens=999,
        observed_at=(now - timedelta(hours=25)).isoformat().replace("+00:00", "Z")
      )
      server.record_runtime_call(
        host_id="mriczo", runtime_name="strata", model_name="qwen4-35b-a3b-ud-iq4_xs",
        job_kind="strata-chat", execution_seconds=2, outcome="fail",
        output_tokens=30, prompt_tokens=50,
        observed_at=(now - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
      )
      window = server.token_usage_window()

    self.assertEqual(window["windowHours"], 24)
    self.assertEqual(window["basis"], "successful calls only")
    self.assertEqual(window["jobCount"], 2)
    self.assertEqual(window["promptTokens"], 300)
    self.assertEqual(window["cachedPromptTokens"], 25)
    self.assertEqual(window["outputTokens"], 130)
    self.assertEqual(window["totalTokens"], 430)
    self.assertEqual(window["cachedPromptShare"], 25 / 300)
    self.assertEqual([item["runtimeName"] for item in window["byRuntime"]], ["glimmer", "strata"])
    glimmer = window["byRuntime"][0]
    self.assertEqual(glimmer["jobCount"], 1)
    self.assertEqual(glimmer["totalTokens"], 290)
    strata = window["byRuntime"][1]
    self.assertEqual(strata["totalTokens"], 140)
    self.assertEqual(
      [(item["runtimeName"], item["modelName"], item["totalTokens"]) for item in window["byModel"]],
      [("glimmer", "glimmer", 290), ("strata", "qwen4-35b-a3b-ud-iq4_xs", 140)]
    )

  def test_rolling_24h_token_usage_window_falls_back_to_legacy_generation_tokens(self):
    recent = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    window = server.token_usage_window(observations=[
      {
        "outcome": "success",
        "observed timestamp": recent,
        "runtime name": "llama.cpp",
        "model name": "qwen4-swac",
        "job kind": "llama-chat",
        "prompt tokens": 80,
        "cached prompt tokens": 10,
        "generation output tokens": 7,
      },
      {
        "outcome": "success",
        "observed timestamp": recent,
        "runtime name": "strata",
        "model name": "qwen4",
        "job kind": "strata-chat",
        "prompt tokens": 40,
        "output tokens": 0,
        "generation output tokens": 21,
      },
    ])
    self.assertEqual(window["jobCount"], 2)
    self.assertEqual(window["promptTokens"], 120)
    self.assertEqual(window["cachedPromptTokens"], 10)
    self.assertEqual(window["outputTokens"], 28)
    self.assertEqual(window["totalTokens"], 148)

  def test_token_usage_canonicalizes_request_aliases_to_labelled_runtime_model(self):
    recent = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    label = "Muse-Glimmer Ora 2.5bpw + DFlash-2 (Strata, 524k)"
    observations = [
      {
        "outcome": "success", "observed timestamp": recent,
        "host id": "mriczo", "runtime name": "glimmer", "model name": "glimmer-mriczo",
        "job kind": "glimmer-chat", "prompt tokens": 100, "cached prompt tokens": 20, "output tokens": 10,
      },
      {
        "outcome": "success", "observed timestamp": recent,
        "host id": "mriczo", "runtime name": "glimmer", "model name": "glimmer",
        "job kind": "glimmer-chat", "prompt tokens": 200, "cached prompt tokens": 50, "output tokens": 30,
      },
    ]
    with patch.object(server.state, "RUNTIME_REGISTRY", {
      "glimmer": {"openaiModelId": "muse-glimmer", "modelLabel": label}
    }):
      window = server.token_usage_window(observations=observations)
    self.assertEqual(len(window["byModel"]), 1)
    row = window["byModel"][0]
    self.assertEqual(row["runtimeName"], "glimmer")
    self.assertEqual(row["modelName"], "muse-glimmer")
    self.assertEqual(row["modelLabel"], label)
    self.assertEqual(row["jobCount"], 2)
    self.assertEqual(row["totalTokens"], 340)

  def _write_call_observation_file(self, root, stamp, *, runtime="glimmer",
                                   model="meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
                                   outcome="success", observed_at=None, output=10,
                                   prompt=100, cached=90):
    """Write a call-*.pya observation file directly (no fsync), with a
    caller-chosen filename stamp so tests can span >500 files quickly."""
    import uuid as _uuid
    observed = observed_at or (stamp[:8] + "T" + stamp[9:15] + "Z")
    lines = [
      "su name gpu runtime call observation be json map def",
      f'su name schema version ob num 1 ya',
      f'su name observation id ob text "{_uuid.uuid4()}" ya',
      'su name host id ob text "mriczo" ya',
      f'su name runtime name ob text "{runtime}" ya',
      f'su name model name ob text "{model}" ya',
      'su name job kind ob text "glimmer-chat" ya',
      "su name execution seconds ob num 2.0 ya",
      f'su name outcome ob text "{outcome}" ya',
      f'su name observed timestamp ob text "{observed}" ya',
      f"su name output tokens ob num {output} ya",
      f"su name prompt tokens ob num {prompt} ya",
      f"su name cached prompt tokens ob num {cached} ya",
      "prah",
      "",
    ]
    path = pathlib.Path(root) / f"call-{stamp}-{_uuid.uuid4()}.pya"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

  def test_metrics_cache_backfill_restart_and_expiration(self):
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"GPU_HOUSEKEEPER_PYA_DIR": root}):
      self._persist_backfill_job("job-cached", now - timedelta(hours=2), usage={"prompt_tokens": 100, "completion_tokens": 10})
      self.assertEqual(server.backfill_call_observations_from_durable_jobs(), 1)
      expected = server.token_usage_window()
      for _ in range(2):
        with patch.object(server, "_metrics_cache", server.MetricsCache(server.pya_loading_dir())):
          server._metrics_cache.refresh()
          server._metrics_cache.refresh()
          with patch.object(server.Path, "glob", side_effect=AssertionError("disk scan")):
            actual = server.token_usage_window()
            for key in ("jobCount", "totalTokens", "byRuntime", "byModel"):
              self.assertEqual(actual[key], expected[key])
            self.assertEqual(server.token_usage_window(window_hours=1)["jobCount"], 0)
            self.assertEqual(len(server.runtime_call_observations()), 1)

  def test_metrics_cache_concurrent_refresh_and_writes(self):
    from concurrent.futures import ThreadPoolExecutor
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"GPU_HOUSEKEEPER_PYA_DIR": root}), \
         patch.object(server, "_metrics_cache", server.MetricsCache(server.pya_loading_dir())) as cache:
      server.record_queue_transition("local", "started")
      cache.refresh()
      entered, release = threading.Event(), threading.Event()
      reader = server.read_queue_observation
      def blocked(path):
        entered.set()
        release.wait(5)
        return reader(path)
      with ThreadPoolExecutor(7) as pool, patch.object(server, "read_queue_observation", side_effect=blocked):
        refresh = pool.submit(cache.refresh)
        try:
          self.assertTrue(entered.wait(2))
          with patch.object(server.Path, "glob", side_effect=AssertionError("disk scan")):
            results = [pool.submit(server.queue_metrics) for _ in range(6)]
            self.assertEqual([r.result(1)["sampleCount"] for r in results], [1]*6)
          server.write_pya_observation("call", server.MODEL_CALL_OBSERVATION_ROOT, {
            "schema version": 1, "observation id": "new", "runtime name": "glimmer", "model name": "test", "job kind": "chat",
            "execution seconds": 1, "outcome": "success", "observed timestamp": server.utc_now_iso(), "output tokens": 7})
          self.assertEqual(server.token_usage_window()["outputTokens"], 7)
        finally:
          release.set()
        refresh.result(2)
      self.assertEqual(server.token_usage_window()["outputTokens"], 7)
      server.record_queue_transition("local", "finished")
      self.assertEqual(server.queue_metrics()["sampleCount"], 2)
      cache.refresh()
      self.assertEqual(server.token_usage_window()["jobCount"], 1)

  def test_token_usage_window_counts_more_than_500_observations(self):
    # The retention cap must not truncate a real 24h window: at fleet rates
    # 500 files span only ~100 minutes, so the window used to freeze at
    # ~500 jobs per host.
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      for index in range(505):
        moment = now - timedelta(minutes=index)
        stamp = moment.strftime("%Y%m%dT%H%M%S%fZ")
        self._write_call_observation_file(
          observation_dir, stamp,
          observed_at=moment.isoformat().replace("+00:00", "Z"),
        )
      window = server.token_usage_window()
    self.assertEqual(window["jobCount"], 505)
    self.assertEqual(window["promptTokens"], 505 * 100)
    self.assertEqual(window["outputTokens"], 505 * 10)

  def test_runtime_call_observations_since_prefilters_by_filename(self):
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      recent = now - timedelta(minutes=5)
      stale = now - timedelta(hours=30)
      self._write_call_observation_file(
        observation_dir, recent.strftime("%Y%m%dT%H%M%S%fZ"),
        observed_at=recent.isoformat().replace("+00:00", "Z"),
      )
      self._write_call_observation_file(
        observation_dir, stale.strftime("%Y%m%dT%H%M%S%fZ"),
        observed_at=stale.isoformat().replace("+00:00", "Z"),
      )
      records = server.runtime_call_observations(
        since=now - timedelta(hours=1)
      )
    self.assertEqual(len(records), 1)
    self.assertEqual(records[0]["observed timestamp"], recent.isoformat().replace("+00:00", "Z"))

  def _persist_backfill_job(self, remote_job_id, finished, *, status="success",
                            usage=None, execution_seconds=2.0):
    record = {
      "remoteJobId": remote_job_id, "status": status,
      "runtimeName": "glimmer", "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}},
      "executionSeconds": execution_seconds,
      "finishedAt": finished.isoformat().replace("+00:00", "Z"),
    }
    if usage is not None:
      record["result"] = {"usage": usage}
    return server.persist_durable_job(record)

  def test_backfill_writes_observations_for_old_success_jobs_with_usage(self):
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      # A surviving observation from one hour ago sets the boundary.
      self._write_call_observation_file(
        observation_dir, (now - timedelta(hours=1)).strftime("%Y%m%dT%H%M%S%fZ"),
        observed_at=(now - timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        runtime="glimmer", prompt=100, cached=90, output=10,
      )
      self._persist_backfill_job(
        "job-old", now - timedelta(hours=20),
        usage={"prompt_tokens": 1000, "completion_tokens": 50,
               "prompt_tokens_details": {"cached_tokens": 900}},
      )
      written = server.backfill_call_observations_from_durable_jobs()
      window = server.token_usage_window()
    self.assertEqual(written, 1)
    self.assertEqual(window["jobCount"], 2)
    self.assertEqual(window["promptTokens"], 1100)
    self.assertEqual(window["cachedPromptTokens"], 990)
    self.assertEqual(window["outputTokens"], 60)
    # Idempotent: the oldest call file is now the backfilled job.
    self.assertEqual(server.backfill_call_observations_from_durable_jobs(), 0)

  def test_backfill_skips_new_failures_and_usage_less_jobs(self):
    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir
    }):
      self._write_call_observation_file(
        observation_dir, (now - timedelta(hours=1)).strftime("%Y%m%dT%H%M%S%fZ"),
        observed_at=(now - timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
      )
      self._persist_backfill_job(
        "job-new", now - timedelta(minutes=10),
        usage={"prompt_tokens": 10, "completion_tokens": 1},
      )
      self._persist_backfill_job(
        "job-failed", now - timedelta(hours=20), status="fail",
        usage={"prompt_tokens": 10, "completion_tokens": 1},
      )
      self._persist_backfill_job("job-no-usage", now - timedelta(hours=20))
      written = server.backfill_call_observations_from_durable_jobs()
    self.assertEqual(written, 0)

  def test_ollama_generation_metrics_use_output_eval_count_and_duration(self):
    self.assertEqual(
      server.ollama_generation_metrics({"eval_count": 50, "eval_duration": 2_500_000_000}),
      {"output_tokens": 50, "generation_seconds": 2.5, "tokens_per_second": 20.0}
    )
    self.assertEqual(server.ollama_generation_metrics({"eval_count": 50}), {})

  def test_registered_job_publishes_before_completion_and_releases_replay(self):
    key = "live-strata"
    server._JOBS[key] = {
      "remoteJobId": key, "runtimeName": "strata", "profileName": "qwen4",
      "executionHostId": "local", "deviceId": "gpu0", "status": "queued",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4", "stream": True}}
    }
    finish = threading.Event()
    chunk = {"choices": [{"delta": {"content": "first"}}]}
    result = {"choices": [{"message": {"content": "first second"}}]}

    def execute(_job, _registry, **callbacks):
      callbacks["on_capacity_ready"]()
      server._JOB_CONTEXT.on_chunk(chunk)
      if not finish.wait(5):
        raise RuntimeError("client did not see live output")
      return result

    with patch.object(server, "execute_job", side_effect=execute):
      worker = threading.Thread(target=server.execute_registered_job, args=(key, {"strata": {}}))
      worker.start()
      try:
        status = server.wait_job_status(key, 2000, after=0)
        self.assertEqual(status["status"], "running")
        self.assertEqual(status["chunks"], [chunk])
        self.assertNotIn("chunks", server.wait_job_status(key, 0, after=1))
      finally:
        finish.set()
        worker.join(5)
    self.assertNotIn(key, server._JOB_CHUNKS)
    self.assertEqual(server.wait_job_status(key, 0, after=1)["result"], result)

  def test_completed_job_records_execution_duration_for_routing(self):
    original_execute_job = server.execute_job
    server._JOBS["measured-job"] = {
      "remoteJobId": "measured-job", "runtimeName": "ollama", "profileName": "qwen",
      "executionHostId": "mriczo", "deviceId": "gpu0", "status": "queued", "forwarded": False,
      "submittedEpoch": time.time() - 1, "route": {"routeElapsedMs": 4.5},
      "jobSpec": {"kind": "ollama-chat", "payload": {"model": "qwen3.5:9b"}}
    }
    def fake_execute(_job, _registry, **callbacks):
      callbacks["on_capacity_ready"]()
      return {
        "response": "ok",
        "eval_count": 40,
        "eval_duration": 2_000_000_000,
        "usage": {
          "prompt_tokens": 123,
          "completion_tokens": 40,
          "prompt_tokens_details": {"cached_tokens": 50}
        }
      }

    server.execute_job = fake_execute
    try:
      server.execute_registered_job("measured-job", {"ollama": {"concurrencySafe": False}})
      estimate = server.model_call_estimate("ollama", "qwen3.5:9b", "ollama-chat")
      completed = server._JOBS["measured-job"]["status"]
      timings = server.job_status("measured-job")["timings"]
    finally:
      server.execute_job = original_execute_job
      server._JOBS.clear()
      server._RUNNING_JOB_IDS.clear()
      server.state._RUNNING_JOB_ID = None

    self.assertEqual(completed, "success")
    self.assertEqual(estimate["sampleCount"], 1)
    self.assertGreater(estimate["averageExecutionSeconds"], 0)
    self.assertEqual(estimate["throughputSampleCount"], 1)
    self.assertEqual(estimate["averageTokensPerSecond"], 20)
    self.assertEqual(estimate["cachedPromptShare"], 50 / 123)
    self.assertEqual(timings["routeMs"], 4.5)
    self.assertGreaterEqual(timings["queueWaitMs"], 500)
    self.assertGreater(timings["runtimeMs"], 0)

  def test_soft_queue_cap_is_observational_and_queue_metrics_are_event_sampled(self):
    original_over = server.state._LAST_QUEUE_OVER_SOFT_CAP
    server.state._LAST_QUEUE_OVER_SOFT_CAP = False
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_PYA_DIR": observation_dir,
      "GPU_HOUSEKEEPER_SOFT_QUEUE_CAP": "1"
    }):
      with patch.object(server, "configured_peers", return_value={}), patch.object(
        server, "local_route_state", return_value={
          "hostId": "mriczo", "available": True, "immediate": True, "score": 10
        }
      ):
        accepted = [server.submit_job({
          "handleId": f"soft-cap-{idx}", "runtimeName": "ollama", "profileName": "qwen",
          "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "test"}}
        }, {"ollama": {}}, "mriczo") for idx in range(3)]
      view = server.queue_view()
      samples = server.queue_observations()

    server.state._LAST_QUEUE_OVER_SOFT_CAP = original_over
    self.assertTrue(all(item["accepted"] for item in accepted))
    self.assertEqual(view["localQueuedCount"], 3)
    self.assertEqual(view["softQueueCap"], 1)
    self.assertTrue(view["queueOverSoftCap"])
    self.assertEqual(view["queueMetrics"]["sampleCount"], 3)
    self.assertEqual(view["queueMetrics"]["averageQueuedCount"], 2)
    self.assertEqual(view["queueMetrics"]["p95QueuedCount"], 3)
    self.assertEqual(view["queueMetrics"]["peakQueuedCount"], 3)
    self.assertEqual(view["queueMetrics"]["overSoftCapSamples"], 2)
    self.assertIn("not time-weighted", view["queueMetrics"]["sampling"])
    self.assertEqual(len(samples), 3)

  def test_snapshot_exposes_queue_and_call_capacity_metrics(self):
    with tempfile.TemporaryDirectory() as routing_dir, patch.object(server, "parse_nvidia_smi", return_value={"available": True, "backend": "nvidia", "devices": []}), \
         patch.object(server, "managed_gpu_processes", return_value={"available": True, "runtimes": {}, "unmanagedProcesses": []}), \
         patch.object(server, "ollama_running_model_status", return_value={"available": False, "models": []}), \
         patch.object(server, "list_runtime_statuses", return_value=[]), \
         patch.object(server, "model_loading_observations", return_value=[]), \
         patch.object(server, "runtime_call_observations", return_value=[{
           "runtime name": "ollama", "model name": "qwen", "job kind": "ollama-chat",
           "execution seconds": 6.0, "outcome": "success", "observed timestamp": "2026-11-02T00:00:00Z"
         }]), \
         patch.object(server, "queue_observations", return_value=[{
           "queued count": 3, "over soft cap": False, "observed timestamp": "2026-11-02T00:00:00Z"
         }]), \
         patch.object(server, "profile_list", return_value=[]), \
         patch.object(server, "ollama_model_catalog", return_value={"available": False, "models": []}), \
         patch.object(server, "local_execution_slot_busy", return_value=False), \
         patch.object(server, "execution_slots", return_value=[]), \
         patch.dict(os.environ, {
           "GPU_HOUSEKEEPER_SOFT_QUEUE_CAP": "7",
           "GPU_HOUSEKEEPER_PYA_DIR": routing_dir
         }):
      (pathlib.Path(routing_dir) / "routing.pya").write_text(
        "su name gpu housekeeper routing configuration be json map def\n"
        "su name schema version ob num 1 ya\n"
        "su name route priority ob num 100 ya\n"
        f"su name throughput prior model ob text {json.dumps('qwen3.5:9b')} ya\n"
        "su name throughput prior tokens per second ob num 43.2859 ya\n"
        "prah\n",
        encoding="utf-8"
      )
      snapshot = server.make_snapshot("swac")

    self.assertEqual(snapshot["queuedCount"], 0)
    self.assertEqual(snapshot["softQueueCap"], 7)
    self.assertEqual(snapshot["queueMetrics"]["peakQueuedCount"], 3)
    self.assertEqual(snapshot["modelCallEstimates"][0]["averageExecutionSeconds"], 6)
    self.assertEqual(snapshot["routePriority"], 100)
    self.assertEqual(snapshot["routeThroughputPrior"], {
      "modelName": "qwen3.5:9b", "tokensPerSecond": 43.2859
    })

  def test_pya_load_observations_are_durable_and_estimate_median(self):
    with tempfile.TemporaryDirectory() as observation_dir, patch.dict(os.environ, {"GPU_HOUSEKEEPER_PYA_DIR": observation_dir}):
      server.record_model_loading(
        host_id="mriczo", runtime_name="strata", model_name="swift-qwen3.8:27b",
        loading_seconds=42, load_source="strata /v1/load elapsed", observed_at="2026-10-20T00:00:00Z"
      )
      server.record_model_loading(
        host_id="mriczo", runtime_name="strata", model_name="swift-qwen3.8:27b",
        loading_seconds=18, load_source="strata /v1/load elapsed", observed_at="2026-10-21T00:00:00Z"
      )
      server.record_model_loading(
        host_id="mriczo", runtime_name="strata", model_name="swift-qwen3.8:27b",
        loading_seconds=30, load_source="strata /v1/load elapsed", observed_at="2026-10-22T00:00:00Z"
      )
      self.assertIsNone(server.record_model_loading(
        host_id="mriczo", runtime_name="strata", model_name="", loading_seconds=8,
        load_source="invalid"
      ))
      records = server.model_loading_observations()
      estimate = server.model_loading_estimate("strata", "swift-qwen3.8:27b")
      files = list(pathlib.Path(observation_dir).glob("loading-*.pya"))
      artifact_text = files[0].read_text(encoding="utf-8")

    self.assertEqual(len(records), 3)
    self.assertEqual(len(files), 3)
    self.assertEqual(estimate["sampleCount"], 3)
    self.assertEqual(estimate["medianLoadSeconds"], 30)
    self.assertEqual(records[0]["loading state"], "cold")
    self.assertEqual(records[0]["schema version"], 1)
    self.assertTrue(records[0]["observed timestamp"].startswith("2026-10-"))
    self.assertIn("be json map def", artifact_text)

  def test_live_strata_status_restores_only_the_latest_persisted_resident_profile(self):
    profiles = [
      {"profileName": "qwen-old", "runtimeName": "strata", "loaded": True, "gpuResident": True},
      {"profileName": "qwen-new", "runtimeName": "strata", "loaded": False, "gpuResident": False},
    ]
    observations = [
      {"runtime name": "strata", "model name": "qwen-new"},
      {"runtime name": "strata", "model name": "qwen-old"},
    ]

    live = server.project_strata_profile_residency(
      profiles, [{"runtimeName": "strata", "loaded": True}], observations
    )
    unloaded = server.project_strata_profile_residency(
      live, [{"runtimeName": "strata", "loaded": False}], observations
    )

    self.assertFalse(next(item for item in live if item["profileName"] == "qwen-old")["loaded"])
    self.assertTrue(next(item for item in live if item["profileName"] == "qwen-new")["loaded"])
    self.assertTrue(all(item["loaded"] is False for item in unloaded))

  def test_ollama_peer_without_residency_guard_is_rejected(self):
    server.peer_request_json = lambda *_args, **_kwargs: {
      "capabilities": {"ollamaGpuResidencyGuard": False},
      "runtimes": [{"runtimeName": "ollama", "status": "running"}],
      "ollamaRunningModels": {"available": True, "models": []}
    }

    candidate = server.peer_route_candidate(
      "swac",
      "http://swac:8090",
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {
        "kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "hi"}
      }}
    )

    self.assertFalse(candidate["available"])
    self.assertIn("GPU residency guard", candidate["reason"])

  def test_ollama_peer_with_cpu_resident_target_is_rejected(self):
    server.peer_request_json = lambda *_args, **_kwargs: {
      "capabilities": {"ollamaGpuResidencyGuard": True},
      "runtimes": [{"runtimeName": "ollama", "status": "running"}],
      "ollamaRunningModels": {"available": True, "models": [{
        "name": "qwen", "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]}
    }

    candidate = server.peer_route_candidate(
      "swac",
      "http://swac:8090",
      {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {
        "kind": "ollama-chat", "payload": {"model": "qwen", "messages": []}
      }}
    )

    self.assertFalse(candidate["available"])
    self.assertIn("without GPU VRAM", candidate["reason"])

  def test_running_peer_does_not_outrank_an_idle_local_gpu(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 30
    }
    responses = iter([
      {
        "capabilities": {"ollamaGpuResidencyGuard": True},
        "runtimes": [{"runtimeName": "ollama", "status": "running"}],
        "ollamaRunningModels": {"available": True, "models": []},
        "ollamaModelCatalog": {"available": False},
        "profiles": [],
        "devices": [{"deviceId": "gpu0"}],
        "executionSlots": [],
        "queueDepth": 0
      },
      {"feasible": True, "decision": "fits"}
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)
    job = {"runtimeName": "ollama", "profileName": "qwen", "jobSpec": {
      "kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "hi"}
    }}

    route = server.select_route({}, job, {"ollama": {"runtimeName": "ollama"}}, "mriczo")

    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "mriczo")

  def test_local_route_rejects_a_cpu_resident_target_model(self):
    model = "qwen3.5:9b"
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24000, "vramUsedMb": 400, "vramFreeMb": 23600}]
    }
    server.ollama_running_model_status = lambda: {
      "available": True,
      "models": [{
        "name": model, "loaded": True, "gpuResident": False,
        "reason": "Ollama loaded the model without GPU VRAM"
      }]
    }
    server.ollama_model_catalog = lambda **_kwargs: {"available": True, "models": [{"name": model}]}
    job = {"runtimeName": "ollama", "profileName": model, "jobSpec": {
      "kind": "ollama-generate", "payload": {"model": model, "prompt": "hi"}
    }}

    candidate = server.local_route_state(job, {"ollama": {"runtimeName": "ollama"}}, "mriczo")

    self.assertFalse(candidate["available"])
    self.assertIn("without GPU VRAM", candidate["reason"])

  def test_peer_without_provisioning_capability_is_not_a_model_ensure_target(self):
    responses = iter([{
      "runtimes": [{"runtimeName": "ollama", "status": "running"}],
      "profiles": [],
      "devices": [{"deviceId": "gpu0", "vramFreeMb": 12000}],
      "queueDepth": 0,
    }])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "mriczo",
      "http://gpu-peer:8090",
      {
        "runtimeName": "ollama",
        "profileName": "qwen3.5:9b",
        "jobSpec": {
          "kind": "ollama-ensure-model",
          "resourceRequest": {"vramRequiredMb": 7000},
          "payload": {"model": "qwen3.5:9b", "pullIfMissing": False}
        }
      }
    )

    self.assertFalse(candidate["available"])
    self.assertIn("does not advertise", candidate["reason"])

  def test_peer_route_uses_the_requested_device_slot(self):
    responses = iter([
      {
        "runtimes": [{"runtimeName": "ollama", "status": "running", "concurrencySafe": False}],
        "profiles": [],
        "executionSlots": [{
          "deviceId": "gpu0",
          "busy": True,
          "jobs": [{"runtimeName": "ollama", "concurrencySafe": False, "status": "running"}]
        }],
        "executionSlotBusy": True,
        "queueDepth": 1,
      },
      {"feasible": True, "decision": "fits"},
    ])
    server.peer_request_json = lambda *_args, **_kwargs: next(responses)

    candidate = server.peer_route_candidate(
      "swac",
      "http://swac:8090",
      {"runtimeName": "ollama", "profileName": "qwen", "deviceId": "gpu1", "jobSpec": {}}
    )

    self.assertTrue(candidate["available"])
    self.assertFalse(candidate["busy"])
    self.assertTrue(candidate["immediate"])

  def test_peer_without_live_runtime_is_not_a_route_target(self):
    server.peer_request_json = lambda *_args, **_kwargs: {
      "runtimes": [{"runtimeName": "huggingface", "status": "unknown"}],
      "profiles": [],
      "executionSlotBusy": False,
    }

    candidate = server.peer_route_candidate(
      "swac",
      "http://swac:8090",
      {"runtimeName": "huggingface", "profileName": "large", "jobSpec": {}}
    )

    self.assertFalse(candidate["available"])
    self.assertIn("unavailable", candidate["reason"])

  def test_local_queued_submission_reserves_execution_slot(self):
    server.configured_peers = lambda: {}
    server.local_route_state = server.__dict__["local_route_state"]
    server.ollama_model_catalog = lambda force=False: {
      "available": True,
      "models": [{"name": "qwen", "size": 1_000_000_000}],
    }
    result = server.submit_job({
      "handleId": "reservation",
      "runtimeName": "ollama",
      "profileName": "qwen",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "hi"}}
    }, {"ollama": {}}, "mriczo")

    self.assertTrue(result["accepted"])
    self.assertTrue(server.local_execution_slot_busy())
    self.assertTrue(server.make_snapshot("mriczo")["executionSlotBusy"])

  def test_forwarding_failure_does_not_create_local_duplicate(self):
    server.configured_peers = lambda: {"swac": "http://swac:8090"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False, "busy": True, "score": 0
    }
    server.peer_route_candidate = lambda host_id, url, _job: {
      "hostId": host_id, "url": url, "available": True, "immediate": True, "score": 20
    }
    server.peer_request_json = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("connection reset"))
    result = server.submit_job({
      "handleId": "no-duplicate",
      "runtimeName": "ollama",
      "profileName": "qwen",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "hi"}}
    }, {"ollama": {}}, "mriczo")
    self.assertFalse(result["accepted"])
    self.assertEqual(server._JOBS, {})

  def test_peer_http_rejection_reselects_excluding_failed_host(self):
    payload = {
      "handleId": "reselect-after-503",
      "runtimeName": "llama.cpp",
      "profileName": "glimmer",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain the quarterly results in detail."}],
        "max_tokens": 1024}},
    }
    first_route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    local_route = {
      "selected": {"hostId": "mriczo", "available": True, "immediate": False,
                   "deviceId": "gpu0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": False, "selectionPolicy": "local-queued",
    }
    rejection = server.PeerRequestError(
      'peer request failed 503: {"accepted": false, "error": "context 32,768 too small"}',
      status_code=503, retryable=True)
    with patch.object(server, "select_route", side_effect=[first_route, local_route]) as select, \
         patch.object(server, "forward_job_to_peer", side_effect=rejection) as forward, \
         patch.object(server, "persist_durable_job"):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertFalse(result["forwarded"])
    self.assertEqual(result["executionHostId"], "mriczo")
    forward.assert_called_once()
    self.assertEqual(select.call_count, 2)
    self.assertIn("macstudio", select.call_args.args[0]["routing"]["visitedHosts"])

  def test_peer_http_rejection_falls_back_to_commandcode_for_low_tier(self):
    payload = {
      "handleId": "commandcode-fallback",
      "runtimeName": "llama.cpp",
      "profileName": "glimmer",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Summarize this paragraph briefly."}],
        "max_tokens": 256}},
    }
    first_route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    no_route = {"selected": None, "candidates": [], "forwarded": False,
                "reason": "no executable local or peer GPU target"}
    rejection = server.PeerRequestError("peer request failed 503: no fit", status_code=503, retryable=True)
    with patch.object(server, "select_route", side_effect=[first_route, no_route]), \
         patch.object(server, "forward_job_to_peer", side_effect=rejection), \
         patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "dispatch_paused", return_value=False), \
         patch.object(server, "persist_durable_job"):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertEqual(result["route"]["selectionPolicy"], "commandcode-fallback")
    registered = next(iter(server._JOBS.values()))
    self.assertEqual(registered["runtimeName"], "commandcode")
    self.assertEqual(registered["deviceId"], "commandcode")
    self.assertEqual(registered["jobSpec"]["kind"], "commandcode-chat")

  def test_transport_failure_does_not_fall_back(self):
    payload = {
      "handleId": "transport-no-fallback",
      "runtimeName": "llama.cpp",
      "profileName": "glimmer",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain the quarterly results in detail."}],
        "max_tokens": 1024}},
    }
    route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    local_route = {
      "selected": {"hostId": "mriczo", "available": True, "immediate": False,
                   "deviceId": "gpu0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": False, "selectionPolicy": "local-queued",
    }
    failure = server.PeerRequestError("peer request failed: connection reset", retryable=True)
    with patch.object(server, "select_route", side_effect=[route, local_route]) as select, \
         patch.object(server, "forward_job_to_peer", side_effect=failure):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    # peer_submit_request_json confirms by handleId before raising, so a
    # timeout PeerRequestError falls back to the next host instead of
    # failing the turn.
    self.assertTrue(result["accepted"])
    self.assertFalse(result["forwarded"])
    self.assertEqual(result["executionHostId"], "mriczo")
    self.assertEqual(select.call_count, 2)

  def test_non_peer_exception_still_fails_fast(self):
    payload = {
      "handleId": "garbled-peer",
      "runtimeName": "llama.cpp",
      "profileName": "glimmer",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain the quarterly results in detail."}],
        "max_tokens": 1024}},
    }
    route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    with patch.object(server, "select_route", return_value=route) as select, \
         patch.object(server, "forward_job_to_peer", side_effect=RuntimeError("peer returned invalid JSON")):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    self.assertFalse(result["accepted"])
    self.assertTrue(result["error"].startswith("peer forwarding failed"))
    self.assertEqual(server._JOBS, {})
    select.assert_called_once()

  def test_peer_http_rejection_falls_back_to_codex_locally(self):
    payload = {
      "handleId": "codex-fallback-local",
      "runtimeName": "llama.cpp",
      "profileName": "custom-model",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain the quarterly results in detail."}],
        "max_tokens": 1024, "reasoning_effort": "high"}},
    }
    first_route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    no_route = {"selected": None, "candidates": [], "forwarded": False,
                "reason": "no executable local or peer GPU target"}
    rejection = server.PeerRequestError("peer request failed 503: no fit", status_code=503, retryable=True)
    with patch.object(server, "select_route", side_effect=[first_route, no_route]), \
         patch.object(server, "forward_job_to_peer", side_effect=rejection), \
         patch.object(server, "codex_auth_available", return_value=True), \
         patch.object(server, "dispatch_paused", return_value=False), \
         patch.object(server, "persist_durable_job"):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertEqual(result["route"]["selectionPolicy"], "codex-overflow-fallback")
    registered = next(iter(server._JOBS.values()))
    self.assertEqual(registered["runtimeName"], "codex-overflow")
    self.assertEqual(registered["deviceId"], "codex-overflow")
    self.assertEqual(registered["jobSpec"]["kind"], "codex-overflow-chat")

  def test_peer_http_rejection_falls_back_to_commandcode_for_xhigh(self):
    payload = {
      "handleId": "commandcode-fallback-xhigh",
      "runtimeName": "llama.cpp",
      "profileName": "glimmer",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain the quarterly results in detail."}],
        "max_tokens": 1024, "reasoning_effort": "xhigh"}},
    }
    first_route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    no_route = {"selected": None, "candidates": [], "forwarded": False,
                "reason": "no executable local or peer GPU target"}
    rejection = server.PeerRequestError("peer request failed 503: no fit", status_code=503, retryable=True)
    with patch.object(server, "select_route", side_effect=[first_route, no_route]), \
         patch.object(server, "forward_job_to_peer", side_effect=rejection), \
         patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "dispatch_paused", return_value=False), \
         patch.object(server, "persist_durable_job"):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertEqual(result["route"]["selectionPolicy"], "commandcode-fallback")
    registered = next(iter(server._JOBS.values()))
    self.assertEqual(registered["runtimeName"], "commandcode")
    self.assertEqual(registered["jobSpec"]["kind"], "commandcode-chat")
    self.assertEqual(registered.get("externalOverflowBackend"), "commandcode")

  def test_peer_http_rejection_falls_back_to_codex_peer(self):
    payload = {
      "handleId": "codex-fallback-peer",
      "runtimeName": "llama.cpp",
      "profileName": "custom-model",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain the quarterly results in detail."}],
        "max_tokens": 1024, "reasoning_effort": "high"}},
    }
    first_route = {
      "selected": {"hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
                   "immediate": True, "deviceId": "apple0", "runtimeName": "llama.cpp"},
      "candidates": [], "forwarded": True, "selectionPolicy": "session-affinity",
    }
    no_route = {"selected": None, "candidates": [], "forwarded": False,
                "reason": "no executable local or peer GPU target"}
    rejection = server.PeerRequestError("peer request failed 503: no fit", status_code=503, retryable=True)
    target = {"hostId": "swac", "url": "http://swac:18886", "deviceId": "codex-overflow",
              "available": True, "immediate": True}
    with patch.object(server, "select_route", side_effect=[first_route, no_route]), \
         patch.object(server, "forward_job_to_peer",
                      side_effect=[rejection, {"accepted": True, "remoteJobId": "peer-codex-1",
                                               "executionHostId": "swac"}]) as forward, \
         patch.object(server, "codex_auth_available", return_value=False), \
         patch.object(server, "codex_overflow_peer_target", return_value=target), \
         patch.object(server, "dispatch_paused", return_value=False):
      result = server.submit_job(payload, {"llama.cpp": {}}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertEqual(forward.call_count, 2)
    outgoing, job, route = forward.call_args.args
    self.assertEqual(route["selectionPolicy"], "codex-overflow-fallback")
    self.assertEqual(job["runtimeName"], "codex-overflow")
    self.assertEqual(job["jobSpec"]["kind"], "codex-overflow-chat")

  def test_failure_eligibility_keeps_safety_gates(self):
    low = {"jobSpec": {"payload": {"messages": [{"role": "user", "content": "Summarize this."}]}}}
    high = {"runtimeName": "llama.cpp", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "Explain the results in detail."}],
      "reasoning_effort": "high"}}}
    xhigh = {"runtimeName": "llama.cpp", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "Explain the results in detail."}],
      "reasoning_effort": "xhigh"}}}
    with patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "dispatch_paused", return_value=False):
      self.assertTrue(server.commandcode_failure_eligible(low))
      self.assertFalse(server.commandcode_failure_eligible(high))
      self.assertFalse(server.commandcode_failure_eligible({**low, "targetHostId": "swac"}))
      # Effort partitions: high -> Codex, xhigh -> CommandCode effort models.
      self.assertTrue(server.codex_failure_eligible(high))
      self.assertFalse(server.codex_failure_eligible(xhigh))
      self.assertTrue(server.commandcode_effort_failure_eligible(xhigh))
      self.assertFalse(server.commandcode_effort_failure_eligible(high))
      self.assertFalse(server.codex_failure_eligible({**high, "jobSpec": {"payload": {
        "messages": [{"role": "user", "content": "Explain the results in detail."}],
        "reasoning_effort": "low"}}}))
      self.assertFalse(server.codex_failure_eligible({**high, "targetHostId": "swac"}))
      self.assertFalse(server.commandcode_effort_failure_eligible({**xhigh, "targetHostId": "swac"}))
      self.assertFalse(server.commandcode_effort_failure_eligible({**xhigh, "jobSpec": {"payload": {
        "messages": [{"role": "user", "content": [
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
        "reasoning_effort": "xhigh"}}}))

  def test_no_peer_configuration_preserves_local_submission(self):
    server.configured_peers = lambda: {}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True, "score": 0
    }
    result = server.submit_job({
      "handleId": "local-only",
      "runtimeName": "ollama",
      "profileName": "qwen",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen", "prompt": "hi"}}
    }, {"ollama": {}}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertFalse(result["forwarded"])
    self.assertEqual(result["executionHostId"], "mriczo")


class HousekeeperSourceTraceTests(unittest.TestCase):
  def setUp(self):
    server._JOBS.clear()

  def tearDown(self):
    server._JOBS.clear()

  def test_queue_and_job_status_expose_the_submitting_worker(self):
    payload = {
      "handleId": "trace-handle",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "hostId": "legacy-host-field",
      "source": {
        "hostId": "debtcollecting",
        "username": "htaf",
        "workerId": "pyash-gpu-worker",
        "processId": 4321
      },
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hello"}}
    }
    with patch.object(server, "configured_peers", return_value={}), patch.object(
      server,
      "local_route_state",
      return_value={"hostId": "mriczo", "available": True, "immediate": True, "score": 10}
    ):
      accepted = server.submit_job(payload, {"ollama": {}}, "mriczo", source_address="192.0.2.41")

    self.assertTrue(accepted["accepted"])
    self.assertEqual(accepted["source"]["hostId"], "debtcollecting")
    self.assertEqual(accepted["source"]["username"], "htaf")
    queue = server.queue_view()
    self.assertEqual(queue["queuedCount"], 1)
    self.assertEqual(queue["runningCount"], 0)
    queued = next(job for job in queue["jobs"] if job["remoteJobId"] == accepted["remoteJobId"])
    self.assertEqual(queued["status"], "queued")
    self.assertEqual(queued["source"]["username"], "htaf")
    self.assertEqual(queued["source"]["workerId"], "pyash-gpu-worker")
    self.assertEqual(queued["source"]["peerAddress"], "192.0.2.41")

    details = server.job_status(accepted["remoteJobId"])
    self.assertEqual(details["source"]["hostId"], "debtcollecting")
    self.assertEqual(details["source"]["username"], "htaf")
    self.assertEqual(details["executionHostId"], "mriczo")

  def test_federation_preserves_source_identity(self):
    forwarded_payloads = []

    def fake_peer_request(_url, _path, payload, **_kwargs):
      forwarded_payloads.append(payload)
      return {"accepted": True, "remoteJobId": "peer-job"}

    source = {
      "hostId": "debtcollecting",
      "username": "htaf",
      "workerId": "pyash-gpu-worker",
      "processId": 4321,
      "peerAddress": "192.0.2.41"
    }
    job = {
      "remoteJobId": "local-job",
      "handleId": "trace-handle",
      "runtimeName": "ollama",
      "profileName": "qwen-test",
      "deviceId": "gpu0",
      "jobSpec": {"kind": "ollama-generate", "payload": {"model": "qwen-test", "prompt": "hello"}},
      "source": source
    }
    with patch.object(server, "peer_request_json", side_effect=fake_peer_request):
      result = server.forward_job_to_peer(
        {"targetHostId": "swac", "routing": {"originHostId": "mriczo", "forwardDepth": 0, "visitedHosts": []}},
        job,
        {"selected": {"hostId": "swac", "url": "http://swac:8090", "deviceId": "gpu1", "score": 20}}
      )

    self.assertTrue(result["accepted"])
    self.assertEqual(forwarded_payloads[0]["source"], source)
    self.assertEqual(forwarded_payloads[0]["targetHostId"], "swac")
    self.assertEqual(forwarded_payloads[0]["deviceId"], "gpu1")
    self.assertEqual(result["route"]["deviceId"], "gpu1")
    self.assertEqual(result["route"]["originHostId"], "mriczo")


class HousekeeperIdleReaperTests(unittest.TestCase):
  def registry(self):
    return {"comfyui": {
      "runtimeName": "comfyui",
      "activityProbe": "comfyui-queue",
      "dischargeKind": "comfyui",
      "deviceId": "gpu0"
    }}

  def test_reaper_discharges_resident_runtime_after_idle_probe_and_exclusive_gate(self):
    registry = self.registry()
    gate = server.DeviceExecutionGate()
    calls = []
    with patch.object(server, "observe_runtime_activity", return_value={"state": "idle"}), \
         patch.object(server, "runtime_gpu_residency", return_value={"state": "resident", "usedMemoryMb": 6144}), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "discharge_runtime", side_effect=lambda name, _entry: calls.append(name) or {
           "success": True, "reason": "freed"
         }):
      outcomes = server.run_idle_runtime_reaper_once(registry)

    self.assertEqual(calls, ["comfyui"])
    self.assertEqual(outcomes[0]["state"], "discharged")
    self.assertFalse(gate.exclusive)

  def test_reaper_skips_cooldown_unknown_empty_and_unsupported_runtime(self):
    registry = self.registry()
    registry["ollama"] = {
      "runtimeName": "ollama", "activityProbe": "ollama-access-log", "dischargeKind": "ollama"
    }
    registry["strata"] = {
      "runtimeName": "strata", "activityProbe": "strata-status", "dischargeKind": "strata"
    }
    registry["huggingface"] = {
      "runtimeName": "huggingface",
      "activityProbe": "provider-owned",
      "dischargeKind": "huggingface"
    }
    states = {
      "comfyui": {"state": "cooldown"},
      "ollama": {"state": "unknown"},
      "strata": {"state": "idle"}
    }
    with patch.object(server, "observe_runtime_activity", side_effect=lambda name, *_args: states[name]), \
         patch.object(server, "runtime_gpu_residency", return_value={"state": "empty"}), \
         patch.object(server, "execution_gate_for") as gate_for, \
         patch.object(server, "discharge_runtime") as discharge:
      outcomes = server.run_idle_runtime_reaper_once(registry)

    self.assertEqual([item["state"] for item in outcomes], ["cooldown", "unsupported", "unknown", "empty"])
    gate_for.assert_not_called()
    discharge.assert_not_called()

  def test_reaper_skips_when_managed_gpu_execution_gate_is_busy(self):
    gate = server.DeviceExecutionGate()
    self.assertTrue(gate.try_acquire_exclusive())
    with patch.object(server, "observe_runtime_activity", return_value={"state": "idle"}), \
         patch.object(server, "runtime_gpu_residency", return_value={"state": "resident", "usedMemoryMb": 6144}), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "discharge_runtime") as discharge:
      outcomes = server.run_idle_runtime_reaper_once(self.registry())
    gate.release(shared=False)

    self.assertEqual(outcomes[0]["state"], "busy")
    discharge.assert_not_called()

  def test_reaper_skips_runtime_when_residency_cannot_be_verified(self):
    with patch.object(server, "observe_runtime_activity", return_value={"state": "idle"}), \
         patch.object(server, "runtime_gpu_residency", return_value={"state": "unknown", "reason": "probe failed"}), \
         patch.object(server, "execution_gate_for") as gate_for, \
         patch.object(server, "discharge_runtime") as discharge:
      outcomes = server.run_idle_runtime_reaper_once(self.registry())

    self.assertEqual(outcomes[0]["state"], "unknown")
    gate_for.assert_not_called()
    discharge.assert_not_called()


class HousekeeperStrataKeepWarmTests(unittest.TestCase):
  def setUp(self):
    self.original_profiles = dict(server._PROFILES)

  def tearDown(self):
    server._PROFILES.clear()
    server._PROFILES.update(self.original_profiles)

  def registry(self, *, keep_warm=True):
    return {"strata": {
      "runtimeName": "strata",
      "deviceId": "gpu0",
      "minimumVramRequiredMb": 11736,
      "keepWarm": keep_warm
    }}

  def unloaded_status(self):
    return {
      "runtimeName": "strata",
      "status": "running",
      "loaded": False,
      "model": "qwen4-35b-a3b-compact"
    }

  def test_warms_exact_configured_model_when_idle_and_capacity_fits(self):
    gate = server.DeviceExecutionGate()
    observed_jobs = []

    def capacity_plan(job, _registry):
      observed_jobs.append(job)
      return {"decision": "fits", "requiredVramMb": 11736, "freeBeforeMb": 11797}

    with patch.object(server, "parse_runtime_status", return_value=self.unloaded_status()), \
         patch.object(server, "local_execution_slot_busy", return_value=False), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "capacity_plan_for_job", side_effect=capacity_plan), \
         patch.object(server, "request_strata_json", return_value={"loaded": True}) as load:
      result = server.run_strata_keep_warm_once(self.registry())

    self.assertEqual(result["state"], "warmed")
    self.assertEqual(result["model"], "qwen4-35b-a3b-compact")
    self.assertEqual(len(observed_jobs), 1)
    self.assertFalse(observed_jobs[0]["dischargeAllowed"])
    load.assert_called_once()
    self.assertTrue(server._PROFILES["qwen4-35b-a3b-compact"]["loaded"])
    self.assertFalse(gate.exclusive)

  def test_does_not_warm_while_local_gpu_work_is_queued_or_running(self):
    with patch.object(server, "parse_runtime_status", return_value=self.unloaded_status()), \
         patch.object(server, "local_execution_slot_busy", return_value=True), \
         patch.object(server, "execution_gate_for") as gate_for, \
         patch.object(server, "request_strata_json") as load:
      result = server.run_strata_keep_warm_once(self.registry())

    self.assertEqual(result["state"], "busy")
    gate_for.assert_not_called()
    load.assert_not_called()

  def test_waits_without_displacing_another_runtime_when_vram_is_insufficient(self):
    gate = server.DeviceExecutionGate()
    with patch.object(server, "parse_runtime_status", return_value=self.unloaded_status()), \
         patch.object(server, "local_execution_slot_busy", return_value=False), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "capacity_plan_for_job", return_value={
           "decision": "insufficient",
           "requiredVramMb": 11736,
           "freeBeforeMb": 10000,
           "reason": "another runtime still owns GPU memory"
         }), \
         patch.object(server, "request_strata_json") as load:
      result = server.run_strata_keep_warm_once(self.registry())

    self.assertEqual(result["state"], "waiting-for-capacity")
    self.assertEqual(result["freeVramMb"], 10000)
    load.assert_not_called()
    self.assertFalse(gate.exclusive)

  def test_disabled_keep_warm_does_not_probe_or_load_strata(self):
    with patch.object(server, "parse_runtime_status") as status, \
         patch.object(server, "request_strata_json") as load:
      result = server.run_strata_keep_warm_once(self.registry(keep_warm=False))

    self.assertEqual(result["state"], "disabled")
    status.assert_not_called()
    load.assert_not_called()


class HousekeeperPersistentCapacityWaitTests(unittest.TestCase):
  def test_strata_capacity_shortage_stays_queued_past_configured_wait_until_fit(self):
    job = {
      "remoteJobId": "strata-capacity-kept-queued",
      "runtimeName": "strata",
      "profileName": "qwen4-test",
      "jobSpec": {
        "kind": "strata-chat",
        "capacityWaitSec": 0.01,
        "payload": {"model": "qwen4-test", "messages": []}
      }
    }
    calls = 0

    def check_capacity(_job, _registry):
      nonlocal calls
      calls += 1
      if calls < 4:
        raise RuntimeError("free VRAM plus safely reclaimable idle VRAM is insufficient")
      return {"decision": "fits"}

    clock = [0]

    def advance_clock():
      clock[0] += 1000
      return clock[0]

    expected = {"status": "success"}
    with patch.object(server, "ensure_capacity_for_job", side_effect=check_capacity), \
         patch.object(server, "execute_strata_job", return_value=expected), \
         patch.object(server.time, "time", side_effect=advance_clock), \
         patch.object(server.time, "sleep", return_value=None):
      actual = server.execute_job(job, {"strata": {"runtimeName": "strata"}})

    self.assertEqual(actual, expected)
    self.assertEqual(calls, 4)
    self.assertTrue(server.capacity_waitable_error(
      RuntimeError("free VRAM plus safely reclaimable idle VRAM is insufficient")
    ))


class HousekeeperVliwPackTests(unittest.TestCase):
  def valid_job_spec(self):
    pack = b"PYACVLIW" + struct.pack("<HHHHIIII", 1, 16, 16, 32, 1, 32, 64, 0) + bytes(32)
    return {
      "kind": "pyac-pack-execute",
      "resourceRequest": {"vramRequiredMb": 64},
      "payload": {"packBase64": base64.b64encode(pack).decode("ascii")}
    }

  def test_submit_accepts_a_valid_pyac_pack_and_rejects_invalid_pack_bytes(self):
    temp_dir = tempfile.TemporaryDirectory(prefix="gpu-housekeeper-vliw-submit-")
    previous = os.environ.get("GPU_HOUSEKEEPER_PYA_DIR")
    os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = temp_dir.name
    server._JOBS.clear()
    route = {"selected": {"hostId": "mriczo", "deviceId": "gpu0", "score": 1, "reason": "test"}}
    try:
      with patch.object(server, "select_route", return_value=route):
        accepted = server.submit_job({
          "handleId": "vliw-valid",
          "runtimeName": "vliw",
          "profileName": "pyac-vliw-rust-gpu",
          "jobSpec": self.valid_job_spec()
        }, {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])}, "mriczo")

        invalid = self.valid_job_spec()
        invalid["payload"]["packBase64"] = "not valid base64"
        rejected = server.submit_job({
          "handleId": "vliw-invalid",
          "runtimeName": "vliw",
          "profileName": "pyac-vliw-rust-gpu",
          "jobSpec": invalid
        }, {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])}, "mriczo")

        removed_batch = self.valid_job_spec()
        removed_batch["kind"] = "vliw-batch-evaluate"
        rejected_batch = server.submit_job({
          "handleId": "vliw-removed-batch",
          "runtimeName": "vliw",
          "profileName": "vliw-batch-evaluator",
          "jobSpec": removed_batch
        }, {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])}, "mriczo")

      self.assertTrue(accepted["accepted"])
      self.assertFalse(rejected["accepted"])
      self.assertIn("base64 is invalid", rejected["error"])
      self.assertFalse(rejected_batch["accepted"])
      self.assertIn("unsupported vliw jobSpec.kind", rejected_batch["error"])
    finally:
      server._JOBS.clear()
      if previous is None:
        os.environ.pop("GPU_HOUSEKEEPER_PYA_DIR", None)
      else:
        os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = previous
      temp_dir.cleanup()

  def test_vliw_runtime_health_requires_gpu_assignment_and_protocol_v1(self):
    runtime = dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])
    running_inspect = json.dumps([{
      "State": {"Running": True, "Status": "running"},
      "HostConfig": {"DeviceRequests": [{"Driver": "nvidia", "Count": -1}]}
    }])
    no_gpu_inspect = json.dumps([{
      "State": {"Running": True, "Status": "running"},
      "HostConfig": {"DeviceRequests": []}
    }])
    with patch.object(server, "run_docker", return_value={"success": True, "stdout": running_inspect}), \
         patch.object(server, "request_vliw_runtime_json", return_value={"ready": True, "protocolVersion": 1}):
      available = server.parse_runtime_status(runtime)
    with patch.object(server, "run_docker", return_value={"success": True, "stdout": no_gpu_inspect}), \
         patch.object(server, "request_vliw_runtime_json") as health:
      unavailable = server.parse_runtime_status(runtime)

    self.assertEqual(available["status"], "running")
    self.assertTrue(available["gpuObserved"])
    self.assertEqual(available["protocolVersion"], 1)
    self.assertEqual(unavailable["status"], "unavailable")
    self.assertFalse(unavailable["gpuObserved"])
    health.assert_not_called()

  def test_vliw_runtime_registry_migrates_old_direct_worker_entry(self):
    legacy = json.dumps([{
      "runtimeName": "vliw",
      "runtimeMode": "housekeeper-vliw",
      "containerName": "",
      "beginAction": [],
      "stopAction": [],
      "restartAction": [],
      "concurrencySafe": True
    }])
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_RUNTIME_REGISTRY": legacy,
      "GPU_HOUSEKEEPER_VLIW_RUNTIME_URL": "http://vliw-runtime.test:18887"
    }, clear=False):
      runtime = server.load_runtime_registry()["vliw"]

    self.assertEqual(runtime["runtimeMode"], "rust-vliw-http")
    self.assertEqual(runtime["containerName"], "pyac-vliw-runtime")
    self.assertEqual(runtime["runtimeUrl"], "http://vliw-runtime.test:18887")
    self.assertEqual(runtime["beginAction"], ["start", "pyac-vliw-runtime"])
    self.assertEqual(runtime["dischargeKind"], "vliw")
    self.assertFalse(runtime["concurrencySafe"])

  def test_vliw_dispatch_sends_the_canonical_pack_to_runtime_api(self):
    job = {
      "remoteJobId": "vliw-http-dispatch",
      "runtimeName": "vliw",
      "jobSpec": self.valid_job_spec()
    }
    result = {"ok": True, "backend": "rust-gpu-vulkan", "values": []}
    with patch.object(server, "request_vliw_runtime_pack", return_value=result) as request:
      actual = server.execute_vliw_pack_gpu(job)

    self.assertEqual(actual, result)
    pathname, pack, job_id = request.call_args.args[:3]
    self.assertEqual(pathname, "/v1/execute-pack")
    self.assertEqual(pack, base64.b64decode(job["jobSpec"]["payload"]["packBase64"]))
    self.assertEqual(job_id, "vliw-http-dispatch")

  def test_vliw_readiness_waits_if_service_is_already_starting(self):
    runtime = dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])
    runtime["runtimeReadyTimeoutSec"] = 1
    with patch.object(server, "parse_runtime_status", side_effect=[
      {"status": "starting", "gpuObserved": True},
      {"status": "running", "gpuObserved": True}
    ]), patch.object(server, "runtime_action") as action, patch.object(server.time, "sleep"):
      server.ensure_runtime_ready({"vliw": runtime}, "vliw")

    action.assert_not_called()

  def test_vliw_dispatch_calls_the_rust_gpu_pack_worker(self):
    job = {
      "remoteJobId": "vliw-dispatch",
      "runtimeName": "vliw",
      "profileName": "pyac-vliw-rust-gpu",
      "deviceId": "gpu1",
      "jobSpec": self.valid_job_spec()
    }
    result = {"ok": True, "backend": "rust-gpu-vulkan", "values": []}
    with patch.object(server, "ensure_capacity_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "execute_vliw_pack_gpu", return_value=result) as execute:
      actual = server.execute_job(job, {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])})

    self.assertEqual(actual, result)
    execute.assert_called_once_with(job)


class HousekeeperVliwRuntimeMaintenanceTests(unittest.TestCase):
  def setUp(self):
    with server._LOCK:
      server._JOBS.clear()
      server._JOB_CANCEL_EVENTS.clear()
      server._STARTED_JOB_IDS.clear()
      server._RUNNING_JOB_IDS.clear()
      server._RUNTIME_PAUSED.discard("vliw")
      event = server._RUNTIME_PAUSE_EVENTS.setdefault("vliw", threading.Event())
      event.clear()

  def job(self, remote_job_id, runtime_name="vliw", device_id="gpu0"):
    return {
      "remoteJobId": remote_job_id,
      "handleId": remote_job_id,
      "runtimeName": runtime_name,
      "profileName": f"{runtime_name}-test",
      "jobSpec": {"kind": "test-job", "sleepMs": 10, "capacityWaitSec": 3},
      "deviceId": device_id,
      "status": "queued",
      "message": "queued",
      "submittedAt": "2026-11-17T00:00:00Z",
      "startedAt": "",
      "finishedAt": "",
      "forwarded": False
    }

  def test_pause_drains_started_work_and_holds_new_vliw_submissions(self):
    active = self.job("vliw-active")
    queued = self.job("vliw-queued")
    server._JOBS[active["remoteJobId"]] = active
    server._JOBS[queued["remoteJobId"]] = queued
    server._STARTED_JOB_IDS.add(active["remoteJobId"])
    event = server.runtime_pause_event("vliw")

    def finish_active():
      self.assertTrue(event.wait(1))
      time.sleep(0.05)
      with server._LOCK:
        server._STARTED_JOB_IDS.discard(active["remoteJobId"])

    finisher = threading.Thread(target=finish_active, daemon=True)
    finisher.start()
    drained = server.pause_runtime_dispatch("vliw", timeout_seconds=1)
    finisher.join(timeout=1)

    self.assertTrue(drained["success"])
    self.assertFalse(server.start_registered_job(queued["remoteJobId"], {"vliw": {}}))
    self.assertEqual(queued["status"], "queued")

  def test_capacity_wait_is_returned_to_durable_queue_during_pause(self):
    job = self.job("vliw-capacity-wait")
    server._JOBS[job["remoteJobId"]] = job
    gate = server.DeviceExecutionGate()
    registry = {"vliw": {"runtimeName": "vliw", "concurrencySafe": True}}

    def wait_for_capacity_message():
      deadline = time.monotonic() + 2
      while time.monotonic() < deadline:
        if job.get("message") == "waiting for GPU capacity":
          return True
        time.sleep(0.01)
      return False

    with patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "ensure_capacity_for_job", side_effect=RuntimeError("GPU capacity temporarily unavailable")), \
         patch.object(server, "capacity_poll_seconds", return_value=2), \
         patch.object(server, "run_idle_runtime_reaper_once", return_value=[]):
      self.assertTrue(server.start_registered_job(job["remoteJobId"], registry))
      self.assertTrue(wait_for_capacity_message())
      drained = server.pause_runtime_dispatch("vliw", timeout_seconds=2)

    self.assertTrue(drained["success"])
    self.assertEqual(job["status"], "queued")
    self.assertEqual(job["message"], "held for VLIW runtime maintenance")
    self.assertIsNone(job["error"])
    self.assertFalse(gate.shared)

  def test_resuming_vliw_does_not_resume_or_restart_other_runtime_jobs(self):
    vliw = self.job("vliw-held")
    other = self.job("ollama-ready", runtime_name="ollama", device_id="gpu1")
    forwarded = self.job("vliw-forwarded")
    forwarded["forwarded"] = True
    server._JOBS.update({
      vliw["remoteJobId"]: vliw,
      other["remoteJobId"]: other,
      forwarded["remoteJobId"]: forwarded
    })
    server._RUNTIME_PAUSED.add("vliw")
    server.runtime_pause_event("vliw").set()

    with patch.object(server, "start_registered_job", return_value=True) as start:
      resumed = server.resume_runtime_dispatch("vliw", {"vliw": {}, "ollama": {}})

    self.assertEqual(resumed, ["vliw-held"])
    start.assert_called_once_with("vliw-held", {"vliw": {}, "ollama": {}})
    self.assertFalse(server.runtime_pause_event("vliw").is_set())

  def test_vliw_stop_and_begin_http_controls_hold_then_resume_queue(self):
    registry = {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])}
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{listener.server_address[1]}"

    def post(path):
      request = Request(
        f"{base_url}{path}",
        data=b'{"runtimeName":"vliw"}',
        headers={"Content-Type": "application/json"},
        method="POST"
      )
      with urlopen(request, timeout=3) as response:
        return json.loads(response.read().decode("utf-8"))

    try:
      with patch.object(server.state, "RUNTIME_REGISTRY", registry), \
           patch.object(server, "runtime_action", return_value={"success": True, "status": "stopped"}) as action:
        stopped = post("/runtime/stop")
        self.assertTrue(server.runtime_pause_event("vliw").is_set())
        self.assertIn("remains held", stopped["message"])
        action.assert_called_once_with(registry, "vliw", "stopAction")

      with patch.object(server.state, "RUNTIME_REGISTRY", registry), \
           patch.object(server, "ensure_runtime_ready"):
        begun = post("/runtime/begin")
        self.assertEqual(begun["status"], "running")
        self.assertFalse(server.runtime_pause_event("vliw").is_set())
    finally:
      listener.shutdown()
      listener.server_close()
      thread.join(timeout=2)

  def test_idle_vliw_discharge_stops_only_service_and_reopens_dispatch(self):
    registry = {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])}
    with patch.object(server.state, "RUNTIME_REGISTRY", registry), \
         patch.object(server, "observe_runtime_activity", return_value={"state": "idle"}), \
         patch.object(server, "runtime_action", return_value={"success": True, "status": "stopped"}) as action:
      result = server.discharge_runtime("vliw", registry["vliw"])

    self.assertTrue(result["success"])
    self.assertIn("without restarting Housekeeper", result["reason"])
    action.assert_called_once_with(registry, "vliw", "stopAction")
    self.assertFalse(server.runtime_pause_event("vliw").is_set())

  def test_idle_reaper_manages_the_vliw_service_as_its_own_runtime(self):
    registry = {"vliw": dict(server.DEFAULT_RUNTIME_REGISTRY["vliw"])}
    gate = server.DeviceExecutionGate()
    with patch.object(server.state, "RUNTIME_REGISTRY", registry), \
         patch.object(server, "observe_runtime_activity", return_value={"state": "idle"}), \
         patch.object(server, "runtime_gpu_residency", return_value={"state": "resident"}), \
         patch.object(server, "execution_gate_for", return_value=gate), \
         patch.object(server, "runtime_action", return_value={"success": True, "status": "stopped"}) as action:
      outcomes = server.run_idle_runtime_reaper_once(registry)

    self.assertEqual(outcomes[0]["runtimeName"], "vliw")
    self.assertEqual(outcomes[0]["state"], "discharged")
    action.assert_called_once_with(registry, "vliw", "stopAction")
    self.assertFalse(gate.exclusive)

class HousekeeperLatencyAndAffinityTests(unittest.TestCase):
  def setUp(self):
    self.original_pya_dir = os.environ.get("GPU_HOUSEKEEPER_PYA_DIR")
    self.original_strata_status_cache_enabled = server.state._STRATA_STATUS_CACHE_ENABLED
    self.temp_dir = tempfile.TemporaryDirectory(prefix="gpu-housekeeper-affinity-")
    os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.temp_dir.name
    server.state._STRATA_STATUS_CACHE_ENABLED = False
    with server._STRATA_STATUS_CACHE_LOCK:
      server._STRATA_STATUS_CACHE.update({"observedAt": 0.0, "status": None})
    server._JOBS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server._JOB_STATUS_EVENTS.clear()
    server._SESSION_AFFINITY.clear()
    server._PEER_ROUTE_CACHE.clear()
    server._PEER_ROUTE_INFLIGHT.clear()
    with server._QWEN4_ROUTE_LOCK:
      server._QWEN4_ROUTE_RESERVATIONS.clear()
    server._PEER_ROUTE_STATS.update({"cacheHits": 0, "probeDeferrals": 0, "completedProbes": 0})
    server._LATENCY_OBSERVATIONS.clear()
    server._STRATA_STATUS_REFRESH_EVENT.clear()
    with server._STRATA_CACHE_METRICS_LOCK:
      server._STRATA_CACHE_METRICS.update({
        "available": False,
        "observedAt": "",
        "conversationCache": None,
        "error": "not sampled"
      })

  def tearDown(self):
    server._JOBS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server._JOB_STATUS_EVENTS.clear()
    server._SESSION_AFFINITY.clear()
    server._PEER_ROUTE_CACHE.clear()
    server._PEER_ROUTE_INFLIGHT.clear()
    with server._QWEN4_ROUTE_LOCK:
      server._QWEN4_ROUTE_RESERVATIONS.clear()
    server._PEER_ROUTE_STATS.update({"cacheHits": 0, "probeDeferrals": 0, "completedProbes": 0})
    server._LATENCY_OBSERVATIONS.clear()
    server.state._STRATA_STATUS_CACHE_ENABLED = self.original_strata_status_cache_enabled
    server._STRATA_STATUS_REFRESH_EVENT.clear()
    with server._STRATA_CACHE_METRICS_LOCK:
      server._STRATA_CACHE_METRICS.update({
        "available": False,
        "observedAt": "",
        "conversationCache": None,
        "error": "not sampled"
      })
    if self.original_pya_dir is None:
      os.environ.pop("GPU_HOUSEKEEPER_PYA_DIR", None)
    else:
      os.environ["GPU_HOUSEKEEPER_PYA_DIR"] = self.original_pya_dir
    self.temp_dir.cleanup()

  def test_session_affinity_is_private_deterministic_and_model_scoped(self):
    payload = {
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "sessionAffinityKey": "coding-session-7"
    }
    affinity = server.session_affinity_id(payload)
    self.assertEqual(len(affinity), 64)
    self.assertEqual(affinity, server.session_affinity_id(payload))
    self.assertNotIn("coding-session-7", affinity)
    self.assertNotEqual(
      affinity,
      server.session_affinity_id({**payload, "profileName": "different-model"})
    )
    with self.assertRaisesRegex(ValueError, "at most 2048"):
      server.session_affinity_id({**payload, "sessionAffinityKey": "x" * 2049})

  def test_qwen4_queue_depth_counts_waiting_and_running_local_jobs(self):
    previous_running_id = server.state._RUNNING_JOB_ID
    previous_running_ids = {key: set(value) for key, value in server._RUNNING_JOB_IDS.items()}
    server.state._RUNNING_JOB_ID = None
    server._RUNNING_JOB_IDS.clear()
    server._JOBS.update({
      "queued-local-1": {"status": "queued", "forwarded": False},
      "running-local": {"status": "running", "forwarded": False},
      "forwarded-origin": {"status": "running", "forwarded": True},
    })
    try:
      self.assertEqual(server.queue_depth(), 2)
    finally:
      server._RUNNING_JOB_IDS.clear()
      server._RUNNING_JOB_IDS.update(previous_running_ids)
      server.state._RUNNING_JOB_ID = previous_running_id

  def test_session_affinity_remembers_host_and_expires_old_entries(self):
    server.remember_session_affinity("a" * 64, "SWAC")
    self.assertEqual(server.session_affinity_owner("a" * 64), "swac")
    with server._LOCK:
      server._SESSION_AFFINITY["b" * 64] = {
        "hostId": "mriczo",
        "lastUsed": time.monotonic() - server._SESSION_AFFINITY_TTL_SEC - 1
      }
    self.assertEqual(server.session_affinity_owner("b" * 64), "")

  def test_session_affinity_state_survives_housekeeper_restart(self):
    affinity = server.session_affinity_id({
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "sessionAffinityKey": "coding-session-7"
    })
    server.remember_session_affinity(affinity, "SWAC")
    state_path = server.persist_session_affinity_state()
    server._SESSION_AFFINITY.clear()

    restored = server.restore_session_affinity_state()

    self.assertEqual(restored, 1)
    self.assertEqual(server.session_affinity_owner(affinity), "swac")
    self.assertEqual(state_path.name, "session-affinity.pya")
    state_text = state_path.read_text(encoding="utf-8")
    self.assertIn("gpu housekeeper session affinity state", state_text)
    self.assertNotIn("coding-session-7", state_text)

  def test_session_affinity_keeps_a_queued_owner_instead_of_losing_its_cache(self):
    affinity = "d" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-iq4"}}
    }
    local = {
      "hostId": "mriczo", "deviceId": "gpu0", "available": True,
      "immediate": True, "warm": True, "estimatedCallSeconds": 10,
      "estimatedLoadSeconds": 0
    }
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "deviceId": "gpu0",
      "available": True, "immediate": False, "warm": True, "queueDepth": 2,
      "estimatedCallSeconds": 100
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "session-affinity")

  def test_session_affinity_rehomes_large_prompt_off_busy_owner(self):
    affinity = "c" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "glimmer",
      "profileName": "glimmer",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "model": "glimmer",
        "messages": [{"role": "user", "content": "word " * 20000}],
      }}
    }
    local = {"hostId": "mriczo", "available": True, "immediate": False, "warm": True}
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": False, "warm": True, "queueDepth": 2
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"glimmer": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertNotEqual(route["selectionPolicy"], "session-affinity")

  def test_session_affinity_waits_for_owner_probe_instead_of_using_another_host(self):
    affinity = "f" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-iq4"}}
    }
    local = {"hostId": "mriczo", "available": True, "immediate": True, "warm": True}
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=None):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertIsNone(route["selected"])
    self.assertTrue(route["retryable"])
    self.assertEqual(route["selectionPolicy"], "session-affinity-probe")

  def test_session_affinity_prefers_the_owner_when_it_is_immediate(self):
    affinity = "e" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-iq4"}}
    }
    local = {"hostId": "mriczo", "available": True, "immediate": True, "warm": True}
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": True, "warm": True
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "session-affinity")

  def test_qwen4_session_rehomes_from_busy_cache_owner_to_fastest_immediate_host(self):
    affinity = "a" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "continue"}]}}
    }
    local = {
      "hostId": "mriczo", "deviceId": "gpu0", "available": True,
      "immediate": True, "warm": True, "queueDepth": 0,
      "throughputSampleCount": 5, "measuredTokensPerSecond": 160
    }
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "deviceId": "gpu0",
      "available": True, "immediate": False, "warm": True, "queueDepth": 2,
      "throughputSampleCount": 5, "measuredTokensPerSecond": 65
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-immediate")
    self.assertIn("session affinity does not pin placement", route["reason"])

  def test_qwen4_pool_queues_on_least_loaded_host_when_all_hosts_are_busy(self):
    affinity = "b" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {"hostId": "mriczo", "available": True, "immediate": False, "queueDepth": 3}
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": False, "queueDepth": 2
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-queue")

  def test_qwen4_pool_queues_by_load_instead_of_affinity_wait_estimates(self):
    affinity = "9" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "continue"}]}}
    }
    local = {
      "hostId": "mriczo", "deviceId": "gpu0", "available": True,
      "immediate": False, "busy": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 20
    }
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "deviceId": "gpu0",
      "available": True, "immediate": False, "busy": True, "warm": True,
      "queueDepth": 4, "estimatedCallSeconds": 120
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-queue")

  def test_qwen4_pool_does_not_apply_affinity_savings_threshold_when_loads_tie(self):
    affinity = "8" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata", "profileName": "qwen4", "modelAlias": "qwen4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {
      "hostId": "mriczo", "available": True, "immediate": False,
      "busy": True, "warm": True, "queueDepth": 0, "estimatedCallSeconds": 20
    }
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": False, "busy": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 30
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-queue")

  def test_qwen4_pool_uses_idle_host_even_while_affinity_owner_has_active_turn(self):
    affinity = "c" * 64
    server.remember_session_affinity(affinity, "swac")
    server._JOBS["job-running-session-turn"] = {
      "sessionAffinityId": affinity,
      "status": "running"
    }
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {"hostId": "mriczo", "available": True, "immediate": True}
    owner = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": False, "queueDepth": 1
    }
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=owner):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-immediate")

  def test_qwen4_session_uses_local_immediate_host_while_owner_probe_is_pending(self):
    affinity = "d" * 64
    server.remember_session_affinity(affinity, "swac")
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "sessionAffinityId": affinity,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {"hostId": "mriczo", "available": True, "immediate": True, "warm": True}
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=None):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-immediate")

  def test_qwen4_new_work_prefers_fastest_idle_host_before_slower_idle_peer(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {
      "hostId": "mriczo", "available": True, "immediate": True,
      "score": 120, "routePriority": 300, "queueDepth": 0
    }
    peers = {
      "swac": {
        "hostId": "swac", "url": "http://swac:18886", "available": True,
        "immediate": False, "busy": True, "score": 100, "routePriority": 100,
        "queueDepth": 1
      },
      "macstudio": {
        "hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
        "immediate": True, "busy": False, "score": 120, "routePriority": 50,
        "queueDepth": 0
      }
    }
    with patch.object(server, "configured_peers", return_value={
      "swac": "http://swac:18886", "macstudio": "http://macstudio:18886"
    }), patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", side_effect=lambda host, _url, _job, **_kwargs: peers[host]):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-immediate")

  def test_qwen4_pool_ignores_preferred_residence_when_fastest_host_is_immediate(self):
    job = {
      "runtimeName": "strata", "profileName": "qwen4", "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {
      "hostId": "mriczo", "available": True, "immediate": True,
      "routePriority": 300, "score": 120, "queueDepth": 0
    }
    swac = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": True, "routePriority": 100, "score": 120, "queueDepth": 0
    }
    with patch.object(server, "preferred_residence_host", return_value="swac"), \
         patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=swac):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-immediate")

  def test_glimmer_busy_owner_yields_only_between_turns(self):
    job = {"runtimeName": "glimmer", "sessionAffinityId": "a" * 64}
    local = {"hostId": "mriczo", "available": True, "immediate": False, "busy": True}
    peer = {"hostId": "swac", "available": True, "immediate": True, "score": 100}
    for active, expected in [(False, "swac"), (True, "mriczo")]:
      with patch.object(server, "session_affinity_owner", return_value="mriczo"), \
           patch.object(server, "session_affinity_has_active_job", return_value=active), \
           patch.object(server, "configured_peers", return_value={"swac": "http://swac"}), \
           patch.object(server, "local_route_state", return_value=local), \
           patch.object(server, "peer_route_candidate_quick", return_value=peer) as probe:
        route = server.select_route({}, job, {}, "mriczo")
        self.assertEqual(route["selected"]["hostId"], expected)
        self.assertEqual(probe.call_args.kwargs["wait_seconds"], server._QWEN4_BUSY_PEER_ROUTE_WAIT_SEC)

  def test_glimmer_long_turn_gives_only_remote_owner_a_bounded_probe_grace(self):
    local = {"hostId": "mriczo", "available": True, "immediate": True, "score": 100}
    peer = {"hostId": "swac", "available": True, "immediate": True, "score": 10}
    for size, responsive, expected in [(60000, True, "swac"), (60000, False, "mriczo"), (30, True, "mriczo")]:
      job = {"runtimeName": "glimmer", "sessionAffinityId": "a" * 64,
             "jobSpec": {"payload": {"messages": [{"role": "user", "content": "x" * size}], "max_tokens": 65536}}}
      def probe(host, url, job, *, wait_seconds=None):
        if host != "swac" or size == 30:
          self.assertIsNone(wait_seconds)
          return None
        self.assertEqual(wait_seconds, server._QWEN4_BUSY_PEER_ROUTE_WAIT_SEC)
        return peer if responsive else None
      with self.subTest(size=size, responsive=responsive), \
           patch.object(server, "session_affinity_owner", return_value="swac"), \
           patch.object(server, "configured_peers", return_value={"swac": "http://swac", "other": "http://other"}), \
           patch.object(server, "local_route_state", return_value=local), \
           patch.object(server, "peer_route_candidate_quick", side_effect=probe):
        route = server.select_route({}, job, {}, "mriczo")
        self.assertEqual(route["selected"]["hostId"], expected)

  def test_glimmer_reservation_demotes_immediate_host(self):
    server._GLIMMER_ROUTE_RESERVATIONS.clear()
    server.reserve_glimmer_route("mriczo")
    self.assertEqual(server.glimmer_route_reservation_count("mriczo"), 1)
    job = {"runtimeName": "glimmer", "profileName": "glimmer"}
    local = {"hostId": "mriczo", "available": True, "immediate": True, "score": 20}
    peer = {"hostId": "swac", "url": "http://swac", "available": True, "immediate": True, "score": 10}
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=peer):
      route = server.select_route({}, job, {}, "mriczo")
    self.assertEqual(route["selected"]["hostId"], "swac")
    server._GLIMMER_ROUTE_RESERVATIONS.clear()

  def test_glimmer_reservation_expires_and_release_pops_one(self):
    server._GLIMMER_ROUTE_RESERVATIONS.clear()
    now = time.monotonic()
    server.reserve_glimmer_route("swac")
    server.reserve_glimmer_route("swac")
    self.assertEqual(server.glimmer_route_reservation_count("swac", now=now + 1), 2)
    server.release_glimmer_route("swac")
    self.assertEqual(server.glimmer_route_reservation_count("swac", now=now + 1), 1)
    self.assertEqual(server.glimmer_route_reservation_count("swac", now=now + 10), 0)
    server._GLIMMER_ROUTE_RESERVATIONS.clear()

  def test_glimmer_pending_peer_probe_retries_instead_of_local_queue(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer"}
    local = {"hostId": "mriczo", "available": True, "immediate": False, "busy": True}
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=None):
      route = server.select_route({}, job, {}, "mriczo")
    self.assertIsNone(route["selected"])
    self.assertTrue(route["retryable"])
    self.assertEqual(route["selectionPolicy"], "peer-probe-pending")

  def test_glimmer_idle_local_does_not_wait_on_pending_peer_probe(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer"}
    local = {"hostId": "mriczo", "available": True, "immediate": True, "score": 20}
    with patch.object(server, "configured_peers", return_value={"swac": "http://swac"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", return_value=None):
      route = server.select_route({}, job, {}, "mriczo")
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertFalse(route.get("retryable", False))

  def test_glimmer_explicit_pin_to_busy_local_stays_local(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer"}
    local = {"hostId": "mriczo", "available": True, "immediate": False, "busy": True}
    with patch.object(server, "local_route_state", return_value=local):
      route = server.select_route({"targetHostId": "mriczo"}, job, {}, "mriczo")
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "explicit-target")

  def test_glimmer_host_pin_targets_only_pinned_host(self):
    # `glimmer-mriczo` names its execution host: it queues locally even when
    # busy (the exclusive queue), and is never rehomed to a peer.
    job = {
      "runtimeName": "glimmer", "profileName": "glimmer-mriczo",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}}
    }
    self.assertEqual(server.host_glimmer_model_target(job), "mriczo")
    busy_local = {"hostId": "mriczo", "available": True, "immediate": False, "busy": True}
    with patch.object(server, "local_route_state", return_value=busy_local):
      route = server.select_route({}, job, {"glimmer": {}}, "mriczo")
    # Busy-but-available: the job queues on the pinned host's gate instead of
    # being forwarded to a peer.
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertEqual(route["selectionPolicy"], "explicit-target")
    self.assertFalse(route["forwarded"])
    self.assertFalse(server.rehome_allowed(job, "mriczo"))

  def test_bare_glimmer_remains_rehomeable(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer"}
    self.assertIsNone(server.host_glimmer_model_target(job))
    self.assertTrue(server.rehome_allowed(job, "mriczo"))

  def test_qwen4_busy_local_waits_for_warm_idle_peer_route_probe(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {
      "hostId": "mriczo", "available": True, "immediate": False,
      "busy": True, "score": 120, "routePriority": 0, "queueDepth": 1
    }
    swac = {
      "hostId": "swac", "url": "http://swac:18886", "available": True,
      "immediate": True, "busy": False, "warm": True, "score": 130,
      "routePriority": 0, "queueDepth": 0
    }
    observed_waits = []

    def peer_candidate(host, url, _job, *, wait_seconds=None):
      observed_waits.append((host, wait_seconds))
      return {**swac, "url": url}

    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", side_effect=peer_candidate):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-immediate")
    self.assertEqual(observed_waits, [("swac", server._QWEN4_BUSY_PEER_ROUTE_WAIT_SEC)])

  def test_three_qwen4_sessions_spread_across_three_immediate_hosts(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    priorities = {"mriczo": 300, "macstudio": 50, "swac": 100}
    busy_hosts = set()

    def candidate(host_id, url=""):
      busy = host_id in busy_hosts
      return {
        "hostId": host_id,
        "url": url,
        "available": True,
        "immediate": not busy,
        "busy": busy,
        "score": 120,
        "routePriority": priorities[host_id],
        "queueDepth": int(busy)
      }

    with patch.object(server, "configured_peers", return_value={
      "swac": "http://swac:18886", "macstudio": "http://macstudio:18886"
    }), patch.object(server, "local_route_state", side_effect=lambda *_args: candidate("mriczo")), \
         patch.object(server, "peer_route_candidate_quick", side_effect=lambda host, url, _job, **_kwargs: candidate(host, url)):
      selected_hosts = []
      for _ in range(3):
        route = server.select_route({}, job, {"strata": {}}, "mriczo")
        selected_host = route["selected"]["hostId"]
        selected_hosts.append(selected_host)
        busy_hosts.add(selected_host)

    self.assertEqual(selected_hosts, ["mriczo", "swac", "macstudio"])

  def test_three_concurrent_qwen4_routes_reserve_distinct_hosts_against_stale_snapshots(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    priorities = {"mriczo": 300, "macstudio": 50, "swac": 100}
    route_barrier = threading.Barrier(3)

    def candidate(host_id, url=""):
      return {
        "hostId": host_id,
        "url": url,
        "available": True,
        "immediate": True,
        "busy": False,
        "score": 120,
        "routePriority": priorities[host_id],
        "queueDepth": 0
      }

    def local_candidate(*_args):
      route_barrier.wait(timeout=1)
      return candidate("mriczo")

    with patch.object(server, "configured_peers", return_value={
      "swac": "http://swac:18886", "macstudio": "http://macstudio:18886"
    }), patch.object(server, "local_route_state", side_effect=local_candidate), \
         patch.object(server, "peer_route_candidate_quick", side_effect=lambda host, url, _job: candidate(host, url)):
      selected_hosts = []
      selected_lock = threading.Lock()

      def route_session(index):
        route = server.select_route({}, {**job, "sessionAffinityId": f"session-{index}"}, {"strata": {}}, "mriczo")
        with selected_lock:
          selected_hosts.append(route["selected"]["hostId"])

      threads = [threading.Thread(target=route_session, args=(index,)) for index in range(3)]
      for thread in threads:
        thread.start()
      for thread in threads:
        thread.join(timeout=2)

    self.assertEqual(len(set(selected_hosts)), 3)

  def test_qwen4_peer_probe_waits_long_enough_for_the_first_capacity_snapshot(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    started = threading.Event()
    release = threading.Event()
    candidate = {"hostId": "swac", "url": "http://swac:18886", "available": True, "immediate": True}

    def slow_probe(*_args):
      started.set()
      release.wait(timeout=1)
      return candidate

    release_timer = threading.Timer(0.45, release.set)
    with patch.object(server, "peer_route_candidate_with_fallback", side_effect=slow_probe):
      release_timer.start()
      result = server.peer_route_candidate_quick("swac", "http://swac:18886", job)
      self.assertTrue(started.is_set())
      self.assertEqual(result, candidate)
    release_timer.cancel()

  def test_qwen4_queues_on_least_loaded_host_when_all_pool_hosts_are_busy(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }
    local = {
      "hostId": "mriczo", "available": True, "immediate": False,
      "score": 100, "routePriority": 300, "queueDepth": 3
    }
    peers = {
      "swac": {
        "hostId": "swac", "url": "http://swac:18886", "available": True,
        "immediate": False, "busy": True, "score": 100, "routePriority": 100,
        "queueDepth": 2
      },
      "macstudio": {
        "hostId": "macstudio", "url": "http://macstudio:18886", "available": True,
        "immediate": False, "busy": True, "score": 100, "routePriority": 50,
        "queueDepth": 1
      }
    }
    with patch.object(server, "configured_peers", return_value={
      "swac": "http://swac:18886", "macstudio": "http://macstudio:18886"
    }), patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "peer_route_candidate_quick", side_effect=lambda host, _url, _job, **_kwargs: peers[host]):
      route = server.select_route({}, job, {"strata": {}}, "mriczo")

    self.assertEqual(route["selected"]["hostId"], "macstudio")
    self.assertEqual(route["selectionPolicy"], "qwen4-pool-queue")

  def test_peer_route_candidate_resolves_qwen4_to_the_peer_host_model(self):
    snapshot = {
      "capabilities": {"strataModelAliases": 1},
      "gpuReservations": [],
      "runtimes": [{
        "runtimeName": "strata", "status": "running",
        "modelAliases": {"qwen4": "qwen4-mriczo-variant"}
      }],
      "profiles": [],
      "modelLoadEstimates": [],
      "modelCallEstimates": [],
      "routePriority": 300,
      "routeThroughputPrior": {},
      "executionSlots": [],
      "devices": [{"deviceId": "gpu0"}],
      "queueDepth": 0
    }
    preview_payload = {}

    def fake_peer_request(_url, path, payload=None, timeout_ms=None):
      if path == "/snapshot":
        return snapshot
      preview_payload.update(payload)
      return {"feasible": True, "decision": "fits"}

    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-swac-variant",
      "modelAlias": "qwen4",
      "modelRoutingName": "qwen4",
      "resolvedModel": "qwen4-swac-variant",
      "jobSpec": {"kind": "strata-chat", "payload": {
        "model": "qwen4-swac-variant", "messages": [{"role": "user", "content": "hello"}]
      }}
    }
    with patch.object(server, "peer_request_json", side_effect=fake_peer_request), \
         patch.object(server, "device_candidates_for_job", return_value=["gpu0"]):
      candidate = server.peer_route_candidate("mriczo", "http://mriczo:18886", job)

    self.assertTrue(candidate["available"])
    self.assertEqual(candidate["resolvedModel"], "qwen4-mriczo-variant")
    self.assertEqual(preview_payload["profileName"], "qwen4-mriczo-variant")
    self.assertEqual(preview_payload["jobSpec"]["payload"]["model"], "qwen4-mriczo-variant")

  def test_peer_route_candidate_keeps_exact_model_routing_for_other_models(self):
    snapshot = {
      "gpuReservations": [],
      "runtimes": [{
        "runtimeName": "strata", "status": "running",
        "model": "llama-peer-variant",
        "modelAliases": {"qwen4": "qwen4-peer-variant"}
      }]
    }
    job = {
      "runtimeName": "strata", "profileName": "llama-origin-variant",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "llama-origin-variant"}}
    }
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", job)

    self.assertFalse(candidate["available"])
    self.assertIn("configured llama-peer-variant", candidate["reason"])

  def test_forwarded_qwen4_job_preserves_alias_and_uses_peer_exact_model(self):
    forwarded_payloads = []

    def fake_submit(_url, payload, **_kwargs):
      forwarded_payloads.append(payload)
      return {"accepted": True, "remoteJobId": "peer-qwen4-job"}

    job = {
      "remoteJobId": "local-qwen4-job",
      "handleId": "qwen4-routing-handle",
      "runtimeName": "strata",
      "profileName": "qwen4-swac-variant",
      "modelAlias": "qwen4",
      "modelRoutingName": "qwen4",
      "resolvedModel": "qwen4-swac-variant",
      "jobSpec": {"kind": "strata-chat", "payload": {
        "model": "qwen4-swac-variant", "messages": [{"role": "user", "content": "hello"}]
      }},
      "source": {"hostId": "swac"}
    }
    route = {
      "selected": {
        "hostId": "mriczo", "url": "http://mriczo:18886", "deviceId": "gpu0",
        "resolvedModel": "qwen4-mriczo-variant"
      },
      "selectionPolicy": "qwen4-pool-immediate"
    }
    with patch.object(server, "peer_submit_request_json", side_effect=fake_submit), \
         patch.object(server, "persist_durable_job"):
      result = server.forward_job_to_peer(
        {"routing": {"originHostId": "swac", "forwardDepth": 0, "visitedHosts": []}},
        job, route
      )

    self.assertTrue(result["accepted"])
    self.assertEqual(forwarded_payloads[0]["modelRoutingName"], "qwen4")
    self.assertEqual(forwarded_payloads[0]["profileName"], "qwen4-mriczo-variant")
    self.assertEqual(
      forwarded_payloads[0]["jobSpec"]["payload"]["model"],
      "qwen4-mriczo-variant"
    )

  def test_peer_route_candidate_uses_fresh_cache_without_blocking_probe(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-iq4"}}
    }
    key = ("swac", ("http://swac:18886",), server.peer_route_cache_signature(job))
    candidate = {"hostId": "swac", "url": "http://swac:18886", "available": True, "immediate": True}
    server._PEER_ROUTE_CACHE[key] = {"observedAt": time.monotonic(), "candidate": candidate}
    result = server.peer_route_candidate_quick("swac", "http://swac:18886", job)
    self.assertEqual(result, candidate)
    self.assertEqual(server._PEER_ROUTE_STATS["cacheHits"], 1)

  def test_cold_peer_probe_is_deferred_after_a_bounded_wait(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-iq4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-iq4"}}
    }
    started = threading.Event()
    release = threading.Event()
    candidate = {"hostId": "swac", "url": "http://swac:18886", "available": True, "immediate": True}

    def slow_probe(*_args):
      started.set()
      release.wait(timeout=1)
      return candidate

    started_at = time.monotonic()
    with patch.object(server, "peer_route_candidate_with_fallback", side_effect=slow_probe):
      result = server.peer_route_candidate_quick(
        "swac", "http://swac:18886", job, wait_seconds=0.01
      )
      elapsed = time.monotonic() - started_at
      self.assertIsNone(result)
      self.assertTrue(started.wait(timeout=0.2))
      key = ("swac", ("http://swac:18886",), server.peer_route_cache_signature(job))
      future = server._PEER_ROUTE_INFLIGHT[key]
      release.set()
      future.result(timeout=1)

    self.assertLess(elapsed, 0.075)
    self.assertEqual(server._PEER_ROUTE_STATS["probeDeferrals"], 1)
    self.assertEqual(server.peer_route_candidate_quick("swac", "http://swac:18886", job), candidate)

  def test_latency_snapshot_reports_percentiles_and_session_affinity_counts(self):
    server.record_housekeeper_latency("route", 10)
    server.record_housekeeper_latency("route", 30)
    server.remember_session_affinity("c" * 64, "swac")
    metrics = server.routing_metrics()
    self.assertEqual(metrics["latency"]["route"]["sampleCount"], 2)
    self.assertEqual(metrics["latency"]["route"]["p50Ms"], 10)
    self.assertEqual(metrics["latency"]["route"]["p95Ms"], 30)
    self.assertEqual(metrics["sessionAffinity"]["activeEntries"], 1)

  def test_chat_usage_metrics_expose_cached_prompt_share(self):
    usage = server.chat_generation_metrics({
      "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 75}
      }
    })
    self.assertEqual(usage, {
      "prompt_tokens": 100,
      "cached_prompt_tokens": 75,
      "output_tokens": 15
    })
    estimate = server.model_call_estimates([{
      "runtime name": "strata",
      "model name": "qwen4-iq4",
      "job kind": "strata-chat",
      "execution seconds": 2,
      "outcome": "success",
      "prompt tokens": usage["prompt_tokens"],
      "cached prompt tokens": usage["cached_prompt_tokens"],
      "observed timestamp": "2026-12-10T00:00:00Z"
    }])[0]
    self.assertEqual(estimate["cachedPromptShare"], 0.75)

  def test_warm_strata_status_uses_the_background_cache_for_admission(self):
    status = {"service": "strata", "loaded": True, "context": {"max_positions": 262144}}
    with server._STRATA_STATUS_CACHE_LOCK:
      server._STRATA_STATUS_CACHE.update({"observedAt": time.monotonic(), "status": status})
    server.state._STRATA_STATUS_CACHE_ENABLED = True
    server._JOB_CONTEXT.strata_status_cache = {}
    try:
      with patch.object(server, "request_strata_json") as request:
        self.assertEqual(server.request_strata_status(), status)
        request.assert_not_called()
    finally:
      del server._JOB_CONTEXT.strata_status_cache

  def test_routing_estimates_reuse_one_bounded_observation_snapshot(self):
    loading = [{
      "runtime name": "strata", "model name": "qwen4", "loading seconds": 8.0,
      "observed timestamp": "2026-12-10T00:00:00Z"
    }]
    calls = [{
      "runtime name": "strata", "model name": "qwen4", "job kind": "strata-chat",
      "execution seconds": 1.0, "outcome": "success", "observed timestamp": "2026-12-10T00:00:00Z"
    }]
    with patch.object(server, "model_loading_observations", return_value=loading) as read_loading, \
         patch.object(server, "runtime_call_observations", return_value=calls) as read_calls:
      first = server.routing_estimate_snapshot()
      second = server.routing_estimate_snapshot()
      self.assertIs(first, second)
      read_loading.assert_called_once_with()
      read_calls.assert_called_once_with()

      server.invalidate_routing_estimate_snapshot()
      server.routing_estimate_snapshot()

    self.assertEqual(read_loading.call_count, 2)
    self.assertEqual(read_calls.call_count, 2)

  def test_strata_conversation_cache_metrics_are_sampled_outside_snapshot_requests(self):
    conversation_cache = {"parked": 3, "restored": 8, "evicted": 1, "prompt_tokens_reused": 22000}
    with patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_strata_json", return_value={"conversation_cache": conversation_cache}) as request_metrics:
      result = server.sample_strata_cache_metrics_once({"strata": {"runtimeName": "strata"}})

    self.assertTrue(result["available"])
    self.assertEqual(result["conversationCache"], conversation_cache)
    request_metrics.assert_called_once_with("/metrics", timeout_sec=3)
    self.assertEqual(server.strata_cache_metrics_snapshot(), result)

  def test_stream_cursor_returns_only_new_deltas_while_running(self):
    key = "job-stream"
    server._JOBS[key] = {"remoteJobId": key, "status": "running"}
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{listener.server_address[1]}/job/{key}/wait?timeoutMs=0&after="
    try:
      for i, text in enumerate(["first", " second"]):
        chunk = {"choices": [{"delta": {"content": text}}]}
        server.publish_job_chunk(key, chunk)
        with urlopen(url + str(i), timeout=2) as response:
          status = json.load(response)
        self.assertEqual(status["status"], "running")
        self.assertEqual(status["chunks"], [chunk])
      self.assertNotIn("chunks", server.job_status(key))
      with self.assertRaises(HTTPError) as error:
        urlopen(url + "-1", timeout=2)
      self.assertEqual(error.exception.code, 400)
    finally:
      listener.shutdown()
      listener.server_close()
      thread.join(timeout=2)
      server._JOB_CHUNKS.pop(key, None)

  def test_forwarded_cursor_relays_live_chunks_without_durable_writes(self):
    key = "forward-stream"
    server._JOBS[key] = {"remoteJobId": key, "status": "running", "forwarded": True,
                         "peerUrl": "http://peer", "peerJobId": "remote"}
    remote = {"status": "running", "chunks": [{"choices": []}]}
    with patch.object(server, "peer_request_json", return_value=remote) as peer, \
         patch.object(server, "persist_durable_job") as persist:
      result = server.wait_job_status(key, 20000, after=3)
    self.assertIn("&after=3", peer.call_args.args[1])
    self.assertEqual(result["chunks"], remote["chunks"])
    persist.assert_not_called()

  def test_job_wait_endpoint_returns_when_status_event_signals_completion(self):
    remote_job_id = "job-long-poll"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id,
      "runtimeName": "test-runtime",
      "profileName": "test-profile",
      "jobSpec": {"kind": "test-job"},
      "status": "queued",
      "submittedAt": "now",
      "submittedEpoch": time.time(),
      "executionHostId": "mriczo"
    }
    server._JOB_STATUS_EVENTS[remote_job_id] = threading.Event()
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{listener.server_address[1]}"

    def finish_job():
      time.sleep(0.05)
      with server._LOCK:
        server._JOBS[remote_job_id]["status"] = "success"
        server._JOBS[remote_job_id]["result"] = {"ok": True}
        server.persist_durable_job(server._JOBS[remote_job_id])

    finisher = threading.Thread(target=finish_job, daemon=True)
    finisher.start()
    try:
      with urlopen(f"{base_url}/job/{remote_job_id}/wait?timeoutMs=1000", timeout=2) as response:
        status = json.loads(response.read().decode("utf-8"))
      self.assertEqual(status["status"], "success")
      self.assertEqual(status["result"], {"ok": True})
      self.assertNotIn(remote_job_id, server._JOB_STATUS_EVENTS)
    finally:
      listener.shutdown()
      listener.server_close()
      thread.join(timeout=2)
      finisher.join(timeout=2)

  def test_retryable_no_route_submit_is_returned_as_http_503(self):
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    request = Request(
      f"http://127.0.0.1:{listener.server_address[1]}/submit",
      data=b'{}',
      headers={"Content-Type": "application/json"},
      method="POST"
    )
    try:
      with patch.object(server, "submit_job", return_value={"accepted": False, "retryable": True, "error": "peer warming"}):
        with self.assertRaises(HTTPError) as error:
          urlopen(request, timeout=2)
      self.assertEqual(error.exception.code, 503)
      self.assertEqual(error.exception.headers.get("Retry-After"), "1")
      self.assertTrue(json.loads(error.exception.read())["retryable"])
    finally:
      listener.shutdown()
      listener.server_close()
      thread.join(timeout=2)


class HousekeeperResidenceAndLatencyGuidelineTests(unittest.TestCase):
  """Preferred-residence routing and the queue-wait latency guideline."""

  def setUp(self):
    self.temp_dir = tempfile.TemporaryDirectory()
    self.secret_path = os.path.join(self.temp_dir.name, "secret.pya")
    self.orig_secret_path = os.environ.get("GPU_HOUSEKEEPER_SECRET_PYA_PATH")
    os.environ["GPU_HOUSEKEEPER_SECRET_PYA_PATH"] = self.secret_path
    self.orig_configured_peers = server.configured_peers
    self.orig_local_route_state = server.local_route_state
    self.orig_peer_route_candidate_quick = server.peer_route_candidate_quick
    self.orig_local_capacity_wait_active = server.local_capacity_wait_active
    self.orig_forward_job_to_peer = server.forward_job_to_peer
    self.orig_persist_durable_job = server.persist_durable_job
    self.orig_host_id = server.state.HOST_ID
    self.orig_max_wait = os.environ.get("GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC")
    server._JOBS.clear()
    server._JOB_REHOME_EVENTS.clear()
    server._JOB_REHOME_TARGETS.clear()
    server._JOB_REHOME_FAILED_TARGETS.clear()
    for key in server._LATENCY_GUIDELINE_STATS:
      server._LATENCY_GUIDELINE_STATS[key] = 0
    server._residence_preferences_cache["key"] = None
    server._residence_preferences_cache["value"] = {}
    server.state.HOST_ID = "mriczo"

  def tearDown(self):
    self.temp_dir.cleanup()
    if self.orig_secret_path is None:
      os.environ.pop("GPU_HOUSEKEEPER_SECRET_PYA_PATH", None)
    else:
      os.environ["GPU_HOUSEKEEPER_SECRET_PYA_PATH"] = self.orig_secret_path
    server.configured_peers = self.orig_configured_peers
    server.local_route_state = self.orig_local_route_state
    server.peer_route_candidate_quick = self.orig_peer_route_candidate_quick
    server.local_capacity_wait_active = self.orig_local_capacity_wait_active
    server.forward_job_to_peer = self.orig_forward_job_to_peer
    server.persist_durable_job = self.orig_persist_durable_job
    server.state.HOST_ID = self.orig_host_id
    if self.orig_max_wait is None:
      os.environ.pop("GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC", None)
    else:
      os.environ["GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC"] = self.orig_max_wait
    server._JOBS.clear()
    server._JOB_REHOME_EVENTS.clear()
    server._JOB_REHOME_FAILED_TARGETS.clear()
    server._JOB_REHOME_TARGETS.clear()
    server._residence_preferences_cache["key"] = None
    server._residence_preferences_cache["value"] = {}

  def _write_residence(self, entries):
    lines = ["su name gpu housekeeper residence be map def"]
    for key, host in entries.items():
      lines.append(f'  su name {key} ob text "{host}" ya')
    lines.append("prah")
    with open(self.secret_path, "w", encoding="utf-8") as handle:
      handle.write("\n".join(lines) + "\n")

  def test_read_residence_preferences_parses_secret_pya_map(self):
    self._write_residence({"session-abc": "swac"})
    self.assertEqual(server.read_residence_preferences(), {"session-abc": "swac"})

  def test_read_residence_preferences_returns_empty_without_config(self):
    self.assertEqual(server.read_residence_preferences(), {})

  def test_preferred_residence_host_matches_session_key(self):
    self._write_residence({"session-abc": "swac"})
    self.assertEqual(server.preferred_residence_host({"sessionAffinityKey": "session-abc"}, {}), "swac")
    self.assertEqual(server.preferred_residence_host({"sessionAffinityKey": "other"}, {}), "")

  def test_select_route_prefers_local_residence_when_immediate(self):
    self._write_residence({"session-abc": "mriczo"})
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True
    }
    payload = {"sessionAffinityKey": "session-abc"}
    job = {"runtimeName": "strata", "profileName": "llama", "jobSpec": {}}
    route = server.select_route(payload, job, {"strata": {}}, "mriczo")
    self.assertEqual(route["selectionPolicy"], "preferred-residence")
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertFalse(route["forwarded"])

  def test_select_route_forwards_to_preferred_peer_residence(self):
    self._write_residence({"session-abc": "swac"})
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": True
    }
    server.peer_route_candidate_quick = lambda host_id, urls, job, *, wait_seconds=None: {
      "hostId": host_id, "url": urls.split("|")[0], "available": True, "immediate": True,
      "deviceId": "gpu-0", "resolvedModel": "llama", "queueDepth": 0, "score": 50
    }
    payload = {"sessionAffinityKey": "session-abc"}
    job = {"runtimeName": "strata", "profileName": "llama", "jobSpec": {}}
    route = server.select_route(payload, job, {"strata": {}}, "mriczo")
    self.assertEqual(route["selectionPolicy"], "preferred-residence")
    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "swac")

  def test_select_route_falls_back_when_residence_unavailable(self):
    self._write_residence({"session-abc": "swac"})
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    server.local_route_state = lambda _job, _registry, _host: {
      "hostId": "mriczo", "available": True, "immediate": False
    }
    server.peer_route_candidate_quick = lambda host_id, urls, job, *, wait_seconds=None: {
      "hostId": host_id, "url": urls.split("|")[0], "available": False, "immediate": False,
      "reason": "peer busy"
    }
    server.local_capacity_wait_active = lambda _host: False
    payload = {"sessionAffinityKey": "session-abc"}
    job = {"runtimeName": "strata", "profileName": "llama", "jobSpec": {}}
    route = server.select_route(payload, job, {"strata": {}}, "mriczo")
    self.assertNotEqual(route["selectionPolicy"], "preferred-residence")
    self.assertEqual(route["selected"]["hostId"], "mriczo")

  def test_latency_guideline_eligibility_requires_strata_queued_over_budget(self):
    now = time.time()
    chat = {"kind": "strata-chat", "payload": {"messages": []}}
    qwen4 = {"remoteJobId": "", "profileName": "qwen4", "jobSpec": chat}
    server._JOBS.update({
      "old-queued": {**qwen4, "remoteJobId": "old-queued", "status": "queued", "runtimeName": "strata", "submittedEpoch": now - 61, "forwarded": False},
      "at-budget": {**qwen4, "remoteJobId": "at-budget", "status": "queued", "runtimeName": "strata", "submittedEpoch": now - 60, "forwarded": False},
      "young-queued": {**qwen4, "remoteJobId": "young-queued", "status": "queued", "runtimeName": "strata", "submittedEpoch": now - 10, "forwarded": False},
      "running-strata": {**qwen4, "remoteJobId": "running-strata", "status": "running", "runtimeName": "strata", "submittedEpoch": now - 120, "forwarded": False},
      "forwarded-job": {**qwen4, "remoteJobId": "forwarded-job", "status": "queued", "runtimeName": "strata", "submittedEpoch": now - 120, "forwarded": True},
      "old-ollama": {"remoteJobId": "old-ollama", "status": "queued", "runtimeName": "ollama",
                     "jobSpec": {"kind": "ollama-chat", "payload": {"messages": []}},
                     "submittedEpoch": now - 120, "forwarded": False},
    })
    server._JOB_REHOME_EVENTS["old-queued"] = threading.Event()
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC": "60"}):
      eligible_ids = {job["remoteJobId"] for job in server.latency_guideline_eligible_jobs(now)}
    self.assertEqual(eligible_ids, {"old-queued"})

  def test_latency_guideline_eligibility_includes_overdue_glimmer_only(self):
    now = time.time()
    server._JOBS.update({
      "old-glimmer": {"remoteJobId": "old-glimmer", "status": "queued", "runtimeName": "glimmer",
                      "jobSpec": {"kind": "glimmer-chat", "payload": {"messages": []}},
                      "submittedEpoch": now - 61, "forwarded": False},
      "young-glimmer": {"remoteJobId": "young-glimmer", "status": "queued", "runtimeName": "glimmer",
                        "jobSpec": {"kind": "glimmer-chat", "payload": {"messages": []}},
                        "submittedEpoch": now - 10, "forwarded": False},
      "old-llm-pool": {"remoteJobId": "old-llm-pool", "status": "queued", "runtimeName": "llm",
                        "jobSpec": {"kind": "llm-chat", "payload": {"messages": []}},
                        "submittedEpoch": now - 120, "forwarded": False},
      "old-forwarded-glimmer": {"remoteJobId": "old-forwarded-glimmer", "status": "queued", "runtimeName": "glimmer", "submittedEpoch": now - 120, "forwarded": True},
    })
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC": "60"}):
      eligible_ids = {job["remoteJobId"] for job in server.latency_guideline_eligible_jobs(now)}
    self.assertEqual(eligible_ids, {"old-glimmer", "old-llm-pool"})

  def test_latency_guideline_eligibility_keys_on_chat_call_and_comfyui_runtime(self):
    # The same originating chat call can land on different runtimes; rehome
    # eligibility is keyed on the call kind. ComfyUI jobs also hand off to an
    # idle peer that advertises the workflow models so ASR autodiscovers hosts
    # instead of queueing behind a busy local GPU.
    now = time.time()
    server._JOBS.update({
      "old-llama-glimmer": {
        "remoteJobId": "old-llama-glimmer", "status": "queued", "runtimeName": "llama.cpp",
        "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"}},
        "submittedEpoch": now - 120, "forwarded": False,
      },
      "old-llama-qwen4": {
        "remoteJobId": "old-llama-qwen4", "status": "queued", "runtimeName": "llama.cpp",
        "profileName": "jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF",
        "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": "jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF"}},
        "submittedEpoch": now - 120, "forwarded": False,
      },
      "old-ollama": {
        "remoteJobId": "old-ollama", "status": "queued", "runtimeName": "ollama",
        "profileName": "qwen3.8:27b",
        "jobSpec": {"kind": "ollama-chat", "payload": {"model": "qwen3.8:27b"}},
        "submittedEpoch": now - 120, "forwarded": False,
      },
      "old-comfyui": {
        "remoteJobId": "old-comfyui", "status": "queued", "runtimeName": "comfyui",
        "profileName": "Z-Image-TSV",
        "jobSpec": {"kind": "comfyui-draw", "payload": {}},
        "submittedEpoch": now - 120, "forwarded": False,
      },
    })
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC": "60"}):
      eligible_ids = {job["remoteJobId"] for job in server.latency_guideline_eligible_jobs(now)}
    self.assertEqual(eligible_ids, {"old-llama-glimmer", "old-llama-qwen4", "old-comfyui"})

  def test_latency_guideline_peer_target_waits_longer_for_glimmer(self):
    observed_waits = []

    def quick(host_id, urls, job, *, wait_seconds=None):
      observed_waits.append(wait_seconds)
      return {"hostId": host_id, "url": urls.split("|")[0], "available": True,
              "immediate": True, "queueDepth": 0, "score": 50, "estimatedLoadSeconds": 0}

    with patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886"}), \
         patch.object(server, "peer_route_candidate_quick", side_effect=quick):
      target = server.latency_guideline_peer_target(
        {"remoteJobId": "j", "runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {}})
    self.assertEqual(target["hostId"], "swac")
    self.assertTrue(observed_waits and all(
      wait is not None and wait > server._PEER_ROUTE_WAIT_SEC for wait in observed_waits))

  def test_select_route_comfyui_autodiscovers_idle_peer_with_probe_budget(self):
    observed_waits = []

    def quick(host_id, urls, job, *, wait_seconds=None):
      observed_waits.append(wait_seconds)
      return {
        "hostId": host_id, "url": urls.split("|")[0], "runtimeName": "comfyui",
        "available": True, "immediate": True, "deviceId": "apple0",
        "queueDepth": 0, "score": 30, "estimatedLoadSeconds": None
      }

    job = {
      "runtimeName": "comfyui", "profileName": "qwen3-asr-timestamps-attn2",
      "jobSpec": {"kind": "comfyui-hear", "prompt": {
        "1": {"class_type": "Qwen3ASRLoader", "inputs": {"repo_id": "Qwen/Qwen3-ASR-1.7B"}}
      }}
    }
    local = {
      "hostId": "mriczo", "runtimeName": "comfyui", "available": True,
      "immediate": False, "reason": "queued until GPU capacity is available"
    }
    with patch.object(server, "configured_peers", return_value={"macstudio": "http://macstudio:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "local_capacity_wait_active", return_value=False), \
         patch.object(server, "peer_route_candidate_quick", side_effect=quick):
      route = server.select_route(
        {"runtimeName": "comfyui", "profileName": "qwen3-asr-timestamps-attn2"},
        job, {"comfyui": {}}, "mriczo"
      )
    self.assertTrue(route["forwarded"])
    self.assertEqual(route["selected"]["hostId"], "macstudio")
    self.assertTrue(observed_waits and observed_waits[0] == server._COMFYUI_PEER_ROUTE_WAIT_SEC)

  def test_select_route_comfyui_defers_while_peer_probe_refreshes(self):
    job = {
      "runtimeName": "comfyui", "profileName": "qwen3-asr-timestamps-attn2",
      "jobSpec": {"kind": "comfyui-hear", "prompt": {
        "1": {"class_type": "Qwen3ASRLoader", "inputs": {"repo_id": "Qwen/Qwen3-ASR-1.7B"}}
      }}
    }
    local = {
      "hostId": "mriczo", "runtimeName": "comfyui", "available": True,
      "immediate": False, "reason": "queued until GPU capacity is available"
    }
    with patch.object(server, "configured_peers", return_value={"macstudio": "http://macstudio:18886"}), \
         patch.object(server, "local_route_state", return_value=local), \
         patch.object(server, "local_capacity_wait_active", return_value=False), \
         patch.object(server, "peer_route_candidate_quick", return_value=None):
      route = server.select_route(
        {"runtimeName": "comfyui", "profileName": "qwen3-asr-timestamps-attn2"},
        job, {"comfyui": {}}, "mriczo"
      )
    self.assertIsNone(route["selected"])
    self.assertTrue(route.get("retryable"))
    self.assertEqual(route["selectionPolicy"], "peer-probe-pending")

  def test_llm_pool_rehome_target_skips_ollama_and_busy_peers(self):
    job = {
      "remoteJobId": "llm-pool-rehome", "status": "queued", "runtimeName": "glimmer",
      "profileName": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
      "poolOrigin": "llm", "llmPoolAlias": "llm", "targetHostId": "mriczo",
      "submittedEpoch": time.time() - 60,
      "jobSpec": {"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "hi"}]}},
    }
    candidates = [
      {"hostId": "swac", "runtimeName": "llama.cpp", "available": False,
       "reason": "context 131,072 too small for estimated prompt + output (~194,535 tokens)"},
      {"hostId": "swac", "runtimeName": "ollama", "modelName": "qwen3.5:9b",
       "available": True, "immediate": True, "queueDepth": 0, "score": 30,
       "estimatedLoadSeconds": None},
      {"hostId": "macstudio", "runtimeName": "llama.cpp",
       "modelName": "ukisai/Swift-Qwen4-35B-A3B-GGUF", "url": "http://macstudio:18886",
       "available": True, "immediate": False, "busy": True,
       "reason": "peer execution slot occupied", "queueDepth": 1, "score": 30,
       "estimatedLoadSeconds": None},
    ]
    seen_payloads = []

    def candidates_for(payload, _job, _registry, _host):
      seen_payloads.append(payload)
      return candidates

    with patch.object(server, "llm_pool_route_candidates", side_effect=candidates_for):
      self.assertEqual(server.latency_guideline_peer_target(job), {})
      candidates[2] = {**candidates[2], "immediate": True, "busy": False,
                        "reason": "peer candidate"}
      target = server.latency_guideline_peer_target(job)
    self.assertEqual(target["hostId"], "macstudio")
    self.assertEqual(target["runtimeName"], "llama.cpp")
    # A self-pin to the receiving host must not hide idle peers.
    self.assertTrue(seen_payloads and all(payload.get("targetHostId") == "" for payload in seen_payloads))

  def test_failed_rehome_cools_down_peer_so_external_overflow_can_fire(self):
    now = time.time()
    remote_job_id = "llm-pool-overflow"
    server._JOBS[remote_job_id] = {
      "remoteJobId": remote_job_id, "status": "queued", "runtimeName": "glimmer",
      "profileName": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
      "poolOrigin": "llm", "llmPoolAlias": "llm", "handleId": "h-overflow",
      "firstSubmittedEpoch": now - 31,
      "jobSpec": {"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "xhigh", "max_tokens": 64}},
    }
    macstudio_candidate = {
      "hostId": "macstudio", "url": "http://macstudio:18886", "runtimeName": "llama.cpp",
      "modelName": "ukisai/Swift-Qwen4-35B-A3B-GGUF", "available": True, "immediate": True,
      "queueDepth": 0, "score": 30, "estimatedLoadSeconds": 0,
    }
    swac_ollama = {
      "hostId": "swac", "url": "http://swac:18886", "runtimeName": "ollama",
      "modelName": "qwen3.5:9b", "available": True, "immediate": True,
      "queueDepth": 0, "score": 30, "estimatedLoadSeconds": None,
    }
    env = {
      "GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC": "30",
      "GPU_HOUSEKEEPER_QUEUE_WAIT_EXTERNAL_OVERFLOW_SEC": "30",
    }
    with patch.dict(os.environ, env), \
         patch.object(server, "llm_pool_route_candidates", return_value=[swac_ollama, macstudio_candidate]), \
         patch.object(server, "forward_job_to_peer", return_value={"accepted": False, "error": "peer rejected"}):
      self.assertEqual(server.latency_guideline_sweep_once(), [remote_job_id])
      event = server._JOB_REHOME_EVENTS[remote_job_id]
      self.assertTrue(event.is_set())
      self.assertEqual(server._JOB_REHOME_TARGETS[remote_job_id]["hostId"], "macstudio")
      # A pending peer rehome wins over external overflow.
      self.assertEqual(server.external_overflow_sweep_once(), [])
      self.assertFalse(server.try_rehome_job(remote_job_id, server._JOBS[remote_job_id]))
      self.assertFalse(event.is_set())
      # The rejecting peer is cooling down: next sweep picks no target, and
      # the overflow sweep flags the job.
      self.assertEqual(server.latency_guideline_sweep_once(), [])
      self.assertEqual(server.external_overflow_sweep_once(), [remote_job_id])
      self.assertTrue(event.is_set())
      self.assertTrue(server._JOBS[remote_job_id].get("externalOverflow"))
      self.assertEqual(set(server._JOB_REHOME_FAILED_TARGETS[remote_job_id]), {"macstudio"})

  def test_external_overflow_queue_wait_defaults_to_two_minutes(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_QUEUE_WAIT_EXTERNAL_OVERFLOW_SEC": ""}):
      self.assertEqual(server.external_overflow_queue_wait_seconds(), 120.0)

  def test_latency_guideline_preflight_rehomes_overdue_glimmer(self):
    job = {
      "remoteJobId": "stale-glimmer", "status": "queued", "runtimeName": "glimmer",
      "profileName": "glimmer", "handleId": "glimmer-handle",
      "submittedEpoch": time.time() - 120,
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}}
    }
    server._JOBS["stale-glimmer"] = job
    target = {"hostId": "swac", "url": "http://swac:18886"}

    def fake_forward(_payload, forwarded_job, _route):
      forwarded_job["forwarded"] = True
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True, "remoteJobId": "peer-glimmer-job"}

    with patch.object(server, "latency_guideline_peer_target", return_value=target), \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"):
      result = server.latency_guideline_preflight_rehome("stale-glimmer", job)

    self.assertTrue(result)
    self.assertTrue(server._JOBS["stale-glimmer"]["forwarded"])
    self.assertEqual(server._LATENCY_GUIDELINE_STATS["rehomed"], 1)

  def test_latency_guideline_eligibility_excludes_external_overflowed(self):
    # Once a job has overflowed to a remote backend (CommandCode/Codex) it
    # runs locally on the non-GPU gate path; rehoming it to a peer would
    # strand it forwarded while the local record waits forever.
    now = time.time()
    server._JOBS.update({
      "old-commandcode": {"remoteJobId": "old-commandcode", "status": "queued",
                          "runtimeName": "commandcode", "profileName": "llm",
                          "poolOrigin": "llm", "llmPoolAlias": "llm",
                          "externalOverflowed": True,
                          "jobSpec": {"kind": "commandcode-chat", "payload": {"messages": []}},
                          "submittedEpoch": now - 3600, "forwarded": False},
      "old-llm-pool": {"remoteJobId": "old-llm-pool", "status": "queued", "runtimeName": "llm",
                        "jobSpec": {"kind": "llm-chat", "payload": {"messages": []}},
                        "submittedEpoch": now - 120, "forwarded": False},
    })
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC": "60"}):
      eligible_ids = {job["remoteJobId"] for job in server.latency_guideline_eligible_jobs(now)}
    self.assertNotIn("old-commandcode", eligible_ids)
    self.assertIn("old-llm-pool", eligible_ids)

  def test_latency_guideline_preflight_skips_external_overflowed(self):
    job = {
      "remoteJobId": "overflowed-commandcode", "status": "queued",
      "runtimeName": "commandcode", "profileName": "llm",
      "poolOrigin": "llm", "externalOverflowed": True,
      "submittedEpoch": time.time() - 3600,
      "jobSpec": {"kind": "commandcode-chat", "payload": {"messages": []}},
    }
    server._JOBS["overflowed-commandcode"] = job
    with patch.object(server, "latency_guideline_peer_target",
                      side_effect=AssertionError("peer target must not be consulted")), \
         patch.object(server, "forward_job_to_peer",
                      side_effect=AssertionError("overflowed job must not be forwarded")):
      result = server.latency_guideline_preflight_rehome("overflowed-commandcode", job)
    self.assertFalse(result)
    self.assertFalse(server._JOBS["overflowed-commandcode"].get("forwarded", False))

  def test_job_queue_wait_seconds_uses_first_arrival_not_local_receipt(self):
    now = time.time()
    job = {
      "submittedAt": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
      "submittedEpoch": now,
      "firstSubmittedAt": datetime.fromtimestamp(now - 120, timezone.utc).isoformat().replace("+00:00", "Z"),
      "firstSubmittedEpoch": now - 120,
    }
    self.assertAlmostEqual(server.job_queue_wait_seconds(job, now), 120.0, places=3)
    # Without a first-arrival stamp, local receipt time is the fallback.
    self.assertAlmostEqual(server.job_queue_wait_seconds({"submittedEpoch": now - 30}, now), 30.0, places=3)

  def test_forward_job_to_peer_carries_first_submitted_time(self):
    captured = {}

    def fake_submit(_url, payload, **_kwargs):
      captured.update(payload)
      return {"accepted": True, "remoteJobId": "peer-job"}

    job = {
      "remoteJobId": "job-orig", "handleId": "openai-abc", "runtimeName": "glimmer",
      "profileName": "glimmer", "priority": 100,
      "submittedAt": "2026-12-24T20:00:00Z", "submittedEpoch": 1798147200.0,
      "firstSubmittedAt": "2026-12-24T19:58:00Z", "firstSubmittedEpoch": 1798147080.0,
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}},
    }
    route = {"selected": {"hostId": "swac", "url": "http://swac:18886", "runtimeName": "glimmer",
                          "resolvedModel": "glimmer", "deviceId": "gpu0"}, "candidates": []}
    with patch.object(server, "peer_submit_request_json", side_effect=fake_submit), \
         patch.object(server, "peer_forward_submit_timeout_ms", return_value=10), \
         patch.object(server, "peer_forward_submit_retry_seconds", return_value=0):
      result = server.forward_job_to_peer({"routing": {"originHostId": "macstudio"}}, job, route)
    self.assertTrue(result.get("accepted"), result)
    self.assertEqual(captured.get("firstSubmittedAt"), "2026-12-24T19:58:00Z")
    self.assertEqual(captured.get("firstSubmittedEpoch"), 1798147080.0)

  def test_submit_job_preserves_first_submitted_time_only_on_forward(self):
    now = time.time()
    with patch.object(server, "select_route", return_value={"selected": {"hostId": "mriczo"}, "forwarded": False}), \
         patch.object(server, "start_registered_job", return_value=False):
      forwarded = server.submit_job({
        "handleId": "fwd-1", "runtimeName": "glimmer", "profileName": "glimmer",
        "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}},
        "routing": {"forwardDepth": 1, "originHostId": "macstudio"},
        "firstSubmittedAt": "2026-12-24T19:58:00Z", "firstSubmittedEpoch": now - 300,
      }, {"glimmer": {}}, "mriczo")
      fresh = server.submit_job({
        "handleId": "fresh-1", "runtimeName": "glimmer", "profileName": "glimmer",
        "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}},
        "firstSubmittedAt": "2026-12-24T19:58:00Z", "firstSubmittedEpoch": now - 300,
      }, {"glimmer": {}}, "mriczo")
    self.assertTrue(forwarded.get("accepted"), forwarded)
    self.assertTrue(fresh.get("accepted"), fresh)
    forwarded_job = server._JOBS[forwarded["remoteJobId"]]
    self.assertEqual(forwarded_job.get("firstSubmittedAt"), "2026-12-24T19:58:00Z")
    self.assertAlmostEqual(forwarded_job.get("firstSubmittedEpoch") or 0, now - 300, places=0)
    fresh_job = server._JOBS[fresh["remoteJobId"]]
    self.assertEqual(fresh_job.get("firstSubmittedAt"), fresh_job.get("submittedAt"))
    self.assertAlmostEqual(fresh_job.get("firstSubmittedEpoch") or 0, fresh_job.get("submittedEpoch") or 0, places=0)

  def test_rehome_allowed_allows_self_pin_rejects_remote_pin(self):
    # The chat handler self-pins targetHostId to the receiving host; that is
    # default placement, not an explicit remote request, so the latency
    # guideline may still rehome it. A pin to another host stays hard.
    self.assertTrue(server.rehome_allowed({"targetHostId": "mriczo"}, "macstudio"))
    self.assertTrue(server.rehome_allowed({}, "macstudio"))
    self.assertFalse(server.rehome_allowed({"targetHostId": "swac"}, "macstudio"))

  def test_rehome_allowed_returns_to_visited_host(self):
    # A job forwarded mriczo -> macstudio must be able to rehome back to
    # mriczo when macstudio jams: the visited-host guard stranded every
    # forwarded Glimmer job on macstudio (the only other Glimmer host).
    # Rehoming is unlimited; the peer probe, not a visit history, decides
    # whether the move is worthwhile.
    job = {"routing": {"originHostId": "mriczo", "forwardDepth": 1, "visitedHosts": ["mriczo"]}}
    self.assertTrue(server.rehome_allowed(job, "mriczo"))
    job["routing"]["forwardDepth"] = 2
    self.assertTrue(server.rehome_allowed(job, "mriczo"))

  def test_context_capacity_allows_estimator_grace_but_blocks_real_oversize(self):
    # Boundary noise: 205 over a 524288 context (the reported regression)
    # is within estimator grace and must not block.
    self.assertIsNone(server.context_capacity_block(524493, 524288))
    self.assertIsNone(server.context_capacity_block(524288, 524288))
    # A genuinely oversized prompt still blocks hard, even with grace.
    self.assertIn("too small", server.context_capacity_block(700000, 524288))
    self.assertIn("too small", server.context_capacity_block(100000, 32768))
    # Zero estimate never blocks. Unknown runtime capacity is not unlimited:
    # a large prompt must not be admitted to a misconfigured runtime, while
    # small prompts stay eligible.
    self.assertIsNone(server.context_capacity_block(0, 524288))
    self.assertIsNone(server.context_capacity_block(8000, 0))
    self.assertIn("context length is unknown", server.context_capacity_block(524493, 0))

  def test_wait_for_startup_ready_returns_true_when_ready(self):
    server.set_startup_status("ready", restored_jobs=0)
    self.assertTrue(server.wait_for_startup_ready(timeout_seconds=1))

  def test_wait_for_startup_ready_times_out_when_not_ready(self):
    with patch.object(server, "startup_status", return_value={"ready": False, "state": "restoring"}):
      self.assertFalse(server.wait_for_startup_ready(timeout_seconds=0.05))

  def test_startup_status_reports_phase_until_ready(self):
    server.set_startup_status("restoring", phase="warming metrics cache", restored_jobs=3)
    status = server.startup_status()
    self.assertEqual(status["state"], "restoring")
    self.assertFalse(status["ready"])
    self.assertEqual(status["phase"], "warming metrics cache")
    self.assertEqual(status["restoredJobs"], 3)
    server.set_startup_status("ready", restored_jobs=3)
    self.assertTrue(server.startup_status()["ready"])
    self.assertEqual(server.startup_status()["phase"], "")

  def test_rewritten_llm_pool_job_keeps_llm_family(self):
    # After llm_pool_job_for_runtime rewrites runtimeName/profileName to
    # the concrete destination, the job must still read as an llm-pool
    # job: rehome/overflow key on the origin, not the destination.
    job = {
      "runtimeName": "glimmer",
      "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "llmPoolAlias": "llm",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"}},
    }
    self.assertTrue(server.is_logical_llm_pool_job(job))
    self.assertEqual(server.job_pool_family(job), "llm")
    self.assertTrue(server.job_is_pool_chat_call(job))

  def test_pool_origin_survives_external_rewrite(self):
    # Even if profile/model markers are replaced by an external runtime,
    # poolOrigin keeps the job in its original pool.
    glimmer_overflow = {
      "runtimeName": "commandcode", "profileName": "commandcode",
      "poolOrigin": "glimmer",
      "jobSpec": {"kind": "commandcode-chat", "payload": {"messages": []}},
    }
    self.assertEqual(server.job_pool_family(glimmer_overflow), "glimmer")
    llm_on_glimmer = {
      "runtimeName": "glimmer", "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "poolOrigin": "llm", "llmPoolAlias": "llm",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"}},
    }
    self.assertEqual(server.job_pool_family(llm_on_glimmer), "llm")
    self.assertTrue(server.is_logical_llm_pool_job(llm_on_glimmer))
    # overflow target follows origin, not destination runtime or profile
    self.assertEqual(server.external_overflow_backend_for_job(glimmer_overflow), "commandcode")

  def test_forward_job_to_peer_carries_llm_pool_alias(self):
    captured = {}

    def fake_submit(_url, payload, **_kwargs):
      captured.update(payload)
      return {"accepted": True, "remoteJobId": "peer-job"}

    job = {
      "remoteJobId": "job-orig", "handleId": "dsh-gpu-abc", "runtimeName": "llm",
      "profileName": "llm", "priority": 100,
      "submittedAt": "2026-12-24T20:00:00Z", "submittedEpoch": 1798147200.0,
      "jobSpec": {"kind": "llm-chat", "payload": {"model": "llm", "messages": []}},
    }
    route = {"selected": {"hostId": "mriczo", "url": "http://mriczo:18886", "runtimeName": "glimmer",
                          "resolvedModel": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K", "deviceId": "gpu0"}, "candidates": []}
    with patch.object(server, "peer_submit_request_json", side_effect=fake_submit), \
         patch.object(server, "peer_forward_submit_timeout_ms", return_value=10), \
         patch.object(server, "peer_forward_submit_retry_seconds", return_value=0):
      result = server.forward_job_to_peer({"routing": {"originHostId": "macstudio"}}, job, route)
    self.assertTrue(result.get("accepted"), result)
    self.assertEqual(captured.get("llmPoolAlias"), "llm")
    self.assertEqual(captured.get("poolOrigin"), "llm")
    self.assertEqual(captured.get("runtimeName"), "glimmer")

  def test_submit_job_accepts_rehome_return_to_visited_host(self):
    # A latency-guideline rehome returns a job to a host already in
    # visitedHosts; the peer must accept it (the cycle guard exempts
    # rehome forwards). The same payload without the rehome marker is
    # still rejected as a cycle.
    payload = {
      "handleId": "rehome-return", "runtimeName": "glimmer", "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer"}},
      "routing": {"originHostId": "mriczo", "forwardDepth": 2, "visitedHosts": ["mriczo", "macstudio"]},
    }
    with patch.object(server, "select_route", return_value={"selected": {"hostId": "mriczo"}, "forwarded": False}), \
         patch.object(server, "start_registered_job", return_value=False):
      rejected = server.submit_job(dict(payload), {"glimmer": {}}, "mriczo")
      accepted = server.submit_job(
        {**payload, "routing": {**payload["routing"], "rehome": True}}, {"glimmer": {}}, "mriczo"
      )
    self.assertFalse(rejected.get("accepted"), rejected)
    self.assertIn("cycle", rejected.get("error") or "")
    self.assertTrue(accepted.get("accepted"), accepted)

  def test_latency_guideline_eligible_at_30_seconds_default(self):
    # The local-host budget is 30s from first arrival: at 31s a queued
    # pool job is eligible, at 29s it is not (no env override).
    now = time.time()
    server._JOBS.update({
      "thirty-one": {"remoteJobId": "thirty-one", "status": "queued", "runtimeName": "glimmer",
                     "jobSpec": {"kind": "glimmer-chat", "payload": {"messages": []}},
                     "firstSubmittedEpoch": now - 31, "forwarded": False},
      "twenty-nine": {"remoteJobId": "twenty-nine", "status": "queued", "runtimeName": "glimmer",
                      "jobSpec": {"kind": "glimmer-chat", "payload": {"messages": []}},
                      "firstSubmittedEpoch": now - 29, "forwarded": False},
    })
    eligible_ids = {job["remoteJobId"] for job in server.latency_guideline_eligible_jobs(now)}
    self.assertIn("thirty-one", eligible_ids)
    self.assertNotIn("twenty-nine", eligible_ids)

  def test_codex_overflow_peer_target_reaches_visited_peer(self):
    # The Codex peer (mriczo) must be reachable for external overflow even
    # when the job was forwarded from it: the visited guard previously made
    # overflow report "no Codex-capable peer" for every forwarded job.
    job = {"routing": {"visitedHosts": ["mriczo"]}}
    with patch.object(server.state, "HOST_ID", "macstudio"), \
         patch.object(server, "configured_peers", return_value={"mriczo": "http://mriczo:18886"}), \
         patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "peer_request_json", return_value={"codexOverflow": True}):
      target = server.codex_overflow_peer_target(job)
    self.assertEqual(target.get("hostId"), "mriczo")
    self.assertEqual(target.get("deviceId"), "codex-overflow")

  def test_latency_guideline_preflight_rehomes_self_pinned_llama_cpp_glimmer(self):
    # The stuck-job shape: a /v1/chat/completions Glimmer call landed on
    # macstudio's llama.cpp runtime and self-pinned to macstudio.
    previous_host_id = server.state.HOST_ID
    server.state.HOST_ID = "macstudio"
    try:
      job = {
        "remoteJobId": "stale-llama-glimmer", "status": "queued", "runtimeName": "llama.cpp",
        "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "targetHostId": "macstudio", "handleId": "openai-abc123",
        "submittedEpoch": time.time() - 120,
        "jobSpec": {"kind": "llama.cpp-chat", "payload": {
          "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
          "messages": [{"role": "user", "content": "hello"}]}},
      }
      server._JOBS["stale-llama-glimmer"] = job
      target = {"hostId": "mriczo", "url": "http://mriczo:18886", "runtimeName": "glimmer",
                "resolvedModel": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"}

      def fake_forward(_payload, forwarded_job, _route):
        forwarded_job["forwarded"] = True
        server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
        return {"accepted": True, "remoteJobId": "peer-glimmer-job"}

      with patch.object(server, "latency_guideline_peer_target", return_value=target), \
           patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
           patch.object(server, "persist_durable_job"):
        result = server.latency_guideline_preflight_rehome("stale-llama-glimmer", job)

      self.assertTrue(result)
      self.assertTrue(server._JOBS["stale-llama-glimmer"]["forwarded"])
    finally:
      server.state.HOST_ID = previous_host_id

  def test_forward_job_to_peer_rewrites_llama_cpp_glimmer_for_glimmer_runtime(self):
    captured = {}

    def fake_submit(_url, payload, **_kwargs):
      captured.update(payload)
      return {"accepted": True, "remoteJobId": "peer-glimmer-job"}

    job = {
      "remoteJobId": "stale-llama-glimmer", "handleId": "openai-abc123",
      "runtimeName": "llama.cpp",
      "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "priority": 100, "deviceId": "apple0",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "messages": [{"role": "user", "content": "hello"}]},
        "resourceRequest": {"vramRequiredMb": 38912, "deviceId": "apple0"}},
    }
    route = {"selected": {
      "hostId": "mriczo", "url": "http://mriczo:18886", "runtimeName": "glimmer",
      "resolvedModel": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "deviceId": "gpu0",
    }, "candidates": []}
    with patch.object(server, "peer_submit_request_json", side_effect=fake_submit), \
         patch.object(server, "peer_forward_submit_timeout_ms", return_value=10), \
         patch.object(server, "peer_forward_submit_retry_seconds", return_value=0):
      result = server.forward_job_to_peer({"routing": {"originHostId": "macstudio"}}, job, route)
    self.assertTrue(result.get("accepted"), result)
    self.assertEqual(captured["runtimeName"], "glimmer")
    self.assertEqual(captured["profileName"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")
    self.assertEqual(captured["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(captured["deviceId"], "gpu0")
    self.assertNotIn("resourceRequest", captured["jobSpec"])

  def test_latency_guideline_peer_target_prefers_immediate_peer(self):
    server.configured_peers = lambda: {"swac": "http://swac:18886", "macstudio": "http://macstudio:18886"}

    def quick(host_id, urls, job, *, wait_seconds=None):
      immediate = host_id == "swac"
      return {
        "hostId": host_id, "url": urls.split("|")[0], "available": True, "immediate": immediate,
        "queueDepth": 0 if immediate else 3, "score": 50, "estimatedLoadSeconds": 0
      }

    server.peer_route_candidate_quick = quick
    job = {"remoteJobId": "j", "runtimeName": "strata", "profileName": "llama", "jobSpec": {}}
    target = server.latency_guideline_peer_target(job)
    self.assertEqual(target["hostId"], "swac")

  def test_qwen4_latency_rehome_target_uses_host_priority(self):
    priorities = {"mriczo": 300, "macstudio": 50}
    server.configured_peers = lambda: {
      "macstudio": "http://macstudio:18886", "mriczo": "http://mriczo:18886"
    }
    job = {
      "runtimeName": "strata", "profileName": "qwen4-swac-variant",
      "modelRoutingName": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-swac-variant"}}
    }

    def candidate(host_id, url, _job):
      return {
        "hostId": host_id, "url": url, "available": True, "immediate": True,
        "queueDepth": 0, "score": 50, "routePriority": priorities[host_id]
      }

    with patch.object(server, "peer_route_candidate_quick", side_effect=candidate):
      target = server.latency_guideline_peer_target(job)

    self.assertEqual(target["hostId"], "mriczo")

  def test_latency_guideline_peer_target_can_wait_for_preflight_probe(self):
    server.configured_peers = lambda: {"mriczo": "http://mriczo:18886"}
    target = {"hostId": "mriczo", "url": "http://mriczo:18886", "available": True, "immediate": True}
    job = {"remoteJobId": "stale", "runtimeName": "strata", "profileName": "qwen4"}
    with patch.object(server, "peer_route_candidate_with_fallback", return_value=target) as blocking_probe, \
         patch.object(server, "peer_route_candidate_quick") as quick_probe:
      result = server.latency_guideline_peer_target(job, wait_for_probe=True)

    self.assertEqual(result, target)
    blocking_probe.assert_called_once_with("mriczo", "http://mriczo:18886", job)
    quick_probe.assert_not_called()

  def test_latency_guideline_request_reuses_clear_worker_event(self):
    job = {
      "remoteJobId": "retry-me", "status": "queued", "runtimeName": "strata",
      "profileName": "qwen4", "submittedEpoch": time.time() - 120
    }
    server._JOBS["retry-me"] = job
    event = threading.Event()
    server._JOB_REHOME_EVENTS["retry-me"] = event
    target = {"hostId": "mriczo", "url": "http://mriczo:18886"}
    with patch.object(server, "latency_guideline_peer_target", return_value=target) as peer_target:
      self.assertTrue(server.request_latency_guideline_rehome(job))
      self.assertTrue(event.is_set())
      self.assertFalse(server.request_latency_guideline_rehome(job))
      event.clear()
      self.assertTrue(server.request_latency_guideline_rehome(job))

    self.assertEqual(peer_target.call_count, 2)
    self.assertEqual(server._LATENCY_GUIDELINE_STATS["requested"], 2)
    self.assertTrue(event.is_set())

  def test_latency_guideline_preflight_rehomes_overdue_job_before_local_execution(self):
    job = {
      "remoteJobId": "startup-stale", "status": "queued", "runtimeName": "strata",
      "profileName": "qwen4-swac-variant", "modelRoutingName": "qwen4",
      "handleId": "startup-handle", "submittedEpoch": time.time() - 120,
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-swac-variant"}}
    }
    server._JOBS["startup-stale"] = job
    event = threading.Event()
    server._JOB_REHOME_EVENTS["startup-stale"] = event
    target = {
      "hostId": "mriczo", "url": "http://mriczo:18886",
      "resolvedModel": "qwen4-mriczo-variant"
    }

    def fake_forward(_payload, forwarded_job, _route):
      forwarded_job["status"] = "running"
      forwarded_job["forwarded"] = True
      forwarded_job["peerJobId"] = "peer-startup-job"
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True, "remoteJobId": "peer-startup-job"}

    with patch.object(server, "latency_guideline_peer_target", return_value=target) as peer_target, \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"):
      result = server.latency_guideline_preflight_rehome("startup-stale", job)

    self.assertTrue(result)
    peer_target.assert_called_once_with(job, wait_for_probe=True)
    self.assertTrue(server._JOBS["startup-stale"]["forwarded"])
    self.assertEqual(server._LATENCY_GUIDELINE_STATS["rehomed"], 1)

  def test_latency_guideline_preflight_rehomes_overdue_comfyui_job(self):
    job = {
      "remoteJobId": "comfyui-stale", "status": "queued", "runtimeName": "comfyui",
      "profileName": "qwen3-asr-timestamps-attn2", "handleId": "comfyui-handle",
      "submittedEpoch": time.time() - 120,
      "jobSpec": {"kind": "comfyui-hear", "prompt": {
        "1": {"class_type": "Qwen3ASRLoader", "inputs": {"repo_id": "Qwen/Qwen3-ASR-1.7B"}}
      }}
    }
    server._JOBS["comfyui-stale"] = job
    event = threading.Event()
    server._JOB_REHOME_EVENTS["comfyui-stale"] = event
    target = {
      "hostId": "macstudio", "url": "http://macstudio:18886",
      "runtimeName": "comfyui", "available": True, "immediate": True
    }

    def fake_forward(_payload, forwarded_job, _route):
      forwarded_job["status"] = "running"
      forwarded_job["forwarded"] = True
      forwarded_job["peerJobId"] = "peer-comfyui-job"
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True, "remoteJobId": "peer-comfyui-job"}

    with patch.object(server, "latency_guideline_peer_target", return_value=target) as peer_target, \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"):
      result = server.latency_guideline_preflight_rehome("comfyui-stale", job)

    self.assertTrue(result)
    peer_target.assert_called_once_with(job, wait_for_probe=True)
    self.assertTrue(server._JOBS["comfyui-stale"]["forwarded"])
    self.assertEqual(server._JOBS["comfyui-stale"]["peerJobId"], "peer-comfyui-job")

  def test_execute_registered_job_runs_preflight_before_local_gate(self):
    remote_job_id = "preflight-before-gate"
    job = {
      "remoteJobId": remote_job_id, "status": "queued", "runtimeName": "strata",
      "profileName": "qwen4", "jobSpec": {}
    }
    server._JOBS[remote_job_id] = job
    with patch.object(server, "wait_for_dispatch_resume"), \
         patch.object(server, "latency_guideline_preflight_rehome", return_value=True) as preflight, \
         patch.object(server, "execution_gate_for") as gate_for:
      server.execute_registered_job(remote_job_id, {"strata": {}})

    preflight.assert_called_once_with(remote_job_id, job)
    gate_for.return_value.acquire.assert_not_called()

  def test_submit_preserves_pin_and_rejects_return_before_handle_replay(self):
    payload = {"handleId": "pinned", "runtimeName": "strata", "profileName": "qwen4-swac",
               "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-swac",
                           "messages": [{"role": "user", "content": "test"}]}}}
    with patch.object(server, "select_route", return_value={"selected": {"hostId": "swac"}, "forwarded": True}), \
         patch.object(server, "forward_job_to_peer", return_value={"accepted": False}) as forward:
      server.submit_job(payload, {"strata": {}}, "mriczo")
      outgoing, job, _ = forward.call_args.args
      self.assertEqual(outgoing["targetHostId"], "swac")
      self.assertEqual(job["targetHostId"], "swac")
      server._JOBS["existing"] = job
      returned = server.submit_job({**payload, "routing": {"visitedHosts": ["mriczo"]}}, {"strata": {}}, "mriczo")
      self.assertFalse(returned["accepted"])
      self.assertIn("cycle", returned["error"])

  def test_rehome_allows_visited_hosts_blocks_only_hard_pins(self):
    server.configured_peers = lambda: {"swac": "http://swac"}
    with patch.object(server, "peer_route_candidate_quick", return_value={"available": True, "immediate": True, "hostId": "swac"}) as probe:
      # Visited hosts and forward depth do not block rehome: the peer
      # probe decides whether a peer is strictly better, and a job may
      # rehome as often as needed. Only a pin to another host stays hard.
      for job in ({"routing": {"visitedHosts": ["SWAC"]}},
                  {"routing": {"forwardDepth": server.MAX_ROUTE_FORWARD_DEPTH}}):
        self.assertEqual(server.latency_guideline_peer_target(job)["hostId"], "swac")
      probe.call_count = 0
      self.assertEqual(server.latency_guideline_peer_target({"targetHostId": "swac"}), {})
      probe.assert_not_called()
      # A self-pin (targetHostId == HOST_ID, the chat handler's default
      # placement) does not block rehome to a peer.
      self.assertEqual(
        server.latency_guideline_peer_target({"targetHostId": "mriczo"})["hostId"], "swac"
      )

  def test_peer_status_and_wait_stop_at_forward_limit(self):
    key = "job-loop"
    server._JOBS[key] = {"remoteJobId": key, "status": "running", "forwarded": True}
    listener = server.create_housekeeper_server("127.0.0.1", 0)
    thread = threading.Thread(target=listener.serve_forever, daemon=True)
    thread.start()
    try:
      with patch.object(server, "refresh_forwarded_job", return_value=None) as refresh:
        for suffix in ("", "/wait?timeoutMs=1&after=0"):
          request = server.Request(f"http://127.0.0.1:{listener.server_address[1]}/job/{key}{suffix}",
                                   headers={"X-Pyash-Job-Hops": str(server.MAX_ROUTE_FORWARD_DEPTH)})
          with urlopen(request, timeout=2) as response:
            self.assertEqual(json.load(response)["status"], "running")
        refresh.assert_not_called()
      with patch.object(server, "_JOB_CONTEXT", threading.local()):
        server._JOB_CONTEXT.peer_hops = server.MAX_ROUTE_FORWARD_DEPTH
        for path in ("/cancel", "/prioritize"):
          result = server.peer_request_json(f"http://127.0.0.1:{listener.server_address[1]}", path, {"remoteJobId": key})
          self.assertIn("depth exceeded", result["error"])
    finally:
      listener.shutdown()
      listener.server_close()
      thread.join(timeout=2)

  def test_try_rehome_job_forwards_queued_job(self):
    server._JOBS["rehome-me"] = {
      "remoteJobId": "rehome-me", "status": "queued", "runtimeName": "strata",
      "profileName": "llama", "jobSpec": {}, "handleId": "h1", "submittedEpoch": time.time() - 120
    }
    event = threading.Event()
    server._JOB_REHOME_EVENTS["rehome-me"] = event
    server._JOB_REHOME_TARGETS["rehome-me"] = {
      "hostId": "swac", "url": "http://swac:18886", "deviceId": "gpu-0", "resolvedModel": "llama"
    }
    event.set()
    server.persist_durable_job = lambda _job: None
    captured = {}

    def fake_forward(payload, job, route):
      captured["route"] = route
      job["status"] = "running"
      job["forwarded"] = True
      job["peerJobId"] = "peer-1"
      server._JOBS[job["remoteJobId"]] = job
      return {"accepted": True, "remoteJobId": "peer-1"}

    server.forward_job_to_peer = fake_forward
    ok = server.try_rehome_job("rehome-me", server._JOBS["rehome-me"])
    self.assertTrue(ok)
    self.assertTrue(server._JOBS["rehome-me"]["forwarded"])
    self.assertEqual(captured["route"]["selectionPolicy"], "latency-guideline-rehome")
    self.assertEqual(server._LATENCY_GUIDELINE_STATS["rehomed"], 1)

  def test_try_rehome_job_failure_keeps_job_queued_and_clears_event(self):
    server._JOBS["rehome-fail"] = {
      "remoteJobId": "rehome-fail", "status": "queued", "runtimeName": "strata",
      "profileName": "llama", "jobSpec": {}, "handleId": "h2", "submittedEpoch": time.time() - 120
    }
    event = threading.Event()
    server._JOB_REHOME_EVENTS["rehome-fail"] = event
    server._JOB_REHOME_TARGETS["rehome-fail"] = {"hostId": "swac", "url": "http://swac:18886"}
    event.set()
    server.forward_job_to_peer = lambda payload, job, route: {"accepted": False, "error": "peer rejected"}
    ok = server.try_rehome_job("rehome-fail", server._JOBS["rehome-fail"])
    self.assertFalse(ok)
    self.assertFalse(event.is_set())
    self.assertEqual(server._JOBS["rehome-fail"]["status"], "queued")
    self.assertEqual(server._LATENCY_GUIDELINE_STATS["failed"], 1)


class HousekeeperQwen4HostAliasTests(unittest.TestCase):
  """`qwen4-<host>` names let a caller pin Qwen4 to one enrolled host."""

  def setUp(self):
    self.orig_host_id = server.state.HOST_ID
    server.state.HOST_ID = "mriczo"

  def tearDown(self):
    server.state.HOST_ID = self.orig_host_id

  def test_enrolled_host_names_are_exact_strata_models(self):
    self.assertEqual(
      server.host_strata_model_aliases("qwen4", [
        {"hostId": "mriczo", "model": "qwen4-35b-a3b-ud-iq4-xs"},
        {"hostId": "swac", "model": "qwen4-35b-a3b-compact"},
        {"hostId": "macstudio", "model": "qwen4-35b-a3b-ud-iq4_xs"}
      ]),
      {
        "qwen4-mriczo": "qwen4-35b-a3b-ud-iq4-xs",
        "qwen4-swac": "qwen4-35b-a3b-compact",
        "qwen4-macstudio": "qwen4-35b-a3b-ud-iq4_xs"
      }
    )

  def test_only_qwen4_hosts_contribute_names(self):
    self.assertEqual(
      server.host_strata_model_aliases("qwen4", [
        {"hostId": "mriczo", "model": "llama3:8b"},
        {"hostId": "", "model": "qwen4-35b-a3b-compact"}
      ]),
      {}
    )

  def test_pinned_alias_resolves_to_the_executing_hosts_exact_model(self):
    entry = {"runtimeName": "strata", "modelAliases": {"qwen4": "qwen4-35b-a3b-compact"}}
    status = {"model": "qwen4-35b-a3b-compact"}
    # A pin forwarded to this host resolves to this host's own variant.
    for profile in ("qwen4-swac", "qwen4-mriczo", "qwen4-macstudio"):
      self.assertEqual(
        server.resolve_strata_model(profile, profile, entry, status),
        ("qwen4-35b-a3b-compact", "")
      )
    self.assertEqual(
      server.resolve_strata_model("qwen4-35b-a3b-compact", "qwen4-35b-a3b-compact", entry, status),
      ("qwen4-35b-a3b-compact", "")
    )

  def test_snapshot_reports_pins_from_observed_peer_models(self):
    self.orig_peers = server.configured_peers
    self.orig_registry = getattr(server.state, "RUNTIME_REGISTRY", None)
    server.configured_peers = lambda: {"swac": "http://swac:18886", "macstudio": "http://mac:18886"}
    server.state.RUNTIME_REGISTRY = {
      "strata": {"modelAliases": {"qwen4": "qwen4-35b-a3b-ud-iq4-xs"}}
    }
    server._PEER_QWEN4_MODELS.clear()
    server.record_peer_qwen4_model("swac", "qwen4-35b-a3b-compact")
    try:
      self.assertEqual(server.qwen4_host_alias_report(), {
        "qwen4-mriczo": "qwen4-35b-a3b-ud-iq4-xs",
        "qwen4-swac": "qwen4-35b-a3b-compact"
      })
    finally:
      server.configured_peers = self.orig_peers
      server.state.RUNTIME_REGISTRY = self.orig_registry
      server._PEER_QWEN4_MODELS.clear()

  def test_pin_to_unenrolled_host_is_refused_not_rerouted(self):
    self.orig_peers = server.configured_peers
    server.configured_peers = lambda: {"swac": "http://swac:18886"}
    job = {
      "runtimeName": "strata", "profileName": "qwen4-macstudio",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-macstudio"}}
    }
    try:
      with patch.object(server, "local_route_state", return_value={"hostId": "mriczo", "available": True}):
        route = server.select_route({}, job, {}, "mriczo")
    finally:
      server.configured_peers = self.orig_peers
    self.assertIsNone(route["selected"])
    self.assertIn("not an enrolled host", route["reason"])

  def test_other_host_alias_sends_job_to_that_host(self):
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4-swac",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-swac"}}
    }
    self.assertEqual(server.host_strata_model_target(job), "swac")
    self.assertIsNone(server.host_strata_model_target({
      "runtimeName": "strata", "profileName": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4"}}
    }))
    # An exact provider ID keeps byte-exact matching instead of host pinning.
    self.assertIsNone(server.host_strata_model_target({
      "runtimeName": "strata", "profileName": "mriczo",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-35b-a3b-compact"}}
    }))
    self.assertIsNone(server.host_strata_model_target({
      "runtimeName": "ollama", "profileName": "qwen4-swac",
      "jobSpec": {"kind": "ollama-chat", "payload": {"model": "qwen4-swac"}}
    }))


class HousekeeperVisionRoutingTests(unittest.TestCase):
  def image_job(self):
    return {
      "runtimeName": "strata", "profileName": "qwen4", "modelAlias": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4", "messages": [
        {"role": "user", "content": [
          {"type": "text", "text": "What is in this image?"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}
      ]}}
    }

  def test_image_job_requires_explicit_strata_vision_capability(self):
    job = self.image_job()
    self.assertTrue(server.strata_job_requires_vision(job))
    self.assertFalse(server.strata_job_requires_vision({
      "runtimeName": "strata", "jobSpec": {"kind": "strata-chat", "payload": {
        "messages": [{"role": "user", "content": "What is in this image?"}]
      }}
    }))
    self.assertFalse(server.strata_job_requires_vision({**job, "runtimeName": "ollama"}))

  def test_text_and_image_routes_do_not_share_peer_probes(self):
    job = self.image_job()
    image_key = server.peer_route_cache_signature(job)
    payload = job["jobSpec"]["payload"]
    payload["messages"][0]["content"].pop()
    payload["tools"] = [{"parameters": {"properties": {"image": {"type": "string"}}}}]
    self.assertFalse(server.strata_job_requires_vision(job))
    self.assertNotEqual(image_key, server.peer_route_cache_signature(job))

  def test_runtime_status_projects_only_enabled_and_available_vision(self):
    entry = {"runtimeName": "strata", "dischargeKind": "strata"}
    for vision, expected in [
      ({"enabled": True, "available": True}, True),
      ({"enabled": False, "available": True}, False),
      ({"enabled": True, "available": False}, False),
      ({"enabled": True}, None)
    ]:
      with patch.object(server, "request_strata_status", return_value={
        "service": "strata", "loaded": True, "model": "qwen4", "vision": vision
      }):
        status = server.parse_runtime_status(entry)
      self.assertEqual(status["visionAvailable"], expected)

  def test_local_strata_route_fails_closed_when_vision_is_unavailable_or_unknown(self):
    job = self.image_job()
    registry = {"strata": {"runtimeName": "strata", "dischargeKind": "strata"}}
    for vision, reason in [(False, "does not advertise image support"), (None, "does not advertise image support")]:
      status = {"status": "running", "model": "qwen4", "loaded": True,
                "visionAvailable": vision}
      with patch.object(server, "parse_nvidia_smi", return_value={"available": False, "devices": []}), \
           patch.object(server, "routing_estimate_snapshot", return_value={"loadingObservations": [], "loadingEstimates": [], "callEstimates": []}), \
           patch.object(server, "parse_runtime_status", return_value=status):
        candidate = server.local_route_state(job, registry, "swac")
      self.assertFalse(candidate["available"])
      self.assertIn(reason, candidate["reason"])

  def test_vision_ready_local_strata_remains_a_route_candidate(self):
    job = self.image_job()
    job["resourceRequest"] = {"vramRequiredMb": 10000}
    telemetry = {"available": True, "devices": [{
      "deviceId": "gpu0", "vramTotalMb": 24576, "vramFreeMb": 16000
    }]}
    status = {"status": "running", "model": "qwen4", "loaded": True,
              "modelAliases": {"qwen4": "qwen4"}, "visionAvailable": True}
    with patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "routing_estimate_snapshot", return_value={
           "loadingObservations": [], "loadingEstimates": [], "callEstimates": []
         }), patch.object(server, "parse_runtime_status", return_value=status), \
         patch.object(server, "resolve_strata_model", return_value=("qwen4", "")), \
         patch.object(server, "device_candidates_for_job", return_value=["gpu0"]), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False), \
         patch.object(server, "project_strata_profile_residency", return_value=[]), \
         patch.object(server, "model_loading_estimate", return_value=None), \
         patch.object(server, "model_call_estimate", return_value=None), \
         patch.object(server, "route_throughput_prior", return_value={"modelName": "", "tokensPerSecond": 0}), \
         patch.object(server, "queue_depth", return_value=0):
      candidate = server.local_route_state(job, {"strata": {"runtimeName": "strata"}}, "mriczo")
    self.assertTrue(candidate["available"])

  def test_strata_execution_does_not_send_image_to_text_only_engine(self):
    status = {"status": "running", "loaded": True, "model": "qwen4", "visionAvailable": False}
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value=status), \
         patch.object(server, "request_strata_json") as request:
      with self.assertRaisesRegex(RuntimeError, "does not advertise image support"):
        server.execute_strata_job(self.image_job(), {"strata": {}})
    request.assert_not_called()

  def test_peer_strata_route_rejects_image_when_vision_is_not_advertised(self):
    snapshot = {"runtimes": [{
      "runtimeName": "strata", "status": "running", "loaded": True,
      "model": "qwen4-35b-a3b-compact", "modelAliases": {"qwen4": "qwen4-35b-a3b-compact"},
      "visionAvailable": False
    }], "capabilities": {"strataModelAliases": 1}}
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", self.image_job())
    self.assertFalse(candidate["available"])
    self.assertIn("does not advertise image support", candidate["reason"])

  def llama_cpp_image_job(self):
    return {
      "runtimeName": "llama.cpp", "profileName": "qwen4", "modelAlias": "qwen4",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": "qwen4", "messages": [
        {"role": "user", "content": [
          {"type": "text", "text": "What is in this image?"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}
      ]}}
    }

  def test_llama_cpp_image_job_requires_matching_runtime(self):
    job = self.llama_cpp_image_job()
    self.assertTrue(server.llama_cpp_job_requires_vision(job))
    self.assertFalse(server.llama_cpp_job_requires_vision({
      "runtimeName": "llama.cpp", "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "What is in this image?"}]
      }}
    }))
    self.assertFalse(server.llama_cpp_job_requires_vision({**job, "runtimeName": "strata"}))

  def test_llama_cpp_vision_available_reads_props_modalities(self):
    entry = {"runtimeName": "llama.cpp", "runtimeUrl": "http://llama:8082"}
    for modalities, expected in [
      ({"vision": True}, True),
      ({"vision": False}, False),
      ({}, None)
    ]:
      with patch.object(server, "request_llama_cpp_json", return_value={"modalities": modalities}):
        self.assertEqual(server.llama_cpp_vision_available(entry), expected)

  def test_llama_cpp_context_length_reads_configured_slot_context(self):
    properties = {"default_generation_settings": {"n_ctx": 65536}}
    self.assertEqual(server.llama_cpp_context_from_properties(properties), 65536)
    self.assertEqual(server.llama_cpp_context_from_properties({}), 0)
    self.assertEqual(server.llama_cpp_context_from_properties({
      "default_generation_settings": {"n_ctx": "invalid"}
    }), 0)

  def test_local_llama_cpp_route_fails_closed_when_vision_unavailable(self):
    job = self.llama_cpp_image_job()
    registry = {"llama.cpp": {"runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai"}}
    for vision in (False, None):
      with patch.object(server, "llama_cpp_vision_available", return_value=vision):
        candidate = server.local_route_state(job, registry, "swac")
      self.assertFalse(candidate["available"])
      self.assertIn("does not advertise image support", candidate["reason"])

  def test_peer_llama_cpp_route_rejects_image_when_vision_not_advertised(self):
    snapshot = {"runtimes": [{
      "runtimeName": "llama.cpp", "status": "running", "loaded": True,
      "model": "qwen4-35b-a3b", "visionAvailable": False
    }]}
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", self.llama_cpp_image_job())
    self.assertFalse(candidate["available"])
    self.assertIn("does not advertise image support", candidate["reason"])

  def glimmer_image_job(self):
    return {
      "runtimeName": "glimmer", "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer", "messages": [
        {"role": "user", "content": [
          {"type": "text", "text": "What is in this image?"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}
      ]}}
    }

  def test_glimmer_image_job_requires_matching_runtime(self):
    job = self.glimmer_image_job()
    self.assertTrue(server.glimmer_job_requires_vision(job))
    self.assertFalse(server.glimmer_job_requires_vision({
      "runtimeName": "glimmer", "jobSpec": {"kind": "glimmer-chat", "payload": {
        "messages": [{"role": "user", "content": "What is in this image?"}]
      }}
    }))
    self.assertFalse(server.glimmer_job_requires_vision({**job, "runtimeName": "llama.cpp"}))

  def test_local_glimmer_route_fails_closed_when_vision_unavailable(self):
    job = self.glimmer_image_job()
    registry = {"glimmer": {"runtimeName": "glimmer", "runtimeMode": "llama.cpp-openai",
                            "defaultContextLength": 524288}}
    for vision in (False, None):
      with patch.object(server, "llama_cpp_vision_available", return_value=vision):
        candidate = server.local_route_state(job, registry, "mriczo")
      self.assertFalse(candidate["available"])
      self.assertIn("does not advertise image support", candidate["reason"])

  def test_peer_glimmer_route_rejects_image_when_vision_not_advertised(self):
    snapshot = {"runtimes": [{
      "runtimeName": "glimmer", "status": "running", "loaded": True,
      "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K", "visionAvailable": False
    }]}
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", self.glimmer_image_job())
    self.assertFalse(candidate["available"])
    self.assertIn("does not advertise image support", candidate["reason"])

  def test_peer_glimmer_via_llama_cpp_route_rejects_image_when_vision_not_advertised(self):
    # A peer without a dedicated glimmer runtime serves glimmer jobs through
    # its llama.cpp Glimmer model; the vision guard must judge the rewritten
    # candidate job, not the original glimmer envelope.
    snapshot = {"runtimes": [{
      "runtimeName": "llama.cpp", "status": "running", "loaded": True,
      "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "visionAvailable": False
    }]}
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", self.glimmer_image_job())
    self.assertFalse(candidate["available"])
    self.assertIn("does not advertise image support", candidate["reason"])

  def test_glimmer_execution_retries_no_tool_peg_native_failure_once(self):
    job = {
      "runtimeName": "glimmer", "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {"model": "glimmer",
        "messages": [{"role": "user", "content": "Summarize this."}]}}
    }
    status = {"status": "running", "loaded": True, "model": "glimmer"}
    peg_error = RuntimeError(
      'llama.cpp API request failed (500): {"error":{"code":500,"message":'
      '"The model produced output that does not match the expected peg-native format"}}')
    ok = {"choices": [{"message": {"role": "assistant", "content": "summary"}}]}
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value=status), \
         patch.object(server, "request_llama_cpp_json", side_effect=[peg_error, ok]) as request:
      result = server.execute_glimmer_job(job, {"glimmer": {}})
    self.assertEqual(result, ok)
    self.assertEqual(request.call_count, 2)
    self.assertEqual(request.call_args_list[1].kwargs.get("body", {}).get("reasoning_effort")
                     if "body" in request.call_args_list[1].kwargs else
                     request.call_args_list[1].args[1].get("reasoning_effort"), "none")

  def test_glimmer_execution_does_not_send_image_to_text_only_runtime(self):
    status = {"status": "running", "loaded": True, "model": "glimmer"}
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value=status), \
         patch.object(server, "llama_cpp_vision_available", return_value=False), \
         patch.object(server, "request_llama_cpp_json") as request:
      with self.assertRaisesRegex(RuntimeError, "does not advertise image support"):
        server.execute_glimmer_job(self.glimmer_image_job(), {"glimmer": {}})
    request.assert_not_called()


class HousekeeperComfyuiModelPlacementTests(unittest.TestCase):
  def setUp(self):
    server.reset_comfyui_model_catalog_cache()

  def tearDown(self):
    server.reset_comfyui_model_catalog_cache()

  def z_image_job(self):
    return {
      "runtimeName": "comfyui",
      "jobSpec": {
        "kind": "comfyui-draw",
        "prompt": {
          "16": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors"}},
          "18": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors"}},
          "9": {"class_type": "KSampler", "inputs": {"seed": 42}}
        }
      }
    }

  def test_comfyui_required_model_requests_reads_loader_nodes(self):
    required = server.comfyui_required_model_requests(self.z_image_job())
    self.assertEqual([
      {"classType": "UNETLoader", "input": "unet_name", "value": "z_image_turbo_bf16.safetensors"},
      {"classType": "CLIPLoader", "input": "clip_name", "value": "qwen_3_4b.safetensors"}
    ], required)

  def _fixture_t2i_template(self, directory):
    path = pathlib.Path(directory) / "t2i.json"
    path.write_text(json.dumps({
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "fixture-unet.safetensors"}},
      "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "fixture-clip.safetensors"}},
      "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "placeholder", "clip": ["2", 0]}},
      "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
      "5": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 4, "cfg": 1.0, "model": ["1", 0], "positive": ["3", 0], "latent_image": ["4", 0]}}
    }))
    return str(path)

  def test_simple_comfyui_prompt_builds_graph_from_template(self):
    with tempfile.TemporaryDirectory() as directory:
      template = self._fixture_t2i_template(directory)
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE": template}):
        graph = server.build_comfyui_prompt_from_spec({
          "positive": "a red kite in the sky",
          "width": 768, "height": 432, "steps": 8, "seed": 42, "cfg": 3.5
        }, "comfyui-draw")
    self.assertEqual(graph["3"]["inputs"]["text"], "a red kite in the sky")
    self.assertEqual(graph["4"]["inputs"]["width"], 768)
    self.assertEqual(graph["4"]["inputs"]["height"], 432)
    self.assertEqual(graph["5"]["inputs"]["steps"], 8)
    self.assertEqual(graph["5"]["inputs"]["seed"], 42)
    self.assertEqual(graph["5"]["inputs"]["cfg"], 3.5)
    # Linked inputs stay wired.
    self.assertEqual(graph["5"]["inputs"]["model"], ["1", 0])
    self.assertEqual(graph["3"]["inputs"]["clip"], ["2", 0])
    self.assertEqual(graph["1"]["inputs"]["unet_name"], "fixture-unet.safetensors")

  def test_normalize_comfyui_prompt_expands_simple_spec(self):
    with tempfile.TemporaryDirectory() as directory:
      template = self._fixture_t2i_template(directory)
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE": template}):
        graph = server.normalize_comfyui_prompt({"kind": "comfyui-draw", "prompt": {"positive": "a lantern", "width": 640}})
    self.assertEqual(graph["3"]["inputs"]["text"], "a lantern")
    self.assertEqual(graph["4"]["inputs"]["width"], 640)
    self.assertEqual(graph["4"]["inputs"]["height"], 512)

  def test_simple_comfyui_prompt_detection_and_positive_required(self):
    self.assertTrue(server.is_simple_comfyui_prompt({"positive": "x"}, "comfyui-draw"))
    self.assertFalse(server.is_simple_comfyui_prompt({"1": {"class_type": "UNETLoader", "inputs": {}}}, "comfyui-draw"))
    self.assertFalse(server.is_simple_comfyui_prompt({"positive": ""}, "comfyui-draw"))
    self.assertFalse(server.is_simple_comfyui_prompt({"positive": "x"}, "comfyui-prompt"))
    self.assertTrue(server.is_simple_comfyui_prompt({}, "comfyui-hear"))
    self.assertTrue(server.is_simple_comfyui_prompt({"text": "hello"}, "comfyui-say"))
    self.assertFalse(server.is_simple_comfyui_prompt({"text": ""}, "comfyui-say"))
    with self.assertRaisesRegex(RuntimeError, "positive"):
      server.build_comfyui_prompt_from_spec({"positive": ""}, "comfyui-draw")

  def test_comfyui_required_model_requests_resolves_simple_spec(self):
    with tempfile.TemporaryDirectory() as directory:
      template = self._fixture_t2i_template(directory)
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE": template}):
        job = {"runtimeName": "comfyui", "jobSpec": {"kind": "comfyui-draw", "prompt": {"positive": "a lantern"}}}
        self.assertEqual([
          {"classType": "UNETLoader", "input": "unet_name", "value": "fixture-unet.safetensors"},
          {"classType": "CLIPLoader", "input": "clip_name", "value": "fixture-clip.safetensors"}
        ], server.comfyui_required_model_requests(job))

  def test_simple_comfyui_prompt_missing_template_errors(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE": "/nonexistent/t2i.json"}):
      with self.assertRaisesRegex(RuntimeError, "GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE"):
        server.build_comfyui_prompt_from_spec({"positive": "a lantern"}, "comfyui-draw")

  def _fixture_tts_template(self, directory):
    path = pathlib.Path(directory) / "tts.json"
    path.write_text(json.dumps({
      "18": {"class_type": "Qwen3TTSScriptProcessor", "inputs": {"script": "placeholder", "default_instruct": ""}},
      "21": {"class_type": "Qwen3TTSLoader", "inputs": {"model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "voice": "default"}},
      "19": {"class_type": "Qwen3TTSRoleBank", "inputs": {"role": ["18", 0]}}
    }))
    return str(path)

  def test_say_spec_substitutes_script_instruct_and_voice(self):
    with tempfile.TemporaryDirectory() as directory:
      template = self._fixture_tts_template(directory)
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_TTS_TEMPLATE": template}):
        graph = server.build_comfyui_prompt_from_spec(
          {"text": "Hello, world.", "instruct": "cheerful, bright tone", "voice": "andrii"},
          "comfyui-say",
        )
    self.assertEqual(graph["18"]["inputs"]["script"], "Hello, world.")
    self.assertEqual(graph["18"]["inputs"]["default_instruct"], "cheerful, bright tone")
    self.assertEqual(graph["21"]["inputs"]["voice"], "andrii")
    # Linked inputs stay wired.
    self.assertEqual(graph["19"]["inputs"]["role"], ["18", 0])

  def test_say_spec_requires_text(self):
    with self.assertRaisesRegex(RuntimeError, "text"):
      server.build_comfyui_prompt_from_spec({"instruct": "sad"}, "comfyui-say")

  def test_hear_spec_expands_to_template_and_audio_path_detects(self):
    with tempfile.TemporaryDirectory() as directory:
      path = pathlib.Path(directory) / "stt.json"
      path.write_text(json.dumps({
        "4": {"class_type": "LoadAudio", "inputs": {"audio": ""}},
        "2": {"class_type": "Qwen3ASR", "inputs": {"audio": ["4", 0]}}
      }))
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMFYUI_STT_TEMPLATE": str(path)}):
        graph = server.build_comfyui_prompt_from_spec({}, "comfyui-hear")
    self.assertEqual(graph["4"]["inputs"]["audio"], "")
    self.assertEqual(server.comfyui_audio_input_path(graph), "4.inputs.audio")
    self.assertEqual(server.comfyui_audio_input_path({"1": {"class_type": "LoadAudio", "inputs": {}}, "2": {"class_type": "LoadAudio", "inputs": {}}}), "")

  def test_comfyui_missing_models_flags_only_absent_files(self):
    catalog = {"available": True, "models": {
      "UNETLoader": {"unet_name": ["flux-2-klein-4b-fp8.safetensors"]},
      "CLIPLoader": {"clip_name": ["qwen_3_4b.safetensors"]}
    }}
    self.assertEqual([
      {"classType": "UNETLoader", "input": "unet_name", "value": "z_image_turbo_bf16.safetensors"}
    ], server.comfyui_missing_models(self.z_image_job(), catalog))

  def test_comfyui_missing_models_is_empty_when_everything_is_installed(self):
    catalog = {"available": True, "models": {
      "UNETLoader": {"unet_name": ["z_image_turbo_bf16.safetensors"]},
      "CLIPLoader": {"clip_name": ["qwen_3_4b.safetensors"]}
    }}
    self.assertEqual([], server.comfyui_missing_models(self.z_image_job(), catalog))

  def test_comfyui_missing_models_skips_unprobed_loader_classes(self):
    job = {"runtimeName": "comfyui", "jobSpec": {"prompt": {
      "1": {"class_type": "TorchLoader", "inputs": {"something": "missing.safetensors"}}
    }}}
    self.assertEqual([], server.comfyui_missing_models(job, {"available": True, "models": {}}))

  def test_comfyui_model_catalog_maps_loader_lists_and_serves_cache(self):
    calls = []
    loader_inputs = {
      "UNETLoader": ("unet_name", ["z_image_turbo_bf16.safetensors"]),
      "CLIPLoader": ("clip_name", ["qwen_3_4b.safetensors"]),
      "VAELoader": ("vae_name", ["ae.safetensors"]),
      "CheckpointLoaderSimple": ("ckpt_name", ["sd-xl.safetensors"]),
      "LoraLoader": ("lora_name", ["add-detail.safetensors"])
    }

    def fake_request(pathname, payload=None, timeout_sec=600, runtime_entry=None):
      calls.append(pathname)
      loader = pathname.rsplit("/", 1)[-1]
      input_name, values = loader_inputs[loader]
      return {loader: {"input": {"required": {input_name: [values]}}}}

    with patch.object(server, "request_comfyui_json", side_effect=fake_request):
      catalog = server.comfyui_model_catalog(force=True)
      self.assertTrue(catalog["available"])
      self.assertEqual(["z_image_turbo_bf16.safetensors"], catalog["models"]["UNETLoader"]["unet_name"])
      self.assertEqual(5, len(calls))
      server.comfyui_model_catalog()
      self.assertEqual(5, len(calls))

  def test_comfyui_model_catalog_reports_unavailable_when_comfyui_is_down(self):
    def fake_request(pathname, payload=None, timeout_sec=600, runtime_entry=None):
      raise RuntimeError("comfyui request failed: connection refused")
    with patch.object(server, "request_comfyui_json", side_effect=fake_request):
      catalog = server.comfyui_model_catalog(force=True)
    self.assertFalse(catalog["available"])
    self.assertEqual({}, catalog["models"])

  def test_local_route_state_rejects_comfyui_job_when_local_models_are_missing(self):
    registry = {"comfyui": {"runtimeMode": "comfyui-api"}}
    catalog = {"available": True, "models": {
      "UNETLoader": {"unet_name": ["flux-2-klein-4b-fp8.safetensors"]},
      "CLIPLoader": {"clip_name": ["qwen_3_4b.safetensors"]}
    }}
    with patch.object(server, "comfyui_model_catalog", return_value=catalog):
      state = server.local_route_state(self.z_image_job(), registry, "mriczo")
    self.assertFalse(state["available"])
    self.assertIn("missing required models", state["reason"])
    self.assertIn("z_image_turbo_bf16.safetensors", state["reason"])

  def test_local_route_state_passes_model_gate_when_models_are_installed(self):
    registry = {"comfyui": {"runtimeMode": "comfyui-api"}}
    catalog = {"available": True, "models": {
      "UNETLoader": {"unet_name": ["z_image_turbo_bf16.safetensors"]},
      "CLIPLoader": {"clip_name": ["qwen_3_4b.safetensors"]}
    }}
    with patch.object(server, "comfyui_model_catalog", return_value=catalog), \
         patch.object(server, "parse_nvidia_smi", return_value={"devices": []}):
      state = server.local_route_state(self.z_image_job(), registry, "macstudio")
    self.assertNotIn("missing required models", state.get("reason", ""))

  def test_peer_route_candidate_rejects_when_peer_lacks_required_models(self):
    snapshot = {
      "runtimes": [{"runtimeName": "comfyui", "status": "running",
                    "runtimeMode": "native-comfyui", "gpuObserved": True}],
      "capabilities": {"comfyuiModelCatalog": 1},
      "comfyuiModelCatalog": {"available": True, "models": {
        "UNETLoader": {"unet_name": ["zImageTurboQuantized_fp8ScaledE4m3fnKJ.safetensors"]},
        "CLIPLoader": {"clip_name": ["qwen_3_4b.safetensors"]}
      }}
    }
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", self.z_image_job())
    self.assertFalse(candidate["available"])
    self.assertIn("missing required models", candidate["reason"])
    self.assertIn("z_image_turbo_bf16.safetensors", candidate["reason"])

  def test_peer_route_candidate_rejects_when_catalog_is_not_advertised(self):
    snapshot = {
      "runtimes": [{"runtimeName": "comfyui", "status": "running",
                    "runtimeMode": "native-comfyui", "gpuObserved": True}]
    }
    with patch.object(server, "peer_request_json", return_value=snapshot):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", self.z_image_job())
    self.assertFalse(candidate["available"])
    self.assertIn("does not advertise a ComfyUI model catalog", candidate["reason"])

  def test_peer_route_candidate_accepts_peer_that_has_required_models(self):
    snapshot = {
      "runtimes": [{"runtimeName": "comfyui", "status": "running",
                    "runtimeMode": "native-comfyui", "gpuObserved": True, "concurrencySafe": False}],
      "capabilities": {"comfyuiModelCatalog": 1},
      "comfyuiModelCatalog": {"available": True, "models": {
        "UNETLoader": {"unet_name": ["z_image_turbo_bf16.safetensors"]},
        "CLIPLoader": {"clip_name": ["qwen_3_4b.safetensors"]}
      }},
      "devices": []
    }
    preview = {"feasible": True, "decision": "fits"}

    def fake_peer_request(url, path, payload=None, timeout_ms=None):
      if path == "/snapshot":
        return snapshot
      return preview

    with patch.object(server, "peer_request_json", side_effect=fake_peer_request):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", self.z_image_job())
    self.assertTrue(candidate["available"])


class HousekeeperQwen4SwiftRoutingTests(unittest.TestCase):
  def setUp(self):
    self.jobs = dict(server._JOBS)
    self.events = dict(server._JOB_STATUS_EVENTS)
    server._JOBS.clear()
    server._JOB_STATUS_EVENTS.clear()

  def tearDown(self):
    server._JOBS.clear()
    server._JOBS.update(self.jobs)
    server._JOB_STATUS_EVENTS.clear()
    server._JOB_STATUS_EVENTS.update(self.events)

  def submit(self, payload):
    with patch.object(server, "configured_peers", return_value={}), \
         patch.object(server, "local_route_state", return_value={
           "hostId": "mriczo", "available": True, "immediate": True, "score": 10
         }), \
         patch.object(server, "persist_durable_job"):
      return server.submit_job(payload, {
        "strata": {"runtimeName": "strata"},
        "llama.cpp": {"runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai"}
      }, "mriczo")

  def test_generic_qwen4_strata_request_does_not_fall_through_to_coding_runtime(self):
    result = self.submit({
      "handleId": "swift-route",
      "runtimeName": "strata",
      "profileName": "qwen4",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 22500, "deviceId": "gpu0"},
        "payload": {"model": "qwen4-35b-a3b-ud-iq4-xs", "messages": [{"role": "user", "content": "hello"}]}
      }
    })

    self.assertTrue(result["accepted"])
    job = server._JOBS[result["remoteJobId"]]
    self.assertEqual(job["runtimeName"], "strata")
    self.assertEqual(job["profileName"], "qwen4")
    self.assertEqual(job["jobSpec"]["kind"], "strata-chat")
    self.assertEqual(job["jobSpec"]["payload"]["model"], "qwen4-35b-a3b-ud-iq4-xs")
    self.assertEqual(job["jobSpec"]["resourceRequest"]["vramRequiredMb"], 22500)

  def test_other_strata_profiles_are_not_remapped(self):
    result = self.submit({
      "handleId": "non-qwen-route",
      "runtimeName": "strata",
      "profileName": "reasoning-model",
      "jobSpec": {
        "kind": "strata-chat",
        "payload": {"model": "reasoning-model", "messages": [{"role": "user", "content": "hello"}]}
      }
    })

    self.assertTrue(result["accepted"])
    job = server._JOBS[result["remoteJobId"]]
    self.assertEqual(job["runtimeName"], "strata")
    self.assertEqual(job["jobSpec"]["kind"], "strata-chat")

  def test_disabled_local_strata_runtime_does_not_advertise_its_qwen4_alias(self):
    previous_registry = server.state.RUNTIME_REGISTRY
    server.state.RUNTIME_REGISTRY = {"llama.cpp": {"runtimeName": "llama.cpp"}}
    try:
      with patch.object(server, "request_strata_status", return_value={
        "status": "running", "loaded": True, "model": "qwen4-35b-a3b-ud-iq4-xs"
      }):
        self.assertEqual(server.local_qwen4_model(), "")
    finally:
      server.state.RUNTIME_REGISTRY = previous_registry

  def test_disabled_strata_model_is_not_routable_or_advertised(self):
    previous_registry = server.state.RUNTIME_REGISTRY
    registry = {"strata": {"runtimeName": "strata", "dischargeKind": "strata"}}
    server.state.RUNTIME_REGISTRY = registry
    status = {"status": "running", "loaded": True, "model": "qwen4-35b-a3b-ud-iq4-xs"}
    job = {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "jobSpec": {
        "kind": "strata-chat",
        "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    try:
      with patch.dict(os.environ, {
        "GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS": "qwen4-35b-a3b-ud-iq4-xs"
      }), patch.object(server, "parse_runtime_status", return_value=status), \
           patch.object(server, "request_strata_status", return_value=status):
        route = server.local_route_state(job, registry, "mriczo")
        self.assertEqual(server.local_qwen4_model(), "")
    finally:
      server.state.RUNTIME_REGISTRY = previous_registry

    self.assertFalse(route["available"])
    self.assertIn("Strata model disabled", route["reason"])

  def peer_strata_snapshot(self, **extra):
    snapshot = {
      "capabilities": {"strataModelAliases": 1},
      "gpuReservations": [],
      "runtimes": [{
        "runtimeName": "strata", "status": "running",
        "model": "qwen4-35b-a3b-compact",
        "modelAliases": {"qwen4": "qwen4-35b-a3b-compact"}
      }],
      "profiles": [],
      "modelLoadEstimates": [],
      "modelCallEstimates": [],
      "routePriority": 300,
      "routeThroughputPrior": {},
      "executionSlots": [],
      "devices": [{"deviceId": "gpu0"}],
      "queueDepth": 0,
      **extra
    }
    return snapshot

  def peer_qwen4_pool_job(self):
    return {
      "runtimeName": "strata",
      "profileName": "qwen4-swac-variant",
      "modelAlias": "qwen4",
      "modelRoutingName": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {
        "model": "qwen4-swac-variant", "messages": [{"role": "user", "content": "hello"}]
      }}
    }

  def test_snapshot_advertises_sorted_strata_disabled_models(self):
    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS": "b-model, a-model,,b-model",
      "GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS": "llama-b, llama-a,,llama-b"
    }):
      snapshot = server.make_snapshot("mriczo")
    self.assertEqual(snapshot["strataDisabledModels"], ["a-model", "b-model"])
    self.assertEqual(snapshot["llamaCppDisabledModels"], ["llama-a", "llama-b"])

  def test_peer_route_candidate_rejects_peer_with_disabled_qwen4_target(self):
    saved_peer_models = dict(server._PEER_QWEN4_MODELS)
    server._PEER_QWEN4_MODELS.clear()
    try:
      snapshot = self.peer_strata_snapshot(
        strataDisabledModels=["qwen4-35b-a3b-compact"]
      )
      with patch.object(server, "peer_request_json", return_value=snapshot):
        candidate = server.peer_route_candidate(
          "swac", "http://swac:18886", self.peer_qwen4_pool_job()
        )
    finally:
      server._PEER_QWEN4_MODELS.clear()
      server._PEER_QWEN4_MODELS.update(saved_peer_models)
    self.assertFalse(candidate["available"])
    self.assertIn("peer Strata model qwen4-35b-a3b-compact is disabled", candidate["reason"])

  def test_peer_route_candidate_falls_back_to_llama_cpp_when_strata_qwen4_is_disabled(self):
    saved_peer_models = dict(server._PEER_QWEN4_MODELS)
    server._PEER_QWEN4_MODELS.clear()
    snapshot = self.peer_strata_snapshot(
      strataDisabledModels=["qwen4-35b-a3b-compact"],
      runtimes=[
        {
          "runtimeName": "strata", "status": "running",
          "model": "qwen4-35b-a3b-compact",
          "modelAliases": {"qwen4": "qwen4-35b-a3b-compact"}
        },
        {
          "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
          "status": "running",
          "model": "jakeatx/Swift-Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF"
        }
      ]
    )
    responses = iter([snapshot, {"feasible": True, "decision": "fits"}])
    try:
      with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)), \
           patch.object(server, "device_candidates_for_job", return_value=["gpu0"]), \
           patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}):
        candidate = server.peer_route_candidate(
          "swac", "http://swac:18886", self.peer_qwen4_pool_job()
        )
    finally:
      server._PEER_QWEN4_MODELS.clear()
      server._PEER_QWEN4_MODELS.update(saved_peer_models)
    self.assertTrue(candidate["available"], candidate.get("reason"))
    self.assertEqual(candidate["runtimeName"], "llama.cpp")
    self.assertEqual(candidate["resolvedModel"], "jakeatx/Swift-Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF")

  def test_peer_route_candidate_rejects_disabled_model_for_non_pool_alias(self):
    saved_peer_models = dict(server._PEER_QWEN4_MODELS)
    server._PEER_QWEN4_MODELS.clear()
    try:
      snapshot = self.peer_strata_snapshot(
        strataDisabledModels=["reasoning-70b"],
        runtimes=[{
          "runtimeName": "strata", "status": "running",
          "model": "reasoning-70b",
          "modelAliases": {"reasoning": "reasoning-70b"}
        }]
      )
      job = {
        "runtimeName": "strata", "profileName": "reasoning-70b",
        "modelAlias": "reasoning",
        "jobSpec": {"kind": "strata-chat", "payload": {"model": "reasoning-70b"}}
      }
      with patch.object(server, "peer_request_json", return_value=snapshot):
        candidate = server.peer_route_candidate("swac", "http://swac:18886", job)
    finally:
      server._PEER_QWEN4_MODELS.clear()
      server._PEER_QWEN4_MODELS.update(saved_peer_models)
    self.assertFalse(candidate["available"])
    self.assertIn("peer Strata model reasoning-70b is disabled", candidate["reason"])

  def test_peer_route_candidate_without_disabled_list_still_routes_qwen4_pool(self):
    saved_peer_models = dict(server._PEER_QWEN4_MODELS)
    server._PEER_QWEN4_MODELS.clear()
    try:
      responses = iter([self.peer_strata_snapshot(), {"feasible": True, "decision": "fits"}])
      with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)), \
           patch.object(server, "device_candidates_for_job", return_value=["gpu0"]):
        candidate = server.peer_route_candidate(
          "swac", "http://swac:18886", self.peer_qwen4_pool_job()
        )
    finally:
      server._PEER_QWEN4_MODELS.clear()
      server._PEER_QWEN4_MODELS.update(saved_peer_models)
    self.assertTrue(candidate["available"])
    self.assertEqual(candidate["resolvedModel"], "qwen4-35b-a3b-compact")

  def test_peer_non_alias_routing_ignores_peer_disabled_list(self):
    saved_peer_models = dict(server._PEER_QWEN4_MODELS)
    server._PEER_QWEN4_MODELS.clear()
    try:
      snapshot = self.peer_strata_snapshot(strataDisabledModels=["qwen4-35b-a3b-compact"])
      job = {
        "runtimeName": "strata", "profileName": "qwen4-35b-a3b-compact",
        "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4-35b-a3b-compact"}}
      }
      responses = iter([snapshot, {"feasible": True, "decision": "fits"}])
      with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)), \
           patch.object(server, "device_candidates_for_job", return_value=["gpu0"]):
        candidate = server.peer_route_candidate("swac", "http://swac:18886", job)
    finally:
      server._PEER_QWEN4_MODELS.clear()
      server._PEER_QWEN4_MODELS.update(saved_peer_models)
    self.assertTrue(candidate["available"])
    self.assertNotIn("disabled", candidate["reason"])


# The `qwen4` pool alias is runtime-independent: any host/runtime advertising a
# Qwen4 model is an eligible candidate, and Strata routing stays untouched.
class HousekeeperQwen4PoolRuntimeTests(unittest.TestCase):
  LLAMA_MODEL = "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF"
  PLAIN_MODEL = "owner/mistral-7b-instruct"

  def setUp(self):
    self.jobs = dict(server._JOBS)
    self.host_id = server.state.HOST_ID
    self.registry = server.state.RUNTIME_REGISTRY
    server._JOBS.clear()
    server.state.HOST_ID = "mriczo"

  def tearDown(self):
    server._JOBS.clear()
    server._JOBS.update(self.jobs)
    server.state.HOST_ID = self.host_id
    server.state.RUNTIME_REGISTRY = self.registry

  def qwen4_job(self):
    return {
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 22500},
        "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "hello"}]}
      }
    }

  def qwen4_host_pin_job(self, host_id):
    alias = f"qwen4-{host_id}"
    return {
      "runtimeName": "strata",
      "profileName": alias,
      "modelAlias": alias,
      "targetHostId": host_id,
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 10000},
        "payload": {"model": alias, "messages": [{"role": "user", "content": "hello"}]}
      }
    }

  def llama_registry(self, model):
    return {
      "llama.cpp": {
        "runtimeName": "llama.cpp",
        "runtimeMode": "llama.cpp-openai",
        "openaiModelId": model
      }
    }

  def test_local_llama_cpp_runtime_serves_the_qwen4_pool(self):
    telemetry = {"available": True, "devices": [{"deviceId": "gpu0", "vramFreeMb": 40000}]}
    with patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False):
      state = server.local_route_state(self.qwen4_job(), self.llama_registry(self.LLAMA_MODEL), "mriczo")

    self.assertTrue(state["available"])
    self.assertEqual(state["runtimeName"], "llama.cpp")
    self.assertEqual(state["resolvedModel"], self.LLAMA_MODEL)

  def test_disabled_local_llama_cpp_model_is_not_routable(self):
    job = {
      "runtimeName": "llama.cpp",
      "profileName": self.LLAMA_MODEL,
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": self.LLAMA_MODEL}}
    }
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS": self.LLAMA_MODEL}):
      state = server.local_route_state(job, self.llama_registry(self.LLAMA_MODEL), "mriczo")

    self.assertFalse(state["available"])
    self.assertIn("llama.cpp model disabled", state["reason"])

  def test_disabled_llama_cpp_model_is_not_a_qwen4_pool_fallback(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS": self.LLAMA_MODEL}):
      state = server.local_route_state(
        self.qwen4_job(), self.llama_registry(self.LLAMA_MODEL), "mriczo"
      )

    self.assertFalse(state["available"])
    self.assertIn("runtime not managed: strata", state["reason"])

  def test_local_llama_cpp_runtime_serves_a_local_qwen4_host_pin(self):
    telemetry = {"available": True, "devices": [{"deviceId": "gpu0", "vramFreeMb": 40000}]}
    with patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False):
      state = server.local_route_state(
        self.qwen4_host_pin_job("mriczo"), self.llama_registry(self.LLAMA_MODEL), "mriczo"
      )

    self.assertTrue(state["available"])
    self.assertEqual(state["runtimeName"], "llama.cpp")
    self.assertEqual(state["resolvedModel"], self.LLAMA_MODEL)

  def test_local_llama_cpp_runtime_serves_pool_when_strata_target_is_disabled(self):
    registry = {
      "strata": {
        "runtimeName": "strata",
        "modelAliases": {"qwen4": "qwen4-35b-a3b-ud-iq4_xs"}
      },
      "llama.cpp": {
        "runtimeName": "llama.cpp",
        "runtimeMode": "llama.cpp-openai",
        "openaiModelId": self.LLAMA_MODEL
      }
    }
    telemetry = {"devices": [{"deviceId": "gpu0", "totalVramMb": 24576, "freeVramMb": 23000}]}
    status = {"status": "running", "loaded": True, "model": "qwen4-35b-a3b-ud-iq4_xs"}
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS": "qwen4-35b-a3b-ud-iq4_xs"}), \
         patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "parse_runtime_status", return_value=status), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False), \
         patch.object(server, "project_strata_profile_residency", return_value=[]):
      state = server.local_route_state(self.qwen4_job(), registry, "mriczo")

    self.assertTrue(state["available"])
    self.assertEqual(state["runtimeName"], "llama.cpp")
    self.assertEqual(state["resolvedModel"], self.LLAMA_MODEL)
    self.assertEqual(state["modelName"], self.LLAMA_MODEL)

  def test_local_host_without_a_qwen4_model_stays_unmanaged(self):
    telemetry = {"available": True, "devices": [{"deviceId": "gpu0", "vramFreeMb": 40000}]}
    with patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False):
      state = server.local_route_state(self.qwen4_job(), self.llama_registry(self.PLAIN_MODEL), "mriczo")

    self.assertFalse(state["available"])
    self.assertIn("runtime not managed: strata", state["reason"])

  def test_strata_local_candidate_is_preferred_over_llama_cpp(self):
    telemetry = {"available": True, "devices": [{"deviceId": "gpu0", "vramFreeMb": 40000}]}
    status = {"status": "running", "loaded": True, "model": "qwen4-mriczo-variant"}
    registry = {
      **self.llama_registry(self.LLAMA_MODEL),
      "strata": {
        "runtimeName": "strata",
        "modelAliases": {"qwen4": "qwen4-mriczo-variant"}
      }
    }
    with patch.object(server, "parse_nvidia_smi", return_value=telemetry), \
         patch.object(server, "parse_runtime_status", return_value=status), \
         patch.object(server, "capacity_plan_for_job", return_value={"decision": "fits"}), \
         patch.object(server, "local_execution_slot_busy", return_value=False), \
         patch.object(server, "project_strata_profile_residency", return_value=[]):
      state = server.local_route_state(self.qwen4_job(), registry, "mriczo")

    self.assertTrue(state["available"])
    self.assertEqual(state["resolvedModel"], "qwen4-mriczo-variant")

  def peer_snapshot(self, model):
    return {
      "runtimes": [{
        "runtimeName": "llama.cpp",
        "runtimeMode": "llama.cpp-openai",
        "status": "running",
        "model": model,
        "message": "llama.cpp OpenAI-compatible API is ready"
      }],
      "profiles": [],
      "devices": [{"deviceId": "gpu0"}],
      "executionSlots": [],
      "queueDepth": 0
    }

  def test_peer_with_qwen4_llama_cpp_model_is_an_eligible_pool_candidate(self):
    responses = iter([self.peer_snapshot(self.LLAMA_MODEL), {"feasible": True, "decision": "fits"}])
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)):
      candidate = server.peer_route_candidate("swac", "http://swac:8082", self.qwen4_job())

    self.assertTrue(candidate["available"])
    self.assertEqual(candidate["runtimeName"], "llama.cpp")
    self.assertEqual(candidate["resolvedModel"], self.LLAMA_MODEL)

  def test_peer_with_disabled_llama_cpp_model_is_not_a_candidate(self):
    snapshot = self.peer_snapshot(self.LLAMA_MODEL)
    snapshot["llamaCppDisabledModels"] = [self.LLAMA_MODEL]
    job = {
      "runtimeName": "llama.cpp",
      "profileName": self.LLAMA_MODEL,
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": self.LLAMA_MODEL}}
    }
    candidate = server.peer_route_candidate(
      "mriczo", "http://mriczo:18886", job, snapshot_data=snapshot
    )

    self.assertFalse(candidate["available"])
    self.assertIn("peer llama.cpp model", candidate["reason"])

  def test_peer_llama_cpp_runtime_serves_a_pinned_qwen4_host(self):
    responses = iter([self.peer_snapshot(self.LLAMA_MODEL), {"feasible": True, "decision": "fits"}])
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: next(responses)):
      candidate = server.peer_route_candidate(
        "swac", "http://swac:18886", self.qwen4_host_pin_job("swac")
      )

    self.assertTrue(candidate["available"])
    self.assertEqual(candidate["runtimeName"], "llama.cpp")
    self.assertEqual(candidate["resolvedModel"], self.LLAMA_MODEL)

  def test_qwen4_pool_maps_source_device_id_to_peer_device(self):
    mac_model = "ukisai/Swift-Qwen4-35B-A3B-GGUF"
    snapshot = self.peer_snapshot(mac_model)
    snapshot["devices"] = [{"deviceId": "apple0"}]
    job = self.qwen4_job()
    job["deviceId"] = "gpu0"
    job["jobSpec"]["resourceRequest"]["deviceId"] = "gpu0"
    preview_requests = []

    def peer_request(_url, path, payload=None, **_kwargs):
      if path == "/snapshot":
        return snapshot
      preview_requests.append(payload)
      return {
        "feasible": payload.get("deviceId") == "apple0",
        "decision": "fits" if payload.get("deviceId") == "apple0" else "invalid-device"
      }

    with patch.object(server, "peer_request_json", side_effect=peer_request):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", job)

    self.assertTrue(candidate["available"])
    self.assertEqual(candidate["deviceId"], "apple0")
    self.assertEqual([request["deviceId"] for request in preview_requests], ["apple0"])
    self.assertNotIn("deviceId", preview_requests[0]["jobSpec"]["resourceRequest"])

  def test_stopped_qwen4_llama_cpp_peer_can_be_a_cold_start_candidate(self):
    mac_model = "ukisai/Swift-Qwen4-35B-A3B-GGUF"
    snapshot = self.peer_snapshot(mac_model)
    snapshot["runtimes"][0]["status"] = "stopped"
    snapshot["devices"] = [{"deviceId": "apple0"}]
    job = self.qwen4_job()
    job["deviceId"] = "gpu0"
    preview_requests = []

    def peer_request(_url, path, payload=None, **_kwargs):
      if path == "/snapshot":
        return snapshot
      preview_requests.append(payload)
      return {"feasible": True, "decision": "fits"}

    with patch.object(server, "peer_request_json", side_effect=peer_request):
      candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", job)

    self.assertTrue(candidate["available"])
    self.assertTrue(candidate["immediate"])
    self.assertEqual(candidate["deviceId"], "apple0")
    self.assertEqual(preview_requests[0]["deviceId"], "apple0")

  def test_chat_job_drops_foreign_peer_device_pin(self):
    # A chat call's device/VRAM pin is derived from the origin host's
    # runtime (e.g. apple0 / 38912 MiB on Mac Studio), not a client
    # request; probing a peer must drop it so the peer derives capacity
    # from its own runtime registry instead of carrying the origin's
    # requirement.
    job = {
      "runtimeName": "llama.cpp",
      "profileName": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "deviceId": "apple0",
      "jobSpec": {"kind": "llama.cpp-chat",
                  "payload": {"model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"},
                  "resourceRequest": {"vramRequiredMb": 38912, "deviceId": "apple0"}}
    }
    candidate_job = server.job_for_peer_devices(job, [{"deviceId": "gpu0"}])

    self.assertNotIn("deviceId", candidate_job)
    self.assertNotIn("resourceRequest", candidate_job["jobSpec"])

  def test_non_chat_job_preserves_explicit_peer_device_pin(self):
    job = {
      "runtimeName": "comfyui",
      "profileName": "Z-Image-TSV",
      "deviceId": "gpu0",
      "jobSpec": {"kind": "comfyui-draw", "payload": {}}
    }
    candidate_job = server.job_for_peer_devices(job, [{"deviceId": "apple0"}])

    self.assertEqual(candidate_job["deviceId"], "gpu0")

  def test_peer_without_a_qwen4_llama_cpp_model_is_not_eligible(self):
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: self.peer_snapshot(self.PLAIN_MODEL)):
      candidate = server.peer_route_candidate("swac", "http://swac:8082", self.qwen4_job())

    self.assertFalse(candidate["available"])
    self.assertIn("runtime not advertised: strata", candidate["reason"])

  def test_non_qwen4_strata_job_is_not_rerouted_to_llama_cpp(self):
    job = {
      "runtimeName": "strata",
      "profileName": "reasoning-model",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "reasoning-model"}}
    }
    with patch.object(server, "peer_request_json", lambda *_args, **_kwargs: self.peer_snapshot(self.LLAMA_MODEL)):
      candidate = server.peer_route_candidate("swac", "http://swac:8082", job)

    self.assertFalse(candidate["available"])
    self.assertIn("runtime not advertised: strata", candidate["reason"])

  def test_forwarded_qwen4_pool_job_uses_the_peer_llama_cpp_envelope(self):
    payload = {
      "handleId": "qwen4-pool-forward",
      "runtimeName": "strata",
      "profileName": "qwen4",
      "modelAlias": "qwen4",
      "deviceId": "gpu0",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 22500, "deviceId": "gpu0"},
        "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "hello"}]}
      },
      "routing": {"originHostId": "mriczo", "forwardDepth": 0, "visitedHosts": ["mriczo"]}
    }
    job = {
      "remoteJobId": "qwen4-pool-forward", "handleId": "qwen4-pool-forward", **payload,
      "status": "queued", "source": {"hostId": "mriczo"}
    }
    route = {
      "selected": {
        "hostId": "macstudio", "url": "http://macstudio:18886", "runtimeName": "llama.cpp",
        "deviceId": "apple0", "resolvedModel": self.LLAMA_MODEL, "available": True,
        "immediate": True, "score": 30
      },
      "selectionPolicy": "qwen4-pool-immediate"
    }
    captured = {}

    def submit(_url, body, **_kwargs):
      captured["body"] = body
      return {"accepted": True, "remoteJobId": "job-peer"}

    with patch.object(server, "peer_submit_request_json", side_effect=submit), \
         patch.object(server, "persist_durable_job"):
      result = server.forward_job_to_peer(payload, job, route)

    self.assertTrue(result["accepted"])
    body = captured["body"]
    self.assertEqual(body["runtimeName"], "llama.cpp")
    self.assertEqual(body["jobSpec"]["kind"], "llama.cpp-chat")
    self.assertEqual(body["jobSpec"]["payload"]["model"], self.LLAMA_MODEL)
    self.assertEqual(body["profileName"], self.LLAMA_MODEL)
    self.assertEqual(body["deviceId"], "apple0")
    self.assertEqual(body["jobSpec"]["resourceRequest"]["deviceId"], "apple0")
    # The peer validates modelRoutingName against Strata aliases only.
    self.assertNotIn("modelRoutingName", body)

  def test_forwarded_qwen4_host_pin_uses_the_peer_llama_cpp_envelope(self):
    payload = {
      "handleId": "qwen4-host-pin-forward",
      **self.qwen4_host_pin_job("swac"),
      "routing": {"originHostId": "mriczo", "forwardDepth": 0, "visitedHosts": ["mriczo"]}
    }
    job = {
      "remoteJobId": "qwen4-host-pin-forward", **payload,
      "status": "queued", "source": {"hostId": "mriczo"}
    }
    route = {
      "selected": {
        "hostId": "swac", "url": "http://swac:18886", "runtimeName": "llama.cpp",
        "deviceId": "gpu0", "resolvedModel": self.LLAMA_MODEL, "available": True,
        "immediate": True, "score": 30
      },
      "selectionPolicy": "explicit-target"
    }
    captured = {}

    def submit(_url, body, **_kwargs):
      captured["body"] = body
      return {"accepted": True, "remoteJobId": "job-peer-pin"}

    with patch.object(server, "peer_submit_request_json", side_effect=submit), \
         patch.object(server, "persist_durable_job"):
      result = server.forward_job_to_peer(payload, job, route)

    self.assertTrue(result["accepted"])
    body = captured["body"]
    self.assertEqual(body["runtimeName"], "llama.cpp")
    self.assertEqual(body["jobSpec"]["kind"], "llama.cpp-chat")
    self.assertEqual(body["jobSpec"]["payload"]["model"], self.LLAMA_MODEL)
    self.assertEqual(body["profileName"], self.LLAMA_MODEL)
    self.assertEqual(body["targetHostId"], "swac")
    self.assertNotIn("modelRoutingName", body)

  def test_selection_rewrites_qwen4_pool_job_for_llama_cpp_dispatch(self):
    payload = {
      "handleId": "qwen4-pool-llama",
      "runtimeName": "strata",
      "profileName": "qwen4",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 22500},
        "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    route = {
      "selected": {
        "hostId": "mriczo", "runtimeName": "llama.cpp", "deviceId": "gpu0",
        "resolvedModel": self.LLAMA_MODEL, "available": True, "immediate": True,
        "score": 30, "queueDepth": 0
      },
      "candidates": [],
      "forwarded": False,
      "selectionPolicy": "qwen4-pool-immediate"
    }
    with patch.object(server, "select_route", return_value=route), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "configured_peers", return_value={}):
      result = server.submit_job(payload, self.llama_registry(self.LLAMA_MODEL), "mriczo")

    self.assertTrue(result["accepted"])
    job = server._JOBS[result["remoteJobId"]]
    self.assertEqual(job["runtimeName"], "llama.cpp")
    self.assertEqual(job["jobSpec"]["kind"], "llama.cpp-chat")
    self.assertEqual(job["jobSpec"]["payload"]["model"], self.LLAMA_MODEL)
    self.assertEqual(job["profileName"], self.LLAMA_MODEL)
    self.assertEqual(job["resolvedModel"], self.LLAMA_MODEL)

  def test_selection_rewrites_local_qwen4_host_pin_for_llama_cpp_dispatch(self):
    payload = {
      "handleId": "qwen4-host-pin-local",
      "runtimeName": "strata",
      "profileName": "qwen4-mriczo",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 10000},
        "payload": {"model": "qwen4-mriczo", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    route = {
      "selected": {
        "hostId": "mriczo", "runtimeName": "llama.cpp", "deviceId": "gpu0",
        "resolvedModel": self.LLAMA_MODEL, "available": True, "immediate": True,
        "score": 30, "queueDepth": 0
      },
      "candidates": [],
      "forwarded": False,
      "selectionPolicy": "explicit-target"
    }
    with patch.object(server, "select_route", return_value=route), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "configured_peers", return_value={}):
      result = server.submit_job(payload, self.llama_registry(self.LLAMA_MODEL), "mriczo")

    self.assertTrue(result["accepted"])
    job = server._JOBS[result["remoteJobId"]]
    self.assertEqual(job["runtimeName"], "llama.cpp")
    self.assertEqual(job["jobSpec"]["kind"], "llama.cpp-chat")
    self.assertEqual(job["jobSpec"]["payload"]["model"], self.LLAMA_MODEL)
    self.assertEqual(job["profileName"], self.LLAMA_MODEL)
    self.assertEqual(job["resolvedModel"], self.LLAMA_MODEL)

  def test_strata_pool_dispatch_keeps_the_strata_envelope(self):
    payload = {
      "handleId": "qwen4-pool-strata",
      "runtimeName": "strata",
      "profileName": "qwen4",
      "jobSpec": {
        "kind": "strata-chat",
        "resourceRequest": {"vramRequiredMb": 22500},
        "payload": {"model": "qwen4", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    route = {
      "selected": {
        "hostId": "mriczo", "runtimeName": "strata", "deviceId": "gpu0",
        "resolvedModel": "qwen4-mriczo-variant", "available": True, "immediate": True,
        "score": 30, "queueDepth": 0
      },
      "candidates": [],
      "forwarded": False,
      "selectionPolicy": "qwen4-pool-immediate"
    }
    registry = {
      **self.llama_registry(self.LLAMA_MODEL),
      "strata": {"runtimeName": "strata", "modelAliases": {"qwen4": "qwen4-mriczo-variant"}}
    }
    with patch.object(server, "select_route", return_value=route), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "configured_peers", return_value={}):
      result = server.submit_job(payload, registry, "mriczo")

    self.assertTrue(result["accepted"])
    job = server._JOBS[result["remoteJobId"]]
    self.assertEqual(job["runtimeName"], "strata")
    self.assertEqual(job["jobSpec"]["kind"], "strata-chat")
    # Strata keeps its logical payload model and records the exact model separately.
    self.assertEqual(job["jobSpec"]["payload"]["model"], "qwen4")
    self.assertEqual(job["resolvedModel"], "qwen4-mriczo-variant")


class HousekeeperGlimmerRuntimeTests(unittest.TestCase):
  GLIMMER_MODEL = "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"

  def setUp(self):
    self.jobs = dict(server._JOBS)
    self.host_id = server.state.HOST_ID
    self.registry = server.state.RUNTIME_REGISTRY
    server._JOBS.clear()
    server.state.HOST_ID = "mriczo"

  def tearDown(self):
    server._JOBS.clear()
    server.state.HOST_ID = self.host_id
    server.state.RUNTIME_REGISTRY = self.registry

  def glimmer_entry(self):
    return {
      "runtimeName": "glimmer",
      "containerName": "glimmer",
      "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": "http://glimmer:8083",
      "openaiModelId": self.GLIMMER_MODEL,
      "minimumVramRequiredMb": 22500,
      "runtimeReadyTimeoutSec": 60,
      "deviceId": "gpu0",
      "gpuExpected": True,
      "dischargeKind": "llama.cpp",
      "activityProbe": "llama.cpp-housekeeper",
      "keepWarm": False,
      "concurrencySafe": False
    }

  def test_registry_json_entry_is_loaded_with_its_fields(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_RUNTIME_REGISTRY": json.dumps([self.glimmer_entry()])}):
      registry = server.load_runtime_registry()
    entry = registry.get("glimmer")
    self.assertIsNotNone(entry)
    self.assertEqual(entry["runtimeUrl"], "http://glimmer:8083")
    self.assertEqual(entry["openaiModelId"], self.GLIMMER_MODEL)
    self.assertEqual(entry["minimumVramRequiredMb"], 22500)
    self.assertEqual(entry["runtimeReadyTimeoutSec"], 60)
    self.assertEqual(entry["dischargeKind"], "llama.cpp")
    self.assertEqual(entry["activityProbe"], "llama.cpp-housekeeper")
    self.assertEqual(entry["beginAction"], ["start", "glimmer"])
    self.assertEqual(entry["stopAction"], ["stop", "glimmer"])
    self.assertEqual(entry["restartAction"], ["restart", "glimmer"])
    self.assertIs(entry["keepWarm"], False)
    self.assertIs(entry["concurrencySafe"], False)

  def test_registry_json_entries_merge_over_the_default_fleet_runtimes(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_RUNTIME_REGISTRY": json.dumps([self.glimmer_entry()])}):
      registry = server.load_runtime_registry()
    self.assertIn("glimmer", registry)
    for default_name in server.DEFAULT_RUNTIME_REGISTRY:
      self.assertIn(default_name, registry)

  def test_submit_accepts_glimmer_chat_and_rejects_other_kinds(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 0, "vramFreeMb": 24576}]
    }
    registry = {"glimmer": self.glimmer_entry()}
    job = {
      "handleId": "glimmer-submit-test",
      "runtimeName": "glimmer",
      "profileName": self.GLIMMER_MODEL,
      "jobSpec": {
        "kind": "glimmer-chat",
        "payload": {"model": self.GLIMMER_MODEL, "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    accepted = server.submit_job(job, registry, "mriczo", "127.0.0.1")
    self.assertTrue(accepted.get("accepted"))
    wrong = json.loads(json.dumps(job))
    wrong["handleId"] = "glimmer-submit-wrong-kind"
    wrong["jobSpec"]["kind"] = "llama.cpp-chat"
    rejected = server.submit_job(wrong, registry, "mriczo", "127.0.0.1")
    self.assertFalse(rejected.get("accepted"))
    self.assertIn("glimmer-chat", rejected.get("error") or "")

  def test_execute_glimmer_job_routes_to_the_glimmer_runtime_entry(self):
    registry = {"glimmer": self.glimmer_entry()}
    job = {
      "runtimeName": "glimmer",
      "profileName": self.GLIMMER_MODEL,
      "jobSpec": {
        "kind": "glimmer-chat",
        "payload": {"model": self.GLIMMER_MODEL, "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    answer = {"choices": [{"message": {"content": "managed glimmer answer"}}]}
    profile = self.GLIMMER_MODEL
    previous_profile = server._PROFILES.pop(profile, None)
    with patch.object(server, "ensure_runtime_ready") as ensure_ready, \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", return_value=answer) as request:
      try:
        result = server.execute_glimmer_job(job, registry)
        profile_after = dict(server._PROFILES[profile])
      finally:
        server._PROFILES.pop(profile, None)
        if previous_profile is not None:
          server._PROFILES[profile] = previous_profile

    ensure_ready.assert_called_once_with(registry, "glimmer")
    request.assert_called_once()
    self.assertEqual(request.call_args.args[0], "/v1/chat/completions")
    self.assertEqual(request.call_args.args[1]["model"], self.GLIMMER_MODEL)
    self.assertFalse(request.call_args.args[1]["stream"])
    self.assertEqual(request.call_args.kwargs.get("runtime_entry"), registry["glimmer"])
    self.assertEqual(result, answer)
    self.assertEqual(profile_after["runtimeName"], "glimmer")
    self.assertTrue(profile_after["loaded"])

  def test_execute_glimmer_job_resolves_the_dsh_alias_to_the_runtime_model_id(self):
    registry = {"glimmer": self.glimmer_entry()}
    job = {
      "runtimeName": "glimmer",
      "profileName": "glimmer",
      "resolvedModel": self.GLIMMER_MODEL,
      "jobSpec": {
        "kind": "glimmer-chat",
        "payload": {"model": "glimmer", "messages": [{"role": "user", "content": "hello"}]}
      }
    }
    answer = {"choices": [{"message": {"content": "managed glimmer answer"}}]}
    previous_profile = server._PROFILES.pop(self.GLIMMER_MODEL, None)
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}), \
         patch.object(server, "request_llama_cpp_json", return_value=answer) as request:
      try:
        result = server.execute_glimmer_job(job, registry)
        profile_after = dict(server._PROFILES[self.GLIMMER_MODEL])
      finally:
        server._PROFILES.pop(self.GLIMMER_MODEL, None)
        if previous_profile is not None:
          server._PROFILES[self.GLIMMER_MODEL] = previous_profile

    self.assertEqual(request.call_args.args[1]["model"], self.GLIMMER_MODEL)
    self.assertEqual(profile_after["profileName"], self.GLIMMER_MODEL)
    self.assertEqual(result, answer)

  def test_execute_glimmer_job_rejects_the_llama_cpp_kind(self):
    registry = {"glimmer": self.glimmer_entry()}
    job = {
      "runtimeName": "glimmer",
      "profileName": self.GLIMMER_MODEL,
      "jobSpec": {
        "kind": "llama.cpp-chat",
        "payload": {"model": self.GLIMMER_MODEL, "messages": []}
      }
    }
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "loaded": True}):
      with self.assertRaises(RuntimeError):
        server.execute_glimmer_job(job, registry)

  def test_capacity_plan_treats_a_loaded_glimmer_model_as_warm(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24000, "vramFreeMb": 576}],
    }
    server.llama_cpp_model_names = lambda runtime_entry=None: [self.GLIMMER_MODEL]
    plan = server.capacity_plan_for_job({
      "runtimeName": "glimmer",
      "profileName": self.GLIMMER_MODEL,
      "jobSpec": {
        "kind": "glimmer-chat",
        "resourceRequest": {"vramRequiredMb": 22500},
        "payload": {"model": self.GLIMMER_MODEL, "messages": []},
      },
    }, {"glimmer": self.glimmer_entry()})
    self.assertEqual(plan["decision"], "fits")
    self.assertTrue(plan["targetProfileLoaded"])

  def test_capacity_plan_resolves_dsh_glimmer_alias_to_the_loaded_model(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 23386, "vramFreeMb": 1190}],
    }
    server.llama_cpp_model_names = lambda runtime_entry=None: [self.GLIMMER_MODEL]
    with patch.object(server, "managed_gpu_processes", return_value={
      "available": True, "runtimes": {"glimmer": {"usedMemoryMb": 22935}}, "unmanagedProcesses": []
    }):
      plan = server.capacity_plan_for_job({
        "runtimeName": "glimmer",
        "profileName": "glimmer",
        "jobSpec": {
          "kind": "glimmer-chat",
          "resourceRequest": {"vramRequiredMb": 22500},
          "payload": {"model": "glimmer", "messages": []},
        },
      }, {"glimmer": self.glimmer_entry()})
    self.assertEqual(plan["decision"], "fits")
    self.assertTrue(plan["targetProfileLoaded"])

  def test_capacity_plan_does_not_resolve_a_mismatched_glimmer_model(self):
    server.parse_nvidia_smi = lambda: {
      "available": True,
      "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576, "vramUsedMb": 24000, "vramFreeMb": 576}],
    }
    server.llama_cpp_model_names = lambda runtime_entry=None: [self.GLIMMER_MODEL]
    with patch.object(server, "managed_gpu_processes", return_value={
      "available": True, "runtimes": {"glimmer": {"usedMemoryMb": 24000}}, "unmanagedProcesses": []
    }):
      plan = server.capacity_plan_for_job({
        "runtimeName": "glimmer",
        "profileName": "glimmer",
        "jobSpec": {
          "kind": "glimmer-chat",
          "resourceRequest": {"vramRequiredMb": 22500},
          "payload": {"model": "different-model", "messages": []},
        },
      }, {"glimmer": self.glimmer_entry()})
    self.assertEqual(plan["decision"], "insufficient")
    self.assertFalse(plan.get("targetProfileLoaded", False))

  def test_status_advertises_all_runtimes_and_glimmer_vision(self):
    entries = {
      "glimmer": self.glimmer_entry(),
      "llama.cpp": {"runtimeName": "llama.cpp"},
      "vliw": {"runtimeName": "vliw"}
    }
    with patch.object(
      server, "parse_runtime_status",
      side_effect=lambda entry: {"runtimeName": entry.get("runtimeName"), "status": "running"}
    ), patch.object(server, "openai_model_id", return_value=self.GLIMMER_MODEL), \
         patch.object(server, "llama_cpp_runtime_properties", return_value={
           "modalities": {"vision": True}, "default_generation_settings": {"n_ctx": 65536}
         }):
      statuses = server.list_runtime_statuses(entries)
    self.assertEqual({item["runtimeName"] for item in statuses}, {"glimmer", "llama.cpp", "vliw"})
    glimmer = next(item for item in statuses if item["runtimeName"] == "glimmer")
    self.assertEqual(glimmer["openaiModelId"], self.GLIMMER_MODEL)
    self.assertIs(glimmer["visionAvailable"], True)
    self.assertEqual(glimmer["contextLength"], 65536)

  def test_status_advertises_configured_chat_capabilities_and_context(self):
    entries = {"glimmer": {
      **self.glimmer_entry(), "defaultContextLength": 131072,
      "llmCapabilities": ["text", "tools"],
      "modelLabel": "Muse-Glimmer Ora 1.9bpw EXL3 (TabbyAPI, 131k)"
    }}
    with patch.object(
      server, "parse_runtime_status",
      return_value={"runtimeName": "glimmer", "status": "running"}
    ), patch.object(server, "openai_model_id", return_value=self.GLIMMER_MODEL), \
         patch.object(server, "cached_launch_config", return_value={}), \
         patch.object(server, "llama_cpp_runtime_properties", return_value={"modalities": {"vision": False}}):
      glimmer = server.list_runtime_statuses(entries)[0]
    self.assertEqual(glimmer["contextLength"], 131072)
    self.assertEqual(glimmer["defaultContextLength"], 131072)
    self.assertEqual(glimmer["llmCapabilities"], ["text", "tools"])
    self.assertEqual(glimmer["runtimeMode"], "llama.cpp-openai")
    self.assertTrue(glimmer["canStart"])
    self.assertIs(glimmer["visionAvailable"], False)
    self.assertEqual(glimmer["modelLabel"], "Muse-Glimmer Ora 1.9bpw EXL3 (TabbyAPI, 131k)")

  def test_glimmer_runtime_is_not_a_qwen4_pool_member(self):
    self.assertEqual(server.runtime_qwen4_pool_model(self.glimmer_entry()), "")
    self.assertEqual(server.qwen4_pool_llama_cpp_model({"glimmer": self.glimmer_entry()}), "")

  def test_generic_llm_pool_selects_the_best_candidate_without_session_affinity(self):
    job = {
      "runtimeName": "llm",
      "profileName": "llm",
      "sessionAffinityId": "session-pinned-to-local",
      "jobSpec": {
        "kind": "llm-chat",
        "poolRequirements": {"capabilities": ["text"], "contextLength": 262144},
        "payload": {"model": "llm", "messages": []}
      }
    }
    qwen = {
      "hostId": "mriczo", "runtimeName": "llama.cpp", "resolvedModel": "Qwen4",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 8, "estimatedLoadSeconds": 0, "routePriority": 100
    }
    glimmer = {
      "hostId": "swac", "url": "http://swac:18886", "runtimeName": "glimmer",
      "resolvedModel": self.GLIMMER_MODEL, "available": True, "immediate": True,
      "warm": True, "queueDepth": 0, "estimatedCallSeconds": 5,
      "estimatedLoadSeconds": 0, "routePriority": 0
    }
    with patch.object(server, "llm_pool_route_candidates", return_value=[qwen, glimmer]):
      route = server.select_llm_pool_route({}, job, {}, "mriczo")
    # Both hosts are idle and warm; the entry host wins over a peer
    # whatever its tier, so local Qwen4 keeps the job instead of
    # forwarding to the idle swac Glimmer.
    self.assertEqual(route["selected"], qwen)
    self.assertFalse(route["forwarded"])
    self.assertEqual(route["selectionPolicy"], "llm-priority-immediate")

  def test_llm_pool_requirements_detect_tools_images_and_context(self):
    requirements, context, error = server.llm_pool_job_requirements({
      "jobSpec": {
        "kind": "llm-chat",
        "poolRequirements": {"capabilities": ["text"], "contextLength": 131072},
        "payload": {
          "tools": [{"type": "function", "function": {"name": "report"}}],
          "messages": [{"role": "user", "content": [
            {"type": "text", "text": "inspect"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
          ]}]
        }
      }
    })
    self.assertEqual(requirements, ["image", "text", "tools"])
    self.assertEqual(context, 131072)
    self.assertEqual(error, "")

  def test_llm_pool_filters_image_request_when_runtime_lacks_vision(self):
    status = {
      "runtimeName": "glimmer", "runtimeMode": "llama.cpp-openai",
      "openaiModelId": self.GLIMMER_MODEL, "contextLength": 262144,
      "visionAvailable": False
    }
    job = {
      "runtimeName": "llm", "profileName": "llm",
      "jobSpec": {"kind": "llm-chat", "payload": {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
      ]}]}}
    }
    with patch.object(server, "list_runtime_statuses", return_value=[status]), \
         patch.object(server, "configured_peers", return_value={}), \
         patch.object(server, "local_route_state", side_effect=AssertionError("ineligible model was probed")):
      candidates = server.llm_pool_route_candidates({}, job, {"glimmer": self.glimmer_entry()}, "mriczo")
    self.assertEqual(len(candidates), 1)
    self.assertFalse(candidates[0]["available"])
    self.assertIn("image", candidates[0]["reason"])

  def test_llm_pool_blocks_ollama_embedding_models_from_chat(self):
    status = {"runtimeName": "ollama", "runtimeMode": "native-ollama", "status": "running"}
    catalog = {
      "available": True,
      "models": [
        {"name": "mxbai-embed-large:latest", "capabilities": ["embedding"]},
        {"name": "qwen3.5:27b", "capabilities": ["completion", "vision", "tools"]},
      ],
    }
    job = {
      "runtimeName": "llm", "profileName": "llm",
      "jobSpec": {"kind": "llm-chat", "payload": {"model": "llm", "messages": []}}
    }
    probed = []
    def local_route(provider_job, runtime_registry, host_id):
      probed.append(provider_job.get("profileName"))
      return {"hostId": host_id, "available": True, "immediate": True, "warm": True,
              "estimatedCallSeconds": 5, "queueDepth": 0}
    with patch.object(server, "list_runtime_statuses", return_value=[status]), \
         patch.object(server, "ollama_model_catalog", return_value=catalog), \
         patch.object(server, "configured_peers", return_value={}), \
         patch.object(server, "local_route_state", side_effect=local_route):
      candidates = server.llm_pool_route_candidates(
        {}, job, {"ollama": {"runtimeName": "ollama"}}, "mriczo"
      )
    by_model = {item.get("modelName"): item for item in candidates}
    self.assertFalse(by_model["mxbai-embed-large:latest"]["available"])
    self.assertIn("text", by_model["mxbai-embed-large:latest"]["reason"])
    self.assertTrue(by_model["qwen3.5:27b"]["available"])
    # The embedding model must never be probed as a chat route.
    self.assertEqual(probed, ["qwen3.5:27b"])

  def test_routing_config_reads_the_queue_depth_cap(self):
    fields = {"schema version": 1, "route priority": 300, "queue depth cap": 2}
    with patch.object(server, "read_pya_observation", return_value=fields):
      self.assertEqual(server.routing_config()["maxQueueDepth"], 2)
    with patch.object(server, "read_pya_observation", return_value={"schema version": 1}):
      self.assertEqual(server.routing_config()["maxQueueDepth"], 3)
    with patch.object(server, "read_pya_observation", return_value=None):
      self.assertEqual(server.routing_config()["maxQueueDepth"], 3)

  def test_routing_config_caches_by_mtime_and_reloads_on_change(self):
    import os as _os
    server._ROUTING_TABLE_CACHE.update({"path": None, "mtime": None, "table": None})
    server._ROUTING_TABLE_WARNED.clear()
    with tempfile.TemporaryDirectory() as routing_dir:
      path = pathlib.Path(routing_dir) / "routing.pya"
      path.write_text(
        "su name gpu housekeeper routing configuration be json map def\n"
        "su name schema version ob num 1 ya\n"
        "su name route priority ob num 42 ya\nprah\n", encoding="utf-8")
      with patch.dict(os.environ, {"GPU_HOUSEKEEPER_PYA_DIR": routing_dir}):
        self.assertEqual(server.routing_config()["routePriority"], 42)
        # Second read must come from the cache, not the file.
        with patch.object(server, "read_pya_observation",
                          side_effect=AssertionError("must not re-read")):
          self.assertEqual(server.routing_config()["routePriority"], 42)
        # A rewritten table is picked up on the next read.
        path.write_text(
          "su name gpu housekeeper routing configuration be json map def\n"
          "su name schema version ob num 1 ya\n"
          "su name route priority ob num 7 ya\nprah\n", encoding="utf-8")
        _os.utime(path, ns=(path.stat().st_atime_ns + 1_000_000_000,
                            path.stat().st_mtime_ns + 1_000_000_000))
        self.assertEqual(server.routing_config()["routePriority"], 7)

  def test_llm_pool_route_passes_the_queue_depth_cap(self):
    full_local = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True,
      "immediate": True, "warm": True, "queueDepth": 3,
      "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0, "routePriority": 100
    }
    fresh_peer = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True,
      "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 9, "estimatedLoadSeconds": 0, "routePriority": 100
    }
    # The local host is faster, so without the cap it would win; with the
    # cap the route must forward past it to the peer below the cap.
    with patch.object(server, "llm_pool_route_candidates", return_value=[full_local, fresh_peer]), \
         patch.object(server, "routing_config", return_value={"maxQueueDepth": 3}):
      route = server.select_llm_pool_route({}, {"runtimeName": "llm"}, {}, "mriczo")
    self.assertEqual(route["selected"]["hostId"], "swac")
    self.assertTrue(route["forwarded"])

  def test_llm_pool_does_not_probe_a_stopped_local_runtime_without_start_action(self):
    status = {
      "runtimeName": "glimmer", "runtimeMode": "llama.cpp-openai",
      "openaiModelId": self.GLIMMER_MODEL, "contextLength": 262144,
      "status": "stopped", "canStart": False, "visionAvailable": True
    }
    job = {
      "runtimeName": "llm", "profileName": "llm",
      "jobSpec": {"kind": "llm-chat", "payload": {"model": "llm", "messages": []}}
    }
    with patch.object(server, "list_runtime_statuses", return_value=[status]), \
         patch.object(server, "configured_peers", return_value={}), \
         patch.object(server, "local_route_state", side_effect=AssertionError("unstartable model was probed")):
      candidates = server.llm_pool_route_candidates({}, job, {"glimmer": self.glimmer_entry()}, "mriczo")
    self.assertEqual(len(candidates), 1)
    self.assertFalse(candidates[0]["available"])
    self.assertIn("cannot start", candidates[0]["reason"])

  def test_llm_pool_probes_a_peer_with_the_exact_provider_job_and_snapshot(self):
    snapshot = {"runtimes": [{
      "runtimeName": "glimmer", "runtimeMode": "llama.cpp-openai",
      "openaiModelId": self.GLIMMER_MODEL, "contextLength": 262144,
      "status": "running", "visionAvailable": True
    }]}
    job = {
      "runtimeName": "llm", "profileName": "llm",
      "jobSpec": {
        "kind": "llm-chat", "poolRequirements": {"capabilities": ["text", "tools"], "contextLength": 262144},
        "payload": {"model": "llm", "messages": [], "tools": [{"type": "function"}]}
      }
    }
    observed = {}
    def peer_candidate(host_id, url, provider_job, *, snapshot_data=None):
      observed.update({"host": host_id, "url": url, "job": provider_job, "snapshot": snapshot_data})
      return {"hostId": host_id, "url": url, "runtimeName": "glimmer", "available": True,
              "immediate": True, "warm": True, "estimatedCallSeconds": 5, "queueDepth": 0}
    with patch.object(server, "list_runtime_statuses", return_value=[]), \
         patch.object(server, "configured_peers", return_value={"swac": "http://swac:18886", "macstudio": "http://macstudio:18886"}), \
         patch.object(server, "peer_request_json", return_value=snapshot) as peer_request, \
         patch.object(server, "peer_route_candidate", side_effect=peer_candidate), \
         patch.object(server, "record_peer_success"):
      candidates = server.llm_pool_route_candidates({"targetHostId": "swac"}, job, {}, "mriczo")
    self.assertEqual(peer_request.call_count, 1)
    self.assertEqual(peer_request.call_args.args[0], "http://swac:18886")
    remote = next(item for item in candidates if item.get("hostId") == "swac" and item.get("runtimeName") == "glimmer")
    self.assertTrue(remote["available"])
    self.assertEqual(observed["job"]["runtimeName"], "glimmer")
    self.assertEqual(observed["job"]["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(observed["job"]["jobSpec"]["payload"]["model"], self.GLIMMER_MODEL)
    self.assertNotIn("poolRequirements", observed["job"]["jobSpec"])
    self.assertIs(observed["snapshot"], snapshot)

  def test_forwarded_generic_llm_pool_job_uses_selected_provider_envelope(self):
    job = {
      "remoteJobId": "job-llm-forward-test",
      "handleId": "llm-forward-test",
      "runtimeName": "llm",
      "profileName": "llm",
      "sessionAffinityId": "do-not-pin-pool",
      "modelAlias": "llm",
      "modelRoutingName": "llm",
      "jobSpec": {
        "kind": "llm-chat",
        "poolRequirements": {"capabilities": ["text"], "contextLength": 262144},
        "payload": {"model": "llm", "reasoning_effort": "xhigh", "messages": []}
      }
    }
    submitted = {}
    route = {"selected": {
      "hostId": "swac", "url": "http://swac:18886", "runtimeName": "glimmer",
      "resolvedModel": self.GLIMMER_MODEL, "deviceId": "gpu0"
    }, "selectionPolicy": "llm-expected-latency"}
    with patch.object(server, "persist_durable_job"), \
         patch.object(server, "peer_submit_request_json", side_effect=lambda _url, payload, **_kwargs: (
      submitted.update(payload) or {"accepted": True, "remoteJobId": "peer-llm"}
    )):
      result = server.forward_job_to_peer({}, job, route)
    self.assertTrue(result["accepted"])
    self.assertEqual(submitted["runtimeName"], "glimmer")
    self.assertEqual(submitted["profileName"], self.GLIMMER_MODEL)
    self.assertEqual(submitted["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(submitted["jobSpec"]["payload"]["model"], self.GLIMMER_MODEL)
    self.assertEqual(submitted["jobSpec"]["payload"]["chat_template_kwargs"], {"reasoning_effort": "xhigh"})
    self.assertNotIn("poolRequirements", submitted["jobSpec"])
    self.assertNotIn("sessionAffinityId", submitted)

  def test_local_generic_llm_submission_persists_selected_provider_job(self):
    job_id = "llm-local-submit"
    selected = {
      "hostId": "mriczo", "runtimeName": "glimmer", "resolvedModel": self.GLIMMER_MODEL,
      "deviceId": "gpu0", "available": True, "immediate": True, "warm": True,
      "estimatedCallSeconds": 5, "estimatedLoadSeconds": 0
    }
    payload = {
      "handleId": job_id, "runtimeName": "llm", "profileName": "llm",
      "sessionAffinityKey": "must-not-pin-generic-pool",
      "jobSpec": {
        "kind": "llm-chat",
        "poolRequirements": {"capabilities": ["text"], "contextLength": 262144},
        "payload": {"model": "llm", "messages": []}
      }
    }
    previous_profiles = dict(server._PROFILES)
    try:
      with patch.object(server, "llm_pool_route_candidates", return_value=[selected]), \
           patch.object(server, "persist_durable_job"), \
           patch.object(server, "record_queue_transition"):
        result = server.submit_job(payload, {}, "mriczo", "127.0.0.1")
        replay = server.submit_job(payload, {}, "mriczo", "127.0.0.1")
      self.assertTrue(result["accepted"])
      self.assertTrue(replay["replayed"])
      self.assertEqual(replay["remoteJobId"], result["remoteJobId"])
      job = server._JOBS[result["remoteJobId"]]
      self.assertEqual(job["runtimeName"], "glimmer")
      self.assertEqual(job["profileName"], self.GLIMMER_MODEL)
      self.assertEqual(job["jobSpec"]["kind"], "glimmer-chat")
      self.assertNotIn("poolRequirements", job["jobSpec"])
      self.assertNotIn("sessionAffinityId", job)
      self.assertEqual(job["llmPoolAlias"], "llm")
      self.assertEqual(job["poolOrigin"], "llm")
    finally:
      server._PROFILES.clear()
      server._PROFILES.update(previous_profiles)


class HousekeeperChatRoleNormalizationTests(unittest.TestCase):
  def test_system_of_rules_role_becomes_system(self):
    payload = {"model": "m", "messages": [
      {"role": "systemOfRules", "content": "rules"},
      {"role": "user", "content": "hi"},
    ]}
    result = server.normalize_chat_message_roles(payload)
    self.assertEqual(result["messages"][0], {"role": "system", "content": "rules"})
    self.assertEqual(result["messages"][1], {"role": "user", "content": "hi"})
    # The caller's payload is not mutated.
    self.assertEqual(payload["messages"][0]["role"], "systemOfRules")

  def test_standard_roles_and_unknown_roles_are_untouched(self):
    payload = {"messages": [
      {"role": "system", "content": "s"},
      {"role": "developer", "content": "d"},
      {"role": "assistant", "content": "a"},
      {"role": "tool", "content": "t", "tool_call_id": "1"},
      {"role": "custom-role", "content": "c"},
      "not-a-dict",
    ]}
    result = server.normalize_chat_message_roles(payload)
    self.assertEqual(result["messages"], payload["messages"])

  def test_missing_or_non_list_messages_are_noops(self):
    self.assertEqual(server.normalize_chat_message_roles({"model": "m"}), {"model": "m"})
    self.assertEqual(
      server.normalize_chat_message_roles({"messages": "hi"}), {"messages": "hi"}
    )

  def test_llama_cpp_request_normalizes_roles_before_sending(self):
    class FakeResponse:
      def __enter__(self):
        return self

      def __exit__(self, *_args):
        return None

      def read(self):
        return b'{"choices":[]}'

    runtime_entry = {
      "runtimeName": "llama.cpp",
      "runtimeUrl": "http://127.0.0.1:18082",
      "containerName": "",
      "actionDriver": "native-process"
    }
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_LLAMACPP_API_KEY": ""}), \
         patch.object(server, "urlopen", return_value=FakeResponse()) as urlopen:
      server.request_llama_cpp_json(
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "systemOfRules", "content": "rules"}]},
        runtime_entry=runtime_entry,
      )
    body = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
    self.assertEqual(body["messages"][0]["role"], "system")

  def test_strata_request_normalizes_roles_before_sending(self):
    class FakeResponse:
      def __enter__(self):
        return self

      def __exit__(self, *_args):
        return None

      def read(self):
        return b'{"choices":[]}'

    with patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8080",
      "GPU_HOUSEKEEPER_DEVICE_BACKEND": "apple-unified"
    }), patch.object(server, "urlopen", return_value=FakeResponse()) as urlopen:
      server.request_strata_json(
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "systemOfRules", "content": "rules"}]},
      )
    body = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
    self.assertEqual(body["messages"][0]["role"], "system")


if __name__ == "__main__":
  unittest.main()


class InferenceStageAndGpuUtilizationTests(unittest.TestCase):
  def test_stage_prefill_when_prompt_not_fully_processed(self):
    self.assertEqual(
      server.inference_stage_from_slots([
        {"is_processing": True, "n_prompt_tokens": 115542, "n_prompt_tokens_processed": 12000}
      ]),
      "prefill",
    )

  def test_stage_decoding_when_prompt_served_from_kv_cache(self):
    # n_prompt_tokens_processed counts only uncached tokens; with most of
    # the prompt cached, processed stays far below prompt during decode.
    self.assertEqual(
      server.inference_stage_from_slots([
        {"is_processing": True, "n_prompt_tokens": 25960,
         "n_prompt_tokens_processed": 795, "n_prompt_tokens_cache": 25165}
      ]),
      "decoding",
    )

  def test_stage_prefill_when_cached_plus_processed_still_short(self):
    self.assertEqual(
      server.inference_stage_from_slots([
        {"is_processing": True, "n_prompt_tokens": 25960,
         "n_prompt_tokens_processed": 5, "n_prompt_tokens_cache": 25165}
      ]),
      "prefill",
    )

  def test_stage_decoding_when_prompt_fully_processed(self):
    self.assertEqual(
      server.inference_stage_from_slots([
        {"is_processing": True, "n_prompt_tokens": 1024, "n_prompt_tokens_processed": 1024}
      ]),
      "decoding",
    )

  def test_stage_idle_when_no_slot_processing(self):
    self.assertEqual(
      server.inference_stage_from_slots([{"is_processing": False, "n_prompt_tokens": 10}]),
      "idle",
    )

  def test_stage_unknown_for_empty_or_missing_slots(self):
    self.assertIsNone(server.inference_stage_from_slots([]))
    self.assertIsNone(server.inference_stage_from_slots(None))

  def test_stage_decoding_when_generation_counter_advanced(self):
    self.assertEqual(
      server.inference_stage_from_slots([
        {"is_processing": True, "n_prompt_tokens": 25960,
         "n_prompt_tokens_processed": 100, "n_prompt_tokens_cache": 25165,
         "next_token": [{"n_decoded": 42}]}
      ]),
      "decoding",
    )

  def test_prompt_progress_reports_uncached_work_remaining(self):
    self.assertEqual(
      server.slot_prompt_progress([
        {"is_processing": True, "n_prompt_tokens": 130000,
         "n_prompt_tokens_cache": 120000, "n_prompt_tokens_processed": 3400}
      ]),
      {"promptTokens": 130000, "cachedTokens": 120000, "uncachedTokens": 10000,
       "uncachedLeft": 6600, "progressPercent": 34},
    )

  def test_prompt_progress_none_when_fully_cached_or_idle(self):
    self.assertIsNone(server.slot_prompt_progress([
      {"is_processing": True, "n_prompt_tokens": 1024, "n_prompt_tokens_cache": 1024}
    ]))
    self.assertIsNone(server.slot_prompt_progress([
      {"is_processing": False, "n_prompt_tokens": 1024}
    ]))
    self.assertIsNone(server.slot_prompt_progress(None))

  def test_prompt_progress_none_when_processed_exceeds_uncached(self):
    # Inconsistent counters read as unknown, not an invented 100%.
    self.assertIsNone(server.slot_prompt_progress([
      {"is_processing": True, "n_prompt_tokens": 1000,
       "n_prompt_tokens_cache": 900, "n_prompt_tokens_processed": 200}
    ]))


class ContextCapacityRoutingTests(unittest.TestCase):
  def test_estimate_counts_text_and_output_allowance(self):
    job = {"jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * 3500}],
      "max_tokens": 1000}}}
    estimate = server.estimated_prompt_tokens(job)
    # ~3500 body chars / 3.0 + 1000 output allowance.
    self.assertGreaterEqual(estimate, 2000)
    self.assertLessEqual(estimate, 2400)

  def test_estimate_counts_tools_and_system_not_just_message_text(self):
    # Agentic requests carry the bulk in tool schemas/system, not message
    # content. Message-only counting undercounted a 337k-token prompt and
    # routed it to a 262k host that rejected it after prefill.
    big_tools = [{"type": "function", "function": {
      "name": "agent_tool_schemas",
      "description": "x" * 900000,
      "parameters": {"type": "object", "properties": {}}}}]
    job = {"jobSpec": {"payload": {
      "model": "glimmer",
      "messages": [{"role": "system", "content": "be helpful"},
                   {"role": "user", "content": "hi"}],
      "tools": big_tools,
      "max_tokens": 1024}}}
    estimate = server.estimated_prompt_tokens(job)
    self.assertGreater(estimate, 262144)

  def test_local_route_state_rejects_context_too_small(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * (350 * 3000)}], "max_tokens": 1024}}}
    registry = {"glimmer": {"runtimeName": "glimmer", "containerName": "g",
                            "runtimeMode": "llama.cpp-openai", "defaultContextLength": 262144}}
    with patch.object(server, "parse_nvidia_smi", return_value={"available": True, "devices": []}), \
         patch.object(server, "routing_estimate_snapshot", return_value={}):
      state = server.local_route_state(job, registry, "swac")
    self.assertFalse(state["available"])
    self.assertIn("262,144", state["reason"])

  def test_local_route_state_accepts_fitting_context(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}}}
    registry = {"glimmer": {"runtimeName": "glimmer", "containerName": "g",
                            "runtimeMode": "llama.cpp-openai", "defaultContextLength": 262144}}
    with patch.object(server, "parse_nvidia_smi", return_value={"available": True, "devices": []}), \
         patch.object(server, "routing_estimate_snapshot", return_value={"loadingEstimates": {}, "loadingObservations": {}, "callEstimates": {}}):
      state = server.local_route_state(job, registry, "swac")
    self.assertTrue(state["available"])

  def test_local_route_state_prefers_container_launch_context_over_stale_default(self):
    job = {"runtimeName": "llama.cpp", "profileName": "qwen4", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * 600000}], "max_tokens": 1024}}}
    registry = {"llama.cpp": {
      "runtimeName": "llama.cpp", "containerName": "llamampere-qwen4",
      "runtimeMode": "llama.cpp-openai", "defaultContextLength": 131072
    }}
    with patch.object(server, "cached_launch_config", return_value={"contextLength": 262144}), \
         patch.object(server, "llama_cpp_runtime_properties") as props, \
         patch.object(server, "parse_nvidia_smi", return_value={"available": True, "devices": []}), \
         patch.object(server, "routing_estimate_snapshot", return_value={
           "loadingEstimates": {}, "loadingObservations": {}, "callEstimates": {} }):
      state = server.local_route_state(job, registry, "swac")
    self.assertTrue(state["available"], state)
    props.assert_not_called()

  def test_local_route_state_container_launch_context_wins_over_larger_default(self):
    job = {"runtimeName": "llama.cpp", "profileName": "qwen4", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * 600000}], "max_tokens": 1024}}}
    registry = {"llama.cpp": {
      "runtimeName": "llama.cpp", "containerName": "llamampere-qwen4",
      "runtimeMode": "llama.cpp-openai", "defaultContextLength": 262144
    }}
    with patch.object(server, "cached_launch_config", return_value={"contextLength": 131072}):
      state = server.local_route_state(job, registry, "swac")
    self.assertFalse(state["available"])
    self.assertIn("131,072", state["reason"])

  def test_llama_context_capacity_reads_launch_then_props_then_default(self):
    entry = {
      "runtimeName": "llama.cpp", "containerName": "llamampere-qwen4",
      "runtimeMode": "llama.cpp-openai", "defaultContextLength": 131072
    }
    with patch.object(server, "cached_launch_config", return_value={"contextLength": 262144}), \
         patch.object(server, "llama_cpp_runtime_properties") as props:
      self.assertEqual(server.llama_cpp_context_capacity(entry), 262144)
      props.assert_not_called()
    with patch.object(server, "cached_launch_config", return_value={}), \
         patch.object(server, "llama_cpp_runtime_properties",
                      return_value={"default_generation_settings": {"n_ctx": 196608}}):
      self.assertEqual(server.llama_cpp_context_capacity(entry), 196608)
    with patch.object(server, "cached_launch_config", return_value={}), \
         patch.object(server, "llama_cpp_runtime_properties", return_value={}):
      self.assertEqual(server.llama_cpp_context_capacity(entry), 131072)

  def test_runtime_status_prefers_container_context_while_stopped_then_props_when_loaded(self):
    for runtime_name in ("llama.cpp", "glimmer"):
      entry = {
        "runtimeName": runtime_name, "containerName": f"{runtime_name}-container",
        "runtimeMode": "llama.cpp-openai", "defaultContextLength": 131072,
        "openaiModelId": "owner/model"
      }
      with self.subTest(runtime=runtime_name), \
           patch.object(server, "parse_runtime_status", return_value={
             "runtimeName": runtime_name, "status": "stopped", "loaded": False,
             "containerName": f"{runtime_name}-container", "message": "stopped" }), \
           patch.object(server, "cached_launch_config", return_value={"contextLength": 262144}), \
           patch.object(server, "llama_cpp_runtime_properties", return_value={}):
        status = server.list_runtime_statuses({runtime_name: entry})[0]
      self.assertEqual(status["contextLength"], 262144)
      self.assertEqual(status["launchConfig"]["contextLength"], 262144)
      with self.subTest(runtime=runtime_name, phase="loaded"), \
           patch.object(server, "parse_runtime_status", return_value={
             "runtimeName": runtime_name, "status": "running", "loaded": True,
             "containerName": f"{runtime_name}-container", "message": "ready" }), \
           patch.object(server, "cached_launch_config", return_value={"contextLength": 262144}), \
           patch.object(server, "llama_cpp_runtime_properties", return_value={
             "default_generation_settings": {"n_ctx": 196608},
             "modalities": {"vision": True} }):
        loaded = server.list_runtime_statuses({runtime_name: entry})[0]
      self.assertEqual(loaded["contextLength"], 196608)
      self.assertEqual(loaded["observedContextLength"], 196608)
      self.assertIs(loaded["visionAvailable"], True)

  def test_peer_candidate_rejects_context_too_small(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * (350 * 3000)}], "max_tokens": 1024}}}
    snapshot = {
      "runtimes": [{"runtimeName": "glimmer", "status": "running", "loaded": True,
                    "contextLength": 262144, "model": "glimmer"}],
      "gpuReservations": [], "queueDepth": 0,
    }
    candidate = server.peer_route_candidate("swac", "http://swac:18886", job, snapshot_data=snapshot)
    self.assertFalse(candidate["available"])
    self.assertIn("262,144", candidate["reason"])

  def test_peer_respects_smaller_configured_or_observed_window(self):
    job = {"runtimeName": "llama.cpp", "jobSpec": {"payload": {"max_tokens": 65536}}}
    for configured, observed in [(32768, 262144), (262144, 32768), (32768, 0)]:
      runtime = {"runtimeName": "llama.cpp", "status": "running", "loaded": True,
                 "defaultContextLength": configured, "contextLength": observed, "model": "glimmer"}
      with self.subTest(configured=configured, observed=observed), patch.object(
          server, "peer_request_json", return_value={"feasible": True, "decision": "fits"}) as probe:
        candidate = server.peer_route_candidate("macstudio", "http://macstudio:18886", job,
                                                snapshot_data={"runtimes": [runtime]})
        self.assertFalse(candidate["available"])
        self.assertIn("32,768", candidate["reason"])
        probe.assert_not_called()

  def test_peer_candidate_accepts_fitting_context(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}}}
    snapshot = {
      "runtimes": [{"runtimeName": "glimmer", "status": "running", "loaded": True,
                    "contextLength": 262144, "model": "glimmer"}],
      "gpuReservations": [], "queueDepth": 0,
    }
    # The capacity preview is a real peer HTTP call; fleet hostnames do not
    # resolve in CI, so stub the probe and keep the decision logic under test.
    with patch.object(server, "peer_request_json",
                      return_value={"feasible": True, "decision": "fits"}):
      candidate = server.peer_route_candidate("swac", "http://swac:18886", job, snapshot_data=snapshot)
    self.assertTrue(candidate["available"])

  def test_peer_candidate_rejects_large_prompt_when_context_is_unknown(self):
    # A peer llama.cpp whose runtime was configured without a context length
    # (contextLength 0) must not silently accept a huge agentic prompt.
    job = {"runtimeName": "llama.cpp", "profileName": "qwen4", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * 60000}], "max_tokens": 65536}}}
    snapshot = {
      "runtimes": [{
        "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
        "status": "stopped", "loaded": False, "canStart": True,
        "openaiModelId": "jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF",
        "contextLength": 0, "defaultContextLength": 0,
      }],
      "gpuReservations": [], "queueDepth": 0,
    }
    candidate = server.peer_route_candidate("swac", "http://swac:18886", job, snapshot_data=snapshot)
    self.assertFalse(candidate["available"])
    self.assertIn("context length is unknown", candidate["reason"])


class ContextCapacitySelectRouteTests(unittest.TestCase):
  def test_inline_image_is_not_millions_of_text_tokens(self):
    url = 'data:image/png;base64,' + 'A' * 1800000
    part = {'type': 'image_url', 'image_url': {'url': url}}
    payload = {'messages': [{'role': 'user', 'content': [part]}], 'max_tokens': 100}
    estimate = server.estimated_prompt_tokens({'jobSpec': {'payload': payload}})
    self.assertTrue(868 <= estimate < 2000, estimate)
    self.assertEqual(part['image_url']['url'], url)

  def test_no_fit_reports_context_limit(self):
    job = {'runtimeName': 'glimmer', 'jobSpec': {'payload': {'system': 'x' * 900000}}}
    with patch.object(server, 'configured_peers', return_value={}):
      route = server.select_route({}, job, {'glimmer': {'defaultContextLength': 262144}}, 'swac')
    self.assertIsNone(route['selected'])
    self.assertIn('262,144', route['reason'])

  def test_oversized_prompt_routes_to_larger_context_peer(self):
    job = {"runtimeName": "glimmer", "profileName": "glimmer", "jobSpec": {"payload": {
      "messages": [{"role": "user", "content": "x" * (350 * 3000)}], "max_tokens": 1024}}}
    registry = {"glimmer": {"runtimeName": "glimmer", "containerName": "g",
                            "runtimeMode": "llama.cpp-openai", "defaultContextLength": 262144}}
    peer_snapshot = {
      "runtimes": [{"runtimeName": "glimmer", "status": "running", "loaded": True,
                    "contextLength": 524288, "model": "glimmer", "score": 50}],
      "gpuReservations": [], "queueDepth": 0,
    }
    real_peer_route_candidate = server.peer_route_candidate

    def quick(host_id, url, job_arg, *, wait_seconds=None):
      return real_peer_route_candidate(host_id, url, job_arg, snapshot_data=peer_snapshot)

    with patch.object(server, "configured_peers", return_value={"mriczo": "http://mriczo:18886"}), \
         patch.object(server, "peer_route_candidate_quick", side_effect=quick), \
         patch.object(server, "peer_request_json",
                      return_value={"feasible": True, "decision": "fits"}), \
         patch.object(server, "parse_nvidia_smi", return_value={"available": True, "devices": []}), \
         patch.object(server, "routing_estimate_snapshot", return_value={
           "loadingEstimates": {}, "loadingObservations": {}, "callEstimates": {}}):
      route = server.select_route({}, job, registry, "swac")
    self.assertEqual(route["selected"]["hostId"], "mriczo")
    self.assertTrue(route["forwarded"])


class GlimmerSlotSnapshotTests(unittest.TestCase):
  def setUp(self):
    server._GLIMMER_SNAPSHOTS.clear()
    server._GLIMMER_SNAPSHOT_LAST_SESSION.clear()
    self.entry = {"runtimeName": "glimmer", "containerName": "betelgeuse-glimmer",
                  "openaiModelId": "Muse-Glimmer-1.5-30B"}
    self.registry = {"glimmer": self.entry}
    self.aid_a = "a" * 64
    self.aid_b = "b" * 64

  def test_slot_wire_contract(self):
    with patch.object(server, 'request_llama_cpp_json') as api, patch.object(server.shutil, 'disk_usage') as usage:
      usage.return_value.free = 32 * 1024**3
      for action in ('save', 'restore'):
        api.return_value = {'id_slot': 0, 'n_saved' if action == 'save' else 'n_restored': 123}
        self.assertEqual(server.slot_action(self.entry, action, 0, self.aid_a[:32]+'.bin'), 123)
        self.assertEqual(api.call_args.args, ('/slots/0?action='+action, {'filename': self.aid_a[:32]+'.bin'}))
      api.return_value = {}
      self.assertFalse(server.slot_action(self.entry, 'restore', 0, self.aid_a[:32]+'.bin'))

  def test_anonymous_completion_invalidates_owner(self):
    server._GLIMMER_SNAPSHOT_LAST_SESSION['glimmer'] = self.aid_a
    server.note_glimmer_job_outcome('glimmer', {}, 'success')
    self.assertNotIn('glimmer', server._GLIMMER_SNAPSHOT_LAST_SESSION)

  def test_same_session_is_noop(self):
    server._GLIMMER_SNAPSHOT_LAST_SESSION["glimmer"] = self.aid_a
    with patch.object(server, "glimmer_snapshot_enabled", return_value=True), \
         patch.object(server, "slot_action") as action:
      result = server.glimmer_snapshot_switch(
        {"runtimeName": "glimmer", "sessionAffinityId": self.aid_a}, self.registry)
    self.assertEqual(result["outcome"], "none")
    action.assert_not_called()

  def test_switch_saves_previous_and_restores_incoming_hit(self):
    server._GLIMMER_SNAPSHOT_LAST_SESSION["glimmer"] = self.aid_a
    server._GLIMMER_SNAPSHOTS[self.aid_b] = {
      "filename": "b.bin", "fingerprint": "fp1", "promptTokens": 1000,
      "savedAtEpoch": time.time(), "lastUsedEpoch": time.time()}
    calls = []

    def fake_action(entry, action, slot_id, filename):
      calls.append((action, filename))
      return True

    with patch.object(server, "glimmer_snapshot_enabled", return_value=True), \
         patch.object(server, "glimmer_snapshot_fingerprint", return_value="fp1"), \
         patch.object(server, "slot_action", side_effect=fake_action), \
         patch.object(server, "persist_glimmer_snapshots"):
      result = server.glimmer_snapshot_switch(
        {"runtimeName": "glimmer", "sessionAffinityId": self.aid_b}, self.registry)
    self.assertEqual(result["outcome"], "hit")
    self.assertEqual([call[0] for call in calls], ["save", "restore"])
    self.assertIn(self.aid_a, server._GLIMMER_SNAPSHOTS)

  def test_restore_failure_falls_through(self):
    server._GLIMMER_SNAPSHOTS[self.aid_b] = {
      "filename": "b.bin", "fingerprint": "fp1", "promptTokens": 1000,
      "savedAtEpoch": time.time(), "lastUsedEpoch": time.time()}
    with patch.object(server, "glimmer_snapshot_enabled", return_value=True), \
         patch.object(server, "glimmer_snapshot_fingerprint", return_value="fp1"), \
         patch.object(server, "slot_action", return_value=False), \
         patch.object(server, "persist_glimmer_snapshots"):
      result = server.glimmer_snapshot_switch(
        {"runtimeName": "glimmer", "sessionAffinityId": self.aid_b}, self.registry)
    self.assertEqual(result["outcome"], "failed")

  def test_fingerprint_mismatch_discards_and_misses(self):
    server._GLIMMER_SNAPSHOTS[self.aid_b] = {
      "filename": "b.bin", "fingerprint": "old-fp", "promptTokens": 1000,
      "savedAtEpoch": time.time(), "lastUsedEpoch": time.time()}
    with patch.object(server, "glimmer_snapshot_enabled", return_value=True), \
         patch.object(server, "glimmer_snapshot_fingerprint", return_value="new-fp"), \
         patch.object(server, "persist_glimmer_snapshots"):
      result = server.glimmer_snapshot_switch(
        {"runtimeName": "glimmer", "sessionAffinityId": self.aid_b}, self.registry)
    self.assertEqual(result["outcome"], "miss")
    self.assertNotIn(self.aid_b, server._GLIMMER_SNAPSHOTS)

  def test_anonymous_incoming_saves_previous_but_never_restores(self):
    server._GLIMMER_SNAPSHOT_LAST_SESSION["glimmer"] = self.aid_a
    calls = []
    with patch.object(server, "glimmer_snapshot_enabled", return_value=True), \
         patch.object(server, "glimmer_snapshot_fingerprint", return_value="fp1"), \
         patch.object(server, "slot_action", side_effect=lambda *a: calls.append(a[1]) or True), \
         patch.object(server, "persist_glimmer_snapshots"):
      result = server.glimmer_snapshot_switch({"runtimeName": "glimmer"}, self.registry)
    self.assertEqual(result["outcome"], "none")
    self.assertEqual(calls, ["save"])

  def test_disabled_when_no_slot_save_path(self):
    with patch.object(server, "glimmer_snapshot_enabled", return_value=False):
      self.assertIsNone(server.glimmer_snapshot_switch(
        {"runtimeName": "glimmer", "sessionAffinityId": self.aid_b}, self.registry))

  def test_note_outcome_tracks_success_and_clears_on_failure(self):
    server.note_glimmer_job_outcome("glimmer", {"sessionAffinityId": self.aid_a}, "success")
    self.assertEqual(server._GLIMMER_SNAPSHOT_LAST_SESSION.get("glimmer"), self.aid_a)
    server.note_glimmer_job_outcome("glimmer", {"sessionAffinityId": self.aid_b}, "fail")
    self.assertNotIn("glimmer", server._GLIMMER_SNAPSHOT_LAST_SESSION)

  def test_eviction_evicts_lru_and_erases(self):
    now = time.time()
    for i in range(server._GLIMMER_SNAPSHOT_MAX_ENTRIES + 1):
      key = f"{i:064d}"
      server._GLIMMER_SNAPSHOTS[key] = {
        "filename": f"{i}.bin", "fingerprint": "fp1", "promptTokens": 1,
        "savedAtEpoch": now - (100 - i), "lastUsedEpoch": now - (100 - i)}
    erased = []
    with patch.object(server, "slot_action", side_effect=lambda entry, action, slot_id, filename: erased.append(filename) or True):
      with server._LOCK:
        evicted = server._evict_glimmer_snapshots_locked()
    self.assertEqual(len(server._GLIMMER_SNAPSHOTS), server._GLIMMER_SNAPSHOT_MAX_ENTRIES)
    self.assertEqual(evicted, ["0.bin"])


class RuntimeStageFromJobsTests(unittest.TestCase):
  def _set_jobs(self, jobs, chunks):
    with patch.dict(server._JOBS, jobs, clear=True), patch.dict(server._JOB_CHUNKS, chunks, clear=True):
      return server.runtime_stage_from_jobs("glimmer")

  def test_decoding_when_running_job_has_chunks(self):
    stage = self._set_jobs(
      {"j1": {"remoteJobId": "j1", "runtimeName": "glimmer", "status": "running", "forwarded": False}},
      {"j1": {"0": {"choices": []}}})
    self.assertEqual(stage, "decoding")

  def test_prefill_when_running_job_has_no_chunks(self):
    stage = self._set_jobs(
      {"j1": {"remoteJobId": "j1", "runtimeName": "glimmer", "status": "running", "forwarded": False}},
      {})
    self.assertEqual(stage, "prefill")

  def test_none_without_running_local_jobs(self):
    self.assertIsNone(self._set_jobs(
      {"j1": {"remoteJobId": "j1", "runtimeName": "glimmer", "status": "queued", "forwarded": False}},
      {}))
    self.assertIsNone(self._set_jobs(
      {"j1": {"remoteJobId": "j1", "runtimeName": "glimmer", "status": "running", "forwarded": True}},
      {"j1": {"0": {}}}))


class RuntimeStatusStagePrecedenceTests(unittest.TestCase):
  def test_job_activity_beats_stale_idle_slot_telemetry(self):
    with patch.dict(server._JOBS, {
        "j1": {"remoteJobId": "j1", "runtimeName": "glimmer", "status": "running", "forwarded": False}},
      clear=True), patch.dict(server._JOB_CHUNKS, {"j1": {"0": {}}}, clear=True), \
         patch.object(server, "parse_runtime_status", return_value={
           "runtimeName": "glimmer", "status": "running", "loaded": True}), \
         patch.object(server, "runtime_slot_telemetry", return_value={
           "stage": "idle", "promptProgress": None, "slotCount": 1}):
      statuses = server.list_runtime_statuses({"glimmer": {"runtimeName": "glimmer"}})
    self.assertEqual(statuses[0]["stage"], "decoding")
    self.assertEqual(statuses[0]["slotCount"], 1)

  def test_slot_telemetry_decides_when_no_job_is_running(self):
    with patch.dict(server._JOBS, {}, clear=True), \
         patch.object(server, "parse_runtime_status", return_value={
           "runtimeName": "glimmer", "status": "running", "loaded": True}), \
         patch.object(server, "runtime_slot_telemetry", return_value={
           "stage": "idle", "promptProgress": None, "slotCount": 1}):
      statuses = server.list_runtime_statuses({"glimmer": {"runtimeName": "glimmer"}})
    self.assertEqual(statuses[0]["stage"], "idle")


class SessionDisplayTagTests(unittest.TestCase):
  def test_tag_derives_from_valid_affinity_digest(self):
    self.assertEqual(server.session_display_tag("a31f92bc" + "0" * 56), "a31f92bc")

  def test_tag_rejects_short_or_malformed_ids(self):
    self.assertEqual(server.session_display_tag("a31f92bc"), "")
    self.assertEqual(server.session_display_tag("zz" + "0" * 62), "")
    self.assertEqual(server.session_display_tag(""), "")
    self.assertEqual(server.session_display_tag(None), "")

  def test_normalize_display_tag_accepts_only_eight_hex(self):
    self.assertEqual(server.normalize_session_display_tag("A31F92BC"), "a31f92bc")
    self.assertEqual(server.normalize_session_display_tag("a31f92bcff"), "")
    self.assertEqual(server.normalize_session_display_tag("not-hex!"), "")

  def test_minimal_jobs_emits_session_tag_without_full_digest(self):
    job = {
      "remoteJobId": "job-test1", "status": "running", "runtimeName": "glimmer",
      "profileName": "glimmer", "submittedAt": "2026-12-23T00:00:00Z",
      "sessionAffinityId": "a31f92bc" + "1" * 56,
    }
    with patch.dict(server._JOBS, {job["remoteJobId"]: job}, clear=True):
      summary = server.minimal_jobs()[0]
    self.assertEqual(summary["sessionTag"], "a31f92bc")
    self.assertNotIn("sessionAffinityId", summary)
    self.assertNotIn(job["sessionAffinityId"], json.dumps(summary))

  def _parse_nvidia_smi_with_fake_proc(self, stdout):
    # Earlier tests monkeypatch server.parse_nvidia_smi without restoring it,
    # so load a fresh module copy and exercise its real implementation.
    fresh_spec = importlib.util.spec_from_file_location("gpu_housekeeper_server_fresh", SERVER_PATH)
    fresh = importlib.util.module_from_spec(fresh_spec)
    fresh_spec.loader.exec_module(fresh)

    class FakeProc:
      pass

    FakeProc.stdout = stdout
    with patch.object(fresh, "accelerator_memory_backend", return_value="nvidia-cuda"), patch.object(fresh.subprocess, "run", return_value=FakeProc()) as run_mock:
      telemetry = fresh.parse_nvidia_smi()
    return telemetry, run_mock

  def test_parse_nvidia_smi_reports_gpu_utilization(self):
    telemetry, run_mock = self._parse_nvidia_smi_with_fake_proc("24576, 8192, 16384, 65\n")
    self.assertTrue(telemetry["available"])
    self.assertEqual(telemetry["devices"][0]["gpuUtilization"], 65)
    self.assertIn("utilization.gpu", run_mock.call_args.args[0][1])

  def test_parse_nvidia_smi_tolerates_missing_utilization_column(self):
    telemetry, _ = self._parse_nvidia_smi_with_fake_proc("24576, 8192, 16384\n")
    self.assertIsNone(telemetry["devices"][0]["gpuUtilization"])

  def test_parse_apple_unified_memory_reports_cpu_proxy_utilization(self):
    fresh_spec = importlib.util.spec_from_file_location("gpu_housekeeper_server_fresh_apple", SERVER_PATH)
    fresh = importlib.util.module_from_spec(fresh_spec)
    fresh_spec.loader.exec_module(fresh)

    class FakeProc:
      def __init__(self, stdout):
        self.stdout = stdout

    def fake_run(cmd, **_kwargs):
      if cmd[0] == "sysctl":
        return FakeProc("68719476736\n")
      if cmd[0] == "memory_pressure":
        return FakeProc("System-wide memory free percentage: 42%\n")
      if cmd[0] == "top":
        return FakeProc("CPU usage: 12.34% user, 5.66% sys, 82.00% idle \n")
      raise AssertionError(f"unexpected command: {cmd}")

    with patch.object(fresh.subprocess, "run", side_effect=fake_run):
      telemetry = fresh.parse_apple_unified_memory()
    self.assertTrue(telemetry["available"])
    device = telemetry["devices"][0]
    self.assertEqual(device["deviceId"], "apple0")
    self.assertEqual(device["gpuUtilization"], 18)
    self.assertEqual(device["cpuUtilization"], 18)
    self.assertEqual(device["utilizationProxy"], "cpu")

  def test_parse_apple_cpu_utilization_returns_none_when_top_unusable(self):
    fresh_spec = importlib.util.spec_from_file_location("gpu_housekeeper_server_fresh_apple_cpu", SERVER_PATH)
    fresh = importlib.util.module_from_spec(fresh_spec)
    fresh_spec.loader.exec_module(fresh)
    with patch.object(fresh.subprocess, "run", side_effect=RuntimeError("no top")):
      self.assertIsNone(fresh.parse_apple_cpu_utilization())


class LlamaCppLaunchConfigTests(unittest.TestCase):
  def test_disk_limit_requires_disk_cache(self):
    args = ["--cache-disk-max-size", "32768"]
    self.assertEqual(server.llama_cpp_launch_config({"Args": args}), {})
    self.assertEqual(server.llama_cpp_launch_config({"Args": args + ["--cache-disk", "/cache"]}),
                     {"cacheDiskMb": 32768})

  def test_parses_cache_ram_parallel_and_context(self):
    item = {"Args": [
      "--model", "m.gguf", "--ctx-size", "524288", "--parallel", "1",
      "--cache-ram", "16384", "--slot-save-path", "/data/snapshots",
    ]}
    self.assertEqual(server.llama_cpp_launch_config(item), {
      "cacheRamMb": 16384, "parallelSlots": 1, "contextLength": 524288,
      "slotSavePath": "/data/snapshots",
    })

  def test_parses_short_and_equals_forms(self):
    item = {"Args": ["-c", "262144", "-np", "2", "--cache-ram=8192"]}
    self.assertEqual(server.llama_cpp_launch_config(item), {
      "cacheRamMb": 8192, "parallelSlots": 2, "contextLength": 262144,
    })

  def test_falls_back_to_config_cmd_when_no_top_level_args(self):
    item = {"Config": {"Cmd": ["--parallel", "1"]}}
    self.assertEqual(server.llama_cpp_launch_config(item), {"parallelSlots": 1})

  def test_no_recognized_flags_returns_empty(self):
    item = {"Args": ["--model", "m.gguf", "--flash-attn", "on"]}
    self.assertEqual(server.llama_cpp_launch_config(item), {})
    self.assertEqual(server.llama_cpp_launch_config({}), {})
    self.assertEqual(server.llama_cpp_launch_config(None), {})

  def test_malformed_values_are_skipped_not_fatal(self):
    item = {"Args": ["--cache-ram", "many", "--parallel", "1"]}
    self.assertEqual(server.llama_cpp_launch_config(item), {"parallelSlots": 1})

  def test_cached_launch_config_inspects_once_per_ttl(self):
    server._LAUNCH_CONFIG_CACHE.clear()
    inspect_json = json.dumps([{"Args": ["--cache-ram", "16384", "--parallel", "1"]}])
    with patch.object(server, "run_docker", return_value={"success": True, "stdout": inspect_json}) as inspect:
      first = server.cached_launch_config("glimmer")
      second = server.cached_launch_config("glimmer")
    self.assertEqual(first, {"cacheRamMb": 16384, "parallelSlots": 1})
    self.assertEqual(second, first)
    inspect.assert_called_once()
    server._LAUNCH_CONFIG_CACHE.clear()

  def test_cached_launch_config_empty_on_inspect_failure(self):
    server._LAUNCH_CONFIG_CACHE.clear()
    with patch.object(server, "run_docker", return_value={"success": False, "message": "no such container"}):
      self.assertEqual(server.cached_launch_config("missing"), {})
    server._LAUNCH_CONFIG_CACHE.clear()


class DischargeSafetyTests(unittest.TestCase):
  def test_queued_job_protects_exclusive_runtime_from_discharge(self):
    self.assertTrue(server.housekeeper_runtime_job_pending(
      {"runtimeName": "glimmer", "status": "queued"}))
    self.assertTrue(server.housekeeper_runtime_job_pending(
      {"runtimeName": "glimmer", "status": "running", "message": "executing"}))
    self.assertFalse(server.housekeeper_runtime_job_pending(
      {"runtimeName": "glimmer", "status": "completed"}))
    self.assertFalse(server.housekeeper_runtime_job_pending(
      {"runtimeName": "glimmer", "status": "queued", "forwarded": True}))
    # Shared runtimes keep the executing-only probe: a queued Ollama job
    # must not block unloading models.
    self.assertFalse(server.housekeeper_runtime_job_is_executing(
      {"runtimeName": "ollama", "status": "queued"}))

  def test_capacity_plan_skips_keep_warm_candidates(self):
    original_smi = server.parse_nvidia_smi
    original_view = server.managed_gpu_processes
    original_activity = server.observe_runtime_activity
    try:
      server.parse_nvidia_smi = lambda: {
        "available": True,
        "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576,
                     "vramUsedMb": 24000, "vramFreeMb": 576}],
      }
      server.managed_gpu_processes = lambda registry: {
        "available": True,
        "runtimes": {"glimmer": {"usedMemoryMb": 23000}},
      }
      server.observe_runtime_activity = lambda name, entry: {"state": "idle"}
      plan = server.capacity_plan_for_job({
        "runtimeName": "huggingface",
        "profileName": "large-model",
        "dischargeAllowed": True,
        "jobSpec": {
          "kind": "huggingface-generate",
          "payload": {"model": "large-model", "input": "hello"},
          "resourceRequest": {"vramRequiredMb": 20000},
        },
      }, {
        "huggingface": {"runtimeName": "huggingface"},
        "glimmer": {
          "runtimeName": "glimmer", "dischargeKind": "llama.cpp",
          "keepWarm": True,
        },
      })
    finally:
      server.parse_nvidia_smi = original_smi
      server.managed_gpu_processes = original_view
      server.observe_runtime_activity = original_activity
    self.assertEqual(plan["decision"], "insufficient")
    self.assertNotIn("glimmer", [c["runtimeName"] for c in plan["candidates"]])
    self.assertTrue(any(
      d.get("runtimeName") == "glimmer" and d.get("state") == "keep-warm"
      for d in plan["candidateDiagnostics"]))

  def test_begin_rejects_comma_separated_peers(self):
    begin = (pathlib.Path(__file__).parents[1] / "command" / "begin.sh").read_text()
    self.assertIn('if "," in raw_peers:', begin)
    self.assertIn("GPU_HOUSEKEEPER_PEERS must use ';' as separator", begin)

  def test_capacity_plan_preempts_preemptible_keep_warm_runtime_during_cooldown(self):
    original_smi = server.parse_nvidia_smi
    original_view = server.managed_gpu_processes
    original_activity = server.observe_runtime_activity
    try:
      server.parse_nvidia_smi = lambda: {
        "available": True,
        "devices": [{"deviceId": "gpu0", "vramTotalMb": 24576,
                     "vramUsedMb": 16900, "vramFreeMb": 7300}],
      }
      server.managed_gpu_processes = lambda registry: {
        "available": True,
        "runtimes": {"glimmer": {"usedMemoryMb": 16800}},
      }
      server.observe_runtime_activity = lambda name, entry: {
        "state": "cooldown",
        "reason": "idle grace has not elapsed",
      }
      plan = server.capacity_plan_for_job({
        "runtimeName": "comfyui",
        "profileName": "qwen_image_edit_2511",
        "dischargeAllowed": True,
        "jobSpec": {
          "kind": "comfyui-draw",
          "prompt": {"1": {"class_type": "SaveImage", "inputs": {}}},
          "resourceRequest": {"vramRequiredMb": 12000},
        },
      }, {
        "comfyui": {"runtimeName": "comfyui", "containerName": "comfyui"},
        "glimmer": {
          "runtimeName": "glimmer", "containerName": "glimmer",
          "dischargeKind": "llama.cpp",
          "keepWarm": True,
          "allowCapacityPreemption": True,
        },
      })
    finally:
      server.parse_nvidia_smi = original_smi
      server.managed_gpu_processes = original_view
      server.observe_runtime_activity = original_activity
    self.assertEqual(plan["decision"], "reclaim-available")
    self.assertIn("glimmer", [c["runtimeName"] for c in plan["candidates"]])


class CommandCodeOverflowTests(unittest.TestCase):
  def setUp(self):
    self.addCleanup(server._RECENT_OFFLOADS.clear)
    self.env = patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_COMMANDCODE_API_KEY": "test-key",
      "GPU_HOUSEKEEPER_COMMANDCODE_OVERFLOW_CONCURRENT": "3",
    })
    self.env.start()
    server._JOBS.clear()
    self.job = {
      "runtimeName": "llama.cpp", "profileName": "glimmer",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "messages": [{"role": "user", "content": "Summarize this paragraph in one line"}],
        "max_tokens": 64, "stream": False}},
    }

  def tearDown(self):
    self.env.stop()
    server._JOBS.clear()

  def _seed_running(self, n):
    for i in range(n):
      server._JOBS[f"job-{i}"] = {"status": "running"}

  def test_eligibility_requires_low_tier_and_threshold(self):
    self.assertFalse(server.commandcode_overflow_eligible(self.job))
    self._seed_running(3)
    self.assertTrue(server.commandcode_overflow_eligible(self.job))
    self.assertFalse(server.commandcode_overflow_eligible(self.job, {"selected": {"hostId": "swac", "immediate": True}}))
    high = {**self.job, "jobSpec": {"kind": "llama.cpp-chat", "payload": {
      "messages": [{"role": "user", "content": "Write a Python function that sorts"}]}}}
    self.assertFalse(server.commandcode_overflow_eligible(high))
    self.assertFalse(server.commandcode_overflow_eligible(
      {**self.job, "sessionAffinityId": "a" * 64}))
    self.assertFalse(server.commandcode_overflow_eligible(
      {**self.job, "targetHostId": "swac"}))

  def test_executor_falls_back_to_next_model(self):
    calls = []

    class Resp:
      def __enter__(self): return self
      def __exit__(self, *a): return False
      def read(self): return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def fake_urlopen(req, timeout=None):
      calls.append(json.loads(req.data))
      if len(calls) <= 2:
        raise HTTPError(req.full_url, 429, "rate limited", {}, None)
      return Resp()

    job = {**self.job, "runtimeName": "commandcode",
           "jobSpec": {**self.job["jobSpec"], "kind": "commandcode-chat"}}
    with patch.object(server, "urlopen", side_effect=fake_urlopen):
      result = server.execute_commandcode_job(job, {})
    self.assertEqual(result["commandcodeModel"], server.COMMANDCODE_DEFAULT_MODELS[2])
    self.assertEqual(calls[0]["reasoning_effort"], "max")
    self.assertNotIn("reasoning_effort", calls[1])
    self.assertEqual(calls[2]["reasoning_effort"], "high")
    recent = server.queue_view()["recentOffloads"][0]
    self.assertEqual(recent["model"], result["commandcodeModel"])
    self.assertEqual(recent["status"], "success")

  def test_executor_uses_effort_models_for_effort_overflow(self):
    class Resp:
      def __enter__(self): return self
      def __exit__(self, *a): return False
      def read(self):
        return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    table = {
      "commandcodeOverflow": {
        "models": ["free-a", "free-b"], "efforts": ["xhigh"],
        "effortModels": ["deepseek/deepseek-v4.1-flash"], "threshold": 3},
    }
    bodies = []
    def fake_urlopen(req, timeout=None):
      bodies.append(json.loads(req.data))
      return Resp()

    job = {**self.job, "runtimeName": "commandcode",
           "jobSpec": {**self.job["jobSpec"], "kind": "commandcode-chat"}}
    with patch.object(server, "routing_config", return_value=table), \
         patch.object(server, "urlopen", side_effect=fake_urlopen):
      effort_job = {**job, "externalOverflowBackend": "commandcode"}
      result = server.execute_commandcode_job(effort_job, {})
      self.assertEqual(result["commandcodeModel"], "deepseek/deepseek-v4.1-flash")
      # Effort-routed DeepSeek asks CommandCode for high reasoning effort.
      self.assertEqual(bodies[-1].get("reasoning_effort"), "high")
      result = server.execute_commandcode_job(job, {})
      self.assertEqual(result["commandcodeModel"], "free-a")

  def test_failure_failover_uses_effort_model_and_preserves_tools(self):
    class Resp:
      def __enter__(self): return self
      def __exit__(self, *a): return False
      def read(self):
        return json.dumps({"choices": [{"message": {"content": "", "tool_calls": [
          {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        ]}}]}).encode()

    table = {
      "commandcodeOverflow": {
        "models": ["free-a"], "efforts": ["xhigh"],
        "effortModels": ["deepseek/deepseek-v4.1-flash"], "threshold": 3,
      },
    }
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    bodies = []

    def fake_urlopen(req, timeout=None):
      bodies.append(json.loads(req.data))
      return Resp()

    job = {
      **self.job,
      "runtimeName": "commandcode",
      "failureFailoverBackend": "commandcode",
      "jobSpec": {
        "kind": "commandcode-chat",
        "payload": {
          **self.job["jobSpec"]["payload"],
          "tools": tools,
          "tool_choice": "auto",
        },
      },
    }
    with patch.object(server, "routing_config", return_value=table), \
         patch.object(server, "urlopen", side_effect=fake_urlopen):
      result = server.execute_commandcode_job(job, {})

    self.assertEqual(result["commandcodeModel"], "deepseek/deepseek-v4.1-flash")
    self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
    self.assertEqual(bodies[0]["model"], "deepseek/deepseek-v4.1-flash")
    self.assertEqual(bodies[0]["tools"], tools)
    self.assertEqual(bodies[0]["tool_choice"], "auto")

  def test_executor_requires_key(self):
    with patch.dict(os.environ, {"GPU_HOUSEKEEPER_COMMANDCODE_API_KEY": ""}, clear=False):
      with self.assertRaises(RuntimeError):
        server.execute_commandcode_job(self.job, {})

  def test_recent_offload_records_started_and_finished_at(self):
    server.record_commandcode_offload(
      {"remoteJobId": "job-x", "startedAt": "2026-12-25T20:00:00Z",
       "finishedAt": "2026-12-25T20:00:02Z", "executionSeconds": 1.5},
      "reflection/beam-contributor:free", "success")
    recent = server.queue_view()["recentOffloads"][0]
    self.assertEqual(recent["startedAt"], "2026-12-25T20:00:00Z")
    self.assertEqual(recent["finishedAt"], "2026-12-25T20:00:02Z")

  def test_recent_offloads_expire_after_ttl(self):
    now = time.time()
    server._RECENT_OFFLOADS.append({
      "jobId": "job-stale", "model": "", "status": "success", "seconds": 1.0,
      "finishedAt": server.utc_now_iso(), "finishedEpoch": now - 3600})
    server._RECENT_OFFLOADS.append({
      "jobId": "job-fresh", "model": "", "status": "success", "seconds": 1.0,
      "finishedAt": server.utc_now_iso(), "finishedEpoch": now})
    ids = [entry["jobId"] for entry in server.queue_view()["recentOffloads"]]
    self.assertEqual(ids, ["job-fresh"])


def codex_sse_response(response: dict) -> str:
  """A Codex responses SSE stream ending in response.completed."""
  return (
    "event: response.created\n"
    'data: {"type":"response.created","response":{}}\n\n'
    "event: response.output_text.delta\n"
    f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': ''})}\n\n"
    "event: response.completed\n"
    f"data: {json.dumps({'type': 'response.completed', 'response': response})}\n\n"
  )


class CodexOverflowTests(unittest.TestCase):
  def setUp(self):
    self.addCleanup(server._RECENT_OFFLOADS.clear)
    self.env = patch.dict(os.environ, {
      "GPU_HOUSEKEEPER_QUEUE_WAIT_EXTERNAL_OVERFLOW_SEC": "120",
    })
    self.env.start()
    server._JOBS.clear()
    self.credentials = patch.object(server, "codex_credentials", return_value={
      "accessToken": "access-token", "refreshToken": "refresh-token", "accountId": "acct-123",
    })
    self.credentials.start()
    self.job = {
      "remoteJobId": "codex-overflow-1", "status": "queued", "runtimeName": "llm",
      "modelRoutingName": "llm", "submittedEpoch": time.time() - 130,
      "jobSpec": {"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "Explain this"}],
        "reasoning_effort": "high", "max_tokens": 64}},
    }

  def tearDown(self):
    self.env.stop()
    self.credentials.stop()
    server._JOBS.clear()

  def test_eligibility_requires_high_effort_and_queue_wait(self):
    server._JOBS[self.job["remoteJobId"]] = self.job
    ids = {job["remoteJobId"] for job in server.external_overflow_eligible_jobs()}
    self.assertEqual(ids, {self.job["remoteJobId"]})
    variants = {
      "low": {**self.job, "remoteJobId": "low", "jobSpec": {"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "Explain this"}],
        "reasoning_effort": "low"}}},
      "young": {**self.job, "remoteJobId": "young", "submittedEpoch": time.time() - 10},
      "fwd": {**self.job, "remoteJobId": "fwd", "forwarded": True},
      "pin": {**self.job, "remoteJobId": "pin", "targetHostId": "swac"},
      "no-effort": {**self.job, "remoteJobId": "no-effort", "jobSpec": {"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "Explain this"}]}}},
      "comfy": {**self.job, "remoteJobId": "comfy", "runtimeName": "comfyui",
                "jobSpec": {"kind": "comfyui", "payload": {"messages": []}}},
    }
    server._JOBS.update(variants)
    ids = {job["remoteJobId"] for job in server.external_overflow_eligible_jobs()}
    self.assertEqual(ids, {self.job["remoteJobId"], "low"})
    server._JOBS.pop(self.job["remoteJobId"], None)
    ids = {job["remoteJobId"] for job in server.external_overflow_eligible_jobs()}
    self.assertEqual(ids, {"low"})

  def _jwt_with_exp(self, exp):
    import base64
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode("utf-8")).decode("ascii")
    return f"header.{payload}.sig"

  def test_codex_auth_available_rejects_expired_token(self):
    # A stale access token must not count as available: the host would
    # execute locally and fail with 403 instead of forwarding to a peer
    # whose key is still valid.
    with patch.object(server, "codex_credentials", return_value={
      "accessToken": self._jwt_with_exp(time.time() - 300)}), \
         patch.object(server, "read_codex_auth_file", return_value={
           "tokens": {"access_token": self._jwt_with_exp(time.time() - 300)}}):
      self.assertFalse(server.codex_auth_available())

  def test_codex_auth_available_accepts_fresh_token(self):
    with patch.object(server, "codex_credentials", return_value={
      "accessToken": self._jwt_with_exp(time.time() + 3600)}), \
         patch.object(server, "read_codex_auth_file", return_value={
           "tokens": {"access_token": self._jwt_with_exp(time.time() + 3600)}}):
      self.assertTrue(server.codex_auth_available())

  def test_codex_auth_available_without_exp_claim_stays_available(self):
    with patch.object(server, "codex_credentials", return_value={
      "accessToken": "header.eyJhdWQiOiJ4In0.sig"}):
      self.assertTrue(server.codex_auth_available())

  def test_stale_codex_token_overflows_to_capable_peer(self):
    # End-to-end shape of the stale-key case: local auth is not usable,
    # so the flagged job is forwarded to a peer advertising codex capacity.
    flagged = {**self.job, "externalOverflow": True}
    server._JOBS[self.job["remoteJobId"]] = flagged
    target = {"hostId": "mriczo", "url": "http://mriczo:18886",
              "deviceId": "codex-overflow", "available": True, "immediate": True}
    forwarded = []
    def fake_forward(payload, job, route):
      forwarded.append((payload, job, route))
      job["status"] = "running"
      job["forwarded"] = True
      server._JOBS[job["remoteJobId"]] = job
      return {"accepted": True, "remoteJobId": job["remoteJobId"], "peerHostId": "mriczo"}
    with patch.object(server, "codex_auth_available", return_value=False), \
         patch.object(server, "codex_overflow_peer_target", return_value=target), \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job(self.job["remoteJobId"], {})
    self.assertTrue(taken)
    self.assertEqual(len(forwarded), 1)
    stored = server._JOBS[self.job["remoteJobId"]]
    self.assertTrue(stored["forwarded"])
    self.assertEqual(forwarded[0][1]["runtimeName"], "codex-overflow")

  def test_llm_low_effort_overflows_to_commandcode_free_tier(self):
    job = {
      "remoteJobId": "llm-low-free-1", "status": "queued",
      "runtimeName": "llama.cpp", "profileName": "qwen4",
      "llmPoolAlias": "llm", "requestedReasoningEffort": "low",
      "submittedEpoch": time.time() - 130,
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "model": "qwen4", "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low", "tools": [{"type": "function"}]}},
    }
    server._JOBS[job["remoteJobId"]] = {**job, "externalOverflow": True}
    dispatched = []
    with patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "execute_registered_job",
                      side_effect=lambda jid, reg: dispatched.append(jid)), \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job(job["remoteJobId"], {})
    self.assertTrue(taken)
    self.assertEqual(dispatched, [job["remoteJobId"]])
    stored = server._JOBS[job["remoteJobId"]]
    self.assertEqual(stored["runtimeName"], "commandcode")
    self.assertEqual(stored["jobSpec"]["kind"], "commandcode-chat")
    self.assertNotIn("externalOverflowBackend", stored)
    self.assertIn("free tier", stored["message"])

  def test_llm_low_effort_peer_forward_does_not_force_effort_model(self):
    job = {
      "remoteJobId": "llm-low-peer-free", "status": "queued",
      "runtimeName": "llama.cpp", "profileName": "qwen4",
      "llmPoolAlias": "llm", "requestedReasoningEffort": "low",
      "handleId": "llm-low-peer-handle", "submittedEpoch": time.time() - 130,
      "externalOverflow": True,
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {
        "model": "qwen4", "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low", "tools": [{"type": "function"}]}},
    }
    server._JOBS[job["remoteJobId"]] = job
    target = {"hostId": "mriczo", "url": "http://mriczo:18886",
              "deviceId": "commandcode", "runtimeName": "commandcode",
              "available": True, "immediate": True}
    captured = {}
    def fake_forward(_payload, forwarded_job, route):
      captured.update(forwarded_job)
      forwarded_job["forwarded"] = True
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True}
    with patch.object(server, "commandcode_enabled", return_value=False), \
         patch.object(server, "commandcode_overflow_peer_target", return_value=target), \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job(job["remoteJobId"], {})
    self.assertTrue(taken)
    self.assertEqual(captured["runtimeName"], "commandcode")
    self.assertNotIn("externalOverflowBackend", captured)

  def test_eligibility_reads_glimmer_chat_template_effort(self):
    job = {
      **self.job,
      "remoteJobId": "glimmer-nested-effort",
      "runtimeName": "glimmer",
      "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "messages": [{"role": "user", "content": "Explain this"}],
        "max_tokens": 64,
        "chat_template_kwargs": {"reasoning_effort": "xhigh"}}},
    }
    server._JOBS[job["remoteJobId"]] = job
    ids = {item["remoteJobId"] for item in server.external_overflow_eligible_jobs()}
    self.assertEqual(ids, {job["remoteJobId"]})

  def test_eligibility_overflows_glimmer_jobs_but_keeps_images_local(self):
    low = {
      **self.job,
      "remoteJobId": "glimmer-low",
      "runtimeName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain this"}],
        "chat_template_kwargs": {"reasoning_effort": "low"}}},
    }
    no_effort = {
      **self.job,
      "remoteJobId": "glimmer-plain",
      "runtimeName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain this"}]}},
    }
    image = {
      **self.job,
      "remoteJobId": "glimmer-image",
      "runtimeName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "messages": [{"role": "user", "content": [
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        ]}],
        "chat_template_kwargs": {"reasoning_effort": "xhigh"}}},
    }
    server._JOBS.update({
      low["remoteJobId"]: low, no_effort["remoteJobId"]: no_effort,
      image["remoteJobId"]: image})
    ids = {item["remoteJobId"] for item in server.external_overflow_eligible_jobs()}
    # Glimmer-routed jobs overflow to CommandCode regardless of effort.
    self.assertIn(low["remoteJobId"], ids)
    self.assertIn(no_effort["remoteJobId"], ids)
    self.assertNotIn(image["remoteJobId"], ids)

  def test_codex_executor_preserves_nested_glimmer_effort(self):
    job = {
      **self.job,
      "runtimeName": "glimmer",
      "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
        "messages": [{"role": "user", "content": "Explain this"}],
        "max_tokens": 64,
        "chat_template_kwargs": {"reasoning_effort": "xhigh"}}},
    }
    calls = []

    def fake_urlopen(req, timeout=None):
      calls.append(json.loads(req.data.decode("utf-8")))
      class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
          return codex_sse_response({
            "id": "resp-1", "model": "gpt-6-luna",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
          }).encode()
      return Resp()

    with patch.object(server, "urlopen", side_effect=fake_urlopen):
      result = server.execute_codex_overflow_job(job, {})
    self.assertEqual(result["choices"][0]["message"]["content"], "ok")
    self.assertEqual(calls[0]["reasoning"]["effort"], "xhigh")

  def test_sweep_flags_job_and_worker_rewrites_to_codex(self):
    server._JOBS[self.job["remoteJobId"]] = self.job
    re_dispatched = []
    with patch.object(server, "execute_registered_job",
                      side_effect=lambda job_id, _registry: re_dispatched.append(job_id)):
      flagged = server.external_overflow_sweep_once()
    self.assertEqual(flagged, [self.job["remoteJobId"]])
    with patch.object(server, "execute_registered_job",
                      side_effect=lambda job_id, _registry: re_dispatched.append(job_id)):
      taken = server.try_external_overflow_job(self.job["remoteJobId"], {})
    self.assertTrue(taken)
    self.assertEqual(re_dispatched, [self.job["remoteJobId"]])
    job = server._JOBS[self.job["remoteJobId"]]
    self.assertEqual(job["runtimeName"], "codex-overflow")
    self.assertEqual(job["jobSpec"]["kind"], "codex-overflow-chat")
    self.assertTrue(job["externalOverflowed"])
    self.assertNotIn("externalOverflow", job)
    event = server._JOB_REHOME_EVENTS.get(self.job["remoteJobId"])
    self.assertTrue(event is None or not event.is_set())

  def test_external_overflow_backend_partitions_efforts(self):
    table = {
      "externalOverflowEfforts": ["high", "xhigh", "medium"],
      "codexOverflow": {"model": "gpt-6-luna", "effort": "xhigh", "efforts": ["high"]},
      "commandcodeOverflow": {
        "models": [], "efforts": ["xhigh"],
        "effortModels": ["deepseek/deepseek-v4.1-flash"], "threshold": 3},
    }
    with patch.object(server, "routing_config", return_value=table):
      self.assertEqual(server.external_overflow_backend("high"), "codex")
      self.assertEqual(server.external_overflow_backend("xhigh"), "commandcode")
      # In the master gate but in neither partition: historical Codex target.
      self.assertEqual(server.external_overflow_backend("medium"), "codex")
      self.assertIsNone(server.external_overflow_backend("low"))
      self.assertTrue(server.external_overflow_eligible_effort("xhigh"))
      self.assertFalse(server.external_overflow_eligible_effort("low"))

  def _xhigh_job(self, job_id="xhigh-overflow-1"):
    return {
      "remoteJobId": job_id, "status": "queued", "runtimeName": "llm",
      "submittedEpoch": time.time() - 130,
      "jobSpec": {"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "Explain this"}],
        "reasoning_effort": "xhigh", "max_tokens": 64}},
    }

  def test_llm_pool_effort_split_wins_over_glimmer_placement(self):
    def llm_job(effort):
      return {
        "remoteJobId": f"llm-{effort}", "llmPoolAlias": "llm",
        "runtimeName": "glimmer", "profileName": "glimmer",
        "jobSpec": {"kind": "glimmer-chat", "payload": {
          "messages": [{"role": "user", "content": "Explain this"}],
          "chat_template_kwargs": {"reasoning_effort": effort}}},
      }
    # llm pool high -> Codex Luna xhigh, even when the pool placed it on glimmer.
    self.assertEqual(server.external_overflow_backend_for_job(llm_job("high")), "codex")
    # llm pool xhigh -> CommandCode DeepSeek high.
    self.assertEqual(server.external_overflow_backend_for_job(llm_job("xhigh")), "commandcode")
    # glimmer-direct high (no llm pool origin) -> CommandCode DeepSeek.
    glimmer_high = {
      "runtimeName": "glimmer", "profileName": "glimmer",
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain this"}],
        "chat_template_kwargs": {"reasoning_effort": "high"}}},
    }
    self.assertEqual(server.external_overflow_backend_for_job(glimmer_high), "commandcode")

  def test_glimmer_direct_job_overflows_to_commandcode_without_effort(self):
    job = {
      "remoteJobId": "glimmer-direct-1", "status": "queued",
      "runtimeName": "glimmer", "profileName": "glimmer",
      "submittedEpoch": time.time() - 130,
      "jobSpec": {"kind": "glimmer-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain this"}]}},
    }
    self.assertEqual(server.external_overflow_backend_for_job(job), "commandcode")
    server._JOBS[job["remoteJobId"]] = job
    eligible = [item["remoteJobId"] for item in server.external_overflow_eligible_jobs()]
    self.assertIn(job["remoteJobId"], eligible)

    server._JOBS[job["remoteJobId"]] = {**job, "externalOverflow": True}
    dispatched = []
    with patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "execute_registered_job",
                      side_effect=lambda job_id, _registry: dispatched.append(job_id)), \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job(job["remoteJobId"], {})
    self.assertTrue(taken)
    self.assertEqual(dispatched, [job["remoteJobId"]])
    rewritten = server._JOBS[job["remoteJobId"]]
    self.assertEqual(rewritten["runtimeName"], "commandcode")
    self.assertEqual(rewritten["jobSpec"]["kind"], "commandcode-chat")
    self.assertEqual(rewritten.get("externalOverflowBackend"), "commandcode")

  def test_try_overflow_rewrites_xhigh_to_commandcode(self):
    server._JOBS["xhigh-overflow-1"] = {**self._xhigh_job(), "externalOverflow": True}
    re_dispatched = []
    lock_free_at_dispatch = []

    def fake_execute(job_id, _registry):
      # try_external_overflow_job must not hold _LOCK while dispatching:
      # execute_registered_job acquires it immediately, and a non-reentrant
      # Lock would deadlock the whole Housekeeper.
      acquired = server._LOCK.acquire(timeout=1)
      lock_free_at_dispatch.append(acquired)
      if acquired:
        server._LOCK.release()
      re_dispatched.append(job_id)

    with patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "execute_registered_job", side_effect=fake_execute), \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job("xhigh-overflow-1", {})
    self.assertTrue(taken)
    self.assertEqual(lock_free_at_dispatch, [True])
    self.assertEqual(re_dispatched, ["xhigh-overflow-1"])
    job = server._JOBS["xhigh-overflow-1"]
    self.assertEqual(job["runtimeName"], "commandcode")
    self.assertEqual(job["jobSpec"]["kind"], "commandcode-chat")
    self.assertEqual(job.get("externalOverflowBackend"), "commandcode")
    self.assertTrue(job["externalOverflowed"])
    self.assertNotIn("externalOverflow", job)

  def test_try_overflow_xhigh_leaves_job_queued_when_commandcode_disabled(self):
    server._JOBS["xhigh-overflow-2"] = {**self._xhigh_job("xhigh-overflow-2"), "externalOverflow": True}
    with patch.object(server, "commandcode_enabled", return_value=False), \
         patch.object(server, "execute_registered_job") as execute:
      taken = server.try_external_overflow_job("xhigh-overflow-2", {})
    self.assertFalse(taken)
    execute.assert_not_called()
    job = server._JOBS["xhigh-overflow-2"]
    self.assertEqual(job["status"], "queued")
    self.assertEqual(job["runtimeName"], "llm")
    self.assertNotIn("externalOverflowed", job)

  def test_try_overflow_rejects_unflagged_or_running_job(self):
    server._JOBS["plain"] = {**self.job, "remoteJobId": "plain"}
    self.assertFalse(server.try_external_overflow_job("plain", {}))
    flagged = {**self.job, "remoteJobId": "flagged", "externalOverflow": True, "status": "running"}
    server._JOBS["flagged"] = flagged
    self.assertFalse(server.try_external_overflow_job("flagged", {}))
    self.assertNotIn("externalOverflow", server._JOBS["flagged"])

  def test_executor_posts_codex_request_with_xhigh_and_streaming(self):
    captured = {}

    class Resp:
      def __enter__(self): return self
      def __exit__(self, *a): return False
      def read(self):
        return codex_sse_response({
          "id": "resp-1", "model": "gpt-6-luna",
          "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
          "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }).encode()

    def fake_urlopen(req, timeout=None):
      captured["url"] = req.full_url
      captured["headers"] = {key.lower(): value for key, value in req.headers.items()}
      captured["body"] = json.loads(req.data)
      return Resp()

    job = {**self.job, "runtimeName": "codex-overflow",
           "jobSpec": {**self.job["jobSpec"], "kind": "codex-overflow-chat"}}
    with patch.object(server, "urlopen", side_effect=fake_urlopen):
      result = server.execute_codex_overflow_job(job, {})
    self.assertEqual(captured["url"], "https://chatgpt.com/backend-api/codex/responses")
    self.assertEqual(captured["headers"]["authorization"], "Bearer access-token")
    self.assertEqual(captured["headers"]["chatgpt-account-id"], "acct-123")
    self.assertEqual(captured["body"]["model"], "gpt-6-luna")
    self.assertEqual(captured["body"]["reasoning"], {"effort": "xhigh", "summary": "auto"})
    self.assertTrue(captured["body"]["stream"])
    self.assertNotIn("service_tier", captured["body"])
    self.assertEqual(captured["body"]["store"], False)
    self.assertEqual(captured["body"]["input"], [{"role": "user", "content": "Explain this"}])
    self.assertEqual(result["choices"][0]["message"]["content"], "ok")
    self.assertTrue(result["codexOverflow"])
    recent = server.queue_view()["recentOffloads"][0]
    self.assertEqual(recent["provider"], "codex")
    self.assertEqual(recent["status"], "success")

  def test_executor_returns_partial_text_for_incomplete_stream(self):
    class Resp:
      def __enter__(self): return self
      def __exit__(self, *a): return False
      def read(self):
        return (
          "event: response.incomplete\n"
          "data: " + json.dumps({"type": "response.incomplete", "response": {
            "id": "resp-2", "model": "gpt-6-luna",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "partial"}]}],
            "usage": {"input_tokens": 17, "output_tokens": 2048, "total_tokens": 2065},
          }}) + "\n\n"
        ).encode()

    def fake_urlopen(req, timeout=None):
      return Resp()

    job = {**self.job, "runtimeName": "codex-overflow",
           "jobSpec": {**self.job["jobSpec"], "kind": "codex-overflow-chat"}}
    with patch.object(server, "urlopen", side_effect=fake_urlopen):
      result = server.execute_codex_overflow_job(job, {})
    self.assertEqual(result["choices"][0]["message"]["content"], "partial")
    self.assertEqual(result["choices"][0]["finish_reason"], "length")
    self.assertTrue(result["codexOverflow"])
    recent = server.queue_view()["recentOffloads"][0]
    self.assertEqual(recent["status"], "success")

  def test_executor_refreshes_token_on_401(self):
    class Resp:
      def __enter__(self): return self
      def __exit__(self, *a): return False
      def read(self):
        return codex_sse_response({
          "id": "resp-1", "model": "gpt-6-luna",
          "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        }).encode()

    calls = []

    def fake_urlopen(req, timeout=None):
      calls.append(req.full_url)
      if len(calls) == 1:
        raise HTTPError(req.full_url, 401, "unauthorized", {}, None)
      return Resp()

    job = {**self.job, "runtimeName": "codex-overflow",
           "jobSpec": {**self.job["jobSpec"], "kind": "codex-overflow-chat"}}
    with patch.object(server, "urlopen", side_effect=fake_urlopen), \
         patch.object(server, "refresh_codex_credentials",
                      return_value={"accessToken": "new-token", "refreshToken": "rt", "accountId": "acct-123"}):
      result = server.execute_codex_overflow_job(job, {})
    self.assertEqual(len(calls), 2)
    self.assertEqual(result["choices"][0]["message"]["content"], "ok")
    recent = server.queue_view()["recentOffloads"][0]
    self.assertEqual(recent["status"], "success")

  def test_executor_requires_codex_auth(self):
    with patch.object(server, "codex_credentials", return_value={}):
      with self.assertRaises(RuntimeError):
        server.execute_codex_overflow_job(self.job, {})

  def test_persist_refreshed_tokens_falls_back_to_in_place_write_on_bind_mount(self):
    # The compose Codex mount is a single file; rename over the mount point
    # fails with EBUSY, so refreshed tokens must still land in the file.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
      path = pathlib.Path(tmp) / "auth.json"
      path.write_text(json.dumps({"tokens": {"access_token": "old", "refresh_token": "rt"}}))
      with patch.object(server, "codex_overflow_config", return_value={"authFile": str(path)}), \
           patch.object(server.os, "replace", side_effect=OSError(16, "Device or resource busy")):
        server._persist_refreshed_codex_tokens({"access_token": "new", "refresh_token": "rt2"})
      written = json.loads(path.read_text())
      self.assertEqual(written["tokens"]["access_token"], "new")
      self.assertEqual(written["tokens"]["refresh_token"], "rt2")
      self.assertIn("last_refresh", written)

  def test_try_overflow_forwards_to_codex_capable_peer_without_local_auth(self):
    flagged = {**self.job, "externalOverflow": True}
    server._JOBS[self.job["remoteJobId"]] = flagged
    target = {"hostId": "mriczo", "url": "http://mriczo:18886",
              "deviceId": "codex-overflow", "available": True, "immediate": True}
    forwarded = []
    def fake_forward(payload, job, route):
      forwarded.append((payload, job, route))
      job["status"] = "running"
      job["forwarded"] = True
      server._JOBS[job["remoteJobId"]] = job
      return {"accepted": True, "remoteJobId": job["remoteJobId"], "peerHostId": "mriczo"}
    with patch.object(server, "codex_credentials", return_value={}), \
         patch.object(server, "codex_overflow_peer_target", return_value=target) as pick, \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward) as forward, \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job(self.job["remoteJobId"], {})
    self.assertTrue(taken)
    pick.assert_called_once()
    forward.assert_called_once()
    _payload, forwarded_job, route = forwarded[0]
    self.assertEqual(forwarded_job["runtimeName"], "codex-overflow")
    self.assertEqual(forwarded_job["deviceId"], "codex-overflow")
    self.assertEqual(forwarded_job["jobSpec"]["kind"], "codex-overflow-chat")
    self.assertEqual(forwarded_job["profileName"], "gpt-6-luna")
    self.assertEqual(route["selected"], target)
    self.assertEqual(route["selectionPolicy"], "codex-overflow")
    stored = server._JOBS[self.job["remoteJobId"]]
    self.assertTrue(stored["forwarded"])
    self.assertNotIn("externalOverflow", stored)

  def test_try_overflow_without_capable_peer_clears_flag_and_waits(self):
    flagged = {**self.job, "externalOverflow": True}
    server._JOBS[self.job["remoteJobId"]] = flagged
    with patch.object(server, "codex_credentials", return_value={}), \
         patch.object(server, "codex_overflow_peer_target", return_value={}), \
         patch.object(server, "forward_job_to_peer") as forward:
      taken = server.try_external_overflow_job(self.job["remoteJobId"], {})
    self.assertFalse(taken)
    forward.assert_not_called()
    self.assertNotIn("externalOverflow", server._JOBS[self.job["remoteJobId"]])
    self.assertEqual(server._JOBS[self.job["remoteJobId"]]["status"], "queued")

  def test_submit_accepts_forwarded_codex_overflow_only_with_auth(self):
    payload = {
      "handleId": "forwarded-codex-1",
      "runtimeName": "codex-overflow",
      "profileName": "gpt-6-luna",
      "jobSpec": {"kind": "codex-overflow-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain this"}],
        "reasoning_effort": "xhigh", "max_tokens": 64}},
      "routing": {"originHostId": "swac", "forwardDepth": 1, "visitedHosts": ["swac"]},
    }
    with patch.object(server, "persist_durable_job"):
      result = server.submit_job(payload, {}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertFalse(result["forwarded"])
    self.assertEqual(result["route"]["selectionPolicy"], "codex-overflow")
    stored = server._JOBS[result["remoteJobId"]]
    self.assertEqual(stored["runtimeName"], "codex-overflow")
    self.assertEqual(stored["deviceId"], "codex-overflow")
    self.assertEqual(stored["jobSpec"]["kind"], "codex-overflow-chat")
    with patch.object(server, "codex_credentials", return_value={}), \
         patch.object(server, "persist_durable_job"):
      rejected = server.submit_job({**payload, "handleId": "forwarded-codex-2"}, {}, "macstudio")
    self.assertFalse(rejected["accepted"])
    self.assertIn("no Codex credentials", rejected["error"])


class HousekeeperDsmlNormalizationTests(unittest.TestCase):
  @staticmethod
  def tools():
    return [
      {
        "type": "function",
        "function": {
          "name": "bash",
          "parameters": {
            "type": "object",
            "properties": {
              "description": {"type": "string"},
              "command": {"type": "string"},
              "timeout_ms": {"type": "integer"},
              "wait": {"type": "boolean"},
            },
          },
        },
      },
      {
        "type": "function",
        "function": {
          "name": "job_output",
          "parameters": {
            "type": "object",
            "properties": {
              "job_id": {"type": "string"},
              "wait": {"type": "boolean"},
              "timeout_ms": {"type": "integer"},
            },
          },
        },
      },
    ]

  @staticmethod
  def bash_block(command="echo hi\n echo bye"):
    return (
      '<｜DSML｜ calls>\n'
      '<｜DSML｜ invoke name="bash">\n'
      '<｜DSML｜ parameter name="description" string="true">Run a check</｜DSML｜ parameter>\n'
      f'<｜DSML｜ parameter name="command" string="true">{command}</｜DSML｜ parameter>\n'
      '<｜DSML｜ parameter name="timeout_ms" string="false">180000.0</｜DSML｜ parameter>\n'
      '<｜DSML｜ parameter name="wait" string="false">true</｜DSML｜ parameter>\n'
      '</｜DSML｜ invoke>\n'
      '</｜DSML｜ calls>'
    )

  @staticmethod
  def two_call_block():
    return (
      '<｜DSML｜ calls>\n'
      '<｜DSML｜ invoke name="job_output">\n'
      '<｜DSML｜ parameter name="job_id" string="true">bash-123</｜DSML｜ parameter>\n'
      '<｜DSML｜ parameter name="wait" string="false">true</｜DSML｜ parameter>\n'
      '</｜DSML｜ invoke>\n'
      '<｜DSML｜ invoke name="bash">\n'
      '<｜DSML｜ parameter name="description" string="true">Follow up</｜DSML｜ parameter>\n'
      '<｜DSML｜ parameter name="command" string="true">ls</｜DSML｜ parameter>\n'
      '</｜DSML｜ invoke>\n'
      '</｜DSML｜ calls>'
    )

  def test_normalizes_dsml_text_into_typed_bash_tool_call(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    message = {"role": "assistant", "content": self.bash_block()}
    self.assertTrue(server.normalize_dsml_message(message, schemas))
    self.assertEqual(message["content"], "")
    self.assertEqual(len(message["tool_calls"]), 1)
    call = message["tool_calls"][0]
    self.assertTrue(call["id"].startswith("call_"))
    self.assertEqual(call["type"], "function")
    self.assertEqual(call["function"]["name"], "bash")
    arguments = json.loads(call["function"]["arguments"])
    self.assertEqual(arguments, {
      "description": "Run a check",
      "command": "echo hi\n echo bye",
      "timeout_ms": 180000,
      "wait": True,
    })
    self.assertIs(arguments["wait"], True)
    self.assertIsInstance(arguments["timeout_ms"], int)

  def test_normalizes_dsml_after_prose_and_preserves_prose(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    message = {
      "role": "assistant",
      "content": "Both accepted. Waiting\n\n" + self.bash_block(),
    }
    self.assertTrue(server.normalize_dsml_message(message, schemas))
    self.assertEqual(message["content"], "Both accepted. Waiting")
    self.assertEqual(len(message["tool_calls"]), 1)
    self.assertNotIn("DSML", json.dumps(message["tool_calls"]))

  def test_normalizes_multiple_invokes_and_keeps_existing_tool_calls(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    existing = {
      "id": "native-call",
      "type": "function",
      "function": {"name": "job_output", "arguments": "{\"job_id\":\"old\"}"},
    }
    message = {
      "role": "assistant",
      "content": self.two_call_block(),
      "tool_calls": [existing],
    }
    self.assertTrue(server.normalize_dsml_message(message, schemas))
    self.assertEqual(message["content"], "")
    self.assertEqual(len(message["tool_calls"]), 3)
    self.assertEqual(message["tool_calls"][0]["id"], "native-call")
    restored = [
      {
        "name": call["function"]["name"],
        "arguments": json.loads(call["function"]["arguments"]),
      }
      for call in message["tool_calls"][1:]
    ]
    self.assertEqual(restored, [
      {"name": "job_output", "arguments": {"job_id": "bash-123", "wait": True}},
      {"name": "bash", "arguments": {"description": "Follow up", "command": "ls"}},
    ])

  def test_unknown_dsml_tool_or_empty_schema_is_left_as_text(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    unknown = (
      '<｜DSML｜ calls>\n'
      '<｜DSML｜ invoke name="not_offered">\n'
      '<｜DSML｜ parameter name="x" string="true">1</｜DSML｜ parameter>\n'
      '</｜DSML｜ invoke>\n'
      '</｜DSML｜ calls>'
    )
    message = {"role": "assistant", "content": unknown}
    self.assertFalse(server.normalize_dsml_message(message, schemas))
    self.assertEqual(message["content"], unknown)
    self.assertNotIn("tool_calls", message)
    self.assertFalse(server.normalize_dsml_message({"content": self.bash_block()}, {}))

  def test_final_response_normalization_uses_job_tools(self):
    job = {
      "jobSpec": {
        "kind": "commandcode-chat",
        "payload": {"tools": self.tools()},
      }
    }
    result = {
      "id": "chatcmpl-1",
      "commandcodeModel": "deepseek/deepseek-v4.1-flash",
      "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": self.bash_block()},
        "finish_reason": "stop",
      }],
    }
    normalized = server.normalize_chat_result_dsml(result, job)
    self.assertIs(normalized, result)
    self.assertEqual(result["commandcodeModel"], "deepseek/deepseek-v4.1-flash")
    self.assertEqual(result["choices"][0]["message"]["content"], "")
    self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
    self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")

  def test_streaming_normalizer_streams_prose_and_emits_tool_call(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    def event(delta, finish=None):
      payload = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "glimmer",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
      }
      return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
    block = self.bash_block()
    lines = [
      event({"reasoning_content": "thinking"}),
      event({"content": "Both accepted. Waiting\n\n"}),
      event({"content": "<"}),
      event({"content": block[1:120]}),
      event({"content": block[120:]}),
      event({"content": "", "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
      event({}, "stop"),
      "data: [DONE]\n\n",
    ]
    chunks = []
    result = server.openai_stream_response(
      io.BytesIO("".join(lines).encode()), chunks.append, "llama.cpp", tool_schemas=schemas
    )
    message = result["choices"][0]["message"]
    self.assertEqual(message["reasoning_content"], "thinking")
    self.assertEqual(message["content"], "Both accepted. Waiting\n\n")
    self.assertEqual(len(message["tool_calls"]), 1)
    arguments = json.loads(message["tool_calls"][0]["function"]["arguments"])
    self.assertEqual(arguments["command"], "echo hi\n echo bye")
    self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
    self.assertNotIn("DSML", json.dumps(chunks))
    streamed_content = "".join(
      item.get("delta", {}).get("content", "")
      for chunk in chunks
      for item in chunk.get("choices", [])
    )
    self.assertEqual(streamed_content, message["content"])
    tool_chunks = [
      chunk for chunk in chunks
      if any(item.get("delta", {}).get("tool_calls") for item in chunk.get("choices", []))
    ]
    self.assertEqual(len(tool_chunks), 1)

  def test_streaming_normalizer_supports_multiple_tool_calls_and_flush(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    def event(delta, finish=None):
      return "data: " + json.dumps({
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "glimmer",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
      }, ensure_ascii=False) + "\n\n"
    lines = [
      event({"content": self.two_call_block()}),
      event({}, "stop"),
      "data: [DONE]\n\n",
    ]
    result = server.openai_stream_response(
      io.BytesIO("".join(lines).encode()), lambda _chunk: None, "llama.cpp", tool_schemas=schemas
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    self.assertEqual([call["function"]["name"] for call in tool_calls], ["job_output", "bash"])

  def test_streaming_without_dsml_is_preserved(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    def event(delta, finish=None):
      return "data: " + json.dumps({
        "id": "chatcmpl-plain",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "glimmer",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
      }, ensure_ascii=False) + "\n\n"
    lines = [
      event({"content": "normal answer"}),
      event({}, "stop"),
      "data: [DONE]\n\n",
    ]
    chunks = []
    result = server.openai_stream_response(
      io.BytesIO("".join(lines).encode()), chunks.append, "llama.cpp", tool_schemas=schemas
    )
    self.assertEqual(result["choices"][0]["message"]["content"], "normal answer")
    self.assertEqual(result["choices"][0]["finish_reason"], "stop")
    self.assertTrue(any(
      item.get("delta", {}).get("content") == "normal answer"
      for chunk in chunks for item in chunk.get("choices", [])
    ))

  @staticmethod
  def atem_block(command="echo hi\n echo bye"):
    return (
      '<atem:function_calls>\n'
      '<atem:invoke name="bash">\n'
      '<atem:parameter name="command">' + command + '</atem:parameter>\n'
      '<atem:parameter name="description">Check blood help &amp; cache</atem:parameter>\n'
      '<atem:parameter name="timeout_ms">180000</atem:parameter>\n'
      '<atem:parameter name="wait">true</atem:parameter>\n'
      '</atem:invoke>\n'
      '</atem:function_calls>'
    )

  def test_normalizes_atem_plaintext_tool_block_from_glimmer_content(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    message = {"role": "assistant", "content": self.atem_block()}
    self.assertTrue(server.normalize_dsml_message(message, schemas))
    self.assertEqual(message["content"], "")
    self.assertEqual(len(message["tool_calls"]), 1)
    call = message["tool_calls"][0]
    self.assertEqual(call["function"]["name"], "bash")
    self.assertEqual(json.loads(call["function"]["arguments"]), {
      "command": "echo hi\n echo bye",
      "description": "Check blood help & cache",
      "timeout_ms": 180000,
      "wait": True,
    })
    self.assertNotIn("atem:", json.dumps(message["tool_calls"]))

  def test_atem_final_response_sets_tool_calls_finish_reason(self):
    job = {"jobSpec": {"kind": "llm-chat", "payload": {"tools": self.tools()}}}
    result = {
      "id": "chatcmpl-atem",
      "choices": [{
        "index": 0,
        "message": {
          "role": "assistant",
          "content": self.atem_block(),
          "reasoning_content": "Try env var guess",
        },
        "finish_reason": "stop",
      }],
    }
    normalized = server.normalize_chat_result_dsml(result, job)
    self.assertIs(normalized, result)
    message = result["choices"][0]["message"]
    self.assertEqual(message["content"], "")
    self.assertEqual(message["reasoning_content"], "Try env var guess")
    self.assertEqual(message["tool_calls"][0]["function"]["name"], "bash")
    self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")

  def test_atem_unknown_tool_is_left_as_text(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    unknown = self.atem_block().replace('name="bash"', 'name="not_offered"')
    message = {"role": "assistant", "content": unknown}
    self.assertFalse(server.normalize_dsml_message(message, schemas))
    self.assertEqual(message["content"], unknown)
    self.assertNotIn("tool_calls", message)

  def test_streaming_normalizer_handles_split_atem_tool_call(self):
    schemas = server.dsml_tool_schemas_from_tools(self.tools())
    def event(delta, finish=None):
      return "data: " + json.dumps({
        "id": "chatcmpl-atem-stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "muse-glimmer",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
      }, ensure_ascii=False) + "\n\n"
    block = self.atem_block()
    cut = block.index("atem:invoke")
    lines = [
      event({"reasoning_content": "Try env var guess"}),
      event({"content": "Try run\n\n<"}),
      event({"content": block[1:cut]}),
      event({"content": block[cut:]}),
      event({}, "stop"),
      "data: [DONE]\n\n",
    ]
    chunks = []
    result = server.openai_stream_response(
      io.BytesIO("".join(lines).encode()), chunks.append, "Strata", tool_schemas=schemas
    )
    message = result["choices"][0]["message"]
    self.assertEqual(message["content"], "Try run\n\n")
    self.assertEqual(message["tool_calls"][0]["function"]["name"], "bash")
    self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
    self.assertNotIn("atem:", json.dumps(chunks))
    streamed_content = "".join(
      item.get("delta", {}).get("content", "")
      for chunk in chunks
      for item in chunk.get("choices", [])
    )
    self.assertEqual(streamed_content, message["content"])

  def test_llama_cpp_request_normalizes_nonstream_and_stream_responses(self):
    block = self.bash_block()
    class Provider(server.BaseHTTPRequestHandler):
      streaming = False

      def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        if self.streaming:
          self.send_header("Content-Type", "text/event-stream")
          self.end_headers()
          chunks = [
            {"choices": [{"index": 0, "delta": {"content": "prose\n\n<"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": block[1:90]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": block[90:]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
          ]
          for chunk in chunks:
            self.wfile.write((
              "data: " + json.dumps({
                "id": "chatcmpl-llama",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "glimmer",
                **chunk,
              }, ensure_ascii=False) + "\n\n"
            ).encode())
          self.wfile.write(b"data: [DONE]\n\n")
          return
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
          "id": "chatcmpl-llama",
          "object": "chat.completion",
          "created": 1,
          "model": "glimmer",
          "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": block},
            "finish_reason": "stop",
          }],
        }, ensure_ascii=False).encode())

      def log_message(self, _format, *_args):
        pass

    with server.ThreadingHTTPServer(("127.0.0.1", 0), Provider) as provider:
      thread = threading.Thread(target=provider.serve_forever, daemon=True)
      thread.start()
      try:
        with patch.object(
          server, "llama_cpp_runtime_url",
          return_value=f"http://127.0.0.1:{provider.server_port}"
        ):
          result = server.request_llama_cpp_json(
            "/v1/chat/completions",
            {"model": "glimmer", "messages": [], "tools": self.tools(), "stream": False},
            runtime_entry={"containerName": "glimmer"},
          )
          self.assertEqual(result["choices"][0]["message"]["content"], "")
          self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
          self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")

          Provider.streaming = True
          chunks = []
          previous_on_chunk = getattr(server._JOB_CONTEXT, "on_chunk", None)
          server._JOB_CONTEXT.on_chunk = chunks.append
          try:
            streamed = server.request_llama_cpp_json(
              "/v1/chat/completions",
              {"model": "glimmer", "messages": [], "tools": self.tools(), "stream": True},
              runtime_entry={"containerName": "glimmer"},
            )
          finally:
            server._JOB_CONTEXT.on_chunk = previous_on_chunk
          self.assertEqual(streamed["choices"][0]["message"]["content"], "prose\n\n")
          self.assertEqual(streamed["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
          self.assertEqual(streamed["choices"][0]["finish_reason"], "tool_calls")
          self.assertEqual(len(chunks), 3)
          self.assertFalse(any("DSML" in json.dumps(chunk) for chunk in chunks))
      finally:
        provider.shutdown()
        thread.join(1)


class ChatFailureRecoveryTests(unittest.TestCase):
  def setUp(self):
    self.jobs = dict(server._JOBS)
    self.host_id = server.state.HOST_ID
    server._JOBS.clear()
    server._JOB_CHUNKS.clear()
    server._JOB_PROGRESS.clear()
    server._JOB_STATUS_EVENTS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server._JOB_REHOME_EVENTS.clear()
    server._RUNNING_JOB_IDS.clear()
    server._ACTIVE_FORWARDED_JOB_IDS.clear()
    server._STARTED_JOB_IDS.clear()
    server.state.HOST_ID = "mriczo"

  def tearDown(self):
    server._JOBS.clear()
    server._JOBS.update(self.jobs)
    server._JOB_CHUNKS.clear()
    server._JOB_PROGRESS.clear()
    server._JOB_STATUS_EVENTS.clear()
    server._JOB_CANCEL_EVENTS.clear()
    server._JOB_REHOME_EVENTS.clear()
    server._RUNNING_JOB_IDS.clear()
    server._ACTIVE_FORWARDED_JOB_IDS.clear()
    server._STARTED_JOB_IDS.clear()
    server.state.HOST_ID = self.host_id

  def make_job(self, job_id, **overrides):
    job = {
      "remoteJobId": job_id,
      "handleId": f"handle-{job_id}",
      "runtimeName": "glimmer",
      "profileName": "glimmer",
      "jobSpec": {
        "kind": "glimmer-chat",
        "payload": {
          "model": "glimmer",
          "messages": [{"role": "user", "content": "hello"}],
          "max_tokens": 64,
          "stream": True,
          "tools": [{"type": "function", "function": {
            "name": "bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
          }}],
        },
      },
      "deviceId": "gpu-recovery-test",
      "status": "queued",
      "message": "queued",
      "executionHostId": "mriczo",
      "forwarded": False,
      "submittedAt": server.utc_now_iso(),
      "submittedEpoch": time.time(),
      "firstSubmittedAt": server.utc_now_iso(),
      "firstSubmittedEpoch": time.time(),
      "startedAt": "",
      "startedEpoch": None,
      "finishedAt": "",
      "finishedEpoch": None,
      "source": {"hostId": "mriczo"},
      "route": {"forwarded": False},
    }
    job.update(overrides)
    server._JOBS[job_id] = job
    return job

  def test_incomplete_stream_recovers_by_local_retry(self):
    job = self.make_job("job-recover-local")
    calls = []

    def execute(_job, _registry, **callbacks):
      calls.append(1)
      if len(calls) == 1:
        on_chunk = getattr(server._JOB_CONTEXT, "on_chunk", None)
        if callable(on_chunk):
          on_chunk({"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]})
        raise RuntimeError("incomplete llama.cpp streaming response")
      return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered"},
                     "finish_reason": "stop"}],
        "model": "glimmer",
      }

    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"), \
         patch.object(server, "note_glimmer_job_outcome"):
      server.execute_registered_job(job["remoteJobId"], {})

    self.assertEqual(len(calls), 2)
    self.assertEqual(server._JOBS[job["remoteJobId"]]["status"], "success")
    self.assertEqual(server._JOBS[job["remoteJobId"]]["result"]["choices"][0]["message"]["content"], "recovered")
    recovery = server._JOBS[job["remoteJobId"]]["failureRecovery"]
    self.assertEqual(recovery["attempts"], 1)
    self.assertEqual(recovery["localRetries"], 1)
    self.assertEqual(recovery["lastError"], "incomplete llama.cpp streaming response")

  def test_incomplete_stream_fails_over_to_peer_after_local_retry(self):
    job = self.make_job("job-recover-peer")
    calls = []
    forwarded = []

    def execute(_job, _registry, **callbacks):
      calls.append(1)
      raise RuntimeError("incomplete llama.cpp streaming response")

    def fake_forward(payload, forwarded_job, route):
      forwarded.append((payload, forwarded_job, route))
      self.assertEqual(route["selectionPolicy"], "failure-failover")
      recovery = forwarded_job["failureRecovery"]
      self.assertIn("mriczo", recovery["failedHosts"])
      forwarded_job["forwarded"] = True
      forwarded_job["status"] = "running"
      forwarded_job["peerUrl"] = "http://swac:18886"
      forwarded_job["peerJobId"] = "job-peer"
      forwarded_job["executionHostId"] = "swac"
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True, "remoteJobId": "job-peer", "executionHostId": "swac"}

    candidate = {"hostId": "swac", "url": "http://swac:18886", "runtimeName": "llama.cpp",
                 "resolvedModel": "qwen4", "available": True, "immediate": True}
    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "failure_recovery_peer_candidates", return_value=[candidate]), \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"), \
         patch.object(server, "note_glimmer_job_outcome"):
      server.execute_registered_job(job["remoteJobId"], {})

    self.assertEqual(len(calls), 2)
    self.assertEqual(len(forwarded), 1)
    current = server._JOBS[job["remoteJobId"]]
    self.assertTrue(current["forwarded"])
    self.assertEqual(current["peerJobId"], "job-peer")
    self.assertEqual(current["executionHostId"], "swac")
    self.assertIn("failed over to swac", current["message"])

  def test_failed_chat_job_fails_over_to_commandcode_with_tools(self):
    job = self.make_job("job-recover-external")
    calls = []
    external_calls = []

    def execute(_job, _registry, **callbacks):
      calls.append(1)
      raise RuntimeError("incomplete llama.cpp streaming response")

    def external(target_job, _registry, backend, cancel_event=None):
      external_calls.append((backend, target_job["runtimeName"],
                             target_job["jobSpec"]["kind"], target_job["failureFailoverBackend"]))
      self.assertEqual(target_job["jobSpec"]["payload"]["tools"][0]["function"]["name"], "bash")
      return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "external ok"},
                     "finish_reason": "stop"}],
        "commandcodeModel": "deepseek/deepseek-v4.1-flash",
      }

    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "forward_failed_chat_job", return_value=False), \
         patch.object(server, "failure_recovery_external_backends", return_value=["commandcode"]), \
         patch.object(server, "execute_failure_external_job", side_effect=external), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"), \
         patch.object(server, "note_glimmer_job_outcome"):
      server.execute_registered_job(job["remoteJobId"], {})

    self.assertEqual(len(calls), 2)
    self.assertEqual(external_calls, [("commandcode", "commandcode", "commandcode-chat", "commandcode")])
    current = server._JOBS[job["remoteJobId"]]
    self.assertEqual(current["status"], "success")
    self.assertEqual(current["failureFailoverBackend"], "commandcode")
    self.assertEqual(current["result"]["choices"][0]["message"]["content"], "external ok")

  def test_exhausted_recovery_marks_job_failed_with_original_error(self):
    job = self.make_job("job-recover-exhausted")
    calls = []

    def execute(_job, _registry, **callbacks):
      calls.append(1)
      raise RuntimeError("incomplete llama.cpp streaming response")

    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "forward_failed_chat_job", return_value=False), \
         patch.object(server, "failure_recovery_external_backends", return_value=["commandcode"]), \
         patch.object(server, "execute_failure_external_job",
                      side_effect=RuntimeError("commandcode 503")), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"), \
         patch.object(server, "note_glimmer_job_outcome"):
      server.execute_registered_job(job["remoteJobId"], {})

    current = server._JOBS[job["remoteJobId"]]
    self.assertEqual(len(calls), 2)
    self.assertEqual(current["status"], "fail")
    self.assertIn("incomplete llama.cpp streaming response", current["message"])
    self.assertIn("failover exhausted (commandcode)", current["message"])
    self.assertEqual(current["runtimeName"], "glimmer")
    self.assertEqual(current["profileName"], "glimmer")
    self.assertEqual(current["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(current["failureRecovery"]["attempts"], 3)
    self.assertIn("commandcode", current["failureRecovery"]["failedBackends"])

  def test_cancelled_chat_job_is_not_retried_or_failed_over(self):
    job = self.make_job("job-recover-cancelled")
    calls = []

    def execute(_job, _registry, **callbacks):
      calls.append(1)
      raise server.CancelledJobError("job cancelled during execution")

    with patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "forward_failed_chat_job") as forwarded, \
         patch.object(server, "execute_failure_external_job") as external, \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"), \
         patch.object(server, "note_glimmer_job_outcome"):
      server.execute_registered_job(job["remoteJobId"], {})

    self.assertEqual(len(calls), 1)
    forwarded.assert_not_called()
    external.assert_not_called()
    self.assertEqual(server._JOBS[job["remoteJobId"]]["status"], "cancelled")

  def test_forwarded_peer_failure_requeues_origin_job(self):
    job = self.make_job(
      "job-forwarded-recover",
      forwarded=True,
      status="running",
      peerUrl="http://swac:18886",
      peerJobId="job-peer-failed",
      executionHostId="swac",
      route={"forwarded": True, "selectionPolicy": "failure-failover"},
      failureRecovery={
        "attempts": 2,
        "localRetries": 1,
        "failedHosts": ["swac"],
        "failedBackends": ["commandcode"],
        "original": {
          "runtimeName": "glimmer", "profileName": "glimmer",
          "deviceId": "gpu-recovery-test", "jobSpec": None,
        },
      },
    )
    server._JOBS[job["remoteJobId"]] = job
    remote = {
      "status": "fail",
      "message": "incomplete llama.cpp streaming response",
      "error": {"message": "incomplete llama.cpp streaming response"},
      "failureRecovery": {
        "attempts": 2,
        "localRetries": 1,
        "failedHosts": ["swac"],
        "failedBackends": ["commandcode"],
        "lastError": "incomplete llama.cpp streaming response",
      },
    }
    started = []
    with patch.object(server, "peer_request_json", return_value=remote), \
         patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "expire_forwarded_job_if_stale", return_value=False), \
         patch.object(server, "start_registered_job", side_effect=lambda jid, registry: started.append(jid)), \
         patch.object(server, "persist_durable_job"):
      server.refresh_forwarded_job(job["remoteJobId"])

    current = server._JOBS[job["remoteJobId"]]
    self.assertFalse(current["forwarded"])
    self.assertEqual(current["status"], "queued")
    self.assertEqual(current["peerJobId"], "")
    self.assertEqual(current["failureRecovery"]["attempts"], 3)
    self.assertEqual(started, [job["remoteJobId"]])

  def test_forwarded_peer_failure_at_recovery_limit_finalizes_fail(self):
    job = self.make_job(
      "job-forwarded-exhausted",
      forwarded=True,
      status="running",
      peerUrl="http://swac:18886",
      peerJobId="job-peer-failed",
      executionHostId="swac",
      failureRecovery={"attempts": 6, "failedHosts": ["swac"], "failedBackends": []},
    )
    remote = {
      "status": "fail",
      "message": "incomplete llama.cpp streaming response",
      "error": {"message": "incomplete llama.cpp streaming response"},
      "failureRecovery": {"attempts": 6, "failedHosts": ["swac"], "failedBackends": []},
    }
    started = []
    with patch.object(server, "peer_request_json", return_value=remote), \
         patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "expire_forwarded_job_if_stale", return_value=False), \
         patch.object(server, "start_registered_job", side_effect=lambda jid, registry: started.append(jid)), \
         patch.object(server, "persist_durable_job"):
      server.refresh_forwarded_job(job["remoteJobId"])

    current = server._JOBS[job["remoteJobId"]]
    self.assertEqual(current["status"], "fail")
    self.assertEqual(started, [])
    self.assertIn("incomplete llama.cpp streaming response", current["message"])

  def test_recovering_llm_origin_job_preserves_pool_contract(self):
    job = self.make_job(
      "job-forwarded-llm-recover",
      runtimeName="llm",
      profileName="llm",
      forwarded=True,
      status="running",
      peerUrl="http://swac:18886",
      peerJobId="job-peer-failed",
      executionHostId="swac",
      poolOrigin="llm",
      jobSpec={"kind": "llm-chat", "payload": {
        "model": "llm",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "bash"}}],
      }},
      route={"forwarded": True, "selectionPolicy": "failure-failover"},
      failureRecovery={
        "attempts": 2, "localRetries": 1,
        "failedHosts": ["swac", "mriczo"], "failedBackends": [],
        "original": {"runtimeName": "llm", "profileName": "llm", "deviceId": "gpu0",
                     "jobSpec": None},
      },
    )
    remote = {
      "status": "fail",
      "message": "llama.cpp API request failed: server is shutting down",
      "error": {"message": "llama.cpp API request failed: server is shutting down"},
      "failureRecovery": {"attempts": 2, "localRetries": 1, "failedHosts": ["swac", "mriczo"]},
    }
    started = []
    with patch.object(server, "peer_request_json", return_value=remote), \
         patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "expire_forwarded_job_if_stale", return_value=False), \
         patch.object(server, "start_registered_job", side_effect=lambda jid, registry: started.append(jid)), \
         patch.object(server, "persist_durable_job"):
      server.refresh_forwarded_job(job["remoteJobId"])

    current = server._JOBS[job["remoteJobId"]]
    self.assertEqual(current["status"], "queued")
    self.assertFalse(current["forwarded"])
    self.assertEqual(current["runtimeName"], "llm")
    self.assertEqual(current["profileName"], "llm")
    self.assertEqual(current["jobSpec"]["kind"], "llm-chat")
    self.assertEqual(current["jobSpec"]["payload"]["model"], "llm")
    self.assertEqual(current["poolOrigin"], "llm")
    self.assertEqual(current["route"], {})
    self.assertEqual(started, [job["remoteJobId"]])

  def test_recovering_logical_llm_job_executes_local_via_pool_route_without_rewriting_record(self):
    job = self.make_job(
      "job-logical-llm-local",
      runtimeName="llm",
      profileName="llm",
      poolOrigin="llm",
      failureRecovery={"attempts": 1, "localRetries": 1, "failedHosts": ["swac"], "failedBackends": []},
      jobSpec={"kind": "llm-chat", "payload": {
        "model": "llm",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "high",
        "tools": [{"type": "function", "function": {"name": "bash"}}],
      }},
    )
    selected = {
      "hostId": "mriczo", "runtimeName": "glimmer",
      "resolvedModel": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
      "modelName": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
      "deviceId": "gpu-recovery-test", "available": True, "immediate": True,
    }
    seen = []

    def execute(execution_job, _registry, **callbacks):
      seen.append(execution_job)
      return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "model": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
      }

    with patch.object(server, "select_recovery_pool_execution", return_value=selected), \
         patch.object(server, "execute_job", side_effect=execute), \
         patch.object(server, "persist_durable_job"), \
         patch.object(server, "record_queue_transition"), \
         patch.object(server, "note_glimmer_job_outcome"):
      server.execute_registered_job(job["remoteJobId"], {})

    self.assertEqual(len(seen), 1)
    execution_job = seen[0]
    self.assertEqual(execution_job["runtimeName"], "glimmer")
    self.assertEqual(execution_job["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(execution_job["llmPoolAlias"], "llm")
    self.assertEqual(
      execution_job["profileName"],
      "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
    )
    current = server._JOBS[job["remoteJobId"]]
    self.assertEqual(current["status"], "success")
    self.assertEqual(current["runtimeName"], "llm")
    self.assertEqual(current["profileName"], "llm")
    self.assertEqual(current["jobSpec"]["kind"], "llm-chat")
    self.assertEqual(current["jobSpec"]["payload"]["model"], "llm")

  def test_recovering_logical_llm_job_forwards_to_peer_without_rewriting_origin_record(self):
    job = self.make_job(
      "job-logical-llm-peer",
      runtimeName="llm",
      profileName="llm",
      poolOrigin="llm",
      failureRecovery={"attempts": 2, "localRetries": 1, "failedHosts": ["swac"], "failedBackends": []},
      jobSpec={"kind": "llm-chat", "payload": {
        "model": "llm",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "high",
      }},
    )
    selected = {
      "hostId": "macstudio", "runtimeName": "llama.cpp",
      "resolvedModel": "ukisai/Swift-Qwen4-35B-A3B-GGUF",
      "modelName": "ukisai/Swift-Qwen4-35B-A3B-GGUF",
      "url": "http://macstudio:18886", "deviceId": "apple0",
      "available": True, "immediate": True,
    }
    forwarded = []

    def fake_forward(payload, forwarded_job, route):
      forwarded.append((payload, forwarded_job, route))
      forwarded_job["forwarded"] = True
      forwarded_job["status"] = "running"
      forwarded_job["peerUrl"] = "http://macstudio:18886"
      forwarded_job["peerJobId"] = "job-peer-mac"
      forwarded_job["executionHostId"] = "macstudio"
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True, "remoteJobId": "job-peer-mac", "executionHostId": "macstudio"}

    with patch.object(server, "select_recovery_pool_execution", return_value=selected), \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "execute_job") as execute, \
         patch.object(server, "persist_durable_job"):
      server.execute_registered_job(job["remoteJobId"], {})

    execute.assert_not_called()
    self.assertEqual(len(forwarded), 1)
    self.assertEqual(forwarded[0][2]["selectionPolicy"], "failure-failover")
    current = server._JOBS[job["remoteJobId"]]
    self.assertTrue(current["forwarded"])
    self.assertEqual(current["runtimeName"], "llm")
    self.assertEqual(current["jobSpec"]["kind"], "llm-chat")
    self.assertEqual(current["executionHostId"], "macstudio")

  def test_select_recovery_pool_execution_excludes_failed_hosts(self):
    job = self.make_job(
      "job-select-pool-recovery",
      runtimeName="llm", profileName="llm", poolOrigin="llm",
      failureRecovery={"attempts": 1, "failedHosts": ["swac"], "failedBackends": []},
      jobSpec={"kind": "llm-chat", "payload": {
        "model": "llm", "messages": [{"role": "user", "content": "hello"}]}},
    )
    candidates = [
      {"hostId": "swac", "runtimeName": "llama.cpp", "available": True, "immediate": True,
       "queueDepth": 0, "score": 130, "routePriority": 200},
      {"hostId": "mriczo", "runtimeName": "glimmer", "available": True, "immediate": True,
       "queueDepth": 0, "score": 120, "routePriority": 300},
      {"hostId": "macstudio", "runtimeName": "llama.cpp", "available": True, "immediate": True,
       "queueDepth": 0, "score": 100, "routePriority": 50},
    ]
    with patch.object(server, "llm_pool_route_candidates", return_value=candidates):
      selected = server.select_recovery_pool_execution(job, {}, "mriczo")
    self.assertEqual(selected["hostId"], "mriczo")

  def test_overdue_queued_job_forwards_to_commandcode_capable_peer(self):
    job = self.make_job(
      "job-peer-overflow",
      runtimeName="llama.cpp",
      profileName="qwen4",
      poolOrigin="llm",
      llmPoolAlias="llm",
      status="queued",
      firstSubmittedAt="2020-01-01T00:00:00Z",
      firstSubmittedEpoch=1,
      submittedAt="2020-01-01T00:00:00Z",
      submittedEpoch=0,
      externalOverflow=True,
      jobSpec={"kind": "llama.cpp-chat", "payload": {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "xhigh",
        "tools": [{"type": "function", "function": {"name": "bash"}}],
      }},
    )
    target = {
      "hostId": "mriczo", "url": "http://mriczo:18886",
      "deviceId": "commandcode", "runtimeName": "commandcode",
      "available": True, "immediate": True,
    }
    forwarded = []

    def fake_forward(payload, forwarded_job, route):
      forwarded.append((payload, forwarded_job, route))
      forwarded_job["forwarded"] = True
      forwarded_job["status"] = "running"
      server._JOBS[forwarded_job["remoteJobId"]] = forwarded_job
      return {"accepted": True, "remoteJobId": forwarded_job["remoteJobId"],
              "peerHostId": "mriczo"}

    with patch.object(server, "commandcode_enabled", return_value=False), \
         patch.object(server, "codex_auth_available", return_value=False), \
         patch.object(server, "commandcode_overflow_peer_target", return_value=target) as pick, \
         patch.object(server, "forward_job_to_peer", side_effect=fake_forward), \
         patch.object(server, "persist_durable_job"):
      taken = server.try_external_overflow_job(job["remoteJobId"], {})

    self.assertTrue(taken)
    pick.assert_called_once()
    self.assertEqual(len(forwarded), 1)
    _payload, forwarded_job, route = forwarded[0]
    self.assertEqual(forwarded_job["runtimeName"], "commandcode")
    self.assertEqual(forwarded_job["profileName"], "commandcode")
    self.assertEqual(forwarded_job["externalOverflowBackend"], "commandcode")
    self.assertEqual(forwarded_job["jobSpec"]["kind"], "commandcode-chat")
    self.assertNotEqual(forwarded_job["handleId"], job["handleId"])
    self.assertTrue(forwarded_job["handleId"].startswith(job["handleId"] + "-overflow-"))
    self.assertEqual(route["selected"], target)
    self.assertEqual(route["selectionPolicy"], "commandcode-overflow")
    stored = server._JOBS[job["remoteJobId"]]
    self.assertTrue(stored["forwarded"])
    self.assertNotIn("externalOverflow", stored)

  def test_commandcode_peer_target_uses_peer_snapshot_capability(self):
    with patch.object(server, "configured_peers", return_value={
      "swac": "http://swac:18886", "macstudio": "http://macstudio:18886",
    }), patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "peer_request_json", side_effect=[
           {"commandcodeOverflow": False},
           {"commandcodeOverflow": True},
         ]):
      target = server.commandcode_overflow_peer_target({})
    self.assertEqual(target["hostId"], "macstudio")
    self.assertEqual(target["deviceId"], "commandcode")
    self.assertEqual(target["runtimeName"], "commandcode")

  def test_submit_accepts_forwarded_commandcode_overflow_only_with_key(self):
    payload = {
      "handleId": "forwarded-commandcode-1",
      "runtimeName": "commandcode",
      "profileName": "commandcode",
      "externalOverflowBackend": "commandcode",
      "jobSpec": {"kind": "commandcode-chat", "payload": {
        "messages": [{"role": "user", "content": "Explain this"}],
        "max_tokens": 64,
        "tools": [{"type": "function", "function": {"name": "bash"}}],
      }},
      "routing": {"originHostId": "swac", "forwardDepth": 1, "visitedHosts": ["swac"]},
    }
    with patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "persist_durable_job"):
      result = server.submit_job(payload, {}, "mriczo")
    self.assertTrue(result["accepted"])
    self.assertFalse(result["forwarded"])
    self.assertEqual(result["route"]["selectionPolicy"], "commandcode-overflow")
    stored = server._JOBS[result["remoteJobId"]]
    self.assertEqual(stored["runtimeName"], "commandcode")
    self.assertEqual(stored["deviceId"], "commandcode")
    self.assertEqual(stored["jobSpec"]["kind"], "commandcode-chat")
    self.assertEqual(stored["externalOverflowBackend"], "commandcode")
    self.assertTrue(stored["externalOverflowed"])
    with patch.object(server, "commandcode_enabled", return_value=False), \
         patch.object(server, "persist_durable_job"):
      rejected = server.submit_job({**payload, "handleId": "forwarded-commandcode-2"}, {}, "mriczo")
    self.assertFalse(rejected["accepted"])
    self.assertIn("no CommandCode credentials", rejected["error"])

  def test_submit_preserves_requested_llm_effort_through_glimmer_rewrite(self):
    for requested, expected_backend in (("high", "codex"), ("xhigh", "commandcode")):
      with self.subTest(requested=requested):
        payload = {
          "handleId": f"llm-effort-{requested}",
          "runtimeName": "llm",
          "profileName": "llm",
          "jobSpec": {"kind": "llm-chat", "payload": {
            "model": "llm",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": requested,
          }},
        }
        selected = {
          "hostId": "mriczo", "runtimeName": "glimmer",
          "resolvedModel": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
          "modelName": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
          "deviceId": "gpu0", "available": True, "immediate": True, "score": 120,
        }
        with patch.object(server, "select_route", return_value={
          "selected": selected, "candidates": [selected], "forwarded": False,
          "selectionPolicy": "llm-least-loaded",
        }), patch.object(server, "persist_durable_job"), \
             patch.object(server, "dispatch_paused", return_value=False):
          result = server.submit_job(payload, {"glimmer": {}}, "mriczo")
        self.assertTrue(result["accepted"])
        stored = server._JOBS[result["remoteJobId"]]
        self.assertEqual(stored["runtimeName"], "glimmer")
        self.assertEqual(stored["jobSpec"]["kind"], "glimmer-chat")
        self.assertEqual(stored["jobSpec"]["payload"]["chat_template_kwargs"]["reasoning_effort"], "xhigh")
        self.assertEqual(stored["requestedReasoningEffort"], requested)
        self.assertEqual(server.external_overflow_backend_for_job(stored), expected_backend)

  def test_external_failover_prefers_codex_for_original_high_effort(self):
    high_job = self.make_job(
      "job-failover-high-effort",
      poolOrigin="llm",
      requestedReasoningEffort="high",
      jobSpec={"kind": "glimmer-chat", "payload": {
        "model": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"reasoning_effort": "xhigh"},
        "tools": [{"type": "function", "function": {"name": "bash"}}],
      }},
    )
    xhigh_job = self.make_job(
      "job-failover-xhigh-effort",
      poolOrigin="llm",
      requestedReasoningEffort="xhigh",
      jobSpec={"kind": "glimmer-chat", "payload": {
        "model": "meta-models/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"reasoning_effort": "xhigh"},
        "tools": [{"type": "function", "function": {"name": "bash"}}],
      }},
    )
    with patch.object(server, "dispatch_paused", return_value=False), \
         patch.object(server, "commandcode_enabled", return_value=True), \
         patch.object(server, "codex_auth_available", return_value=True):
      self.assertEqual(
        server.failure_recovery_external_backends(high_job, {})[:2],
        ["codex-overflow", "commandcode"],
      )
      self.assertEqual(
        server.failure_recovery_external_backends(xhigh_job, {})[:1],
        ["commandcode"],
      )

  def test_forward_job_to_peer_rejects_replayed_forwarded_proxy(self):
    job = self.make_job(
      "job-cycle-forward",
      runtimeName="llama.cpp",
      profileName="model",
      handleId="handle-cycle-forward",
      forwarded=False,
      status="queued",
    )
    route = {
      "selected": {
        "hostId": "mriczo", "url": "http://mriczo:18886",
        "deviceId": "gpu0", "available": True, "immediate": True,
      },
      "selectionPolicy": "latency-guideline-rehome",
    }
    with patch.object(server, "peer_submit_request_json", return_value={
      "accepted": True, "remoteJobId": "job-existing-proxy",
      "replayed": True, "forwarded": True,
    }), patch.object(server, "persist_durable_job"):
      result = server.forward_job_to_peer({"routing": {}}, job, route)
    self.assertFalse(result["accepted"])
    self.assertIn("cycle", result["error"])
    self.assertFalse(job.get("forwarded"))

  def test_refresh_breaks_execution_side_forwarding_cycle_only(self):
    mac_job = self.make_job(
      "job-cycle-mac",
      runtimeName="llama.cpp",
      profileName="model",
      forwarded=True,
      status="queued",
      peerUrl="http://mriczo:18886",
      peerJobId="job-cycle-origin",
      executionHostId="mriczo",
      deviceId="gpu0",
      routing={"originHostId": "mriczo", "visitedHosts": ["mriczo"]},
      route={"forwarded": True, "executionHostId": "mriczo"},
    )
    server._JOBS["job-cycle-mac"] = mac_job
    started = []
    with patch.object(server.state, "HOST_ID", "macstudio"), \
         patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "peer_request_json", return_value={
           "status": "queued", "runtimeName": "glimmer", "forwarded": True,
           "executionHostId": "macstudio",
         }), patch.object(server, "persist_durable_job"), \
         patch.object(server, "start_registered_job",
                      side_effect=lambda jid, registry: started.append(jid)):
      server.refresh_forwarded_job("job-cycle-mac")
    self.assertFalse(mac_job["forwarded"])
    self.assertEqual(mac_job["status"], "queued")
    self.assertEqual(mac_job["peerJobId"], "")
    self.assertEqual(mac_job["peerUrl"], "")
    self.assertEqual(mac_job["executionHostId"], "macstudio")
    self.assertEqual(mac_job["deviceId"], "")
    self.assertEqual(mac_job["route"], {})
    self.assertEqual(started, ["job-cycle-mac"])

    origin_job = self.make_job(
      "job-cycle-origin",
      runtimeName="glimmer",
      profileName="model",
      forwarded=True,
      status="queued",
      peerUrl="http://macstudio:18886",
      peerJobId="job-cycle-mac",
      executionHostId="macstudio",
      deviceId="apple0",
      routing={"originHostId": "mriczo", "visitedHosts": ["mriczo"]},
      route={"forwarded": True, "executionHostId": "macstudio"},
    )
    server._JOBS["job-cycle-origin"] = origin_job
    started.clear()
    with patch.object(server.state, "HOST_ID", "mriczo"), \
         patch.object(server, "peer_is_quarantined", return_value=False), \
         patch.object(server, "peer_request_json", return_value={
           "status": "queued", "runtimeName": "llama.cpp", "forwarded": True,
           "executionHostId": "mriczo",
         }), patch.object(server, "persist_durable_job"), \
         patch.object(server, "start_registered_job",
                      side_effect=lambda jid, registry: started.append(jid)):
      server.refresh_forwarded_job("job-cycle-origin")
    self.assertTrue(origin_job["forwarded"])
    self.assertEqual(started, [])

  def test_failure_peer_candidates_exclude_visited_and_source_hosts(self):
    job = self.make_job(
      "job-peer-candidates",
      runtimeName="llama.cpp",
      profileName="qwen4",
      poolOrigin="llm",
      llmPoolAlias="llm",
      routing={"originHostId": "mriczo", "forwardDepth": 1, "visitedHosts": ["mriczo"]},
      source={"hostId": "mriczo"},
      jobSpec={"kind": "llama.cpp-chat", "payload": {
        "model": "qwen4", "messages": [{"role": "user", "content": "hello"}]}},
    )
    candidates = [
      {"hostId": "mriczo", "runtimeName": "glimmer", "available": True, "immediate": True, "queueDepth": 0, "score": 130},
      {"hostId": "macstudio", "runtimeName": "llama.cpp", "available": True, "immediate": True, "queueDepth": 0, "score": 100},
    ]
    with patch.object(server, "llm_pool_route_candidates", return_value=candidates):
      peers = server.failure_recovery_peer_candidates(job, {"glimmer": {}, "llama.cpp": {}}, "swac", ["swac"])
    self.assertEqual([item["hostId"] for item in peers], ["macstudio"])

  def test_recovering_job_still_follows_latency_rehome_without_failed_hosts(self):
    job = self.make_job(
      "job-recovering-latency",
      runtimeName="glimmer",
      submittedAt="2020-01-01T00:00:00Z",
      firstSubmittedAt="2020-01-01T00:00:00Z",
      submittedEpoch=0,
      firstSubmittedEpoch=1,
      failureRecovery={"attempts": 1, "failedHosts": ["swac"]},
    )
    job["firstSubmittedEpoch"] = 1
    self.assertEqual(
      [item["remoteJobId"] for item in server.latency_guideline_eligible_jobs()],
      [job["remoteJobId"]],
    )
    calls = []

    def candidate(peer_host_id, _peer_urls, _job, *, wait_seconds=None):
      calls.append(peer_host_id)
      return {"hostId": peer_host_id, "url": f"http://{peer_host_id}:18886",
              "available": True, "immediate": True, "queueDepth": 0, "score": 50}

    with patch.object(server, "configured_peers", return_value={
      "swac": "http://swac:18886", "macstudio": "http://macstudio:18886",
    }), patch.object(server, "peer_route_candidate_quick", side_effect=candidate):
      target = server.latency_guideline_peer_target(job)
    self.assertEqual(target["hostId"], "macstudio")
    self.assertNotIn("swac", calls)
