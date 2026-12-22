import importlib.util
import io
import json
import os
import pathlib
import unittest
from unittest.mock import patch

_MISSING = object()
SERVER_PATH = pathlib.Path(__file__).with_name("server.py")
spec = importlib.util.spec_from_file_location("gpu_housekeeper_server_stream_test", SERVER_PATH)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class CapturingInput:
  def __init__(self):
    self.parts = []
    self.closed = False

  def write(self, value):
    self.parts.append(value)
    return len(value)

  def close(self):
    self.closed = True

  def getvalue(self):
    return b"".join(self.parts)


class FakeProcess:
  def __init__(self, args, stdin, stdout, stderr, stdout_bytes=b"", stderr_bytes=b"", returncode=0):
    self.args = args
    self.stdin = CapturingInput() if stdin is not None else None
    self.stdout = io.BytesIO(stdout_bytes) if stdout is not None else None
    self.stderr = io.BytesIO(stderr_bytes) if stderr is not None else None
    self.returncode = returncode

  def wait(self, timeout=None):
    return self.returncode

  def poll(self):
    return self.returncode

  def kill(self):
    self.returncode = -9


class StrataStreamingTests(unittest.TestCase):
  def setUp(self):
    self.previous_callback = getattr(server._JOB_CONTEXT, "on_chunk", _MISSING)
    if hasattr(server._JOB_CONTEXT, "on_chunk"):
      del server._JOB_CONTEXT.on_chunk

  def tearDown(self):
    if hasattr(server._JOB_CONTEXT, "on_chunk"):
      del server._JOB_CONTEXT.on_chunk
    if self.previous_callback is not _MISSING:
      server._JOB_CONTEXT.on_chunk = self.previous_callback

  def chunks(self):
    return [
      {
        "id": "chatcmpl-strata-test",
        "object": "chat.completion.chunk",
        "created": 1760000000,
        "model": "qwen4",
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]
      },
      {
        "id": "chatcmpl-strata-test",
        "object": "chat.completion.chunk",
        "created": 1760000000,
        "model": "qwen4",
        "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}]
      },
      {
        "id": "chatcmpl-strata-test",
        "object": "chat.completion.chunk",
        "created": 1760000000,
        "model": "qwen4",
        "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": None}]
      },
      {
        "id": "chatcmpl-strata-test",
        "object": "chat.completion.chunk",
        "created": 1760000000,
        "model": "qwen4",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
      },
      {
        "id": "chatcmpl-strata-test",
        "object": "chat.completion.chunk",
        "created": 1760000000,
        "model": "qwen4",
        "choices": [],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
      }
    ]

  def sse(self):
    lines = [": keep-alive\n\n"]
    for chunk in self.chunks():
      lines.append("event: message\n")
      lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")

  def assert_assembled(self, result, delivered):
    expected_chunks = self.chunks()
    self.assertEqual(delivered, expected_chunks)
    self.assertEqual(result["id"], "chatcmpl-strata-test")
    self.assertEqual(result["object"], "chat.completion")
    self.assertEqual(result["model"], "qwen4")
    self.assertEqual(result["choices"], [{
      "index": 0,
      "message": {"role": "assistant", "content": "Hello world"},
      "finish_reason": "stop"
    }])
    self.assertEqual(result["usage"], expected_chunks[-1]["usage"])

  def test_direct_loopback_sse_forwards_each_openai_chunk_and_assembles_usage(self):
    delivered = []
    server._JOB_CONTEXT.on_chunk = delivered.append
    captured = {}

    def fake_urlopen(request, timeout):
      captured["request"] = request
      captured["timeout"] = timeout
      return io.BytesIO(self.sse())

    payload = {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with patch.object(server, "accelerator_memory_backend", return_value="apple-unified"), \
         patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8080"}, clear=False), \
         patch.object(server, "urlopen", side_effect=fake_urlopen):
      result = server.request_strata_json("/v1/chat/completions", payload, timeout_sec=17)

    self.assert_assembled(result, delivered)
    request = captured["request"]
    request_headers = {name.lower(): value for name, value in request.header_items()}
    request_payload = json.loads(request.data.decode("utf-8"))
    self.assertEqual(request_headers["accept"], "text/event-stream")
    self.assertTrue(request_payload["stream"])
    self.assertTrue(request_payload["stream_options"]["include_usage"])
    self.assertNotIn("stream_options", payload)
    self.assertEqual(captured["timeout"], 17)

  def test_loopback_helper_streams_sse_lines_and_preserves_request_chunks(self):
    delivered = []
    server._JOB_CONTEXT.on_chunk = delivered.append
    captured = {}

    def fake_popen(args, stdin, stdout, stderr):
      process = FakeProcess(args, stdin, stdout, stderr, stdout_bytes=self.sse())
      captured["process"] = process
      return process

    payload = {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with patch.object(server, "accelerator_memory_backend", return_value="nvidia"), \
         patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8081"}, clear=False), \
         patch.object(server.subprocess, "Popen", side_effect=fake_popen):
      result = server.request_strata_json("/v1/chat/completions", payload, timeout_sec=23)

    self.assert_assembled(result, delivered)
    process = captured["process"]
    self.assertTrue(process.stdin.closed)
    sent_payload = json.loads(process.stdin.getvalue().decode("utf-8"))
    self.assertTrue(sent_payload["stream"])
    self.assertTrue(sent_payload["stream_options"]["include_usage"])
    self.assertEqual(process.args[0], "docker")
    helper_script = process.args[-4]
    self.assertIn("response.readline()", helper_script)
    self.assertIn("sys.stdout.buffer.flush()", helper_script)

  def test_nonstream_direct_and_loopback_requests_keep_json_behavior(self):
    completion = {"id": "chatcmpl-nonstream", "choices": [{"message": {"content": "complete"}}]}
    captured = {}

    def fake_urlopen(request, timeout):
      captured["request"] = request
      return io.BytesIO(json.dumps(completion).encode("utf-8"))

    direct_payload = {"model": "qwen4", "messages": [], "stream": True}
    with patch.object(server, "accelerator_memory_backend", return_value="apple-unified"), \
         patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8080"}, clear=False), \
         patch.object(server, "urlopen", side_effect=fake_urlopen):
      direct_result = server.request_strata_json("/v1/chat/completions", direct_payload)
    self.assertEqual(direct_result, completion)
    self.assertFalse(json.loads(captured["request"].data.decode("utf-8"))["stream"])
    self.assertNotIn("stream_options", json.loads(captured["request"].data.decode("utf-8")))

    loopback_payload = {"model": "qwen4", "messages": [], "stream": False}
    with patch.object(server, "accelerator_memory_backend", return_value="nvidia"), \
         patch.dict(os.environ, {"GPU_HOUSEKEEPER_STRATA_RUNTIME_URL": "http://127.0.0.1:8081"}, clear=False), \
         patch.object(server, "run_docker", return_value={"success": True, "stdout": json.dumps(completion)}) as run_docker:
      loopback_result = server.request_strata_json("/v1/chat/completions", loopback_payload)

    self.assertEqual(loopback_result, completion)
    run_docker.assert_called_once()
    self.assertEqual(json.loads(run_docker.call_args.kwargs["input_text"])["stream"], False)

  def test_execute_strata_job_streams_only_when_job_callback_exists(self):
    chunks = []
    server._JOB_CONTEXT.on_chunk = chunks.append
    job = {
      "resolvedModel": "qwen4",
      "profileName": "qwen4",
      "jobSpec": {"kind": "strata-chat", "payload": {"model": "qwen4", "stream": True}}
    }
    captured = {}

    def fake_request(pathname, payload=None, timeout_sec=30):
      captured["payload"] = payload
      return {"id": "chatcmpl-result", "choices": [], "usage": {"total_tokens": 9}}

    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "model": "qwen4", "loaded": True}), \
         patch.object(server, "request_strata_json", side_effect=fake_request):
      result = server.execute_strata_job(job, {"strata": {}})
    self.assertTrue(captured["payload"]["stream"])
    self.assertEqual(result["usage"]["total_tokens"], 9)

    del server._JOB_CONTEXT.on_chunk
    with patch.object(server, "ensure_runtime_ready"), \
         patch.object(server, "parse_runtime_status", return_value={"status": "running", "model": "qwen4", "loaded": True}), \
         patch.object(server, "request_strata_json", side_effect=fake_request):
      server.execute_strata_job(job, {"strata": {}})
    self.assertFalse(captured["payload"]["stream"])

  def test_partial_stream_is_not_a_success_and_null_fields_are_not_deltas(self):
    partial = b'data: {"choices":[{"delta":{"content":null,"reasoning_content":"plan"}}]}\n\n'
    with self.assertRaisesRegex(RuntimeError, "incomplete"):
      server.openai_stream_response(io.BytesIO(partial), lambda chunk: None)
    complete = partial + b'data: {"choices":[{"delta":{"content":"answer","reasoning_content":null},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    result = server.openai_stream_response(io.BytesIO(complete), lambda chunk: None)
    self.assertEqual(result["choices"][0]["message"], {"role": "assistant", "content": "answer", "reasoning_content": "plan"})

  def test_stream_assembler_merges_tool_call_argument_fragments(self):
    call_chunks = [
      {"id": "chatcmpl-tools", "choices": [{"index": 0, "delta": {
        "role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"city\":"}}]
      }, "finish_reason": None}]},
      {"id": "chatcmpl-tools", "choices": [{"index": 0, "delta": {
        "tool_calls": [{"index": 0, "function": {"arguments": "\"Toronto\"}"}}]
      }, "finish_reason": None}]},
      {"id": "chatcmpl-tools", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
    ]
    sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in call_chunks) + "data: [DONE]\n\n"
    delivered = []
    result = server.openai_stream_response(io.BytesIO(sse.encode("utf-8")), delivered.append)
    self.assertEqual(delivered, call_chunks)
    self.assertEqual(result["choices"][0]["message"]["tool_calls"], [{
      "id": "call_1",
      "type": "function",
      "function": {"name": "lookup", "arguments": "{\"city\":\"Toronto\"}"}
    }])
    self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")


if __name__ == "__main__":
  unittest.main()
