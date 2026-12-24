import hashlib
import time
import unittest
from unittest.mock import patch

import cache_swap_bench as bench


def chunk(content, key="content"):
    return {"choices": [{"delta": {key: content}}]}


class FakeTransport:
    """Scripted pinned-submission transport: two chunks then success."""

    def __init__(self, outputs, slots_payload=None):
        self.outputs = list(outputs)
        self.slots_payload = slots_payload or []
        self.submits = []

    def submit(self, payload):
        self.submits.append(payload)
        return {"accepted": True, "remoteJobId": f"job-{len(self.submits)}"}

    def wait(self, job_id, after, timeout_ms):
        output = self.outputs[len(self.submits) - 1]
        if after == 0:
            time.sleep(0.3)  # give the slots sampler a poll
            return {"status": "running", "chunks": [chunk(output[:4], "reasoning_content"), chunk(output[4:], "reasoning_content")]}
        return {"status": "success", "executionHostId": "swac", "chunks": []}

    def slots(self, url):
        return self.slots_payload


class CacheSwapBenchTests(unittest.TestCase):
  def test_workload_is_cold_warm_cold_restore(self):
    workload = bench.build_workload(100)
    self.assertEqual(
      [(step["session"], step["kind"]) for step in workload],
      [("A", "cold"), ("A", "warm"), ("B", "cold"), ("A", "restore")])
    self.assertEqual(workload[0]["messages"], workload[1]["messages"])
    self.assertEqual(workload[0]["messages"], workload[3]["messages"])
    self.assertNotEqual(workload[0]["messages"], workload[2]["messages"])

  def test_prefix_is_deterministic(self):
    self.assertEqual(bench.make_prefix("A", 1000), bench.make_prefix("A", 1000))
    self.assertNotEqual(bench.make_prefix("A", 1000), bench.make_prefix("B", 1000))

  def test_chunk_content(self):
    self.assertEqual(bench.chunk_content(chunk("Hello")), "Hello")
    self.assertEqual(bench.chunk_content(chunk("thinking", "reasoning_content")), "thinking")
    self.assertIsNone(bench.chunk_content({"choices": []}))
    self.assertIsNone(bench.chunk_content(chunk("")))
    self.assertIsNone(bench.chunk_content("not a dict"))

  def test_run_pinned_pins_and_hashes_output(self):
    transport = FakeTransport(["answer one"])
    result = bench.run_pinned(
      transport, target_host="swac", model="glimmer",
      messages=[{"role": "user", "content": "hi"}], max_tokens=8)
    payload = transport.submits[0]
    self.assertEqual(payload["targetHostId"], "swac")
    self.assertEqual(payload["runtimeName"], "glimmer")
    self.assertEqual(payload["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(result["status"], "success")
    self.assertEqual(result["executionHostId"], "swac")
    self.assertIsNotNone(result["ttftSeconds"])
    self.assertEqual(
      result["outputSha256"],
      hashlib.sha256("answer one".encode()).hexdigest()[:16])

  def test_run_pinned_rejects_rejected_submit(self):
    class RejectingTransport(FakeTransport):
      def submit(self, payload):
        return {"accepted": False, "error": "no capacity"}

    with self.assertRaises(RuntimeError):
      bench.run_pinned(
        RejectingTransport([]), target_host="swac", model="glimmer",
        messages=[], max_tokens=8)

  def test_sample_slots_parses_and_tolerates_failure(self):
    transport = FakeTransport([], slots_payload=[
      {"n_prompt_tokens": 130000, "n_prompt_tokens_cache": 120000,
       "n_prompt_tokens_processed": 3400, "next_token": [{"n_decoded": 12}]}])
    self.assertEqual(bench.sample_slots(transport, "http://x/slots"), {
      "promptTokens": 130000, "cachedTokens": 120000,
      "processedTokens": 3400, "decodedTokens": 12,
    })
    self.assertIsNone(bench.sample_slots(FakeTransport([], slots_payload=[]), "http://x/slots"))

    class FailingTransport(FakeTransport):
      def slots(self, url):
        raise TimeoutError("slow")

    self.assertIsNone(bench.sample_slots(FailingTransport([]), "http://x/slots"))

  def test_run_benchmark_summarizes_warm_and_restore(self):
    transport = FakeTransport(
      ["answer one", "answer one", "answer two", "answer one"],
      slots_payload=[{"is_processing": True, "n_prompt_tokens": 100, "n_prompt_tokens_cache": 90,
                      "n_prompt_tokens_processed": 5, "next_token": [{"n_decoded": 0}]}])
    report = bench.run_benchmark(
      transport, target_host="swac", model="glimmer",
      slots_url="http://x/slots", prefix_tokens=50, max_tokens=8)
    self.assertEqual([r["kind"] for r in report["runs"]], ["cold", "warm", "cold", "restore"])
    self.assertTrue(report["summary"]["restoreMatchesWarm"])
    self.assertIsNone(report["summary"]["snapshotRestoreOutcome"])
    self.assertIsNone(report["runs"][0]["queueWaitSeconds"])
    self.assertIsNone(report["runs"][0]["queueAdjustedTtftSeconds"])
    self.assertTrue(report["summary"]["allOnTargetHost"])
    self.assertTrue(all(r["slotsPeak"]["cachedTokens"] == 90 for r in report["runs"]))
    self.assertTrue(all(r["slotsAfter"]["cachedTokens"] == 90 for r in report["runs"]))
    self.assertEqual(transport.submits[0]["targetHostId"], "swac")

  def test_measures_queue_and_snapshot_independently_of_identical_answers(self):
    class TimedTransport(FakeTransport):
      def wait(self, job_id, after, timeout_ms):
        return {"status": "success", "executionHostId": "swac", "chunks": [chunk("same")],
                "timings": {"queueWaitMs": 90000, "runtimeMs": 3000},
                "snapshotRestore": {"outcome": self.outcome, "durationMs": 12}}

    transport = TimedTransport([])
    for outcome in ("miss", "failed", "hit"):
      transport.outcome = outcome
      with patch.object(bench.time, "monotonic", side_effect=[0, 92, 93] * 4):
        report = bench.run_benchmark(transport, target_host="swac", model="glimmer", prefix_tokens=50)
      run = report["runs"][-1]
      self.assertEqual(run["ttftSeconds"], 92)
      self.assertEqual(run["queueWaitSeconds"], 90)
      self.assertEqual(run["runtimeSeconds"], 3)
      self.assertEqual(run["queueAdjustedTtftSeconds"], 2)
      self.assertEqual(run["snapshotRestore"]["durationMs"], 12)
      self.assertEqual(report["summary"]["snapshotRestoreOutcome"], outcome)
      self.assertTrue(report["summary"]["restoreMatchesWarm"])
      a, warm, b, restored = transport.submits[-4:]
      self.assertEqual(a["sessionAffinityKey"], warm["sessionAffinityKey"])
      self.assertEqual(a["sessionAffinityKey"], restored["sessionAffinityKey"])
      self.assertNotEqual(a["sessionAffinityKey"], b["sessionAffinityKey"])
    self.assertEqual(len({p["sessionAffinityKey"] for p in transport.submits}), 6)
    self.assertNotEqual(a["jobSpec"]["payload"]["messages"], transport.submits[0]["jobSpec"]["payload"]["messages"])


if __name__ == "__main__":
  unittest.main()
