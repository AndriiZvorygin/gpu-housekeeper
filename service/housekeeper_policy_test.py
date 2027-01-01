import unittest

from housekeeper_policy import metrics, models, routing, routing_table, tiering


def _chat_job(content, **extra):
  payload = {"messages": [{"role": "user", "content": content}], **extra}
  return {"runtimeName": "llama.cpp", "profileName": "glimmer",
          "jobSpec": {"kind": "llama.cpp-chat", "payload": payload}}


class HousekeeperPolicyTests(unittest.TestCase):
  def test_explicit_tier_and_llm_low_alias_win(self):
    self.assertEqual(tiering.classify_job_tier({**_chat_job("write a python parser"), "jobTier": "low"}), "low")
    self.assertEqual(tiering.classify_job_tier(_chat_job("summarize this", model="llm-low")), "low")
    self.assertEqual(tiering.classify_job_tier({**_chat_job("summarize this"), "jobTier": "high"}), "high")

  def test_scan_classifies_text_work_low_and_code_high(self):
    self.assertEqual(tiering.classify_job_tier(_chat_job("Summarize this paragraph in one line")), "low")
    self.assertEqual(tiering.classify_job_tier(_chat_job("Extract the email addresses from this")), "low")
    self.assertEqual(tiering.classify_job_tier(_chat_job("Write a Python function that sorts")), "high")
    self.assertEqual(tiering.classify_job_tier(_chat_job("```python\nprint(1)\n```")), "high")
    self.assertEqual(tiering.classify_job_tier(_chat_job("hello there")), "high")
    self.assertEqual(tiering.classify_job_tier(_chat_job("summarize this", tools=[{"type": "function"}])), "high")
    self.assertEqual(tiering.classify_job_tier(_chat_job("Summarize " + "x" * 5000)), "high")

  def test_latest_turn_decides_when_earlier_turns_have_code(self):
    job = _chat_job("")
    job["jobSpec"]["payload"]["messages"] = [
      {"role": "user", "content": "```python\ndef f(): pass\n```"},
      {"role": "assistant", "content": "done"},
      {"role": "user", "content": "Summarize what that function does in one sentence"},
    ]
    self.assertEqual(tiering.classify_job_tier(job), "low")
  def test_glimmer_runtime_alias_resolves_to_its_configured_model_id(self):
    entry = {"openaiModelId": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"}
    self.assertEqual(models.resolve_glimmer_model("glimmer", entry), entry["openaiModelId"])
    self.assertEqual(models.resolve_glimmer_model("glimmer-mriczo", entry), entry["openaiModelId"])
    self.assertEqual(models.resolve_glimmer_model(entry["openaiModelId"], entry), entry["openaiModelId"])
    self.assertEqual(models.resolve_glimmer_model("glimmer-1.5-30b", entry), "glimmer-1.5-30b")
    self.assertEqual(models.resolve_glimmer_model("other-model", entry), "other-model")
    self.assertEqual(models.resolve_glimmer_model("glimmer", {}), "glimmer")
    self.assertEqual(models.resolve_glimmer_model("glimmer-mriczo", {}), "glimmer-mriczo")

  def test_pool_resolution_preserves_provider_id_case_and_rejects_mismatch(self):
    entry = {"modelAliases": {"Pool": "Local-ID"}}
    self.assertEqual(models.resolve_strata_model("pool", "", entry), ("Local-ID", ""))
    model, error = models.resolve_strata_model("pool", "", entry, {"model": "Other"})
    self.assertEqual(model, "")
    self.assertIn("Other", error)

  def test_qwen4_pool_alias_is_runtime_independent(self):
    # The pool alias names a logical model, so any runtime that advertises it is
    # an eligible pool member: Strata through modelAliases, llama.cpp through its
    # configured OpenAI model ID.
    for runtime_name, kind in (("strata", "strata-chat"), ("llama.cpp", "llama.cpp-chat")):
      job = {
        "runtimeName": runtime_name,
        "profileName": "qwen4",
        "jobSpec": {"kind": kind, "payload": {"model": "qwen4"}}
      }
      self.assertTrue(models.is_logical_qwen4_pool_job(job), runtime_name)

  def test_qwen4_pool_alias_is_exact_and_not_a_variant_or_quantization(self):
    # A host variant or quantization names an exact model, not the logical pool.
    for name in ("qwen4-iq4-xs", "qwen4-35b-a3b-compact", "qwen"):
      job = {
        "runtimeName": "llama.cpp",
        "profileName": name,
        "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": name}}
      }
      self.assertFalse(models.is_logical_qwen4_pool_job(job), name)
    self.assertFalse(models.is_logical_qwen4_pool_job({"runtimeName": "llama.cpp"}))
    self.assertTrue(models.is_logical_qwen4_pool_job({
      "runtimeName": "llama.cpp",
      "jobSpec": {"kind": "llama.cpp-chat", "payload": {"model": "QWEN4"}}
    }))

  def test_llm_pool_alias_is_exact_and_distinct_from_qwen4(self):
    job = {
      "runtimeName": "llm",
      "profileName": "llm",
      "jobSpec": {"kind": "llm-chat", "payload": {"model": "llm"}}
    }
    self.assertTrue(models.is_logical_llm_pool_job(job))
    self.assertFalse(models.is_logical_qwen4_pool_job(job))
    self.assertFalse(models.is_logical_llm_pool_job({
      "runtimeName": "llama.cpp",
      "profileName": "llm-fast",
      "jobSpec": {"payload": {"model": "llm-fast"}}
    }))

  def test_llm_pool_rewrites_the_selected_provider_model_and_glimmer_effort(self):
    pool_job = {
      "runtimeName": "llm",
      "profileName": "llm",
      "modelAlias": "llm",
      "modelRoutingName": "llm",
      "jobSpec": {
        "kind": "llm-chat",
        "poolRequirements": {"capabilities": ["text", "tools"], "contextLength": 262144},
        "payload": {
          "model": "llm",
          "reasoning_effort": "xhigh",
          "messages": [{"role": "user", "content": "hello"}]
        }
      }
    }
    routed = models.llm_pool_job_for_runtime(
      pool_job, "glimmer", "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    )
    self.assertEqual(routed["runtimeName"], "glimmer")
    self.assertEqual(routed["profileName"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")
    self.assertEqual(routed["jobSpec"]["kind"], "glimmer-chat")
    self.assertEqual(routed["jobSpec"]["payload"]["model"], "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K")
    self.assertEqual(routed["jobSpec"]["payload"]["chat_template_kwargs"], {"reasoning_effort": "xhigh"})
    self.assertNotIn("reasoning_effort", routed["jobSpec"]["payload"])
    self.assertNotIn("poolRequirements", routed["jobSpec"])
    self.assertNotIn("modelAlias", routed)
    self.assertNotIn("modelRoutingName", routed)

  def test_llm_pool_promotes_high_effort_to_xhigh_for_qwen4_and_glimmer(self):
    def pool_job(effort):
      return {
        "runtimeName": "llm",
        "profileName": "llm",
        "jobSpec": {
          "kind": "llm-chat",
          "payload": {"model": "llm", "reasoning_effort": effort,
                      "messages": [{"role": "user", "content": "hello"}]}
        }
      }
    qwen = models.llm_pool_job_for_runtime(
      pool_job("high"), "llama.cpp", "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF"
    )
    self.assertEqual(qwen["jobSpec"]["payload"]["reasoning_effort"], "xhigh")
    glimmer = models.llm_pool_job_for_runtime(
      pool_job("high"), "glimmer", "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    )
    self.assertEqual(
      glimmer["jobSpec"]["payload"]["chat_template_kwargs"], {"reasoning_effort": "xhigh"}
    )
    self.assertNotIn("reasoning_effort", glimmer["jobSpec"]["payload"])
    low = models.llm_pool_job_for_runtime(pool_job("low"), "llama.cpp", "qwen4-model")
    self.assertEqual(low["jobSpec"]["payload"]["reasoning_effort"], "low")

  def test_llm_pool_rewrite_restores_effort_after_glimmer_rewrite(self):
    # A job first rewritten for glimmer (effort moved into
    # chat_template_kwargs) and then re-dispatched to llama.cpp must
    # keep its effort, or the external-overflow eligibility check sees
    # no effort and never flags it.
    glimmer = models.llm_pool_job_for_runtime(
      {"runtimeName": "llm", "profileName": "llm",
       "jobSpec": {"kind": "llm-chat",
                   "payload": {"model": "llm", "reasoning_effort": "high",
                               "messages": [{"role": "user", "content": "hi"}]}}},
      "glimmer", "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
    )
    self.assertNotIn("reasoning_effort", glimmer["jobSpec"]["payload"])
    llama = models.llm_pool_job_for_runtime(glimmer, "llama.cpp", "qwen4-model")
    self.assertEqual(llama["jobSpec"]["payload"]["reasoning_effort"], "xhigh")

  def test_llm_capabilities_require_positive_evidence_for_tools_and_images(self):
    qwen = "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF"
    self.assertEqual(
      models.llm_pool_capabilities("llama.cpp", qwen, {"runtimeMode": "llama.cpp-openai"}, {"visionAvailable": True}),
      {"text", "tools", "image"}
    )
    self.assertEqual(
      models.llm_pool_capabilities("llama.cpp", "owner/unknown-model", {"runtimeMode": "llama.cpp-openai"}, {"visionAvailable": False}),
      {"text"}
    )
    self.assertEqual(
      models.llm_pool_capabilities("llama.cpp", "owner/unknown-model", {
        "runtimeMode": "llama.cpp-openai", "llmCapabilities": ["text", "tools"]
      }, {"visionAvailable": False}),
      {"text", "tools"}
    )

  def test_llm_pool_members_are_exact_chat_models_not_other_gpu_runtimes(self):
    glimmer = "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"
    members = models.llm_pool_member_candidates([
      {
        "runtimeName": "llama.cpp", "runtimeMode": "llama.cpp-openai",
        "openaiModelId": "owner/custom-chat", "contextLength": 65536,
        "visionAvailable": False
      },
      {
        "runtimeName": "glimmer", "runtimeMode": "llama.cpp-openai",
        "openaiModelId": glimmer, "contextLength": 262144,
        "visionAvailable": True
      },
      {
        "runtimeName": "strata", "runtimeMode": "strata-openai",
        "model": "qwen4-live", "modelAliases": {"qwen4": "qwen4-live"},
        "contextLength": 262144, "visionAvailable": True
      },
      {"runtimeName": "ollama", "runtimeMode": "native-ollama", "defaultContextLength": 32768},
      {"runtimeName": "comfyui", "runtimeMode": "native-comfyui"}
    ], [{"name": "local:latest"}])
    self.assertEqual(
      {(item["runtimeName"], item["modelName"]) for item in members},
      {
        ("llama.cpp", "owner/custom-chat"),
        ("glimmer", glimmer),
        ("strata", "qwen4-live"),
        ("ollama", "local:latest")
      }
    )
    glimmer_member = next(item for item in members if item["runtimeName"] == "glimmer")
    self.assertEqual(glimmer_member["jobKind"], "glimmer-chat")
    self.assertEqual(glimmer_member["capabilities"], {"text", "tools", "image"})
    self.assertTrue(models.llm_pool_member_matches(glimmer_member, ["text", "tools", "image"], 262144))
    self.assertFalse(models.llm_pool_member_matches(glimmer_member, ["text", "image"], 262145))
    self.assertFalse(models.llm_pool_member_matches(members[0], ["tools"], 65536))

  def test_llm_pool_excludes_ollama_embedding_models_from_chat(self):
    self.assertEqual(
      models.llm_pool_capabilities("ollama", "mxbai-embed-large:latest", {}, {"capabilities": ["embedding"]}),
      set()
    )
    self.assertEqual(
      models.llm_pool_capabilities("ollama", "qwen3.8:27b", {}, {"capabilities": ["completion", "vision", "tools"]}),
      {"text", "tools", "image"}
    )
    members = models.llm_pool_member_candidates(
      [{"runtimeName": "ollama", "runtimeMode": "native-ollama", "defaultContextLength": 32768}],
      [
        {"name": "mxbai-embed-large:latest", "capabilities": ["embedding"]},
        {"name": "qwen3.8:27b", "capabilities": ["completion", "vision", "tools"]},
      ],
    )
    by_name = {item["modelName"]: item for item in members}
    self.assertFalse(models.llm_pool_member_matches(by_name["mxbai-embed-large:latest"], ["text"]))
    self.assertTrue(models.llm_pool_member_matches(by_name["qwen3.8:27b"], ["text", "tools", "image"]))

  def test_decode_metrics_exclude_prefill_rates(self):
    result = {"eval_count": 20, "eval_duration": 1_000_000_000}
    self.assertEqual(metrics.ollama_generation_metrics(result)["tokens_per_second"], 20)
    self.assertEqual(metrics.ollama_generation_metrics(dict(result, eval_duration=1)), {})

  def test_chat_metrics_include_valid_prompt_and_decode_timing(self):
    result = {
      "usage": {"prompt_tokens": 80, "completion_tokens": 20},
      "timings": {"prompt_n": 80, "prompt_ms": 1000, "predicted_n": 20, "predicted_ms": 2000}
    }
    self.assertEqual(metrics.chat_generation_metrics(result), {
      "prompt_tokens": 80,
      "cached_prompt_tokens": 0,
      "prompt_seconds": 1.0,
      "prompt_tokens_per_second": 80.0,
      "output_tokens": 20,
      "generation_seconds": 2.0,
      "tokens_per_second": 10.0
    })
    invalid = dict(result, timings={"prompt_n": 80, "prompt_ms": 0, "predicted_n": 20, "predicted_ms": 1})
    self.assertNotIn("generation_seconds", metrics.chat_generation_metrics(invalid))

  def test_throughput_requires_enough_samples_on_both_hosts(self):
    local = {"hostId": "a", "throughputSampleCount": 3, "measuredTokensPerSecond": 10}
    peer = {"hostId": "b", "throughputSampleCount": 2, "measuredTokensPerSecond": 20}
    choose = routing.select_fastest_route_candidate
    self.assertEqual(choose([local, peer], "a"), (local, "capacity-score"))
    peer["throughputSampleCount"] = 3
    self.assertEqual(choose([local, peer], "a"), (peer, "measured-throughput"))

  def test_llm_pool_prefers_idle_entry_host_over_peer_glimmer(self):
    # Mac's Glimmer runs under the llama.cpp runtime (tier 1); mriczo's
    # glimmer runtime (tier 0) must not steal idle Mac submissions.
    local = {
      "hostId": "macstudio", "runtimeName": "llama.cpp",
      "resolvedModel": "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 12, "estimatedLoadSeconds": 0
    }
    peer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "resolvedModel": "Glimmer",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 5, "estimatedLoadSeconds": 0
    }
    selected, _policy = routing.select_llm_pool_candidate([peer, local], "macstudio")
    self.assertIs(selected, local)

  def test_llm_pool_prioritizes_glimmer_over_qwen4_when_both_idle(self):
    qwen = {
      "hostId": "swac", "runtimeName": "llama.cpp", "resolvedModel": "qwen4-swac",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 9, "estimatedLoadSeconds": 0, "routePriority": 0
    }
    glimmer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "resolvedModel": "Glimmer",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 5, "estimatedLoadSeconds": 0, "routePriority": 0
    }
    selected, policy = routing.select_llm_pool_candidate([qwen, glimmer], "mriczo")
    self.assertIs(selected, glimmer)
    self.assertEqual(policy, "llm-expected-latency")

  def test_llm_pool_selects_first_idle_host_by_priority_before_latency(self):
    mriczo = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True,
      "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 50, "routePriority": 300
    }
    swac = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True,
      "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 5, "routePriority": 200
    }
    macstudio = {
      "hostId": "macstudio", "runtimeName": "llama.cpp", "available": True,
      "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 1, "routePriority": 100
    }
    selected, policy = routing.select_llm_pool_candidate([macstudio, swac, mriczo], "macstudio")
    self.assertIs(selected, mriczo)
    self.assertEqual(policy, "llm-priority-immediate")

    swac["immediate"] = False
    selected, _ = routing.select_llm_pool_candidate([macstudio, swac, mriczo], "macstudio")
    self.assertIs(selected, mriczo)

    mriczo["immediate"] = False
    selected, policy = routing.select_llm_pool_candidate([macstudio, swac, mriczo], "macstudio")
    self.assertIs(selected, macstudio)
    self.assertEqual(policy, "llm-priority-immediate")

  def test_llm_pool_never_selects_ollama(self):
    warm_ollama = {
      "hostId": "macstudio", "runtimeName": "ollama", "resolvedModel": "qwen3.8:27b",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0
    }
    cold_glimmer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "resolvedModel": "Glimmer",
      "available": True, "immediate": True, "warm": False, "queueDepth": 0,
      "estimatedCallSeconds": 10, "estimatedLoadSeconds": 20
    }
    selected, _policy = routing.select_llm_pool_candidate([warm_ollama, cold_glimmer], "mriczo")
    self.assertIs(selected, cold_glimmer)

    # Ollama alone is not a pool destination: the generic pool defers
    # rather than falling back to an explicitly-requested-only runtime.
    selected, policy = routing.select_llm_pool_candidate([warm_ollama], "mriczo")
    self.assertIsNone(selected)
    self.assertEqual(policy, "llm-no-compatible-route")

  def test_llm_pool_prefers_busy_glimmer_over_immediate_ollama(self):
    busy_glimmer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "resolvedModel": "Glimmer",
      "available": True, "immediate": False, "warm": True, "queueDepth": 1,
      "estimatedCallSeconds": 10, "estimatedLoadSeconds": 0
    }
    immediate_ollama = {
      "hostId": "macstudio", "runtimeName": "ollama", "resolvedModel": "qwen3.8:27b",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0
    }
    selected, _policy = routing.select_llm_pool_candidate([busy_glimmer, immediate_ollama], "mriczo")
    self.assertIs(selected, busy_glimmer)

  def test_llm_pool_prefers_busy_qwen4_over_immediate_ollama(self):
    busy_qwen4 = {
      "hostId": "swac", "runtimeName": "llama.cpp",
      "resolvedModel": "jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF",
      "available": True, "immediate": False, "warm": True, "queueDepth": 1,
      "estimatedCallSeconds": 5, "estimatedLoadSeconds": 0
    }
    immediate_ollama = {
      "hostId": "macstudio", "runtimeName": "ollama", "resolvedModel": "qwen3.8:27b",
      "available": True, "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0
    }
    selected, _policy = routing.select_llm_pool_candidate([busy_qwen4, immediate_ollama], "mriczo")
    self.assertIs(selected, busy_qwen4)

  def test_llm_pool_uses_glimmer_only_when_no_qwen4_destination_is_available(self):
    unavailable_qwen = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": False,
      "immediate": False, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0
    }
    glimmer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True,
      "immediate": True, "warm": True, "queueDepth": 0,
      "estimatedCallSeconds": 10, "estimatedLoadSeconds": 0
    }
    selected, _policy = routing.select_llm_pool_candidate([unavailable_qwen, glimmer], "mriczo")
    self.assertIs(selected, glimmer)

  def test_llm_pool_prefers_idle_glimmer_over_queued_qwen4(self):
    busy_qwen = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True,
      "immediate": False, "warm": True, "queueDepth": 1, "estimatedCallSeconds": 3,
      "estimatedLoadSeconds": 0, "routePriority": 100
    }
    cold_glimmer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True,
      "immediate": True, "warm": False, "queueDepth": 0, "estimatedCallSeconds": 10,
      "estimatedLoadSeconds": 20, "routePriority": 0
    }
    selected, policy = routing.select_llm_pool_candidate([busy_qwen, cold_glimmer], "mriczo")
    self.assertIs(selected, cold_glimmer)
    self.assertEqual(policy, "llm-expected-latency")

  def test_llm_pool_keeps_glimmer_first_when_no_host_is_immediate(self):
    busy_glimmer = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True,
      "immediate": False, "warm": True, "queueDepth": 1, "estimatedCallSeconds": 3,
      "estimatedLoadSeconds": 0
    }
    cold_qwen = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True,
      "immediate": False, "warm": False, "queueDepth": 0, "estimatedCallSeconds": 10,
      "estimatedLoadSeconds": 20
    }
    selected, policy = routing.select_llm_pool_candidate([busy_glimmer, cold_qwen], "mriczo")
    self.assertIs(selected, busy_glimmer)
    self.assertEqual(policy, "llm-least-loaded")

  def test_llm_pool_does_not_assume_an_unknown_cold_load_is_zero(self):
    warm = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True, "immediate": True, "warm": True,
      "queueDepth": 0, "estimatedCallSeconds": 6, "estimatedLoadSeconds": 0
    }
    unknown_cold = {
      "hostId": "mriczo", "runtimeName": "llama.cpp", "available": True, "immediate": True, "warm": False,
      "queueDepth": 0, "estimatedCallSeconds": 1, "estimatedLoadSeconds": None
    }
    selected, _policy = routing.select_llm_pool_candidate([warm, unknown_cold], "mriczo")
    self.assertIs(selected, warm)

  def test_llm_pool_uses_prompt_and_decode_speed_as_latency_tiebreakers(self):
    slow = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True, "immediate": True, "warm": True,
      "queueDepth": 0, "estimatedCallSeconds": 5, "estimatedLoadSeconds": 0,
      "measuredPromptTokensPerSecond": 300, "measuredTokensPerSecond": 40
    }
    fast = {
      "hostId": "mriczo", "runtimeName": "llama.cpp", "available": True, "immediate": True, "warm": True,
      "queueDepth": 0, "estimatedCallSeconds": 5, "estimatedLoadSeconds": 0,
      "measuredPromptTokensPerSecond": 700, "measuredTokensPerSecond": 100
    }
    selected, _policy = routing.select_llm_pool_candidate([slow, fast], "mriczo")
    self.assertIs(selected, fast)

  def test_llm_pool_queue_depth_cap_forwards_past_a_full_local_host(self):
    local = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True, "immediate": True,
      "warm": True, "queueDepth": 3, "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0
    }
    peer = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True, "immediate": True,
      "warm": True, "queueDepth": 0, "estimatedCallSeconds": 9, "estimatedLoadSeconds": 0
    }
    selected, _policy = routing.select_llm_pool_candidate([local, peer], "mriczo", max_queue_depth=3)
    self.assertIs(selected, peer)
    # Without a cap the faster local host still wins.
    selected, _policy = routing.select_llm_pool_candidate([local, peer], "mriczo")
    self.assertIs(selected, local)

  def test_llm_pool_queue_depth_cap_still_serves_when_all_hosts_are_full(self):
    local = {
      "hostId": "mriczo", "runtimeName": "glimmer", "available": True, "immediate": False,
      "warm": True, "queueDepth": 4, "estimatedCallSeconds": 3, "estimatedLoadSeconds": 0
    }
    peer = {
      "hostId": "swac", "runtimeName": "llama.cpp", "available": True, "immediate": False,
      "warm": True, "queueDepth": 5, "estimatedCallSeconds": 9, "estimatedLoadSeconds": 0
    }
    selected, _policy = routing.select_llm_pool_candidate([local, peer], "mriczo", max_queue_depth=3)
    self.assertIs(selected, local)


class RoutingTableTests(unittest.TestCase):
  FALLBACKS = {
    "routePriority": 0,
    "throughputPriorModel": "",
    "throughputPriorTokensPerSecond": 0.0,
    "maxQueueDepth": 3,
    "poolRuntimes": None,
    "queueWaitSeconds": 30.0,
    "latencyGuidelineIntervalSeconds": 5.0,
    "externalOverflowWaitSeconds": 120.0,
    "externalOverflowRuntimes": ["strata", "glimmer", "llama.cpp", "qwen4_fast", "llm"],
    "externalOverflowEfforts": ["high", "xhigh"],
    "codexOverflowModel": "gpt-6-luna",
    "codexOverflowEffort": "xhigh",
    "codexOverflowEfforts": ["high"],
    "commandcodeOverflowModels": ["default-model"],
    "commandcodeOverflowEfforts": ["xhigh"],
    "commandcodeOverflowEffortModels": ["deepseek/deepseek-v4.1-flash"],
    "commandcodeOverflowBlacklist": ["gpt-*"],
    "commandcodeOverflowThreshold": 3,
  }

  def build(self, fields):
    return routing_table.build_routing_table(fields, dict(self.FALLBACKS))

  def test_missing_fields_fall_back_to_env_defaults(self):
    table = self.build({})
    self.assertEqual(table["queueWaitSeconds"], 30.0)
    self.assertEqual(table["externalOverflowWaitSeconds"], 120.0)
    self.assertEqual(table["codexOverflow"], {"model": "gpt-6-luna", "effort": "xhigh", "efforts": ["high"]})
    self.assertEqual(table["commandcodeOverflow"], {
      "models": ["default-model"], "efforts": ["xhigh"],
      "effortModels": ["deepseek/deepseek-v4.1-flash"],
      "blacklist": ["gpt-*"], "threshold": 3})
    self.assertIsNone(table["poolRuntimes"])

  def test_overflow_effort_partitions_and_effort_models(self):
    table = self.build({
      "codex overflow efforts": '["high", "xhigh"]',
      "commandcode overflow efforts": '["medium"]',
      "commandcode overflow effort models": '["deepseek/deepseek-v4.1-flash-fast"]',
    })
    self.assertEqual(table["codexOverflow"]["efforts"], ["high", "xhigh"])
    self.assertEqual(table["commandcodeOverflow"]["efforts"], ["medium"])
    self.assertEqual(table["commandcodeOverflow"]["effortModels"], ["deepseek/deepseek-v4.1-flash-fast"])

  def test_empty_effort_partition_is_honored_not_fallback(self):
    table = self.build({"codex overflow efforts": "[]", "commandcode overflow efforts": "[]"})
    self.assertEqual(table["codexOverflow"]["efforts"], [])
    self.assertEqual(table["commandcodeOverflow"]["efforts"], [])

  def test_commandcode_blacklist_filters_gpt_ids_from_all_lists(self):
    table = self.build({
      "commandcode overflow models": '["deepseek/deepseek-v4.1-flash", "gpt-6-luna", "gpt-5.6-sol"]',
      "commandcode overflow effort models": '["deepseek/deepseek-v4.1-flash", "gpt-6-luna"]',
    })
    self.assertEqual(table["commandcodeOverflow"]["models"], ["deepseek/deepseek-v4.1-flash"])
    self.assertEqual(table["commandcodeOverflow"]["effortModels"], ["deepseek/deepseek-v4.1-flash"])
    self.assertEqual(table["commandcodeOverflow"]["blacklist"], ["gpt-*"])

  def test_commandcode_blacklist_field_overrides_fallback(self):
    table = self.build({
      "commandcode overflow blacklist": '["stealth/*"]',
    })
    self.assertEqual(table["commandcodeOverflow"]["blacklist"], ["stealth/*"])
    self.assertEqual(table["commandcodeOverflow"]["models"], ["default-model"])
    self.assertEqual(table["commandcodeOverflow"]["effortModels"], ["deepseek/deepseek-v4.1-flash"])

  def test_empty_commandcode_list_still_falls_back_before_blacklist(self):
    table = self.build({"commandcode overflow models": "[]", "commandcode overflow effort models": "[]"})
    self.assertEqual(table["commandcodeOverflow"]["models"], ["default-model"])
    self.assertEqual(table["commandcodeOverflow"]["effortModels"], ["deepseek/deepseek-v4.1-flash"])

  def test_table_wins_over_fallbacks(self):
    table = self.build({
      "queue wait seconds": 45,
      "external overflow wait seconds": 90,
      "codex overflow model": "gpt-6-luna",
      "codex overflow effort": "high",
      "commandcode overflow threshold": 5,
      "queue depth cap": 7,
      "route priority": 100,
    })
    self.assertEqual(table["queueWaitSeconds"], 45.0)
    self.assertEqual(table["externalOverflowWaitSeconds"], 90.0)
    self.assertEqual(table["codexOverflow"]["effort"], "high")
    self.assertEqual(table["commandcodeOverflow"]["threshold"], 5)
    self.assertEqual(table["maxQueueDepth"], 7)
    self.assertEqual(table["routePriority"], 100)

  def test_json_text_lists_are_parsed_normalized_and_deduped(self):
    table = self.build({
      "llm pool runtimes": '["Glimmer", "llama.cpp", "glimmer"]',
      "external overflow runtimes": '["glimmer", "llm"]',
      "external overflow efforts": '["HIGH", "xhigh", "high"]',
      "commandcode overflow models": '["a-model", "b-model"]',
    })
    self.assertEqual(table["poolRuntimes"], ["glimmer", "llama.cpp"])
    self.assertEqual(table["externalOverflowRuntimes"], ["glimmer", "llm"])
    self.assertEqual(table["externalOverflowEfforts"], ["high", "xhigh"])
    self.assertEqual(table["commandcodeOverflow"]["models"], ["a-model", "b-model"])

  def test_invalid_values_fall_back(self):
    table = self.build({
      "queue wait seconds": "soon",
      "latency guideline interval seconds": -4,
      "external overflow runtimes": '["glimmer", 42]',  # non-string item: unparseable
      "commandcode overflow threshold": 0,
      "throughput prior tokens per second": float("inf"),
    })
    self.assertEqual(table["queueWaitSeconds"], 30.0)
    self.assertEqual(table["latencyGuidelineIntervalSeconds"], 1.0)  # clamped, as before
    self.assertEqual(table["externalOverflowRuntimes"], self.FALLBACKS["externalOverflowRuntimes"])
    self.assertEqual(table["commandcodeOverflow"]["threshold"], 1)  # clamped, as before
    self.assertEqual(table["throughputPrior"]["tokensPerSecond"], 0.0)

  def test_numeric_bounds_are_clamped(self):
    table = self.build({"route priority": 200000, "queue depth cap": 5000, "queue wait seconds": -1})
    self.assertEqual(table["routePriority"], 100000)
    self.assertEqual(table["maxQueueDepth"], 1000)
    self.assertEqual(table["queueWaitSeconds"], 0.0)
