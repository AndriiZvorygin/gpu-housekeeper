"""Rank viable routes by throughput, priors, capacity and latency."""
from typing import Any, Dict, List, Optional


MIN_ROUTE_THROUGHPUT_SAMPLES = 3


def normalize_runtime(item: Dict[str, Any]) -> str:
  return str(item.get("runtimeName") or "").strip().lower()


def select_fastest_route_candidate(
  candidates: List[Dict[str, Any]],
  host_id: str
) -> tuple[Dict[str, Any], str]:
  """Prefer measured speed, then matching benchmark priors, then host rank."""
  measured = len(candidates) > 1 and all(
    int(item.get("throughputSampleCount") or 0) >= MIN_ROUTE_THROUGHPUT_SAMPLES
    and isinstance(item.get("measuredTokensPerSecond"), (int, float))
    and float(item["measuredTokensPerSecond"]) > 0
    for item in candidates
  )
  if measured:
    return max(candidates, key=lambda item: (
      float(item["measuredTokensPerSecond"]), int(item.get("score") or 0),
      item.get("hostId") == host_id, item.get("deviceId") == "gpu0"
    )), "measured-throughput"

  benchmark = len(candidates) > 1 and all(
    isinstance(item.get("benchmarkTokensPerSecond"), (int, float))
    and float(item["benchmarkTokensPerSecond"]) > 0
    for item in candidates
  )
  if benchmark:
    return max(candidates, key=lambda item: (
      float(item["benchmarkTokensPerSecond"]), int(item.get("score") or 0),
      item.get("hostId") == host_id, item.get("deviceId") == "gpu0"
    )), "benchmark-throughput-prior"

  priorities = [int(item.get("routePriority") or 0) for item in candidates]
  if len(candidates) > 1 and max(priorities, default=0) != min(priorities, default=0):
    return max(candidates, key=lambda item: (
      int(item.get("routePriority") or 0), int(item.get("score") or 0),
      item.get("hostId") == host_id, item.get("deviceId") == "gpu0"
    )), "configured-host-priority"

  best_score = max(int(item.get("score") or 0) for item in candidates)
  equally_viable = [item for item in candidates if int(item.get("score") or 0) == best_score]
  call_comparable = len(equally_viable) > 1 and all(
    isinstance(item.get("estimatedCallSeconds"), (int, float))
    for item in equally_viable
  )
  load_comparable = len(equally_viable) > 1 and all(
    item.get("warm") is True or isinstance(item.get("estimatedLoadSeconds"), (int, float))
    for item in equally_viable
  )
  if call_comparable:
    return min(equally_viable, key=lambda item: (
      float(item["estimatedCallSeconds"]), item.get("hostId") != host_id
    )), "call-duration"
  if load_comparable:
    return min(equally_viable, key=lambda item: (
      float(item.get("estimatedLoadSeconds") or 0), item.get("hostId") != host_id
    )), "model-load-time"
  return next((item for item in equally_viable if item.get("hostId") == host_id), equally_viable[0]), "capacity-score"


def _llm_pool_tier(item: Dict[str, Any]) -> int:
  """Rank pool destinations: Glimmer, then Qwen4 family. Ollama is not one."""
  runtime = normalize_runtime(item)
  if runtime == "glimmer":
    return 0
  if runtime in {"strata", "llama.cpp", "qwen4_fast"}:
    return 1
  return 2


def select_llm_pool_candidate(
  candidates: List[Dict[str, Any]],
  host_id: str,
  max_queue_depth: Optional[int] = None
) -> tuple[Any, str]:
  """Choose an eligible generic LLM route by expected completion time.

  Ollama is never a generic-pool destination: it is only used when a
  caller specifically requests an Ollama job, so a warm Ollama model
  cannot win merely because a Glimmer/Qwen4 host is busy or cold. When
  no Glimmer/Qwen4-family host is available the pool defers instead of
  falling back to Ollama. A queue-depth cap keeps load spread across
  the fleet: candidates at or above it are skipped while any candidate
  is below it, so work forwards to a peer host instead of piling onto
  one host's queue. When every host is at or above the cap the job
  still goes to the least-loaded one. Within the pool, idle
  (immediate) hosts beat busy or capacity-waiting ones. When route
  priorities are configured, the highest-priority idle host wins.
  Otherwise a warm, idle entry host beats every peer. Glimmer ranks
  first and Qwen4 destinations as fallback; within a tier, the latency
  rules decide.
  """
  available = [item for item in candidates if item.get("available") and _llm_pool_tier(item) < 2]
  if not available:
    return None, "llm-no-compatible-route"
  pool_base = available
  if max_queue_depth is not None and max_queue_depth > 0:
    under_cap = [
      item for item in available if int(item.get("queueDepth") or 0) < max_queue_depth
    ]
    if under_cap:
      pool_base = under_cap
  immediate = [item for item in pool_base if item.get("immediate")]
  if immediate:
    prioritized = [item for item in immediate if int(item.get("routePriority") or 0) > 0]
    if prioritized:
      return max(prioritized, key=lambda item: (
        int(item.get("routePriority") or 0),
        item.get("hostId") == host_id,
        item.get("warm") is True,
      )), "llm-priority-immediate"
    local_immediate = [item for item in immediate
                       if item.get("hostId") == host_id and item.get("warm") is True]
    pool = local_immediate or immediate
  else:
    pool = pool_base
  priority_ordered = bool(immediate and any(int(item.get("routePriority") or 0) > 0 for item in immediate))
  best_tier = min(_llm_pool_tier(item) for item in pool)
  pool = [item for item in pool if _llm_pool_tier(item) == best_tier]

  def positive(value: Any) -> Any:
    return float(value) if isinstance(value, (int, float)) and value > 0 else None

  call_estimates = [positive(item.get("estimatedCallSeconds")) for item in pool]
  if len(pool) == 1:
    selected = pool[0]
  elif all(value is not None for value in call_estimates):
    def expected_finish(index: int) -> tuple:
      item = pool[index]
      call_seconds = call_estimates[index]
      load_estimate = positive(item.get("estimatedLoadSeconds"))
      load_seconds = 0.0 if item.get("warm") is True else (load_estimate if load_estimate is not None else float("inf"))
      queue_depth = max(0, int(item.get("queueDepth") or 0))
      prompt_speed = positive(item.get("measuredPromptTokensPerSecond")) or 0.0
      decode_speed = positive(item.get("measuredTokensPerSecond")) or 0.0
      return (
        load_seconds + call_seconds * (queue_depth + 1),
        -(prompt_speed + decode_speed),
        not bool(item.get("warm")),
        -int(item.get("score") or 0),
        item.get("hostId") != host_id,
        str(item.get("hostId") or "")
      )
    selected = min(enumerate(pool), key=lambda pair: expected_finish(pair[0]))[1]
  else:
    measured = all(
      int(item.get("throughputSampleCount") or 0) >= MIN_ROUTE_THROUGHPUT_SAMPLES
      and positive(item.get("measuredTokensPerSecond")) is not None
      for item in pool
    )
    if measured:
      selected = max(pool, key=lambda item: (
        float(item.get("measuredTokensPerSecond") or 0),
        float(item.get("measuredPromptTokensPerSecond") or 0),
        bool(item.get("warm")),
        -int(item.get("queueDepth") or 0),
        int(item.get("score") or 0),
        item.get("hostId") == host_id
      ))
    else:
      def fallback(item: Dict[str, Any]) -> tuple:
        load = 0.0 if item.get("warm") is True else positive(item.get("estimatedLoadSeconds"))
        return (
          not bool(item.get("warm")),
          int(item.get("queueDepth") or 0),
          float(load) if load is not None else float("inf"),
          -int(item.get("score") or 0),
          -int(item.get("routePriority") or 0),
          item.get("hostId") != host_id,
          str(item.get("hostId") or "")
        )
      selected = min(pool, key=fallback)

  return selected, ("llm-priority-immediate" if priority_ordered else
                    ("llm-expected-latency" if immediate else "llm-least-loaded"))
