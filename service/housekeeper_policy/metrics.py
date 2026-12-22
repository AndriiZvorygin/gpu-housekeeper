"""Normalize provider token usage and validate decode rates."""
import math
from typing import Any, Dict


# Routing accepts single-sequence decode samples, not aggregate or prefill rates.
MAX_DECODE_TOKENS_PER_SECOND = 10_000


def valid_decode_sample(tokens: int, seconds: float) -> bool:
  return (tokens > 0 and math.isfinite(seconds) and seconds > 0
          and tokens <= seconds * MAX_DECODE_TOKENS_PER_SECOND)


def ollama_generation_metrics(result: Any) -> Dict[str, Any]:
  if not isinstance(result, dict):
    return {}
  try:
    output_tokens = int(result.get("eval_count"))
    eval_duration_ns = float(result.get("eval_duration"))
  except (TypeError, ValueError, OverflowError):
    return {}
  generation_seconds = eval_duration_ns / 1_000_000_000
  if not valid_decode_sample(output_tokens, generation_seconds):
    return {}
  metrics = {
    "output_tokens": output_tokens,
    "generation_seconds": generation_seconds,
    "tokens_per_second": output_tokens / generation_seconds
  }
  try:
    prompt_tokens = max(0, int(result.get("prompt_eval_count") or 0))
    prompt_eval_duration = float(result.get("prompt_eval_duration") or 0) / 1_000_000_000
    if prompt_tokens:
      metrics["prompt_tokens"] = prompt_tokens
      if prompt_eval_duration > 0 and prompt_tokens <= prompt_eval_duration * MAX_DECODE_TOKENS_PER_SECOND:
        metrics["prompt_seconds"] = prompt_eval_duration
        metrics["prompt_tokens_per_second"] = prompt_tokens / prompt_eval_duration
  except (TypeError, ValueError):
    pass
  return metrics


def chat_generation_metrics(result: Any) -> Dict[str, Any]:
  if not isinstance(result, dict):
    return {}
  usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
  timings = result.get("timings") if isinstance(result.get("timings"), dict) else {}
  details = usage.get("prompt_tokens_details")
  if not isinstance(details, dict):
    details = usage.get("input_tokens_details")
  if not isinstance(details, dict):
    details = {}
  try:
    prompt_tokens = max(0, int(usage.get("prompt_tokens") or usage.get("input_tokens") or timings.get("prompt_n") or 0))
    output_tokens = max(0, int(usage.get("completion_tokens") or usage.get("output_tokens") or timings.get("predicted_n") or 0))
    cached_tokens = max(0, int(
      details.get("cached_tokens")
      or details.get("cache_read_tokens")
      or usage.get("cache_read_input_tokens")
      or usage.get("cached_input_tokens")
      or 0
    ))
  except (TypeError, ValueError):
    return {}
  if not prompt_tokens and not output_tokens and not cached_tokens:
    return {}
  metrics = {
    "prompt_tokens": prompt_tokens,
    "cached_prompt_tokens": min(prompt_tokens, cached_tokens),
    "output_tokens": output_tokens
  }
  try:
    prompt_ms = float(timings.get("prompt_ms"))
    prompt_seconds = prompt_ms / 1000.0
    if prompt_tokens > 0 and 0 < prompt_seconds and prompt_tokens <= prompt_seconds * MAX_DECODE_TOKENS_PER_SECOND:
      metrics["prompt_seconds"] = prompt_seconds
      metrics["prompt_tokens_per_second"] = prompt_tokens / prompt_seconds
  except (TypeError, ValueError, OverflowError):
    pass
  try:
    generation_ms = float(timings.get("predicted_ms"))
    generation_seconds = generation_ms / 1000.0
    if valid_decode_sample(output_tokens, generation_seconds):
      metrics["generation_seconds"] = generation_seconds
      metrics["tokens_per_second"] = output_tokens / generation_seconds
  except (TypeError, ValueError, OverflowError):
    pass
  return metrics
