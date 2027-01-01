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


# --- ComfyUI workload estimation -------------------------------------------
# ComfyUI does not report LLM-style token usage. Estimate diffusion work from
# the prompt graph and remember the result on the call observation so status
# views never have to re-parse workflow graphs.
_VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".gif"}
_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aiff"}
_IMAGE_KEYS = {"images", "image"}
_VIDEO_KEYS = {"gifs", "gif", "videos", "video"}
_AUDIO_KEYS = {"audio", "audios", "audio_file"}


def _nonnegative_number(value: Any) -> float:
  try:
    parsed = float(value)
  except (TypeError, ValueError, OverflowError):
    return 0.0
  return parsed if math.isfinite(parsed) and parsed > 0 else 0.0


def _nonnegative_int(value: Any) -> int:
  return max(0, int(_nonnegative_number(value)))


def _comfyui_history_entry(result: Any) -> Dict[str, Any]:
  if not isinstance(result, dict):
    return {}
  history = result.get("history")
  if isinstance(history, dict):
    if isinstance(history.get("outputs"), dict) or (
      isinstance(history.get("prompt"), (dict, list))
    ):
      return history
    for value in history.values():
      if isinstance(value, dict) and (
        isinstance(value.get("outputs"), dict)
        or isinstance(value.get("prompt"), (dict, list))
      ):
        return value
    return {}
  if isinstance(result.get("outputs"), dict) and (
    isinstance(result.get("prompt"), (dict, list))
  ):
    return result
  return {}


def _comfyui_prompt_graph(entry: Dict[str, Any]) -> Dict[str, Any]:
  prompt = entry.get("prompt")
  if isinstance(prompt, (list, tuple)) and len(prompt) > 2 and isinstance(prompt[2], dict):
    return prompt[2]
  if isinstance(prompt, dict):
    if isinstance(prompt.get("prompt"), dict):
      return prompt["prompt"]
    return prompt
  return {}


def _comfyui_patch_factor(model_text: str) -> tuple:
  """Approximate (spatial divisor, temporal divisor) for diffusion tokens."""
  lower = str(model_text or "").lower()
  if "ltx" in lower:
    return 32, 8
  if "wan" in lower:
    return 16, 4
  if "minimax" in lower or "h3_" in lower or "_h3" in lower or "hailuo" in lower:
    return 16, 4
  if any(token in lower for token in (
    "sd_xl", "sdxl", "sd1.5", "sd_1.5", "v1-5", "dreamshaper", "juggernaut",
    "pony", "illustrious", "cyberrealistic", "ntrmix",
  )):
    return 8, 1
  return 16, 1


def comfyui_workload_metrics(result: Any) -> Dict[str, Any]:
  """Estimate a ComfyUI job's output and diffusion-token workload.

  Returns persisted observation fields (numbers only). Token counts are an
  estimate of transformer token-steps: latent patches x sampler steps, plus
  an approximate text-encoder token count from prompt characters. Model
  patch factors are approximations; image/video/audio output counts and
  megapixels come from ComfyUI's history output metadata.
  """
  entry = _comfyui_history_entry(result)
  if not entry:
    return {}
  graph = _comfyui_prompt_graph(entry)
  outputs = entry.get("outputs") if isinstance(entry.get("outputs"), dict) else {}

  image_count = video_count = audio_count = 0
  megapixels = 0.0
  image_dims = []
  for node_output in outputs.values():
    if not isinstance(node_output, dict):
      continue
    for key, items in node_output.items():
      if not isinstance(items, list):
        continue
      key_lower = str(key or "").lower()
      if key_lower not in (_IMAGE_KEYS | _VIDEO_KEYS | _AUDIO_KEYS):
        continue
      for item in items:
        if not isinstance(item, dict):
          continue
        filename = str(item.get("filename") or "")
        lower_name = filename.lower()
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        kind = str(metadata.get("kind") or "").lower()
        suffix = "." + lower_name.rsplit(".", 1)[1] if "." in lower_name else ""
        if (
          kind in {"video", "gif"}
          or key_lower in _VIDEO_KEYS
          or suffix in _VIDEO_SUFFIXES
        ):
          video_count += 1
          media_kind = "video"
        elif (
          kind in {"audio"}
          or key_lower in _AUDIO_KEYS
          or suffix in _AUDIO_SUFFIXES
        ):
          audio_count += 1
          media_kind = "audio"
        elif kind in {"image", ""} or key_lower in _IMAGE_KEYS:
          image_count += 1
          media_kind = "image"
        else:
          continue
        if media_kind == "image":
          width = _nonnegative_number(metadata.get("width") or item.get("width"))
          height = _nonnegative_number(metadata.get("height") or item.get("height"))
          if width > 0 and height > 0:
            megapixels += width * height / 1_000_000.0
            image_dims.append((width, height))

  latent_dims = []
  sampler_steps = 0
  model_names = []
  text_chars = 0
  for node in graph.values():
    if not isinstance(node, dict):
      continue
    class_type = str(node.get("class_type") or "")
    class_lower = class_type.lower()
    inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
    if "latent" in class_lower and class_lower.startswith("empty"):
      width = _nonnegative_number(inputs.get("width"))
      height = _nonnegative_number(inputs.get("height"))
      if width > 0 and height > 0:
        batch = max(1, _nonnegative_int(inputs.get("batch_size") or 1))
        length = max(1, _nonnegative_int(inputs.get("length") or 1))
        latent_dims.append((width, height, batch, length))
    if "steps" in inputs and ("sampler" in class_lower or "scheduler" in class_lower):
      sampler_steps += _nonnegative_int(inputs.get("steps"))
    for key in ("unet_name", "ckpt_name", "checkpoint", "model_name", "clip_name"):
      value = inputs.get(key)
      if isinstance(value, str) and value.strip():
        model_names.append(value)
    if "text" in class_lower and ("encode" in class_lower or "prompt" in class_lower):
      text_value = inputs.get("text")
      if text_value is None:
        text_value = inputs.get("prompt")
      if isinstance(text_value, str):
        text_chars += len(text_value)

  spatial_divisor, temporal_divisor = _comfyui_patch_factor(" ".join(model_names))
  latent_tokens = 0
  if latent_dims:
    options = []
    for width, height, batch, length in latent_dims:
      frames = max(1, math.ceil(length / temporal_divisor)) if length > 1 else 1
      options.append(
        math.ceil(width / spatial_divisor) * math.ceil(height / spatial_divisor)
        * frames * batch
      )
    latent_tokens = max(options)
  elif image_dims:
    latent_tokens = sum(
      math.ceil(width / spatial_divisor) * math.ceil(height / spatial_divisor)
      for width, height in image_dims
    )
  diffusion_token_steps = latent_tokens * sampler_steps if sampler_steps > 0 else 0
  text_encoder_tokens = math.ceil(text_chars / 4.0) if text_chars > 0 else 0
  if megapixels <= 0 and image_count and latent_dims:
    width, height, batch, _length = max(latent_dims, key=lambda d: d[0] * d[1] * d[2])
    megapixels = width * height * batch / 1_000_000.0 * max(1, math.ceil(image_count / max(1, batch)))

  metrics: Dict[str, Any] = {}
  if image_count:
    metrics["output images"] = image_count
  if video_count:
    metrics["output videos"] = video_count
  if audio_count:
    metrics["output audio"] = audio_count
  if megapixels > 0:
    metrics["output megapixels"] = round(megapixels, 6)
  if sampler_steps > 0:
    metrics["sampler steps"] = sampler_steps
  if diffusion_token_steps > 0:
    metrics["diffusion token steps"] = int(diffusion_token_steps)
  if text_encoder_tokens > 0:
    metrics["text encoder tokens"] = int(text_encoder_tokens)
  return metrics
