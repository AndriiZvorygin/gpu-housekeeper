"""Resolve Strata pool aliases and provider-facing job envelopes."""
import json
import re
from typing import Any, Dict, List, Optional

from . import normalize_text


# Verified with llama.cpp /apply-template: false keeps the active tool loop.
TURN_SCOPED_THINKING_MODELS = {
  "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF",
  "jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF",
  "ukisai/Swift-Qwen4-35B-A3B-GGUF",
}

LLM_POOL_RUNTIME_JOB_KINDS = {
  "strata": "strata-chat",
  "llama.cpp": "llama.cpp-chat",
  "glimmer": "glimmer-chat",
  "qwen4_fast": "qwen4-fast-chat",
  "ollama": "ollama-chat",
}
GLIMMER_MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B-INT4-Q4_K"


def normalize_model_aliases(value: Any) -> Dict[str, str]:
  """Normalize per-runtime logical model names to exact provider model IDs."""
  if isinstance(value, str):
    try:
      value = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError) as err:
      raise RuntimeError("GPU_HOUSEKEEPER_STRATA_MODEL_ALIASES must be a JSON object") from err
  if value is None:
    return {}
  if not isinstance(value, dict):
    raise RuntimeError("Strata modelAliases must be a JSON object mapping aliases to exact model IDs")
  aliases: Dict[str, str] = {}
  for raw_alias, raw_model in value.items():
    alias = normalize_text(raw_alias).lower()
    model = normalize_text(raw_model)
    if not alias or not model:
      raise RuntimeError("Strata modelAliases requires non-empty alias and model ID strings")
    aliases[alias] = model
  return aliases


def resolve_glimmer_model(requested_model: str, runtime_entry: Dict[str, Any]) -> str:
  """Resolve the logical Glimmer route to its exact llama.cpp model ID."""
  requested = normalize_text(requested_model)
  if not isinstance(runtime_entry, dict):
    return requested
  if requested.lower() != "glimmer" and not host_pinned_glimmer_alias(requested):
    return requested
  return normalize_text(runtime_entry.get("openaiModelId")) or requested


def host_strata_model_aliases(pool_name: str, host_models: List[Dict[str, Any]]) -> Dict[str, str]:
  """Name each enrolled host's Qwen4 variant `<pool>-<host>` for explicit placement."""
  pool = normalize_text(pool_name).lower()
  aliases: Dict[str, str] = {}
  for item in host_models:
    if not isinstance(item, dict):
      continue
    host_id = normalize_text(item.get("hostId")).lower()
    model = normalize_text(item.get("model"))
    if not host_id or not model or not model.lower().startswith(f"{pool}-"):
      continue
    aliases[f"{pool}-{host_id}"] = model
  return aliases


def strata_model_aliases(
  runtime_entry: Dict[str, Any], runtime_status: Optional[Dict[str, Any]] = None
) -> Dict[str, str]:
  aliases = normalize_model_aliases(runtime_entry.get("modelAliases"))
  configured = normalize_text((runtime_status or {}).get("model"))
  if configured.lower() == "qwen4" or configured.lower().startswith("qwen4-"):
    aliases.setdefault("qwen4", configured)
  return aliases


def host_pinned_pool_alias(name: str) -> str:
  """`<host>` from a `qwen4-<host>` pin, or "" for the pool name and exact model IDs."""
  text = normalize_text(name).lower()
  if not text.startswith("qwen4-") or re.search(r"\d", text[6:]):
    # Provider IDs such as `qwen4-35b-a3b-compact` carry a quantization suffix.
    return ""
  return text[6:].replace("-", ".")


def host_strata_model_target(job: Dict[str, Any]) -> Optional[str]:
  """Return the host named by a `qwen4-<host>` request, or None for pool/exact requests."""
  if normalize_text(job.get("runtimeName")).lower() != "strata":
    return None
  if any(normalize_text(name).lower() == "qwen4" for name in (
    job.get("modelAlias"), job.get("modelRoutingName")
  )):
    return None
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  hosts = [host_pinned_pool_alias(job.get("profileName")), host_pinned_pool_alias(payload.get("model"))]
  pinned = {host for host in hosts if host}
  # Ambiguous pins (a profile naming one host and a payload model naming another)
  # keep the normal pool path instead of guessing.
  return pinned.pop() if len(pinned) == 1 else None


def host_pinned_glimmer_alias(name: str) -> str:
  """`<host>` from a `glimmer-<host>` pin, or "" for the bare alias and exact model IDs."""
  text = normalize_text(name).lower()
  if not text.startswith("glimmer-") or re.search(r"\d", text[8:]):
    # Provider IDs such as `glimmer-1.5-30b` carry a quantization suffix.
    return ""
  return text[8:].replace("-", ".")


def host_glimmer_model_target(job: Dict[str, Any]) -> Optional[str]:
  """Return the host named by a `glimmer-<host>` request, or None for pool/exact requests."""
  if normalize_text(job.get("runtimeName")).lower() != "glimmer":
    return None
  if any(normalize_text(name).lower() == "glimmer" for name in (
    job.get("modelAlias"), job.get("modelRoutingName")
  )):
    return None
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  hosts = [host_pinned_glimmer_alias(job.get("profileName")), host_pinned_glimmer_alias(payload.get("model"))]
  pinned = {host for host in hosts if host}
  # Ambiguous pins (a profile naming one host and a payload model naming another)
  # keep the normal pool path instead of guessing.
  return pinned.pop() if len(pinned) == 1 else None


def resolve_strata_model(
  profile_name: str,
  payload_model: str,
  runtime_entry: Dict[str, Any],
  runtime_status: Optional[Dict[str, Any]] = None
) -> tuple[str, str]:
  """Resolve a logical Strata profile on this host and reject mismatched exact IDs."""
  profile = normalize_text(profile_name)
  requested = normalize_text(payload_model) or profile
  aliases = strata_model_aliases(runtime_entry, runtime_status)
  alias = ""
  if profile.lower() in aliases and (not normalize_text(payload_model) or requested.lower() == profile.lower()):
    alias = profile.lower()
  elif requested.lower() in aliases:
    alias = requested.lower()
  elif host_pinned_pool_alias(profile) or host_pinned_pool_alias(requested):
    # `qwen4-<host>` names a host; the router forwards there. Whichever host
    # executes resolves the pin to its own variant, because `aliases["qwen4"]`
    # is this host's Qwen4 model.
    alias = "qwen4"
  if alias:
    resolved = aliases[alias]
    configured = normalize_text((runtime_status or {}).get("model"))
    if configured and configured != resolved:
      return "", f"Strata alias {alias} maps to {resolved}, but this host is configured for {configured}"
    return resolved, ""
  configured = normalize_text((runtime_status or {}).get("model"))
  if requested and configured and requested != configured:
    return "", f"Strata model is not available on this host: requested {requested}, configured {configured}"
  return requested, ""


def job_with_resolved_model(job: Dict[str, Any], model_name: str) -> Dict[str, Any]:
  """Create a provider-facing envelope using the chosen host's exact model ID."""
  resolved = normalize_text(model_name)
  if not resolved:
    return dict(job)
  result = dict(job)
  result["profileName"] = resolved
  result["resolvedModel"] = resolved
  job_spec = job.get("jobSpec")
  if isinstance(job_spec, dict):
    result_spec = dict(job_spec)
    payload = job_spec.get("payload")
    if isinstance(payload, dict):
      result_payload = dict(payload)
      result_payload["model"] = resolved
      result_spec["payload"] = result_payload
    result["jobSpec"] = result_spec
  return result


def is_logical_llm_pool_job(job: Dict[str, Any]) -> bool:
  """The exact `llm` alias requests capability-aware routing across chat runtimes."""
  # `llm_pool_job_for_runtime` rewrites runtimeName/profileName to the
  # concrete destination; `llmPoolAlias` and the immutable `poolOrigin`
  # stamp keep the job an llm-pool job after the rewrite.
  if normalize_text(job.get("poolOrigin")).lower() == "llm":
    return True
  if normalize_text(job.get("llmPoolAlias")).lower() == "llm":
    return True
  if normalize_text(job.get("runtimeName")).lower() != "llm":
    return False
  names = [job.get("modelAlias"), job.get("modelRoutingName"), job.get("profileName")]
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  names.append(payload.get("model"))
  return any(normalize_text(name).lower() == "llm" for name in names)


def normalize_llm_capabilities(value: Any) -> Optional[set]:
  """Normalize an explicit runtime capability declaration, or None when absent."""
  if value is None:
    return None
  if isinstance(value, dict):
    candidates = [key for key, enabled in value.items() if enabled is True]
  elif isinstance(value, (list, tuple, set)):
    candidates = list(value)
  elif isinstance(value, str):
    candidates = [part.strip() for part in value.split(",")]
  else:
    return set()
  return {
    normalize_text(item).lower()
    for item in candidates
    if normalize_text(item).lower() in {"text", "tools", "image"}
  }


def llm_pool_capabilities(
  runtime_name: str,
  model_name: str,
  runtime_entry: Optional[Dict[str, Any]] = None,
  runtime_status: Optional[Dict[str, Any]] = None
) -> set:
  """Return only supported chat capabilities with configured or observed evidence."""
  runtime = normalize_text(runtime_name).lower()
  model = normalize_text(model_name)
  if runtime not in LLM_POOL_RUNTIME_JOB_KINDS or not model:
    return set()
  entry = runtime_entry if isinstance(runtime_entry, dict) else {}
  status = runtime_status if isinstance(runtime_status, dict) else {}
  if runtime == "ollama" and isinstance(status.get("capabilities"), list):
    # /api/tags advertises the model's real abilities. Embedding-only
    # models (for example mxbai-embed-large) must never become chat
    # candidates; map the advertised chat abilities explicitly.
    advertised = {normalize_text(item).lower() for item in status["capabilities"]}
    if "completion" not in advertised:
      return set()
    capabilities = {"text"}
    if "tools" in advertised:
      capabilities.add("tools")
    if "vision" in advertised:
      capabilities.add("image")
    return capabilities
  configured = normalize_llm_capabilities(entry.get("llmCapabilities"))
  capabilities = {"text"}
  if configured is not None:
    capabilities.update(configured)
  elif model in TURN_SCOPED_THINKING_MODELS or model == GLIMMER_MODEL_ID or model.lower() == "qwen4":
    # These exact model families have existing Housekeeper chat/tool-call paths.
    capabilities.add("tools")
  if isinstance(status.get("toolCallingAvailable"), bool):
    if status["toolCallingAvailable"]:
      capabilities.add("tools")
    else:
      capabilities.discard("tools")
  if isinstance(status.get("visionAvailable"), bool):
    if status["visionAvailable"]:
      capabilities.add("image")
    else:
      capabilities.discard("image")
  elif model == GLIMMER_MODEL_ID:
    # Verified Glimmer builds include the mmproj; a stopped runtime has no live
    # /props response, so retain this exact-model capability until it is probed.
    capabilities.add("image")
  elif "image" in (configured or set()):
    capabilities.add("image")
  return capabilities


def llm_pool_member_candidates(
  runtime_statuses: List[Dict[str, Any]],
  ollama_models: Optional[List[Dict[str, Any]]] = None,
  allowed_runtimes: Optional[set] = None
) -> List[Dict[str, Any]]:
  """Describe exact configured chat models exposed by Housekeeper runtime status.

  ``allowed_runtimes`` is the routing table's pool membership; None means
  every runtime with a known job kind (the pre-table behavior).
  """
  members: List[Dict[str, Any]] = []
  catalog = ollama_models if isinstance(ollama_models, list) else []
  for runtime_status in runtime_statuses if isinstance(runtime_statuses, list) else []:
    if not isinstance(runtime_status, dict):
      continue
    runtime_name = normalize_text(runtime_status.get("runtimeName")).lower()
    if allowed_runtimes is not None and runtime_name not in allowed_runtimes:
      continue
    job_kind = LLM_POOL_RUNTIME_JOB_KINDS.get(runtime_name)
    if not job_kind:
      continue
    model_records: List[Dict[str, Any]] = []
    if runtime_name == "strata":
      current = normalize_text(runtime_status.get("model"))
      if current:
        model_records.append({"name": current})
      aliases = runtime_status.get("modelAliases") if isinstance(runtime_status.get("modelAliases"), dict) else {}
      model_records.extend({"name": normalize_text(value)} for value in aliases.values() if normalize_text(value))
    elif runtime_name == "ollama":
      model_records = [item for item in catalog if isinstance(item, dict)]
    else:
      model_name = normalize_text(runtime_status.get("openaiModelId") or runtime_status.get("model"))
      if model_name:
        model_records.append({"name": model_name})

    seen = set()
    for model_record in model_records:
      model_name = normalize_text(model_record.get("name") or model_record.get("model"))
      if not model_name or model_name in seen:
        continue
      seen.add(model_name)
      details = model_record.get("details") if isinstance(model_record.get("details"), dict) else {}
      raw_context = (
        model_record.get("contextLength") or details.get("context_length")
        or runtime_status.get("contextLength") or runtime_status.get("defaultContextLength")
      )
      try:
        context_length = max(0, int(raw_context or 0))
      except (TypeError, ValueError, OverflowError):
        context_length = 0
      combined_status = {**runtime_status, **model_record}
      members.append({
        "runtimeName": runtime_name,
        "modelName": model_name,
        "jobKind": job_kind,
        "contextLength": context_length,
        "capabilities": llm_pool_capabilities(runtime_name, model_name, combined_status, combined_status),
        "runtimeStatus": runtime_status,
      })
  return members


def llm_pool_member_matches(
  member: Dict[str, Any], requested_capabilities: Any, context_length: Any = 0
) -> bool:
  """Require positive evidence for each requested capability and context size."""
  capabilities = member.get("capabilities") if isinstance(member.get("capabilities"), set) else set()
  if isinstance(requested_capabilities, (list, tuple, set)):
    required = {normalize_text(item).lower() for item in requested_capabilities if normalize_text(item)}
  else:
    required = set()
  if not required.issubset(capabilities):
    return False
  try:
    required_context = max(0, int(context_length or 0))
  except (TypeError, ValueError, OverflowError):
    return False
  try:
    available_context = max(0, int(member.get("contextLength") or 0))
  except (TypeError, ValueError, OverflowError):
    available_context = 0
  return not required_context or available_context >= required_context


def llm_pool_job_for_runtime(job: Dict[str, Any], runtime_name: str, model_name: str) -> Dict[str, Any]:
  """Rewrite a logical pool request to one selected exact provider model."""
  runtime = normalize_text(runtime_name).lower()
  kind = LLM_POOL_RUNTIME_JOB_KINDS.get(runtime)
  model = normalize_text(model_name)
  if not kind or not model:
    raise RuntimeError("llm pool target requires a supported chat runtime and exact model ID")
  result = job_with_resolved_model(job, model)
  result["runtimeName"] = runtime
  result["profileName"] = model
  result["llmPoolAlias"] = "llm"
  result.pop("modelAlias", None)
  result.pop("modelRoutingName", None)
  result.pop("sessionAffinityId", None)
  job_spec = result.get("jobSpec") if isinstance(result.get("jobSpec"), dict) else {}
  provider_spec = dict(job_spec)
  provider_spec["kind"] = kind
  provider_spec.pop("poolRequirements", None)
  payload = provider_spec.get("payload") if isinstance(provider_spec.get("payload"), dict) else {}
  provider_payload = dict(payload)
  provider_payload["model"] = model
  # `llm` pool callers request `high` for deep work; both managed runtimes
  # deploy it at their top reasoning level, `xhigh`. `low` stays `low`.
  if normalize_text(provider_payload.get("reasoning_effort")).lower() == "high":
    provider_payload["reasoning_effort"] = "xhigh"
  if runtime == "glimmer" and provider_payload.get("reasoning_effort"):
    effort = provider_payload.pop("reasoning_effort")
    template_kwargs = provider_payload.get("chat_template_kwargs")
    template_kwargs = dict(template_kwargs) if isinstance(template_kwargs, dict) else {}
    template_kwargs["reasoning_effort"] = effort
    provider_payload["chat_template_kwargs"] = template_kwargs
  elif not provider_payload.get("reasoning_effort"):
    # A previous glimmer rewrite moved the effort into chat_template_kwargs;
    # restore it so re-dispatch to another runtime (and the overflow
    # eligibility check) still sees the caller's requested effort.
    template_kwargs = provider_payload.get("chat_template_kwargs")
    if isinstance(template_kwargs, dict) and template_kwargs.get("reasoning_effort"):
      provider_payload["reasoning_effort"] = template_kwargs["reasoning_effort"]
  provider_spec["payload"] = provider_payload
  result["jobSpec"] = provider_spec
  return result


def is_logical_qwen4_pool_job(job: Dict[str, Any]) -> bool:
  # `qwen4` is the only cross-host logical alias: it is not a provider model or
  # quantization, and each host resolves it to its own exact model ID. The pool
  # is runtime-independent, so Strata publishes it through `modelAliases` and
  # llama.cpp through its configured OpenAI model ID; only the exact alias name
  # selects the pool, never a `qwen4-<variant>` model ID.
  if normalize_text(job.get("poolOrigin")).lower() == "qwen4":
    return True
  names = [job.get("modelAlias"), job.get("modelRoutingName"), job.get("profileName")]
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  names.append(payload.get("model"))
  return any(normalize_text(name).lower() == "qwen4" for name in names)
