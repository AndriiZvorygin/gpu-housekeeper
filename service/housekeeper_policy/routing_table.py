"""Central routing table: merge routing.pya fields over env fallbacks.

The table governs routing decisions only (pools, thresholds, overflow
targets). Runtime deployment config (URLs, images, secrets) stays in the
environment. Fields are the flat ``routing.pya`` scalars; list-valued
fields carry a JSON array in a ``text`` value, parsed by
``read_pya_observation``'s JSON handling.
"""
import json
import math
from typing import Any, Dict, List, Optional


def parse_text_list(value: Any) -> Optional[List[str]]:
    """Parse a JSON-array or comma-separated string into a normalized list.

    Returns None when the value cannot be parsed as a list of strings, so
    callers fall back to their default instead of trusting a bad table.
    """
    if isinstance(value, (list, tuple)):
        raw_items = list(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, list):
            raw_items = parsed
        else:
            raw_items = [part.strip() for part in text.split(",")]
    else:
        return None
    items: List[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            return None
        normalized = item.strip().lower()
        if normalized and normalized not in items:
            items.append(normalized)
    return items


def _number(value: Any, fallback: Any, *, minimum: Optional[float] = None,
            maximum: Optional[float] = None) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(number):
        return fallback
    if minimum is not None:
        number = max(minimum, number)
    if maximum is not None:
        number = min(maximum, number)
    return number


def _integer(value: Any, fallback: int, *, minimum: Optional[int] = None,
             maximum: Optional[int] = None) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return fallback
    if minimum is not None:
        number = max(minimum, number)
    if maximum is not None:
        number = min(maximum, number)
    return number


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _list_field(fields: Dict[str, Any], key: str, fallback: Optional[List[str]]) -> Optional[List[str]]:
    if key not in fields:
        return fallback
    parsed = parse_text_list(fields.get(key))
    return parsed if parsed is not None else fallback


def _drop_blacklisted(models: List[str], blacklist: List[str]) -> List[str]:
    """Drop model ids named by ``blacklist`` (exact id or ``prefix*`` glob).

    CommandCode serves GPT ids (``gpt-6-luna``) at CommandCode rates; the
    GPT ids belong to the OpenAI Codex route, so overflow must never pick
    them from the CommandCode lists even when a field or env adds them.
    """
    if not blacklist:
        return list(models)
    kept: List[str] = []
    for model in models:
        if any(model == pattern
               or (pattern.endswith("*") and model.startswith(pattern[:-1]))
               for pattern in blacklist):
            continue
        kept.append(model)
    return kept


def build_routing_table(fields: Dict[str, Any], fallbacks: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize routing.pya ``fields`` over ``fallbacks`` (env/defaults).

    A field present but invalid falls back rather than breaking routing.
    ``poolRuntimes`` stays None when unset, meaning "every mapped pool
    runtime" (the pre-table behavior).
    """
    fields = fields if isinstance(fields, dict) else {}
    fallbacks = fallbacks if isinstance(fallbacks, dict) else {}

    def fallback(key: str, default: Any = None) -> Any:
        return fallbacks.get(key, default)

    throughput_model = _text(fields.get("throughput prior model")) or _text(fallback("throughputPriorModel"))
    throughput_tps = _number(
        fields.get("throughput prior tokens per second"),
        fallback("throughputPriorTokensPerSecond", 0.0),
    )
    if throughput_tps <= 0:
        throughput_tps = 0.0
    codex_model = _text(fields.get("codex overflow model")) or _text(fallback("codexOverflowModel"))
    codex_effort = (_text(fields.get("codex overflow effort")) or _text(fallback("codexOverflowEffort"))).lower()
    commandcode_models = _list_field(
        fields, "commandcode overflow models", list(fallback("commandcodeOverflowModels") or []))
    commandcode_effort_models = _list_field(
        fields, "commandcode overflow effort models",
        list(fallback("commandcodeOverflowEffortModels") or []))
    commandcode_blacklist = _list_field(
        fields, "commandcode overflow blacklist",
        list(fallback("commandcodeOverflowBlacklist") or []))
    commandcode_models = _drop_blacklisted(
        commandcode_models or list(fallback("commandcodeOverflowModels") or []),
        commandcode_blacklist)
    commandcode_effort_models = _drop_blacklisted(
        commandcode_effort_models or list(fallback("commandcodeOverflowEffortModels") or []),
        commandcode_blacklist)
    return {
        "routePriority": _integer(
            fields.get("route priority"), int(fallback("routePriority", 0) or 0),
            minimum=-100_000, maximum=100_000),
        "throughputPrior": {"modelName": throughput_model, "tokensPerSecond": throughput_tps},
        "maxQueueDepth": _integer(
            fields.get("queue depth cap"), int(fallback("maxQueueDepth", 3) or 3),
            minimum=0, maximum=1000),
        "poolRuntimes": _list_field(fields, "llm pool runtimes", fallback("poolRuntimes")),
        "queueWaitSeconds": _number(
            fields.get("queue wait seconds"), fallback("queueWaitSeconds", 30.0), minimum=0.0),
        "latencyGuidelineIntervalSeconds": _number(
            fields.get("latency guideline interval seconds"),
            fallback("latencyGuidelineIntervalSeconds", 5.0), minimum=1.0),
        "externalOverflowWaitSeconds": _number(
            fields.get("external overflow wait seconds"),
            fallback("externalOverflowWaitSeconds", 120.0), minimum=0.0),
        "externalOverflowRuntimes": _list_field(
            fields, "external overflow runtimes",
            list(fallback("externalOverflowRuntimes") or [])),
        "externalOverflowEfforts": _list_field(
            fields, "external overflow efforts",
            list(fallback("externalOverflowEfforts") or [])),
        "codexOverflow": {
            "model": codex_model,
            "effort": codex_effort,
            "efforts": _list_field(
                fields, "codex overflow efforts",
                list(fallback("codexOverflowEfforts") or [])),
        },
        "commandcodeOverflow": {
            "models": commandcode_models,
            "efforts": _list_field(
                fields, "commandcode overflow efforts",
                list(fallback("commandcodeOverflowEfforts") or [])),
            "effortModels": commandcode_effort_models,
            "blacklist": commandcode_blacklist,
            "threshold": _integer(
                fields.get("commandcode overflow threshold"),
                int(fallback("commandcodeOverflowThreshold", 3) or 3), minimum=1),
        },
    }
