"""Job tier classification for overflow routing.

Explicit tags always win. Without one, a zero-cost local scan of the prompt
decides: anything carrying code, tools, or a long context stays ``high`` (and
never overflows to a free remote model); short plain-text work with
text-processing verbs is ``low``. The scan never calls a model, so it cannot
itself become a bottleneck.
"""
import re
from typing import Any, Dict

LOW_TIER_ALIASES = {"llm-low", "llm.low", "llm_low", "low"}
_CODE_FENCE = re.compile(r"```")
_CODE_HINT = re.compile(
    r"\b(?:write|implement|fix|refactor|debug|compile|build|port)\b.{0,60}"
    r"\b(?:python|javascript|typescript|rust|golang|java|c\+\+|sql|regex|script|function|class|bug|code)\b",
    re.IGNORECASE,
)
_LOW_VERB = re.compile(
    r"^\s*(?:summari[sz]e|extract|classify|translate|rewrite|paraphrase|"
    r"count|list|rename|convert|reformat|tidy|correct|spellcheck|label|tag|"
    r"categorize|describe|explain briefly|shorten|expand|bullet|json)\b",
    re.IGNORECASE,
)
_MAX_LOW_CHARS = 4096


def _payload_of(job: Dict[str, Any]) -> Dict[str, Any]:
    spec = job.get("jobSpec")
    if isinstance(spec, dict) and isinstance(spec.get("payload"), dict):
        return spec["payload"]
    return {}


def _explicit_tier(job: Dict[str, Any]) -> str:
    for source in (job, _payload_of(job)):
        if isinstance(source, dict):
            value = str(source.get("jobTier") or source.get("tier") or "").strip().lower()
            if value in {"low", "high"}:
                return value
    for name in (job.get("runtimeName"), job.get("profileName"),
                 _payload_of(job).get("model")):
        if str(name or "").strip().lower() in LOW_TIER_ALIASES:
            return "low"
    return ""


def classify_job_tier(job: Dict[str, Any]) -> str:
    """Return ``low`` only for provably text-only work; default ``high``."""
    explicit = _explicit_tier(job)
    if explicit:
        return explicit
    payload = _payload_of(job)
    if payload.get("tools"):
        return "high"
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return "high"
    # Only the latest user turn decides: earlier turns may carry code that
    # this turn merely asks to summarize.
    latest = next(
        (str(item.get("content") or "") for item in reversed(messages)
         if isinstance(item, dict) and item.get("role") == "user"),
        "",
    )
    if not latest or _CODE_FENCE.search(latest) or _CODE_HINT.search(latest) \
            or len(latest) > _MAX_LOW_CHARS:
        return "high"
    return "low" if _LOW_VERB.match(latest) else "high"


def is_low_tier_job(job: Dict[str, Any]) -> bool:
    return classify_job_tier(job) == "low"
