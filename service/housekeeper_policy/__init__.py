"""Pure GPU Housekeeper policy shared across providers."""
from typing import Any


def normalize_text(value: Any) -> str:
  if value is None:
    return ""
  return str(value).strip()
