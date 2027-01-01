#!/usr/bin/env python3
import argparse
import base64
import errno
import binascii
from concurrent.futures import ThreadPoolExecutor, wait
import copy
from collections import OrderedDict, deque
from hashlib import sha256
import hmac
import html
import http.client
import ipaddress
import json
import math
import os
import re
import shutil
try:
  import resource
except ImportError:  # Windows has no rlimit
  resource = None
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit
from urllib.request import Request, urlopen
import kubernetes_runtime
import pyac_wire
from housekeeper_policy import normalize_text, compaction
from housekeeper_policy import routing_table as routing_table_policy
from housekeeper_policy.models import (
  LLM_POOL_RUNTIME_JOB_KINDS,
  TURN_SCOPED_THINKING_MODELS,
  normalize_model_aliases,
  host_strata_model_aliases,
  strata_model_aliases,
  host_pinned_pool_alias,
  host_strata_model_target,
  host_pinned_glimmer_alias,
  host_glimmer_model_target,
  resolve_glimmer_model,
  resolve_strata_model,
  job_with_resolved_model,
  is_logical_qwen4_pool_job,
  is_logical_llm_pool_job,
  llm_pool_job_for_runtime,
  llm_pool_member_candidates,
  llm_pool_member_matches,
  normalize_llm_capabilities
)
from housekeeper_policy.metrics import (
  MAX_DECODE_TOKENS_PER_SECOND,
  valid_decode_sample,
  ollama_generation_metrics,
  chat_generation_metrics,
  comfyui_workload_metrics
)
from housekeeper_policy.routing import (
  MIN_ROUTE_THROUGHPUT_SAMPLES,
  llm_pool_tier,
  select_fastest_route_candidate,
  select_llm_pool_candidate
)
from housekeeper_policy.tiering import classify_job_tier


import state
from state import (
  _ACTIVE_FORWARDED_JOB_IDS,
  _COMFYUI_PEER_ROUTE_WAIT_SEC,
  _COMFYUI_MODEL_CATALOG_CACHE,
  _EXECUTION_GATES,
  _EXECUTION_LOCK,
  _JOB_CANCEL_EVENTS,
  _JOB_CONTEXT,
  _JOB_REHOME_EVENTS,
  _JOB_REHOME_FAILED_TARGETS,
  _JOB_REHOME_TARGETS,
  _JOB_STATUS_EVENTS,
  _JOBS,
  _LATENCY_GUIDELINE_STATS,
  _LATENCY_LOCK,
  _LATENCY_OBSERVATIONS,
  _LOCK,
  _NATIVE_RUNTIME_LOCK,
  _NATIVE_RUNTIME_PROCESSES,
  _OLLAMA_MODEL_CATALOG_CACHE,
  _DISCOVERED_PEERS,
  _DISCOVERED_PEERS_LOCK,
  _PEER_HEALTH,
  _PEER_QWEN4_MODELS,
  _PEER_QWEN4_MODELS_LOCK,
  _PEER_ROUTE_CACHE,
  _PEER_ROUTE_CACHE_TTL_SEC,
  _PEER_ROUTE_EXECUTOR,
  _PEER_ROUTE_INFLIGHT,
  _PEER_ROUTE_LOCK,
  _PEER_ROUTE_MAX_INFLIGHT,
  _PEER_ROUTE_STATS,
  _PEER_ROUTE_WAIT_SEC,
  _PROFILES,
  _QWEN4_BUSY_PEER_ROUTE_WAIT_SEC,
  _QWEN4_PEER_ROUTE_WAIT_SEC,
  _GLIMMER_ROUTE_LOCK,
  _GLIMMER_ROUTE_RESERVATION_SEC,
  _GLIMMER_ROUTE_RESERVATIONS,
  _GLIMMER_SNAPSHOT_LAST_SESSION,
  _GLIMMER_SNAPSHOT_MAX_ENTRIES,
  _GLIMMER_SNAPSHOT_PERSIST_LOCK,
  _GLIMMER_SNAPSHOT_STATE_ROOT,
  _GLIMMER_SNAPSHOT_TTL_SEC,
  _GLIMMER_SNAPSHOTS,
  _QWEN4_ROUTE_LOCK,
  _QWEN4_ROUTE_RESERVATION_SEC,
  _QWEN4_ROUTE_RESERVATIONS,
  _ROUTE_RETRY_BUDGET_SEC,
  _ROUTE_RETRY_INTERVAL_SEC,
  _ROUTING_ESTIMATE_CACHE,
  _ROUTING_ESTIMATE_CACHE_LOCK,
  _ROUTING_ESTIMATE_CACHE_TTL_SEC,
  _RUNNING_JOB_IDS,
  _RUNTIME_ACTIVITY,
  _RUNTIME_LIFECYCLE_LOCKS,
  _RUNTIME_PAUSED,
  _RUNTIME_PAUSE_EVENTS,
  _SESSION_AFFINITY,
  _SESSION_AFFINITY_MAX_ENTRIES,
  _SESSION_AFFINITY_PERSIST_EVENT,
  _SESSION_AFFINITY_PERSIST_LOCK,
  _SESSION_AFFINITY_TTL_SEC,
  _STARTED_JOB_IDS,
  _STARTUP_LOCK,
  _STARTUP_STATUS,
  _STRATA_CACHE_METRICS,
  _STRATA_CACHE_METRICS_LOCK,
  _STRATA_MODEL_CATALOG_CACHE,
  _STRATA_STATUS_CACHE,
  _STRATA_STATUS_CACHE_LOCK,
  _STRATA_STATUS_CACHE_STALE_SEC,
  _STRATA_STATUS_CACHE_TTL_SEC,
  _STRATA_STATUS_REFRESH_EVENT,
  DEFAULT_LLAMACPP_MODEL_ID,
  DEFAULT_OLLAMA_MODEL_STORE_PATH,
  DEFAULT_RUNTIME_REGISTRY,
  DEFAULT_SOFT_QUEUE_CAP,
  LEGACY_LLAMACPP_MODEL_IDS,
  METRIC_OBSERVATION_RETENTION,
  _SUBMISSION_LOCK,
  DEFAULT_OLLAMA_GPU_STARTUP_GRACE_SECONDS,
  DEFAULT_OLLAMA_GPU_WATCHDOG_INTERVAL_SECONDS,
  DEFAULT_OLLAMA_MIN_GPU_MODEL_FRACTION,
  DEFAULT_PYA_LOADING_DIR,
  JOB_RECORD_ROOT,
  MAX_PYAC_UPLOAD_BYTES,
  MAX_VLIW_PACK_BYTES,
  MODEL_CALL_OBSERVATION_ROOT,
  MODEL_LOADING_OBSERVATION_ROOT,
  OLLAMA_MODEL_PULL_DEFAULT_RAM_REQUIRED_MB,
  OLLAMA_MODEL_PULL_DISK_BUFFER_RATIO,
  OLLAMA_MODEL_PULL_MIN_DISK_BUFFER_MB,
  OLLAMA_VRAM_CONTEXT_BASE_TOKENS,
  OLLAMA_VRAM_DEFAULT_FIXED_HEADROOM_MB,
  OLLAMA_VRAM_DEFAULT_PER_4K_CONTEXT_MB,
  OLLAMA_VRAM_DEFAULT_WEIGHT_HEADROOM,
  OLLAMA_VRAM_NVIDIA_FIXED_HEADROOM_MB,
  OLLAMA_VRAM_NVIDIA_PER_4K_CONTEXT_MB,
  OLLAMA_VRAM_NVIDIA_WEIGHT_HEADROOM,
  QUEUE_OBSERVATION_ROOT,
  ROUTING_CONFIG_ROOT,
  SESSION_AFFINITY_STATE_ROOT,
  VLIW_PACK_CODELET_BYTES,
  VLIW_PACK_HEADER_BYTES,
  CancelledJobError,
  DeviceExecutionGate,
  PeerRequestError,
  RehomeRequestedError,
  RuntimePausedError,
  job_priority,
  parse_job_priority,
)

DEFAULT_IDLE_GRACE_SECONDS = 300
DEFAULT_IDLE_REAPER_INTERVAL_SECONDS = 30
DEFAULT_CAPACITY_WAIT_SECONDS = 1800
DEFAULT_CAPACITY_POLL_SECONDS = 2
# Latency guideline: a queued Strata job that has waited longer than this is a
# candidate to be rehomed to another immediately available host, because a cold
# Strata model only takes ~30s to warm up elsewhere.
DEFAULT_MAX_QUEUE_WAIT_SECONDS = 30.0
DEFAULT_LATENCY_GUIDELINE_INTERVAL_SECONDS = 5.0
# A failed peer rehome cools that host down so another idle peer can be
# picked, and so a job with no idle local destination can reach external
# overflow instead of retrying a rejecting peer every sweep interval.
REHOME_FAILED_PEER_COOLDOWN_SECONDS = 30.0
DEFAULT_PEER_TIMEOUT_MS = 5000
MAX_DISCOVERED_PEERS = 64
MAX_PEER_ENDPOINTS_PER_HOST = 8
DEFAULT_PEER_SUBMIT_RETRY_SECONDS = 300
DEFAULT_PEER_FAILURE_LIMIT = 3
DEFAULT_PEER_COOLDOWN_SECONDS = 60
DEFAULT_PEER_HEALTH_INTERVAL_SECONDS = 15
# Forwarded proxies are reconciled by one watchdog instead of by client polling,
# so a job whose client walked away still reaches a terminal state. A proxy's peer
# keeps terminal records, so a "job not found" only means the peer restarted and
# lost it after this grace window; the lifetime bound stops a proxy from living forever.
DEFAULT_FORWARDED_JOB_WATCHDOG_INTERVAL_SECONDS = 5
DEFAULT_FORWARDED_JOB_WATCHDOG_CONCURRENCY = 8
DEFAULT_FORWARDED_JOB_MISSING_GRACE_SECONDS = 120
DEFAULT_FORWARDED_JOB_MAX_LIFETIME_SECONDS = 6 * 60 * 60
# A local running job that stops publishing stream chunks, or that runs past
# its kind's lifetime bound, is cancelled through the normal cancel path so
# one looping generation cannot hold a GPU slot forever. Stall detection
# needs a chunk signal, so only jobs that have published at least one chunk
# can stall; every kind gets a wall-clock bound (renders run far longer).
DEFAULT_STALLED_JOB_WATCHDOG_INTERVAL_SECONDS = 30
DEFAULT_JOB_STALL_SECONDS = 300
DEFAULT_JOB_MAX_SECONDS = 3600
DEFAULT_COMFYUI_JOB_MAX_SECONDS = 4 * 60 * 60


def utc_now_iso() -> str:
  return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def pya_loading_dir() -> Path:
  return Path(normalize_text(os.environ.get("GPU_HOUSEKEEPER_PYA_DIR")) or DEFAULT_PYA_LOADING_DIR)


def read_pya_observation(path: Path, map_root: str) -> Optional[Dict[str, Any]]:
  fields: Dict[str, Any] = {}
  try:
    lines = path.read_text(encoding="utf-8").splitlines()
  except OSError:
    return None
  if not lines or lines[0].strip() != f"su name {map_root} be json map def":
    return None
  for line in lines[1:]:
    if line.strip() == "prah":
      break
    match = re.fullmatch(r'su name (.+?) ob (text|num|bool) (.+) ya', line.strip())
    if not match:
      continue
    key, kind, raw = match.groups()
    try:
      value = json.loads(raw) if kind == "text" else (float(raw) if kind == "num" else raw == "truth")
    except (TypeError, ValueError, json.JSONDecodeError):
      return None
    fields[key] = value
  if fields.get("schema version") != 1:
    return None
  return fields


def read_loading_observation(path: Path) -> Optional[Dict[str, Any]]:
  fields = read_pya_observation(path, MODEL_LOADING_OBSERVATION_ROOT)
  if not fields or not fields.get("model name") or not fields.get("runtime name"):
    return None
  try:
    seconds = float(fields.get("loading seconds"))
  except (TypeError, ValueError):
    return None
  if not math.isfinite(seconds) or seconds <= 0 or fields.get("loading state") != "cold":
    return None
  return fields


def read_runtime_call_observation(path: Path) -> Optional[Dict[str, Any]]:
  fields = read_pya_observation(path, MODEL_CALL_OBSERVATION_ROOT)
  if not fields or not fields.get("runtime name") or not fields.get("model name") or not fields.get("job kind"):
    return None
  try:
    seconds = float(fields.get("execution seconds"))
  except (TypeError, ValueError):
    return None
  if not math.isfinite(seconds) or seconds <= 0 or fields.get("outcome") not in {"success", "fail"}:
    return None
  return fields


def read_queue_observation(path: Path) -> Optional[Dict[str, Any]]:
  fields = read_pya_observation(path, QUEUE_OBSERVATION_ROOT)
  if not fields or fields.get("event") not in {"submitted", "started", "finished"}:
    return None
  try:
    fields["queued count"] = max(0, int(fields.get("queued count", 0)))
    fields["running count"] = max(0, int(fields.get("running count", 0)))
    fields["soft queue cap"] = max(1, int(fields.get("soft queue cap", DEFAULT_SOFT_QUEUE_CAP)))
  except (TypeError, ValueError):
    return None
  return fields


def model_loading_observations(limit: int = 500) -> List[Dict[str, Any]]:
  root = pya_loading_dir()
  try:
    paths = sorted(root.glob("loading-*.pya"), key=lambda item: item.name, reverse=True)[:max(1, int(limit))]
  except OSError:
    return []
  return [record for path in paths if (record := read_loading_observation(path))]


class MetricsCache:
  """Single refresh worker; readers keep the previous immutable snapshot during I/O."""
  def __init__(self, root: Path):
    self.root = root
    self.lock = threading.Lock()
    self.rows = {"call": {}, "queue": {}}
    self.pending = None

  def refresh(self):
    with self.lock:
      self.pending = {"call": {}, "queue": {}}
    fresh = {}
    try:
      for prefix, reader in (("call", read_runtime_call_observation), ("queue", read_queue_observation)):
        paths = sorted(self.root.glob(f"{prefix}-*.pya"), reverse=True)[:METRIC_OBSERVATION_RETENTION]
        fresh[prefix] = {path.name: row for path in paths if (row := reader(path))}
    except Exception:
      with self.lock:
        self.pending = None
      raise
    with self.lock:
      for prefix, writes in self.pending.items():
        if writes:
          fresh[prefix] = self.merge(fresh[prefix], writes)
      self.rows = fresh
      self.pending = None

  @staticmethod
  def merge(rows, writes):
    # Filenames include the observation UUID. A write also seen by the
    # scanner must only count once, even when it has an older timestamp.
    merged = {**rows, **writes}
    return {name: merged[name] for name in sorted(merged, reverse=True)[:METRIC_OBSERVATION_RETENTION]}

  def add(self, prefix, path):
    reader = read_runtime_call_observation if prefix == "call" else read_queue_observation
    row = reader(path)
    if row:
      with self.lock:
        self.rows[prefix] = self.merge(self.rows[prefix], {path.name: row})
        if self.pending is not None:
          self.pending[prefix][path.name] = row

  def records(self, prefix, limit, since=None):
    with self.lock:
      rows = self.rows[prefix]
    cutoff = since.strftime("%Y%m%dT%H%M%S%fZ") if since else None
    result = []
    for name, row in rows.items():
      if cutoff and name[5:] < cutoff:
        break
      result.append(row)
      if len(result) >= limit:
        break
    return result

  def reconcile(self):
    while True:
      time.sleep(300)
      try:
        self.refresh()
      except Exception as err:
        print(f"[gpu-housekeeper] metrics refresh failed: {err}", flush=True)


_metrics_cache: Optional[MetricsCache] = None


def runtime_call_observations(
  limit: int = METRIC_OBSERVATION_RETENTION, since: Optional[datetime] = None
) -> List[Dict[str, Any]]:
  root = pya_loading_dir()
  if _metrics_cache and _metrics_cache.root == root:
    return _metrics_cache.records("call", limit, since)
  try:
    paths = sorted(root.glob("call-*.pya"), key=lambda item: item.name, reverse=True)
  except OSError:
    return []
  if since is not None:
    # Observation filenames embed a fixed-width UTC stamp, so a string
    # comparison pre-filters stale files before any parsing happens.
    cutoff = since.strftime("%Y%m%dT%H%M%S%fZ")
    paths = [path for path in paths if path.name[5:] >= cutoff]
  paths = paths[:max(1, int(limit))]
  return [record for path in paths if (record := read_runtime_call_observation(path))]


def queue_observations(limit: int = METRIC_OBSERVATION_RETENTION) -> List[Dict[str, Any]]:
  root = pya_loading_dir()
  if _metrics_cache and _metrics_cache.root == root:
    return _metrics_cache.records("queue", limit)
  try:
    paths = sorted(root.glob("queue-*.pya"), key=lambda item: item.name, reverse=True)[:max(1, int(limit))]
  except OSError:
    return []
  return [record for path in paths if (record := read_queue_observation(path))]


def write_pya_observation(
  prefix: str, map_root: str, record: Dict[str, Any], retention: int = 0,
  stamp: Optional[str] = None,
) -> Path:
  lines = [f"su name {map_root} be json map def"]
  for key, value in record.items():
    if isinstance(value, bool):
      encoded = "truth" if value else "false"
      kind = "bool"
    elif isinstance(value, (int, float)):
      encoded = repr(value)
      kind = "num"
    else:
      encoded = json.dumps(str(value), ensure_ascii=False)
      kind = "text"
    lines.append(f"su name {key} ob {kind} {encoded} ya")
  lines.extend(["prah", ""])
  root = pya_loading_dir()
  root.mkdir(parents=True, exist_ok=True)
  stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
  path = root / f"{prefix}-{stamp}-{record['observation id']}.pya"
  with path.open("x", encoding="utf-8") as stream:
    stream.write("\n".join(lines))
    stream.flush()
    os.fsync(stream.fileno())
  if _metrics_cache and _metrics_cache.root == root and prefix in ("call", "queue"):
    _metrics_cache.add(prefix, path)
  if retention > 0:
    paths = sorted(root.glob(f"{prefix}-*.pya"), key=lambda item: item.name, reverse=True)
    for old_path in paths[retention:]:
      try:
        old_path.unlink()
      except OSError:
        pass
  return path


def durable_job_archive_path(remote_job_id: str) -> Path:
  job_id = normalize_text(remote_job_id)
  if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", job_id):
    raise ValueError("invalid durable job id")
  return pya_loading_dir() / "jobs" / f"{job_id}.pya"


def active_durable_job_path(remote_job_id: str) -> Path:
  archive_path = durable_job_archive_path(remote_job_id)
  return archive_path.parent / "active" / archive_path.name


def durable_job_path(remote_job_id: str) -> Path:
  """Return the current active record, falling back to its terminal archive."""
  active_path = active_durable_job_path(remote_job_id)
  return active_path if active_path.is_file() else durable_job_archive_path(remote_job_id)


def set_startup_status(
  state: str, *, restored_jobs: Optional[int] = None, error: str = "", phase: str = ""
) -> None:
  normalized_state = normalize_text(state).lower() or "starting"
  with _STARTUP_LOCK:
    if restored_jobs is None:
      restored_jobs = int(_STARTUP_STATUS.get("restoredJobs") or 0)
    _STARTUP_STATUS.update({
      "state": normalized_state,
      "ready": normalized_state == "ready",
      "restoredJobs": max(0, int(restored_jobs)),
      # Human-readable sub-step so a slow startup is diagnosable from
      # /health instead of looking identical to a stuck one.
      "phase": normalize_text(phase),
      "error": normalize_text(error)
    })


def startup_status() -> Dict[str, Any]:
  with _STARTUP_LOCK:
    return dict(_STARTUP_STATUS)


def wait_for_startup_ready(timeout_seconds: Optional[float] = None) -> bool:
  """Block until startup completes or the timeout elapses.

  Requests arriving while the Housekeeper restores its durable queue
  wait instead of failing with 503, so a restart delays the caller's
  turn instead of killing it. Returns True when ready.
  """
  if timeout_seconds is None:
    try:
      timeout_seconds = float(os.environ.get("GPU_HOUSEKEEPER_STARTUP_WAIT_SEC", "90"))
    except (TypeError, ValueError):
      timeout_seconds = 90.0
  deadline = time.monotonic() + min(300.0, max(0.0, timeout_seconds))
  while not startup_status()["ready"]:
    if time.monotonic() >= deadline:
      return False
    time.sleep(0.1)
  return True


def write_active_job_migration_marker(active_dir: Path) -> None:
  marker = active_dir / ".legacy-flat-jobs-migrated-v1"
  if marker.exists():
    return
  temporary_path = active_dir / f".{marker.name}.{uuid.uuid4().hex}.tmp"
  try:
    with temporary_path.open("x", encoding="utf-8") as stream:
      stream.write("legacy flat job scan completed\n")
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary_path, marker)
    directory_fd = os.open(active_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
      os.fsync(directory_fd)
    finally:
      os.close(directory_fd)
  finally:
    try:
      temporary_path.unlink()
    except FileNotFoundError:
      pass


def persist_durable_job(job: Dict[str, Any]) -> Path:
  """Persist active jobs separately from terminal records kept for diagnostics."""
  remote_job_id = normalize_text(job.get("remoteJobId"))
  archive_path = durable_job_archive_path(remote_job_id)
  active_path = active_durable_job_path(remote_job_id)
  status = normalize_text(job.get("status")).lower()
  path = active_path if status in {"queued", "running"} else archive_path
  record = json.dumps(job, ensure_ascii=False, separators=(",", ":"))
  lines = [
    f"su name {JOB_RECORD_ROOT} be json map def",
    "su name schema version ob num 1 ya",
    f"su name remote job id ob text {json.dumps(remote_job_id)} ya",
    f"su name status ob text {json.dumps(status)} ya",
    f"su name job record ob text {json.dumps(record, ensure_ascii=False)} ya",
    "prah",
    ""
  ]
  path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
  temporary_path = None
  try:
    with tempfile.NamedTemporaryFile(
      mode="w", encoding="utf-8", dir=path.parent,
      prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
      temporary_path = Path(stream.name)
      os.chmod(temporary_path, 0o600)
      stream.write("\n".join(lines))
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary_path, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
      os.fsync(directory_fd)
    finally:
      os.close(directory_fd)
    if path == archive_path:
      try:
        active_path.unlink()
        directory_fd = os.open(active_path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
          os.fsync(directory_fd)
        finally:
          os.close(directory_fd)
      except FileNotFoundError:
        pass
      except OSError as err:
        print(f"[gpu-housekeeper] could not remove terminal job from active queue {remote_job_id}: {normalize_text(err)}", flush=True)
  finally:
    if temporary_path is not None:
      try:
        temporary_path.unlink()
      except FileNotFoundError:
        pass
  status_event = _JOB_STATUS_EVENTS.get(remote_job_id)
  if status_event is not None:
    status_event.set()
    if status in {"success", "fail", "cancelled"}:
      _JOB_STATUS_EVENTS.pop(remote_job_id, None)
  return path


def read_durable_job(path: Path) -> Optional[Dict[str, Any]]:
  fields = read_pya_observation(path, JOB_RECORD_ROOT)
  if not fields:
    return None
  remote_job_id = normalize_text(fields.get("remote job id"))
  encoded_record = fields.get("job record")
  if not remote_job_id or not isinstance(encoded_record, str):
    return None
  try:
    job = json.loads(encoded_record)
  except (TypeError, ValueError, json.JSONDecodeError):
    return None
  if not isinstance(job, dict) or normalize_text(job.get("remoteJobId")) != remote_job_id:
    return None
  if not normalize_text(job.get("runtimeName")) or not normalize_text(job.get("profileName")):
    return None
  if not isinstance(job.get("jobSpec"), (dict, str)):
    return None
  if normalize_text(job.get("status")).lower() not in {"queued", "running", "success", "fail", "cancelled"}:
    return None
  return job


def restore_persisted_jobs() -> List[str]:
  """Restore queued work only; keep terminal records on disk without loading them."""
  jobs_dir = pya_loading_dir() / "jobs"
  active_dir = jobs_dir / "active"
  active_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
  marker = active_dir / ".legacy-flat-jobs-migrated-v1"
  if not marker.is_file():
    try:
      legacy_paths = jobs_dir.glob("job-*.pya")
      for path in legacy_paths:
        active_path = active_dir / path.name
        if active_path.exists():
          continue
        job = read_durable_job(path)
        if not job:
          print(f"[gpu-housekeeper] ignoring invalid legacy durable job record: {path.name}", flush=True)
          continue
        status = normalize_text(job.get("status")).lower()
        if status not in {"queued", "running"}:
          continue
        remote_job_id = normalize_text(job.get("remoteJobId"))
        if not bool(job.get("forwarded", False)) and bool(job.get("cancelRequested", False)):
          job["status"] = "cancelled"
          job["message"] = "cancelled before Housekeeper restart"
          job["finishedAt"] = job.get("finishedAt") or utc_now_iso()
          job["result"] = None
          job["error"] = None
          try:
            persist_durable_job(job)
          except OSError as err:
            raise RuntimeError(f"could not persist cancelled job {remote_job_id}: {normalize_text(err)}") from err
          continue
        if status == "running" and not bool(job.get("forwarded", False)):
          job["status"] = "queued"
          job["message"] = "resuming interrupted job after Housekeeper restart"
          job["startedAt"] = ""
          job["startedEpoch"] = None
        try:
          persist_durable_job(job)
        except OSError as err:
          raise RuntimeError(f"could not migrate active durable job {remote_job_id}: {normalize_text(err)}") from err
      write_active_job_migration_marker(active_dir)
    except OSError as err:
      raise RuntimeError(f"durable queue migration failed: {normalize_text(err)}") from err

  resumed: List[str] = []
  restored = 0

  try:
    for path in active_dir.glob("job-*.pya"):
      job = read_durable_job(path)
      if not job:
        print(f"[gpu-housekeeper] ignoring invalid active durable job record: {path.name}", flush=True)
        continue
      remote_job_id = normalize_text(job.get("remoteJobId"))
      status = normalize_text(job.get("status")).lower()
      forwarded = bool(job.get("forwarded", False))
      if status not in {"queued", "running"}:
        try:
          persist_durable_job(job)
        except OSError as err:
          print(f"[gpu-housekeeper] could not archive terminal active record {remote_job_id}: {normalize_text(err)}", flush=True)
        continue
      if not forwarded and bool(job.get("cancelRequested", False)):
        job["status"] = "cancelled"
        job["message"] = "cancelled before Housekeeper restart"
        job["finishedAt"] = job.get("finishedAt") or utc_now_iso()
        job["result"] = None
        job["error"] = None
        try:
          persist_durable_job(job)
        except OSError as err:
          raise RuntimeError(f"could not persist cancelled job {remote_job_id}: {normalize_text(err)}") from err
        continue
      if not forwarded and status in {"queued", "running"}:
        if status == "running":
          job["status"] = "queued"
          job["message"] = "resuming interrupted job after Housekeeper restart"
          job["startedAt"] = ""
          job["startedEpoch"] = None
        try:
          persist_durable_job(job)
        except OSError as err:
          raise RuntimeError(f"could not checkpoint resumed job {remote_job_id}: {normalize_text(err)}") from err
        resumed.append(remote_job_id)
      with _LOCK:
        _JOBS[remote_job_id] = job
        _JOB_CANCEL_EVENTS[remote_job_id] = threading.Event()
        _JOB_STATUS_EVENTS[remote_job_id] = threading.Event()
        if forwarded:
          _ACTIVE_FORWARDED_JOB_IDS.add(remote_job_id)
      restored += 1
  except OSError as err:
    raise RuntimeError(f"active durable queue scan failed: {normalize_text(err)}") from err

  print(
    f"[gpu-housekeeper] active queue restored: {restored} jobs; resuming {len(resumed)} local jobs",
    flush=True
  )
  return resumed


def record_model_loading(
  *,
  host_id: str,
  runtime_name: str,
  model_name: str,
  loading_seconds: Any,
  load_source: str,
  model_digest: str = "",
  load_identity: str = "",
  observed_at: str = ""
) -> Optional[Dict[str, Any]]:
  try:
    seconds = float(loading_seconds)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(seconds) or seconds <= 0 or not normalize_text(model_name):
    return None
  runtime = normalize_text(runtime_name).lower()
  model = normalize_text(model_name)
  digest = normalize_text(model_digest)
  identity = normalize_text(load_identity)
  if identity and any(
    normalize_text(item.get("runtime name")).lower() == runtime
    and normalize_text(item.get("model name")) == model
    and normalize_text(item.get("load identity")) == identity
    for item in model_loading_observations()
  ):
    return None
  record = {
    "schema version": 1,
    "observation id": str(uuid.uuid4()),
    "host id": normalize_text(host_id),
    "runtime name": runtime,
    "model name": model,
    "model digest": digest,
    "load identity": identity,
    "loading state": "cold",
    "loading seconds": seconds,
    "load source": normalize_text(load_source),
    "observed timestamp": normalize_text(observed_at) or utc_now_iso()
  }
  write_pya_observation("loading", MODEL_LOADING_OBSERVATION_ROOT, record)
  invalidate_routing_estimate_snapshot()
  return record


def model_call_estimates(observations: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
  grouped: Dict[tuple, List[Dict[str, Any]]] = {}
  records = observations if isinstance(observations, list) else runtime_call_observations()
  for record in records:
    key = (
      normalize_text(record.get("runtime name")).lower(),
      normalize_text(record.get("model name")),
      normalize_text(record.get("job kind")).lower()
    )
    grouped.setdefault(key, []).append(record)
  estimates = []
  for (runtime_name, model_name, job_kind), group in grouped.items():
    recent = group[:20]
    successes = [float(record["execution seconds"]) for record in recent if record.get("outcome") == "success"]
    throughput = [
      float(record["generation tokens per second"])
      for record in recent
      if record.get("outcome") == "success"
      and isinstance(record.get("generation tokens per second"), (int, float))
      and 0 < record["generation tokens per second"] <= MAX_DECODE_TOKENS_PER_SECOND
    ]
    prompt_throughput = [
      float(record["prompt tokens per second"])
      for record in recent
      if record.get("outcome") == "success"
      and isinstance(record.get("prompt tokens per second"), (int, float))
      and 0 < record["prompt tokens per second"] <= MAX_DECODE_TOKENS_PER_SECOND
    ]
    failures = sum(1 for record in recent if record.get("outcome") == "fail")
    prompt_records = [
      record for record in recent
      if record.get("outcome") == "success"
      and isinstance(record.get("prompt tokens"), (int, float))
      and float(record.get("prompt tokens") or 0) > 0
    ]
    prompt_tokens = sum(int(record.get("prompt tokens") or 0) for record in prompt_records)
    cached_prompt_tokens = sum(int(record.get("cached prompt tokens") or 0) for record in prompt_records)
    estimates.append({
      "runtimeName": runtime_name,
      "modelName": model_name,
      "jobKind": job_kind,
      "sampleCount": len(successes),
      "failedCount": failures,
      "averageExecutionSeconds": sum(successes) / len(successes) if successes else None,
      "throughputSampleCount": len(throughput),
      "averageTokensPerSecond": sum(throughput) / len(throughput) if throughput else None,
      "promptThroughputSampleCount": len(prompt_throughput),
      "averagePromptTokensPerSecond": sum(prompt_throughput) / len(prompt_throughput) if prompt_throughput else None,
      "promptTokenSampleCount": len(prompt_records),
      "cachedPromptTokens": cached_prompt_tokens,
      "cachedPromptShare": cached_prompt_tokens / prompt_tokens if prompt_tokens else None,
      "lastObservedAt": max(normalize_text(record.get("observed timestamp")) for record in recent)
    })
  return sorted(estimates, key=lambda item: (item["runtimeName"], item["modelName"], item["jobKind"]))


def _parse_observed_timestamp(value: Any) -> Optional[datetime]:
  text = normalize_text(value)
  if not text:
    return None
  try:
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
  except ValueError:
    return None
  if parsed.tzinfo is None:
    parsed = parsed.replace(tzinfo=timezone.utc)
  return parsed


def _nonnegative_token_count(value: Any) -> int:
  try:
    return max(0, int(value))
  except (TypeError, ValueError, OverflowError):
    return 0


_COMFYUI_WORKLOAD_FIELDS = (
  ("outputImages", "output images", "int"),
  ("outputVideos", "output videos", "int"),
  ("outputAudio", "output audio", "int"),
  ("outputMegapixels", "output megapixels", "float"),
  ("samplerSteps", "sampler steps", "int"),
  ("diffusionTokenSteps", "diffusion token steps", "int"),
  ("textEncoderTokens", "text encoder tokens", "int"),
)


def _nonnegative_metric(value: Any) -> float:
  try:
    parsed = float(value)
  except (TypeError, ValueError, OverflowError):
    return 0.0
  return parsed if math.isfinite(parsed) and parsed > 0 else 0.0


def _accumulate_usage_workload(bucket: Dict[str, Any], record: Dict[str, Any]) -> None:
  seconds = _nonnegative_metric(record.get("execution seconds"))
  if seconds > 0:
    bucket["gpuSeconds"] = round(float(bucket.get("gpuSeconds") or 0.0) + seconds, 3)
  for output_key, observation_key, kind in _COMFYUI_WORKLOAD_FIELDS:
    value = _nonnegative_metric(record.get(observation_key))
    if value <= 0:
      continue
    if kind == "int":
      bucket[output_key] = int(bucket.get(output_key) or 0) + int(value)
    else:
      bucket[output_key] = round(float(bucket.get(output_key) or 0.0) + value, 6)


def token_usage_window(
  observations: Optional[List[Dict[str, Any]]] = None, window_hours: float = 24
) -> Dict[str, Any]:
  """Rolling token totals for successful calls, from persisted call observations.

  Output tokens prefer the raw ``output tokens`` field written by
  ``record_runtime_call``; observations persisted before that field existed
  only carry the timing-gated ``generation output tokens`` and are summed
  from that instead. Records without a parseable timestamp, outside the
  window, or with a non-success outcome are excluded.
  """
  try:
    hours = float(window_hours)
  except (TypeError, ValueError):
    hours = 24.0
  if not math.isfinite(hours):
    hours = 24.0
  hours = min(24 * 365, max(0.0, hours))
  end = datetime.now(timezone.utc)
  start = end - timedelta(hours=hours)
  # Pre-filter by filename stamp so a snapshot parses only in-window files;
  # the exact ``observed timestamp`` filter below still applies.
  records = observations if isinstance(observations, list) else runtime_call_observations(
    limit=METRIC_OBSERVATION_RETENTION, since=start - timedelta(minutes=5)
  )
  job_count = 0
  prompt_tokens = 0
  cached_prompt_tokens = 0
  output_tokens = 0
  gpu_seconds = 0.0
  workload_totals = {
    output_key: 0.0 for output_key, _observation_key, _kind in _COMFYUI_WORKLOAD_FIELDS
  }
  by_runtime: Dict[str, Dict[str, int]] = {}
  by_model: Dict[tuple, Dict[str, int]] = {}
  for record in records:
    if normalize_text(record.get("outcome")).lower() != "success":
      continue
    observed_at = _parse_observed_timestamp(record.get("observed timestamp"))
    if observed_at is None or observed_at < start or observed_at > end:
      continue
    prompt = _nonnegative_token_count(record.get("prompt tokens"))
    cached = min(prompt, _nonnegative_token_count(record.get("cached prompt tokens")))
    output = _nonnegative_token_count(record.get("output tokens")) or _nonnegative_token_count(
      record.get("generation output tokens")
    )
    job_count += 1
    prompt_tokens += prompt
    cached_prompt_tokens += cached
    output_tokens += output
    gpu_seconds += _nonnegative_metric(record.get("execution seconds"))
    for output_key, observation_key, _kind in _COMFYUI_WORKLOAD_FIELDS:
      workload_totals[output_key] += _nonnegative_metric(record.get(observation_key))
    runtime_name = normalize_text(record.get("runtime name")).lower()
    if runtime_name:
      bucket = by_runtime.setdefault(runtime_name, {
        "runtimeName": runtime_name, "jobCount": 0,
        "promptTokens": 0, "cachedPromptTokens": 0, "outputTokens": 0
      })
      bucket["jobCount"] += 1
      bucket["promptTokens"] += prompt
      bucket["cachedPromptTokens"] += cached
      bucket["outputTokens"] += output
      _accumulate_usage_workload(bucket, record)
    model_name = normalize_text(record.get("model name"))
    if model_name:
      model_name, model_label = usage_model_identity(runtime_name, model_name)
      key = (runtime_name, model_name)
      bucket = by_model.setdefault(key, {
        "runtimeName": runtime_name, "modelName": model_name, "jobCount": 0,
        "promptTokens": 0, "cachedPromptTokens": 0, "outputTokens": 0
      })
      if model_label:
        bucket["modelLabel"] = model_label
      bucket["jobCount"] += 1
      bucket["promptTokens"] += prompt
      bucket["cachedPromptTokens"] += cached
      bucket["outputTokens"] += output
      _accumulate_usage_workload(bucket, record)
  def with_total(bucket: Dict[str, Any]) -> Dict[str, Any]:
    bucket["totalTokens"] = bucket["promptTokens"] + bucket["outputTokens"]
    if "diffusionTokenSteps" in bucket or "textEncoderTokens" in bucket:
      bucket["workloadTokens"] = int(bucket.get("diffusionTokenSteps") or 0) + int(
        bucket.get("textEncoderTokens") or 0
      )
    return bucket
  return {
    "windowHours": hours,
    "windowStart": start.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    "windowEnd": end.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    "basis": "successful calls only",
    "jobCount": job_count,
    "promptTokens": prompt_tokens,
    "cachedPromptTokens": cached_prompt_tokens,
    "cachedPromptShare": cached_prompt_tokens / prompt_tokens if prompt_tokens else None,
    "outputTokens": output_tokens,
    "totalTokens": prompt_tokens + output_tokens,
    "gpuSeconds": round(gpu_seconds, 3),
    "outputImages": int(workload_totals["outputImages"]),
    "outputVideos": int(workload_totals["outputVideos"]),
    "outputAudio": int(workload_totals["outputAudio"]),
    "outputMegapixels": round(workload_totals["outputMegapixels"], 6),
    "samplerSteps": int(workload_totals["samplerSteps"]),
    "diffusionTokenSteps": int(workload_totals["diffusionTokenSteps"]),
    "textEncoderTokens": int(workload_totals["textEncoderTokens"]),
    "workloadTokens": int(workload_totals["diffusionTokenSteps"] + workload_totals["textEncoderTokens"]),
    "byRuntime": sorted(
      (with_total(bucket) for bucket in by_runtime.values()),
      key=lambda item: (-item["totalTokens"], item["runtimeName"])
    ),
    "byModel": sorted(
      (with_total(bucket) for bucket in by_model.values()),
      key=lambda item: (-item["totalTokens"], item["runtimeName"], item["modelName"])
    )
  }


def model_call_estimate(
  runtime_name: str,
  model_name: str,
  job_kind: str,
  estimates: Optional[List[Dict[str, Any]]] = None
) -> Optional[Dict[str, Any]]:
  runtime, model, kind = normalize_text(runtime_name).lower(), normalize_text(model_name), normalize_text(job_kind).lower()
  source = estimates if isinstance(estimates, list) else model_call_estimates()
  return next((item for item in source if (
    normalize_text(item.get("runtimeName")).lower() == runtime
    and normalize_text(item.get("modelName")) == model
    and normalize_text(item.get("jobKind")).lower() == kind
  )), None)


def job_call_identity(job: Dict[str, Any]) -> Dict[str, str]:
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
  return {
    "runtimeName": normalize_text(job.get("runtimeName")).lower(),
    "modelName": normalize_text(job.get("modelRoutingName"))
      or normalize_text(payload.get("model")) or normalize_text(job.get("profileName")),
    "jobKind": normalize_text(job_spec.get("kind")).lower() or "unknown"
  }


def usage_model_identity(runtime_name: str, recorded_model: str) -> tuple[str, str]:
  """Canonical model id and optional display label for usage grouping.

  Request aliases (glimmer, glimmer-swac, glimmer-mriczo) all resolve to the
  single model served by that runtime. When the runtime declares a modelLabel,
  group its usage under the configured exact model id and expose the label,
  instead of fragmenting the status list across request aliases.
  """
  entry = ((getattr(state, "RUNTIME_REGISTRY", None) or {}).get(
    normalize_text(runtime_name).lower()
  ) or {})
  label = normalize_text(entry.get("modelLabel"))
  if not label:
    return recorded_model, ""
  canonical = (
    normalize_text(entry.get("openaiModelId"))
    or normalize_text(entry.get("model"))
    or recorded_model
  )
  return canonical, label


def strata_disabled_models() -> List[str]:
  """This host's locally disabled Strata model IDs, sorted.

  Advertised in /snapshot so submitters can avoid peers whose target model
  this host has disabled, instead of discovering it at execution time.
  """
  return sorted({
    normalize_text(item).lower()
    for item in os.environ.get("GPU_HOUSEKEEPER_STRATA_DISABLED_MODELS", "").split(",")
    if normalize_text(item)
  })


def strata_model_is_disabled(model_id: Any) -> bool:
  return normalize_text(model_id).lower() in set(strata_disabled_models())


def normalized_disabled_model_ids(value: Any) -> List[str]:
  items = value.split(",") if isinstance(value, str) else value
  if not isinstance(items, (list, tuple, set)):
    return []
  return sorted({normalize_text(item).lower() for item in items if normalize_text(item)})


def llama_cpp_disabled_models() -> List[str]:
  """This host's locally disabled exact llama.cpp model IDs, sorted."""
  return normalized_disabled_model_ids(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS", ""))


def llama_cpp_model_is_disabled(model_id: Any, disabled_models: Any = None) -> bool:
  disabled = llama_cpp_disabled_models() if disabled_models is None else normalized_disabled_model_ids(disabled_models)
  return normalize_text(model_id).lower() in set(disabled)


def local_qwen4_model() -> str:
  """This host's exact Qwen4 model, from the configured alias or the live runtime status."""
  entry = {}
  if isinstance(state.RUNTIME_REGISTRY, dict):
    if "strata" not in state.RUNTIME_REGISTRY:
      return ""
    entry = state.RUNTIME_REGISTRY.get("strata") or {}
  aliases = normalize_model_aliases(entry.get("modelAliases"))
  aliases.update(normalize_model_aliases(os.environ.get("GPU_HOUSEKEEPER_STRATA_MODEL_ALIASES", "{}")))
  model = normalize_text(aliases.get("qwen4"))
  if not model:
    try:
      model = normalize_text((request_strata_status() or {}).get("model"))
    except Exception:
      model = ""
  return "" if strata_model_is_disabled(model) else model


def qwen4_host_alias_report() -> Dict[str, str]:
  """Enrolled `qwen4-<host>` names, so callers can pick a host instead of the pool."""
  local_host_id = normalize_text(state.HOST_ID).lower()
  local_host_id = local_host_id or normalize_text(os.environ.get("COMPUTERNAME") or os.uname().nodename).lower()
  host_models = [{"hostId": local_host_id, "model": local_qwen4_model()}]
  for peer_host_id in configured_peers():
    host_models.append({"hostId": peer_host_id, "model": peer_qwen4_models().get(normalize_text(peer_host_id).lower(), "")})
  return host_strata_model_aliases("qwen4", host_models)


QWEN4_POOL_ALIAS = "qwen4"
QWEN4_POOL_RUNTIME = "llama.cpp"


def runtime_qwen4_pool_model(runtime_entry: Any) -> str:
  """The exact Qwen4 model a runtime entry advertises, or "" when it advertises none.

  Strata publishes the pool through `modelAliases`; llama.cpp publishes it through
  its configured OpenAI model ID. Any host whose llama.cpp model ID contains
  `qwen4` is an eligible pool member, so the pool is runtime-independent.
  """
  if not isinstance(runtime_entry, dict):
    return ""
  if normalize_text(runtime_entry.get("runtimeName")).lower() != QWEN4_POOL_RUNTIME:
    return ""
  model = (
    normalize_text(runtime_entry.get("openaiModelId"))
    or normalize_text(runtime_entry.get("model"))
  )
  return model if QWEN4_POOL_ALIAS in model.lower() else ""


def qwen4_pool_llama_cpp_model(runtimes: Any, disabled_models: Any = None) -> str:
  """This host's or a peer's exact Qwen4 llama.cpp model, or "" when it has none."""
  entries = runtimes.values() if isinstance(runtimes, dict) else (runtimes or [])
  for entry in entries:
    model = runtime_qwen4_pool_model(entry)
    if model and not llama_cpp_model_is_disabled(model, disabled_models):
      return model
  return ""


def qwen4_pool_job_for_llama_cpp(job: Dict[str, Any], model_name: str) -> Dict[str, Any]:
  """Dispatch a Qwen4 pool job onto a llama.cpp runtime with that host's exact model."""
  resolved = normalize_text(model_name)
  if not resolved:
    return dict(job)
  rewritten = job_with_resolved_model(job, resolved)
  rewritten["runtimeName"] = QWEN4_POOL_RUNTIME
  job_spec = rewritten.get("jobSpec")
  if isinstance(job_spec, dict):
    rewritten["jobSpec"] = {**job_spec, "kind": "llama.cpp-chat"}
  return rewritten


GLIMMER_MODEL_ALIAS = "glimmer"


def runtime_glimmer_model(runtime_entry: Any) -> str:
  """The exact Glimmer model a llama.cpp runtime entry advertises, or "" when none.

  A Glimmer job is runtime-independent like the Qwen4 pool: any host whose
  llama.cpp model ID contains `glimmer` can serve it, so a host without a
  dedicated Glimmer runtime still becomes a valid destination through its
  llama.cpp Glimmer model.
  """
  if not isinstance(runtime_entry, dict):
    return ""
  if normalize_text(runtime_entry.get("runtimeName")).lower() != QWEN4_POOL_RUNTIME:
    return ""
  model = (
    normalize_text(runtime_entry.get("openaiModelId"))
    or normalize_text(runtime_entry.get("model"))
  )
  return model if GLIMMER_MODEL_ALIAS in model.lower() else ""


def glimmer_llama_cpp_model(runtimes: Any, disabled_models: Any = None) -> str:
  """This host's or a peer's exact Glimmer llama.cpp model, or "" when it has none."""
  entries = runtimes.values() if isinstance(runtimes, dict) else (runtimes or [])
  for entry in entries:
    model = runtime_glimmer_model(entry)
    if model and not llama_cpp_model_is_disabled(model, disabled_models):
      return model
  return ""


def glimmer_pool_job_for_llama_cpp(job: Dict[str, Any], model_name: str) -> Dict[str, Any]:
  """Dispatch a Glimmer job onto a llama.cpp runtime with that host's exact model."""
  resolved = normalize_text(model_name)
  if not resolved:
    return dict(job)
  rewritten = job_with_resolved_model(job, resolved)
  rewritten["runtimeName"] = QWEN4_POOL_RUNTIME
  job_spec = rewritten.get("jobSpec")
  if isinstance(job_spec, dict):
    rewritten["jobSpec"] = {**job_spec, "kind": "llama.cpp-chat"}
  return rewritten


def llama_cpp_job_is_glimmer(job: Dict[str, Any]) -> bool:
  """True when a llama.cpp job's model is a Glimmer model.

  Glimmer is runtime-independent in both directions: the same model is
  served by the dedicated Glimmer runtime and by llama.cpp runtimes whose
  model ID contains ``glimmer``, so a llama.cpp Glimmer job can rehome to
  either. The destination runtime is incidental to the originating call.
  """
  if normalize_text(job.get("runtimeName")).lower() != QWEN4_POOL_RUNTIME:
    return False
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  names = [job.get("resolvedModel"), job.get("profileName"), payload.get("model")]
  return any(GLIMMER_MODEL_ALIAS in normalize_text(name).lower() for name in names)


def glimmer_job_for_glimmer_runtime(job: Dict[str, Any], model_name: str) -> Dict[str, Any]:
  """Dispatch a llama.cpp Glimmer job onto a peer's dedicated Glimmer runtime."""
  resolved = normalize_text(model_name)
  if not resolved:
    return dict(job)
  rewritten = job_with_resolved_model(job, resolved)
  rewritten["runtimeName"] = "glimmer"
  job_spec = rewritten.get("jobSpec")
  if isinstance(job_spec, dict):
    rewritten["jobSpec"] = {**job_spec, "kind": "glimmer-chat"}
  return rewritten


def job_pool_family(job: Dict[str, Any]) -> str:
  """The pool a chat call originated in: "glimmer", "qwen4", "llm", or "".

  Rehome decisions key on this origin, not on the destination runtime or
  exact model: any LLM runtime serving the same pool family is a valid
  destination, whatever the call landed on. Non-pool calls (Ollama,
  ComfyUI, already-external) return "".

  ``poolOrigin`` is stamped once when the job is admitted and carried
  through forwarding, rehome, and overflow, so a rewrite to another
  runtime or external provider can never reassign the job's pool.
  """
  origin = normalize_text(job.get("poolOrigin")).lower()
  if origin in {"glimmer", "qwen4", "llm"}:
    return origin
  if normalize_text(job.get("runtimeName")).lower() == "llm" or is_logical_llm_pool_job(job):
    return "llm"
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  names = [job.get("resolvedModel"), job.get("profileName"), payload.get("model")]
  model = next((normalize_text(name).lower() for name in names if normalize_text(name)), "")
  if normalize_text(job.get("runtimeName")).lower() == "glimmer" or GLIMMER_MODEL_ALIAS in model:
    return "glimmer"
  if is_logical_qwen4_pool_job(job) or "qwen4" in model:
    return "qwen4"
  return ""


def job_is_pool_chat_call(job: Dict[str, Any]) -> bool:
  """True when the job's originating call belongs to a pool (glimmer/qwen4/llm)."""
  return bool(job_pool_family(job))
  return rewritten


def job_latency_rehome_eligible(job: Dict[str, Any]) -> bool:
  """Queued chat-pool calls and ComfyUI jobs may hand off to an idle peer."""
  return job_is_pool_chat_call(job) or normalize_text(job.get("runtimeName")).lower() == "comfyui"


_ROUTING_TABLE_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "table": None}
_ROUTING_TABLE_WARNED: set = set()


def routing_config() -> Dict[str, Any]:
  """Central routing table: routing.pya fields win over env fallbacks.

  Routing decisions only (pools, thresholds, overflow targets); runtime
  deployment config stays in the environment. See routing.pya.example.

  Cached by file mtime: re-read only when the table actually changes.
  A present-but-unparseable table falls back to env defaults and warns
  once per file version, instead of failing silently.
  """
  path = pya_loading_dir() / "routing.pya"
  try:
    mtime = path.stat().st_mtime_ns
  except OSError:
    mtime = None
  if mtime is not None and _ROUTING_TABLE_CACHE.get("path") == str(path) \
      and _ROUTING_TABLE_CACHE.get("mtime") == mtime and _ROUTING_TABLE_CACHE.get("table") is not None:
    return _ROUTING_TABLE_CACHE["table"]
  fields = read_pya_observation(path, ROUTING_CONFIG_ROOT)
  if mtime is not None and fields is None and (str(path), mtime) not in _ROUTING_TABLE_WARNED:
    _ROUTING_TABLE_WARNED.add((str(path), mtime))
    print(f"[gpu-housekeeper] routing.pya at {path} is unparseable; using env fallbacks", flush=True)
  table = routing_table_policy.build_routing_table(fields or {}, {
    "routePriority": 0,
    "throughputPriorModel": "",
    "throughputPriorTokensPerSecond": 0.0,
    "maxQueueDepth": 3,
    "poolRuntimes": None,
    "queueWaitSeconds": max_queue_wait_env_seconds(),
    "latencyGuidelineIntervalSeconds": latency_guideline_interval_env_seconds(),
    "externalOverflowWaitSeconds": external_overflow_wait_env_seconds(),
    "externalOverflowRuntimes": ["strata", "glimmer", "llama.cpp", "qwen4_fast", "llm"],
    "externalOverflowEfforts": ["high", "xhigh"],
    "codexOverflowModel": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_MODEL")) or DEFAULT_CODEX_MODEL,
    "codexOverflowEffort": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_EFFORT")).lower() or DEFAULT_CODEX_EFFORT,
    "codexOverflowEfforts": routing_table_policy.parse_text_list(
        os.environ.get("GPU_HOUSEKEEPER_CODEX_OVERFLOW_EFFORTS")) or ["high"],
    "commandcodeOverflowModels": [
      item.strip() for item in normalize_text(os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_MODELS")).split(",")
      if item.strip()
    ] or list(COMMANDCODE_DEFAULT_MODELS),
    "commandcodeOverflowEfforts": routing_table_policy.parse_text_list(
        os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_OVERFLOW_EFFORTS")) or ["xhigh"],
    "commandcodeOverflowEffortModels": [
      item.strip() for item in normalize_text(
          os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_EFFORT_MODELS")).split(",")
      if item.strip()
    ] or list(DEFAULT_COMMANDCODE_EFFORT_MODELS),
    # CommandCode serves GPT ids (gpt-6-luna) at CommandCode rates; the GPT
    # ids belong to the OpenAI Codex route, so overflow never picks them.
    "commandcodeOverflowBlacklist": [
      item.strip() for item in normalize_text(
          os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_OVERFLOW_BLACKLIST")).split(",")
      if item.strip()
    ] or ["gpt-*"],
    "commandcodeOverflowThreshold": commandcode_overflow_threshold_env(),
  })
  if mtime is not None:
    _ROUTING_TABLE_CACHE.update({"path": str(path), "mtime": mtime, "table": table})
  return table


def _pool_runtimes_filter() -> Optional[set]:
  pool_runtimes = routing_config().get("poolRuntimes")
  return set(pool_runtimes) if pool_runtimes else None


def max_queue_wait_env_seconds() -> float:
  try:
    return max(0.0, float(os.environ.get("GPU_HOUSEKEEPER_MAX_QUEUE_WAIT_SEC", str(DEFAULT_MAX_QUEUE_WAIT_SECONDS))))
  except (TypeError, ValueError):
    return DEFAULT_MAX_QUEUE_WAIT_SECONDS


def latency_guideline_interval_env_seconds() -> float:
  try:
    return max(1.0, float(os.environ.get("GPU_HOUSEKEEPER_LATENCY_GUIDELINE_INTERVAL_SEC", str(DEFAULT_LATENCY_GUIDELINE_INTERVAL_SECONDS))))
  except (TypeError, ValueError):
    return DEFAULT_LATENCY_GUIDELINE_INTERVAL_SECONDS


def external_overflow_wait_env_seconds() -> float:
  try:
    return max(0.0, float(os.environ.get(
      "GPU_HOUSEKEEPER_QUEUE_WAIT_EXTERNAL_OVERFLOW_SEC",
      str(DEFAULT_EXTERNAL_OVERFLOW_QUEUE_WAIT_SECONDS))))
  except (TypeError, ValueError):
    return DEFAULT_EXTERNAL_OVERFLOW_QUEUE_WAIT_SECONDS


def commandcode_overflow_threshold_env() -> int:
  try:
    return max(1, int(os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_OVERFLOW_CONCURRENT", "3")))
  except (TypeError, ValueError):
    return 3


def route_priority() -> int:
  return routing_config()["routePriority"]


def route_throughput_prior() -> Dict[str, Any]:
  return routing_config()["throughputPrior"]


def record_housekeeper_latency(event: str, milliseconds: Any) -> None:
  try:
    value = float(milliseconds)
  except (TypeError, ValueError):
    return
  if not math.isfinite(value) or value < 0:
    return
  with _LATENCY_LOCK:
    _LATENCY_OBSERVATIONS.append({"event": normalize_text(event), "milliseconds": value, "observedAt": time.time()})


def housekeeper_latency_metrics() -> Dict[str, Any]:
  with _LATENCY_LOCK:
    observations = list(_LATENCY_OBSERVATIONS)
  grouped: Dict[str, List[float]] = {}
  for item in observations:
    grouped.setdefault(normalize_text(item.get("event")), []).append(float(item.get("milliseconds") or 0))
  result = {}
  for event, values in grouped.items():
    ordered = sorted(values)
    result[event] = {
      "sampleCount": len(ordered),
      "p50Ms": round(ordered[max(0, math.ceil(len(ordered) * 0.50) - 1)], 3),
      "p95Ms": round(ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)], 3),
      "lastObservedAt": max((item.get("observedAt", 0) for item in observations if item.get("event") == event), default=0)
    }
  return result


def record_runtime_call(
  *, host_id: str, runtime_name: str, model_name: str, job_kind: str,
  execution_seconds: Any, outcome: str, observed_at: str = "",
  output_tokens: Any = None, generation_seconds: Any = None,
  prompt_tokens: Any = None, cached_prompt_tokens: Any = None, prompt_seconds: Any = None,
  workload_metrics: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
  try:
    seconds = float(execution_seconds)
  except (TypeError, ValueError):
    return None
  normalized_outcome = normalize_text(outcome).lower()
  if not math.isfinite(seconds) or seconds <= 0 or normalized_outcome not in {"success", "fail"}:
    return None
  runtime, model, kind = normalize_text(runtime_name).lower(), normalize_text(model_name), normalize_text(job_kind).lower()
  if not runtime or not model or not kind:
    return None
  record = {
    "schema version": 1,
    "observation id": str(uuid.uuid4()),
    "host id": normalize_text(host_id),
    "runtime name": runtime,
    "model name": model,
    "job kind": kind,
    "execution seconds": seconds,
    "outcome": normalized_outcome,
    "observed timestamp": normalize_text(observed_at) or utc_now_iso()
  }
  try:
    token_count = int(output_tokens)
  except (TypeError, ValueError, OverflowError):
    token_count = 0
  try:
    generation_time = float(generation_seconds)
  except (TypeError, ValueError, OverflowError):
    generation_time = 0.0
  # Accounting is independent of the decode-rate sanity gate below: a call
  # whose backend reported no usable generation timing still generated tokens.
  if token_count > 0:
    record["output tokens"] = token_count
  if valid_decode_sample(token_count, generation_time):
    record["generation output tokens"] = token_count
    record["generation seconds"] = generation_time
    record["generation tokens per second"] = token_count / generation_time
  try:
    prompt_count = max(0, int(prompt_tokens))
    cached_count = max(0, min(prompt_count, int(cached_prompt_tokens or 0)))
  except (TypeError, ValueError):
    prompt_count, cached_count = 0, 0
  if prompt_count > 0:
    record["prompt tokens"] = prompt_count
    record["cached prompt tokens"] = cached_count
    try:
      prompt_time = float(prompt_seconds)
    except (TypeError, ValueError, OverflowError):
      prompt_time = 0
    if valid_decode_sample(prompt_count, prompt_time):
      record["prompt seconds"] = prompt_time
      record["prompt tokens per second"] = prompt_count / prompt_time
  if isinstance(workload_metrics, dict):
    for key in (
      "output images", "output videos", "output audio", "output megapixels",
      "sampler steps", "diffusion token steps", "text encoder tokens"
    ):
      raw = workload_metrics.get(key)
      if isinstance(raw, bool):
        continue
      if isinstance(raw, (int, float)) and math.isfinite(float(raw)) and float(raw) > 0:
        record[key] = round(float(raw), 6) if key == "output megapixels" else int(raw)
  write_pya_observation("call", MODEL_CALL_OBSERVATION_ROOT, record, METRIC_OBSERVATION_RETENTION)
  return record


def _oldest_call_observation_stamp() -> Optional[datetime]:
  """Filename stamp of the oldest surviving call observation, or None."""
  root = pya_loading_dir()
  try:
    names = sorted(item.name for item in root.glob("call-*.pya"))
  except OSError:
    return None
  if not names:
    return None
  stamp_text = names[0][len("call-"):].split("-", 1)[0]
  try:
    return datetime.strptime(stamp_text, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
  except (ValueError, IndexError):
    return None


def backfill_call_observations_from_durable_jobs() -> int:
  """Rebuild call observations for durable jobs pruned by the old retention.

  Durable job records keep ``result.usage`` indefinitely; call observations
  were pruned by count, so usage windows lost history. Write a call
  observation for every successful durable job whose ``finishedAt`` predates
  the oldest surviving call observation. Idempotent: once backfilled, the
  oldest call file is the oldest job, so re-running finds nothing older.
  """
  boundary = _oldest_call_observation_stamp()
  if boundary is None:
    boundary = datetime.now(timezone.utc)
  jobs_dir = pya_loading_dir() / "jobs"
  paths: List[Path] = []
  for directory in (jobs_dir, jobs_dir / "active"):
    try:
      paths.extend(sorted(directory.glob("job-*.pya")))
    except OSError:
      continue
  written = 0
  for path in paths:
    try:
      job = read_durable_job(path)
    except Exception:
      continue
    if not job or normalize_text(job.get("status")).lower() != "success":
      continue
    finished_at = _parse_observed_timestamp(job.get("finishedAt"))
    if finished_at is None or finished_at >= boundary:
      continue
    result = job.get("result")
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
      continue
    try:
      prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
      output_tokens = max(0, int(usage.get("completion_tokens") or 0))
    except (TypeError, ValueError, OverflowError):
      continue
    if prompt_tokens <= 0 and output_tokens <= 0:
      continue
    details = usage.get("prompt_tokens_details")
    cached = 0
    if isinstance(details, dict):
      try:
        cached = max(0, min(prompt_tokens, int(details.get("cached_tokens") or 0)))
      except (TypeError, ValueError, OverflowError):
        cached = 0
    try:
      seconds = float(job.get("executionSeconds") or 0)
    except (TypeError, ValueError):
      seconds = 0.0
    if not math.isfinite(seconds) or seconds <= 0:
      continue
    job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
    record = {
      "schema version": 1,
      "observation id": str(uuid.uuid4()),
      "host id": normalize_text(state.HOST_ID),
      "runtime name": normalize_text(job.get("runtimeName")).lower(),
      "model name": normalize_text(job.get("profileName")),
      "job kind": normalize_text(job_spec.get("kind")).lower(),
      "execution seconds": seconds,
      "outcome": "success",
      "observed timestamp": finished_at.isoformat().replace("+00:00", "Z"),
      "output tokens": output_tokens,
      "prompt tokens": prompt_tokens,
      "cached prompt tokens": cached,
    }
    if not record["runtime name"] or not record["model name"] or not record["job kind"]:
      continue
    try:
      write_pya_observation(
        "call", MODEL_CALL_OBSERVATION_ROOT, record, 0,
        stamp=finished_at.strftime("%Y%m%dT%H%M%S%fZ"),
      )
      written += 1
    except OSError:
      continue
  if written:
    print(f"[gpu-housekeeper] backfilled {written} call observations from durable job records", flush=True)
  return written


def soft_queue_cap() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_SOFT_QUEUE_CAP"))
  try:
    value = int(raw) if raw else DEFAULT_SOFT_QUEUE_CAP
  except ValueError:
    value = DEFAULT_SOFT_QUEUE_CAP
  return max(1, min(1_000_000, value))


def local_queue_counts() -> Dict[str, int]:
  with _LOCK:
    local_jobs = [job for job in _JOBS.values() if not bool(job.get("forwarded", False))]
  return {
    "queuedCount": sum(1 for job in local_jobs if job.get("status") == "queued"),
    "runningCount": sum(1 for job in local_jobs if job.get("status") == "running")
  }


def queue_metrics(observations: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
  records = observations if isinstance(observations, list) else queue_observations()
  queued = [int(record.get("queued count") or 0) for record in records]
  ordered = sorted(queued)
  p95 = ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)] if ordered else 0
  return {
    "sampling": "job-transition events; not time-weighted",
    "sampleCount": len(queued),
    "averageQueuedCount": sum(queued) / len(queued) if queued else 0,
    "p95QueuedCount": p95,
    "peakQueuedCount": max(queued, default=0),
    "overSoftCapSamples": sum(1 for record in records if record.get("over soft cap") is True),
    "lastObservedAt": max((normalize_text(record.get("observed timestamp")) for record in records), default="")
  }


def record_queue_transition(host_id: str, event: str) -> Optional[Dict[str, Any]]:
  counts = local_queue_counts()
  cap = soft_queue_cap()
  over = counts["queuedCount"] > cap
  with _LOCK:
    crossed = over and not state._LAST_QUEUE_OVER_SOFT_CAP
    state._LAST_QUEUE_OVER_SOFT_CAP = over
  record = {
    "schema version": 1,
    "observation id": str(uuid.uuid4()),
    "host id": normalize_text(host_id),
    "event": normalize_text(event).lower(),
    "queued count": counts["queuedCount"],
    "running count": counts["runningCount"],
    "soft queue cap": cap,
    "over soft cap": over,
    "observed timestamp": utc_now_iso()
  }
  try:
    write_pya_observation("queue", QUEUE_OBSERVATION_ROOT, record, METRIC_OBSERVATION_RETENTION)
  except Exception as err:
    print(f"[gpu-housekeeper] could not persist queue observation: {normalize_text(err)}", flush=True)
  if crossed:
    print(
      f"[gpu-housekeeper] local queued jobs ({counts['queuedCount']}) exceeded soft queue cap ({cap}); continuing admission",
      flush=True
    )
  return record


def model_loading_estimates(observations: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
  grouped: Dict[tuple, List[Dict[str, Any]]] = {}
  for record in observations if isinstance(observations, list) else model_loading_observations():
    key = (normalize_text(record.get("runtime name")).lower(), normalize_text(record.get("model name")))
    grouped.setdefault(key, []).append(record)
  estimates = []
  for (runtime_name, model_name), records in grouped.items():
    samples = sorted(float(record["loading seconds"]) for record in records[:20])
    middle = len(samples) // 2
    median = samples[middle] if len(samples) % 2 else (samples[middle - 1] + samples[middle]) / 2
    estimates.append({
      "runtimeName": runtime_name,
      "modelName": model_name,
      "sampleCount": len(samples),
      "medianLoadSeconds": median,
      "lastObservedAt": max(normalize_text(record.get("observed timestamp")) for record in records)
    })
  return sorted(estimates, key=lambda item: (item["runtimeName"], item["modelName"]))


def model_loading_estimate(runtime_name: str, model_name: str, estimates: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
  runtime = normalize_text(runtime_name).lower()
  model = normalize_text(model_name)
  source = estimates if isinstance(estimates, list) else model_loading_estimates()
  return next((item for item in source if normalize_text(item.get("runtimeName")).lower() == runtime and normalize_text(item.get("modelName")) == model), None)


def routing_estimate_snapshot() -> Dict[str, Any]:
  root = str(pya_loading_dir())
  now = time.monotonic()
  with _ROUTING_ESTIMATE_CACHE_LOCK:
    cached = _ROUTING_ESTIMATE_CACHE.get(root)
    if cached and now - float(cached.get("observedAt") or 0) <= _ROUTING_ESTIMATE_CACHE_TTL_SEC:
      return cached
    loading_observations = model_loading_observations()
    call_observations = runtime_call_observations()
    snapshot = {
      "observedAt": time.monotonic(),
      "loadingObservations": loading_observations,
      "loadingEstimates": model_loading_estimates(loading_observations),
      "callEstimates": model_call_estimates(call_observations)
    }
    _ROUTING_ESTIMATE_CACHE[root] = snapshot
    while len(_ROUTING_ESTIMATE_CACHE) > 8:
      _ROUTING_ESTIMATE_CACHE.pop(next(iter(_ROUTING_ESTIMATE_CACHE)))
    return snapshot


def invalidate_routing_estimate_snapshot() -> None:
  with _ROUTING_ESTIMATE_CACHE_LOCK:
    _ROUTING_ESTIMATE_CACHE.pop(str(pya_loading_dir()), None)


def project_strata_profile_residency(
  profiles: List[Dict[str, Any]],
  runtime_statuses: List[Dict[str, Any]],
  observations: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
  projected = [dict(item) for item in profiles]
  status = next((item for item in runtime_statuses if normalize_text(item.get("runtimeName")).lower() == "strata"), None)
  if not isinstance(status, dict) or not isinstance(status.get("loaded"), bool):
    return projected
  strata_profiles = [item for item in projected if normalize_text(item.get("runtimeName")).lower() == "strata"]
  if status["loaded"] is False:
    for item in strata_profiles:
      item["loaded"] = False
      item["gpuResident"] = False
    return projected
  latest = next((item for item in observations if normalize_text(item.get("runtime name")).lower() == "strata"), None)
  if not latest:
    return projected
  model_name = normalize_text(latest.get("model name"))
  match = next((item for item in strata_profiles if normalize_text(item.get("profileName")) == model_name), None)
  for item in strata_profiles:
    item["loaded"] = normalize_text(item.get("profileName")) == model_name
    item["gpuResident"] = item["loaded"]
  if not match and model_name:
    projected.append({
      "profileName": model_name,
      "runtimeName": "strata",
      "loaded": True,
      "gpuResident": True,
      "gpuResidencyReason": "live Strata status matched the latest durable load observation"
    })
  return projected


def json_response(
  handler: BaseHTTPRequestHandler,
  code: int,
  payload: Dict[str, Any],
  headers: Optional[Dict[str, str]] = None
) -> None:
  body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
  handler.send_response(code)
  handler.send_header("Content-Type", "application/json")
  handler.send_header("Content-Length", str(len(body)))
  for name, value in (headers or {}).items():
    handler.send_header(name, value)
  handler.end_headers()
  handler.wfile.write(body)


def read_json_body(handler: BaseHTTPRequestHandler) -> Dict[str, Any]:
  try:
    length = int(handler.headers.get("Content-Length", "0"))
  except ValueError:
    length = 0
  raw = handler.rfile.read(length) if length > 0 else b"{}"
  try:
    payload = json.loads(raw.decode("utf-8"))
  except Exception:
    return {}
  if isinstance(payload, dict):
    return payload
  return {}


def openai_error_payload(message: str, error_type: str = "invalid_request_error", code: Optional[str] = None) -> Dict[str, Any]:
  error = {"message": normalize_text(message), "type": error_type}
  if code:
    error["code"] = code
  return {"error": error}


def openai_api_authorized(handler: BaseHTTPRequestHandler) -> bool:
  expected = normalize_text(os.environ.get("GPU_HOUSEKEEPER_OPENAI_API_KEY"))
  if not expected:
    return True
  authorization = normalize_text(handler.headers.get("Authorization"))
  scheme, separator, token = authorization.partition(" ")
  return bool(
    separator
    and scheme.lower() == "bearer"
    and hmac.compare_digest(token.strip(), expected)
  )


def openai_model_id(runtime_registry: Dict[str, Dict[str, Any]]) -> str:
  runtime_entry = runtime_registry.get("llama.cpp") or {}
  return normalize_text(runtime_entry.get("openaiModelId")) or DEFAULT_LLAMACPP_MODEL_ID


def openai_alias_route(model: str, runtime_registry: Dict[str, Dict[str, Any]]) -> Optional[tuple[str, str, str]]:
  """Map a public /v1 model alias to (runtimeName, jobKind, profileName).

  Mirrors the DSH plugin's job envelope: `llm` is the generic capability
  pool, `glimmer` and its configured model id are the Glimmer runtime, and
  `qwen4` / `qwen4-<host>` go through Strata (a `qwen4-<host>` pin is derived
  from the profile name at routing time). Returns None for other llama.cpp
  model ids and legacy ids, which keep the local-runtime path.
  """
  normalized = normalize_text(model).lower()
  if normalized == "llm":
    return ("llm", "llm-chat", "llm")
  glimmer_entry = runtime_registry.get("glimmer") or {}
  glimmer_model = normalize_text(glimmer_entry.get("openaiModelId")).lower()
  if normalized == "glimmer" or (glimmer_model and normalized == glimmer_model):
    return ("glimmer", "glimmer-chat", "glimmer")
  if normalized.startswith("glimmer-"):
    # A `glimmer-<host>` pin names its execution host; the alias itself is the
    # profile name so the pin resolves after the envelope is rewritten.
    return ("glimmer", "glimmer-chat", normalized)
  if normalized == "qwen4" or normalized.startswith("qwen4-"):
    return ("strata", "strata-chat", normalized)
  return None


def openai_model_catalog(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  models = []

  def add(model_id: str) -> None:
    models.append({
      "id": model_id,
      "object": "model",
      "created": 0,
      "owned_by": "gpu-housekeeper"
    })

  llama_cpp_usable = "llama.cpp" in runtime_registry and not llama_cpp_model_is_disabled(openai_model_id(runtime_registry))
  if llama_cpp_usable:
    add(openai_model_id(runtime_registry))
  if llama_cpp_usable or any(name in runtime_registry for name in ("strata", "glimmer", "qwen4_fast")):
    add("llm")
  if "strata" in runtime_registry:
    add("qwen4")
  if "glimmer" in runtime_registry:
    glimmer_model_id = normalize_text(runtime_registry["glimmer"].get("openaiModelId"))
    if glimmer_model_id:
      add(glimmer_model_id)
    add("glimmer")
  return {"object": "list", "data": models}


def parse_nvidia_smi() -> Dict[str, Any]:
  if accelerator_memory_backend() == "apple-unified":
    return parse_apple_unified_memory()
  try:
    proc = subprocess.run(
      [
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"
      ],
      check=True,
      capture_output=True,
      text=True,
      timeout=3
    )
  except Exception:
    return {
      "available": False,
      "devices": []
    }

  devices: List[Dict[str, Any]] = []
  for idx, raw_line in enumerate(proc.stdout.splitlines()):
    line = raw_line.strip()
    if not line:
      continue
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
      continue
    try:
      total = int(float(parts[0]))
      used = int(float(parts[1]))
      free = int(float(parts[2]))
    except ValueError:
      continue
    gpu_utilization = None
    if len(parts) > 3:
      try:
        gpu_utilization = max(0, min(100, int(float(parts[3]))))
      except ValueError:
        gpu_utilization = None
    devices.append({
      "deviceId": f"gpu{idx}",
      "vramTotalMb": max(0, total),
      "vramUsedMb": max(0, used),
      "vramFreeMb": max(0, free),
      "gpuUtilization": gpu_utilization
    })

  return {
    "available": len(devices) > 0,
    "devices": devices
  }


def accelerator_memory_backend() -> str:
  configured = normalize_text(os.environ.get("GPU_HOUSEKEEPER_DEVICE_BACKEND")).lower()
  if configured:
    return configured
  return "apple-unified" if sys.platform == "darwin" else "nvidia-cuda"


def parse_apple_unified_memory() -> Dict[str, Any]:
  """Report a conservative Ollama capacity budget from macOS memory pressure."""
  try:
    total_bytes = int(subprocess.run(
      ["sysctl", "-n", "hw.memsize"], check=True, capture_output=True,
      text=True, timeout=3
    ).stdout.strip())
    pressure = subprocess.run(
      ["memory_pressure", "-Q"], check=True, capture_output=True,
      text=True, timeout=3
    ).stdout
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure)
    if not match:
      raise RuntimeError("memory_pressure did not report free percentage")
    total_mb = max(0, total_bytes // (1024 * 1024))
    free_percent = max(0, min(100, int(match.group(1))))
    system_free_mb = total_mb * free_percent // 100
    try:
      reserve_mb = int(os.environ.get("GPU_HOUSEKEEPER_APPLE_MEMORY_RESERVE_MB", "8192"))
    except (TypeError, ValueError):
      reserve_mb = 8192
    reserve_mb = max(2048, min(total_mb, reserve_mb))
    budget_total_mb = max(0, total_mb - reserve_mb)
    used_mb = min(budget_total_mb, max(0, total_mb - system_free_mb))
    free_mb = max(0, min(system_free_mb, budget_total_mb - used_mb))
    cpu_utilization = parse_apple_cpu_utilization()
    return {
      "available": total_mb > 0,
      "backend": "apple-unified",
      "devices": [{
        "deviceId": "apple0",
        "vramTotalMb": budget_total_mb,
        "vramUsedMb": used_mb,
        "vramFreeMb": free_mb,
        "memoryModel": "unified",
        "accelerator": "Apple Metal",
        # Apple Silicon has no user-space GPU utilization probe without
        # sudo (powermetrics). Report host CPU busy percent as an
        # explicitly labeled proxy so status does not show GPU n/a.
        "gpuUtilization": cpu_utilization,
        "utilizationProxy": "cpu",
        "cpuUtilization": cpu_utilization,
        "systemFreePercent": free_percent,
        "systemAvailableMb": system_free_mb,
        "physicalTotalMb": total_mb,
        "reservedSystemMb": reserve_mb
      }] if total_mb > 0 else [],
      "error": ""
    }
  except Exception as err:
    return {
      "available": False,
      "backend": "apple-unified",
      "devices": [],
      "error": normalize_text(err) or "macOS unified-memory telemetry unavailable"
    }


def parse_apple_cpu_utilization() -> Optional[int]:
  """Busy CPU percent (user + system) from `top`, or None when unavailable."""
  try:
    output = subprocess.run(
      ["top", "-l", "1", "-s", "0", "-n", "0"], check=True, capture_output=True,
      text=True, timeout=3
    ).stdout
    match = re.search(
      r"CPU usage:\s*([\d.]+)%\s*user,\s*([\d.]+)%\s*sys", output
    )
    if not match:
      return None
    busy = int(round(float(match.group(1)) + float(match.group(2))))
    return max(0, min(100, busy))
  except Exception:
    return None


def parse_nvidia_smi_processes() -> Dict[str, Any]:
  """Return GPU compute processes without treating unknown processes as managed."""
  try:
    proc = subprocess.run(
      [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits"
      ],
      check=True,
      capture_output=True,
      text=True,
      timeout=3
    )
  except Exception:
    return {
      "available": False,
      "processes": []
    }

  processes: List[Dict[str, Any]] = []
  for raw_line in proc.stdout.splitlines():
    line = raw_line.strip()
    if not line:
      continue
    parts = [part.strip() for part in line.split(",", 2)]
    if len(parts) < 3:
      continue
    try:
      pid = int(parts[0])
      used_memory = int(float(parts[2]))
    except ValueError:
      continue
    if pid <= 0:
      continue
    processes.append({
      "pid": pid,
      "processName": parts[1],
      "usedMemoryMb": max(0, used_memory)
    })

  return {
    "available": True,
    "processes": processes
  }


def queue_depth() -> int:
  counts = local_queue_counts()
  queued = int(counts.get("queuedCount") or 0)
  running_jobs = int(counts.get("runningCount") or 0)
  with _LOCK:
    active = sum(len(job_ids) for job_ids in _RUNNING_JOB_IDS.values())
    if state._RUNNING_JOB_ID and not active:
      active = 1
  return queued + max(running_jobs, active)


def capacity_wait_seconds(job: Optional[Dict[str, Any]] = None) -> float:
  job_spec = (job or {}).get("jobSpec") if isinstance((job or {}).get("jobSpec"), dict) else {}
  raw = job_spec.get("capacityWaitSec") or job_spec.get("capacity_wait_sec")
  if raw is None:
    raw = os.environ.get("GPU_HOUSEKEEPER_CAPACITY_WAIT_SEC", str(DEFAULT_CAPACITY_WAIT_SECONDS))
  try:
    return max(0.0, float(raw))
  except (TypeError, ValueError):
    return float(DEFAULT_CAPACITY_WAIT_SECONDS)


def capacity_poll_seconds() -> float:
  raw = os.environ.get("GPU_HOUSEKEEPER_CAPACITY_POLL_SEC", str(DEFAULT_CAPACITY_POLL_SECONDS))
  try:
    return max(0.1, float(raw))
  except (TypeError, ValueError):
    return float(DEFAULT_CAPACITY_POLL_SECONDS)


def capacity_waitable_error(error: BaseException) -> bool:
  message = normalize_text(error).lower()
  return any(token in message for token in (
    "gpu capacity temporarily unavailable",
    "gpu capacity remains insufficient",
    "free vram is insufficient",
    "free vram plus safely reclaimable idle vram is insufficient",
    "safely reclaimable idle vram is insufficient",
    "telemetry unavailable",
    "runtime is active",
    "provider became active",
  ))


def execution_device_id(job: Optional[Dict[str, Any]] = None) -> str:
  value = normalize_text((job or {}).get("deviceId"))
  if not value and isinstance((job or {}).get("jobSpec"), dict):
    request = (job or {}).get("jobSpec", {}).get("resourceRequest")
    if isinstance(request, dict):
      value = normalize_text(request.get("deviceId") or request.get("device_id"))
  value = value.lower()
  if value.startswith("gpu-") and value[4:].isdigit():
    value = f"gpu{value[4:]}"
  if value.isdigit():
    value = f"gpu{value}"
  return value or "gpu0"


def explicit_execution_device_id(job: Optional[Dict[str, Any]] = None) -> str:
  value = normalize_text((job or {}).get("deviceId"))
  if not value and isinstance((job or {}).get("jobSpec"), dict):
    request = (job or {}).get("jobSpec", {}).get("resourceRequest")
    if isinstance(request, dict):
      value = normalize_text(request.get("deviceId") or request.get("device_id"))
  value = value.lower()
  if value.startswith("gpu-") and value[4:].isdigit():
    value = f"gpu{value[4:]}"
  if value.isdigit():
    value = f"gpu{value}"
  return value


def execution_gate_for(device_id: str) -> DeviceExecutionGate:
  key = execution_device_id({"deviceId": device_id})
  with _LOCK:
    gate = _EXECUTION_GATES.get(key)
    if gate is None:
      gate = DeviceExecutionGate()
      _EXECUTION_GATES[key] = gate
    return gate


def first_running_job_id() -> Optional[str]:
  for job_ids in _RUNNING_JOB_IDS.values():
    if job_ids:
      return next(iter(job_ids))
  return None


def local_execution_slot_busy(job: Optional[Dict[str, Any]] = None, runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None) -> bool:
  with _LOCK:
    active = [
      candidate for candidate in _JOBS.values()
      if not bool(candidate.get("forwarded", False))
      and candidate.get("status") in {"queued", "running"}
    ]
  if not active:
    return False
  if job is None or runtime_registry is None:
    return True
  target_device = execution_device_id(job)
  target_runtime = normalize_text(job.get("runtimeName")).lower()
  target_entry = runtime_registry.get(target_runtime) or {}
  for candidate in active:
    if execution_device_id(candidate) != target_device:
      continue
    candidate_entry = runtime_registry.get(normalize_text(candidate.get("runtimeName")).lower()) or {}
    target_vram = declared_vram_mb(job)
    candidate_vram = declared_vram_mb(candidate)
    if (
      not bool(target_entry.get("concurrencySafe", False))
      or not bool(candidate_entry.get("concurrencySafe", False))
      or target_vram <= 0
      or candidate_vram <= 0
    ):
      return True
  return False


def execution_slots(runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
  with _LOCK:
    active = [
      candidate for candidate in _JOBS.values()
      if not bool(candidate.get("forwarded", False))
      and candidate.get("status") in {"queued", "running"}
    ]
  slots: Dict[str, Dict[str, Any]] = {}
  for candidate in active:
    device_id = execution_device_id(candidate)
    slot = slots.setdefault(device_id, {"deviceId": device_id, "busy": False, "jobs": []})
    slot["busy"] = True
    slot["jobs"].append({
      "remoteJobId": candidate.get("remoteJobId"),
      "runtimeName": candidate.get("runtimeName"),
      "status": candidate.get("status"),
      "concurrencySafe": bool(
        (runtime_registry or {}).get(normalize_text(candidate.get("runtimeName")).lower(), {}).get("concurrencySafe", False)
      )
    })
  return [slots[key] for key in sorted(slots)]


def device_candidates_for_job(job: Dict[str, Any], devices: List[Dict[str, Any]]) -> List[str]:
  explicit = explicit_execution_device_id(job)
  if explicit:
    return [explicit]
  discovered = sorted({
    normalize_text(item.get("deviceId")).lower()
    for item in devices
    if isinstance(item, dict) and normalize_text(item.get("deviceId"))
  })
  return discovered or [execution_device_id(job)]


def job_for_peer_devices(job: Dict[str, Any], devices: List[Dict[str, Any]]) -> Dict[str, Any]:
  """Drop a chat call's source-host resource request when the peer lacks the device.

  A chat call's device/VRAM pin is derived from the origin host's runtime
  (e.g. ``apple0`` / 38912 MiB on Mac Studio), not a client request, so
  probing a peer must not carry it: the peer preview would reject the
  foreign device, or the origin's VRAM requirement, outright. The peer
  derives capacity from its own runtime registry instead. Non-chat jobs
  keep explicit pins unchanged.
  """
  if not job_is_pool_chat_call(job):
    return job
  requested = explicit_execution_device_id(job)
  peer_device_ids = {
    execution_device_id({"deviceId": item.get("deviceId")})
    for item in devices
    if isinstance(item, dict) and normalize_text(item.get("deviceId"))
  }
  if not requested or requested in peer_device_ids:
    return job

  result = dict(job)
  result.pop("deviceId", None)
  job_spec = result.get("jobSpec")
  if not isinstance(job_spec, dict):
    return result
  if is_logical_qwen4_pool_job(job):
    # Pool jobs keep their VRAM requirement; only the device pin moves.
    resource_request = job_spec.get("resourceRequest")
    if isinstance(resource_request, dict):
      resource_request = dict(resource_request)
      resource_request.pop("deviceId", None)
      resource_request.pop("device_id", None)
      result["jobSpec"] = {**job_spec, "resourceRequest": resource_request}
    return result
  # Drop the whole request: a present-but-empty one is invalid
  # (vramRequiredMb is required when the key exists).
  result["jobSpec"] = {k: v for k, v in job_spec.items() if k not in {"resourceRequest", "resource_request"}}
  return result


def job_for_peer_device(job: Dict[str, Any], device_id: str) -> Dict[str, Any]:
  """Rewrite a chat call's device pin to the selected peer-local ID.

  The origin's VRAM requirement is host-specific and would make the
  peer's gate reject a job it can actually serve, so it is dropped for
  non-pool chat calls; the peer derives capacity from its own runtime
  registry. Qwen4 pool jobs keep their requirement, matching the
  pre-existing pool behavior.
  """
  peer_device = normalize_text(device_id)
  if not job_is_pool_chat_call(job) or not peer_device:
    return job
  result = {**job, "deviceId": peer_device}
  job_spec = result.get("jobSpec")
  if isinstance(job_spec, dict) and is_logical_qwen4_pool_job(job):
    # Pool jobs keep their VRAM requirement; only the device pin moves.
    resource_request = job_spec.get("resourceRequest")
    if isinstance(resource_request, dict) and (
      "deviceId" in resource_request or "device_id" in resource_request
    ):
      resource_request = dict(resource_request)
      resource_request.pop("device_id", None)
      resource_request["deviceId"] = peer_device
      result["jobSpec"] = {**job_spec, "resourceRequest": resource_request}
  elif isinstance(job_spec, dict) and ("resourceRequest" in job_spec or "resource_request" in job_spec):
    # Non-pool chat calls carry a host-specific VRAM requirement; the
    # peer derives capacity from its own runtime registry instead.
    result["jobSpec"] = {k: v for k, v in job_spec.items() if k not in {"resourceRequest", "resource_request"}}
  return result


def declared_vram_mb(job: Optional[Dict[str, Any]] = None) -> int:
  try:
    request = job_resource_request(job or {})
  except RuntimeError:
    return 0
  return int(request.get("vramRequiredMb") or 0) if request else 0


def shared_vram_can_admit(device_id: str, required_vram_mb: int, reserved_vram_mb: int) -> bool:
  if required_vram_mb <= 0:
    return False
  telemetry = parse_nvidia_smi()
  devices = telemetry.get("devices") if isinstance(telemetry, dict) else []
  device = next((item for item in devices if item.get("deviceId") == device_id), None)
  if not telemetry.get("available") or not isinstance(device, dict):
    return False
  free_mb = int(device.get("vramFreeMb") or 0)
  return free_mb - max(0, int(reserved_vram_mb or 0)) >= required_vram_mb


def profile_list() -> List[Dict[str, Any]]:
  with _LOCK:
    names = sorted(_PROFILES.keys())
    return [
      {
        "profileName": name,
        "runtimeName": normalize_text(_PROFILES.get(name, {}).get("runtimeName")),
        "loaded": bool(_PROFILES.get(name, {}).get("loaded", False)),
        "gpuResident": bool(_PROFILES.get(name, {}).get("gpuResident", False)),
        "gpuResidencyReason": normalize_text(_PROFILES.get(name, {}).get("gpuResidencyReason"))
      }
      for name in names
    ]


def minimal_jobs() -> List[Dict[str, Any]]:
  with _LOCK:
    values = list(_JOBS.values())
  values.sort(key=lambda item: item.get("submittedAt") or "")
  out = []
  for job in values:
    if job.get("status") not in {"queued", "running"}:
      continue
    out.append({
      "remoteJobId": job.get("remoteJobId"),
      "handleId": job.get("handleId"),
      "runtimeName": job.get("runtimeName"),
      "profileName": job.get("profileName"),
      "phase": job.get("phase") or "",
      "resolvedModel": job.get("resolvedModel") or (job.get("route") or {}).get("resolvedModel") or "",
      "priority": job_priority(job),
      "deviceId": job.get("deviceId") or "",
      "status": job.get("status"),
      "submittedAt": job.get("submittedAt") or "",
      "firstSubmittedAt": job.get("firstSubmittedAt") or job.get("submittedAt") or "",
      "startedAt": job.get("startedAt") or "",
      "executionHostId": job.get("executionHostId") or "",
      "sessionTag": normalize_session_display_tag(job.get("sessionDisplayTag")) or session_display_tag(job.get("sessionAffinityId")),
      "poolFamily": job_pool_family(job),
      "source": job.get("source") or {"hostId": "unknown"},
      "forwarded": bool(job.get("forwarded", False))
    })
  return out


def queue_view() -> Dict[str, Any]:
  jobs = minimal_jobs()
  local_counts = local_queue_counts()
  cap = soft_queue_cap()
  local_queued = local_counts["queuedCount"]
  with _LOCK:
    dispatch_paused = state._DISPATCH_PAUSED
    cutoff = time.time() - _RECENT_OFFLOAD_TTL_SECONDS
    while _RECENT_OFFLOADS and _RECENT_OFFLOADS[0].get("finishedEpoch", time.time()) < cutoff:
      _RECENT_OFFLOADS.pop(0)
    recent_offloads = list(reversed(_RECENT_OFFLOADS[-5:]))
  return {
    "queueDepth": queue_depth(),
    "queuedCount": sum(1 for job in jobs if job.get("status") == "queued"),
    "runningCount": sum(1 for job in jobs if job.get("status") == "running"),
    "localQueuedCount": local_queued,
    "localRunningCount": local_counts["runningCount"],
    "dispatchPaused": dispatch_paused,
    "acceptingJobs": True,
    "softQueueCap": cap,
    "queueOverSoftCap": local_queued > cap,
    "queueMetrics": queue_metrics(),
    "jobs": jobs,
    "recentOffloads": recent_offloads
  }


# Completed external overflow jobs, oldest first, capped. Active ones are
# already visible via minimal_jobs(); this keeps finished offloads visible
# to `housekeeper status` for a while after they complete, then expires
# them so a quiet host does not show stale successes forever.
_RECENT_OFFLOADS: List[Dict[str, Any]] = []
_RECENT_OFFLOAD_TTL_SECONDS = 900  # 15 minutes


def _record_recent_offload(job: Dict[str, Any], model: Optional[str], status: str,
                           provider: Optional[str] = None) -> None:
  with _LOCK:
    _RECENT_OFFLOADS.append({
      **({"provider": provider} if provider else {}),
      "jobId": normalize_text(job.get("remoteJobId")),
      "model": model or "",
      "status": status,
      "seconds": job.get("executionSeconds"),
      "startedAt": normalize_text(job.get("startedAt")),
      "finishedAt": job.get("finishedAt") or utc_now_iso(),
      "finishedEpoch": time.time(),
    })
    del _RECENT_OFFLOADS[:-10]


def record_commandcode_offload(job: Dict[str, Any], model: Optional[str], status: str) -> None:
  _record_recent_offload(job, model, status)


def record_codex_offload(job: Dict[str, Any], model: Optional[str], status: str) -> None:
  _record_recent_offload(job, model, status, provider="codex")


def set_dispatch_paused(paused: bool) -> Dict[str, Any]:
  with _LOCK:
    state._DISPATCH_PAUSED = bool(paused)
  return queue_view()


def dispatch_paused() -> bool:
  with _LOCK:
    return state._DISPATCH_PAUSED


def wait_for_dispatch_resume(cancel_event: threading.Event) -> None:
  while dispatch_paused():
    if cancel_event.wait(0.1):
      raise CancelledJobError("job cancelled while waiting for Housekeeper dispatch resume")


def maintenance_request_is_local(client_address: Any) -> bool:
  try:
    address = ipaddress.ip_address(str(client_address[0]).split("%", 1)[0])
  except (IndexError, TypeError, ValueError):
    return False
  if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
    address = address.ipv4_mapped
  return address.is_loopback


def normalize_job_source(payload: Dict[str, Any], peer_address: str = "") -> Dict[str, Any]:
  source = payload.get("source") if isinstance(payload.get("source"), dict) else {}
  routing = payload.get("routing") if isinstance(payload.get("routing"), dict) else {}
  source_host = (
    normalize_text(source.get("hostId"))
    or normalize_text(payload.get("sourceHostId"))
    or normalize_text(payload.get("hostId"))
    or normalize_text(routing.get("originHostId"))
    # First-hop submissions enter the fleet at this housekeeper; its own
    # host id is the origin, never "unknown".
    or normalize_text(state.HOST_ID)
    or "unknown"
  )
  source_username = (
    normalize_text(source.get("username"))
    or normalize_text(payload.get("username"))
  )
  worker_id = normalize_text(source.get("workerId"))
  try:
    process_id = max(0, int(source.get("processId") or 0))
  except (TypeError, ValueError):
    process_id = 0

  # On the first hop, record the TCP peer seen by this manager. Forwarded hops
  # preserve that original address rather than replacing it with a peer manager.
  source_peer = normalize_text(source.get("peerAddress"))
  if route_forward_depth(payload) == 0 and peer_address:
    source_peer = normalize_text(peer_address)

  normalized = {"hostId": source_host}
  if source_username:
    normalized["username"] = source_username
  if worker_id:
    normalized["workerId"] = worker_id
  if process_id:
    normalized["processId"] = process_id
  if source_peer:
    normalized["peerAddress"] = source_peer
  return normalized


def parse_bool_env(name: str, default: bool = False) -> bool:
  return parse_bool_value(os.environ.get(name), default)


def parse_bool_value(raw: Any, default: bool = False) -> bool:
  if isinstance(raw, bool):
    return raw
  value = normalize_text(raw).lower()
  if not value:
    return default
  return value in {"1", "true", "yes", "on", "truth"}


def peer_timeout_ms() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_PEER_TIMEOUT_MS"))
  try:
    value = int(raw) if raw else DEFAULT_PEER_TIMEOUT_MS
  except ValueError:
    value = DEFAULT_PEER_TIMEOUT_MS
  return max(100, min(10000, value))


def peer_failure_limit() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_PEER_FAILURE_LIMIT"))
  try:
    value = int(raw) if raw else DEFAULT_PEER_FAILURE_LIMIT
  except ValueError:
    value = DEFAULT_PEER_FAILURE_LIMIT
  return max(1, min(20, value))


def peer_cooldown_seconds() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_PEER_COOLDOWN_SEC"))
  try:
    value = int(raw) if raw else DEFAULT_PEER_COOLDOWN_SECONDS
  except ValueError:
    value = DEFAULT_PEER_COOLDOWN_SECONDS
  return max(5, min(3600, value))


def peer_health_interval_seconds() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_PEER_HEALTH_INTERVAL_SEC"))
  try:
    value = int(raw) if raw else DEFAULT_PEER_HEALTH_INTERVAL_SECONDS
  except ValueError:
    value = DEFAULT_PEER_HEALTH_INTERVAL_SECONDS
  return max(5, min(300, value))


def forwarded_job_watchdog_interval_seconds() -> int:
  return _env_seconds(
    "GPU_HOUSEKEEPER_FORWARD_WATCHDOG_INTERVAL_SEC",
    DEFAULT_FORWARDED_JOB_WATCHDOG_INTERVAL_SECONDS,
    minimum=1,
    maximum=300
  )


def forwarded_job_missing_grace_seconds() -> int:
  return _env_seconds(
    "GPU_HOUSEKEEPER_FORWARD_MISSING_GRACE_SEC",
    DEFAULT_FORWARDED_JOB_MISSING_GRACE_SECONDS,
    minimum=0,
    maximum=24 * 60 * 60
  )


def forwarded_job_max_lifetime_seconds() -> int:
  return _env_seconds(
    "GPU_HOUSEKEEPER_FORWARD_MAX_LIFETIME_SEC",
    DEFAULT_FORWARDED_JOB_MAX_LIFETIME_SECONDS,
    minimum=60,
    maximum=7 * 24 * 60 * 60
  )


def _env_seconds(name: str, default: int, *, minimum: int, maximum: int) -> int:
  raw = normalize_text(os.environ.get(name))
  try:
    value = int(raw) if raw else default
  except ValueError:
    value = default
  return max(minimum, min(maximum, value))


def job_age_seconds(job: Dict[str, Any]) -> float:
  """Age of the accepted job, from the durable intake timestamp the proxy was written with."""
  submitted_epoch = float(job.get("submittedEpoch") or 0)
  if submitted_epoch <= 0:
    submitted_epoch = parse_iso_epoch(job.get("submittedAt"))
  if submitted_epoch <= 0:
    return 0.0
  return max(0.0, time.time() - submitted_epoch)


def peer_submit_retry_seconds() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_SUBMIT_RETRY_SECONDS"))
  try:
    value = int(raw) if raw else DEFAULT_PEER_SUBMIT_RETRY_SECONDS
  except ValueError:
    value = DEFAULT_PEER_SUBMIT_RETRY_SECONDS
  return max(1, min(3600, value))


def peer_forward_submit_retry_seconds() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_FORWARD_SUBMIT_RETRY_SECONDS"))
  try:
    value = int(raw) if raw else 30
  except ValueError:
    value = 30
  return max(1, min(60, value))


def peer_forward_submit_timeout_ms() -> int:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_FORWARD_SUBMIT_TIMEOUT_MS"))
  try:
    value = int(raw) if raw else 10000
  except ValueError:
    value = 10000
  return max(250, min(30000, value))


def peer_health_snapshot() -> Dict[str, Dict[str, Any]]:
  now = time.time()
  with _LOCK:
    snapshots = {}
    for host_id, state in _PEER_HEALTH.items():
      unavailable_until = float(state.get("unavailableUntilEpoch") or 0)
      retry_in = max(0, int(unavailable_until - now))
      snapshots[host_id] = {
        "status": "unavailable" if retry_in else ("available" if state.get("lastSuccessAt") else "unknown"),
        "consecutiveFailures": int(state.get("consecutiveFailures") or 0),
        "lastSuccessAt": state.get("lastSuccessAt") or "",
        "lastFailureAt": state.get("lastFailureAt") or "",
        "lastError": state.get("lastError") or "",
        "retryInSeconds": retry_in,
        "unavailableUntil": datetime.fromtimestamp(unavailable_until, timezone.utc).isoformat().replace("+00:00", "Z")
        if retry_in else ""
      }
    return snapshots


def peer_is_quarantined(peer_host_id: str) -> bool:
  with _LOCK:
    state = _PEER_HEALTH.get(normalize_text(peer_host_id).lower()) or {}
    return float(state.get("unavailableUntilEpoch") or 0) > time.time()


def record_peer_success(peer_host_id: str) -> None:
  host_id = normalize_text(peer_host_id).lower()
  if not host_id:
    return
  with _LOCK:
    state = _PEER_HEALTH.setdefault(host_id, {})
    state.update({
      "consecutiveFailures": 0,
      "lastSuccessAt": utc_now_iso(),
      "lastError": "",
      "unavailableUntilEpoch": 0
    })


def record_peer_failure(peer_host_id: str, reason: str) -> bool:
  host_id = normalize_text(peer_host_id).lower()
  if not host_id:
    return False
  now = time.time()
  tripped = False
  with _LOCK:
    state = _PEER_HEALTH.setdefault(host_id, {})
    if float(state.get("unavailableUntilEpoch") or 0) > now:
      return True
    failures = int(state.get("consecutiveFailures") or 0) + 1
    state.update({"consecutiveFailures": failures, "lastFailureAt": utc_now_iso(), "lastError": normalize_text(reason)})
    if failures >= peer_failure_limit():
      state["unavailableUntilEpoch"] = now + peer_cooldown_seconds()
      tripped = True
  if tripped:
    print(
      f"[gpu-housekeeper] peer {host_id} quarantined for {peer_cooldown_seconds()}s after "
      f"{peer_failure_limit()} consecutive failures: {normalize_text(reason)}",
      flush=True
    )
    # Health failures only pause new placements. An accepted forwarded job may
    # still be running remotely; status polling will reconcile it after recovery.
  return tripped


def probe_peer_health(peer_host_id: str, peer_urls: str) -> Dict[str, Any]:
  if peer_is_quarantined(peer_host_id):
    return peer_health_snapshot().get(normalize_text(peer_host_id).lower(), {"status": "unavailable"})
  failures = []
  endpoints = [normalize_text(item) for item in peer_urls.split("|") if normalize_text(item)]
  for peer_url in endpoints:
    try:
      response = peer_request_json(peer_url, "/health", timeout_ms=peer_timeout_ms())
      if normalize_text(response.get("status")).lower() not in {"ok", "healthy"}:
        raise RuntimeError(normalize_text(response.get("status")) or "peer health check returned no healthy status")
      learn_peers_from_snapshot(peer_host_id, response)
      record_peer_success(peer_host_id)
      return {"hostId": peer_host_id, "status": "available", "url": peer_url}
    except Exception as err:
      failures.append(f"{peer_url}: {normalize_text(err) or 'peer health check failed'}")
  reason = "all peer health endpoints failed: " + "; ".join(failures)
  quarantined = record_peer_failure(peer_host_id, reason)
  return {"hostId": peer_host_id, "status": "unavailable" if quarantined else "degraded", "error": reason}


def peer_health_monitor_loop() -> None:
  while True:
    for peer_host_id, peer_urls in configured_peers().items():
      try:
        probe_peer_health(peer_host_id, peer_urls)
      except Exception as err:
        print(f"[gpu-housekeeper] peer monitor error for {peer_host_id}: {normalize_text(err)}", flush=True)
    time.sleep(peer_health_interval_seconds())


def parse_peer_registry(raw: str = "") -> Dict[str, str]:
  peers: Dict[str, str] = {}
  for item in normalize_text(raw).split(";"):
    entry = item.strip()
    if not entry or "=" not in entry:
      continue
    host_id, url = entry.split("=", 1)
    host = normalize_text(host_id).lower()
    base = normalize_text(url).rstrip("/")
    if host and base.startswith(("http://", "https://")):
      peers[host] = base
  return peers


def _peer_host_id_valid(host_id: str) -> bool:
  return bool(re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", host_id))


def _peer_url_endpoints(value: Any) -> List[str]:
  """Validate and normalize one peer's advertised http(s) endpoints."""
  if isinstance(value, str):
    candidates = value.split("|")
  elif isinstance(value, (list, tuple)):
    candidates = list(value)
  else:
    return []
  endpoints: List[str] = []
  for candidate in candidates:
    url = normalize_text(candidate).rstrip("/")
    if not url or len(url) > 512 or any(character.isspace() for character in url):
      continue
    if not url.startswith(("http://", "https://")):
      continue
    if url not in endpoints:
      endpoints.append(url)
    if len(endpoints) >= MAX_PEER_ENDPOINTS_PER_HOST:
      break
  return endpoints


def _merge_peer_urls(existing: str, advertised: List[str]) -> tuple[str, bool]:
  endpoints = _peer_url_endpoints(existing)
  changed = False
  for url in advertised:
    if url not in endpoints:
      endpoints.append(url)
      changed = True
  return "|".join(endpoints), changed


def configured_peers() -> Dict[str, str]:
  """Return seed peers merged with peers discovered from other peers."""
  peers = parse_peer_registry(os.environ.get("GPU_HOUSEKEEPER_PEERS", ""))
  with state._DISCOVERED_PEERS_LOCK:
    discovered = dict(state._DISCOVERED_PEERS)
  for host_id, url in discovered.items():
    merged, _ = _merge_peer_urls(peers.get(host_id, ""), _peer_url_endpoints(url))
    if merged:
      peers[host_id] = merged
  return peers


def federation_peer_entries(peers: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
  known = peers if isinstance(peers, dict) else configured_peers()
  return [
    {"hostId": host_id, "url": url}
    for host_id, url in known.items()
    if url
  ]


def learn_peers_from_snapshot(source_host_id: str, payload: Any) -> List[str]:
  """Merge peers advertised in a peer's /health or /snapshot federation map.

  The configured seed list is only a hint: any known peer can introduce more
  peers, and every host re-advertises its merged set so discovery is
  transitive. Self, malformed host ids/URLs and duplicate endpoints are
  ignored; the discovered map only grows and is bounded.
  """
  if not isinstance(payload, dict):
    return []
  federation = payload.get("federation") if isinstance(payload.get("federation"), dict) else {}
  raw_peers = federation.get("peers")
  if not isinstance(raw_peers, list):
    raw_peers = payload.get("peers") if isinstance(payload.get("peers"), list) else []
  self_host = normalize_text(state.HOST_ID).lower()
  added: List[str] = []
  with state._DISCOVERED_PEERS_LOCK:
    known = configured_peers()
    for item in raw_peers:
      if not isinstance(item, dict):
        continue
      host_id = normalize_text(item.get("hostId")).lower()
      if not host_id or host_id == self_host or not _peer_host_id_valid(host_id):
        continue
      advertised = _peer_url_endpoints(item.get("url"))
      if not advertised:
        continue
      existing = known.get(host_id, "")
      merged, changed = _merge_peer_urls(existing, advertised)
      if not merged or (existing and not changed):
        continue
      if host_id not in state._DISCOVERED_PEERS and len(state._DISCOVERED_PEERS) >= MAX_DISCOVERED_PEERS:
        continue
      state._DISCOVERED_PEERS[host_id] = merged
      known[host_id] = merged
      if host_id not in added:
        added.append(host_id)
  if added:
    print(
      f"[gpu-housekeeper] learned peers from {normalize_text(source_host_id) or 'peer'}: "
      f"{', '.join(added)}",
      flush=True
    )
  return added


def peer_route_candidate_with_fallback(
  peer_host_id: str,
  peer_urls: str,
  job: Dict[str, Any]
) -> Dict[str, Any]:
  if peer_is_quarantined(peer_host_id):
    state = peer_health_snapshot().get(normalize_text(peer_host_id).lower(), {})
    raise RuntimeError(
      f"peer host {peer_host_id} is quarantined after repeated failures "
      f"(retry in {state.get('retryInSeconds', 0)}s)"
    )
  endpoints = [normalize_text(item) for item in peer_urls.split("|") if normalize_text(item)]
  failures = []
  for peer_url in endpoints:
    try:
      candidate = peer_route_candidate(peer_host_id, peer_url, job)
      record_peer_success(peer_host_id)
      return candidate
    except Exception as err:
      failures.append(f"{peer_url}: {normalize_text(err) or 'peer request failed'}")
  reason = "all peer endpoints failed: " + "; ".join(failures)
  record_peer_failure(peer_host_id, reason)
  raise RuntimeError(reason)


def peer_route_cache_signature(job: Dict[str, Any]) -> str:
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  profile_name = normalize_text(job.get("resolvedModel")) or normalize_text(job.get("profileName"))
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
  try:
    resource = job_resource_request({"jobSpec": job_spec}) or {}
  except Exception:
    resource = job_spec.get("resourceRequest") if isinstance(job_spec.get("resourceRequest"), dict) else {}
  options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
  signature = {
    "runtime": runtime_name,
    "requiresVision": strata_job_requires_vision(job),
    "profile": profile_name,
    "device": normalize_text(job.get("deviceId")),
    "dischargeAllowed": job.get("dischargeAllowed", True) is not False,
    "resource": resource,
    "model": normalize_text(payload.get("model")),
    "contextLength": options.get("num_ctx") or payload.get("context_length") or payload.get("contextWindow") or 0,
    "promptEstimate": estimated_prompt_tokens(job),
  }
  return json.dumps(signature, sort_keys=True, separators=(",", ":"))


def _finish_peer_route_probe(cache_key: tuple, future: Any, peer_host_id: str, peer_url: str) -> None:
  try:
    candidate = future.result()
  except Exception as err:
    candidate = {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "immediate": False,
      "reason": normalize_text(err) or "peer route probe failed"
    }
  now = time.monotonic()
  with _PEER_ROUTE_LOCK:
    _PEER_ROUTE_STATS["completedProbes"] += 1
    _PEER_ROUTE_CACHE[cache_key] = {"observedAt": now, "candidate": candidate}
    if _PEER_ROUTE_INFLIGHT.get(cache_key) is future:
      _PEER_ROUTE_INFLIGHT.pop(cache_key, None)
    if len(_PEER_ROUTE_CACHE) > 512:
      oldest = sorted(_PEER_ROUTE_CACHE, key=lambda key: _PEER_ROUTE_CACHE[key].get("observedAt", 0))
      for old_key in oldest[:len(_PEER_ROUTE_CACHE) - 512]:
        _PEER_ROUTE_CACHE.pop(old_key, None)


def peer_route_candidate_quick(
  peer_host_id: str,
  peer_urls: str,
  job: Dict[str, Any],
  *,
  wait_seconds: Optional[float] = None
) -> Optional[Dict[str, Any]]:
  """Use recent peer capacity and bound first-probe latency for submission."""
  if wait_seconds is None:
    if normalize_text(job.get("runtimeName")).lower() == "comfyui":
      wait_seconds = _COMFYUI_PEER_ROUTE_WAIT_SEC
    elif is_logical_qwen4_pool_job(job):
      wait_seconds = _QWEN4_PEER_ROUTE_WAIT_SEC
    else:
      wait_seconds = _PEER_ROUTE_WAIT_SEC
  signature = peer_route_cache_signature(job)
  endpoints = [normalize_text(item) for item in peer_urls.split("|") if normalize_text(item)]
  peer_url = endpoints[0] if endpoints else ""
  cache_key = (normalize_text(peer_host_id).lower(), tuple(endpoints), signature)
  if peer_is_quarantined(peer_host_id):
    state = peer_health_snapshot().get(normalize_text(peer_host_id).lower(), {})
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "immediate": False,
      "reason": f"peer host {peer_host_id} is quarantined (retry in {state.get('retryInSeconds', 0)}s)"
    }
  now = time.monotonic()
  with _PEER_ROUTE_LOCK:
    cached = _PEER_ROUTE_CACHE.get(cache_key)
    age = now - float(cached.get("observedAt") or 0) if cached else float("inf")
    if cached and age <= _PEER_ROUTE_CACHE_TTL_SEC:
      _PEER_ROUTE_STATS["cacheHits"] += 1
      return copy.deepcopy(cached.get("candidate"))
    future = _PEER_ROUTE_INFLIGHT.get(cache_key)
    if future is None:
      if len(_PEER_ROUTE_INFLIGHT) >= _PEER_ROUTE_MAX_INFLIGHT:
        _PEER_ROUTE_STATS["probeDeferrals"] += 1
        return None
      future = _PEER_ROUTE_EXECUTOR.submit(peer_route_candidate_with_fallback, peer_host_id, peer_urls, job)
      _PEER_ROUTE_INFLIGHT[cache_key] = future
      future.add_done_callback(
        lambda completed, key=cache_key, host=peer_host_id, url=peer_url:
          _finish_peer_route_probe(key, completed, host, url)
      )
    if cached and age <= max(5.0, _PEER_ROUTE_CACHE_TTL_SEC * 5):
      _PEER_ROUTE_STATS["cacheHits"] += 1
      return copy.deepcopy(cached.get("candidate"))

  completed, _pending = wait([future], timeout=max(0.0, float(wait_seconds)))
  if not completed:
    with _PEER_ROUTE_LOCK:
      _PEER_ROUTE_STATS["probeDeferrals"] += 1
    return None
  try:
    return copy.deepcopy(future.result())
  except Exception as err:
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "immediate": False,
      "reason": normalize_text(err) or "peer route probe failed"
    }


def session_affinity_id(payload: Dict[str, Any]) -> str:
  existing = normalize_text(payload.get("sessionAffinityId")).lower()
  if re.fullmatch(r"[a-f0-9]{64}", existing):
    return existing
  key = normalize_text(payload.get("sessionAffinityKey"))
  if not key:
    return ""
  if len(key) > 2048:
    raise ValueError("sessionAffinityKey must be at most 2048 characters")
  runtime_name = normalize_text(payload.get("runtimeName")).lower()
  profile_name = normalize_text(payload.get("profileName"))
  digest = sha256(f"{runtime_name}\0{profile_name}\0{key}".encode("utf-8")).hexdigest()
  return digest


def session_display_tag(affinity_id: Any) -> str:
  """Short, display-only tag for a validated session affinity digest."""
  value = normalize_text(affinity_id).lower()
  return value[:8] if re.fullmatch(r"[a-f0-9]{64}", value) else ""


def normalize_session_display_tag(value: Any) -> str:
  value = normalize_text(value).lower()
  return value if re.fullmatch(r"[a-f0-9]{8}", value) else ""


def session_affinity_state_path() -> Path:
  return pya_loading_dir() / "session-affinity.pya"


def restore_session_affinity_state() -> int:
  fields = read_pya_observation(session_affinity_state_path(), SESSION_AFFINITY_STATE_ROOT) or {}
  now_epoch = time.time()
  now_monotonic = time.monotonic()
  restored = []
  discarded_state = False
  for key, raw_value in fields.items():
    match = re.fullmatch(r"session ([a-f0-9]{64})", normalize_text(key))
    if not match:
      continue
    if not isinstance(raw_value, str):
      discarded_state = True
      continue
    try:
      value = json.loads(raw_value)
      host_id = normalize_text(value.get("hostId")).lower()
      last_used_epoch = float(value.get("lastUsedEpoch"))
    except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
      discarded_state = True
      continue
    age = max(0.0, now_epoch - last_used_epoch)
    if not host_id or age > _SESSION_AFFINITY_TTL_SEC:
      discarded_state = True
      continue
    restored.append((match.group(1), {
      "hostId": host_id,
      "lastUsed": now_monotonic - age,
      "lastUsedEpoch": now_epoch - age
    }))
  restored.sort(key=lambda item: item[1]["lastUsed"])
  with _LOCK:
    _SESSION_AFFINITY.clear()
    _SESSION_AFFINITY.update(restored[-_SESSION_AFFINITY_MAX_ENTRIES:])
  _SESSION_AFFINITY_PERSIST_EVENT.clear()
  if discarded_state or len(restored) > _SESSION_AFFINITY_MAX_ENTRIES:
    _SESSION_AFFINITY_PERSIST_EVENT.set()
  return len(_SESSION_AFFINITY)


def persist_session_affinity_state() -> Path:
  with _SESSION_AFFINITY_PERSIST_LOCK:
    now_epoch = time.time()
    now_monotonic = time.monotonic()
    with _LOCK:
      expired = [
        key for key, value in _SESSION_AFFINITY.items()
        if now_monotonic - float(value.get("lastUsed") or 0) > _SESSION_AFFINITY_TTL_SEC
      ]
      for key in expired:
        _SESSION_AFFINITY.pop(key, None)
      entries = list(_SESSION_AFFINITY.items())[-_SESSION_AFFINITY_MAX_ENTRIES:]
    lines = [f"su name {SESSION_AFFINITY_STATE_ROOT} be json map def", "su name schema version ob num 1 ya"]
    for affinity_id, value in entries:
      last_used_epoch = float(value.get("lastUsedEpoch") or now_epoch)
      encoded = json.dumps({
        "hostId": normalize_text(value.get("hostId")).lower(),
        "lastUsedEpoch": last_used_epoch
      }, separators=(",", ":"))
      lines.append(f"su name session {affinity_id} ob text {json.dumps(encoded)} ya")
    lines.extend(["prah", ""])
    path = session_affinity_state_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary_path = None
    try:
      with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False
      ) as stream:
        temporary_path = Path(stream.name)
        os.chmod(temporary_path, 0o600)
        stream.write("\n".join(lines))
        stream.flush()
        os.fsync(stream.fileno())
      os.replace(temporary_path, path)
      directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
      try:
        os.fsync(directory_fd)
      finally:
        os.close(directory_fd)
    finally:
      if temporary_path is not None:
        try:
          temporary_path.unlink()
        except FileNotFoundError:
          pass
    return path


def glimmer_snapshot_state_path() -> Path:
  return pya_loading_dir() / "glimmer-snapshots.pya"


def glimmer_snapshot_fingerprint(runtime_entry: Dict[str, Any]) -> str:
  """Identity of the KV layout; snapshots restore only on an exact match."""
  properties = llama_cpp_runtime_properties(runtime_entry)
  launch = cached_launch_config(normalize_text(runtime_entry.get("containerName")))
  parts = [
    normalize_text(state.HOST_ID).lower(),
    normalize_text(runtime_entry.get("openaiModelId")),
    normalize_text(properties.get("build_info")),
    launch.get("cacheTypeK", ""),
    launch.get("cacheTypeV", ""),
    str(launch.get("parallelSlots") or ""),
  ]
  return sha256("\0".join(parts).encode("utf-8")).hexdigest()[:24]


def glimmer_snapshot_filename(affinity_id: str, fingerprint: str) -> str:
  return sha256(f"{affinity_id}\0{fingerprint}".encode("utf-8")).hexdigest()[:32] + ".bin"


def glimmer_snapshot_enabled(runtime_entry: Dict[str, Any]) -> bool:
  """Snapshots only on a single-slot Glimmer with a save path configured."""
  launch = cached_launch_config(normalize_text(runtime_entry.get("containerName")))
  return bool(launch.get("slotSavePath")) and launch.get("parallelSlots", 1) == 1


_SNAPSHOT_DIR = Path("/data/snapshots")
_SNAPSHOT_HEALTH = "configured"


def trim_snapshot_files() -> None:
  """Prune only Housekeeper cache files. Slot erase clears live KV, not files."""
  if not _SNAPSHOT_DIR.is_dir():
    return
  with _LOCK:
    indexed = {v["filename"]: key for key, v in _GLIMMER_SNAPSHOTS.items()}
  sizes = {p.name: p.stat().st_size for p in _SNAPSHOT_DIR.iterdir()
           if re.fullmatch(r"[0-9a-f]{32}\.bin", p.name) and not p.is_symlink() and p.is_file()}
  total = sum(sizes.values())
  for name in sorted(sizes.keys() - indexed.keys()) + list(indexed):
    if name in indexed and total <= 8 * 1024**3:
      break
    if name in sizes:
      (_SNAPSHOT_DIR / name).unlink(missing_ok=True)
      total -= sizes[name]
      if name in indexed:
        with _LOCK:
          _GLIMMER_SNAPSHOTS.pop(indexed[name], None)


def slot_action(runtime_entry: Dict[str, Any], action: str, slot_id: int,
                filename: str, timeout_sec: int = 10) -> int:
  """Return confirmed token count, never infer a hit from HTTP 200 alone."""
  global _SNAPSHOT_HEALTH
  try:
    if action not in ("save", "restore") or not re.fullmatch(r"[0-9a-f]{32}\.bin", filename):
      raise ValueError("invalid snapshot operation")
    if action == "save" and shutil.disk_usage(_SNAPSHOT_DIR).free < 16 * 1024**3:
      raise OSError("snapshot disk reserve reached")
    response = request_llama_cpp_json(
      f"/slots/{slot_id}?action={action}", {"filename": filename},
      timeout_sec=timeout_sec, runtime_entry=runtime_entry)
    tokens = response.get("n_saved" if action == "save" else "n_restored")
    if response.get("error") or response.get("id_slot") != slot_id or type(tokens) is not int or tokens <= 0:
      raise ValueError("unconfirmed slot action")
    _SNAPSHOT_HEALTH = "saved" if action == "save" else "restored"
    return tokens
  except Exception as err:
    _SNAPSHOT_HEALTH = action + " failed"
    print(f"[gpu-housekeeper] slot {action} failed: {normalize_text(err)}", flush=True)
    return 0


def _persist_glimmer_snapshots_locked() -> None:
  now_epoch = time.time()
  with _LOCK:
    entries = list(_GLIMMER_SNAPSHOTS.items())
  lines = [f"su name {_GLIMMER_SNAPSHOT_STATE_ROOT} be json map def", "su name schema version ob num 1 ya"]
  for affinity_id, value in entries:
    encoded = json.dumps({
      "filename": normalize_text(value.get("filename")),
      "fingerprint": normalize_text(value.get("fingerprint")),
      "promptTokens": int(value.get("promptTokens") or 0),
      "savedAtEpoch": float(value.get("savedAtEpoch") or now_epoch),
      "lastUsedEpoch": float(value.get("lastUsedEpoch") or now_epoch),
    }, separators=(",", ":"))
    lines.append(f"su name session {affinity_id} ob text {json.dumps(encoded)} ya")
  lines.extend(["prah", ""])
  path = glimmer_snapshot_state_path()
  path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
  temporary_path = None
  try:
    with tempfile.NamedTemporaryFile(
      mode="w", encoding="utf-8", dir=path.parent,
      prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
      temporary_path = Path(stream.name)
      os.chmod(temporary_path, 0o600)
      stream.write("\n".join(lines))
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary_path, path)
  except Exception:
    if temporary_path is not None:
      try:
        temporary_path.unlink()
      except OSError:
        pass
    raise


def persist_glimmer_snapshots() -> None:
  with _GLIMMER_SNAPSHOT_PERSIST_LOCK:
    _persist_glimmer_snapshots_locked()


def restore_glimmer_snapshots() -> int:
  fields = read_pya_observation(glimmer_snapshot_state_path(), _GLIMMER_SNAPSHOT_STATE_ROOT) or {}
  now_epoch = time.time()
  restored = []
  for key, raw_value in fields.items():
    match = re.fullmatch(r"session ([a-f0-9]{64})", normalize_text(key))
    if not match or not isinstance(raw_value, str):
      continue
    try:
      value = json.loads(raw_value)
      filename = normalize_text(value.get("filename"))
      fingerprint = normalize_text(value.get("fingerprint"))
      saved_at = float(value.get("savedAtEpoch"))
      last_used = float(value.get("lastUsedEpoch") or saved_at)
    except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
      continue
    if not filename or not fingerprint or now_epoch - last_used > _GLIMMER_SNAPSHOT_TTL_SEC:
      continue
    restored.append((match.group(1), {
      "filename": filename,
      "fingerprint": fingerprint,
      "promptTokens": int(value.get("promptTokens") or 0),
      "savedAtEpoch": saved_at,
      "lastUsedEpoch": last_used,
    }))
  restored.sort(key=lambda item: item[1]["lastUsedEpoch"])
  with _LOCK:
    _GLIMMER_SNAPSHOTS.clear()
    _GLIMMER_SNAPSHOTS.update(restored[-_GLIMMER_SNAPSHOT_MAX_ENTRIES:])
  return len(_GLIMMER_SNAPSHOTS)


def _evict_glimmer_snapshots_locked() -> List[str]:
  """Drop TTL-expired and LRU-overflow entries; caller holds _LOCK.

  Returns filenames whose runtime-side files should be erased after
  the lock is released (slot actions are HTTP calls).
  """
  now_epoch = time.time()
  evicted: List[str] = []
  expired = [
    key for key, value in _GLIMMER_SNAPSHOTS.items()
    if now_epoch - float(value.get("lastUsedEpoch") or 0) > _GLIMMER_SNAPSHOT_TTL_SEC
  ]
  for key in expired:
    value = _GLIMMER_SNAPSHOTS.pop(key, None) or {}
    if normalize_text(value.get("filename")):
      evicted.append(normalize_text(value["filename"]))
  while len(_GLIMMER_SNAPSHOTS) > _GLIMMER_SNAPSHOT_MAX_ENTRIES:
    oldest_key, oldest = next(iter(_GLIMMER_SNAPSHOTS.items()))
    _GLIMMER_SNAPSHOTS.pop(oldest_key, None)
    if normalize_text(oldest.get("filename")):
      evicted.append(normalize_text(oldest["filename"]))
  return evicted


def note_glimmer_job_outcome(runtime_name: str, job: Dict[str, Any], outcome: str) -> None:
  """Track the last successfully executed session for save-before-switch."""
  name = normalize_text(runtime_name).lower()
  if name != "glimmer":
    return
  affinity_id = normalize_text(job.get("sessionAffinityId"))
  if outcome == "success" and affinity_id:
    with _LOCK:
      _GLIMMER_SNAPSHOT_LAST_SESSION[name] = affinity_id
  else:
    # The slot may hold partial KV from the failed job; never save it.
    with _LOCK:
      _GLIMMER_SNAPSHOT_LAST_SESSION.pop(name, None)


def glimmer_snapshot_switch(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
  """Save the previous session's slot, then restore the incoming one.

  Runs after the execution gate is held, so the slot is idle. Every
  failure path falls through to a normal request; snapshots never
  fail a job. Returns restore bookkeeping for the job record, or
  None when snapshots are not enabled for this runtime.
  """
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  if runtime_name != "glimmer":
    return None
  entry = runtime_registry.get("glimmer") or {}
  if not glimmer_snapshot_enabled(entry):
    return None
  incoming_id = normalize_text(job.get("sessionAffinityId"))
  with _LOCK:
    previous_id = _GLIMMER_SNAPSHOT_LAST_SESSION.get(runtime_name, "")
  if incoming_id and previous_id == incoming_id:
    return {"outcome": "none", "durationMs": 0.0}
  if previous_id and previous_id != incoming_id:
    fingerprint = glimmer_snapshot_fingerprint(entry)
    filename = glimmer_snapshot_filename(previous_id, fingerprint)
    saved = slot_action(entry, "save", 0, filename)
    if saved:
      now_epoch = time.time()
      with _LOCK:
        _GLIMMER_SNAPSHOTS[previous_id] = {
          "filename": filename, "fingerprint": fingerprint,
          "promptTokens": saved, "savedAtEpoch": now_epoch, "lastUsedEpoch": now_epoch,
        }
        _GLIMMER_SNAPSHOTS.move_to_end(previous_id)
        _evict_glimmer_snapshots_locked()
      trim_snapshot_files()
      persist_glimmer_snapshots()
    else:
      with _LOCK:
        _GLIMMER_SNAPSHOTS.pop(previous_id, None)
      persist_glimmer_snapshots()
      print(f"[gpu-housekeeper] glimmer snapshot save failed for session {session_display_tag(previous_id)}", flush=True)
  if not incoming_id:
    return {"outcome": "none", "durationMs": 0.0}
  started = time.monotonic()
  with _LOCK:
    entry_record = _GLIMMER_SNAPSHOTS.get(incoming_id)
    entry_record = dict(entry_record) if entry_record else None
  if not entry_record:
    return {"outcome": "miss", "durationMs": 0.0}
  fingerprint = glimmer_snapshot_fingerprint(entry)
  if entry_record.get("fingerprint") != fingerprint:
    with _LOCK:
      _GLIMMER_SNAPSHOTS.pop(incoming_id, None)
    persist_glimmer_snapshots()
    return {"outcome": "miss", "durationMs": 0.0}
  restored = slot_action(entry, "restore", 0, entry_record.get("filename", ""))
  if restored:
    now_epoch = time.time()
    with _LOCK:
      if incoming_id in _GLIMMER_SNAPSHOTS:
        _GLIMMER_SNAPSHOTS[incoming_id]["lastUsedEpoch"] = now_epoch
        _GLIMMER_SNAPSHOTS.move_to_end(incoming_id)
    persist_glimmer_snapshots()
    return {
      "outcome": "hit",
      "durationMs": round((time.monotonic() - started) * 1000, 3),
      "promptTokens": restored,
    }
  with _LOCK:
    _GLIMMER_SNAPSHOTS.pop(incoming_id, None)
  persist_glimmer_snapshots()
  return {"outcome": "failed", "durationMs": round((time.monotonic() - started) * 1000, 3)}


def session_affinity_persistence_loop() -> None:
  while True:
    _SESSION_AFFINITY_PERSIST_EVENT.wait()
    time.sleep(0.25)
    _SESSION_AFFINITY_PERSIST_EVENT.clear()
    try:
      persist_session_affinity_state()
    except Exception as err:
      print(f"[gpu-housekeeper] could not persist session affinity state: {normalize_text(err)}", flush=True)


def session_affinity_owner(affinity_id: str) -> str:
  if not affinity_id:
    return ""
  now = time.monotonic()
  with _LOCK:
    expired = [
      key for key, value in _SESSION_AFFINITY.items()
      if now - float(value.get("lastUsed") or 0) > _SESSION_AFFINITY_TTL_SEC
    ]
    for key in expired:
      _SESSION_AFFINITY.pop(key, None)
    if expired:
      _SESSION_AFFINITY_PERSIST_EVENT.set()
    value = _SESSION_AFFINITY.get(affinity_id)
    if not value:
      return ""
    value["lastUsed"] = now
    now_epoch = time.time()
    if now_epoch - float(value.get("lastUsedEpoch") or 0) >= 60:
      value["lastUsedEpoch"] = now_epoch
      _SESSION_AFFINITY_PERSIST_EVENT.set()
    _SESSION_AFFINITY.move_to_end(affinity_id)
    return normalize_text(value.get("hostId")).lower()


def session_affinity_has_active_job(affinity_id: str) -> bool:
  if not affinity_id:
    return False
  terminal = {"success", "fail", "cancelled"}
  with _LOCK:
    return any(
      normalize_text(job.get("sessionAffinityId")) == affinity_id
      and normalize_text(job.get("status")).lower() not in terminal
      for job in _JOBS.values()
    )


def remember_session_affinity(affinity_id: str, host_id: str) -> None:
  if not affinity_id or not normalize_text(host_id):
    return
  now = time.monotonic()
  now_epoch = time.time()
  with _LOCK:
    previous = _SESSION_AFFINITY.get(affinity_id)
    _SESSION_AFFINITY[affinity_id] = {
      "hostId": normalize_text(host_id).lower(),
      "lastUsed": now,
      "lastUsedEpoch": now_epoch
    }
    _SESSION_AFFINITY.move_to_end(affinity_id)
    while len(_SESSION_AFFINITY) > _SESSION_AFFINITY_MAX_ENTRIES:
      _SESSION_AFFINITY.popitem(last=False)
    if not previous or normalize_text(previous.get("hostId")).lower() != normalize_text(host_id).lower():
      _SESSION_AFFINITY_PERSIST_EVENT.set()


def routing_metrics() -> Dict[str, Any]:
  now = time.monotonic()
  with _LOCK:
    expired = [
      key for key, value in _SESSION_AFFINITY.items()
      if now - float(value.get("lastUsed") or 0) > _SESSION_AFFINITY_TTL_SEC
    ]
    for key in expired:
      _SESSION_AFFINITY.pop(key, None)
    if expired:
      _SESSION_AFFINITY_PERSIST_EVENT.set()
    affinity_entries = len(_SESSION_AFFINITY)
  with _PEER_ROUTE_LOCK:
    peer_stats = dict(_PEER_ROUTE_STATS)
    peer_stats["cachedCandidates"] = len(_PEER_ROUTE_CACHE)
    peer_stats["inflightProbes"] = len(_PEER_ROUTE_INFLIGHT)
  with _LOCK:
    latency_guideline_stats = dict(_LATENCY_GUIDELINE_STATS)
    pending_rehomes = sum(
      1 for job_id, event in _JOB_REHOME_EVENTS.items()
      if event.is_set() and normalize_text((_JOBS.get(job_id) or {}).get("status")).lower() == "queued"
    )
  return {
    "peerRouteCache": peer_stats,
    "sessionAffinity": {
      "activeEntries": affinity_entries,
      "ttlSeconds": _SESSION_AFFINITY_TTL_SEC,
      "maxEntries": _SESSION_AFFINITY_MAX_ENTRIES
    },
    "latency": housekeeper_latency_metrics(),
    "latencyGuideline": {
      "maxQueueWaitSeconds": max_queue_wait_seconds(),
      "intervalSeconds": latency_guideline_interval_seconds(),
      "pendingRehomes": pending_rehomes,
      **latency_guideline_stats
    },
    "preferredResidences": read_residence_preferences()
  }


def strata_cache_metrics_snapshot() -> Dict[str, Any]:
  with _STRATA_CACHE_METRICS_LOCK:
    return copy.deepcopy(_STRATA_CACHE_METRICS)


def sample_strata_cache_metrics_once(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get("strata") if isinstance(runtime_registry, dict) else None
  if not entry:
    result = {"available": False, "observedAt": utc_now_iso(), "conversationCache": None, "error": "Strata is not configured"}
  else:
    status = parse_runtime_status(entry)
    if normalize_text(status.get("status")).lower() != "running" or status.get("loaded") is not True:
      result = {
        "available": False,
        "observedAt": utc_now_iso(),
        "conversationCache": None,
        "error": normalize_text(status.get("message")) or "Strata model is not loaded"
      }
    else:
      try:
        metrics = request_strata_json("/metrics", timeout_sec=3)
        conversation_cache = metrics.get("conversation_cache", metrics.get("conversationCache"))
        if not isinstance(conversation_cache, dict):
          raise RuntimeError("Strata /metrics did not include conversation_cache")
        result = {
          "available": True,
          "observedAt": utc_now_iso(),
          "conversationCache": conversation_cache,
          "error": ""
        }
      except Exception as err:
        result = {
          "available": False,
          "observedAt": utc_now_iso(),
          "conversationCache": None,
          "error": normalize_text(err) or "Strata conversation cache metrics unavailable"
        }
  with _STRATA_CACHE_METRICS_LOCK:
    _STRATA_CACHE_METRICS.clear()
    _STRATA_CACHE_METRICS.update(result)
  return copy.deepcopy(result)


def strata_cache_metrics_loop(runtime_registry: Dict[str, Dict[str, Any]]) -> None:
  try:
    interval = max(5, min(60, int(os.environ.get("GPU_HOUSEKEEPER_STRATA_METRICS_INTERVAL_SEC", "15"))))
  except (TypeError, ValueError):
    interval = 15
  while True:
    try:
      sample_strata_cache_metrics_once(runtime_registry)
    except Exception as err:
      print(f"[gpu-housekeeper] Strata cache metrics poll failed: {normalize_text(err)}", flush=True)
    time.sleep(interval)


def route_visited_hosts(payload: Dict[str, Any]) -> List[str]:
  routing = payload.get("routing") if isinstance(payload.get("routing"), dict) else {}
  visited = routing.get("visitedHosts")
  if not isinstance(visited, list):
    visited = []
  return [normalize_text(item).lower() for item in visited if normalize_text(item)]


def route_forward_depth(payload: Dict[str, Any]) -> int:
  routing = payload.get("routing") if isinstance(payload.get("routing"), dict) else {}
  try:
    return max(0, int(routing.get("forwardDepth", 0)))
  except (TypeError, ValueError):
    return 0


MAX_ROUTE_FORWARD_DEPTH = 2


def _job_payload(job: Dict[str, Any]) -> Any:
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
  return payload


def _payload_contains_image(value: Any) -> bool:
  if isinstance(value, dict):
    block_type = normalize_text(value.get("type") or value.get("kind")).lower()
    if block_type in {"image", "image_url", "input_image"}:
      return True
    if any(key in value and value.get(key) not in (None, "", [], {}) for key in ("image", "image_url", "images")):
      return True
    return any(_payload_contains_image(value.get(key)) for key in ("messages", "input", "content", "parts"))
  if isinstance(value, list):
    return any(_payload_contains_image(item) for item in value)
  return False


def job_requires_vision(job: Dict[str, Any], runtime_name: str) -> bool:
  if normalize_text(job.get("runtimeName")).lower() != runtime_name:
    return False
  return _payload_contains_image(_job_payload(job))


def strata_job_requires_vision(job: Dict[str, Any]) -> bool:
  return job_requires_vision(job, "strata")


def llama_cpp_job_requires_vision(job: Dict[str, Any]) -> bool:
  return job_requires_vision(job, "llama.cpp")


def glimmer_job_requires_vision(job: Dict[str, Any]) -> bool:
  return job_requires_vision(job, "glimmer")


def llama_cpp_runtime_properties(runtime_entry: Dict[str, Any]) -> Dict[str, Any]:
  """Read llama.cpp's current context and modality capabilities."""
  try:
    response = request_llama_cpp_json("/props", None, timeout_sec=8, runtime_entry=runtime_entry)
  except Exception:
    return {}
  return response if isinstance(response, dict) else {}


def llama_cpp_vision_from_properties(properties: Dict[str, Any]) -> Optional[bool]:
  modalities = properties.get("modalities") if isinstance(properties, dict) else None
  if isinstance(modalities, dict) and isinstance(modalities.get("vision"), bool):
    return modalities["vision"]
  return None


def llama_cpp_context_from_properties(properties: Dict[str, Any]) -> int:
  defaults = properties.get("default_generation_settings") if isinstance(properties, dict) else None
  if not isinstance(defaults, dict):
    return 0
  try:
    return max(0, int(defaults.get("n_ctx") or 0))
  except (TypeError, ValueError, OverflowError):
    return 0


def llama_cpp_vision_available(runtime_entry: Dict[str, Any]) -> Optional[bool]:
  # /props reports whether a multimodal projector is loaded. The router uses it
  # to reject image jobs before the runtime returns a missing-projector error.
  return llama_cpp_vision_from_properties(llama_cpp_runtime_properties(runtime_entry))


def strata_vision_available(status: Dict[str, Any]) -> Optional[bool]:
  vision = status.get("vision")
  if isinstance(vision, dict):
    if isinstance(vision.get("enabled"), bool) and isinstance(vision.get("available"), bool):
      return vision["enabled"] and vision["available"]
    return None
  for key in ("visionAvailable", "images"):
    if isinstance(status.get(key), bool):
      return status[key]
  return None


def estimated_prompt_tokens(job: Dict[str, Any], *, include_completion: bool = True) -> int:
  """Conservative prompt-size estimate for routing capacity checks.

  The Housekeeper has no tokenizer. Agentic requests carry most of their
  size outside message text — tool/function schemas, system prompts and
  tool-call arguments — so counting only ``messages[].content`` badly
  undercounts and sends oversized prompts to small-context hosts that
  reject them after a multi-minute prefill. We therefore measure the
  entire serialized request body. JSON/tool syntax is token-dense, so a
  3.0 characters/token divisor is used. This is not an exact tokenizer.
  Charge image parts a flat allowance instead of tokenizing transport bytes.
  """
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  if not isinstance(payload, dict) or not payload:
    return 0
  image_tokens = 0
  messages = payload.get("messages")
  if isinstance(messages, list):
    measured = list(messages)
    for index, message in enumerate(messages):
      if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        continue
      parts = message["content"]
      text_parts = [part for part in parts if not (
        isinstance(part, dict) and part.get("type") in {"image_url", "input_image"}
      )]
      image_tokens += 768 * (len(parts) - len(text_parts))
      measured[index] = {**message, "content": text_parts}
    payload = {**payload, "messages": measured}
  chars = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
  prompt_tokens = math.ceil(chars / 3.0) + image_tokens
  if not include_completion:
    return prompt_tokens
  try:
    max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
  except (TypeError, ValueError, OverflowError):
    max_tokens = 1024
  return prompt_tokens + max(0, max_tokens)


# The estimator is an approximate chars/3 + max_tokens count, not a real
# tokenizer, and deliberately errs conservative. A small proportional
# grace absorbs boundary noise (a few hundred tokens on a 512K context)
# so an estimate that only overshoots by estimator error does not kill
# the turn; genuinely oversized prompts are still blocked hard.
CONTEXT_ESTIMATOR_GRACE_FRACTION = 0.02
CONTEXT_ESTIMATOR_GRACE_MIN_TOKENS = 512
# A runtime that advertises no context length (capacity 0) must not be
# treated as unlimited for large agentic prompts: a misconfigured small-card
# llama.cpp would otherwise accept a 100k+ token request and fail at decode
# time once its KV cache runs out of VRAM. Small prompts stay eligible so
# short calls are not blocked by missing configuration.
UNKNOWN_CONTEXT_LARGE_PROMPT_TOKENS = 16384


def admission_context(runtime: Dict[str, Any]) -> int:
  # A detached server can outlive a config reload. Neither the running slot
  # nor the configured admission ceiling may be exceeded during that interval.
  limits = []
  for key in ("contextLength", "defaultContextLength"):
    try:
      value = int(runtime.get(key) or 0)
    except (TypeError, ValueError, OverflowError):
      continue
    if value > 0:
      limits.append(value)
  return min(limits, default=0)


def context_capacity_grace(capacity: int) -> int:
  return max(
    CONTEXT_ESTIMATOR_GRACE_MIN_TOKENS,
    int(capacity * CONTEXT_ESTIMATOR_GRACE_FRACTION),
  )


def context_capacity_block(estimate: int, capacity: int) -> Optional[str]:
  if estimate <= 0:
    return None
  if capacity <= 0:
    if estimate > UNKNOWN_CONTEXT_LARGE_PROMPT_TOKENS:
      return (
        f"context length is unknown for an estimated ~{estimate:,}-token "
        f"request; refusing a large prompt on an unverified runtime"
      )
    return None
  if estimate > capacity + context_capacity_grace(capacity):
    return (
      f"context {capacity:,} too small for estimated prompt + output "
      f"(~{estimate:,} tokens)"
    )
  return None


def local_route_state(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]], host_id: str) -> Dict[str, Any]:
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  qwen4_local_model = ""
  # Hosts commonly manage both Strata and llama.cpp. A disabled Strata alias
  # should not mask an otherwise eligible llama.cpp model in the Qwen4 pool.
  if is_logical_qwen4_pool_job(job) and runtime_name == "strata":
    strata_entry = runtime_registry.get("strata") or {}
    strata_aliases = normalize_model_aliases(strata_entry.get("modelAliases"))
    strata_aliases.update(normalize_model_aliases(os.environ.get("GPU_HOUSEKEEPER_STRATA_MODEL_ALIASES", "{}")))
    strata_target = normalize_text(strata_aliases.get("qwen4"))
    if strata_target and strata_model_is_disabled(strata_target):
      advertised = qwen4_pool_llama_cpp_model(runtime_registry)
      if advertised:
        job = qwen4_pool_job_for_llama_cpp(job, advertised)
        runtime_name = normalize_text(job.get("runtimeName")).lower()
        qwen4_local_model = advertised
  if is_logical_qwen4_pool_job(job):
    advertised = qwen4_pool_llama_cpp_model(runtime_registry)
    if advertised and runtime_name not in runtime_registry:
      # The Qwen4 pool is runtime-independent: a host that does not manage the
      # job's runtime can still serve the pool through its llama.cpp model, so
      # judge the local candidate against that runtime instead.
      job = qwen4_pool_job_for_llama_cpp(job, advertised)
      runtime_name = normalize_text(job.get("runtimeName")).lower()
      qwen4_local_model = advertised
  if (
    runtime_name == "strata"
    and normalize_text(host_strata_model_target(job)).lower() == normalize_text(host_id).lower()
    and runtime_name not in runtime_registry
  ):
    advertised = qwen4_pool_llama_cpp_model(runtime_registry)
    if advertised:
      # A host pin may target a host whose exact Qwen4 variant is served by
      # llama.cpp rather than Strata.
      job = qwen4_pool_job_for_llama_cpp(job, advertised)
      runtime_name = normalize_text(job.get("runtimeName")).lower()
      qwen4_local_model = advertised
  if runtime_name == "glimmer" and runtime_name not in runtime_registry:
    # Glimmer is runtime-independent: a host without a dedicated Glimmer
    # runtime can still serve the job through its llama.cpp Glimmer model.
    advertised = glimmer_llama_cpp_model(runtime_registry)
    if advertised:
      job = glimmer_pool_job_for_llama_cpp(job, advertised)
      runtime_name = normalize_text(job.get("runtimeName")).lower()
  if runtime_name not in runtime_registry:
    return {
      "hostId": host_id,
      "available": False,
      "immediate": False,
      "reason": f"runtime not managed: {runtime_name}"
    }
  runtime_entry = runtime_registry[runtime_name]
  if runtime_name in {"glimmer", "llama.cpp", "strata", "qwen4_fast"}:
    capacity = max(0, int(runtime_entry.get("defaultContextLength") or 0)) if isinstance(runtime_entry, dict) else 0
    if runtime_name in {"llama.cpp", "glimmer"}:
      # The container's launched -c value is authoritative, including while
      # the server is stopped or loading and /props is unavailable.
      capacity = llama_cpp_context_capacity(runtime_entry) or capacity
    block = context_capacity_block(estimated_prompt_tokens(job), capacity)
    if block:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": block
      }
  if runtime_name == "llama.cpp" and llama_cpp_job_requires_vision(job):
    # Image jobs may only run on a host whose llama.cpp actually loaded a vision
    # projector (/props reports modalities.vision). Decline here so the router
    # sends the job somewhere that can see, rather than 500ing at execution.
    vision_available = llama_cpp_vision_available(runtime_entry)
    if vision_available is not True:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": "llama.cpp runtime does not advertise image support",
        "visionAvailable": vision_available
      }
  if runtime_name == "glimmer" and glimmer_job_requires_vision(job):
    # The dedicated glimmer runtime is also a llama.cpp OpenAI server; a
    # text-only build (e.g. Betelgeuse) has no projector and rejects image
    # jobs with a 400. Decline here so the router sends the job somewhere
    # that can see. Jobs already rewritten to llama.cpp above are handled
    # by the llama.cpp check.
    vision_available = llama_cpp_vision_available(runtime_entry)
    if vision_available is not True:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": "glimmer runtime does not advertise image support",
        "visionAvailable": vision_available
      }
  if normalize_text(runtime_entry.get("runtimeMode")).lower() == "rust-vliw-http":
    runtime_status = parse_runtime_status(runtime_entry)
    if runtime_status.get("status") == "unknown" or runtime_status.get("gpuObserved") is not True:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": normalize_text(runtime_status.get("message")) or "Rust VLIW runtime has no verified GPU allocation"
      }
  for reserved_name, reserved_entry in runtime_registry.items():
    if reserved_name == runtime_name or not reserved_entry.get("exclusiveHostGpu"):
      continue
    try:
      reservation_status = parse_runtime_status(reserved_entry)
    except Exception as err:
      reservation_status = {"status": "unknown", "message": normalize_text(err)}
    if normalize_text(reservation_status.get("status")).lower() != "stopped":
      state = normalize_text(reservation_status.get("status")).lower() or "unknown"
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": (
          f"GPU reserved by {reserved_name} runtime ({state}); "
          "other local runtimes are not eligible"
        )
      }
  if normalize_text(runtime_entry.get("runtimeMode")).lower() == "native-comfyui":
    try:
      status = parse_runtime_status(runtime_entry)
    except Exception as err:
      status = {"status": "unknown", "message": normalize_text(err)}
    can_start = bool(normalize_text(runtime_entry.get("runtimeCommand")) and runtime_entry.get("beginAction"))
    if status.get("status") == "running" and status.get("gpuObserved") is not True:
      can_start = False
    if status.get("status") not in {"running", "stopped"} or (status.get("status") == "stopped" and not can_start):
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": normalize_text(status.get("message")) or "native ComfyUI has no verified Apple Metal/MPS device"
      }
  # Default container runtimes (no special runtimeMode) are only routable
  # when their container actually exists: a host whose registry lists
  # comfyui but has no comfyui container must forward to a peer instead of
  # queueing locally and failing at execution. parse_runtime_status
  # reports "unknown" only when docker inspect fails (container absent);
  # a stopped-but-existing container still reports "stopped".
  if normalize_text(runtime_entry.get("containerName")) and not normalize_text(runtime_entry.get("runtimeMode")).lower():
    try:
      status = parse_runtime_status(runtime_entry)
    except Exception as err:
      status = {"status": "unknown", "message": normalize_text(err)}
    if normalize_text(status.get("status")).lower() == "unknown":
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": normalize_text(status.get("message")) or f"{runtime_name} container does not exist on this host"
      }
  if runtime_name == "comfyui":
    missing_models = comfyui_missing_models(job)
    if missing_models:
      names = ", ".join(
        f"{item['value']} ({item['classType']}.{item['input']})" for item in missing_models[:3]
      )
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": f"local ComfyUI is missing required models: {names}"
      }
  if normalize_text(runtime_entry.get("actionDriver")).lower() == "kubernetes":
    try:
      status = parse_runtime_status(runtime_entry)
    except Exception as err:
      status = {"status": "unknown", "message": normalize_text(err)}
    if status.get("status") != "running" or status.get("gpuObserved") is not True:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "reason": status.get("message") or "Kubernetes runtime is not ready with its GPU allocation"
      }
  telemetry = parse_nvidia_smi()
  route_estimates = routing_estimate_snapshot()
  devices = telemetry.get("devices") if isinstance(telemetry, dict) else []
  if not isinstance(devices, list):
    devices = []
  ollama_model = ollama_model_for_job(job) if runtime_name == "ollama" else ""
  model_name = ollama_model
  resolved_model = qwen4_local_model
  strata_status: Dict[str, Any] = {}
  if not model_name:
    job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
    payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
    model_name = normalize_text(payload.get("model")) or normalize_text(job.get("profileName"))
  if runtime_name == "llama.cpp":
    disabled_model = next((
      model for model in (
        normalize_text(job.get("resolvedModel")), model_name, openai_model_id(runtime_registry)
      ) if model and llama_cpp_model_is_disabled(model)
    ), "")
    if disabled_model:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "modelName": model_name or disabled_model,
        "resolvedModel": disabled_model,
        "reason": f"llama.cpp model disabled on this host: {disabled_model}"
      }
  if runtime_name == "strata":
    try:
      strata_status = parse_runtime_status(runtime_entry)
    except Exception as err:
      strata_status = {"status": "unknown", "message": normalize_text(err)}
    vision_available = strata_vision_available(strata_status)
    if strata_job_requires_vision(job) and vision_available is not True:
      return {"hostId": host_id, "available": False, "immediate": False,
              "deviceId": explicit_execution_device_id(job), "modelName": model_name,
              "reason": "Strata runtime does not advertise image support",
              "visionAvailable": vision_available}
    resolved_model, model_error = resolve_strata_model(
      normalize_text(job.get("profileName")), normalize_text(payload.get("model")),
      runtime_entry, strata_status
    )
    if model_error:
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "modelName": model_name,
        "reason": model_error
      }
    if strata_model_is_disabled(resolved_model):
      fallback_model = (
        qwen4_pool_llama_cpp_model(runtime_registry)
        if is_logical_qwen4_pool_job(job)
        else ""
      )
      if fallback_model:
        return local_route_state(
          qwen4_pool_job_for_llama_cpp(job, fallback_model), runtime_registry, host_id
        )
      return {
        "hostId": host_id,
        "available": False,
        "immediate": False,
        "deviceId": explicit_execution_device_id(job),
        "modelName": model_name,
        "resolvedModel": resolved_model,
        "reason": f"Strata model disabled on this host: {resolved_model}"
      }
  running_models = ollama_running_model_status() if runtime_name == "ollama" else {"available": True, "models": []}
  if runtime_name == "ollama" and running_models.get("available"):
    sync_ollama_profiles(running_models.get("models", []))
  target_residency = ollama_model_residency(ollama_model, running_models.get("models", [])) if ollama_model else None
  model_cpu_resident = bool(target_residency and target_residency.get("loaded") and not target_residency.get("gpuResident"))
  model_catalog = ollama_model_catalog() if ollama_model else {}
  model_missing = bool(
    ollama_model
    and model_catalog.get("available")
    and not ollama_model_entry(ollama_model, model_catalog)
  )
  candidates = []
  for device_id in device_candidates_for_job(job, devices):
    candidate_job = {**job, "deviceId": device_id}
    if resolved_model:
      candidate_job["resolvedModel"] = resolved_model
    try:
      capacity = capacity_plan_for_job(candidate_job, runtime_registry)
    except RuntimeError as err:
      candidates.append({
        "hostId": host_id,
        "deviceId": device_id,
        "available": False,
        "immediate": False,
        "reason": normalize_text(err) or "local capacity check failed"
      })
      continue
    # Submission remains durable even when telemetry is temporarily unavailable;
    # final execution admission still fails closed in ensure_capacity_for_job.
    waitable_capacity = capacity.get("decision") == "insufficient" and bool(job.get("dischargeAllowed", True))
    feasible = (
      capacity.get("decision") in {"not-requested", "fits", "reclaim-available", "telemetry-unavailable"}
      or waitable_capacity
    ) and not model_missing and not model_cpu_resident
    with _LOCK:
      profile = _PROFILES.get(resolved_model or normalize_text(job.get("profileName")), {})
      warm = bool(profile.get("loaded", False))
    if runtime_name == "strata":
      projected = project_strata_profile_residency(
        profile_list(), [strata_status], route_estimates["loadingObservations"]
      )
      warm = any(
        normalize_text(item.get("profileName")) == (resolved_model or normalize_text(job.get("profileName")))
        and item.get("loaded") is True
        for item in projected
      )
    load_estimate = model_loading_estimate(runtime_name, resolved_model or model_name, route_estimates["loadingEstimates"])
    call_identity = job_call_identity(job)
    call_estimate = model_call_estimate(
      call_identity["runtimeName"], call_identity["modelName"], call_identity["jobKind"],
      route_estimates["callEstimates"]
    )
    throughput_prior = route_throughput_prior()
    measured_tps = (
      call_estimate.get("averageTokensPerSecond")
      if call_estimate and int(call_estimate.get("throughputSampleCount") or 0) >= MIN_ROUTE_THROUGHPUT_SAMPLES
      else None
    )
    benchmark_tps = (
      throughput_prior["tokensPerSecond"]
      if throughput_prior["modelName"] == (resolved_model or model_name)
      else None
    )
    busy = local_execution_slot_busy(candidate_job, runtime_registry)
    score = 0
    if warm:
      score += 100
    if capacity.get("decision") == "fits":
      score += 20
    elif capacity.get("decision") == "reclaim-available":
      score -= 60
    if not busy:
      score += 10
    candidates.append({
      "hostId": host_id,
      "runtimeName": runtime_name,
      "deviceId": device_id,
      "available": feasible,
      "immediate": feasible and not busy and not waitable_capacity,
      "deferable": waitable_capacity,
      "busy": busy,
      "queueDepth": queue_depth(),
      "warm": warm,
      "modelName": model_name,
      **({"resolvedModel": resolved_model} if resolved_model else {}),
      "estimatedLoadSeconds": 0 if warm else (load_estimate.get("medianLoadSeconds") if load_estimate else None),
      "loadEstimateSamples": load_estimate.get("sampleCount", 0) if load_estimate else 0,
      "estimatedCallSeconds": call_estimate.get("averageExecutionSeconds") if call_estimate else None,
      "callEstimateSamples": call_estimate.get("sampleCount", 0) if call_estimate else 0,
      "measuredTokensPerSecond": measured_tps,
      "measuredPromptTokensPerSecond": (
        call_estimate.get("averagePromptTokensPerSecond")
        if call_estimate and int(call_estimate.get("promptThroughputSampleCount") or 0) >= MIN_ROUTE_THROUGHPUT_SAMPLES
        else None
      ),
      "throughputSampleCount": call_estimate.get("throughputSampleCount", 0) if call_estimate else 0,
      "benchmarkTokensPerSecond": benchmark_tps,
      "routePriority": route_priority(),
      "score": score,
      "capacity": capacity,
      "reason": (
        f"Ollama model is not installed: {model_name}"
        if model_missing
        else (
          target_residency.get("reason", "Ollama model is not GPU resident")
          if model_cpu_resident
          else (
            "queued until GPU capacity is available"
            if waitable_capacity
            else ("local execution slot occupied" if busy else capacity.get("reason", "local candidate"))
          )
        )
      )
    })
  available = [item for item in candidates if item.get("available")]
  if not available:
    reason = next((item.get("reason") for item in candidates if item.get("reason")), "no executable local GPU device")
    return {
      "hostId": host_id,
      "available": False,
      "immediate": False,
      "deviceId": explicit_execution_device_id(job),
      "candidates": candidates,
      "reason": reason
    }
  return max(available, key=lambda item: (
    bool(item.get("immediate")), int(item.get("routePriority") or 0),
    int(item.get("score") or 0), item.get("deviceId") == "gpu0"
  ))


def peer_request_json(base_url: str, pathname: str, payload: Optional[Dict[str, Any]] = None, timeout_ms: int = 1500) -> Dict[str, Any]:
  url = f"{normalize_text(base_url).rstrip('/')}/{pathname.lstrip('/')}"
  data = None if payload is None else json.dumps(payload).encode("utf-8")
  request = Request(url, data=data, headers={"Content-Type": "application/json"})
  if pathname.startswith("/job/") or pathname in {"/cancel", "/prioritize"}:
    request.add_header("X-Pyash-Job-Hops", str(getattr(_JOB_CONTEXT, "peer_hops", 0) + 1))
  if payload is None:
    request.get_method = lambda: "GET"
  try:
    with urlopen(request, timeout=max(0.1, timeout_ms / 1000.0)) as response:
      raw = response.read().decode("utf-8")
  except HTTPError as err:
    detail = ""
    try:
      detail = err.read().decode("utf-8")
    except Exception:
      detail = str(err)
    raise PeerRequestError(
      f"peer request failed {err.code}: {detail}",
      status_code=err.code,
      retryable=err.code in {502, 503, 504}
    )
  except URLError as err:
    raise PeerRequestError(f"peer request failed: {err.reason}", retryable=True)
  except (TimeoutError, socket.timeout) as err:
    raise PeerRequestError(f"peer request timed out: {normalize_text(err)}", retryable=True)
  except OSError as err:
    raise PeerRequestError(f"peer transport failed: {normalize_text(err)}", retryable=True)
  try:
    parsed = json.loads(raw or "{}")
  except Exception as err:
    raise RuntimeError(f"peer returned invalid JSON: {err}")
  if not isinstance(parsed, dict):
    raise RuntimeError("peer returned a non-map response")
  return parsed


def peer_submit_request_json(
  base_url: str,
  payload: Dict[str, Any],
  timeout_ms: int,
  *,
  retry_seconds: Optional[int] = None
) -> Dict[str, Any]:
  """Retry the same idempotent forwarded submission while a peer restarts.

  A peer /submit legitimately takes seconds when it probes other hosts, so
  the per-attempt timeout is generous. When transport retries exhaust on a
  timeout (no HTTP response, so acceptance is ambiguous), confirm by
  handleId before raising: a peer that accepted but lost the response must
  not be re-forwarded elsewhere as a duplicate.
  """
  retry_window = peer_submit_retry_seconds() if retry_seconds is None else max(1, min(3600, int(retry_seconds)))
  deadline = time.monotonic() + retry_window
  delay_seconds = 0.5
  while True:
    try:
      return peer_request_json(base_url, "/submit", payload, timeout_ms=timeout_ms)
    except PeerRequestError as err:
      remaining = deadline - time.monotonic()
      if err.retryable and remaining > 0:
        time.sleep(min(delay_seconds, remaining))
        delay_seconds = min(5.0, delay_seconds * 2)
        continue
      if err.status_code is None:
        confirmed = peer_confirm_submission(base_url, payload)
        if confirmed is not None:
          return confirmed
      raise


def peer_confirm_submission(base_url: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
  """Return the peer's accepted record for this handleId, or None if absent.

  Probes /job-by-handle a few times so a peer still processing the submit
  is given a chance to register it before the caller falls back elsewhere.
  """
  handle_id = normalize_text(payload.get("handleId"))
  if not handle_id:
    return None
  for attempt in range(3):
    try:
      result = peer_request_json(base_url, f"/job-by-handle/{quote(handle_id)}", timeout_ms=2000)
      if isinstance(result, dict) and normalize_text(result.get("remoteJobId")):
        return {**result, "accepted": True}
    except Exception:
      pass
    if attempt < 2:
      time.sleep(0.5)
  return None


def job_by_handle(handle_id: str) -> Optional[Dict[str, Any]]:
  """Accepted-submission record for a handleId, or None when never seen."""
  with _LOCK:
    job = next(
      (item for item in _JOBS.values() if normalize_text(item.get("handleId")) == handle_id),
      None
    )
  if not job:
    return None
  return {
    "remoteJobId": job.get("remoteJobId"),
    "accepted": True,
    "replayed": True,
    "forwarded": bool(job.get("forwarded", False)),
    "executionHostId": normalize_text(job.get("executionHostId")),
    "route": job.get("route") or {},
    "source": job.get("source") or {"hostId": "unknown"},
  }


def peer_submit_pyac_request(
  base_url: str,
  upload_stream: bytes,
  options: Dict[str, Any],
  timeout_ms: int,
  *,
  retry_seconds: Optional[int] = None
) -> Dict[str, Any]:
  """Forward the authenticated binary envelope unchanged to another Housekeeper."""
  url = f"{normalize_text(base_url).rstrip('/')}/submit-pyac"
  headers = {"Content-Type": "application/vnd.pyac-vliw-upload"}
  for key, header in (
    ("deviceId", "X-Pyash-Device-Id"),
    ("targetHostId", "X-Pyash-Target-Host-Id"),
    ("workerId", "X-Pyash-Worker-Id"),
  ):
    value = normalize_text(options.get(key))
    if value:
      headers[header] = value
  headers["X-Pyash-Discharge-Allowed"] = "false" if options.get("dischargeAllowed") is False else "true"
  routing = options.get("routing")
  if isinstance(routing, dict):
    headers["X-Pyash-Routing"] = json.dumps(routing, separators=(",", ":"))
  retry_window = peer_submit_retry_seconds() if retry_seconds is None else max(1, min(3600, int(retry_seconds)))
  deadline = time.monotonic() + retry_window
  delay_seconds = 0.5
  while True:
    request = Request(url, data=upload_stream, headers=headers, method="POST")
    try:
      with urlopen(request, timeout=max(0.1, timeout_ms / 1000.0)) as response:
        result = json.loads(response.read().decode("utf-8") or "{}")
      if not isinstance(result, dict):
        raise RuntimeError("peer returned a non-map PyAC submission response")
      return result
    except HTTPError as err:
      detail = normalize_text(err.read().decode("utf-8", errors="replace"))
      retryable = err.code in {502, 503, 504}
      remaining = deadline - time.monotonic()
      if not retryable or remaining <= 0:
        raise PeerRequestError(
          f"peer PyAC submission failed {err.code}: {detail}",
          status_code=err.code,
          retryable=retryable
        ) from err
    except (URLError, TimeoutError, socket.timeout, OSError) as err:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        raise PeerRequestError(f"peer PyAC submission failed: {normalize_text(err)}", retryable=True) from err
    time.sleep(min(delay_seconds, max(0, remaining)))
    delay_seconds = min(5.0, delay_seconds * 2)


def peer_snapshot_queue_depth(snapshot: Dict[str, Any]) -> int:
  """Use peer job counts when an older snapshot underreports queue depth."""
  try:
    reported_depth = max(0, int(snapshot.get("queueDepth") or 0))
  except (TypeError, ValueError):
    reported_depth = 0

  def count(primary: str, fallback: str) -> int:
    value = snapshot.get(primary)
    if value is None:
      value = snapshot.get(fallback)
    try:
      return max(0, int(value or 0))
    except (TypeError, ValueError):
      return 0

  queued = count("localQueuedCount", "queuedCount")
  running = count("localRunningCount", "runningCount")
  return max(reported_depth, queued + running)


def record_peer_qwen4_model(peer_host_id: str, model: Any) -> None:
  host = normalize_text(peer_host_id).lower()
  name = normalize_text(model)
  if not host or not name:
    return
  with _PEER_QWEN4_MODELS_LOCK:
    _PEER_QWEN4_MODELS[host] = name


def peer_qwen4_models() -> Dict[str, str]:
  with _PEER_QWEN4_MODELS_LOCK:
    return dict(_PEER_QWEN4_MODELS)


def peer_route_candidate(
  peer_host_id: str,
  peer_url: str,
  job: Dict[str, Any],
  *,
  snapshot_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
  snapshot = snapshot_data if isinstance(snapshot_data, dict) else peer_request_json(peer_url, "/snapshot", timeout_ms=peer_timeout_ms())
  learn_peers_from_snapshot(peer_host_id, snapshot)
  peer_queue_depth = peer_snapshot_queue_depth(snapshot)
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  candidate_job = job
  runtimes = snapshot.get("runtimes") if isinstance(snapshot.get("runtimes"), list) else []
  observed = next((item for item in runtimes if normalize_text(item.get("runtimeName")).lower() == "strata"), None)
  if isinstance(observed, dict):
    record_peer_qwen4_model(peer_host_id, observed.get("model"))
  runtime = next((item for item in runtimes if normalize_text(item.get("runtimeName")).lower() == runtime_name), None)
  host_pin_target = normalize_text(host_strata_model_target(job)).lower()
  if not isinstance(runtime, dict) and (
    is_logical_qwen4_pool_job(job) or host_pin_target == normalize_text(peer_host_id).lower()
  ):
    # The Qwen4 pool is runtime-independent: a peer that does not advertise the
    # job's runtime can still serve the pool through its llama.cpp model. A host
    # pin uses this fallback only on its explicitly selected host.
    advertised = qwen4_pool_llama_cpp_model(
      runtimes, snapshot.get("llamaCppDisabledModels", [])
    )
    if advertised:
      candidate_job = qwen4_pool_job_for_llama_cpp(job, advertised)
      candidate_job["resolvedModel"] = advertised
      runtime_name = normalize_text(candidate_job.get("runtimeName")).lower()
      runtime = next((item for item in runtimes if normalize_text(item.get("runtimeName")).lower() == runtime_name), None)
  if not isinstance(runtime, dict) and runtime_name == "glimmer":
    # Glimmer is runtime-independent: a peer without a dedicated Glimmer
    # runtime can still serve the job through its llama.cpp Glimmer model.
    advertised = glimmer_llama_cpp_model(
      runtimes, snapshot.get("llamaCppDisabledModels", [])
    )
    if advertised:
      candidate_job = glimmer_pool_job_for_llama_cpp(job, advertised)
      candidate_job["resolvedModel"] = advertised
      runtime_name = normalize_text(candidate_job.get("runtimeName")).lower()
      runtime = next((item for item in runtimes if normalize_text(item.get("runtimeName")).lower() == runtime_name), None)
  if runtime_name == "llama.cpp" and llama_cpp_job_is_glimmer(job):
    # Reverse of the Glimmer fallback: a peer whose llama.cpp cannot serve
    # the Glimmer model (e.g. stopped, configured for Qwen4) can still
    # serve the job through its dedicated Glimmer runtime. The advertised
    # llama.cpp entry may exist yet be unusable, so this must not wait for
    # the runtime to be absent.
    if not glimmer_llama_cpp_model(runtimes, snapshot.get("llamaCppDisabledModels", [])):
      glimmer_runtime = next(
        (item for item in runtimes if normalize_text(item.get("runtimeName")).lower() == "glimmer"),
        None,
      )
      if isinstance(glimmer_runtime, dict):
        advertised = (
          normalize_text(glimmer_runtime.get("model"))
          or normalize_text(glimmer_runtime.get("openaiModelId"))
        )
        if advertised:
          candidate_job = glimmer_job_for_glimmer_runtime(job, advertised)
          candidate_job["resolvedModel"] = advertised
          runtime_name = "glimmer"
          runtime = glimmer_runtime
  if not isinstance(runtime, dict):
    return {"hostId": peer_host_id, "url": peer_url, "available": False, "reason": f"runtime not advertised: {runtime_name}"}
  # Exclusive-GPU reservations are judged against the resolved runtime, not
  # the requested one: a Glimmer job served through the peer's llama.cpp
  # runtime is eligible for that runtime's exclusive reservation.
  reservations = snapshot.get("gpuReservations") if isinstance(snapshot.get("gpuReservations"), list) else []
  for reservation in reservations:
    if not isinstance(reservation, dict):
      continue
    reserved_runtime = normalize_text(reservation.get("runtimeName")).lower()
    reservation_status = normalize_text(reservation.get("status")).lower()
    if (
      reservation.get("exclusiveHostGpu") is True
      and reserved_runtime
      and reserved_runtime != runtime_name
      and reservation_status != "stopped"
    ):
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": (
          f"peer GPU reserved by {reserved_runtime} runtime ({reservation_status or 'unknown'}); "
          "other peer runtimes are not eligible"
        )
      }
  if runtime_name in {"glimmer", "llama.cpp", "strata", "qwen4_fast"}:
    peer_capacity = admission_context(runtime)
    block = context_capacity_block(estimated_prompt_tokens(job), peer_capacity)
    if block:
      return {"hostId": peer_host_id, "url": peer_url, "available": False, "reason": block}
  if runtime_name == "llama.cpp":
    job_spec = candidate_job.get("jobSpec") if isinstance(candidate_job.get("jobSpec"), dict) else {}
    payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
    model_id = normalize_text(
      candidate_job.get("resolvedModel") or payload.get("model") or candidate_job.get("profileName")
      or runtime.get("model") or runtime.get("openaiModelId")
    )
    if llama_cpp_model_is_disabled(model_id, snapshot.get("llamaCppDisabledModels", [])):
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": f"peer llama.cpp model {model_id} is disabled"
      }
    # Judge the rewritten candidate job: a glimmer job served through this
    # peer's llama.cpp Glimmer model is a llama.cpp job by execution time,
    # and checking the original glimmer envelope would never fire.
    if llama_cpp_job_requires_vision(candidate_job) and runtime.get("visionAvailable") is not True:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": "peer llama.cpp runtime does not advertise image support"
      }
  if runtime_name == "glimmer" and glimmer_job_requires_vision(candidate_job) \
      and runtime.get("visionAvailable") is not True:
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "reason": "peer glimmer runtime does not advertise image support"
    }
  if runtime_name == "strata":
    if strata_job_requires_vision(job) and runtime.get("visionAvailable") is not True:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": "peer Strata runtime does not advertise image support"
      }
    requested_alias = normalize_text(job.get("modelAlias") or job.get("modelRoutingName")).lower()
    if requested_alias:
      capabilities = snapshot.get("capabilities") if isinstance(snapshot.get("capabilities"), dict) else {}
      peer_aliases = normalize_model_aliases(runtime.get("modelAliases"))
      expected_model = peer_aliases.get(requested_alias)
      if capabilities.get("strataModelAliases") != 1 or not expected_model:
        return {
          "hostId": peer_host_id,
          "url": peer_url,
          "available": False,
          "reason": f"peer does not advertise the Strata model alias {requested_alias}"
        }
      peer_disabled_models = snapshot.get("strataDisabledModels")
      peer_disabled = {
        normalize_text(item).lower()
        for item in (peer_disabled_models if isinstance(peer_disabled_models, list) else [])
        if normalize_text(item)
      }
      if normalize_text(expected_model).lower() in peer_disabled:
        fallback_model = (
          qwen4_pool_llama_cpp_model(runtimes, snapshot.get("llamaCppDisabledModels", []))
          if requested_alias == QWEN4_POOL_ALIAS and is_logical_qwen4_pool_job(job)
          else ""
        )
        if fallback_model:
          candidate_job = qwen4_pool_job_for_llama_cpp(job, fallback_model)
          candidate_job["resolvedModel"] = fallback_model
          runtime_name = QWEN4_POOL_RUNTIME
          runtime = next(
            (item for item in runtimes if normalize_text(item.get("runtimeName")).lower() == runtime_name),
            None
          )
        else:
          return {
            "hostId": peer_host_id,
            "url": peer_url,
            "available": False,
            "reason": f"peer Strata model {normalize_text(expected_model)} is disabled"
          }
      if runtime_name == "strata" and requested_alias == "qwen4" and is_logical_qwen4_pool_job(job):
        # Resolve the logical pool name to this peer's configured exact model;
        # quantizations may intentionally differ between Qwen4 hosts. All other
        # Strata requests retain exact-model routing.
        candidate_job = job_with_resolved_model(job, expected_model)
      elif runtime_name == "strata" and job.get("modelRoutingName") and normalize_text(job.get("profileName")) != expected_model:
        return {
          "hostId": peer_host_id,
          "url": peer_url,
          "available": False,
          "reason": f"peer maps Strata model alias {requested_alias} to a different exact model"
        }
    if runtime_name == "strata" and job.get("llmPoolAlias") == "llm":
      peer_disabled_models = snapshot.get("strataDisabledModels")
      peer_disabled = {
        normalize_text(item).lower()
        for item in (peer_disabled_models if isinstance(peer_disabled_models, list) else [])
        if normalize_text(item)
      }
      job_spec = candidate_job.get("jobSpec") if isinstance(candidate_job.get("jobSpec"), dict) else {}
      provider_payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
      exact_model = normalize_text(
        candidate_job.get("resolvedModel") or provider_payload.get("model") or candidate_job.get("profileName")
      )
      if exact_model.lower() in peer_disabled:
        return {
          "hostId": peer_host_id,
          "url": peer_url,
          "available": False,
          "reason": f"peer Strata model {exact_model} is disabled"
        }
  runtime_status = normalize_text(runtime.get("status")).lower()
  if runtime_status == "unknown":
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "reason": f"peer runtime is unavailable: {runtime_name}"
    }
  vliw_runtime_mode = normalize_text(runtime.get("runtimeMode")).lower() == "rust-vliw-http"
  if runtime_name == "vliw":
    capabilities = snapshot.get("capabilities") if isinstance(snapshot.get("capabilities"), dict) else {}
    if not vliw_runtime_mode or capabilities.get("pyacVliwRuntimeProtocol") != 1:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": "peer does not advertise the Rust VLIW runtime protocol v1"
      }
    if runtime.get("gpuObserved") is not True:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": normalize_text(runtime.get("message")) or "peer Rust VLIW runtime has no verified GPU allocation"
      }
  if (
    runtime_name == "ollama"
    and normalize_text(runtime.get("runtimeMode")).lower() == "kubernetes-ollama"
    and runtime.get("gpuObserved") is not True
  ):
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "reason": normalize_text(runtime.get("message")) or "peer Kubernetes Ollama pod has no verified GPU allocation"
    }
  native_comfyui_mode = runtime_name == "comfyui" and normalize_text(runtime.get("runtimeMode")).lower() == "native-comfyui"
  if native_comfyui_mode and runtime_status == "running" and runtime.get("gpuObserved") is not True:
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "reason": normalize_text(runtime.get("message")) or "peer native ComfyUI has no verified Apple Metal/MPS device"
    }
  cold_startable_qwen4 = (
    is_logical_qwen4_pool_job(job)
    and runtime_name == QWEN4_POOL_RUNTIME
    and normalize_text(runtime.get("runtimeMode")).lower() == "llama.cpp-openai"
    and bool(runtime_qwen4_pool_model(runtime))
  )
  cold_startable_chat = (
    runtime_name in LLM_POOL_RUNTIME_JOB_KINDS
    and runtime.get("canStart") is True
  )
  # A managed chat runtime may have been stopped by idle reaping; its Housekeeper
  # can start the registered runtime when the admitted job begins execution.
  stopped_runtime_can_start = (
    (runtime_name == "vliw" and vliw_runtime_mode)
    or (native_comfyui_mode and runtime_status == "stopped")
    or cold_startable_qwen4
    or cold_startable_chat
  )
  if runtime_is_stopped(runtime) and not stopped_runtime_can_start:
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "reason": f"peer runtime is stopped: {runtime_name}"
    }
  if runtime_name == "comfyui":
    required_models = comfyui_required_model_requests(candidate_job)
    if required_models:
      peer_capabilities = snapshot.get("capabilities") if isinstance(snapshot.get("capabilities"), dict) else {}
      peer_comfyui_catalog = snapshot.get("comfyuiModelCatalog") if isinstance(snapshot.get("comfyuiModelCatalog"), dict) else {}
      if peer_capabilities.get("comfyuiModelCatalog") != 1 or peer_comfyui_catalog.get("available") is not True:
        return {
          "hostId": peer_host_id,
          "url": peer_url,
          "available": False,
          "reason": "peer does not advertise a ComfyUI model catalog"
        }
      missing_models = comfyui_missing_models(candidate_job, peer_comfyui_catalog)
      if missing_models:
        names = ", ".join(
          f"{item['value']} ({item['classType']}.{item['input']})" for item in missing_models[:3]
        )
        return {
          "hostId": peer_host_id,
          "url": peer_url,
          "available": False,
          "reason": f"peer ComfyUI is missing required models: {names}"
        }
  job_spec = candidate_job.get("jobSpec") if isinstance(candidate_job.get("jobSpec"), dict) else {}
  job_kind = normalize_text(job_spec.get("kind")).lower()
  if job_kind == "ollama-ensure-model":
    capabilities = snapshot.get("capabilities") if isinstance(snapshot.get("capabilities"), dict) else {}
    if capabilities.get("ollamaModelProvisioning") is not True:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": "peer does not advertise Ollama model provisioning"
      }
  model_name = ollama_model_for_job(job) if runtime_name == "ollama" else ""
  if model_name:
    capabilities = snapshot.get("capabilities") if isinstance(snapshot.get("capabilities"), dict) else {}
    if capabilities.get("ollamaGpuResidencyGuard") is not True:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": "peer does not advertise the Ollama GPU residency guard"
      }
    residency_report = snapshot.get("ollamaRunningModels")
    if not isinstance(residency_report, dict) or residency_report.get("available") is not True:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": "peer Ollama GPU residency telemetry is unavailable"
      }
    target_residency = ollama_model_residency(model_name, residency_report.get("models", []))
    if target_residency and target_residency.get("loaded") and not target_residency.get("gpuResident"):
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "reason": target_residency.get("reason") or f"peer Ollama model is not GPU resident: {model_name}"
      }
  catalog = snapshot.get("ollamaModelCatalog") if isinstance(snapshot.get("ollamaModelCatalog"), dict) else {}
  if model_name and catalog.get("available") and not ollama_model_entry(model_name, catalog):
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "available": False,
      "reason": f"Ollama model is not installed: {model_name}"
    }
  profiles = snapshot.get("profiles") if isinstance(snapshot.get("profiles"), list) else []
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
  requested_profile = normalize_text(candidate_job.get("profileName"))
  model_name = normalize_text(payload.get("model")) or requested_profile
  resolved_model = normalize_text(candidate_job.get("resolvedModel"))
  if runtime_name == "strata":
    resolved_model, model_error = resolve_strata_model(
      requested_profile, normalize_text(payload.get("model")),
      {"modelAliases": runtime.get("modelAliases")}, runtime
    )
    if model_error:
      return {
        "hostId": peer_host_id,
        "url": peer_url,
        "available": False,
        "modelName": model_name,
        "reason": model_error
      }
  target_profile = resolved_model or requested_profile
  warm = any(normalize_text(item.get("profileName")) == target_profile and item.get("loaded") is True for item in profiles)
  peer_estimates = snapshot.get("modelLoadEstimates") if isinstance(snapshot.get("modelLoadEstimates"), list) else []
  load_estimate = model_loading_estimate(runtime_name, resolved_model or model_name, peer_estimates)
  peer_call_estimates = snapshot.get("modelCallEstimates") if isinstance(snapshot.get("modelCallEstimates"), list) else []
  call_identity = job_call_identity(job)
  call_estimate = model_call_estimate(
    call_identity["runtimeName"], call_identity["modelName"], call_identity["jobKind"], peer_call_estimates
  )
  measured_tps = (
    call_estimate.get("averageTokensPerSecond")
    if call_estimate and int(call_estimate.get("throughputSampleCount") or 0) >= MIN_ROUTE_THROUGHPUT_SAMPLES
    else None
  )
  prior = snapshot.get("routeThroughputPrior") if isinstance(snapshot.get("routeThroughputPrior"), dict) else {}
  benchmark_tps = (
    prior.get("tokensPerSecond")
    if normalize_text(prior.get("modelName")) == (resolved_model or model_name)
    and isinstance(prior.get("tokensPerSecond"), (int, float))
    and float(prior.get("tokensPerSecond")) > 0
    else None
  )
  try:
    peer_route_priority = int(snapshot.get("routePriority", 0))
  except (TypeError, ValueError):
    peer_route_priority = 0
  target_safe = bool(runtime.get("concurrencySafe", False))
  execution_slots_view = snapshot.get("executionSlots")
  devices = snapshot.get("devices") if isinstance(snapshot.get("devices"), list) else []
  device_job = job_for_peer_devices(candidate_job, devices)
  candidate_devices = device_candidates_for_job(device_job, devices)
  candidates = []
  preview_job = job_with_resolved_model(device_job, resolved_model) if resolved_model else device_job
  for device_id in candidate_devices:
    preview = peer_request_json(peer_url, "/capacity/preview", {
      "runtimeName": runtime_name,
      "profileName": normalize_text(preview_job.get("profileName")),
      "deviceId": device_id,
      "dischargeAllowed": job.get("dischargeAllowed", True) is not False,
      "jobSpec": preview_job.get("jobSpec")
    }, timeout_ms=peer_timeout_ms())
    waitable_capacity = (
      not preview.get("feasible")
      and preview.get("waitForCapacity") is True
      and job.get("dischargeAllowed", True) is not False
    )
    if not preview.get("feasible") and not waitable_capacity:
      continue
    target_device = execution_device_id({**job, "deviceId": device_id})
    if isinstance(execution_slots_view, list):
      busy = False
      for slot in execution_slots_view:
        if not isinstance(slot, dict) or normalize_text(slot.get("deviceId")).lower() != target_device:
          continue
        for active_job in slot.get("jobs", []):
          if not target_safe or not bool(active_job.get("concurrencySafe", False)):
            busy = True
            break
        if busy:
          break
    else:
      busy = bool(
        snapshot.get(
          "executionSlotBusy",
          peer_queue_depth > 0
        )
      )
    score = 0
    if warm:
      score += 100
    if preview.get("decision") == "fits":
      score += 20
    elif preview.get("decision") == "reclaim-available" or waitable_capacity:
      score -= 60
    capacity_wait = preview.get("decision") == "reclaim-available" or waitable_capacity
    if not busy and not capacity_wait:
      score += 10
    candidates.append({
      "hostId": peer_host_id,
      "runtimeName": runtime_name,
      "url": peer_url,
      "deviceId": target_device,
      "available": True,
      "immediate": not busy and not capacity_wait,
      "deferable": capacity_wait,
      "busy": busy,
      "queueDepth": peer_queue_depth,
      "warm": warm,
      "modelName": model_name,
      **({"resolvedModel": resolved_model} if resolved_model else {}),
      "estimatedLoadSeconds": 0 if warm else (load_estimate.get("medianLoadSeconds") if load_estimate else None),
      "loadEstimateSamples": load_estimate.get("sampleCount", 0) if load_estimate else 0,
    "estimatedCallSeconds": call_estimate.get("averageExecutionSeconds") if call_estimate else None,
    "callEstimateSamples": call_estimate.get("sampleCount", 0) if call_estimate else 0,
    "measuredTokensPerSecond": measured_tps,
    "measuredPromptTokensPerSecond": (
      call_estimate.get("averagePromptTokensPerSecond")
      if call_estimate and int(call_estimate.get("promptThroughputSampleCount") or 0) >= MIN_ROUTE_THROUGHPUT_SAMPLES
      else None
    ),
    "throughputSampleCount": call_estimate.get("throughputSampleCount", 0) if call_estimate else 0,
      "benchmarkTokensPerSecond": benchmark_tps,
      "routePriority": peer_route_priority,
      "score": score,
      "preview": preview,
      "reason": (
        "peer execution slot occupied"
        if busy
        else ("peer waiting for GPU capacity" if capacity_wait else "peer candidate")
      )
    })
  if not candidates:
    return {
      "hostId": peer_host_id,
      "url": peer_url,
      "deviceId": explicit_execution_device_id(job),
      "available": False,
      "reason": "peer capacity is unavailable"
    }
  return max(candidates, key=lambda item: (bool(item.get("immediate")), int(item.get("score") or 0), item.get("deviceId") == "gpu0"))


def qwen4_route_reservation_count(host_id: str, now: Optional[float] = None) -> int:
  host = normalize_text(host_id).lower()
  if not host:
    return 0
  current = time.monotonic() if now is None else now
  with _QWEN4_ROUTE_LOCK:
    reservations = [
      expires_at for expires_at in _QWEN4_ROUTE_RESERVATIONS.get(host, [])
      if expires_at > current
    ]
    if reservations:
      _QWEN4_ROUTE_RESERVATIONS[host] = reservations
    else:
      _QWEN4_ROUTE_RESERVATIONS.pop(host, None)
    return len(reservations)


def reserve_qwen4_route(host_id: str) -> None:
  host = normalize_text(host_id).lower()
  if not host:
    return
  now = time.monotonic()
  with _QWEN4_ROUTE_LOCK:
    reservations = [
      expires_at for expires_at in _QWEN4_ROUTE_RESERVATIONS.get(host, [])
      if expires_at > now
    ]
    reservations.append(now + _QWEN4_ROUTE_RESERVATION_SEC)
    _QWEN4_ROUTE_RESERVATIONS[host] = reservations


def release_qwen4_route(host_id: str) -> None:
  host = normalize_text(host_id).lower()
  if not host:
    return
  with _QWEN4_ROUTE_LOCK:
    reservations = _QWEN4_ROUTE_RESERVATIONS.get(host, [])
    if reservations:
      reservations.pop()
    if reservations:
      _QWEN4_ROUTE_RESERVATIONS[host] = reservations
    else:
      _QWEN4_ROUTE_RESERVATIONS.pop(host, None)


def glimmer_route_reservation_count(host_id: str, now: Optional[float] = None) -> int:
  host = normalize_text(host_id).lower()
  if not host:
    return 0
  current = time.monotonic() if now is None else now
  with _GLIMMER_ROUTE_LOCK:
    reservations = [
      expires_at for expires_at in _GLIMMER_ROUTE_RESERVATIONS.get(host, [])
      if expires_at > current
    ]
    if reservations:
      _GLIMMER_ROUTE_RESERVATIONS[host] = reservations
    else:
      _GLIMMER_ROUTE_RESERVATIONS.pop(host, None)
    return len(reservations)


def reserve_glimmer_route(host_id: str) -> None:
  host = normalize_text(host_id).lower()
  if not host:
    return
  now = time.monotonic()
  with _GLIMMER_ROUTE_LOCK:
    reservations = [
      expires_at for expires_at in _GLIMMER_ROUTE_RESERVATIONS.get(host, [])
      if expires_at > now
    ]
    reservations.append(now + _GLIMMER_ROUTE_RESERVATION_SEC)
    _GLIMMER_ROUTE_RESERVATIONS[host] = reservations


def release_glimmer_route(host_id: str) -> None:
  host = normalize_text(host_id).lower()
  if not host:
    return
  with _GLIMMER_ROUTE_LOCK:
    reservations = _GLIMMER_ROUTE_RESERVATIONS.get(host, [])
    if reservations:
      reservations.pop()
    if reservations:
      _GLIMMER_ROUTE_RESERVATIONS[host] = reservations
    else:
      _GLIMMER_ROUTE_RESERVATIONS.pop(host, None)


def local_capacity_wait_active(host_id: str) -> bool:
  local_host_id = normalize_text(host_id).lower()
  with _LOCK:
    jobs = list(_JOBS.values())
  for job in jobs:
    if bool(job.get("forwarded", False)):
      continue
    status = normalize_text(job.get("status")).lower()
    if status not in {"queued", "running"}:
      continue
    if status == "queued" and normalize_text(job.get("message")).lower() == "waiting for gpu capacity":
      return True
    if not local_host_id:
      continue
    route = job.get("route") if isinstance(job.get("route"), dict) else {}
    pinned_here = normalize_text(job.get("targetHostId")).lower() == local_host_id or (
      normalize_text(route.get("selectionPolicy")).lower() == "explicit-target"
      and normalize_text(job.get("executionHostId")).lower() == local_host_id
    )
    if pinned_here:
      return True
  return False


RESIDENCE_CONFIG_MAP = "gpu housekeeper residence"
RESIDENCE_CONFIG_MAP_HEADER = f"su name {RESIDENCE_CONFIG_MAP} be map def"

_residence_cache_lock = threading.Lock()
_residence_preferences_cache: Dict[str, Any] = {"key": None, "value": {}}


def secret_pya_path() -> Path:
  return Path(normalize_text(os.environ.get("GPU_HOUSEKEEPER_SECRET_PYA_PATH", "/run/pyash/configure/secret.pya")))


def read_residence_preferences() -> Dict[str, str]:
  """Read per-session preferred residences from the Pyash secret config.

  Expected shape inside configure/secret.pya:

    su name gpu housekeeper residence be map def
      su name <sessionAffinityKey> ob text "<hostId>" ya
    prah

  Keys are the sessionAffinityKey values the Housekeeper DSH plugin sends (DSH
  session ids); values are target host ids. The file is re-read when it changes.
  """
  path = secret_pya_path()
  try:
    stat = path.stat()
  except OSError:
    return {}
  cache_key = (stat.st_mtime_ns, stat.st_size)
  with _residence_cache_lock:
    if _residence_preferences_cache.get("key") == cache_key:
      return dict(_residence_preferences_cache.get("value") or {})
  preferences: Dict[str, str] = {}
  try:
    lines = path.read_text(encoding="utf-8").splitlines()
  except OSError:
    return {}
  inside_map = False
  for line in lines:
    normalized = line.strip()
    if not inside_map:
      if normalized == RESIDENCE_CONFIG_MAP_HEADER:
        inside_map = True
      continue
    if normalized == "prah":
      break
    match = re.fullmatch(r"su name (.+?) ob text (.+) ya", normalized)
    if not match:
      continue
    key, raw = match.groups()
    try:
      value = json.loads(raw)
    except json.JSONDecodeError:
      continue
    if isinstance(value, str) and value.strip():
      preferences[key.strip().lower()] = value.strip().lower()
  with _residence_cache_lock:
    _residence_preferences_cache["key"] = cache_key
    _residence_preferences_cache["value"] = dict(preferences)
  return preferences


def preferred_residence_host(payload: Dict[str, Any], job: Dict[str, Any]) -> str:
  preferences = read_residence_preferences()
  if not preferences:
    return ""
  keys: List[str] = []
  for source in (payload, job):
    if isinstance(source, dict):
      key = normalize_text(source.get("sessionAffinityKey"))
      if key:
        keys.append(key.strip().lower())
  affinity_id = normalize_text(payload.get("sessionAffinityId") or job.get("sessionAffinityId"))
  if affinity_id:
    keys.append(affinity_id.lower())
  for key in keys:
    host = preferences.get(key)
    if host:
      return host
  return ""


def max_queue_wait_seconds() -> float:
  return routing_config()["queueWaitSeconds"]


def latency_guideline_interval_seconds() -> float:
  return routing_config()["latencyGuidelineIntervalSeconds"]


def parse_iso_epoch(value: Any) -> float:
  text = normalize_text(value)
  if not text:
    return 0.0
  try:
    if text.endswith("Z"):
      text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
  except ValueError:
    return 0.0
  if parsed.tzinfo is None:
    parsed = parsed.replace(tzinfo=timezone.utc)
  return parsed.timestamp()


def _coerce_epoch(value: Any) -> float:
  try:
    epoch = float(value)
  except (TypeError, ValueError):
    return 0.0
  return epoch if math.isfinite(epoch) and epoch > 0 else 0.0


def job_first_arrival_epoch(job: Dict[str, Any]) -> float:
  """When the job first reached any housekeeper, across forwarding hops."""
  epoch = _coerce_epoch(job.get("firstSubmittedEpoch"))
  if epoch > 0:
    return epoch
  epoch = parse_iso_epoch(job.get("firstSubmittedAt"))
  if epoch > 0:
    return epoch
  epoch = _coerce_epoch(job.get("submittedEpoch"))
  if epoch > 0:
    return epoch
  return parse_iso_epoch(job.get("submittedAt"))


def job_queue_wait_seconds(job: Dict[str, Any], now: Optional[float] = None) -> float:
  # Wait is measured from first arrival at any housekeeper, not from the
  # current host's receipt: a job forwarded after 50s on one host and
  # queued 50s on the next has waited 100s, not 50s.
  first_arrival = job_first_arrival_epoch(job)
  if first_arrival <= 0:
    return 0.0
  return max(0.0, (time.time() if now is None else now) - first_arrival)


def latency_guideline_eligible_jobs(now: Optional[float] = None) -> List[Dict[str, Any]]:
  """Queued GPU chat-call jobs that exceeded the queue-wait guideline.

  Eligibility keys on the originating chat call, not the destination
  runtime: the same llm-pool call lands on strata, glimmer, or llama.cpp
  depending on routing, and runtime-keyed eligibility missed every
  llama.cpp landing (a Glimmer job queued 18 minutes on macstudio).
  """
  max_wait = max_queue_wait_seconds()
  if max_wait <= 0:
    return []
  current = time.time() if now is None else now
  eligible: List[Dict[str, Any]] = []
  with _LOCK:
    for job in _JOBS.values():
      remote_job_id = normalize_text(job.get("remoteJobId"))
      if not remote_job_id:
        continue
      if normalize_text(job.get("status")).lower() != "queued":
        continue
      if bool(job.get("forwarded", False)):
        continue
      # Once overflowed to a remote backend, the job runs locally on the
      # non-GPU gate path; rehoming it to a peer would strand it.
      if bool(job.get("externalOverflowed", False)):
        continue
      if not job_latency_rehome_eligible(job):
        continue
      rehome_event = _JOB_REHOME_EVENTS.get(remote_job_id)
      if rehome_event is not None and rehome_event.is_set():
        continue
      if job_queue_wait_seconds(job, current) <= max_wait:
        continue
      eligible.append(dict(job))
  return eligible


def rehome_allowed(job: Dict[str, Any], host: str) -> bool:
  # Summary children are llm-pool work submitted without a host pin; the
  # latency guideline may rehome them to a peer for timeliness. The
  # compactHistory parent stays fully protected.
  if compaction.protected(job) and not compaction.summary_child(job):
    return False
  # A self-pin (targetHostId == this host) is the chat handler's default
  # placement, not an explicit remote request: the latency guideline may
  # still rehome such a job to a faster peer. Pins to another host stay
  # hard, because they represent a deliberate remote placement.
  # No visited/depth guards: a job may rehome as often as needed while
  # the peer probe says a peer is strictly better; the probe, not a
  # visit history, decides. Blocking returns to a visited host stranded
  # forwarded jobs on whichever host they landed on.
  target_host_id = normalize_text(job.get("targetHostId")).lower()
  return (
    (not target_host_id or target_host_id == normalize_text(state.HOST_ID).lower())
    and not host_strata_model_target(job)
    and not host_glimmer_model_target(job)
  )


def _rehome_failed_targets(job: Dict[str, Any]) -> Dict[str, float]:
  remote_job_id = normalize_text(job.get("remoteJobId"))
  if not remote_job_id:
    return {}
  with _LOCK:
    return dict(_JOB_REHOME_FAILED_TARGETS.get(remote_job_id) or {})


def latency_guideline_peer_target(
  job: Dict[str, Any], *, wait_for_probe: bool = False
) -> Dict[str, Any]:
  """Pick the peer that can execute the job soonest. A cold-but-idle peer is
  acceptable when its estimated model load still fits the queue-wait budget,
  because a Strata warmup only takes about 30 seconds. Pre-execution checks can
  wait for the first peer probe so an overdue job does not start locally first."""
  max_wait = max_queue_wait_seconds()
  recovery_failed_hosts = {
    normalize_text(item).lower()
    for item in ((job.get("failureRecovery") or {}).get("failedHosts") or [])
    if normalize_text(item)
  } if isinstance(job.get("failureRecovery"), dict) else set()
  if is_logical_llm_pool_job(job):
    # An llm-pool call's origin intention is capability-aware routing
    # across chat runtimes; the rewritten runtimeName is irrelevant.
    # Probe every peer's chat-runtime members (glimmer, llama.cpp,
    # strata/Qwen4, ...) instead of only the runtime the job landed on,
    # or a glimmer-rewritten job can never rehome to an idle Qwen4 host.
    local_host_id = normalize_text(state.HOST_ID).lower()
    target_host_id = normalize_text(job.get("targetHostId")).lower()
    discovery_target = "" if target_host_id == local_host_id else target_host_id
    try:
      candidates = llm_pool_route_candidates(
        {"targetHostId": discovery_target},
        job, state.RUNTIME_REGISTRY, state.HOST_ID,
      )
    except Exception:
      return {}
    failed_targets = _rehome_failed_targets(job)
    now = time.monotonic()
    peer_candidates = []
    for candidate in candidates:
      host_id = normalize_text(candidate.get("hostId")).lower()
      if host_id == local_host_id or not candidate.get("available"):
        continue
      if not rehome_allowed(job, candidate.get("hostId")):
        continue
      # Ollama is never a generic llm-pool destination; selecting it here
      # forwarded the job to a peer that then rejected it as a pool job.
      if llm_pool_tier(candidate) >= 2:
        continue
      if host_id in recovery_failed_hosts:
        continue
      if float(failed_targets.get(host_id) or 0.0) > now:
        continue
      immediate = bool(candidate.get("immediate"))
      load_seconds = candidate.get("estimatedLoadSeconds")
      cold_start_fits = (
        isinstance(load_seconds, (int, float))
        and not isinstance(load_seconds, bool)
        and float(load_seconds) <= max_wait
      )
      # A busy peer with no load estimate is not idle: it has an execution
      # slot occupied and must not be picked over an idle host or block
      # external overflow.
      if not immediate and not cold_start_fits:
        continue
      peer_candidates.append(candidate)
    if not peer_candidates:
      return {}
    return min(peer_candidates, key=lambda candidate: (
      0 if candidate.get("immediate") else 1,
      int(candidate.get("queueDepth") or 0),
      -int(candidate.get("score") or 0),
      normalize_text(candidate.get("hostId")),
    ))
  best: Dict[str, Any] = {}
  best_rank: Optional[tuple] = None
  eligible_candidates: List[Dict[str, Any]] = []
  for peer_host_id, peer_urls in configured_peers().items():
    if normalize_text(peer_host_id).lower() in recovery_failed_hosts:
      continue
    if not rehome_allowed(job, peer_host_id):
      continue
    try:
      if wait_for_probe:
        candidate = peer_route_candidate_with_fallback(peer_host_id, peer_urls, job)
      elif normalize_text(job.get("runtimeName")).lower() == "glimmer" or llama_cpp_job_is_glimmer(job):
        # A Glimmer call landed on either runtime waits the same probe
        # budget: the call family, not the destination runtime, sets it.
        candidate = peer_route_candidate_quick(
          peer_host_id, peer_urls, job,
          wait_seconds=_QWEN4_BUSY_PEER_ROUTE_WAIT_SEC
        )
      else:
        candidate = peer_route_candidate_quick(peer_host_id, peer_urls, job)
    except Exception:
      continue
    if candidate is None or not candidate.get("available"):
      continue
    immediate = bool(candidate.get("immediate"))
    estimated_load = float(candidate.get("estimatedLoadSeconds") or 0)
    if not immediate and estimated_load > max_wait:
      continue
    candidate_with_url = (
      candidate if candidate.get("url") else {**candidate, "url": peer_urls.split("|")[0]}
    )
    eligible_candidates.append(candidate_with_url)
    rank = (
      0 if immediate else 1,
      int(candidate.get("queueDepth") or 0),
      -int(candidate.get("score") or 0),
      normalize_text(candidate.get("hostId"))
    )
    if best_rank is None or rank < best_rank:
      best_rank = rank
      best = candidate_with_url
  if is_logical_qwen4_pool_job(job) and eligible_candidates:
    immediate_candidates = [candidate for candidate in eligible_candidates if candidate.get("immediate")]
    if immediate_candidates:
      selected, _policy = select_fastest_route_candidate(immediate_candidates, state.HOST_ID)
      return selected
    return min(eligible_candidates, key=lambda candidate: (
      int(candidate.get("queueDepth") or 0),
      int(candidate.get("reservationCount") or 0),
      -int(candidate.get("score") or 0),
      -float(candidate.get("measuredTokensPerSecond") or candidate.get("benchmarkTokensPerSecond") or 0),
      -int(candidate.get("routePriority") or 0),
      normalize_text(candidate.get("hostId")).lower()
    ))
  return best


def request_latency_guideline_rehome(
  job: Dict[str, Any], target: Optional[Dict[str, Any]] = None
) -> bool:
  remote_job_id = normalize_text(job.get("remoteJobId"))
  if not remote_job_id:
    return False
  with _LOCK:
    current = _JOBS.get(remote_job_id)
    if not current:
      return False
    if normalize_text(current.get("status")).lower() != "queued" or bool(current.get("forwarded", False)) or bool(current.get("externalOverflowed", False)):
      return False
    existing_event = _JOB_REHOME_EVENTS.get(remote_job_id)
    if existing_event is not None and existing_event.is_set():
      return False
  target = target or latency_guideline_peer_target(job)
  if not target or not normalize_text(target.get("url")):
    return False
  with _LOCK:
    current = _JOBS.get(remote_job_id)
    if not current:
      return False
    if normalize_text(current.get("status")).lower() != "queued" or bool(current.get("forwarded", False)) or bool(current.get("externalOverflowed", False)):
      return False
    event = _JOB_REHOME_EVENTS.get(remote_job_id)
    if event is not None and event.is_set():
      return False
    if event is None:
      event = threading.Event()
      _JOB_REHOME_EVENTS[remote_job_id] = event
    _JOB_REHOME_TARGETS[remote_job_id] = target
    _LATENCY_GUIDELINE_STATS["requested"] += 1
  event.set()
  return True


def try_rehome_job(remote_job_id: str, initial: Dict[str, Any]) -> bool:
  """Hand a queued job over to the peer picked for it by the latency guideline.

  The job record stays alive under the same remote id so in-flight clients keep
  waiting on it; execution continues on the peer via the normal forwarded-job
  machinery. Returns True when the job was forwarded successfully."""
  with _LOCK:
    event = _JOB_REHOME_EVENTS.get(remote_job_id)
    if event is None or not event.is_set():
      return False
    target = dict(_JOB_REHOME_TARGETS.get(remote_job_id) or {})
    current = _JOBS.get(remote_job_id)
    if current is None:
      return False
    if bool(current.get("forwarded", False)):
      return True
    if bool(current.get("externalOverflowed", False)):
      return False
    if normalize_text(current.get("status")).lower() != "queued":
      return False
  peer_url = normalize_text(target.get("url"))
  if not peer_url:
    return False
  job = dict(current)
  route = {
    "selected": target,
    "candidates": [target],
    "selectionPolicy": "latency-guideline-rehome"
  }
  if not rehome_allowed(job, target.get("hostId")):
    event.clear()
    return False
  payload = {"routing": job.get("routing") or {}}
  try:
    result = forward_job_to_peer(payload, job, route)
  except Exception as err:
    result = {"accepted": False, "error": normalize_text(err) or "rehome forward failed"}
  if result.get("accepted"):
    with _LOCK:
      _LATENCY_GUIDELINE_STATS["rehomed"] += 1
      tracked = _JOBS.get(remote_job_id)
      if tracked is not None:
        tracked["message"] = (
          f"rehomed to {normalize_text(target.get('hostId'))} after exceeding the "
          f"{max_queue_wait_seconds():.0f}s queue-wait guideline"
        )
        try:
          persist_durable_job(tracked)
        except Exception as persist_error:
          print(f"[gpu-housekeeper] could not persist rehomed job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
    print(
      f"[gpu-housekeeper] rehomed queued job {remote_job_id} to {normalize_text(target.get('hostId'))} (latency guideline)",
      flush=True
    )
    return True
  with _LOCK:
    _LATENCY_GUIDELINE_STATS["failed"] += 1
    event.clear()
    failed_host_id = normalize_text(target.get("hostId")).lower()
    if failed_host_id:
      _JOB_REHOME_FAILED_TARGETS.setdefault(remote_job_id, {})[failed_host_id] = (
        time.monotonic() + max(0.0, REHOME_FAILED_PEER_COOLDOWN_SECONDS)
      )
  print(
    f"[gpu-housekeeper] latency-guideline rehome failed for {remote_job_id}: {normalize_text(result.get('error'))}",
    flush=True
  )
  return False


def latency_guideline_preflight_rehome(remote_job_id: str, job: Dict[str, Any]) -> bool:
  """Try an overdue queued chat-call/ComfyUI handoff before its local execution gate.

  Keyed on the originating chat call, not the destination runtime, so a
  chat call that landed on llama.cpp rehomes the same way as one that
  landed on strata or glimmer. ComfyUI jobs use the same handoff so model
  workflows autodiscover an idle peer that has the required models.
  """
  if (
    normalize_text(job.get("status")).lower() != "queued"
    or bool(job.get("forwarded", False))
    or bool(job.get("externalOverflowed", False))
    or not job_latency_rehome_eligible(job)
    or job_queue_wait_seconds(job) <= max_queue_wait_seconds()
  ):
    return False
  with _LOCK:
    event = _JOB_REHOME_EVENTS.get(remote_job_id)
  if event is None or not event.is_set():
    target = latency_guideline_peer_target(job, wait_for_probe=True)
    if target:
      request_latency_guideline_rehome(job, target)
  with _LOCK:
    event = _JOB_REHOME_EVENTS.get(remote_job_id)
    pending = event is not None and event.is_set()
  return pending and try_rehome_job(remote_job_id, job)


# External overflow sweeper: llm-pool chat jobs at an overflow effort that
# stay queued past the external guideline (default 120s from first arrival) go to a remote backend
# instead of waiting for a GPU (default: high -> Codex, xhigh ->
# CommandCode DeepSeek). The sweep flags the job and sets its rehome
# event; the worker's RehomeRequestedError handler rewrites it to the
# backend's runtime and re-dispatches through the non-GPU gate path.
# Low/medium-effort jobs stay local (or CommandCode at submission); a
# targetHostId pin always wins.
def external_overflow_eligible_runtime(runtime_name: str) -> bool:
  return normalize_text(runtime_name).lower() in routing_config()["externalOverflowRuntimes"]


def external_overflow_eligible_effort(effort: str) -> bool:
  return normalize_text(effort).lower() in routing_config()["externalOverflowEfforts"]


def external_overflow_backend(effort: str) -> Optional[str]:
  """Remote backend for an effort: "codex", "commandcode", or None.

  The routing table partitions overflow efforts per backend (default:
  high -> Codex, xhigh -> CommandCode). An effort admitted by the master
  ``externalOverflowEfforts`` gate but listed in neither partition keeps
  the historical Codex target. Codex wins when an effort is listed in
  both partitions.
  """
  effort = normalize_text(effort).lower()
  if effort in routing_config()["codexOverflow"].get("efforts", []):
    return "codex"
  if effort in routing_config()["commandcodeOverflow"].get("efforts", []):
    return "commandcode"
  return "codex" if effort in routing_config()["externalOverflowEfforts"] else None


def external_overflow_backend_for_job(job: Dict[str, Any]) -> Optional[str]:
  """Remote backend for a queued job.

  Pool origin is immutable (``poolOrigin``/job_pool_family), never
  inferred from the destination runtime or overwritten by a rewrite.
  llm-pool jobs follow the effort partition (high -> Codex Luna xhigh,
  xhigh -> CommandCode DeepSeek high, low -> CommandCode free tier).
  Glimmer-pool jobs (including glimmer-direct requests with no explicit
  effort) overflow to CommandCode DeepSeek. Other pools keep the effort
  partition.
  """
  if job_pool_family(job) == "glimmer":
    return "commandcode"
  if job_reasoning_effort(job) == "low":
    return "commandcode"
  return external_overflow_backend(job_reasoning_effort(job))


def external_overflow_uses_effort_models(job: Dict[str, Any]) -> bool:
  """Whether a CommandCode overflow should use its effort models (DeepSeek)."""
  if job_pool_family(job) == "glimmer":
    return True
  return job_reasoning_effort(job) != "low"


def job_reasoning_effort(job: Dict[str, Any]) -> str:
  requested_effort = normalize_text(job.get("requestedReasoningEffort")).lower()
  if requested_effort:
    return requested_effort
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = spec.get("payload") if isinstance(spec.get("payload"), dict) else {}
  effort = payload.get("reasoning_effort") or payload.get("reasoningEffort")
  if not effort:
    # The Glimmer provider rewrite stores the caller's effort in
    # chat_template_kwargs. Preserve that origin for queue-wait overflow and
    # last-resort Codex eligibility after the concrete runtime rewrite.
    template_kwargs = payload.get("chat_template_kwargs")
    if isinstance(template_kwargs, dict):
      effort = template_kwargs.get("reasoning_effort")
  return normalize_text(effort).lower()


def external_overflow_eligible_jobs(now: Optional[float] = None) -> List[Dict[str, Any]]:
  """Queued high/xhigh chat jobs past the external-overflow queue-wait guideline.

  Eligibility does not depend on local credentials: a host without a Codex
  login flags the job and the handler forwards it to a peer that does."""
  threshold = external_overflow_queue_wait_seconds()
  if threshold <= 0:
    return []
  current = time.time() if now is None else now
  eligible: List[Dict[str, Any]] = []
  with _LOCK:
    for job in _JOBS.values():
      remote_job_id = normalize_text(job.get("remoteJobId"))
      if not remote_job_id:
        continue
      if normalize_text(job.get("status")).lower() != "queued":
        continue
      if compaction.protected(job):
        continue
      if bool(job.get("forwarded", False)) or bool(job.get("externalOverflowed", False)):
        continue
      if normalize_text(job.get("targetHostId")):
        continue
      if not external_overflow_eligible_runtime(job.get("runtimeName")) \
          and not is_logical_llm_pool_job(job):
        continue
      spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
      if not isinstance(spec.get("payload"), dict) or not isinstance(spec["payload"].get("messages"), list):
        continue
      if _payload_contains_image(spec.get("payload")):
        # Codex overflow is text-only here. Image turns remain on a vision-capable
        # Glimmer/Qwen4 route instead of silently losing their attachment.
        continue
      if external_overflow_backend_for_job(job) is None:
        continue
      event = _JOB_REHOME_EVENTS.get(remote_job_id)
      if event is not None and event.is_set():
        continue
      if job_queue_wait_seconds(job, current) <= threshold:
        continue
      eligible.append(dict(job))
  return eligible


def request_external_overflow(job: Dict[str, Any]) -> bool:
  """Flag a queued job for Codex overflow and wake its worker via the rehome event."""
  remote_job_id = normalize_text(job.get("remoteJobId"))
  if not remote_job_id:
    return False
  with _LOCK:
    current = _JOBS.get(remote_job_id)
    if not current:
      return False
    if normalize_text(current.get("status")).lower() != "queued" \
        or bool(current.get("forwarded", False)) or bool(current.get("externalOverflowed", False)):
      return False
    event = _JOB_REHOME_EVENTS.get(remote_job_id)
    if event is not None and event.is_set():
      return False
    if event is None:
      event = threading.Event()
      _JOB_REHOME_EVENTS[remote_job_id] = event
    current["externalOverflow"] = True
  event.set()
  return True


def try_external_overflow_job(remote_job_id: str, runtime_registry: Dict[str, Dict[str, Any]]) -> bool:
  """Overflow a flagged queued job to its effort's remote backend.

  Codex targets: when this host holds the Codex credentials the job is
  rewritten to the codex-overflow runtime and re-dispatched through the
  non-GPU gate path; otherwise the job is forwarded to a peer advertising
  Codex overflow capacity, so credentials stay only on the host that owns
  them. CommandCode targets are rewritten to the commandcode runtime and
  executed locally when this host is configured for it. Returns True when
  the job was taken over; the caller (the worker's gate handler) then
  returns instead of waiting for GPU capacity. The job record stays under
  the same remote id so in-flight clients keep waiting on it.
  """
  with _LOCK:
    current = _JOBS.get(remote_job_id)
    if not current or not bool(current.get("externalOverflow")):
      return False
    if normalize_text(current.get("status")).lower() != "queued" or bool(current.get("forwarded", False)):
      current.pop("externalOverflow", None)
      event = _JOB_REHOME_EVENTS.get(remote_job_id)
      if event is not None:
        event.clear()
      return False
    # Clear the flag up front so a failed attempt does not spin the worker;
    # the sweep can re-flag on the next pass.
    current.pop("externalOverflow", None)
    event = _JOB_REHOME_EVENTS.get(remote_job_id)
    if event is not None:
      event.clear()
    backend = external_overflow_backend_for_job(current)
    use_effort_models = external_overflow_uses_effort_models(current)
    local_commandcode = backend == "commandcode" and commandcode_enabled()
    if local_commandcode:
      current["externalOverflowed"] = True
      if use_effort_models:
        current["externalOverflowBackend"] = "commandcode"
      else:
        current.pop("externalOverflowBackend", None)
      current["runtimeName"] = "commandcode"
      current["deviceId"] = "commandcode"
      spec = current.get("jobSpec") if isinstance(current.get("jobSpec"), dict) else {}
      current["jobSpec"] = {**spec, "kind": "commandcode-chat"}
      effort_models = commandcode_config()["effortModels"]
      if use_effort_models:
        current["message"] = (
          f"overflowed to CommandCode ({effort_models[0] if effort_models else 'commandcode'}) "
          f"after exceeding the {external_overflow_queue_wait_seconds():.0f}s queue-wait guideline"
        )
      else:
        current["message"] = (
          f"overflowed to CommandCode free tier after exceeding the "
          f"{external_overflow_queue_wait_seconds():.0f}s queue-wait guideline"
        )
      try:
        persist_durable_job(current)
      except Exception as persist_error:
        print(f"[gpu-housekeeper] could not persist overflowed job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
      job = dict(current)
    local_auth = backend == "codex" and codex_auth_available()
    codex_config = codex_overflow_config()
    if local_auth:
      current["externalOverflowed"] = True
      current["runtimeName"] = "codex-overflow"
      current["deviceId"] = "codex-overflow"
      spec = current.get("jobSpec") if isinstance(current.get("jobSpec"), dict) else {}
      current["jobSpec"] = {**spec, "kind": "codex-overflow-chat"}
      current["message"] = (
        f"overflowed to Codex ({codex_config['model']} {codex_config['effort']}) after exceeding the "
        f"{external_overflow_queue_wait_seconds():.0f}s queue-wait guideline"
      )
      try:
        persist_durable_job(current)
      except Exception as persist_error:
        print(f"[gpu-housekeeper] could not persist overflowed job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
    job = dict(current)
  if local_commandcode:
    print(
      f"[gpu-housekeeper] overflowed queued job {remote_job_id} to CommandCode "
      f"(external overflow)", flush=True
    )
    execute_registered_job(remote_job_id, runtime_registry)
    return True
  if local_auth:
    print(
      f"[gpu-housekeeper] overflowed queued job {remote_job_id} to Codex "
      f"{codex_config['model']} {codex_config['effort']} (external overflow)", flush=True
    )
    execute_registered_job(remote_job_id, runtime_registry)
    return True
  if backend is None:
    return False
  target: Dict[str, Any] = {}
  target_backend = ""
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  job_payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  has_tools = isinstance(job_payload.get("tools"), list) and bool(job_payload.get("tools"))
  if backend == "commandcode":
    target = commandcode_overflow_peer_target(job)
    target_backend = "commandcode"
    if not target and not has_tools:
      target = codex_overflow_peer_target(job)
      target_backend = "codex-overflow"
  else:
    target = codex_overflow_peer_target(job)
    target_backend = "codex-overflow"
    if not target:
      target = commandcode_overflow_peer_target(job)
      target_backend = "commandcode"
  if not target:
    print(
      f"[gpu-housekeeper] no external-provider-capable peer available for overflow job {remote_job_id}",
      flush=True
    )
    return False
  unique_handle = f"{normalize_text(job.get('handleId'))}-overflow-{uuid.uuid4().hex[:12]}"
  if target_backend == "commandcode":
    forwarded_job = {
      **job,
      "handleId": unique_handle,
      "runtimeName": "commandcode",
      "deviceId": "commandcode",
      "profileName": "commandcode",
      "jobSpec": {**job_spec, "kind": "commandcode-chat"},
    }
    if use_effort_models:
      forwarded_job["externalOverflowBackend"] = "commandcode"
    else:
      forwarded_job.pop("externalOverflowBackend", None)
    overflow_label = "CommandCode"
  else:
    forwarded_job = {
      **job,
      "handleId": unique_handle,
      "runtimeName": "codex-overflow",
      "deviceId": "codex-overflow",
      "profileName": codex_overflow_config()["model"],
      "jobSpec": {**job_spec, "kind": "codex-overflow-chat"},
    }
    overflow_label = "Codex"
  try:
    selection_policy = (
      "codex-overflow" if target_backend == "codex-overflow" else "commandcode-overflow"
    )
    result = forward_job_to_peer(
      {"routing": job.get("routing") or {}},
      forwarded_job,
      {"selected": target, "candidates": [target], "selectionPolicy": selection_policy},
    )
  except Exception as err:
    result = {"accepted": False, "error": normalize_text(err) or f"{overflow_label} overflow forward failed"}
  if result.get("accepted"):
    with _LOCK:
      tracked = _JOBS.get(remote_job_id)
      if tracked is not None:
        tracked.pop("externalOverflow", None)
        tracked["message"] = (
          f"overflowed to {overflow_label} via {normalize_text(target.get('hostId'))} "
          f"after exceeding the {external_overflow_queue_wait_seconds():.0f}s queue-wait guideline"
        )
        try:
          persist_durable_job(tracked)
        except Exception as persist_error:
          print(f"[gpu-housekeeper] could not persist forwarded overflow job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
    print(
      f"[gpu-housekeeper] overflowed queued job {remote_job_id} to {overflow_label} "
      f"via {normalize_text(target.get('hostId'))} (external overflow)", flush=True
    )
    return True
  print(
    f"[gpu-housekeeper] {overflow_label} overflow forward failed for {remote_job_id}: "
    f"{normalize_text(result.get('error'))}",
    flush=True,
  )
  return False


def codex_overflow_peer_target(job: Dict[str, Any]) -> Dict[str, Any]:
  """First peer advertising Codex overflow capacity, or {} when none does."""
  # No visited-host guard: the Codex peer is often the host the job was
  # forwarded from, and blocking it made overflow report no capable peer
  # for every forwarded job. Quarantine is the only exclusion.
  for peer_host_id, peer_urls in configured_peers().items():
    if peer_is_quarantined(peer_host_id):
      continue
    endpoints = [normalize_text(item) for item in peer_urls.split("|") if normalize_text(item)]
    if not endpoints:
      continue
    try:
      snapshot = peer_request_json(endpoints[0], "/snapshot", timeout_ms=peer_timeout_ms())
    except Exception:
      continue
    learn_peers_from_snapshot(peer_host_id, snapshot)
    if snapshot.get("codexOverflow"):
      return {
        "hostId": peer_host_id,
        "url": endpoints[0],
        "deviceId": "codex-overflow",
        "available": True,
        "immediate": True,
      }
  return {}


def commandcode_overflow_peer_target(job: Dict[str, Any]) -> Dict[str, Any]:
  """First peer advertising CommandCode external-overflow capacity."""
  for peer_host_id, peer_urls in configured_peers().items():
    if peer_is_quarantined(peer_host_id):
      continue
    endpoints = [normalize_text(item) for item in peer_urls.split("|") if normalize_text(item)]
    if not endpoints:
      continue
    try:
      snapshot = peer_request_json(endpoints[0], "/snapshot", timeout_ms=peer_timeout_ms())
    except Exception:
      continue
    learn_peers_from_snapshot(peer_host_id, snapshot)
    if snapshot.get("commandcodeOverflow"):
      return {
        "hostId": peer_host_id,
        "url": endpoints[0],
        "deviceId": "commandcode",
        "runtimeName": "commandcode",
        "available": True,
        "immediate": True,
      }
  return {}


def external_overflow_sweep_once() -> List[str]:
  flagged: List[str] = []
  for job in external_overflow_eligible_jobs():
    if request_external_overflow(job):
      flagged.append(normalize_text(job.get("remoteJobId")))
  return flagged


def prune_latency_guideline_state() -> None:
  """Drop rehome state for jobs that are gone, finished, or already forwarded."""
  with _LOCK:
    terminal = {"success", "fail", "cancelled"}
    for job_id in list(_JOB_REHOME_EVENTS.keys()):
      job = _JOBS.get(job_id)
      if (
        job is None
        or bool(job.get("forwarded", False))
        or bool(job.get("externalOverflowed", False))
        or normalize_text(job.get("status")).lower() in terminal
      ):
        _JOB_REHOME_EVENTS.pop(job_id, None)
        _JOB_REHOME_TARGETS.pop(job_id, None)
        _JOB_REHOME_FAILED_TARGETS.pop(job_id, None)
    for job_id in list(_JOB_REHOME_FAILED_TARGETS.keys()):
      job = _JOBS.get(job_id)
      if (
        job is None
        or bool(job.get("forwarded", False))
        or bool(job.get("externalOverflowed", False))
        or normalize_text(job.get("status")).lower() in terminal
      ):
        _JOB_REHOME_FAILED_TARGETS.pop(job_id, None)


def latency_guideline_sweep_once() -> List[str]:
  prune_latency_guideline_state()
  requested: List[str] = []
  for job in latency_guideline_eligible_jobs():
    if request_latency_guideline_rehome(job):
      requested.append(normalize_text(job.get("remoteJobId")))
  return requested


def latency_guideline_loop() -> None:
  while True:
    time.sleep(latency_guideline_interval_seconds())
    try:
      latency_guideline_sweep_once()
    except Exception as err:
      print(f"[gpu-housekeeper] latency guideline sweep failed: {normalize_text(err)}", flush=True)
    try:
      external_overflow_sweep_once()
    except Exception as err:
      print(f"[gpu-housekeeper] external overflow sweep failed: {normalize_text(err)}", flush=True)


def llm_pool_job_requirements(job: Dict[str, Any]) -> tuple[List[str], int, str]:
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  raw = job_spec.get("poolRequirements", {})
  if not isinstance(raw, dict):
    return [], 0, "llm pool requirements must be a map"
  requested = {"text"}
  raw_capabilities = raw.get("capabilities", [])
  if not isinstance(raw_capabilities, (list, tuple, set)):
    return [], 0, "llm pool capabilities must be a list"
  requested.update(normalize_text(item).lower() for item in raw_capabilities if normalize_text(item))
  tools = payload.get("tools")
  if isinstance(tools, list) and tools:
    requested.add("tools")
  messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
  image_requested = any(
    isinstance(message, dict)
    and isinstance(message.get("content"), list)
    and any(
      isinstance(part, dict)
      and (
        normalize_text(part.get("type")).lower() in {"image", "image_url"}
        or isinstance(part.get("image_url"), dict)
        or isinstance(part.get("image_url"), str)
      )
      for part in message.get("content", [])
    )
    for message in messages
  )
  if image_requested:
    requested.add("image")
  unsupported = requested - {"text", "tools", "image"}
  if unsupported:
    return [], 0, f"unsupported llm pool capability requirement: {', '.join(sorted(unsupported))}"
  options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
  raw_context = raw.get("contextLength") or payload.get("contextLength") or payload.get("context_length") or options.get("num_ctx") or 0
  try:
    context_length = int(raw_context or 0)
  except (TypeError, ValueError, OverflowError):
    return [], 0, "llm pool contextLength must be a positive integer"
  if context_length < 0:
    return [], 0, "llm pool contextLength must be a positive integer"
  return sorted(requested), context_length, ""


def llm_pool_member_block_reason(member: Dict[str, Any], capabilities: List[str], context_length: int) -> str:
  available = member.get("capabilities") if isinstance(member.get("capabilities"), set) else set()
  missing = sorted(set(capabilities) - available)
  if missing:
    return f"model does not advertise required capability: {', '.join(missing)}"
  try:
    available_context = max(0, int(member.get("contextLength") or 0))
  except (TypeError, ValueError, OverflowError):
    available_context = 0
  if context_length and available_context < context_length:
    return f"model context is {available_context or 'unknown'} tokens; {context_length} required"
  return ""


def llm_pool_route_candidates(
  payload: Dict[str, Any], job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]], host_id: str
) -> List[Dict[str, Any]]:
  capabilities, context_length, requirement_error = llm_pool_job_requirements(job)
  if requirement_error:
    return [{"hostId": host_id, "available": False, "immediate": False, "reason": requirement_error}]
  local_host_id = normalize_text(host_id).lower()
  target_host_id = normalize_text(payload.get("targetHostId")).lower()
  visited = set(route_visited_hosts(payload))
  candidates: List[Dict[str, Any]] = []

  def add_member(member: Dict[str, Any], member_host_id: str, *, peer_url: str = "", snapshot: Optional[Dict[str, Any]] = None) -> None:
    block_reason = llm_pool_member_block_reason(member, capabilities, context_length)
    candidate_base = {
      "hostId": member_host_id,
      "runtimeName": member.get("runtimeName"),
      "modelName": member.get("modelName"),
      "resolvedModel": member.get("modelName"),
      "contextLength": member.get("contextLength"),
      "capabilities": sorted(member.get("capabilities") or []),
      "url": peer_url,
    }
    if block_reason:
      candidates.append({**candidate_base, "available": False, "immediate": False, "reason": block_reason})
      return
    runtime_status = member.get("runtimeStatus") if isinstance(member.get("runtimeStatus"), dict) else {}
    runtime_state = normalize_text(runtime_status.get("status")).lower()
    if member_host_id == local_host_id and (
      runtime_state == "unknown"
      or (runtime_is_stopped(runtime_status) and runtime_status.get("canStart") is not True)
    ):
      candidates.append({
        **candidate_base, "available": False, "immediate": False,
        "reason": f"local runtime is unavailable or cannot start: {member.get('runtimeName')}"
      })
      return
    provider_job = llm_pool_job_for_runtime(job, member["runtimeName"], member["modelName"])
    provider_job["resolvedModel"] = member["modelName"]
    if member_host_id == local_host_id:
      route = local_route_state(provider_job, runtime_registry, member_host_id)
    else:
      route = peer_route_candidate(member_host_id, peer_url, provider_job, snapshot_data=snapshot)
    # A runtime that is loaded right now is warm even before any job has
    # populated the profile registry; local-first selection depends on it.
    if runtime_status.get("loaded") is True:
      route = {**route, "warm": True}
    candidates.append({**route, **candidate_base})

  include_local = not target_host_id or target_host_id == local_host_id
  if include_local:
    try:
      statuses = list_runtime_statuses(runtime_registry)
      ollama_models = []
      if "ollama" in runtime_registry:
        catalog = ollama_model_catalog()
        ollama_models = catalog.get("models", []) if catalog.get("available") else []
      members = llm_pool_member_candidates(statuses, ollama_models, _pool_runtimes_filter())
      if members:
        for member in members:
          add_member(member, local_host_id)
      else:
        candidates.append({
          "hostId": local_host_id, "available": False, "immediate": False,
          "reason": "no exact Housekeeper-managed chat model is advertised locally"
        })
    except Exception as err:
      candidates.append({
        "hostId": local_host_id, "available": False, "immediate": False,
        "reason": normalize_text(err) or "local chat model inventory is unavailable"
      })

  peers = configured_peers()
  if target_host_id and target_host_id != local_host_id and target_host_id not in peers:
    return [*candidates, {
      "hostId": target_host_id, "available": False, "immediate": False,
      "reason": f"unknown target host: {target_host_id}"
    }]
  for peer_host_id, peer_urls in peers.items():
    peer_name = normalize_text(peer_host_id).lower()
    if peer_name == local_host_id or peer_name in visited:
      continue
    if target_host_id and peer_name != target_host_id:
      continue
    endpoint_snapshot = None
    endpoint_used = ""
    failures = []
    for endpoint in (normalize_text(item) for item in normalize_text(peer_urls).split("|") if normalize_text(item)):
      try:
        endpoint_snapshot = peer_request_json(endpoint, "/snapshot", timeout_ms=peer_timeout_ms())
        endpoint_used = endpoint
        break
      except Exception as err:
        failures.append(f"{endpoint}: {normalize_text(err) or 'peer request failed'}")
    if not isinstance(endpoint_snapshot, dict):
      reason = "all peer endpoints failed: " + "; ".join(failures)
      record_peer_failure(peer_name, reason)
      candidates.append({"hostId": peer_name, "available": False, "immediate": False, "reason": reason})
      continue
    learn_peers_from_snapshot(peer_name, endpoint_snapshot)
    record_peer_success(peer_name)
    statuses = endpoint_snapshot.get("runtimes") if isinstance(endpoint_snapshot.get("runtimes"), list) else []
    ollama_catalog = endpoint_snapshot.get("ollamaModelCatalog") if isinstance(endpoint_snapshot.get("ollamaModelCatalog"), dict) else {}
    ollama_models = ollama_catalog.get("models", []) if ollama_catalog.get("available") else []
    members = llm_pool_member_candidates(statuses, ollama_models, _pool_runtimes_filter())
    if not members:
      candidates.append({
        "hostId": peer_name, "url": endpoint_used, "available": False, "immediate": False,
        "reason": "peer advertises no exact Housekeeper-managed chat model"
      })
      continue
    for member in members:
      try:
        add_member(member, peer_name, peer_url=endpoint_used, snapshot=endpoint_snapshot)
      except Exception as err:
        candidates.append({
          "hostId": peer_name, "url": endpoint_used,
          "runtimeName": member.get("runtimeName"), "modelName": member.get("modelName"),
          "available": False, "immediate": False,
          "reason": normalize_text(err) or "peer chat model route probe failed"
        })
  return candidates


def select_llm_pool_route(
  payload: Dict[str, Any], job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]], host_id: str
) -> Dict[str, Any]:
  candidates = llm_pool_route_candidates(payload, job, runtime_registry, host_id)
  target_host_id = normalize_text(payload.get("targetHostId")).lower()
  selected, policy = select_llm_pool_candidate(
    candidates, normalize_text(host_id).lower(),
    max_queue_depth=routing_config()["maxQueueDepth"]
  )
  if selected is None:
    reasons = [normalize_text(item.get("reason")) for item in candidates if normalize_text(item.get("reason"))]
    return {
      "selected": None,
      "candidates": candidates,
      "forwarded": False,
      "reason": reasons[0] if reasons else "no Housekeeper-managed chat model satisfies the requested capabilities and context",
      "selectionPolicy": "explicit-target" if target_host_id else policy
    }
  selected_host = normalize_text(selected.get("hostId")).lower()
  return {
    "selected": selected,
    "candidates": candidates,
    "forwarded": selected_host != normalize_text(host_id).lower(),
    "reason": (
      f"selected {normalize_text(selected.get('runtimeName'))}:{normalize_text(selected.get('resolvedModel'))} "
      f"by expected completion latency"
    ),
    "selectionPolicy": "explicit-target" if target_host_id else policy
  }


def select_route(payload: Dict[str, Any], job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]], host_id: str) -> Dict[str, Any]:
  if is_logical_llm_pool_job(job):
    return select_llm_pool_route(payload, job, runtime_registry, host_id)
  depth = route_forward_depth(payload)
  visited = set(route_visited_hosts(payload))
  qwen4_pool_job = is_logical_qwen4_pool_job(job)
  glimmer_job = normalize_text(job.get("runtimeName")).lower() == "glimmer"
  comfyui_job = normalize_text(job.get("runtimeName")).lower() == "comfyui"
  local = local_route_state(job, runtime_registry, host_id)
  affinity_id = normalize_text(job.get("sessionAffinityId"))
  affinity_host = session_affinity_owner(affinity_id)
  local = {
    **local,
    "sessionAffinity": not qwen4_pool_job and affinity_host == normalize_text(host_id).lower()
  }
  # The envelope records the serving host as `executionHostId` before routing, so a
  # pin can be judged even when the caller passed no explicit host.
  pinned_host_id = normalize_text(host_strata_model_target(job) or host_glimmer_model_target(job))
  local_host_id = normalize_text(host_id).lower() or normalize_text(job.get("executionHostId")).lower()
  if pinned_host_id and pinned_host_id != local_host_id and pinned_host_id not in configured_peers():
    return {
      "selected": None,
      "candidates": [local],
      "forwarded": False,
      "reason": f"{pinned_host_id} is not an enrolled host; cannot place its pinned Qwen4 variant",
      "selectionPolicy": "explicit-target"
    }
  # A `qwen4-<host>` request names its execution host, exactly like an explicit target.
  target_host_id = normalize_text(payload.get("targetHostId")).lower() or pinned_host_id
  if target_host_id:
    if target_host_id == local_host_id:
      if local.get("available"):
        return {
          "selected": local,
          "candidates": [local],
          "forwarded": False,
          "selectionPolicy": "explicit-target"
        }
      return {
        "selected": None,
        "candidates": [local],
        "forwarded": False,
        "reason": f"target host {target_host_id} is unavailable: {local.get('reason') or 'no executable local route'}",
        "selectionPolicy": "explicit-target"
      }

    peer_url = configured_peers().get(target_host_id)
    if not peer_url:
      return {
        "selected": None,
        "candidates": [local],
        "forwarded": False,
        "reason": f"unknown target host: {target_host_id}",
        "selectionPolicy": "explicit-target"
      }
    if depth > 0 or target_host_id in visited:
      return {
        "selected": None,
        "candidates": [local],
        "forwarded": False,
        "reason": f"target host {target_host_id} was already visited during forwarding",
        "selectionPolicy": "explicit-target"
      }
    try:
      target = peer_route_candidate_with_fallback(target_host_id, peer_url, job)
    except Exception as err:
      target = {
        "hostId": target_host_id,
        "url": peer_url,
        "available": False,
        "reason": normalize_text(err) or "peer probe failed"
      }
    candidates = [local, target]
    if target.get("available"):
      return {
        "selected": target,
        "candidates": candidates,
        "forwarded": True,
        "selectionPolicy": "explicit-target"
      }
    return {
      "selected": None,
      "candidates": candidates,
      "forwarded": False,
      "reason": f"target host {target_host_id} is unavailable: {target.get('reason') or 'no executable peer route'}",
      "selectionPolicy": "explicit-target"
    }

  residence_host = preferred_residence_host(payload, job)
  if residence_host and not qwen4_pool_job:
    if residence_host == normalize_text(host_id).lower():
      if local.get("available") and local.get("immediate"):
        return {
          "selected": local,
          "candidates": [local],
          "forwarded": False,
          "selectionPolicy": "preferred-residence",
          "reason": "session declared this host as its preferred residence"
        }
    elif depth < MAX_ROUTE_FORWARD_DEPTH and residence_host not in visited:
      peer_urls = configured_peers().get(residence_host)
      if peer_urls:
        try:
          candidate = peer_route_candidate_quick(residence_host, peer_urls, job)
        except Exception:
          candidate = None
        if candidate is not None and candidate.get("available") and candidate.get("immediate"):
          return {
            "selected": {**candidate, "url": candidate.get("url") or peer_urls.split("|")[0]},
            "candidates": [local, candidate],
            "forwarded": True,
            "selectionPolicy": "preferred-residence",
            "reason": "session declared this peer as its preferred residence"
          }
    # Residence unavailable or probe pending: fall through to capacity-based
    # selection, which routes to any immediately available host.

  if (
    not qwen4_pool_job
    and affinity_host == normalize_text(host_id).lower()
    and local.get("available")
    and local.get("immediate")
  ):
    return {
      "selected": local,
      "candidates": [local],
      "forwarded": False,
      "selectionPolicy": "session-affinity"
    }

  candidates = [local]
  route_probe_pending = False
  pending_peer_hosts = set()
  reserve_local_capacity = local_capacity_wait_active(host_id)
  can_forward_reserved_work = reserve_local_capacity and depth < MAX_ROUTE_FORWARD_DEPTH
  if depth == 0 or can_forward_reserved_work:
    for peer_host_id, peer_url in configured_peers().items():
      if peer_host_id == host_id or peer_host_id in visited:
        continue
      # A growing transcript changes the probe cache key every turn. Give
      # its owner one bounded chance to reply before paying a 16k+ prefill
      # elsewhere. Never queue behind an unrelated turn on affinity alone.
      probe_long_owner = (
        glimmer_job and local.get("immediate") and affinity_host
        and normalize_text(peer_host_id).lower() == affinity_host
        and estimated_prompt_tokens(job, include_completion=False) >= 16384
      )
      peer_wait_seconds = (
        _QWEN4_BUSY_PEER_ROUTE_WAIT_SEC
        if probe_long_owner or ((qwen4_pool_job or glimmer_job or comfyui_job) and not local.get("immediate"))
        else None
      )
      if comfyui_job and not local.get("immediate"):
        peer_wait_seconds = _COMFYUI_PEER_ROUTE_WAIT_SEC
      candidate = (
        peer_route_candidate_quick(peer_host_id, peer_url, job)
        if peer_wait_seconds is None
        else peer_route_candidate_quick(peer_host_id, peer_url, job, wait_seconds=peer_wait_seconds)
      )
      if candidate is not None:
        candidate = {
          **candidate,
          "sessionAffinity": (
            not qwen4_pool_job
            and normalize_text(peer_host_id).lower() == affinity_host
          )
        }
        candidates.append(candidate)
      else:
        route_probe_pending = True
        pending_peer_hosts.add(normalize_text(peer_host_id).lower())

  owner_candidates = [item for item in candidates if item.get("sessionAffinity") and item.get("available")]
  owner = owner_candidates[0] if owner_candidates else None
  alternate_immediate = [
    item for item in candidates
    if item.get("available")
    and item.get("immediate")
    and not item.get("sessionAffinity")
  ]
  # A large prompt pays a full cold prefill wherever it lands, so queueing
  # behind a busy cache-owner (whose prefix cache the growing transcript
  # already invalidates) costs more than re-prefilling on an available
  # alternate. Small prompts keep the owner pin to preserve its cache.
  large_prompt = estimated_prompt_tokens(job, include_completion=False) >= 16384
  alternate_available = [
    item for item in candidates
    if item.get("available") and not item.get("sessionAffinity")
  ]
  can_rehome_affinity = (qwen4_pool_job or glimmer_job) and bool(
    alternate_immediate or (large_prompt and alternate_available)
  )
  owner_probe_pending = bool(
    not qwen4_pool_job and affinity_host and affinity_host in pending_peer_hosts
  )
  active_affinity_job = bool(not qwen4_pool_job and session_affinity_has_active_job(affinity_id))

  if owner_probe_pending and (active_affinity_job or not can_rehome_affinity):
    return {
      "selected": None,
      "candidates": candidates,
      "forwarded": False,
      "retryable": True,
      "reason": (
        "active session turn owner capacity is still being refreshed"
        if active_affinity_job
        else "session-affinity owner capacity is still being refreshed"
      ),
      "selectionPolicy": "session-affinity-inflight-probe" if active_affinity_job else "session-affinity-probe"
    }

  if owner and active_affinity_job:
    return {
      "selected": owner,
      "candidates": candidates,
      "forwarded": normalize_text(owner.get("hostId")).lower() != normalize_text(host_id).lower(),
      "reason": "an earlier turn for this session is still active; keep its transcript ordered on the current host",
      "selectionPolicy": "session-affinity-inflight"
    }

  if owner and (owner.get("immediate") or not can_rehome_affinity):
    return {
      "selected": owner,
      "candidates": candidates,
      "forwarded": normalize_text(owner.get("hostId")).lower() != normalize_text(host_id).lower(),
      "reason": (
        "session affinity keeps turns on the host that owns the conversation cache"
        if owner.get("immediate")
        else "the session cache owner is occupied; retain placement on its owner"
      ),
      "selectionPolicy": "session-affinity"
    }

  if (glimmer_job or comfyui_job) and route_probe_pending and not local.get("immediate"):
    # A peer's capacity is still being refreshed; queueing locally now
    # would strand the job behind a busy slot even if a peer is idle.
    # submit_job retries retryable routes within a bounded budget.
    return {
      "selected": None,
      "candidates": candidates,
      "forwarded": False,
      "retryable": True,
      "reason": "peer capacity is still being refreshed; deferring local queue",
      "selectionPolicy": "peer-probe-pending"
    }

  if qwen4_pool_job and any(item.get("available") for item in candidates):
    with _QWEN4_ROUTE_LOCK:
      balanced_candidates = []
      for item in candidates:
        host_reservations = qwen4_route_reservation_count(item.get("hostId"))
        if host_reservations:
          item = {
            **item,
            "activeSlotBusy": bool(item.get("busy")),
            "busy": True,
            "immediate": False,
            "queueDepth": int(item.get("queueDepth") or 0) + host_reservations,
            "reservationCount": host_reservations,
            "reason": "host has a recent Qwen4 placement reservation"
          }
        balanced_candidates.append(item)
      remote_available = [
        item for item in balanced_candidates
        if item.get("available")
        and normalize_text(item.get("hostId")).lower() != normalize_text(host_id).lower()
      ]
      if not remote_available:
        selected = next(
          (item for item in balanced_candidates if normalize_text(item.get("hostId")).lower() == normalize_text(host_id).lower()),
          {}
        )
        if selected.get("available"):
          reserve_qwen4_route(host_id)
          return {
            "selected": selected,
            "candidates": balanced_candidates,
            "forwarded": False,
            "reason": selected.get("reason") or "Qwen4 local host is the only eligible route",
            "selectionPolicy": "qwen4-pool-immediate" if selected.get("immediate") else "qwen4-pool-queue"
          }
      else:
        immediate = [item for item in balanced_candidates if item.get("available") and item.get("immediate")]
        if immediate:
          selected, _ = select_fastest_route_candidate(immediate, host_id)
          reason = "Qwen4 pool selects the highest-ranked immediately available host; session affinity does not pin placement"
          selection_policy = "qwen4-pool-immediate"
        else:
          available = [item for item in balanced_candidates if item.get("available")]
          selected = min(available, key=lambda item: (
            int(item.get("queueDepth") or 0),
            int(item.get("reservationCount") or 0),
            -int(item.get("score") or 0),
            -float(item.get("measuredTokensPerSecond") or item.get("benchmarkTokensPerSecond") or 0),
            -int(item.get("routePriority") or 0),
            normalize_text(item.get("hostId")).lower()
          ))
          reason = "all eligible Qwen4 hosts are occupied; queueing on the least-loaded host without session affinity"
          selection_policy = "qwen4-pool-queue"
        reserve_qwen4_route(selected.get("hostId"))
        return {
          "selected": selected,
          "candidates": balanced_candidates,
          "forwarded": normalize_text(selected.get("hostId")).lower() != normalize_text(host_id).lower(),
          "reason": reason,
          "selectionPolicy": selection_policy
        }

  if glimmer_job:
    # A recent placement reservation means a near-simultaneous Glimmer
    # submission already claimed this host; demote it so the next job
    # spreads instead of double-forwarding into the same busy slot.
    demoted = []
    for item in candidates:
      reservations = glimmer_route_reservation_count(item.get("hostId"))
      if reservations:
        item = {
          **item,
          "activeSlotBusy": bool(item.get("busy")),
          "busy": True,
          "immediate": False,
          "queueDepth": int(item.get("queueDepth") or 0) + reservations,
          "reservationCount": reservations,
          "reason": "host has a recent Glimmer placement reservation"
        }
      demoted.append(item)
    candidates = demoted

  immediate = [item for item in candidates if item.get("available") and item.get("immediate")]
  preferred_waiting_remote = [
    item for item in candidates
    if item.get("available")
    and normalize_text(item.get("hostId")).lower() != normalize_text(host_id).lower()
    and not item.get("immediate")
    and (
      not local.get("available")
      or int(item.get("routePriority") or 0) > int(local.get("routePriority") or 0)
    )
  ]
  if preferred_waiting_remote and not (glimmer_job and immediate):
    selected = max(preferred_waiting_remote, key=lambda item: (
      int(item.get("routePriority") or 0),
      -int(item.get("queueDepth") or 0),
      int(item.get("score") or 0),
      normalize_text(item.get("hostId")).lower()
    ))
    return {
      "selected": selected,
      "candidates": candidates,
      "forwarded": True,
      "reason": "preferred peer is available but occupied; queueing there preserves local GPU capacity",
      "selectionPolicy": "preferred-host-queue"
    }
  if can_forward_reserved_work:
    remote_available = [
      item for item in candidates
      if normalize_text(item.get("hostId")).lower() != normalize_text(host_id).lower()
      and item.get("available")
    ]
    if remote_available:
      remote_immediate = [item for item in remote_available if item.get("immediate")]
      if remote_immediate:
        selected, _selection_policy = select_fastest_route_candidate(remote_immediate, host_id)
      else:
        selected = min(remote_available, key=lambda item: (
          int(item.get("queueDepth") or 0),
          -int(item.get("score") or 0),
          -int(item.get("routePriority") or 0),
          normalize_text(item.get("hostId")).lower()
        ))
      return {
        "selected": selected,
        "candidates": candidates,
        "forwarded": True,
        "reason": "local GPU capacity reserved for a pinned job",
        "selectionPolicy": "local-capacity-reservation"
      }
  if immediate:
    selected, selection_policy = select_fastest_route_candidate(immediate, host_id)
    return {
      "selected": selected,
      "candidates": candidates,
      "forwarded": selected.get("hostId") != host_id,
      "selectionPolicy": selection_policy
    }
  if local.get("available"):
    # Nothing is immediate, so a job would queue locally. When the local
    # host is already at the queue-depth cap and a shallower peer is
    # available, queue on the peer instead of deepening the local queue.
    # This mirrors the llm pool's cap, which the glimmer path lacked.
    cap = routing_config().get("maxQueueDepth") or 0
    adjusted_local = next(
      (item for item in candidates
       if normalize_text(item.get("hostId")).lower() == normalize_text(host_id).lower()),
      local,
    )
    local_depth = int(adjusted_local.get("queueDepth") or 0)
    if cap and cap > 0 and local_depth >= cap:
      shallower = [
        item for item in candidates
        if normalize_text(item.get("hostId")).lower() != normalize_text(host_id).lower()
        and item.get("available")
        and int(item.get("queueDepth") or 0) < local_depth
      ]
      if shallower:
        selected = min(shallower, key=lambda item: (
          int(item.get("queueDepth") or 0),
          -int(item.get("score") or 0),
          -int(item.get("routePriority") or 0),
          normalize_text(item.get("hostId")).lower()
        ))
        return {
          "selected": selected,
          "candidates": candidates,
          "forwarded": True,
          "reason": "local host at queue-depth cap; queued on shallower peer",
          "selectionPolicy": "glimmer-depth-cap"
        }
    return {"selected": local, "candidates": candidates, "forwarded": False, "reason": "no peer has an immediate free slot", "selectionPolicy": "local-queued"}
  return {
    "selected": None,
    "candidates": candidates,
    "forwarded": False,
    "retryable": route_probe_pending,
    "reason": "peer route discovery is still refreshing" if route_probe_pending else next((
      f"{item.get('hostId')}: {item['reason']}" for item in candidates
      if normalize_text(item.get("reason")).startswith("context ")
    ), "no local or peer route is executable")
  }


def make_snapshot(host_id: str) -> Dict[str, Any]:
  telemetry = parse_nvidia_smi()
  process_view = managed_gpu_processes(state.RUNTIME_REGISTRY)
  ollama_residency = annotate_ollama_process_vram(
    ollama_running_model_status(),
    process_view,
    telemetry.get("backend") or accelerator_memory_backend()
  )
  if ollama_residency.get("available"):
    sync_ollama_profiles(ollama_residency.get("models", []))
  runtime_statuses = list_runtime_statuses(state.RUNTIME_REGISTRY)
  gpu_reservations = [
    {
      "runtimeName": normalize_text(item.get("runtimeName")).lower(),
      "status": normalize_text(item.get("status")).lower() or "unknown",
      "deviceId": normalize_text(item.get("deviceId")),
      "exclusiveHostGpu": True
    }
    for item in runtime_statuses
    if item.get("exclusiveHostGpu") is True
    and normalize_text(item.get("status")).lower() != "stopped"
  ]
  route_estimates = routing_estimate_snapshot()
  loading_observations = route_estimates["loadingObservations"]
  queue_samples = queue_observations()
  local_counts = local_queue_counts()
  configured_queue_cap = soft_queue_cap()
  throughput_prior = route_throughput_prior()
  profiles = project_strata_profile_residency(profile_list(), runtime_statuses, loading_observations)
  snapshot_devices = telemetry.get("devices") if isinstance(telemetry.get("devices"), list) else []
  usage = token_usage_window()
  gpu_device_count = sum(1 for item in snapshot_devices if isinstance(item, dict))
  available_gpu_seconds = gpu_device_count * float(usage.get("windowHours") or 0) * 3600.0
  usage["gpuDeviceCount"] = gpu_device_count
  usage["availableGpuSeconds"] = round(available_gpu_seconds, 3)
  usage["utilizationPercent"] = (
    round(float(usage.get("gpuSeconds") or 0) / available_gpu_seconds * 100.0, 2)
    if available_gpu_seconds > 0 else None
  )
  return {
    "hostId": host_id,
    "routePriority": route_priority(),
    "routeThroughputPrior": throughput_prior,
    "routingTable": routing_config(),
    "codexOverflow": codex_auth_available(),
    "commandcodeOverflow": commandcode_enabled(),
    "accelerator": {
      "memoryBackend": telemetry.get("backend") or accelerator_memory_backend(),
      "memoryModel": (telemetry.get("devices") or [{}])[0].get("memoryModel", "dedicated")
      if telemetry.get("devices") else "unknown"
    },
    "capabilities": {
      "ollamaModelProvisioning": True,
      "ollamaGpuResidencyGuard": True,
      "pyacVliwRuntimeProtocol": 1 if any(
        normalize_text(item.get("runtimeName")).lower() == "vliw"
        and normalize_text(item.get("runtimeMode")).lower() == "rust-vliw-http"
        for item in (list(state.RUNTIME_REGISTRY.values()))
      ) else None,
      "kubernetesRuntimeControl": any(
        normalize_text(item.get("actionDriver")).lower() == "kubernetes"
        for item in (list(state.RUNTIME_REGISTRY.values()))
      ),
      "nativeOllamaRuntime": any(
        normalize_text(item.get("runtimeMode")).lower() == "native-ollama"
        for item in (list(state.RUNTIME_REGISTRY.values()))
      ),
      "strataModelAliases": 1,
      "comfyuiModelCatalog": 1
    },
    "queueDepth": queue_depth(),
    "queuedCount": local_counts["queuedCount"],
    "runningCount": local_counts["runningCount"],
    "softQueueCap": configured_queue_cap,
    "queueOverSoftCap": local_counts["queuedCount"] > configured_queue_cap,
    "queueMetrics": queue_metrics(queue_samples),
    "devices": snapshot_devices,
    "profiles": profiles,
    "modelLoadEstimates": route_estimates["loadingEstimates"],
    "modelCallEstimates": route_estimates["callEstimates"],
    "strataConversationCache": strata_cache_metrics_snapshot(),
    "strataDisabledModels": strata_disabled_models(),
    "llamaCppDisabledModels": llama_cpp_disabled_models(),
    "ollamaRunningModels": ollama_residency,
    "ollamaModelCatalog": ollama_model_catalog(),
    "comfyuiModelCatalog": comfyui_model_catalog(),
    "runtimes": runtime_statuses,
    "gpuReservations": gpu_reservations,
    "gpuProcesses": process_view,
    "executionSlotBusy": local_execution_slot_busy(),
    "executionSlots": execution_slots(state.RUNTIME_REGISTRY),
    "federation": {
      "enabled": bool(configured_peers()),
      "acceptsForwarded": parse_bool_env("GPU_HOUSEKEEPER_ACCEPT_FORWARDED", True),
      "peerHealth": peer_health_snapshot(),
      "peers": federation_peer_entries(),
      "qwen4HostAliases": qwen4_host_alias_report()
    },
    "routingMetrics": routing_metrics(),
    "tokenUsage24h": usage
  }


def forward_job_to_peer(payload: Dict[str, Any], job: Dict[str, Any], route: Dict[str, Any]) -> Dict[str, Any]:
  selected = route.get("selected") or {}
  peer_url = normalize_text(selected.get("url"))
  if not peer_url:
    return {"accepted": False, "error": "selected peer has no URL"}
  selected_device = normalize_text(selected.get("deviceId")) or execution_device_id(job)
  job_runtime = normalize_text(job.get("runtimeName")).lower()
  external_runtime = job_runtime in {"commandcode", "codex-overflow"}
  llm_pool_job = is_logical_llm_pool_job(job) and not external_runtime
  routing_model_name = normalize_text(job.get("modelRoutingName") or job.get("modelAlias"))
  visited = route_visited_hosts(payload)
  origin = normalize_text((payload.get("routing") or {}).get("originHostId")) if isinstance(payload.get("routing"), dict) else ""
  if not origin:
    origin = normalize_text(state.HOST_ID)
  # The Qwen4 pool is runtime-independent: when the peer executes it on its own
  # llama.cpp runtime, forward the llama.cpp envelope carrying that exact model.
  forwarded_job = job
  if llm_pool_job:
    forwarded_job = llm_pool_job_for_runtime(
      job,
      normalize_text(selected.get("runtimeName")),
      normalize_text(selected.get("resolvedModel") or selected.get("modelName"))
    )
  elif (
    is_logical_qwen4_pool_job(job)
    or normalize_text(host_strata_model_target(job)).lower() == normalize_text(selected.get("hostId")).lower()
  ) and normalize_text(selected.get("runtimeName")).lower() == QWEN4_POOL_RUNTIME:
    forwarded_job = qwen4_pool_job_for_llama_cpp(
      job,
      normalize_text(selected.get("resolvedModel"))
      or qwen4_pool_llama_cpp_model(state.RUNTIME_REGISTRY)
    )
  elif normalize_text(job.get("runtimeName")).lower() == "glimmer" and normalize_text(selected.get("runtimeName")).lower() == QWEN4_POOL_RUNTIME:
    # Glimmer is runtime-independent: when the peer executes it on its own
    # llama.cpp Glimmer model, forward the llama.cpp envelope carrying that
    # exact model instead of the dedicated Glimmer runtime envelope.
    forwarded_job = glimmer_pool_job_for_llama_cpp(
      job,
      normalize_text(selected.get("resolvedModel"))
      or glimmer_llama_cpp_model(state.RUNTIME_REGISTRY)
    )
  elif llama_cpp_job_is_glimmer(job) and normalize_text(selected.get("runtimeName")).lower() == "glimmer":
    # Reverse of the Glimmer fallback: a llama.cpp Glimmer job rehomed to a
    # peer's dedicated Glimmer runtime is forwarded as a Glimmer envelope.
    forwarded_job = glimmer_job_for_glimmer_runtime(
      job,
      normalize_text(selected.get("resolvedModel")) or normalize_text(job.get("profileName"))
    )
  if job_is_pool_chat_call(forwarded_job):
    forwarded_job = job_for_peer_device(forwarded_job, selected_device)
  forwarded_runtime = normalize_text(forwarded_job.get("runtimeName")).lower()
  # Keep the logical routing name, but send the exact provider model selected
  # for this host (Qwen4 variants are intentionally host-specific).
  forwarded_payload = {
    "handleId": job["handleId"],
    "runtimeName": forwarded_job["runtimeName"],
    "profileName": normalize_text(selected.get("resolvedModel")) or forwarded_job["profileName"],
    "priority": job_priority(job),
    "jobSpec": (
      job_with_resolved_model(forwarded_job, normalize_text(selected.get("resolvedModel"))).get("jobSpec")
      if normalize_text(selected.get("resolvedModel")) else forwarded_job["jobSpec"]
    ),
    **({"modelRoutingName": routing_model_name} if not llm_pool_job and forwarded_runtime == "strata" and normalize_text(selected.get("resolvedModel")) and routing_model_name else {}),
    **({"sessionAffinityId": normalize_text(job.get("sessionAffinityId"))} if not llm_pool_job and normalize_text(job.get("sessionAffinityId")) else {}),
    # Display-only; carried on every hop so peers keep the session tag
    # even when pool forwarding drops the affinity id itself.
    **({"sessionDisplayTag": normalize_session_display_tag(job.get("sessionDisplayTag")) or session_display_tag(job.get("sessionAffinityId"))} if normalize_session_display_tag(job.get("sessionDisplayTag")) or session_display_tag(job.get("sessionAffinityId")) else {}),
    "deviceId": selected_device,
    "dischargeAllowed": job.get("dischargeAllowed", True),
    # Carry the pool origin so the peer still sees an llm-pool job after
    # the envelope is rewritten to the destination runtime.
    **({"llmPoolAlias": "llm"} if normalize_text(forwarded_job.get("llmPoolAlias")).lower() == "llm" else {}),
    **({"poolOrigin": pool_origin} if (pool_origin := normalize_text(
      forwarded_job.get("poolOrigin") or job.get("poolOrigin")) or job_pool_family(job)) else {}),
    # Carry the first-arrival stamp so the peer's wait-time standards
    # measure total queue time across hops, not time on the peer alone.
    "firstSubmittedAt": normalize_text(job.get("firstSubmittedAt")) or normalize_text(job.get("submittedAt")),
    "firstSubmittedEpoch": _coerce_epoch(job.get("firstSubmittedEpoch")) or _coerce_epoch(job.get("submittedEpoch")),
    # Preserve bounded failure-recovery history so a peer cannot bounce a
    # failed chat job back and forth forever.
    **({"failureRecovery": copy.deepcopy(job.get("failureRecovery"))}
       if isinstance(job.get("failureRecovery"), dict) else {}),
    **({"externalOverflowBackend": normalize_text(job.get("externalOverflowBackend"))}
       if normalize_text(job.get("externalOverflowBackend")) else {}),
    **({"failureFailoverBackend": normalize_text(job.get("failureFailoverBackend"))}
       if normalize_text(job.get("failureFailoverBackend")) else {}),
    **({"requestedReasoningEffort": normalize_text(job.get("requestedReasoningEffort"))}
       if normalize_text(job.get("requestedReasoningEffort")) else {}),
    "source": job.get("source") or {"hostId": "unknown"},
    **({"targetHostId": normalize_text(payload.get("targetHostId")).lower()} if normalize_text(payload.get("targetHostId")) else {}),
    "routing": {
      "originHostId": origin,
      "forwardDepth": route_forward_depth(payload) + 1,
      "visitedHosts": list(dict.fromkeys([*visited, normalize_text(state.HOST_ID)])),
      # Rehome and failure failover are deliberate rescue moves: the peer
      # must accept them even when they return to a visited host.
      **({"rehome": True}
         if normalize_text(route.get("selectionPolicy")) in {
           "latency-guideline-rehome", "failure-failover",
           "codex-overflow", "commandcode-overflow"
         }
         else {})
    }
  }
  upload_stream = payload.get("_pyac_upload_stream")
  job_source = job.get("source") if isinstance(job.get("source"), dict) else {}
  if isinstance(upload_stream, bytes):
    peer_result = peer_submit_pyac_request(
      peer_url,
      upload_stream,
      {
        "deviceId": selected_device,
        "targetHostId": normalize_text(payload.get("targetHostId")),
        "workerId": normalize_text(job_source.get("workerId")),
        "dischargeAllowed": job.get("dischargeAllowed", True),
        "routing": forwarded_payload["routing"]
      },
      timeout_ms=peer_forward_submit_timeout_ms(),
      retry_seconds=peer_forward_submit_retry_seconds()
    )
  else:
    peer_result = peer_submit_request_json(
      peer_url,
      forwarded_payload,
      timeout_ms=peer_forward_submit_timeout_ms(),
      retry_seconds=peer_forward_submit_retry_seconds()
    )
  peer_job_id = normalize_text(peer_result.get("remoteJobId"))
  if not peer_result.get("accepted") or not peer_job_id:
    return {
      "accepted": False,
      "error": peer_result.get("error") or "peer rejected forwarded job",
      "peerHostId": selected.get("hostId")
    }
  if peer_result.get("replayed") and peer_result.get("forwarded"):
    return {
      "accepted": False,
      "error": "peer returned an existing forwarded proxy; refusing forwarding cycle",
      "peerHostId": selected.get("hostId")
    }
  job["status"] = "running"
  job["message"] = f"forwarded to {selected.get('hostId')}"
  job["forwarded"] = True
  # Remember the origin's own runtime placement so failure recovery can
  # re-dispatch locally without inheriting the peer's model/device pin.
  job.setdefault("preForwardResolvedModel", job.get("resolvedModel") or "")
  job.setdefault("preForwardDeviceId", job.get("deviceId") or "")
  job["peerUrl"] = peer_url
  job["peerJobId"] = peer_job_id
  job["executionHostId"] = normalize_text(selected.get("hostId"))
  job["deviceId"] = selected_device
  if normalize_text(selected.get("resolvedModel")):
    job["resolvedModel"] = normalize_text(selected.get("resolvedModel"))
  job["route"] = {
    "forwarded": True,
    "originHostId": origin,
    "executionHostId": normalize_text(selected.get("hostId")),
    "deviceId": selected_device,
    **({"resolvedModel": normalize_text(selected.get("resolvedModel"))} if normalize_text(selected.get("resolvedModel")) else {}),
    "score": int(selected.get("score") or 0),
    "reason": selected.get("reason") or "peer selected",
    "selectionPolicy": route.get("selectionPolicy") or "capacity-score"
  }
  with _LOCK:
    persist_durable_job(job)
    _JOBS[job["remoteJobId"]] = job
    _JOB_STATUS_EVENTS[job["remoteJobId"]] = threading.Event()
    _ACTIVE_FORWARDED_JOB_IDS.add(job["remoteJobId"])
  return {
    "accepted": True,
    "remoteJobId": job["remoteJobId"],
    "forwarded": True,
    "priority": job_priority(job),
    "executionHostId": job["executionHostId"],
    "route": job["route"],
    "source": job.get("source") or {"hostId": "unknown"}
  }


def decode_vliw_pack_payload(job_spec: Dict[str, Any]) -> bytes:
  payload = job_spec.get("payload") if isinstance(job_spec, dict) else None
  if not isinstance(payload, dict):
    raise ValueError("pyac-pack-execute jobSpec.payload must be map")
  reference = normalize_text(payload.get("packFile"))
  if reference:
    pack = pyac_wire.read_persisted_pack(pya_loading_dir(), reference)
    return validate_vliw_pack_bytes(pack)
  encoded = normalize_text(payload.get("packBase64"))
  if not encoded:
    raise ValueError("pyac-pack-execute payload.packBase64 is required")
  if len(encoded) > ((MAX_VLIW_PACK_BYTES + 2) // 3) * 4:
    raise ValueError("PyAC pack exceeds the VLIW protocol byte-length limit")
  try:
    pack = base64.b64decode(encoded, validate=True)
  except (binascii.Error, ValueError) as err:
    raise ValueError(f"PyAC pack base64 is invalid: {normalize_text(err)}") from err
  if len(pack) > MAX_VLIW_PACK_BYTES:
    raise ValueError("PyAC pack exceeds the VLIW protocol byte-length limit")
  return validate_vliw_pack_bytes(pack)


def validate_vliw_pack_bytes(pack: bytes) -> bytes:
  if len(pack) < VLIW_PACK_HEADER_BYTES or pack[:8] != b"PYACVLIW":
    raise ValueError("PyAC pack has an invalid or truncated header")
  version = int.from_bytes(pack[8:10], "little")
  word_bits = int.from_bytes(pack[10:12], "little")
  words_per_codelet = int.from_bytes(pack[12:14], "little")
  header_bytes = int.from_bytes(pack[14:16], "little")
  codelet_count = int.from_bytes(pack[16:20], "little")
  codelet_bytes = int.from_bytes(pack[20:24], "little")
  total_bytes = int.from_bytes(pack[24:28], "little")
  reserved = int.from_bytes(pack[28:32], "little")
  if (version, word_bits, words_per_codelet, header_bytes, codelet_bytes, reserved) != (1, 16, 16, 32, 32, 0):
    raise ValueError("PyAC pack declares an unsupported VLIW layout")
  expected_bytes = VLIW_PACK_HEADER_BYTES + codelet_count * VLIW_PACK_CODELET_BYTES
  if codelet_count == 0 or total_bytes != expected_bytes or len(pack) != expected_bytes:
    raise ValueError("PyAC pack header length does not match its codelet payload")
  return pack


def vliw_runtime_url(runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
  entry = (runtime_registry or state.RUNTIME_REGISTRY).get("vliw") or {}
  configured = normalize_text(os.environ.get("GPU_HOUSEKEEPER_VLIW_RUNTIME_URL"))
  return (configured or normalize_text(entry.get("runtimeUrl")) or "http://pyac-vliw-runtime:18887").rstrip("/")


def request_vliw_runtime_json(
  pathname: str,
  payload: Optional[Dict[str, Any]] = None,
  timeout_sec: int = 1800,
  runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None
) -> Dict[str, Any]:
  url = f"{vliw_runtime_url(runtime_registry)}/{pathname.lstrip('/')}"
  data = None if payload is None else json.dumps(payload).encode("utf-8")
  request = Request(url, data=data, headers={"Content-Type": "application/json"})
  if payload is None:
    request.get_method = lambda: "GET"
  try:
    with urlopen(request, timeout=max(1, timeout_sec)) as response:
      raw = response.read().decode("utf-8")
  except HTTPError as err:
    try:
      detail = err.read().decode("utf-8")
    except Exception:
      detail = str(err)
    raise RuntimeError(f"Rust VLIW runtime request failed {err.code}: {detail}") from err
  except (URLError, TimeoutError, socket.timeout, OSError) as err:
    raise RuntimeError(f"Rust VLIW runtime request failed: {normalize_text(err)}") from err
  try:
    result = json.loads(raw or "{}")
  except json.JSONDecodeError as err:
    raise RuntimeError(f"Rust VLIW runtime returned invalid JSON: {normalize_text(err)}") from err
  if not isinstance(result, dict):
    raise RuntimeError("Rust VLIW runtime returned a non-map result")
  return result


def request_vliw_runtime_pack(
  pathname: str,
  pack: bytes,
  job_id: str,
  timeout_sec: int = 1800,
  runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None
) -> Dict[str, Any]:
  url = f"{vliw_runtime_url(runtime_registry)}/{pathname.lstrip('/')}"
  request = Request(url, data=pack, headers={
    "Content-Type": "application/vnd.pyac-vliw",
    "X-PyAC-Job-Id": normalize_text(job_id)
  })
  try:
    with urlopen(request, timeout=max(1, timeout_sec)) as response:
      raw = response.read().decode("utf-8")
  except HTTPError as err:
    try:
      detail = err.read().decode("utf-8")
    except Exception:
      detail = str(err)
    raise RuntimeError(f"Rust VLIW runtime request failed {err.code}: {detail}") from err
  except (URLError, TimeoutError, socket.timeout, OSError) as err:
    raise RuntimeError(f"Rust VLIW runtime request failed: {normalize_text(err)}") from err
  try:
    result = json.loads(raw or "{}")
  except json.JSONDecodeError as err:
    raise RuntimeError(f"Rust VLIW runtime returned invalid JSON: {normalize_text(err)}") from err
  if not isinstance(result, dict):
    raise RuntimeError("Rust VLIW runtime returned a non-map result")
  return result


def execute_vliw_pack_gpu(job: Dict[str, Any]) -> Dict[str, Any]:
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  pack = decode_vliw_pack_payload(job_spec)
  result = request_vliw_runtime_pack(
    "/v1/execute-pack",
    pack,
    normalize_text(job.get("remoteJobId")) or normalize_text(job.get("handleId"))
  )
  if result.get("ok") is not True or not isinstance(result.get("values"), list):
    raise RuntimeError("Rust VLIW runtime returned an invalid pack result")
  return result


def qwen4_normalized_idempotency_spec(job_spec: Any) -> Any:
  normalized = copy.deepcopy(job_spec)
  if isinstance(normalized, dict) and isinstance(normalized.get("payload"), dict):
    normalized["payload"]["model"] = "qwen4"
  return normalized


def llm_pool_request_digest(job: Dict[str, Any]) -> str:
  request = {
    "profileName": normalize_text(job.get("profileName")),
    "jobSpec": job.get("jobSpec"),
    "sessionAffinityId": normalize_text(job.get("sessionAffinityId")),
    "targetHostId": normalize_text(job.get("targetHostId")).lower(),
    "dischargeAllowed": job.get("dischargeAllowed", True),
  }
  encoded = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
  return sha256(encoded).hexdigest()


def same_submission_envelope(existing: Dict[str, Any], candidate: Dict[str, Any]) -> bool:
  runtime_matches = (
    normalize_text(existing.get("runtimeName")).lower()
    == normalize_text(candidate.get("runtimeName")).lower()
  )
  target_matches = (
    normalize_text(existing.get("targetHostId")).lower()
    == normalize_text(candidate.get("targetHostId")).lower()
  )
  if is_logical_qwen4_pool_job(existing) and is_logical_qwen4_pool_job(candidate):
    # Host-specific model tags and affinity hashes do not change a logical Qwen4 turn.
    # `runtime_matches` already pins the runtime, so any runtime advertising the
    # pool alias replays the same logical turn.
    return (
      runtime_matches
      and qwen4_normalized_idempotency_spec(existing.get("jobSpec"))
      == qwen4_normalized_idempotency_spec(candidate.get("jobSpec"))
      and target_matches
    )
  if existing.get("llmPoolAlias") == "llm" and is_logical_llm_pool_job(candidate):
    return (
      normalize_text(existing.get("llmPoolRequestDigest")) == llm_pool_request_digest(candidate)
      and target_matches
    )
  return (
    runtime_matches
    and normalize_text(existing.get("profileName")) == normalize_text(candidate.get("profileName"))
    and existing.get("jobSpec") == candidate.get("jobSpec")
    and normalize_text(existing.get("sessionAffinityId")) == normalize_text(candidate.get("sessionAffinityId"))
    and normalize_text(existing.get("modelRoutingName")) == normalize_text(candidate.get("modelRoutingName"))
    and target_matches
  )


def submit_job(
  payload: Dict[str, Any],
  runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None,
  host_id: str = "",
  source_address: str = ""
) -> Dict[str, Any]:
  handle_id = normalize_text(payload.get("handleId"))
  runtime_name = normalize_text(payload.get("runtimeName"))
  profile_name = normalize_text(payload.get("profileName"))
  target_host_value = payload.get("targetHostId")
  if target_host_value is not None and not isinstance(target_host_value, str):
    return {"accepted": False, "error": "targetHostId must be text"}
  target_host_id = normalize_text(target_host_value).lower()
  job_spec = payload.get("jobSpec")
  try:
    affinity_id = session_affinity_id(payload)
  except ValueError as err:
    return {"accepted": False, "error": normalize_text(err)}
  # Display-only tag; placement never reads it. Preserve a validated tag
  # carried over a forwarding hop, else derive it from the affinity id.
  display_tag = normalize_session_display_tag(payload.get("sessionDisplayTag")) or session_display_tag(affinity_id)

  if not handle_id or not runtime_name or not profile_name:
    return {
      "accepted": False,
      "error": "handleId, runtimeName, and profileName are required"
    }

  try:
    priority = parse_job_priority(payload.get("priority", 0))
  except ValueError as err:
    return {"accepted": False, "error": normalize_text(err)}

  if not isinstance(job_spec, (dict, str)):
    return {
      "accepted": False,
      "error": "jobSpec must be map or text"
    }

  try:
    job_resource_request({"jobSpec": job_spec})
  except RuntimeError as err:
    return {
      "accepted": False,
      "error": normalize_text(err)
    }

  runtime_lower = runtime_name.lower()
  if runtime_lower == "llm":
    if not isinstance(job_spec, dict):
      return {"accepted": False, "error": "llm jobSpec must be map"}
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "llm-chat":
      return {"accepted": False, "error": "llm jobSpec.kind must be llm-chat"}
    if not isinstance(job_spec.get("payload"), dict):
      return {"accepted": False, "error": "llm-chat jobSpec.payload must be map"}
    if "poolRequirements" in job_spec and not isinstance(job_spec.get("poolRequirements"), dict):
      return {"accepted": False, "error": "llm-chat jobSpec.poolRequirements must be map"}

  if runtime_lower == "ollama":
    if not isinstance(job_spec, dict):
      return {
        "accepted": False,
        "error": "ollama jobSpec must be map"
      }
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind not in {"ollama-generate", "ollama-chat", "ollama-ensure-model"}:
      return {
        "accepted": False,
        "error": "ollama jobSpec.kind must be ollama-generate, ollama-chat, or ollama-ensure-model"
      }
    if kind == "ollama-ensure-model" and not isinstance(job_spec.get("payload"), dict):
      return {
        "accepted": False,
        "error": "ollama-ensure-model jobSpec.payload must be map"
      }

  if runtime_lower == "strata":
    if not isinstance(job_spec, dict):
      return {
        "accepted": False,
        "error": "strata jobSpec must be map"
      }
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "strata-chat":
      return {
        "accepted": False,
        "error": "strata jobSpec.kind must be strata-chat"
      }
    if not isinstance(job_spec.get("payload"), dict):
      return {
        "accepted": False,
        "error": "strata-chat jobSpec.payload must be map"
      }

  if runtime_lower == "llama.cpp":
    if not isinstance(job_spec, dict):
      return {"accepted": False, "error": "llama.cpp jobSpec must be map"}
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "llama.cpp-chat":
      return {"accepted": False, "error": "llama.cpp jobSpec.kind must be llama.cpp-chat"}
    if not isinstance(job_spec.get("payload"), dict):
      return {"accepted": False, "error": "llama.cpp-chat jobSpec.payload must be map"}

  if runtime_lower == "glimmer":
    if not isinstance(job_spec, dict):
      return {"accepted": False, "error": "glimmer jobSpec must be map"}
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "glimmer-chat":
      return {"accepted": False, "error": "glimmer jobSpec.kind must be glimmer-chat"}
    if not isinstance(job_spec.get("payload"), dict):
      return {"accepted": False, "error": "glimmer-chat jobSpec.payload must be map"}

  if runtime_lower == "qwen4_fast":
    if not isinstance(job_spec, dict):
      return {"accepted": False, "error": "qwen4_fast jobSpec must be map"}
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "qwen4-fast-chat":
      return {"accepted": False, "error": "qwen4_fast jobSpec.kind must be qwen4-fast-chat"}
    if not isinstance(job_spec.get("payload"), dict):
      return {"accepted": False, "error": "qwen4-fast-chat jobSpec.payload must be map"}

  if runtime_lower == "comfyui":
    if not isinstance(job_spec, dict):
      return {
        "accepted": False,
        "error": "comfyui jobSpec must be map"
      }
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind not in {"comfyui-draw", "comfyui-say", "comfyui-hear", "comfyui-prompt"}:
      return {
        "accepted": False,
        "error": "comfyui jobSpec.kind must be comfyui-draw, comfyui-say, comfyui-hear, or comfyui-prompt"
      }
    prompt = job_spec.get("prompt") or job_spec.get("workflow")
    if not isinstance(prompt, dict):
      return {
        "accepted": False,
        "error": "comfyui jobSpec.prompt must be map"
      }
    # Expand simple prompt specs into full API graphs at acceptance, so a
    # forwarded job carries a graph the executing host can run as-is
    # (its housekeeper may predate prompt specs).
    if is_simple_comfyui_prompt(prompt, kind):
      try:
        job_spec["prompt"] = build_comfyui_prompt_from_spec(prompt, kind)
      except RuntimeError as err:
        return {"accepted": False, "error": normalize_text(err)}
      job_spec.pop("workflow", None)
    audio_input = job_spec.get("audioInput")
    if audio_input is not None:
      if kind != "comfyui-hear" or not isinstance(audio_input, dict):
        return {
          "accepted": False,
          "error": "comfyui jobSpec.audioInput is only valid for comfyui-hear and must be a map"
        }
      # promptPath is optional: execution auto-detects the unique
      # LoadAudio node when the template has exactly one.
      if not normalize_text(audio_input.get("dataBase64")):
        return {
          "accepted": False,
          "error": "comfyui jobSpec.audioInput.dataBase64 is required"
        }

  if runtime_lower == "katago":
    if not isinstance(job_spec, dict):
      return {
        "accepted": False,
        "error": "katago jobSpec must be map"
      }
    kind = normalize_text(job_spec.get("kind")).lower()
    allowed = {"katago-analyze", "katago-begin", "katago-discharge", "katago-restart", "katago-status"}
    if kind not in allowed:
      return {
        "accepted": False,
        "error": "katago jobSpec.kind must be katago-analyze, katago-begin, katago-discharge, katago-restart, or katago-status"
      }
    if kind == "katago-analyze" and not isinstance(job_spec.get("query"), dict):
      return {
        "accepted": False,
        "error": "katago jobSpec.query must be map"
      }

  if runtime_lower == "huggingface":
    if not isinstance(job_spec, dict):
      return {
        "accepted": False,
        "error": "huggingface jobSpec must be map"
      }
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "huggingface-generate":
      return {
        "accepted": False,
        "error": "huggingface jobSpec.kind must be huggingface-generate"
      }
    if not isinstance(job_spec.get("payload"), dict):
      return {
        "accepted": False,
        "error": "huggingface jobSpec.payload must be map"
      }

  if runtime_lower == "vliw":
    if not isinstance(job_spec, dict):
      return {"accepted": False, "error": "vliw jobSpec must be map"}
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind != "pyac-pack-execute":
      return {"accepted": False, "error": "unsupported vliw jobSpec.kind"}
    if not isinstance(job_spec.get("resourceRequest"), dict):
      return {"accepted": False, "error": "vliw jobSpec.resourceRequest must declare GPU capacity"}
    try:
      request = job_resource_request({"jobSpec": job_spec})
      if request is None:
        raise RuntimeError("resourceRequest.vramRequiredMb is required")
      decode_vliw_pack_payload(job_spec)
    except (RuntimeError, ValueError) as err:
      return {"accepted": False, "error": normalize_text(err)}

  runtime_registry = runtime_registry or state.RUNTIME_REGISTRY
  selected_host = normalize_text(host_id) or normalize_text(state.HOST_ID)
  strata_entry = runtime_registry.get("strata") or {}
  strata_aliases = normalize_model_aliases(strata_entry.get("modelAliases"))
  payload_object = job_spec.get("payload") if isinstance(job_spec, dict) and isinstance(job_spec.get("payload"), dict) else {}
  requested_model = normalize_text(payload_object.get("model"))
  alias_candidates = (profile_name.lower(), requested_model.lower())
  model_alias = next((candidate for candidate in alias_candidates if candidate in strata_aliases), "")
  if runtime_lower == "strata" and not model_alias:
    model_alias = next((candidate for candidate in alias_candidates if candidate == "qwen4"), "")
  model_routing_name = normalize_text(payload.get("modelRoutingName"))
  if model_routing_name:
    aliases = strata_model_aliases(runtime_registry.get("strata") or {}, {"model": profile_name})
    if runtime_lower != "strata" or aliases.get(model_routing_name.lower()) != profile_name:
      return {"accepted": False, "error": "modelRoutingName must name a configured alias for this exact Strata model"}
  source = normalize_job_source(payload, source_address)
  routing = payload.get("routing") if isinstance(payload.get("routing"), dict) else {}
  if not bool(routing.get("rehome")) and (
    selected_host.lower() in route_visited_hosts(payload)
    or route_forward_depth(payload) > MAX_ROUTE_FORWARD_DEPTH
  ):
    return {"accepted": False, "error": "forwarding cycle or route depth exceeded"}
  if route_forward_depth(payload) > 0 and not parse_bool_env("GPU_HOUSEKEEPER_ACCEPT_FORWARDED", True):
    return {
      "accepted": False,
      "error": "forwarded jobs are disabled on this housekeeper"
    }

  remote_job_id = f"job-{uuid.uuid4().hex[:12]}"
  now = utc_now_iso()
  job = {
    "remoteJobId": remote_job_id,
    "handleId": handle_id,
    "runtimeName": runtime_name,
    "profileName": profile_name,
    **({"modelAlias": model_alias} if model_alias else {}),
    **({"modelRoutingName": model_routing_name} if model_routing_name else {}),
    # Preserve the pool origin across forwarding: the forwarded envelope
    # is already rewritten to the destination runtime, so this is the
    # only signal that the call originated as an `llm` pool request.
    **({"llmPoolAlias": "llm"} if normalize_text(payload.get("llmPoolAlias")).lower() == "llm" else {}),
    **({"failureRecovery": payload.get("failureRecovery")}
       if isinstance(payload.get("failureRecovery"), dict) else {}),
    **({"externalOverflowBackend": normalize_text(payload.get("externalOverflowBackend"))}
       if normalize_text(payload.get("externalOverflowBackend")) else {}),
    **({"failureFailoverBackend": normalize_text(payload.get("failureFailoverBackend"))}
       if normalize_text(payload.get("failureFailoverBackend")) else {}),
    **({"requestedReasoningEffort": normalize_text(payload.get("requestedReasoningEffort"))}
       if normalize_text(payload.get("requestedReasoningEffort")) else {}),
    "priority": priority,
    "jobSpec": job_spec,
    "sessionAffinityId": affinity_id,
    "sessionDisplayTag": display_tag,
    "targetHostId": target_host_id,
    "deviceId": normalize_text(payload.get("deviceId")),
    "dischargeAllowed": payload.get("dischargeAllowed", True) is not False,
    "status": "queued",
    "message": "queued",
    "submittedAt": now,
    "submittedEpoch": time.time(),
    # First arrival anywhere: carried through forwarding so wait-time
    # standards measure total queue time, not time on this host alone.
    # Honored only on genuine forwards (forwardDepth > 0); a fresh
    # submission always starts its own clock.
    "firstSubmittedAt": (
      normalize_text(payload.get("firstSubmittedAt"))
      if route_forward_depth(payload) > 0 else ""
    ) or now,
    "firstSubmittedEpoch": (
      _coerce_epoch(payload.get("firstSubmittedEpoch"))
      if route_forward_depth(payload) > 0 else 0.0
    ) or time.time(),
    "startedEpoch": None,
    "finishedEpoch": None,
    "executionSeconds": None,
    "startedAt": "",
    "finishedAt": "",
    "source": source,
    "executionHostId": selected_host,
    "forwarded": False,
    "route": {
      "forwarded": False,
      "originHostId": selected_host,
      "executionHostId": selected_host,
      "reason": "local candidate"
    }
  }

  pool_origin = normalize_text(payload.get("poolOrigin")).lower()
  if pool_origin not in {"glimmer", "qwen4", "llm"}:
    pool_origin = job_pool_family(job)
  if pool_origin:
    # Immutable admission-time pool identity; all later rewrites copy it.
    job["poolOrigin"] = pool_origin
  if not normalize_text(job.get("requestedReasoningEffort")):
    requested_effort = job_reasoning_effort(job)
    if requested_effort:
      job["requestedReasoningEffort"] = requested_effort

  # Preserve the inbound path separately from the mutable placement report.
  if isinstance(payload.get("routing"), dict):
    job["routing"] = {
      "originHostId": normalize_text(payload["routing"].get("originHostId")),
      "forwardDepth": route_forward_depth(payload), "visitedHosts": route_visited_hosts(payload)
    }
  pin = host_strata_model_target(job) or host_glimmer_model_target(job)
  if pin and not target_host_id:
    job["targetHostId"] = target_host_id = pin
    payload = {**payload, "targetHostId": pin}

  with _SUBMISSION_LOCK:
    with _LOCK:
      existing = next(
        (item for item in _JOBS.values() if normalize_text(item.get("handleId")) == handle_id),
        None
      )
      if existing:
        same_envelope = same_submission_envelope(existing, job)
        if not same_envelope:
          return {
            "accepted": False,
            "error": "handleId is already registered with different job content"
          }
        return {
          "remoteJobId": existing["remoteJobId"],
          "accepted": True,
          "forwarded": bool(existing.get("forwarded", False)),
          "priority": job_priority(existing),
          "executionHostId": normalize_text(existing.get("executionHostId")),
          "route": existing.get("route") or {},
          "source": existing.get("source") or {"hostId": "unknown"},
          "replayed": True
        }
    route_started = time.monotonic()
    qwen4_pool_job = is_logical_qwen4_pool_job(job)
    llm_pool_job = is_logical_llm_pool_job(job)
    llm_pool_digest = llm_pool_request_digest(job) if llm_pool_job else ""
    if runtime_name == "codex-overflow":
      # A forwarded external-overflow job: only a host holding the Codex
      # credentials may accept it, and it runs locally on the non-GPU
      # codex gate without any GPU routing.
      if not codex_auth_available():
        return {
          "accepted": False,
          "error": "this host has no Codex credentials for external overflow"
        }
      job["deviceId"] = "codex-overflow"
      if isinstance(job.get("jobSpec"), dict):
        job["jobSpec"] = {**job["jobSpec"], "kind": "codex-overflow-chat"}
      route = {
        "selected": {"hostId": selected_host, "deviceId": "codex-overflow",
                     "available": True, "immediate": True, "routePriority": 0},
        "candidates": [], "forwarded": False,
        "selectionPolicy": "codex-overflow",
        "reason": "forwarded to the Codex-credential host for external overflow"
      }
    elif runtime_name == "commandcode":
      # A forwarded CommandCode overflow job: only a host holding the API key
      # may accept it, and it runs locally on the non-GPU external gate.
      if not commandcode_enabled():
        return {
          "accepted": False,
          "error": "this host has no CommandCode credentials for external overflow"
        }
      job["deviceId"] = "commandcode"
      job["externalOverflowed"] = True
      if external_overflow_uses_effort_models(job):
        job["externalOverflowBackend"] = "commandcode"
      else:
        job.pop("externalOverflowBackend", None)
      if isinstance(job.get("jobSpec"), dict):
        job["jobSpec"] = {**job["jobSpec"], "kind": "commandcode-chat"}
      route = {
        "selected": {"hostId": selected_host, "deviceId": "commandcode",
                     "available": True, "immediate": True, "routePriority": 0},
        "candidates": [], "forwarded": False,
        "selectionPolicy": "commandcode-overflow",
        "reason": "forwarded to the CommandCode-capable host for external overflow"
      }
    elif dispatch_paused() and target_host_id in {"", selected_host}:
      if llm_pool_job:
        local_route = select_llm_pool_route(
          {**payload, "targetHostId": selected_host}, job, runtime_registry, selected_host
        )
        route = (
          {**local_route, "reason": "Housekeeper is paused for a soft restart; accepted work stays queued locally", "selectionPolicy": "maintenance-queue"}
          if local_route.get("selected")
          else select_route(payload, job, runtime_registry, selected_host)
        )
      else:
        local = local_route_state(job, runtime_registry, selected_host)
        route = {
          "selected": local if local.get("available") else None,
          "candidates": [local],
          "forwarded": False,
          "reason": "Housekeeper is paused for a soft restart; accepted work stays queued locally",
          "selectionPolicy": "maintenance-queue"
        }
        if not local.get("available"):
          route = select_route(payload, job, runtime_registry, selected_host)
    else:
      route = select_route(payload, job, runtime_registry, selected_host)
    if not route.get("selected") and route.get("retryable"):
      # The blocking reason is a peer probe still in flight (for example the
      # session-affinity owner's capacity being refreshed). The probe completes
      # asynchronously and fills the route cache, so retry selection within a
      # bounded budget instead of failing the turn outright.
      retry_deadline = time.monotonic() + _ROUTE_RETRY_BUDGET_SEC
    while not route.get("selected") and route.get("retryable") and time.monotonic() < retry_deadline:
        time.sleep(_ROUTE_RETRY_INTERVAL_SEC)
        route = select_route(payload, job, runtime_registry, selected_host)
    if not route.get("selected") and not compaction.protected(job) and runtime_lower in {
        "llama.cpp", "glimmer", "strata", "llm"}:
      # Only retry an actual context refusal. Probe the same placement rules
      # with space reserved for a checkpoint, never with a different model.
      if any("too small for estimated prompt + output" in normalize_text(item.get("reason"))
             for item in [route, *route.get("candidates", [])]):
        job["compactHistory"] = True
        body = job_spec.get("payload") if isinstance(job_spec, dict) else None
        parts = compaction.split_history(body.get("messages")) if isinstance(body, dict) else None
        if parts:
          messages = compaction.handoff(parts, " " * (3 * compaction.SUMMARY_LIMIT))
          probe = dict(job, jobSpec=dict(job_spec, payload=dict(body, messages=messages)))
          retry = select_route(payload, probe, runtime_registry, selected_host)
          selected_runtime = (retry.get("selected") or {}).get("runtimeName") or runtime_lower
          if retry.get("selected") and selected_runtime in {"llama.cpp", "glimmer", "strata"}:
            route = retry
    if commandcode_overflow_eligible(job, route):
      # Low-tier text work overflows to free external capacity instead of
      # queueing behind GPU jobs. The local registration path below runs it
      # through execute_commandcode_job on a dedicated non-GPU gate.
      job["runtimeName"] = runtime_name = "commandcode"
      job["profileName"] = profile_name = "commandcode"
      job["deviceId"] = "commandcode"
      job["jobSpec"] = {**job["jobSpec"], "kind": "commandcode-chat"}
      route = {
        "selected": {"hostId": "commandcode", "deviceId": "commandcode",
                     "available": True, "immediate": True, "routePriority": 0},
        "candidates": [],
        "forwarded": False,
        "selectionPolicy": "commandcode-overflow",
        "reason": "low-tier job overflowed to free CommandCode capacity "
                  f"({fleet_concurrent_jobs()} concurrent jobs)",
      }
    selected = route.get("selected") or {}
    # Forwarding is best-effort per host. A definitive peer rejection (an
    # HTTP error response or an explicit accepted:false) must not fail the
    # turn while another host or an external provider remains untried, so
    # re-select excluding the failed host and try again. Transport failures
    # fall through the same way, but only after peer_submit_request_json
    # confirms by handleId that the peer did not accept the submission --
    # a peer that accepted with a lost response must not be duplicated.
    tried_forward_hosts = set()
    last_forward_error = ""
    glimmer_reserved = False

    def reselect_after_forward_failure(failed_host_id: str) -> Optional[Dict[str, Any]]:
      """Re-run selection excluding every host whose forward already failed.

      Returns the next route with a selection, or None when no untried
      option remains. Explicit host pins stay strict and are never rehomed.
      """
      tried_forward_hosts.add(normalize_text(failed_host_id).lower())
      if target_host_id:
        return None
      reselect_payload = {
        **payload,
        "routing": {
          **(payload.get("routing") if isinstance(payload.get("routing"), dict) else {}),
          "visitedHosts": list(dict.fromkeys([*route_visited_hosts(payload), *tried_forward_hosts])),
        },
      }
      next_route = select_route(reselect_payload, job, runtime_registry, selected_host)
      if not next_route.get("selected"):
        return None
      if normalize_text((next_route.get("selected") or {}).get("hostId")).lower() in tried_forward_hosts:
        return None
      return next_route

    while route.get("forwarded") and route.get("selected"):
      selected = route.get("selected") or {}
      attempt_qwen4_reserved = normalize_text(route.get("selectionPolicy")).startswith("qwen4-pool-")
      attempt_glimmer_reserved = (
        normalize_text(job.get("runtimeName")).lower() == "glimmer" and bool(selected)
      )
      if attempt_glimmer_reserved:
        reserve_glimmer_route(selected.get("hostId") or selected_host)
        glimmer_reserved = True
      try:
        result = forward_job_to_peer(payload, job, route)
      except Exception as err:
        peer_host_id = normalize_text(selected.get("hostId"))
        if peer_host_id:
          record_peer_failure(peer_host_id, normalize_text(err) or "forwarded submission failed")
        if attempt_qwen4_reserved:
          release_qwen4_route(peer_host_id)
        if attempt_glimmer_reserved:
          release_glimmer_route(peer_host_id)
          glimmer_reserved = False
        if not isinstance(err, PeerRequestError):
          # Not a peer transport/HTTP failure (e.g. malformed peer JSON):
          # fail fast rather than risk duplicating an ambiguous submission.
          return {
            "accepted": False,
            "retryable": isinstance(err, PeerRequestError) and err.retryable,
            "error": f"peer forwarding failed: {normalize_text(err) or 'unknown error'}",
            "route": {"candidates": route.get("candidates", [])}
          }
        last_forward_error = f"peer forwarding failed: {normalize_text(err) or 'unknown error'}"
        next_route = reselect_after_forward_failure(peer_host_id)
        if next_route is None:
          route = {**route, "selected": None, "forwarded": False}
          break
        route = next_route
        continue
      if result.get("accepted"):
        route_elapsed_ms = round((time.monotonic() - route_started) * 1000, 3)
        record_housekeeper_latency("route", route_elapsed_ms)
        job["route"]["routeElapsedMs"] = route_elapsed_ms
        with _LOCK:
          try:
            persist_durable_job(job)
          except Exception as persist_error:
            print(f"[gpu-housekeeper] could not persist forwarded route timing {remote_job_id}: {normalize_text(persist_error)}", flush=True)
        result["route"] = job["route"]
        if affinity_id and not qwen4_pool_job and not llm_pool_job:
          remember_session_affinity(affinity_id, normalize_text(result.get("executionHostId")) or normalize_text(selected.get("hostId")))
        return result
      # Definitive peer rejection: try another host before giving up.
      if attempt_qwen4_reserved:
        release_qwen4_route(selected.get("hostId"))
      if attempt_glimmer_reserved:
        release_glimmer_route(selected.get("hostId"))
        glimmer_reserved = False
      last_forward_error = normalize_text(result.get("error")) or "peer rejected forwarded job"
      next_route = reselect_after_forward_failure(selected.get("hostId"))
      if next_route is None:
        route = {**route, "selected": None, "forwarded": False}
        break
      route = next_route

    selected = route.get("selected") or {}
    if not selected:
      # Every GPU option failed. Fall back to an external provider before
      # failing the turn; the helpers keep their safety gates (low-tier
      # text only for free CommandCode, effort-routed text only for the
      # Codex / effort-CommandCode backends).
      if commandcode_failure_eligible(job):
        route = convert_job_to_external(job, "commandcode")
        runtime_name = "commandcode"
        profile_name = "commandcode"
        selected = route["selected"]
      elif codex_failure_eligible(job):
        if codex_auth_available():
          route = convert_job_to_external(job, "codex-overflow")
          runtime_name = "codex-overflow"
          profile_name = codex_overflow_config()["model"]
          selected = route["selected"]
        else:
          target = codex_overflow_peer_target(job)
          if target:
            forwarded_job = {
              **job,
              "runtimeName": "codex-overflow",
              "deviceId": "codex-overflow",
              "profileName": codex_overflow_config()["model"],
              "jobSpec": {
                **(job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}),
                "kind": "codex-overflow-chat",
              },
            }
            try:
              result = forward_job_to_peer(
                {"routing": job.get("routing") or {}},
                forwarded_job,
                {"selected": target, "candidates": [target], "selectionPolicy": "codex-overflow-fallback"},
              )
            except Exception as err:
              result = {"accepted": False, "error": normalize_text(err) or "codex overflow forward failed"}
            if result.get("accepted"):
              return result
            last_forward_error = normalize_text(result.get("error")) or "codex overflow peer rejected job"
      elif commandcode_effort_failure_eligible(job):
        job["externalOverflowBackend"] = "commandcode"
        route = convert_job_to_external(job, "commandcode")
        runtime_name = "commandcode"
        profile_name = "commandcode"
        selected = route["selected"]
      if not selected:
        route_elapsed_ms = round((time.monotonic() - route_started) * 1000, 3)
        record_housekeeper_latency("route", route_elapsed_ms)
        return {
          "accepted": False,
          "retryable": True,
          "error": last_forward_error or route.get("reason") or "no executable local or peer GPU target",
          "route": {"candidates": route.get("candidates", [])}
        }
    qwen4_route_reserved = normalize_text(route.get("selectionPolicy")).startswith("qwen4-pool-")
    if normalize_text(job.get("runtimeName")).lower() == "glimmer" and selected and not glimmer_reserved:
      reserve_glimmer_route(selected.get("hostId") or selected_host)
      glimmer_reserved = True
    glimmer_route_reserved = glimmer_reserved
    if llm_pool_job and runtime_name == "commandcode":
      job["llmPoolAlias"] = "llm"
      job["llmPoolRequestDigest"] = llm_pool_digest
    elif llm_pool_job:
      job = llm_pool_job_for_runtime(
        job,
        normalize_text(selected.get("runtimeName")),
        normalize_text(selected.get("resolvedModel") or selected.get("modelName"))
      )
      job["llmPoolAlias"] = "llm"
      job["llmPoolRequestDigest"] = llm_pool_digest
      profile_name = normalize_text(job.get("profileName"))
      runtime_name = normalize_text(job.get("runtimeName"))
    elif (
      qwen4_pool_job
      or normalize_text(host_strata_model_target(job)).lower() == selected_host.lower()
    ) and normalize_text(selected.get("runtimeName")).lower() == QWEN4_POOL_RUNTIME:
      # The Qwen4 pool and host pins use a llama.cpp host's exact model rather
      # than keeping a Strata envelope for a runtime the host does not manage.
      job = qwen4_pool_job_for_llama_cpp(
        job,
        normalize_text(selected.get("resolvedModel"))
        or qwen4_pool_llama_cpp_model(runtime_registry)
      )
      profile_name = normalize_text(job.get("profileName"))
      runtime_name = normalize_text(job.get("runtimeName"))
    selected_device = normalize_text(selected.get("deviceId"))
    if selected_device:
      job["deviceId"] = selected_device
    if normalize_text(selected.get("resolvedModel")):
      job["resolvedModel"] = normalize_text(selected.get("resolvedModel"))
    job["route"] = {
      "forwarded": False,
      "originHostId": selected_host,
      "executionHostId": selected_host,
      "deviceId": selected_device,
      **({"resolvedModel": normalize_text(selected.get("resolvedModel"))} if normalize_text(selected.get("resolvedModel")) else {}),
      "score": int(selected.get("score") or 0),
      "routeElapsedMs": round((time.monotonic() - route_started) * 1000, 3),
      "reason": selected.get("reason") or route.get("reason") or "local candidate",
      "selectionPolicy": route.get("selectionPolicy") or "capacity-score"
    }
    record_housekeeper_latency("route", job["route"]["routeElapsedMs"])

    with _LOCK:
      try:
        persist_durable_job(job)
      except OSError as err:
        if qwen4_route_reserved:
          release_qwen4_route(selected_host)
        if glimmer_route_reserved:
          release_glimmer_route(selected_host)
        return {
          "accepted": False,
          "error": f"could not persist accepted job: {normalize_text(err)}",
          "route": {"candidates": route.get("candidates", [])}
        }
      _JOBS[remote_job_id] = job
      _JOB_CANCEL_EVENTS[remote_job_id] = threading.Event()
      _JOB_STATUS_EVENTS[remote_job_id] = threading.Event()
      existing = _PROFILES.get(profile_name, {})
      _PROFILES[profile_name] = {
        **existing,
        "profileName": profile_name,
        "runtimeName": runtime_name,
        "loaded": bool(existing.get("loaded", False))
      }

  record_queue_transition(selected_host, "submitted")
  if affinity_id and not qwen4_pool_job and not llm_pool_job:
    remember_session_affinity(affinity_id, selected_host)

  return {
    "remoteJobId": remote_job_id,
    "accepted": True,
    "forwarded": False,
    "priority": priority,
    "executionHostId": selected_host,
    "route": job["route"],
    "source": source
  }


# In-memory replay only. Clients outside the window reconcile against the durable final result.
_JOB_CHUNKS: Dict[str, OrderedDict] = {}

# Liveness bookkeeping for the stalled-job watchdog: the monotonic time of
# the last progress signal and how many stream chunks have been published.
# Only jobs that have published at least one chunk can stall; execution
# start (capacity_ready) resets the record.
_JOB_PROGRESS: Dict[str, Dict[str, Any]] = {}


def record_job_progress(remote_job_id: str, *, chunk: bool = False) -> None:
  """Bump liveness for a running job. Caller must hold _LOCK."""
  record = _JOB_PROGRESS.setdefault(remote_job_id, {"lastProgress": time.monotonic(), "chunks": 0})
  record["lastProgress"] = time.monotonic()
  if chunk:
    record["chunks"] = int(record.get("chunks") or 0) + 1


def publish_job_chunk(remote_job_id: str, chunk: Dict[str, Any]) -> None:
  with _LOCK:
    if _JOBS.get(remote_job_id, {}).get("status") != "running":
      return
    chunks = _JOB_CHUNKS.setdefault(remote_job_id, OrderedDict())
    chunks[next(reversed(chunks), -1) + 1] = chunk
    if len(chunks) > 4096:
      chunks.popitem(last=False)
    record_job_progress(remote_job_id, chunk=True)
    event = _JOB_STATUS_EVENTS.get(remote_job_id)
    if event is not None:
      event.set()


def set_job_phase(remote_job_id: str, phase: str) -> None:
  """Record a job's lifecycle phase (preloading/inferring/streaming).

  Only advances forward: a stale writer (e.g. a late chunk after the
  terminal state) must not resurrect an older phase over a newer one.
  """
  with _LOCK:
    current = _JOBS.get(remote_job_id)
    if not current or current.get("status") in {"success", "fail", "cancelled"}:
      return
    if current.get("phase") == phase:
      return
    current["phase"] = phase
    current["phaseAt"] = utc_now_iso()


def finalize_forwarded_job(remote_job_id: str, message: str, error: Optional[Dict[str, Any]] = None) -> None:
  """Move an unrecoverable proxy to a terminal state so clients stop waiting on it."""
  with _LOCK:
    current = _JOBS.get(remote_job_id)
    if not current or current.get("status") in {"success", "fail", "cancelled"}:
      return
    current["status"] = "fail"
    current["message"] = message
    current["error"] = error or {"message": message}
    current["finishedAt"] = utc_now_iso()
    _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
    event = _JOB_STATUS_EVENTS.get(remote_job_id)
  if event is not None:
    event.set()
  print(f"[gpu-housekeeper] forwarded job {remote_job_id} failed: {message}", flush=True)
  try:
    persist_durable_job(current)
  except Exception as persist_error:
    print(f"[gpu-housekeeper] could not persist forwarded job {remote_job_id}: {normalize_text(persist_error)}", flush=True)


def expire_forwarded_job_if_stale(remote_job_id: str) -> bool:
  """Fail a proxy that outlived its lifetime bound; returns True when the peer need not be polled."""
  with _LOCK:
    job = _JOBS.get(remote_job_id)
    if not job:
      return True
    if job.get("status") in {"success", "fail", "cancelled"}:
      _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
      return True
    if not job.get("forwarded"):
      return False
    age = job_age_seconds(job)
    limit = forwarded_job_max_lifetime_seconds()
    peer_host_id = normalize_text(job.get("executionHostId"))
  if not peer_host_id or age <= limit:
    return False
  finalize_forwarded_job(
    remote_job_id,
    f"forwarded job expired after {int(age)}s without a terminal status from {peer_host_id}",
    {"message": "forwarded job expired", "executionHostId": peer_host_id, "ageSeconds": int(age)}
  )
  return True


def reset_forwarded_job_for_failure_recovery_locked(
  current: Dict[str, Any],
  peer_host_id: str,
  reason: str,
  remote_recovery: Any = None,
) -> bool:
  """Turn a failed forwarded chat proxy back into a local queued job.

  Caller holds _LOCK. Returns False when the job is not recoverable or the
  bounded recovery budget is exhausted, so the caller finalizes it as failed.
  """
  if not failure_recovery_eligible(current):
    return False
  recovery = current.get("failureRecovery")
  if not isinstance(recovery, dict):
    recovery = {}
    current["failureRecovery"] = recovery
  failure_recovery_remember_original(current, recovery)
  if isinstance(remote_recovery, dict):
    for key in ("failedHosts", "failedBackends"):
      remote_values = remote_recovery.get(key)
      if not isinstance(remote_values, list):
        continue
      local_values = recovery.setdefault(key, [])
      for value in remote_values:
        normalized = normalize_text(value).lower()
        if normalized and normalized not in local_values:
          local_values.append(normalized)
    try:
      remote_attempts = int(remote_recovery.get("attempts") or 0)
    except (TypeError, ValueError):
      remote_attempts = 0
    if remote_attempts > int(recovery.get("attempts") or 0):
      recovery["attempts"] = remote_attempts
    try:
      remote_local_retries = int(remote_recovery.get("localRetries") or 0)
    except (TypeError, ValueError):
      remote_local_retries = 0
    recovery["localRetries"] = max(
      int(recovery.get("localRetries") or 0),
      max(0, remote_local_retries)
    )
  attempts = int(recovery.get("attempts") or 0) + 1
  if attempts > FAILURE_RECOVERY_MAX_ATTEMPTS:
    return False
  recovery["attempts"] = attempts
  recovery["lastError"] = normalize_text(reason) or "forwarded job failed"
  failed_hosts = recovery.setdefault("failedHosts", [])
  failed_host = normalize_text(peer_host_id).lower()
  if failed_host and failed_host not in failed_hosts:
    failed_hosts.append(failed_host)
  # The origin is reclaiming the job; it may route to its own runtime again.
  # Peer-side failover still excludes the origin via routing.visitedHosts.
  local_host = normalize_text(state.HOST_ID).lower()
  if local_host in failed_hosts:
    failed_hosts.remove(local_host)
  # Restore the origin's own runtime identity before re-dispatching locally.
  original = recovery.get("original") if isinstance(recovery.get("original"), dict) else {}
  for key in ("runtimeName", "profileName"):
    if key in original:
      current[key] = original[key]
  current["forwarded"] = False
  current["peerJobId"] = ""
  current["peerUrl"] = ""
  current["peerFailureCount"] = 0
  current["status"] = "queued"
  current["message"] = (
    f"recovering after forwarded failure on {normalize_text(peer_host_id)}: "
    f"{normalize_text(reason)[:160]}"
  )
  current["result"] = None
  current["error"] = None
  current["startedAt"] = ""
  current["startedEpoch"] = None
  current["finishedAt"] = ""
  current["finishedEpoch"] = None
  current["executionSeconds"] = None
  if "preForwardResolvedModel" in current:
    restored_resolved_model = normalize_text(current.get("preForwardResolvedModel"))
    if restored_resolved_model:
      current["resolvedModel"] = restored_resolved_model
    else:
      current.pop("resolvedModel", None)
  current["deviceId"] = normalize_text(current.get("preForwardDeviceId")) if "preForwardDeviceId" in current else ""
  current["route"] = {}
  current["executionHostId"] = normalize_text(state.HOST_ID).lower()
  current.pop("failureFailoverBackend", None)
  current["failureRecovery"] = recovery
  event = _JOB_STATUS_EVENTS.get(normalize_text(current.get("remoteJobId")))
  if event is not None:
    event.set()
  return True


def refresh_forwarded_job(remote_job_id: str, wait_timeout_ms: int = 0, after: Optional[int] = None) -> Optional[list]:
  local_host_id = normalize_text(state.HOST_ID).lower()
  with _LOCK:
    job = _JOBS.get(remote_job_id)
    if not job or not job.get("forwarded") or job.get("status") in {"success", "fail", "cancelled"}:
      return
    peer_url = normalize_text(job.get("peerUrl"))
    peer_job_id = normalize_text(job.get("peerJobId"))
    peer_host_id = normalize_text(job.get("executionHostId"))
  if not peer_url or not peer_job_id:
    # A proxy that never reached a peer is retried by the submit path, not by status reads.
    return
  if expire_forwarded_job_if_stale(remote_job_id):
    return
  if peer_is_quarantined(peer_host_id):
    # The health monitor already established the peer is unavailable; a second
    # failing poll per client would only add load to a host that is struggling.
    health_state = peer_health_snapshot().get(normalize_text(peer_host_id).lower(), {})
    with _LOCK:
      current = _JOBS.get(remote_job_id)
      if not current or current.get("status") in {"success", "fail", "cancelled"}:
        return
      current["message"] = (
        f"forwarded job status deferred: peer {peer_host_id} unavailable "
        f"(retry in {health_state.get('retryInSeconds', 0)}s)"
      )
    return
  try:
    if wait_timeout_ms > 0 or after is not None:
      try:
        cursor = f"&after={after}" if after is not None else ""
        remote = peer_request_json(
          peer_url,
          f"/job/{peer_job_id}/wait?timeoutMs={int(wait_timeout_ms)}{cursor}",
          timeout_ms=min(30000, int(wait_timeout_ms) + 1000)
        )
      except PeerRequestError as err:
        if err.status_code != 404:
          raise
        # Older peers keep the same status contract; poll them in short bounded intervals.
        deadline = time.monotonic() + max(0.0, wait_timeout_ms / 1000.0)
        remote = {}
        while True:
          remote = peer_request_json(peer_url, f"/job/{peer_job_id}", timeout_ms=min(1000, peer_timeout_ms()))
          if normalize_text(remote.get("status")).lower() in {"success", "fail", "cancelled"} or time.monotonic() >= deadline:
            break
          time.sleep(min(0.15, max(0.0, deadline - time.monotonic())))
    else:
      remote = peer_request_json(peer_url, f"/job/{peer_job_id}", timeout_ms=peer_timeout_ms())
    remote_points_back = (
      normalize_text(remote.get("peerJobId")) == remote_job_id
      or (
        bool(remote.get("forwarded"))
        and normalize_text(remote.get("executionHostId")).lower() == local_host_id
      )
    )
    if remote_points_back:
      # A proxy whose peer job points back to it is a forwarding cycle.
      # Break it only on the execution side so the origin proxy stays the
      # client's waiter and both hosts cannot reclaim the same turn.
      cycle_reclaimed = False
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if current and bool(current.get("forwarded", False)):
          routing = current.get("routing") if isinstance(current.get("routing"), dict) else {}
          route = current.get("route") if isinstance(current.get("route"), dict) else {}
          source = current.get("source") if isinstance(current.get("source"), dict) else {}
          origin_host = (
            normalize_text(routing.get("originHostId")).lower()
            or normalize_text(route.get("originHostId")).lower()
            or normalize_text(source.get("hostId")).lower()
          )
          if origin_host != local_host_id:
            current["forwarded"] = False
            current["status"] = "queued"
            current["peerJobId"] = ""
            current["peerUrl"] = ""
            current["peerFailureCount"] = 0
            current["startedAt"] = ""
            current["startedEpoch"] = None
            current["finishedAt"] = ""
            current["finishedEpoch"] = None
            current["result"] = None
            current["error"] = None
            current["executionSeconds"] = None
            current["deviceId"] = ""
            current["route"] = {}
            current["executionHostId"] = local_host_id
            current["message"] = f"reclaimed from forwarding cycle with {peer_host_id}; re-queued locally"
            _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
            try:
              persist_durable_job(current)
            except Exception as persist_error:
              print(
                f"[gpu-housekeeper] could not persist cycle-reclaimed job {remote_job_id}: "
                f"{normalize_text(persist_error)}",
                flush=True
              )
            cycle_reclaimed = True
      if cycle_reclaimed:
        print(
          f"[gpu-housekeeper] reclaimed execution-side job {remote_job_id} from "
          f"forwarding cycle with {peer_host_id}",
          flush=True
        )
        start_registered_job(remote_job_id, state.RUNTIME_REGISTRY)
        return
    # Job-status reads are job-scoped; placement health comes from peer probes.
    recovered_forward = False
    with _LOCK:
      current = _JOBS.get(remote_job_id)
      if not current or not current.get("forwarded", False):
        return
      status = normalize_text(remote.get("status")).lower()
      if current.get("status") in {"success", "fail", "cancelled"}:
        _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
        return
      if status in {"success", "fail", "cancelled"}:
        _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
      if (
        status == "fail"
        and reset_forwarded_job_for_failure_recovery_locked(
          current,
          peer_host_id,
          normalize_text(remote.get("message")) or "forwarded peer job failed",
          remote.get("failureRecovery"),
        )
      ):
        recovered_forward = True
        current["peerFailureCount"] = 0
        try:
          persist_durable_job(current)
        except Exception as persist_error:
          print(
            f"[gpu-housekeeper] could not persist recovered forwarded job {remote_job_id}: "
            f"{normalize_text(persist_error)}",
            flush=True
          )
        print(
          f"[gpu-housekeeper] requeued forwarded job {remote_job_id} after peer failure on {peer_host_id}",
          flush=True
        )
      chunks = remote.get("chunks") if after is not None and isinstance(remote.get("chunks"), list) else None
      if chunks and status == current.get("status") and status == "running":
        current["peerFailureCount"] = 0
        return chunks  # Do not fsync the entire job for every token.
      if status in {"queued", "running", "success", "fail", "cancelled"} and not recovered_forward:
        current["status"] = status
      if not recovered_forward:
        current["message"] = normalize_text(remote.get("message")) or current.get("message") or "forwarded"
        current["result"] = remote.get("result")
        current["error"] = remote.get("error")
        current["startedAt"] = remote.get("startedAt") or current.get("startedAt", "")
        current["finishedAt"] = remote.get("finishedAt") or current.get("finishedAt", "")
        current["startedEpoch"] = remote.get("startedEpoch") or current.get("startedEpoch")
        current["finishedEpoch"] = remote.get("finishedEpoch") or current.get("finishedEpoch")
        remote_timings = remote.get("timings") if isinstance(remote.get("timings"), dict) else {}
        remote_runtime_ms = remote_timings.get("runtimeMs")
        try:
          current["executionSeconds"] = max(0.0, float(remote_runtime_ms) / 1000) if remote_runtime_ms is not None else current.get("executionSeconds")
        except (TypeError, ValueError):
          pass
        current["peerFailureCount"] = 0
        try:
          persist_durable_job(current)
        except Exception as persist_error:
          print(f"[gpu-housekeeper] could not persist forwarded job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
      if not recovered_forward:
        return chunks
    if recovered_forward:
      start_registered_job(remote_job_id, state.RUNTIME_REGISTRY)
      return
  except Exception as err:
    peer_host_id = normalize_text(job.get("executionHostId"))
    missing = isinstance(err, PeerRequestError) and err.status_code == 404
    with _LOCK:
      current = _JOBS.get(remote_job_id)
      if not current or not current.get("forwarded", False):
        return
      failures = int(current.get("peerFailureCount") or 0) + 1
      current["peerFailureCount"] = failures
      current["message"] = f"forwarded job status unavailable: {normalize_text(err) or 'peer request failed'}"
      age = job_age_seconds(current)
      lost = missing and age > forwarded_job_missing_grace_seconds()
      reclaimed = False
      if not lost and failures >= peer_failure_limit() and age > forwarded_job_missing_grace_seconds():
        # The peer is unreachable (not merely missing the job): reclaim
        # the proxy into the local queue so the rehome/overflow sweeps
        # can relocate it instead of retrying a down host forever.
        current["forwarded"] = False
        current["status"] = "queued"
        current["peerJobId"] = ""
        current["peerUrl"] = ""
        current["peerFailureCount"] = 0
        current["startedAt"] = ""
        current["startedEpoch"] = None
        # Drop the peer's device pin and stale route: re-dispatching with
        # e.g. deviceId "apple0" on an NVIDIA host fails immediately.
        current["deviceId"] = ""
        current["route"] = {}
        current["executionHostId"] = local_host_id
        current["message"] = f"reclaimed from unavailable peer {peer_host_id}; re-queued locally"
        _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
        try:
          persist_durable_job(current)
        except Exception as persist_error:
          print(f"[gpu-housekeeper] could not persist reclaimed job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
        print(
          f"[gpu-housekeeper] reclaimed forwarded job {remote_job_id} from unavailable peer {peer_host_id}",
          flush=True
        )
        reclaimed = True
      else:
        terminal = lost or (not peer_host_id and failures >= peer_failure_limit())
        if not terminal:
          try:
            persist_durable_job(current)
          except Exception as persist_error:
            print(f"[gpu-housekeeper] could not persist forwarded job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
          return
        lost_message = (
          f"peer {peer_host_id} no longer has job {normalize_text(job.get('peerJobId')) or remote_job_id}; "
          "the execution host lost it, most likely because its Housekeeper restarted"
        )
        unavailable_message = current["message"]
        if reset_forwarded_job_for_failure_recovery_locked(
          current,
          peer_host_id,
          lost_message if lost else unavailable_message,
          None,
        ):
          _ACTIVE_FORWARDED_JOB_IDS.discard(remote_job_id)
          try:
            persist_durable_job(current)
          except Exception as persist_error:
            print(f"[gpu-housekeeper] could not persist recovered lost job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
          print(
            f"[gpu-housekeeper] requeued forwarded job {remote_job_id} after losing it on {peer_host_id}",
            flush=True
          )
          reclaimed = True
    if reclaimed:
      # Forwarded jobs have no worker thread; without one the rehome
      # event nobody waits on and the job would sit queued forever.
      start_registered_job(remote_job_id, state.RUNTIME_REGISTRY)
      return
    finalize_forwarded_job(
      remote_job_id,
      lost_message if lost else unavailable_message,
      {"message": "forwarded job lost on execution host", "executionHostId": peer_host_id, "ageSeconds": int(age)}
      if lost else {"message": unavailable_message}
    )


def run_forwarded_job_watchdog_once() -> List[str]:
  """Reconcile active proxies with their peers so no forwarded job waits forever.

  Proxies are polled through a bounded pool: peers already serialise their own work,
  so an unbounded burst would only add load to the slowest host.
  """
  with _LOCK:
    active = sorted(_ACTIVE_FORWARDED_JOB_IDS)
  if not active:
    return []
  polled: List[str] = []
  polled_lock = threading.Lock()

  def poll(remote_job_id: str) -> None:
    try:
      refresh_forwarded_job(remote_job_id)
      with polled_lock:
        polled.append(remote_job_id)
    except Exception as err:
      print(f"[gpu-housekeeper] forwarded job watchdog failed for {remote_job_id}: {normalize_text(err)}", flush=True)

  with ThreadPoolExecutor(
    max_workers=min(DEFAULT_FORWARDED_JOB_WATCHDOG_CONCURRENCY, len(active)),
    thread_name_prefix="gpu-forwarded-watchdog"
  ) as pool:
    list(pool.map(poll, active))
  return polled


def forwarded_job_watchdog_loop() -> None:
  while True:
    try:
      run_forwarded_job_watchdog_once()
    except Exception as err:
      print(f"[gpu-housekeeper] forwarded job watchdog error: {normalize_text(err)}", flush=True)
    time.sleep(forwarded_job_watchdog_interval_seconds())


def stalled_job_watchdog_interval_seconds() -> int:
  return _env_seconds(
    "GPU_HOUSEKEEPER_STALLED_JOB_WATCHDOG_INTERVAL_SEC",
    DEFAULT_STALLED_JOB_WATCHDOG_INTERVAL_SECONDS,
    minimum=1,
    maximum=300
  )


def stalled_job_limits(job: Dict[str, Any]) -> tuple[Optional[int], int]:
  """Return (stall_seconds, max_seconds); stall_seconds None disables stall detection."""
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  kind = normalize_text(job_spec.get("kind")).lower()
  if runtime_name == "comfyui" or kind.startswith("comfyui"):
    # Renders publish no chunks and legitimately run for hours.
    return None, _env_seconds(
      "GPU_HOUSEKEEPER_COMFYUI_JOB_MAX_SECONDS",
      DEFAULT_COMFYUI_JOB_MAX_SECONDS,
      minimum=0,
      maximum=24 * 60 * 60
    )
  return (
    _env_seconds("GPU_HOUSEKEEPER_JOB_STALL_SECONDS", DEFAULT_JOB_STALL_SECONDS, minimum=0, maximum=24 * 60 * 60),
    _env_seconds("GPU_HOUSEKEEPER_JOB_MAX_SECONDS", DEFAULT_JOB_MAX_SECONDS, minimum=0, maximum=24 * 60 * 60)
  )


def run_stalled_job_watchdog_once() -> List[str]:
  """Cancel local running jobs that stopped streaming or overran their bound.

  Forwarded jobs are owned by the execution host's own sweep. Cancellation
  goes through cancel_job, so the in-flight runtime request is aborted the
  same way as an operator cancel.
  """
  now = time.monotonic()
  wall = time.time()
  targets: List[str] = []
  with _LOCK:
    for remote_job_id, job in list(_JOBS.items()):
      if normalize_text(job.get("status")).lower() != "running":
        continue
      if job.get("forwarded") or job.get("cancelRequested"):
        continue
      stall_seconds, max_seconds = stalled_job_limits(job)
      progress = _JOB_PROGRESS.get(remote_job_id)
      reason = ""
      if (
        stall_seconds
        and progress
        and int(progress.get("chunks") or 0) > 0
        and now - float(progress.get("lastProgress") or 0) >= stall_seconds
      ):
        reason = (
          f"no streaming progress for {int(now - float(progress.get('lastProgress') or 0))}s "
          f"(stall limit {stall_seconds}s)"
        )
      elif max_seconds and job.get("startedEpoch"):
        age = wall - float(job.get("startedEpoch") or 0)
        if age >= max_seconds:
          reason = f"running for {int(age)}s exceeds job limit {max_seconds}s"
      if reason:
        job["watchdogCancel"] = reason
        targets.append(remote_job_id)
    # Drop liveness records for jobs that have left the running state.
    for remote_job_id in [key for key in _JOB_PROGRESS if normalize_text(_JOBS.get(key, {}).get("status")).lower() != "running"]:
      _JOB_PROGRESS.pop(remote_job_id, None)
  for remote_job_id in targets:
    if cancel_job({"remoteJobId": remote_job_id}).get("accepted"):
      print(
        f"[gpu-housekeeper] stalled-job watchdog cancelled {remote_job_id}: "
        f"{normalize_text(_JOBS.get(remote_job_id, {}).get('watchdogCancel'))}",
        flush=True,
      )
  return targets


def stalled_job_watchdog_loop() -> None:
  while True:
    try:
      run_stalled_job_watchdog_once()
    except Exception as err:
      print(f"[gpu-housekeeper] stalled-job watchdog error: {normalize_text(err)}", flush=True)
    time.sleep(stalled_job_watchdog_interval_seconds())


def job_status(remote_job_id: str, *, refresh: bool = True) -> Optional[Dict[str, Any]]:
  if refresh:
    refresh_forwarded_job(remote_job_id)
  with _LOCK:
    job = _JOBS.get(remote_job_id)
  if not job:
    try:
      archived = read_durable_job(durable_job_archive_path(remote_job_id))
    except ValueError:
      archived = None
    if not archived or normalize_text(archived.get("status")).lower() not in {"success", "fail", "cancelled"}:
      return None
    job = archived
  return {
    "remoteJobId": job.get("remoteJobId") or remote_job_id,
    "handleId": job.get("handleId") or "",
    "runtimeName": job.get("runtimeName") or "",
    "profileName": job.get("profileName") or "",
    "priority": job_priority(job),
    "status": job.get("status") or "queued",
    "phase": job.get("phase") or "",
    "phaseAt": job.get("phaseAt") or "",
    "resolvedModel": job.get("resolvedModel") or (job.get("route") or {}).get("resolvedModel") or "",
    "message": job.get("message") or "",
    "result": job.get("result"),
    "error": job.get("error"),
    "submittedAt": job.get("submittedAt") or "",
    "firstSubmittedAt": job.get("firstSubmittedAt") or job.get("submittedAt") or "",
    "startedAt": job.get("startedAt") or "",
    "finishedAt": job.get("finishedAt") or "",
    "timings": {
      "routeMs": (job.get("route") or {}).get("routeElapsedMs"),
      "queueWaitMs": round(max(0.0, (float(job.get("startedEpoch") or 0) - job_first_arrival_epoch(job)) * 1000), 3)
      if job.get("startedEpoch") and job_first_arrival_epoch(job) > 0 else None,
      "runtimeMs": round(float(job.get("executionSeconds") or 0) * 1000, 3)
      if job.get("executionSeconds") else None
    },
    "executionHostId": job.get("executionHostId") or "",
    "deviceId": job.get("deviceId") or "",
    "source": job.get("source") or {"hostId": "unknown"},
    "route": job.get("route") or {},
    **({"failureRecovery": copy.deepcopy(job.get("failureRecovery"))}
       if isinstance(job.get("failureRecovery"), dict) else {}),
    "forwarded": bool(job.get("forwarded", False)),
    "snapshotRestore": job.get("snapshotRestore")
  }


def wait_job_status(remote_job_id: str, timeout_ms: int = 20000, after: Optional[int] = None) -> Optional[Dict[str, Any]]:
  timeout = max(0, min(25000, int(timeout_ms)))
  deadline = time.monotonic() + timeout / 1000.0
  chunks = None
  while True:
    # Capture the wakeup and cursor under the same lock as the producer.
    with _LOCK:
      job = _JOBS.get(remote_job_id)
      if not job:
        break
      forwarded = job.get("forwarded")
      terminal = job.get("status") in {"success", "fail", "cancelled"}
      if not forwarded:
        window = _JOB_CHUNKS.get(remote_job_id)
        if after is not None and window and after in window:
          chunks = [window[i] for i in range(after, next(reversed(window)) + 1)]
          break
      if not terminal and not forwarded:
        event = _JOB_STATUS_EVENTS.get(remote_job_id)
        if event is None or event.is_set():
          event = _JOB_STATUS_EVENTS[remote_job_id] = threading.Event()
    if terminal:
      if forwarded and after is not None:
        chunks = refresh_forwarded_job(remote_job_id, 0, after)
      break
    remaining = deadline - time.monotonic()
    if forwarded:
      chunks = refresh_forwarded_job(remote_job_id, max(0, int(remaining * 1000)), after)
      break
    if remaining <= 0:
      break
    event.wait(remaining)
  status = job_status(remote_job_id, refresh=False)
  if status and chunks:
    status["chunks"] = chunks
  return status


def prioritize_job(payload: Dict[str, Any]) -> Dict[str, Any]:
  remote_job_id = normalize_text(payload.get("remoteJobId"))
  if not remote_job_id:
    return {"accepted": False, "error": "remoteJobId is required"}
  try:
    priority = parse_job_priority(payload.get("priority"))
  except ValueError as err:
    return {"accepted": False, "error": normalize_text(err)}

  with _LOCK:
    job = _JOBS.get(remote_job_id)
    if not job:
      return {"accepted": False, "error": "job not found"}
    status = normalize_text(job.get("status")).lower()
    if status in {"success", "fail", "cancelled"}:
      return {"accepted": False, "error": f"job is already {status}", "status": status}
    forwarded = bool(job.get("forwarded", False))
    peer_url = normalize_text(job.get("peerUrl"))
    peer_job_id = normalize_text(job.get("peerJobId"))
    peer_host_id = normalize_text(job.get("executionHostId"))
    device_id = execution_device_id(job)

    if not forwarded:
      if status != "queued":
        return {"accepted": False, "error": "only queued jobs can be reprioritized", "status": status}
      previous_priority = job.get("priority", 0)
      job["priority"] = priority
      try:
        persist_durable_job(job)
      except Exception as err:
        job["priority"] = previous_priority
        return {"accepted": False, "error": f"could not persist job priority: {normalize_text(err)}"}

  if forwarded:
    if not peer_url or not peer_job_id:
      return {"accepted": False, "error": "forwarded job has no peer priority route"}
    try:
      result = peer_request_json(
        peer_url,
        "/prioritize",
        {"remoteJobId": peer_job_id, "priority": priority},
        timeout_ms=peer_timeout_ms()
      )
    except Exception as err:
      if peer_host_id:
        record_peer_failure(peer_host_id, normalize_text(err) or "peer priority update failed")
      return {"accepted": False, "error": f"peer priority update failed: {normalize_text(err) or 'unknown error'}"}
    if not result.get("accepted"):
      return {"accepted": False, "error": result.get("error") or "peer rejected priority update"}
    if peer_host_id:
      record_peer_success(peer_host_id)
    with _LOCK:
      current = _JOBS.get(remote_job_id)
      if current:
        current["priority"] = priority
        try:
          persist_durable_job(current)
        except Exception as err:
          return {"accepted": False, "error": f"could not persist forwarded job priority: {normalize_text(err)}"}
  else:
    gate = execution_gate_for(device_id)
    if priority > 0:
      with _LOCK:
        current = _JOBS.get(remote_job_id) or {}
        submitted_at = normalize_text(current.get("submittedAt"))
      gate.enqueue_waiter(remote_job_id, priority, submitted_at)
      with _LOCK:
        current = _JOBS.get(remote_job_id) or {}
        finished = normalize_text(current.get("status")).lower() in {"success", "fail", "cancelled"}
      if finished:
        gate.remove_waiter(remote_job_id)
    else:
      gate.update_waiter_priority(remote_job_id, priority)

  return {
    "accepted": True,
    "remoteJobId": remote_job_id,
    "priority": priority,
    "status": status
  }


def cancel_job(payload: Dict[str, Any]) -> Dict[str, Any]:
  remote_job_id = normalize_text(payload.get("remoteJobId"))
  handle_id = normalize_text(payload.get("handleId"))
  if not remote_job_id and not handle_id:
    return {"accepted": False, "error": "remoteJobId or handleId is required"}

  with _LOCK:
    job = _JOBS.get(remote_job_id) if remote_job_id else next(
      (entry for entry in _JOBS.values() if normalize_text(entry.get("handleId")) == handle_id),
      None
    )
    if not job:
      return {"accepted": False, "error": "job not found"}
    resolved_id = normalize_text(job.get("remoteJobId"))
    status = normalize_text(job.get("status")).lower()
    if status in {"success", "fail", "cancelled"}:
      return {"accepted": True, "cancelled": status == "cancelled", "status": status, "remoteJobId": resolved_id}
    if job.get("forwarded"):
      peer_url = normalize_text(job.get("peerUrl"))
      peer_job_id = normalize_text(job.get("peerJobId"))
      peer_host_id = normalize_text(job.get("executionHostId"))
    else:
      event = _JOB_CANCEL_EVENTS.setdefault(resolved_id, threading.Event())
      previous = {key: (key in job, job.get(key)) for key in ("cancelRequested", "status", "message", "finishedAt")}
      job["cancelRequested"] = True
      if status == "queued":
        job["status"] = "cancelled"
        job["message"] = "cancelled before execution"
        job["finishedAt"] = utc_now_iso()
      else:
        job["message"] = "cancellation requested"
      try:
        persist_durable_job(job)
      except OSError as err:
        for key, (present, value) in previous.items():
          if present:
            job[key] = value
          else:
            job.pop(key, None)
        event.clear()
        return {"accepted": False, "error": f"could not persist cancellation request: {normalize_text(err)}"}
      event.set()
      return {
        "accepted": True,
        "cancelled": status == "queued",
        "status": "cancelled" if status == "queued" else "cancelling",
        "remoteJobId": resolved_id
      }

  if not peer_url or not peer_job_id:
    return {"accepted": False, "error": "forwarded job has no peer cancellation route"}
  try:
    result = peer_request_json(peer_url, "/cancel", {"remoteJobId": peer_job_id}, timeout_ms=peer_timeout_ms())
  except Exception as err:
    if peer_host_id:
      record_peer_failure(peer_host_id, normalize_text(err) or "peer cancellation failed")
    return {"accepted": False, "error": f"peer cancellation failed: {normalize_text(err) or 'unknown error'}"}
  if not result.get("accepted"):
    return {"accepted": False, "error": result.get("error") or "peer rejected cancellation"}
  with _LOCK:
    current = _JOBS.get(resolved_id)
    if current:
      current["cancelRequested"] = True
      current["message"] = "cancellation requested on execution host"
      peer_status = normalize_text(result.get("status")).lower()
      if peer_status == "cancelled":
        current["status"] = "cancelled"
        current["finishedAt"] = utc_now_iso()
        _ACTIVE_FORWARDED_JOB_IDS.discard(resolved_id)
      try:
        persist_durable_job(current)
      except OSError as err:
        print(f"[gpu-housekeeper] could not persist forwarded cancellation {resolved_id}: {normalize_text(err)}", flush=True)
  return {
    "accepted": True,
    "cancelled": bool(result.get("cancelled")),
    "status": normalize_text(result.get("status")) or "cancelling",
    "remoteJobId": resolved_id
  }


def discharge(payload: Dict[str, Any], runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
  profile_name = normalize_text(payload.get("profileName"))
  runtime_registry = runtime_registry or DEFAULT_RUNTIME_REGISTRY
  runtime_name = ""
  with _LOCK:
    if profile_name:
      if profile_name in _PROFILES:
        runtime_name = normalize_text(_PROFILES[profile_name].get("runtimeName")).lower()
        _PROFILES[profile_name]["loaded"] = False
      else:
        return {"success": True, "profileName": profile_name, "discharged": False, "reason": "profile was not resident"}
      runtime_entry = runtime_registry.get(runtime_name)
      if not runtime_entry or normalize_text(runtime_entry.get("dischargeKind")).lower() not in {"huggingface", "comfyui", "ollama", "strata", "llama.cpp", "qwen4_fast"}:
        return {"success": True, "profileName": profile_name, "discharged": False, "reason": "runtime has no provider discharge hook"}
    else:
      for name in _PROFILES:
        _PROFILES[name]["loaded"] = False
      runtime_entry = None

  if profile_name and runtime_entry:
    result = discharge_runtime(runtime_name, runtime_entry)
    return {"profileName": profile_name, "runtimeName": runtime_name, "discharged": bool(result.get("success")), **result}

  try:
    subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=2)
  except Exception:
    pass

  return {"success": True, "discharged": False, "reason": "residency flags cleared; no profile-specific runtime selected"}


def run_docker(args: List[str], timeout_sec: int = 8, input_text: Optional[str] = None) -> Dict[str, Any]:
  try:
    proc = subprocess.run(
      ["docker", *args],
      input=input_text,
      capture_output=True,
      text=True,
      timeout=max(1, timeout_sec)
    )
  except FileNotFoundError:
    return {
      "success": False,
      "status": "unavailable",
      "message": "docker CLI unavailable"
    }
  except subprocess.TimeoutExpired:
    return {
      "success": False,
      "status": "timeout",
      "message": "docker command timed out"
    }
  except OSError as err:
    status = "argument-too-long" if err.errno == errno.E2BIG else "defective"
    return {
      "success": False,
      "status": status,
      "message": f"docker command failed: {err}"
    }
  except Exception as err:
    return {
      "success": False,
      "status": "defective",
      "message": f"docker command failed: {err}"
    }

  stdout = normalize_text(proc.stdout)
  stderr = normalize_text(proc.stderr)
  if proc.returncode == 0:
    return {
      "success": True,
      "status": "ok",
      "message": stdout or "ok",
      "stdout": stdout,
      "stderr": stderr
    }

  return {
    "success": False,
    "status": "defective",
    "message": stderr or stdout or f"docker exited {proc.returncode}",
    "stdout": stdout,
    "stderr": stderr
  }


def resolve_gpu_observed(inspect_data: Dict[str, Any]) -> Optional[bool]:
  host_cfg = inspect_data.get("HostConfig") if isinstance(inspect_data, dict) else {}
  if not isinstance(host_cfg, dict):
    host_cfg = {}

  device_requests = host_cfg.get("DeviceRequests")
  if isinstance(device_requests, list):
    if len(device_requests) > 0:
      return True

  config = inspect_data.get("Config") if isinstance(inspect_data, dict) else {}
  if not isinstance(config, dict):
    config = {}

  env_list = config.get("Env")
  if isinstance(env_list, list):
    for item in env_list:
      env = normalize_text(item)
      if env.startswith("NVIDIA_VISIBLE_DEVICES="):
        value = normalize_text(env.split("=", 1)[1]).lower()
        return value not in {"", "none", "void"}
      if env.startswith("CUDA_VISIBLE_DEVICES="):
        value = normalize_text(env.split("=", 1)[1]).lower()
        return value not in {"", "-1", "none"}

  return None


def llama_cpp_launch_config(inspect_item: Any) -> Dict[str, Any]:
  """Effective cache/slot settings from a container's launch args.

  Only flags explicitly present are reported; an absent flag means the
  runtime default applies, which status consumers must not guess.
  """
  if not isinstance(inspect_item, dict):
    return {}
  # docker inspect reports the command in top-level Args, with the
  # executable itself in Config.Cmd (Config.Args is not populated).
  args = inspect_item.get("Args")
  if not isinstance(args, list):
    config = inspect_item.get("Config")
    args = config.get("Cmd") if isinstance(config, dict) else None
  if not isinstance(args, list):
    return {}
  flag_values: Dict[str, str] = {}
  index = 0
  while index < len(args):
    arg = normalize_text(args[index])
    if not arg.startswith("-"):
      index += 1
      continue
    if "=" in arg:
      name, value = arg.split("=", 1)
      flag_values[name] = value
      index += 1
    elif index + 1 < len(args) and not normalize_text(args[index + 1]).startswith("-"):
      flag_values[arg] = normalize_text(args[index + 1])
      index += 2
    else:
      flag_values[arg] = ""
      index += 1

  def _int_flag(*names: str) -> Optional[int]:
    for name in names:
      raw = flag_values.get(name)
      if raw:
        try:
          return int(raw)
        except (TypeError, ValueError):
          return None
    return None

  out: Dict[str, Any] = {}
  cache_ram = _int_flag("--cache-ram")
  if cache_ram is not None:
    out["cacheRamMb"] = cache_ram
  disk_limit = _int_flag("--cache-disk-max-size")
  if flag_values.get("--cache-disk") and disk_limit is not None:
    out["cacheDiskMb"] = disk_limit
  parallel = _int_flag("--parallel", "-np")
  if parallel is not None:
    out["parallelSlots"] = parallel
  context = _int_flag("--ctx-size", "-c")
  if context is not None:
    out["contextLength"] = context
  slot_save_path = flag_values.get("--slot-save-path")
  if slot_save_path:
    out["slotSavePath"] = slot_save_path
  for flag, key in (("--cache-type-k", "cacheTypeK"), ("--cache-type-v", "cacheTypeV")):
    if flag_values.get(flag):
      out[key] = flag_values[flag]
  return out


_LAUNCH_CONFIG_CACHE: Dict[str, tuple[float, Dict[str, Any]]] = {}
_LAUNCH_CONFIG_CACHE_TTL_SEC = 60.0


def cached_launch_config(container_name: str) -> Dict[str, Any]:
  """TTL-cached launch args for a container; {} when inspect fails.

  Launch args only change when the container is recreated, so a short
  cache keeps snapshot polls from re-inspecting on every request.
  """
  name = normalize_text(container_name)
  if not name:
    return {}
  now = time.monotonic()
  with _LOCK:
    cached = _LAUNCH_CONFIG_CACHE.get(name)
    if cached and cached[0] > now:
      return dict(cached[1])
  result = run_docker(["inspect", name], timeout_sec=5)
  config: Dict[str, Any] = {}
  if result.get("success"):
    try:
      parsed = json.loads(result.get("stdout") or "[]")
    except Exception:
      parsed = []
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
      config = llama_cpp_launch_config(parsed[0])
  with _LOCK:
    _LAUNCH_CONFIG_CACHE[name] = (now + _LAUNCH_CONFIG_CACHE_TTL_SEC, config)
  return dict(config)


def llama_cpp_launch_context_length(launch_config: Any) -> int:
  if not isinstance(launch_config, dict):
    return 0
  try:
    return max(0, int(launch_config.get("contextLength") or 0))
  except (TypeError, ValueError, OverflowError):
    return 0


def llama_cpp_context_capacity(runtime_entry: Dict[str, Any]) -> int:
  """Effective llama.cpp context: container launch args, then /props, then the
  configured default. The launch args are readable while the runtime is cold
  or loading, so a stale parallel default cannot shrink a 256k container."""
  launch_config = cached_launch_config(normalize_text(runtime_entry.get("containerName")))
  launch_context = llama_cpp_launch_context_length(launch_config)
  if launch_context > 0:
    return launch_context
  observed_context = llama_cpp_context_from_properties(
    llama_cpp_runtime_properties(runtime_entry)
  )
  if observed_context > 0:
    return observed_context
  try:
    return max(0, int(runtime_entry.get("defaultContextLength") or 0))
  except (TypeError, ValueError, OverflowError):
    return 0


def parse_runtime_status(runtime_entry: Dict[str, Any]) -> Dict[str, Any]:
  runtime_name = normalize_text(runtime_entry.get("runtimeName"))
  container_name = normalize_text(runtime_entry.get("containerName"))
  gpu_expected = bool(runtime_entry.get("gpuExpected", False))
  runtime_mode = normalize_text(runtime_entry.get("runtimeMode")).lower()

  if runtime_mode == "housekeeper-vliw":
    telemetry = parse_nvidia_smi()
    devices = telemetry.get("devices") if isinstance(telemetry, dict) else []
    available = bool(telemetry.get("available") and isinstance(devices, list) and devices)
    return {
      "runtimeName": runtime_name,
      "status": "running" if available else "stopped",
      "containerName": "",
      "runtimeMode": runtime_mode,
      "gpuExpected": True,
      "gpuObserved": available,
      "loaded": False,
      "deviceCount": len(devices) if available else 0,
      "message": "Rust VLIW Vulkan worker available" if available else "Housekeeper has no visible NVIDIA GPU device"
    }

  if runtime_mode == "kubernetes-ollama":
    try:
      cluster_status = kubernetes_runtime.runtime_status(runtime_entry)
    except Exception as err:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": False,
        "loaded": None,
        "message": normalize_text(err) or "Kubernetes Ollama status probe failed"
      }
    if cluster_status.get("status") != "running":
      return {
        "runtimeName": runtime_name,
        "status": cluster_status.get("status", "unknown"),
        "containerName": "",
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": bool(cluster_status.get("gpuObserved")),
        "loaded": None,
        **cluster_status
      }
    if cluster_status.get("gpuObserved") is not True:
      return {
        **cluster_status,
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": False,
        "loaded": None
      }
    try:
      response = request_ollama_json("/api/version", None, timeout_sec=5)
    except Exception as err:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": True,
        "loaded": None,
        "message": f"Kubernetes Ollama pod is ready but its API is unavailable: {normalize_text(err)}"
      }
    version = normalize_text(response.get("version"))
    if not version:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": True,
        "loaded": None,
        "message": "Kubernetes Ollama API response did not include its version"
      }
    residency = ollama_running_model_status()
    loaded_models = residency.get("models", []) if residency.get("available") else []
    return {
      "runtimeName": runtime_name,
      "status": "running",
      "containerName": "",
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": True,
      "loaded": bool(loaded_models) if residency.get("available") else None,
      "version": version,
      "nodeName": cluster_status.get("nodeName"),
      "message": f"Kubernetes Ollama API running ({version}) on {cluster_status.get('nodeName') or 'configured node'}"
    }

  if runtime_mode == "native-ollama":
    try:
      response = request_ollama_json("/api/version", None, timeout_sec=5)
    except Exception as err:
      return {
        "runtimeName": runtime_name,
        "status": "stopped",
        "containerName": "",
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": None,
        "message": normalize_text(err) or "native Ollama API probe failed"
      }
    version = normalize_text(response.get("version"))
    if not version:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": None,
        "message": "native Ollama API response did not include its version"
      }
    residency = ollama_running_model_status()
    loaded_models = residency.get("models", []) if residency.get("available") else []
    gpu_observed = None
    if loaded_models:
      gpu_observed = all(bool(model.get("gpuResident")) for model in loaded_models)
    return {
      "runtimeName": runtime_name,
      "status": "running",
      "containerName": "",
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": gpu_observed,
      "loaded": bool(loaded_models) if residency.get("available") else None,
      "version": version,
      "message": f"native Ollama API running ({version})"
    }

  if runtime_mode == "native-comfyui":
    try:
      response = request_comfyui_json("/system_stats", None, timeout_sec=8, runtime_entry=runtime_entry)
    except Exception as err:
      return {
        "runtimeName": runtime_name,
        "status": "stopped",
        "containerName": "",
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": False,
        "message": normalize_text(err) or "native ComfyUI API probe failed"
      }
    system = response.get("system") if isinstance(response.get("system"), dict) else {}
    devices = response.get("devices") if isinstance(response.get("devices"), list) else []
    mps_observed = any(
      "mps" in normalize_text(device.get("type") or device.get("name")).lower()
      or "metal" in normalize_text(device.get("type") or device.get("name")).lower()
      for device in devices if isinstance(device, dict)
    )
    return {
      "runtimeName": runtime_name,
      "status": "running" if system else "unknown",
      "containerName": "",
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": mps_observed,
      "loaded": None,
      "version": normalize_text(system.get("comfyui_version")),
      "deviceId": normalize_text(runtime_entry.get("deviceId")),
      "message": "native ComfyUI API running with Apple Metal/MPS" if mps_observed else "native ComfyUI API is reachable but did not report an MPS device"
    }

  if normalize_text(runtime_entry.get("dischargeKind")).lower() == "strata":
    try:
      status = request_strata_status()
    except Exception as err:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": None,
        "message": normalize_text(err) or "Strata status probe failed"
      }
    if normalize_text(status.get("service")).lower() != "strata" or not isinstance(status.get("loaded"), bool):
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": "",
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": None,
        "message": "Strata status response is missing its service or loaded state"
      }
    loaded = status["loaded"]
    return {
      "runtimeName": runtime_name,
      "status": "running",
      "containerName": "",
      "gpuExpected": gpu_expected,
      "gpuObserved": loaded,
      "loaded": loaded,
      "model": normalize_text(status.get("model")),
      "modelAliases": strata_model_aliases(runtime_entry, status),
      "visionAvailable": strata_vision_available(status),
      "contextLength": status.get("max_context") or (status.get("context") or {}).get("max_positions"),
      "message": "Strata model loaded" if loaded else "Strata API is running with its model unloaded"
    }

  if runtime_mode == "llama.cpp-openai":
    try:
      response = request_llama_cpp_json("/health", None, timeout_sec=8, runtime_entry=runtime_entry)
    except Exception as err:
      message = normalize_text(err) or "llama.cpp health probe failed"
      match = re.search(r"request failed \((\d{3})\)", message)
      code = int(match.group(1)) if match else 0
      probe_status = "unknown" if 400 <= code < 500 else "starting" if code >= 500 else "stopped"
      return {
        "runtimeName": runtime_name,
        "status": probe_status,
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": False if probe_status == "stopped" else None,
        "message": message
      }
    state = normalize_text(response.get("status")).lower()
    ready = response.get("ready") is True or state in {"ok", "ready", "healthy"}
    if not ready:
      return {
        "runtimeName": runtime_name,
        "status": "starting",
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": False,
        "message": f"llama.cpp server is not ready ({state})"
      }
    result = {
      "runtimeName": runtime_name,
      "status": "running",
      "containerName": container_name,
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": None,
      "loaded": True,
      "model": normalize_text(runtime_entry.get("openaiModelId")),
      "message": "llama.cpp OpenAI-compatible API is ready"
    }
    if container_name:
      launch_config = cached_launch_config(container_name)
      if launch_config:
        result["launchConfig"] = launch_config
    return result

  if runtime_mode == "qwen4-fast-openai":
    try:
      response = request_qwen4_fast_json("/health", None, timeout_sec=5, runtime_entry=runtime_entry)
    except Exception as err:
      message = normalize_text(err) or "qwen4_fast health probe failed"
      match = re.search(r"request failed \((\d{3})\)", message)
      code = int(match.group(1)) if match else 0
      probe_status = "unknown" if 400 <= code < 500 else "starting" if code >= 500 else "stopped"
      if container_name and probe_status == "stopped":
        inspected = run_docker(["inspect", container_name], timeout_sec=5)
        if inspected.get("success"):
          try:
            containers = json.loads(inspected.get("stdout") or "[]")
            state = containers[0].get("State", {}) if containers and isinstance(containers[0], dict) else {}
            if isinstance(state, dict) and state.get("Running"):
              probe_status = "starting"
          except (TypeError, ValueError, IndexError):
            pass
      return {
        "runtimeName": runtime_name,
        "status": probe_status,
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": False if probe_status == "stopped" else None,
        "contextLength": int(runtime_entry.get("defaultContextLength") or 0),
        "message": message
      }
    if normalize_text(response.get("status")).lower() not in {"ok", "ready", "healthy"}:
      return {
        "runtimeName": runtime_name,
        "status": "starting",
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": False,
        "contextLength": int(runtime_entry.get("defaultContextLength") or 0),
        "message": "qwen4_fast API is reachable but not ready"
      }
    backend = normalize_text(response.get("backend"))
    match = re.search(r"\bmax_seq=(\d+)\b", backend)
    if not match:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": True,
        "message": "qwen4_fast health response does not expose its configured max_seq"
      }
    context_length = int(match.group(1))
    configured_context = int(runtime_entry.get("defaultContextLength") or 0)
    if configured_context and context_length < configured_context:
      return {
        "runtimeName": runtime_name,
        "status": "unknown",
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": None,
        "loaded": True,
        "contextLength": context_length,
        "backend": backend,
        "message": f"qwen4_fast reports {context_length} context tokens; {configured_context} configured"
      }
    gpu_match = re.search(r"\bgpu=([^,)]+)", backend, re.IGNORECASE)
    gpu_name = normalize_text(gpu_match.group(1)) if gpu_match else ""
    gpu_observed = True if gpu_name and gpu_name.lower() != "cuda" else None
    return {
      "runtimeName": runtime_name,
      "status": "running",
      "containerName": container_name,
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": gpu_observed,
      "loaded": True,
      "contextLength": context_length,
      "model": normalize_text(response.get("model")),
      "backend": backend,
      "message": "qwen4_fast OpenAI-compatible API is ready"
    }

  if not container_name:
    return {
      "runtimeName": runtime_name,
      "status": "unknown",
      "containerName": "",
      "gpuExpected": gpu_expected,
      "gpuObserved": None,
      "message": "containerName not configured"
    }

  inspect_result = run_docker(["inspect", container_name], timeout_sec=6)
  if not inspect_result.get("success"):
    return {
      "runtimeName": runtime_name,
      "status": "unknown",
      "containerName": container_name,
      "gpuExpected": gpu_expected,
      "gpuObserved": None,
      "message": inspect_result.get("message") or "inspect failed"
    }

  try:
    parsed = json.loads(inspect_result.get("stdout") or "[]")
  except Exception:
    parsed = []

  if not isinstance(parsed, list) or len(parsed) == 0 or not isinstance(parsed[0], dict):
    return {
      "runtimeName": runtime_name,
      "status": "unknown",
      "containerName": container_name,
      "gpuExpected": gpu_expected,
      "gpuObserved": None,
      "message": "inspect output invalid"
    }

  item = parsed[0]
  state = item.get("State") if isinstance(item, dict) else {}
  if not isinstance(state, dict):
    state = {}
  running = bool(state.get("Running", False))
  state_status = normalize_text(state.get("Status")).lower()
  gpu_observed = resolve_gpu_observed(item)
  if runtime_mode == "rust-vliw-http" and gpu_expected and gpu_observed is None:
    gpu_observed = False

  status = state_status or ("running" if running else "stopped")
  message = "running" if running else (state_status or "not running")
  if runtime_mode == "rust-vliw-http" and gpu_expected and gpu_observed is False:
    return {
      "runtimeName": runtime_name,
      "status": "unavailable",
      "containerName": container_name,
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": False,
      "message": "Rust VLIW runtime container has no verified GPU allocation"
    }
  if running and gpu_expected and gpu_observed is False:
    message = "running but gpu not observed"
  if running and gpu_observed is None:
    message = "running; gpu observation unavailable"

  if runtime_mode == "rust-vliw-http" and running:
    try:
      health = request_vliw_runtime_json(
        "/health", None, timeout_sec=3,
        runtime_registry={"vliw": runtime_entry}
      )
      if health.get("ready") is not True or health.get("protocolVersion") != 1:
        return {
          "runtimeName": runtime_name,
          "status": "starting",
          "containerName": container_name,
          "runtimeMode": runtime_mode,
          "gpuExpected": gpu_expected,
          "gpuObserved": gpu_observed,
          "message": "Rust VLIW runtime has not reported protocol v1 readiness"
        }
    except Exception as err:
      return {
        "runtimeName": runtime_name,
        "status": "starting",
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "gpuExpected": gpu_expected,
        "gpuObserved": gpu_observed,
        "message": f"Rust VLIW runtime API is not ready: {normalize_text(err)}"
      }
    return {
      "runtimeName": runtime_name,
      "status": "running",
      "containerName": container_name,
      "runtimeMode": runtime_mode,
      "gpuExpected": gpu_expected,
      "gpuObserved": gpu_observed,
      "message": "Rust VLIW runtime API is ready",
      "protocolVersion": 1
    }

  result = {
    "runtimeName": runtime_name,
    "status": status,
    "containerName": container_name,
    "gpuExpected": gpu_expected,
    "gpuObserved": gpu_observed,
    "message": message
  }
  launch_config = llama_cpp_launch_config(item)
  if launch_config:
    result["launchConfig"] = launch_config
  return result


def idle_grace_seconds() -> float:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_IDLE_GRACE_SEC"))
  try:
    value = float(raw) if raw else DEFAULT_IDLE_GRACE_SECONDS
  except ValueError:
    value = DEFAULT_IDLE_GRACE_SECONDS
  return max(0.0, value)


def container_process_ids(container_name: str) -> List[int]:
  if not container_name:
    return []
  result = run_docker(["top", container_name, "-eo", "pid,args"], timeout_sec=6)
  if not result.get("success"):
    return []
  pids: List[int] = []
  for raw_line in normalize_text(result.get("stdout")).splitlines():
    parts = raw_line.strip().split(None, 1)
    if not parts or not parts[0].isdigit():
      continue
    pid = int(parts[0])
    if pid > 0:
      pids.append(pid)
  return pids


def managed_gpu_processes(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  if accelerator_memory_backend() == "apple-unified":
    residency = ollama_running_model_status()
    if not residency.get("available"):
      return {
        "available": False,
        "runtimes": {},
        "unmanagedProcesses": [],
        "error": residency.get("error") or "Ollama model residency telemetry unavailable"
      }
    ollama_memory_mb = sum(
      max(0, int(item.get("sizeVram") or item.get("size") or 0)) // (1024 * 1024)
      for item in residency.get("models", [])
      if isinstance(item, dict)
    )
    return {
      "available": True,
      "runtimes": {
        "ollama": {
          "runtimeName": "ollama",
          "managed": True,
          "pids": [],
          "processes": [],
          "usedMemoryMb": ollama_memory_mb
        }
      },
      "unmanagedProcesses": [],
      "memoryModel": "unified"
    }
  telemetry = parse_nvidia_smi_processes()
  processes = telemetry.get("processes") if isinstance(telemetry, dict) else []
  if not isinstance(processes, list):
    processes = []
  by_pid = {
    item.get("pid"): item
    for item in processes
    if isinstance(item, dict) and isinstance(item.get("pid"), int)
  }
  managed: Dict[str, Dict[str, Any]] = {}
  assigned = set()
  for runtime_name in sorted(runtime_registry.keys()):
    entry = runtime_registry[runtime_name]
    pids = container_process_ids(normalize_text(entry.get("containerName")))
    matched = []
    for pid in pids:
      process = by_pid.get(pid)
      if not process or pid in assigned:
        continue
      assigned.add(pid)
      matched.append(dict(process))
    managed[runtime_name] = {
      "runtimeName": runtime_name,
      "managed": True,
      "pids": pids,
      "processes": matched,
      "usedMemoryMb": sum(item.get("usedMemoryMb", 0) for item in matched)
    }

  unmanaged = [
    dict(item) for item in processes
    if isinstance(item, dict) and item.get("pid") not in assigned
  ]
  return {
    "available": bool(telemetry.get("available", False)),
    "runtimes": managed,
    "unmanagedProcesses": unmanaged
  }


def comfyui_queue_has_work(queue: Dict[str, Any]) -> bool:
  if not isinstance(queue, dict):
    return True
  for key in ("queue_running", "queue_pending"):
    value = queue.get(key)
    if isinstance(value, list) and value:
      return True
  return False


def job_runs_on_this_housekeeper(job: Dict[str, Any]) -> bool:
  execution_host_id = normalize_text(job.get("executionHostId")).lower()
  local_host_id = normalize_text(state.HOST_ID).lower()
  if execution_host_id and local_host_id:
    return execution_host_id == local_host_id
  return not bool(job.get("forwarded", False))


def housekeeper_runtime_job_is_executing(job: Dict[str, Any]) -> bool:
  if not job_runs_on_this_housekeeper(job):
    return False
  if normalize_text(job.get("status")).lower() != "running":
    return False
  message = normalize_text(job.get("message")).lower()
  return not message.startswith("waiting for gpu capacity")


def housekeeper_runtime_job_pending(job: Dict[str, Any]) -> bool:
  """True when a local job is queued for (or executing on) this runtime.

  Exclusive runtimes (llama.cpp-family) are protected while work is merely
  queued: discharging the container underneath a waiting Glimmer job is a
  race that kills work before it starts. Shared runtimes keep the stricter
  executing-only probe.
  """
  if not job_runs_on_this_housekeeper(job):
    return False
  return normalize_text(job.get("status")).lower() in {"queued", "running"}


def observe_runtime_activity(runtime_name: str, runtime_entry: Dict[str, Any]) -> Dict[str, Any]:
  status = parse_runtime_status(runtime_entry)
  base = {
    "runtimeName": runtime_name,
    "probe": normalize_text(runtime_entry.get("activityProbe")) or "unknown",
    "checkedAt": utc_now_iso(),
    "status": status.get("status") or "unknown",
    "lastActivityAt": "",
    "reason": ""
  }
  if runtime_is_stopped(status):
    base["state"] = "not-running"
    base["reason"] = status.get("message") or "runtime is not running"
    return base
  if status.get("gpuObserved") is False:
    base["state"] = "unavailable"
    base["reason"] = "runtime GPU is not observed"
    return base

  probe = normalize_text(runtime_entry.get("activityProbe")).lower()
  if probe == "housekeeper-vliw":
    if status.get("status") != "running":
      base["state"] = "unknown"
      base["reason"] = status.get("message") or "Rust VLIW runtime is not healthy"
      return base
    with _LOCK:
      if runtime_name in _RUNTIME_PAUSED:
        base["state"] = "paused"
        base["reason"] = "VLIW dispatch is paused for runtime maintenance"
        return base
      active_jobs = [
        job for job in _JOBS.values()
        if normalize_text(job.get("runtimeName")).lower() == runtime_name
        and housekeeper_runtime_job_is_executing(job)
      ]
      previous = _RUNTIME_ACTIVITY.get(runtime_name, {})
      if active_jobs:
        _RUNTIME_ACTIVITY[runtime_name] = {
          "lastActivityAt": utc_now_iso(),
          "idleSince": 0.0
        }
        base["state"] = "active"
        base["reason"] = "GPU Housekeeper has an executing VLIW job"
        return base
      idle_since = float(previous.get("idleSince") or time.time())
      last_activity = normalize_text(previous.get("lastActivityAt"))
      _RUNTIME_ACTIVITY[runtime_name] = {
        "lastActivityAt": last_activity,
        "idleSince": idle_since
      }
    elapsed = max(0.0, time.time() - idle_since)
    base["lastActivityAt"] = last_activity
    base["idleSeconds"] = round(elapsed, 3)
    if elapsed >= idle_grace_seconds():
      base["state"] = "idle"
      base["reason"] = "no executing VLIW job beyond the runtime idle grace"
    else:
      base["state"] = "cooldown"
      base["reason"] = "VLIW runtime idle grace has not elapsed"
    return base

  if probe == "ollama-access-log":
    with _LOCK:
      active_jobs = [
        job for job in _JOBS.values()
        if normalize_text(job.get("runtimeName")).lower() == runtime_name
        and housekeeper_runtime_job_is_executing(job)
      ]
    if active_jobs:
      base["state"] = "active"
      base["reason"] = "GPU Housekeeper has executing Ollama work"
      return base

    grace = idle_grace_seconds()
    since = f"{max(1, int(grace))}s"
    logs = run_docker(["logs", "--since", since, "--tail", "2000", normalize_text(runtime_entry.get("containerName"))], timeout_sec=10)
    if not logs.get("success"):
      base["state"] = "unknown"
      base["reason"] = normalize_text(logs.get("message")) or "Ollama access-log activity probe failed"
      return base
    inference_route = re.compile(
      r'\b(?:POST|GET)\s+["\']?/(?:api/(?:generate|chat|embed|embeddings|rerank)|v1/(?:chat/completions|completions|embeddings))(?:["\'\s?]|$)',
      re.IGNORECASE
    )
    recent = [line for line in normalize_text(logs.get("stdout")).splitlines() if inference_route.search(line)]
    if recent:
      base["state"] = "cooldown"
      base["lastActivityAt"] = utc_now_iso()
      base["reason"] = "Ollama inference request appeared in access logs within the idle grace"
      return base
    base["state"] = "idle"
    base["idleSeconds"] = grace
    base["reason"] = "no executing Ollama job or recent inference access log within the idle grace"
    return base

  if probe == "ollama-housekeeper":
    with _LOCK:
      active_jobs = [
        job for job in _JOBS.values()
        if normalize_text(job.get("runtimeName")).lower() == runtime_name
        and housekeeper_runtime_job_is_executing(job)
      ]
      if active_jobs:
        base["state"] = "active"
        base["reason"] = "GPU Housekeeper has executing native Ollama work"
        return base
      previous = _RUNTIME_ACTIVITY.get(runtime_name, {})
      idle_since = float(previous.get("idleSince") or time.time())
      last_activity = normalize_text(previous.get("lastActivityAt"))
      _RUNTIME_ACTIVITY[runtime_name] = {
        "lastActivityAt": last_activity,
        "idleSince": idle_since
      }
    elapsed = max(0.0, time.time() - idle_since)
    base["lastActivityAt"] = last_activity
    base["idleSeconds"] = round(elapsed, 3)
    if elapsed >= idle_grace_seconds():
      base["state"] = "idle"
      base["reason"] = "native Ollama has no executing Housekeeper job beyond idle grace"
    else:
      base["state"] = "cooldown"
      base["reason"] = "native Ollama Housekeeper idle grace has not elapsed"
    return base

  if probe == "strata-status":
    try:
      status = request_strata_json("/v1/status", None, timeout_sec=8)
    except Exception as err:
      base["state"] = "unknown"
      base["reason"] = f"Strata activity probe failed: {normalize_text(err)}"
      return base
    if normalize_text(status.get("service")).lower() != "strata" or status.get("loaded") is not True:
      base["state"] = "unknown"
      base["reason"] = "Strata did not confirm that its model is loaded"
      return base
    activity = status.get("activity")
    if not isinstance(activity, dict) or "in_flight" not in activity:
      base["state"] = "unknown"
      base["reason"] = "Strata status lacks in-flight request telemetry"
      return base
    try:
      in_flight = int(activity.get("in_flight"))
    except (TypeError, ValueError):
      base["state"] = "unknown"
      base["reason"] = "Strata in-flight request telemetry is invalid"
      return base
    if in_flight > 0:
      base["state"] = "active"
      base["reason"] = f"Strata has {in_flight} in-flight request(s)"
      return base

    try:
      last_request_at = float(activity.get("last_request_at") or 0)
      started_at = float(status.get("started") or 0)
    except (TypeError, ValueError):
      base["state"] = "unknown"
      base["reason"] = "Strata request activity timestamps are invalid"
      return base
    idle_since = last_request_at or started_at
    if idle_since <= 0:
      base["state"] = "unknown"
      base["reason"] = "Strata has no usable last-request or startup timestamp"
      return base
    idle_seconds = max(0.0, time.time() - idle_since)
    base["lastActivityAt"] = datetime.fromtimestamp(idle_since, timezone.utc).isoformat().replace("+00:00", "Z")
    base["idleSeconds"] = round(idle_seconds, 3)
    if idle_seconds >= idle_grace_seconds():
      base["state"] = "idle"
      base["reason"] = "Strata has no in-flight requests and its idle grace has elapsed"
    else:
      base["state"] = "cooldown"
      base["reason"] = "Strata request idle grace has not elapsed"
    return base

  if probe == "llama.cpp-housekeeper":
    with _LOCK:
      active_jobs = [
        job for job in _JOBS.values()
        if normalize_text(job.get("runtimeName")).lower() == runtime_name
        and housekeeper_runtime_job_pending(job)
      ]
      previous = _RUNTIME_ACTIVITY.get(runtime_name, {})
      if active_jobs:
        _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": utc_now_iso(), "idleSince": 0.0}
      else:
        idle_since = float(previous.get("idleSince") or time.time())
        last_activity = normalize_text(previous.get("lastActivityAt"))
        _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": last_activity, "idleSince": idle_since}
    if active_jobs:
      base["state"] = "active"
      base["lastActivityAt"] = utc_now_iso()
      base["reason"] = f"Housekeeper has {len(active_jobs)} pending llama.cpp job(s)"
      return base
    elapsed = max(0.0, time.time() - idle_since)
    base["lastActivityAt"] = last_activity
    base["idleSeconds"] = round(elapsed, 3)
    if elapsed >= idle_grace_seconds():
      base["state"] = "idle"
      base["reason"] = "llama.cpp has no executing Housekeeper job beyond idle grace"
    else:
      base["state"] = "cooldown"
      base["reason"] = "llama.cpp Housekeeper idle grace has not elapsed"
    return base

  if probe == "qwen4-fast-housekeeper":
    with _LOCK:
      active_jobs = [
        job for job in _JOBS.values()
        if normalize_text(job.get("runtimeName")).lower() == runtime_name
        and housekeeper_runtime_job_pending(job)
      ]
      previous = _RUNTIME_ACTIVITY.get(runtime_name, {})
      if active_jobs:
        _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": utc_now_iso(), "idleSince": 0.0}
      else:
        idle_since = float(previous.get("idleSince") or time.time())
        last_activity = normalize_text(previous.get("lastActivityAt"))
        _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": last_activity, "idleSince": idle_since}
    if active_jobs:
      base["state"] = "active"
      base["lastActivityAt"] = utc_now_iso()
      base["reason"] = f"Housekeeper has {len(active_jobs)} pending qwen4_fast job(s)"
      return base
    elapsed = max(0.0, time.time() - idle_since)
    base["lastActivityAt"] = last_activity
    base["idleSeconds"] = round(elapsed, 3)
    if elapsed >= idle_grace_seconds():
      base["state"] = "idle"
      base["reason"] = "qwen4_fast has no executing Housekeeper job beyond idle grace"
    else:
      base["state"] = "cooldown"
      base["reason"] = "qwen4_fast Housekeeper idle grace has not elapsed"
    return base

  if probe != "comfyui-queue":
    base["state"] = "unknown"
    base["reason"] = "runtime has no safe activity probe"
    return base

  try:
    queue = request_comfyui_json("/queue", None, timeout_sec=10)
  except Exception as err:
    base["state"] = "unknown"
    base["reason"] = f"activity probe failed: {normalize_text(err)}"
    return base

  now = time.time()
  if comfyui_queue_has_work(queue):
    with _LOCK:
      _RUNTIME_ACTIVITY[runtime_name] = {
        "lastActivityAt": utc_now_iso(),
        "idleSince": 0.0
      }
    base["state"] = "active"
    base["lastActivityAt"] = utc_now_iso()
    base["reason"] = "provider queue is active"
    return base

  with _LOCK:
    previous = _RUNTIME_ACTIVITY.get(runtime_name, {})
    idle_since = float(previous.get("idleSince") or now)
    last_activity = normalize_text(previous.get("lastActivityAt"))
    _RUNTIME_ACTIVITY[runtime_name] = {
      "lastActivityAt": last_activity,
      "idleSince": idle_since
    }
  elapsed = max(0.0, now - idle_since)
  base["lastActivityAt"] = last_activity
  base["idleSince"] = datetime.fromtimestamp(idle_since, timezone.utc).isoformat().replace("+00:00", "Z")
  base["idleSeconds"] = round(elapsed, 3)
  if elapsed >= idle_grace_seconds():
    base["state"] = "idle"
    base["reason"] = "provider queue is empty beyond idle grace"
  else:
    base["state"] = "cooldown"
    base["reason"] = "provider queue is empty but idle grace has not elapsed"
  return base


def runtime_gpu_residency(runtime_name: str, runtime_entry: Dict[str, Any]) -> Dict[str, Any]:
  """Verify provider-owned residency before the idle reaper invokes a discharge hook."""
  kind = normalize_text(runtime_entry.get("dischargeKind")).lower()
  if kind == "vliw":
    status = parse_runtime_status(runtime_entry)
    if status.get("status") == "running":
      return {"state": "resident", "reason": "Rust VLIW runtime service is running"}
    if runtime_is_stopped(status):
      return {"state": "empty", "reason": "Rust VLIW runtime service is stopped"}
    return {"state": "unknown", "reason": status.get("message") or "Rust VLIW runtime residency is unavailable"}
  if kind == "ollama":
    status = ollama_running_model_status()
    if not status.get("available"):
      return {"state": "unknown", "reason": status.get("error") or "Ollama residency is unavailable"}
    models = status.get("models") if isinstance(status.get("models"), list) else []
    return {
      "state": "resident" if models else "empty",
      "usedMemoryMb": sum(max(0, int(model.get("sizeVram") or 0)) // (1024 * 1024) for model in models),
      "reason": "Ollama reports resident models" if models else "Ollama reports no resident models"
    }
  if kind == "strata":
    try:
      status = request_strata_json("/v1/status", None, timeout_sec=8)
    except Exception as err:
      return {"state": "unknown", "reason": f"Strata residency probe failed: {normalize_text(err)}"}
    if normalize_text(status.get("service")).lower() != "strata" or not isinstance(status.get("loaded"), bool):
      return {"state": "unknown", "reason": "Strata status did not verify model residency"}
    return {
      "state": "resident" if status.get("loaded") else "empty",
      "reason": "Strata reports a loaded model" if status.get("loaded") else "Strata reports no loaded model"
    }
  if kind == "llama.cpp":
    status = parse_runtime_status(runtime_entry)
    if status.get("status") == "running" and status.get("loaded") is True:
      return {"state": "resident", "reason": "llama.cpp API reports a loaded model"}
    if runtime_is_stopped(status):
      return {"state": "empty", "reason": "llama.cpp server is stopped"}
    return {"state": "unknown", "reason": status.get("message") or "llama.cpp residency is unavailable"}
  if kind == "qwen4_fast":
    status = parse_runtime_status(runtime_entry)
    if status.get("status") == "running" and status.get("loaded") is True:
      return {"state": "resident", "reason": "qwen4_fast API reports its model loaded"}
    if runtime_is_stopped(status):
      return {"state": "empty", "reason": "qwen4_fast server is stopped"}
    return {"state": "unknown", "reason": status.get("message") or "qwen4_fast residency is unavailable"}
  if kind == "comfyui":
    if normalize_text(runtime_entry.get("runtimeMode")).lower() == "native-comfyui":
      try:
        status = request_comfyui_json("/system_stats", None, timeout_sec=8, runtime_entry=runtime_entry)
      except Exception as err:
        return {"state": "unknown", "reason": f"native ComfyUI residency probe failed: {normalize_text(err)}"}
      devices = status.get("devices") if isinstance(status.get("devices"), list) else []
      mps_observed = any(
        "mps" in normalize_text(device.get("type") or device.get("name")).lower()
        or "metal" in normalize_text(device.get("type") or device.get("name")).lower()
        for device in devices if isinstance(device, dict)
      )
      return {
        "state": "resident" if mps_observed else "unknown",
        "reason": "native ComfyUI is serving on Apple Metal/MPS" if mps_observed else "native ComfyUI has no confirmed MPS residency"
      }
    with _LOCK:
      profile_loaded = any(
        normalize_text(profile.get("runtimeName")).lower() == runtime_name
        and bool(profile.get("loaded"))
        for profile in _PROFILES.values()
      )
    if profile_loaded:
      return {"state": "resident", "reason": "Housekeeper profile state reports loaded ComfyUI models"}
    process_view = managed_gpu_processes({runtime_name: runtime_entry})
    if not process_view.get("available"):
      return {"state": "unknown", "reason": "GPU process ownership telemetry is unavailable"}
    usage = process_view.get("runtimes", {}).get(runtime_name, {})
    used_memory = max(0, int(usage.get("usedMemoryMb") or 0))
    return {
      "state": "resident" if used_memory > 0 else "empty",
      "usedMemoryMb": used_memory,
      "reason": "managed ComfyUI process owns GPU memory" if used_memory > 0 else "no GPU memory is mapped to ComfyUI"
    }
  return {"state": "unsupported", "reason": "runtime has no verified residency probe for idle discharge"}


def run_idle_runtime_reaper_once(runtime_registry: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
  """Unload only registered, resident runtimes whose safe activity probe has elapsed."""
  outcomes: List[Dict[str, Any]] = []
  supported = {"ollama", "comfyui", "strata", "vliw", "llama.cpp", "qwen4_fast"}
  for runtime_name in sorted(runtime_registry):
    entry = runtime_registry[runtime_name]
    kind = normalize_text(entry.get("dischargeKind")).lower()
    probe = normalize_text(entry.get("activityProbe")).lower()
    if entry.get("keepWarm") is True:
      outcomes.append({"runtimeName": runtime_name, "state": "kept-warm", "reason": "runtime is configured to stay resident unless capacity is needed"})
      continue
    if kind not in supported or not probe or probe == "provider-owned":
      outcomes.append({"runtimeName": runtime_name, "state": "unsupported"})
      continue

    activity = observe_runtime_activity(runtime_name, entry)
    if activity.get("state") != "idle":
      outcomes.append({"runtimeName": runtime_name, "state": activity.get("state") or "unknown", "reason": activity.get("reason", "")})
      continue
    residency = runtime_gpu_residency(runtime_name, entry)
    if residency.get("state") != "resident":
      outcomes.append({"runtimeName": runtime_name, "state": residency.get("state") or "unknown", "reason": residency.get("reason", "")})
      continue

    device_id = execution_device_id({"deviceId": entry.get("deviceId")})
    gate = execution_gate_for(device_id)
    if not gate.try_acquire_exclusive():
      outcomes.append({"runtimeName": runtime_name, "state": "busy", "reason": "managed GPU work holds the device gate"})
      continue
    try:
      # Recheck both sides after taking the gate to close the race with a new job.
      activity = observe_runtime_activity(runtime_name, entry)
      if activity.get("state") != "idle":
        outcomes.append({"runtimeName": runtime_name, "state": activity.get("state") or "unknown", "reason": activity.get("reason", "")})
        continue
      residency = runtime_gpu_residency(runtime_name, entry)
      if residency.get("state") != "resident":
        outcomes.append({"runtimeName": runtime_name, "state": residency.get("state") or "unknown", "reason": residency.get("reason", "")})
        continue
      discharged = discharge_runtime(runtime_name, entry)
      state = "discharged" if discharged.get("success") else "failed"
      outcomes.append({"runtimeName": runtime_name, "state": state, "reason": discharged.get("reason", "")})
      if state == "discharged":
        print(f"[gpu-housekeeper] idle reaper discharged {runtime_name}: {normalize_text(discharged.get('reason'))}", flush=True)
      else:
        print(f"[gpu-housekeeper] idle reaper could not discharge {runtime_name}: {normalize_text(discharged.get('reason'))}", flush=True)
    except Exception as err:
      outcomes.append({"runtimeName": runtime_name, "state": "failed", "reason": normalize_text(err)})
      print(f"[gpu-housekeeper] idle reaper failed for {runtime_name}: {normalize_text(err)}", flush=True)
    finally:
      gate.release(shared=False)
  return outcomes


def run_strata_keep_warm_once(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  """Load the configured Strata model only when its device is otherwise idle."""
  entry = runtime_registry.get("strata")
  if not entry or entry.get("keepWarm") is not True:
    return {"runtimeName": "strata", "state": "disabled"}

  status = parse_runtime_status(entry)
  if status.get("status") != "running":
    return {"runtimeName": "strata", "state": "unavailable", "reason": status.get("message", "")}
  model_name = normalize_text(status.get("model"))
  if not model_name:
    return {"runtimeName": "strata", "state": "unknown", "reason": "Strata did not report its configured model"}
  if status.get("loaded") is True:
    with _LOCK:
      _PROFILES[model_name] = {"profileName": model_name, "runtimeName": "strata", "loaded": True}
    return {"runtimeName": "strata", "state": "already-warm", "model": model_name}
  if status.get("loaded") is not False:
    return {"runtimeName": "strata", "state": "unknown", "reason": "Strata model residency is not verified"}

  try:
    required_vram_mb = max(0, int(entry.get("minimumVramRequiredMb") or 0))
  except (TypeError, ValueError):
    required_vram_mb = 0
  device_id = execution_device_id({"deviceId": entry.get("deviceId")})
  warm_job = {
    "runtimeName": "strata",
    "profileName": model_name,
    "resolvedModel": model_name,
    "deviceId": device_id,
    "dischargeAllowed": False,
    "jobSpec": {
      "kind": "strata-chat",
      "resourceRequest": {"vramRequiredMb": required_vram_mb, "deviceId": device_id},
      "payload": {"model": model_name}
    }
  }
  if local_execution_slot_busy(warm_job, runtime_registry):
    return {"runtimeName": "strata", "state": "busy", "reason": "local GPU work is queued or running"}

  gate = execution_gate_for(device_id)
  if not gate.try_acquire_exclusive():
    return {"runtimeName": "strata", "state": "busy", "reason": "managed GPU work holds the device gate"}
  try:
    if local_execution_slot_busy(warm_job, runtime_registry):
      return {"runtimeName": "strata", "state": "busy", "reason": "local GPU work is queued or running"}
    status = parse_runtime_status(entry)
    if status.get("loaded") is True:
      with _LOCK:
        _PROFILES[model_name] = {"profileName": model_name, "runtimeName": "strata", "loaded": True}
      return {"runtimeName": "strata", "state": "already-warm", "model": model_name}
    if status.get("status") != "running" or status.get("loaded") is not False:
      return {"runtimeName": "strata", "state": "unavailable", "reason": status.get("message", "")}

    capacity = capacity_plan_for_job(warm_job, runtime_registry)
    if capacity.get("decision") != "fits":
      return {
        "runtimeName": "strata",
        "state": "waiting-for-capacity",
        "model": model_name,
        "requiredVramMb": capacity.get("requiredVramMb", required_vram_mb),
        "freeVramMb": capacity.get("freeBeforeMb"),
        "reason": capacity.get("reason") or "free VRAM is below the warm model requirement"
      }

    started = time.monotonic()
    try:
      timeout_sec = max(1, int(os.environ.get("STRATA_LOAD_TIMEOUT_SEC", "600")))
    except (TypeError, ValueError):
      timeout_sec = 600
    loaded = request_strata_json("/v1/load", {}, timeout_sec=timeout_sec)
    if loaded.get("loaded") is not True:
      status = parse_runtime_status(entry)
      if status.get("loaded") is not True:
        return {
          "runtimeName": "strata",
          "state": "load-failed",
          "model": model_name,
          "reason": status.get("message") or loaded.get("message") or "Strata did not confirm the model load"
        }
    with _LOCK:
      _PROFILES[model_name] = {"profileName": model_name, "runtimeName": "strata", "loaded": True}
    return {
      "runtimeName": "strata",
      "state": "warmed",
      "model": model_name,
      "loadingSeconds": max(0, time.monotonic() - started)
    }
  except Exception as err:
    return {"runtimeName": "strata", "state": "load-failed", "model": model_name, "reason": normalize_text(err)}
  finally:
    gate.release(shared=False)


def idle_runtime_reaper_interval_seconds() -> float:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_IDLE_REAPER_INTERVAL_SEC"))
  try:
    interval = float(raw) if raw else DEFAULT_IDLE_REAPER_INTERVAL_SECONDS
  except ValueError:
    interval = DEFAULT_IDLE_REAPER_INTERVAL_SECONDS
  return max(5.0, interval)


def idle_runtime_reaper_loop(runtime_registry: Dict[str, Dict[str, Any]]) -> None:
  while True:
    try:
      run_idle_runtime_reaper_once(runtime_registry)
      warmup = run_strata_keep_warm_once(runtime_registry)
      if warmup.get("state") == "warmed":
        print(
          f"[gpu-housekeeper] kept Strata model warm: {normalize_text(warmup.get('model'))}",
          flush=True
        )
    except Exception as err:
      print(f"[gpu-housekeeper] idle reaper check failed: {normalize_text(err)}", flush=True)
    time.sleep(idle_runtime_reaper_interval_seconds())


def normalize_device_id(raw: Any, devices: List[Dict[str, Any]]) -> str:
  value = normalize_text(raw).lower()
  if value.startswith("gpu-") and value[4:].isdigit():
    value = f"gpu{value[4:]}"
  if value.isdigit():
    value = f"gpu{value}"
  if value:
    return value
  if devices:
    return normalize_text(devices[0].get("deviceId"))
  return ""


def job_resource_request(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict):
    return None
  request = job_spec.get("resourceRequest")
  if request is None:
    request = job_spec.get("resource_request")
  if request is None and isinstance(job_spec.get("payload"), dict):
    request = job_spec["payload"].get("resourceRequest")
  if request is None:
    return None
  if not isinstance(request, dict):
    raise RuntimeError("resourceRequest must be a map")
  raw_vram = request.get("vramRequiredMb")
  if raw_vram is None:
    raw_vram = request.get("vram_required_mb")
  if raw_vram is None:
    raise RuntimeError("resourceRequest.vramRequiredMb is required")
  try:
    vram = int(float(raw_vram))
  except (TypeError, ValueError):
    raise RuntimeError("resourceRequest.vramRequiredMb must be a positive number")
  if vram <= 0:
    raise RuntimeError("resourceRequest.vramRequiredMb must be a positive number")

  def optional_positive(name: str, aliases: List[str], round_up: bool = False) -> Optional[int]:
    raw_value = None
    for alias in aliases:
      if alias in request:
        raw_value = request.get(alias)
        break
    if raw_value is None:
      return None
    try:
      numeric_value = float(raw_value)
      value = math.ceil(numeric_value) if round_up else int(numeric_value)
    except (TypeError, ValueError):
      raise RuntimeError(f"resourceRequest.{name} must be a positive number")
    if value <= 0:
      raise RuntimeError(f"resourceRequest.{name} must be a positive number")
    return value

  ram = optional_positive("ramRequiredMb", ["ramRequiredMb", "ram_required_mb"])
  disk = optional_positive("diskRequiredMb", ["diskRequiredMb", "disk_required_mb"])
  model_size_estimate = optional_positive(
    "modelSizeEstimateMb", ["modelSizeEstimateMb", "model_size_estimate_mb"], round_up=True
  )
  return {
    "vramRequiredMb": vram,
    "deviceId": normalize_text(request.get("deviceId")),
    "ramRequiredMb": ram,
    "diskRequiredMb": disk,
    "modelSizeEstimateMb": model_size_estimate
  }


def infer_ollama_inference_resource_request(
  job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
  """Estimate cold Ollama inference VRAM from this host's installed model and context."""
  if normalize_text(job.get("runtimeName")).lower() != "ollama":
    return None
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  kind = normalize_text(job_spec.get("kind")).lower()
  if kind not in {"ollama-chat", "ollama-generate"}:
    return None

  model_name = ollama_model_for_job(job)
  if not model_name:
    return {"error": "cannot infer Ollama VRAM request without an exact model name"}
  catalog = ollama_model_catalog()
  if catalog.get("available") is not True:
    return {"error": catalog.get("error") or "Ollama model catalog unavailable for VRAM estimate"}
  model = ollama_model_entry(model_name, catalog)
  if not model:
    return {"error": f"installed model size unavailable for Ollama inference model: {model_name}"}
  try:
    size_bytes = int(model.get("size") or 0)
  except (TypeError, ValueError):
    size_bytes = 0
  if size_bytes <= 0:
    return {"error": f"installed model size unavailable for Ollama inference model: {model_name}"}

  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
  options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
  try:
    context_length = int(options.get("num_ctx") or 0)
  except (TypeError, ValueError):
    context_length = 0
  if context_length <= 0:
    context_length = runtime_default_context_length(runtime_registry, "ollama") or OLLAMA_VRAM_CONTEXT_BASE_TOKENS
  context_units = max(1, math.ceil(context_length / OLLAMA_VRAM_CONTEXT_BASE_TOKENS))
  model_size_mb = math.ceil(size_bytes / (1024 * 1024))
  nvidia_calibration = accelerator_memory_backend() == "nvidia-cuda"
  weight_headroom = OLLAMA_VRAM_NVIDIA_WEIGHT_HEADROOM if nvidia_calibration else OLLAMA_VRAM_DEFAULT_WEIGHT_HEADROOM
  fixed_headroom_mb = OLLAMA_VRAM_NVIDIA_FIXED_HEADROOM_MB if nvidia_calibration else OLLAMA_VRAM_DEFAULT_FIXED_HEADROOM_MB
  per_4k_context_mb = OLLAMA_VRAM_NVIDIA_PER_4K_CONTEXT_MB if nvidia_calibration else OLLAMA_VRAM_DEFAULT_PER_4K_CONTEXT_MB
  required_vram_mb = math.ceil(
    model_size_mb * weight_headroom
    + fixed_headroom_mb
    + context_units * per_4k_context_mb
  )
  return {
    "vramRequiredMb": required_vram_mb,
    "modelSizeMb": model_size_mb,
    "contextLength": context_length,
    "calibration": "nvidia-deployed-measurements" if nvidia_calibration else "conservative-unmeasured-backend",
    "source": "ollama-model-size-estimate",
  }


def capacity_plan_for_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  request = job_resource_request(job)
  inferred_request = None
  if request is None:
    inferred_request = infer_ollama_inference_resource_request(job, runtime_registry)
    if inferred_request and not inferred_request.get("error"):
      request = {"vramRequiredMb": inferred_request["vramRequiredMb"], "deviceId": ""}
    elif inferred_request:
      request = {"vramRequiredMb": 0, "deviceId": ""}
  if not request:
    return {
      "decision": "not-requested",
      "reason": "job did not declare a VRAM requirement",
      "requiredVramMb": None,
      "candidates": []
    }

  telemetry = parse_nvidia_smi()
  devices = telemetry.get("devices") if isinstance(telemetry, dict) else []
  if not telemetry.get("available") or not devices:
    return {
      "decision": "telemetry-unavailable",
      "reason": "accelerator memory telemetry unavailable",
      "requiredVramMb": request["vramRequiredMb"],
      "candidates": []
    }

  runtime_name = normalize_text(job.get("runtimeName")).lower()
  runtime_entry = runtime_registry.get(runtime_name) or {}
  requested_device = request.get("deviceId") or job.get("deviceId") or runtime_entry.get("deviceId")
  device_id = normalize_device_id(requested_device, devices)
  device = next((item for item in devices if item.get("deviceId") == device_id), None)
  if device is None:
    return {
      "decision": "invalid-device",
      "reason": f"requested GPU device is not available: {device_id or 'missing'}",
      "requiredVramMb": request["vramRequiredMb"],
      "deviceId": device_id,
      "candidates": []
    }

  required = request["vramRequiredMb"]
  try:
    runtime_floor = max(0, int(runtime_entry.get("minimumVramRequiredMb") or 0))
  except (TypeError, ValueError):
    runtime_floor = 0
  required = max(required, runtime_floor)
  free_before = int(device.get("vramFreeMb") or 0)
  total = int(device.get("vramTotalMb") or 0)
  common = {
    "requiredVramMb": required,
    "resourceRequestSource": (
      inferred_request.get("source") if inferred_request and not inferred_request.get("error")
      else ("unknown" if inferred_request else "declared")
    ),
    **({
      "estimatedModelSizeMb": inferred_request["modelSizeMb"],
      "contextLength": inferred_request["contextLength"],
    } if inferred_request and not inferred_request.get("error") else {}),
    "deviceId": device_id,
    "freeBeforeMb": free_before,
    "totalMb": total,
    "usedBeforeMb": int(device.get("vramUsedMb") or 0),
    "candidates": [],
    "candidateDiagnostics": []
  }
  if total > 0 and required > total:
    common["decision"] = "request-exceeds-device"
    common["reason"] = f"requested VRAM ({required} MiB) exceeds device capacity ({total} MiB)"
    return common
  # A warm target profile does not require another model allocation. This is
  # important for repeated Qwen requests: nvidia-smi reports the resident
  # model's full footprint as used VRAM, but the job will reuse that footprint
  # rather than competing with it. Only treat the profile as warm when the
  # housekeeper itself recorded it as loaded; unknown profiles still go
  # through the normal admission and safe-discharge checks below.
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  target_profile = normalize_text(job.get("resolvedModel")) or normalize_text(job.get("profileName"))
  if not target_profile:
    payload = job_spec.get("payload")
    if isinstance(payload, dict):
      target_profile = normalize_text(payload.get("model"))
  if runtime_name == "glimmer":
    payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
    requested_model = (
      normalize_text(job.get("resolvedModel"))
      or normalize_text(payload.get("model"))
      or target_profile
    )
    target_profile = resolve_glimmer_model(requested_model, runtime_entry)
  with _LOCK:
    target_loaded = bool(target_profile and _PROFILES.get(target_profile, {}).get("loaded", False))
  if (
    not target_loaded
    and target_profile
    and normalize_text(job.get("runtimeName")).lower() == "ollama"
    and normalize_text(job_spec.get("kind")).lower() in {"ollama-chat", "ollama-generate"}
  ):
    residency = ollama_running_model_status()
    if residency.get("available"):
      target = ollama_model_residency(target_profile, residency.get("models", []))
      target_loaded = bool(target and target.get("gpuResident"))
      if target_loaded:
        sync_ollama_profiles(residency.get("models", []))
  if normalize_text(job.get("runtimeName")).lower() == "strata":
    # Strata is external to the Housekeeper, so its in-memory residency can
    # become stale after an unload or a failed cold load. Provider status is
    # authoritative even when a previous profile record says the model is warm.
    try:
      target_loaded = request_strata_status().get("loaded") is True
    except Exception:
      target_loaded = False
  if normalize_text(job.get("runtimeName")).lower() in {"llama.cpp", "glimmer"}:
    try:
      loaded_models = llama_cpp_model_names(runtime_registry.get(normalize_text(job.get("runtimeName")).lower()) or {})
      target_loaded = target_profile in loaded_models
      if target_loaded:
        with _LOCK:
          _PROFILES[target_profile] = {
            **_PROFILES.get(target_profile, {}),
            "profileName": target_profile,
            "runtimeName": normalize_text(job.get("runtimeName")).lower(),
            "loaded": True
          }
    except Exception:
      target_loaded = False
  if normalize_text(job.get("runtimeName")).lower() == "qwen4_fast":
    try:
      target_loaded = target_profile in qwen4_fast_model_names(runtime_registry.get("qwen4_fast") or {})
      if target_loaded:
        with _LOCK:
          _PROFILES[target_profile] = {
            **_PROFILES.get(target_profile, {}),
            "profileName": target_profile,
            "runtimeName": "qwen4_fast",
            "loaded": True
          }
    except Exception:
      target_loaded = False
  if target_loaded:
    common["decision"] = "fits"
    common["reason"] = "target profile is already warm; no additional VRAM is required"
    common["targetProfileLoaded"] = True
    return common
  if inferred_request and inferred_request.get("error"):
    common["decision"] = "request-unknown"
    common["reason"] = inferred_request["error"]
    common["requiredVramMb"] = None
    return common
  if free_before >= required:
    common["decision"] = "fits"
    common["reason"] = "free VRAM satisfies request"
    return common

  if not bool(job.get("dischargeAllowed", True)):
    common["decision"] = "discharge-disabled"
    common["reason"] = "free VRAM is insufficient and discharge is disabled"
    return common

  process_view = managed_gpu_processes(runtime_registry)
  target_runtime = normalize_text(job.get("runtimeName")).lower()
  candidates = []
  waiting_for_activity = False
  for runtime_name in sorted(runtime_registry.keys()):
    if runtime_name == target_runtime:
      continue
    entry = runtime_registry[runtime_name]
    preemptible = bool(entry.get("allowCapacityPreemption"))
    if entry.get("keepWarm") is True and not preemptible:
      # keepWarm runtimes stay resident unless a human discharges them; the
      # idle reaper honors this, and capacity admission must too.
      common["candidateDiagnostics"].append({
        "runtimeName": runtime_name,
        "state": "keep-warm",
        "reason": "runtime is configured to stay resident"
      })
      continue
    discharge_kind = normalize_text(entry.get("dischargeKind")).lower()
    if not discharge_kind:
      continue
    if not process_view.get("available") and discharge_kind != "strata":
      common["candidateDiagnostics"].append({
        "runtimeName": runtime_name,
        "state": "telemetry-unavailable",
        "reason": "GPU process ownership telemetry unavailable"
      })
      continue
    activity = observe_runtime_activity(runtime_name, entry)
    activity_state = activity.get("state")
    if activity_state != "idle" and not (preemptible and activity_state == "cooldown"):
      if activity.get("state") in {"active", "cooldown"}:
        waiting_for_activity = True
      common["candidateDiagnostics"].append({
        "runtimeName": runtime_name,
        "state": activity.get("state") or "unknown",
        "reason": activity.get("reason") or "runtime is not eligible for discharge",
        "activity": activity
      })
      continue
    usage = process_view.get("runtimes", {}).get(runtime_name, {})
    used_memory = int(usage.get("usedMemoryMb") or 0)
    native_comfyui = (
      discharge_kind == "comfyui"
      and normalize_text(entry.get("runtimeMode")).lower() == "native-comfyui"
    )
    if (discharge_kind in {"strata", "llama.cpp", "qwen4_fast"} or native_comfyui) and activity_state in {"idle", "cooldown"} and used_memory <= 0:
      # Host-managed model servers may not map to a Docker container PID.
      # Credit only the current deficit here; ensure_capacity_for_job checks
      # actual free VRAM after the provider's stop/unload action.
      used_memory = max(1, min(required - free_before, total - free_before))
    if used_memory <= 0:
      common["candidateDiagnostics"].append({
        "runtimeName": runtime_name,
        "state": "no-mapped-vram",
        "reason": "no GPU memory is mapped to the managed runtime"
      })
      continue
    candidates.append({
      "runtimeName": runtime_name,
      "dischargeKind": discharge_kind,
      "usedMemoryMb": used_memory,
      "activity": activity
    })
  candidates.sort(key=lambda item: (-item["usedMemoryMb"], item["runtimeName"]))
  common["candidates"] = candidates
  reclaimable = sum(item["usedMemoryMb"] for item in candidates)
  if free_before + reclaimable >= required:
    common["decision"] = "reclaim-available"
    common["reason"] = "idle managed runtimes can be discharged through provider hooks"
  elif waiting_for_activity:
    common["decision"] = "insufficient"
    common["waitForCapacity"] = True
    common["reason"] = "managed GPU runtime is active or within its safe idle grace"
  else:
    common["decision"] = "insufficient"
    common["reason"] = "free VRAM plus safely reclaimable idle VRAM is insufficient"
  return common


def discharge_runtime(runtime_name: str, runtime_entry: Dict[str, Any]) -> Dict[str, Any]:
  kind = normalize_text(runtime_entry.get("dischargeKind")).lower()
  if kind == "vliw":
    if normalize_text(runtime_name).lower() in _RUNTIME_PAUSED:
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "VLIW dispatch is already paused by a runtime maintenance operation"
      }
    lifecycle_lock = runtime_lifecycle_lock(runtime_name)
    with lifecycle_lock:
      activity = observe_runtime_activity(runtime_name, runtime_entry)
      if activity.get("state") != "idle":
        return {
          "success": False,
          "runtimeName": runtime_name,
          "reason": "VLIW runtime became active or its idle state could not be verified before stop"
        }
      paused = pause_runtime_dispatch(runtime_name, float(runtime_entry.get("runtimeActionTimeoutSec") or 1800))
      if not paused.get("success"):
        resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
        return {"success": False, "runtimeName": runtime_name, "reason": paused.get("message") or "VLIW jobs did not drain"}
      stopped = runtime_action(state.RUNTIME_REGISTRY, runtime_name, "stopAction")
      if not stopped.get("success"):
        resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
        return {"success": False, "runtimeName": runtime_name, "reason": stopped.get("message") or "VLIW runtime stop failed"}
      resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
      with _LOCK:
        _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": "", "idleSince": time.time()}
      return {
        "success": True,
        "runtimeName": runtime_name,
        "reason": "idle Rust VLIW runtime container stopped without restarting Housekeeper"
      }
  if kind == "strata":
    activity = observe_runtime_activity(runtime_name, runtime_entry)
    if activity.get("state") != "idle":
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "Strata is active or its idle state could not be verified before unload"
      }
    try:
      before = request_strata_json("/v1/status", None, timeout_sec=8)
      if before.get("loaded") is not True:
        return {
          "success": True,
          "runtimeName": runtime_name,
          "reason": "Strata model was already unloaded"
        }
      request_strata_json("/v1/unload", {}, timeout_sec=300)
      after = request_strata_json("/v1/status", None, timeout_sec=8)
    except Exception as err:
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": normalize_text(err) or "Strata unload request failed"
      }
    if after.get("loaded") is not False:
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "Strata API did not confirm that its model was unloaded"
      }
    with _LOCK:
      _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": "", "idleSince": time.time()}
    return {
      "success": True,
      "runtimeName": runtime_name,
      "reason": "idle Strata model unloaded and verified through its status API"
    }
  if kind == "llama.cpp":
    activity = observe_runtime_activity(runtime_name, runtime_entry)
    if activity.get("state") != "idle" and not (runtime_entry.get("allowCapacityPreemption") and activity.get("state") == "cooldown"):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "llama.cpp is active or its Housekeeper idle state could not be verified before stop"
      }
    before = parse_runtime_status(runtime_entry)
    if runtime_is_stopped(before):
      return {"success": True, "runtimeName": runtime_name, "reason": "llama.cpp server was already stopped"}
    stopped = runtime_action({runtime_name: runtime_entry}, runtime_name, "stopAction")
    if not stopped.get("success"):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": stopped.get("message") or "llama.cpp server stop action failed"
      }
    timeout_sec = max(1, int(runtime_entry.get("runtimeActionTimeoutSec") or 1800))
    deadline = time.monotonic() + timeout_sec
    after = parse_runtime_status(runtime_entry)
    while not runtime_is_stopped(after) and time.monotonic() < deadline:
      time.sleep(0.25)
      after = parse_runtime_status(runtime_entry)
    if not runtime_is_stopped(after):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": after.get("message") or "llama.cpp server did not confirm it stopped"
      }
    with _LOCK:
      for profile in _PROFILES.values():
        if normalize_text(profile.get("runtimeName")).lower() == runtime_name:
          profile["loaded"] = False
          profile["gpuResident"] = False
      _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": "", "idleSince": time.time()}
    return {
      "success": True,
      "runtimeName": runtime_name,
      "reason": "idle llama.cpp server stopped and verified through its health endpoint"
    }
  if kind == "qwen4_fast":
    activity = observe_runtime_activity(runtime_name, runtime_entry)
    if activity.get("state") != "idle" and not (runtime_entry.get("allowCapacityPreemption") and activity.get("state") == "cooldown"):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "qwen4_fast is active or its Housekeeper idle state could not be verified before stop"
      }
    before = parse_runtime_status(runtime_entry)
    if runtime_is_stopped(before):
      return {"success": True, "runtimeName": runtime_name, "reason": "qwen4_fast server was already stopped"}
    stopped = runtime_action({runtime_name: runtime_entry}, runtime_name, "stopAction")
    if not stopped.get("success"):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": stopped.get("message") or "qwen4_fast server stop action failed"
      }
    timeout_sec = max(1, int(runtime_entry.get("runtimeActionTimeoutSec") or 1800))
    deadline = time.monotonic() + timeout_sec
    after = parse_runtime_status(runtime_entry)
    while not runtime_is_stopped(after) and time.monotonic() < deadline:
      time.sleep(0.25)
      after = parse_runtime_status(runtime_entry)
    if not runtime_is_stopped(after):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": after.get("message") or "qwen4_fast server did not confirm it stopped"
      }
    with _LOCK:
      for profile in _PROFILES.values():
        if normalize_text(profile.get("runtimeName")).lower() == runtime_name:
          profile["loaded"] = False
          profile["gpuResident"] = False
      _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": "", "idleSince": time.time()}
    return {
      "success": True,
      "runtimeName": runtime_name,
      "reason": "idle qwen4_fast server stopped and verified through its health endpoint"
    }
  if kind == "ollama":
    activity = observe_runtime_activity(runtime_name, runtime_entry)
    if activity.get("state") != "idle":
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "Ollama became active or its idle state could not be verified before discharge"
      }
    before = ollama_running_model_status()
    if not before.get("available"):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": before.get("error") or "Ollama model residency could not be checked"
      }
    try:
      for model in before.get("models", []):
        name = normalize_text(model.get("name"))
        if not name:
          continue
        result = request_ollama_json("/api/generate", {
          "model": name,
          "prompt": "",
          "stream": False,
          "keep_alive": 0
        }, timeout_sec=30)
        if normalize_text(result.get("error")):
          raise RuntimeError(normalize_text(result.get("error")))
    except Exception as err:
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": normalize_text(err) or "Ollama refused model unload"
      }
    after = ollama_running_model_status()
    if not after.get("available") or after.get("models"):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": after.get("error") or "Ollama still reports resident models after unload"
      }
    with _LOCK:
      for profile in _PROFILES.values():
        if normalize_text(profile.get("runtimeName")).lower() == runtime_name:
          profile["loaded"] = False
          profile["gpuResident"] = False
          profile["gpuResidencyReason"] = "model discharged for managed GPU capacity handoff"
      _RUNTIME_ACTIVITY[runtime_name] = {"lastActivityAt": "", "idleSince": time.time()}
    return {
      "success": True,
      "runtimeName": runtime_name,
      "reason": "idle Ollama models unloaded through keep_alive=0 and verified absent from /api/ps"
    }
  if kind == "huggingface":
    try:
      result = request_huggingface_json("/discharge", {}, timeout_sec=60)
    except Exception as err:
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": normalize_text(err) or "Hugging Face provider discharge failed"
      }
    if result.get("success") is False:
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": normalize_text(result.get("reason") or result.get("error")) or "Hugging Face provider refused discharge"
      }
    with _LOCK:
      for profile in _PROFILES.values():
        if normalize_text(profile.get("runtimeName")).lower() == runtime_name:
          profile["loaded"] = False
      _RUNTIME_ACTIVITY[runtime_name] = {
        "lastActivityAt": normalize_text(_RUNTIME_ACTIVITY.get(runtime_name, {}).get("lastActivityAt")),
        "idleSince": time.time()
      }
    return {
      "success": True,
      "runtimeName": runtime_name,
      "reason": "Hugging Face model state unloaded and CUDA cache released"
    }
  if kind != "comfyui":
    return {
      "success": False,
      "runtimeName": runtime_name,
      "reason": "runtime has no registered safe discharge hook"
    }

  try:
    queue = request_comfyui_json("/queue", None, timeout_sec=10)
    if comfyui_queue_has_work(queue):
      return {
        "success": False,
        "runtimeName": runtime_name,
        "reason": "provider became active during final discharge check"
      }
    request_comfyui_json("/interrupt", {}, timeout_sec=10)
    request_comfyui_json("/queue", {"clear": True}, timeout_sec=10)
    request_comfyui_json("/free", {"unload_models": True, "free_memory": True}, timeout_sec=30)
  except Exception as err:
    return {
      "success": False,
      "runtimeName": runtime_name,
      "reason": normalize_text(err) or "provider discharge failed"
    }

  with _LOCK:
    for profile in _PROFILES.values():
      if normalize_text(profile.get("runtimeName")).lower() == runtime_name:
        profile["loaded"] = False
    _RUNTIME_ACTIVITY[runtime_name] = {
      "lastActivityAt": normalize_text(_RUNTIME_ACTIVITY.get(runtime_name, {}).get("lastActivityAt")),
      "idleSince": time.time()
    }
  return {
    "success": True,
    "runtimeName": runtime_name,
    "reason": "provider-specific discharge completed"
  }


def ensure_capacity_for_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  plan = capacity_plan_for_job(job, runtime_registry)
  decision = plan.get("decision")
  if decision in {"not-requested", "fits"}:
    return plan
  if decision == "request-unknown":
    raise RuntimeError(plan.get("reason") or "Ollama inference VRAM requirement could not be estimated")
  if decision == "telemetry-unavailable":
    raise RuntimeError(plan.get("reason") or "GPU capacity telemetry unavailable")
  if decision == "insufficient" and plan.get("waitForCapacity") is True:
    raise RuntimeError(f"GPU capacity temporarily unavailable (insufficient VRAM): {plan.get('reason') or 'waiting for safe managed-runtime handoff'}")
  if decision in {"invalid-device", "request-exceeds-device", "discharge-disabled", "insufficient"}:
    raise RuntimeError(plan.get("reason") or "GPU capacity is insufficient")

  for candidate in plan.get("candidates", []):
    runtime_name = normalize_text(candidate.get("runtimeName")).lower()
    result = discharge_runtime(runtime_name, runtime_registry[runtime_name])
    candidate["discharge"] = result
    if not result.get("success"):
      continue
    refreshed = capacity_plan_for_job({**job, "dischargeAllowed": False}, runtime_registry)
    if refreshed.get("decision") == "fits":
      refreshed["discharged"] = [runtime_name]
      refreshed["decision"] = "reclaimed"
      refreshed["reason"] = "idle managed runtime discharged through its provider hook"
      return refreshed

  raise RuntimeError("GPU capacity remains insufficient after safe managed-runtime discharge")


def prepare_capacity(payload: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  """Prepare a one-shot external model load under the manager's device gate."""
  runtime_name = normalize_text(payload.get("runtimeName")).lower()
  if runtime_name != "strata":
    return {"prepared": False, "error": "capacity preparation is reserved for the strata runtime"}
  job_spec = payload.get("jobSpec")
  if not isinstance(job_spec, dict):
    return {"prepared": False, "error": "jobSpec must be a map"}
  job = {
    "runtimeName": runtime_name,
    "profileName": normalize_text(payload.get("profileName")),
    "deviceId": normalize_text(payload.get("deviceId")),
    "dischargeAllowed": payload.get("dischargeAllowed", True) is not False,
    "jobSpec": job_spec
  }
  try:
    job_resource_request(job)
  except RuntimeError as err:
    return {"prepared": False, "error": normalize_text(err)}

  telemetry = parse_nvidia_smi()
  devices = telemetry.get("devices") if isinstance(telemetry, dict) else []
  if not telemetry.get("available") or not devices:
    return {"prepared": False, "error": "nvidia-smi memory telemetry unavailable"}
  device_id = normalize_device_id(job.get("deviceId"), devices)
  gate = execution_gate_for(device_id)
  if not gate.try_acquire_exclusive():
    return {"prepared": False, "busy": True, "deviceId": device_id, "error": "GPU Housekeeper has active managed GPU work"}
  try:
    capacity = ensure_capacity_for_job(job, runtime_registry)
  except RuntimeError as err:
    return {"prepared": False, "deviceId": device_id, "error": normalize_text(err)}
  finally:
    gate.release(shared=False)
  return {"prepared": True, "deviceId": device_id, "capacity": capacity}


def strata_sse_data(lines):
  """Yield OpenAI-compatible SSE data payloads, including a final unterminated event."""
  data_lines = []
  for raw_line in lines:
    line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
    line = line.rstrip("\r\n")
    if not line:
      if data_lines:
        yield "\n".join(data_lines)
        data_lines = []
      continue
    if line.startswith(":"):
      continue
    field, separator, value = line.partition(":")
    if field != "data":
      continue
    if separator and value.startswith(" "):
      value = value[1:]
    data_lines.append(value)
  if data_lines:
    yield "\n".join(data_lines)


def merge_strata_stream_delta(message: Dict[str, Any], delta: Dict[str, Any]) -> None:
  for key, value in delta.items():
    if value is None:
      continue
    if key in {"content", "reasoning_content", "reasoning", "refusal"} and isinstance(value, str):
      message[key] = message.get(key, "") + value
    elif key == "content" and isinstance(value, list):
      message.setdefault(key, []).extend(copy.deepcopy(value))
    elif key == "tool_calls" and isinstance(value, list):
      calls = message.setdefault(key, [])
      for update in value:
        if not isinstance(update, dict):
          continue
        try:
          index = max(0, int(update.get("index", len(calls))))
        except (TypeError, ValueError):
          index = len(calls)
        while len(calls) <= index:
          calls.append({})
        call = calls[index]
        for field, part in update.items():
          if field == "index":
            continue
          if field == "function" and isinstance(part, dict):
            function = call.setdefault(field, {})
            for function_field, function_part in part.items():
              if function_field in {"name", "arguments"} and isinstance(function_part, str):
                function[function_field] = function.get(function_field, "") + function_part
              else:
                function[function_field] = copy.deepcopy(function_part)
          elif field == "id" and isinstance(part, str):
            call[field] = call.get(field, "") + part
          elif field == "type":
            call.setdefault(field, copy.deepcopy(part))
          else:
            call[field] = copy.deepcopy(part)
    elif key == "function_call" and isinstance(value, dict):
      function = message.setdefault(key, {})
      for field, part in value.items():
        if field in {"name", "arguments"} and isinstance(part, str):
          function[field] = function.get(field, "") + part
        else:
          function[field] = copy.deepcopy(part)
    elif key == "annotations" and isinstance(value, list):
      message.setdefault(key, []).extend(copy.deepcopy(value))
    else:
      message[key] = copy.deepcopy(value)


DSML_TAG_RE = re.compile(
  r"<\s*(/)?\s*(?:(?:[|\uff5c]\s*DSML\s*[|\uff5c]\s*)|(?:atem:))\s*"
  r"([A-Za-z_][A-Za-z0-9_.-]*)([^>]*)>",
  re.IGNORECASE
)
DSML_ATTR_RE = re.compile(
  r"([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')"
)
DSML_BLOCK_TAGS = {"calls", "function_calls", "tool_calls"}


def _tool_markup_is_atem(text: str, tag: Any) -> bool:
  raw = text[tag.start():tag.end()].lstrip()
  return raw.lstrip("<").lstrip("/").lstrip().lower().startswith("atem:")


def _has_tool_markup(text: Any) -> bool:
  return isinstance(text, str) and ("DSML" in text or "<atem:" in text.lower())


def dsml_tool_schemas_from_tools(tools: Any) -> Dict[str, Dict[str, Any]]:
  """Index OpenAI tool declarations by function name."""
  schemas: Dict[str, Dict[str, Any]] = {}
  if not isinstance(tools, list):
    return schemas
  for tool in tools:
    if not isinstance(tool, dict):
      continue
    function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = normalize_text(function.get("name"))
    if name:
      schemas[name] = function
  return schemas


def _dsml_parse_attrs(raw: str, unescape: bool = False) -> Dict[str, str]:
  attrs: Dict[str, str] = {}
  for match in DSML_ATTR_RE.finditer(raw or ""):
    value = match.group(2) if match.group(2) is not None else match.group(3)
    attrs[match.group(1).lower()] = html.unescape(value) if unescape else value
  return attrs


def _dsml_property_schema(
  tool_schemas: Dict[str, Dict[str, Any]],
  tool_name: str,
  parameter_name: str
) -> Dict[str, Any]:
  function = tool_schemas.get(tool_name) if isinstance(tool_schemas, dict) else None
  parameters = function.get("parameters") if isinstance(function, dict) else None
  properties = parameters.get("properties") if isinstance(parameters, dict) else None
  schema = properties.get(parameter_name) if isinstance(properties, dict) else None
  return schema if isinstance(schema, dict) else {}


def _dsml_coerce_parameter(raw: str, attrs: Dict[str, str], schema: Dict[str, Any]) -> Any:
  """Convert one DSML parameter using its declared tool-schema type.

  DSML declares scalars with string="false"; the tool schema is authoritative
  when available, so a missing or stale attribute cannot leave a boolean or
  numeric argument as text.
  """
  value_type = schema.get("type") if isinstance(schema, dict) else None
  if isinstance(value_type, list):
    value_type = next((item for item in value_type if item != "null"), None)
  if value_type is None and isinstance(schema, dict):
    for key in ("anyOf", "oneOf"):
      alternatives = schema.get(key)
      if isinstance(alternatives, list):
        for alternative in alternatives:
          if isinstance(alternative, dict) and alternative.get("type") not in {None, "null"}:
            value_type = alternative.get("type")
            break
      if value_type is not None:
        break
  raw_text = raw
  stripped = raw.strip()
  if value_type == "string":
    return raw_text
  json_value = value_type in {"boolean", "integer", "number", "object", "array"}
  if not json_value and (attrs.get("string") or "").strip().lower() != "false":
    return raw_text
  try:
    value = json.loads(stripped)
  except (TypeError, ValueError):
    if value_type == "boolean" and stripped.lower() in {"true", "false"}:
      return stripped.lower() == "true"
    return raw_text
  if value_type == "boolean" and not isinstance(value, bool):
    return raw_text
  if value_type == "integer" and isinstance(value, float) and value.is_integer():
    return int(value)
  return value


def _dsml_parse_block(
  block_text: str,
  allowed_tools: set,
  tool_schemas: Dict[str, Dict[str, Any]]
) -> Optional[List[Dict[str, Any]]]:
  tags = list(DSML_TAG_RE.finditer(block_text))
  if len(tags) < 2:
    return None
  if tags[0].group(1) or tags[0].group(2).lower() not in DSML_BLOCK_TAGS:
    return None
  if tags[-1].group(1) != "/" or tags[-1].group(2).lower() not in DSML_BLOCK_TAGS:
    return None
  block_is_atem = _tool_markup_is_atem(block_text, tags[0])
  invokes = []
  cursor = 1
  end = len(tags) - 1
  while cursor < end:
    tag = tags[cursor]
    tag_name = tag.group(2).lower()
    if tag.group(1) is None and tag_name == "invoke":
      attrs = _dsml_parse_attrs(tag.group(3), unescape=block_is_atem)
      tool_name = normalize_text(attrs.get("name"))
      if not tool_name:
        return None
      close_index = cursor + 1
      while close_index < end and not (
        tags[close_index].group(1) == "/" and tags[close_index].group(2).lower() == "invoke"
      ):
        close_index += 1
      if close_index >= end:
        return None
      arguments: Dict[str, Any] = {}
      param_cursor = cursor + 1
      while param_cursor < close_index:
        param_tag = tags[param_cursor]
        if param_tag.group(1) is None and param_tag.group(2).lower() == "parameter":
          param_attrs = _dsml_parse_attrs(param_tag.group(3), unescape=block_is_atem)
          parameter_name = normalize_text(param_attrs.get("name"))
          if not parameter_name:
            return None
          param_close = param_cursor + 1
          while param_close < close_index and not (
            tags[param_close].group(1) == "/" and tags[param_close].group(2).lower() == "parameter"
          ):
            param_close += 1
          if param_close >= close_index:
            return None
          raw_value = block_text[param_tag.end():tags[param_close].start()]
          if block_is_atem:
            raw_value = html.unescape(raw_value)
          schema = _dsml_property_schema(tool_schemas, tool_name, parameter_name)
          arguments[parameter_name] = _dsml_coerce_parameter(raw_value, param_attrs, schema)
          param_cursor = param_close + 1
        else:
          param_cursor += 1
      invokes.append((tool_name, arguments))
      cursor = close_index + 1
    else:
      cursor += 1
  if not invokes:
    return None
  if allowed_tools is not None:
    if not allowed_tools:
      return None
    if any(tool_name not in allowed_tools for tool_name, _ in invokes):
      return None
  calls = []
  for tool_name, arguments in invokes:
    calls.append({
      "id": f"call_{uuid.uuid4().hex}",
      "type": "function",
      "function": {
        "name": tool_name,
        "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
      }
    })
  return calls


def _dsml_extract_from_text(
  text: str,
  allowed_tools: set,
  tool_schemas: Dict[str, Dict[str, Any]]
) -> tuple:
  """Return text with valid DSML tool blocks removed plus the parsed calls."""
  if not _has_tool_markup(text):
    return text, []
  tags = list(DSML_TAG_RE.finditer(text))
  if not tags:
    return text, []
  pieces: List[str] = []
  calls: List[Dict[str, Any]] = []
  cursor = 0
  index = 0
  while index < len(tags):
    tag = tags[index]
    if tag.group(1) is None and tag.group(2).lower() in DSML_BLOCK_TAGS:
      close_index = None
      depth = 0
      probe = index + 1
      while probe < len(tags):
        probe_tag = tags[probe]
        if probe_tag.group(2).lower() in DSML_BLOCK_TAGS:
          if probe_tag.group(1):
            if depth == 0:
              close_index = probe
              break
            depth -= 1
          else:
            depth += 1
        probe += 1
      if close_index is not None:
        block_text = text[tag.start():tags[close_index].end()]
        parsed = _dsml_parse_block(block_text, allowed_tools, tool_schemas)
        if parsed:
          pieces.append(text[cursor:tag.start()])
          calls.extend(parsed)
          cursor = tags[close_index].end()
        index = close_index + 1
        continue
    index += 1
  if not calls:
    return text, []
  pieces.append(text[cursor:])
  cleaned = "".join(pieces).strip()
  while "\n\n\n" in cleaned:
    cleaned = cleaned.replace("\n\n\n", "\n\n")
  return cleaned, calls


def normalize_dsml_message(message: Any, tool_schemas: Dict[str, Dict[str, Any]]) -> bool:
  if not isinstance(message, dict) or not tool_schemas:
    return False
  content = message.get("content")
  if not _has_tool_markup(content):
    return False
  allowed_tools = set(tool_schemas)
  cleaned, calls = _dsml_extract_from_text(content, allowed_tools, tool_schemas)
  if not calls:
    return False
  message["content"] = cleaned
  existing = message.get("tool_calls")
  message["tool_calls"] = (existing if isinstance(existing, list) else []) + calls
  return True


def normalize_chat_response_dsml(response: Any, tool_schemas: Dict[str, Dict[str, Any]]) -> Any:
  if not isinstance(response, dict) or not tool_schemas:
    return response
  choices = response.get("choices")
  if not isinstance(choices, list):
    return response
  for choice in choices:
    if not isinstance(choice, dict):
      continue
    if normalize_dsml_message(choice.get("message"), tool_schemas):
      if choice.get("finish_reason") in {None, "stop"}:
        choice["finish_reason"] = "tool_calls"
  return response


def normalize_chat_result_dsml(result: Any, job: Dict[str, Any]) -> Any:
  if not isinstance(result, dict) or not isinstance(job, dict):
    return result
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else {}
  tool_schemas = dsml_tool_schemas_from_tools(payload.get("tools"))
  return normalize_chat_response_dsml(result, tool_schemas)


def _dsml_marker_prefix(text: str) -> bool:
  if not text.startswith("<"):
    return False
  compact = "".join(text.split()).replace("\uff5c", "|")
  if compact.startswith("</"):
    return False
  markers = (
    "<|DSML|calls>", "<|DSML|function_calls>", "<|DSML|tool_calls>",
    "<atem:calls>", "<atem:function_calls>", "<atem:tool_calls>",
  )
  return any(marker.startswith(compact) for marker in markers)


class _DsmlChoiceStreamState:
  """Incrementally strips DSML blocks from one choice's streamed text."""
  def __init__(
    self,
    allowed_tools: set,
    tool_schemas: Dict[str, Dict[str, Any]]
  ) -> None:
    self.allowed_tools = allowed_tools
    self.tool_schemas = tool_schemas
    self.pending = ""
    self.next_tool_index = 0
    self.converted = False

  def feed(self, text: str) -> List[tuple]:
    self.pending += text
    pieces: List[tuple] = []
    while True:
      tags = list(DSML_TAG_RE.finditer(self.pending))
      handled = False
      for index, tag in enumerate(tags):
        if tag.group(1) is not None or tag.group(2).lower() not in DSML_BLOCK_TAGS:
          continue
        close_index = None
        depth = 0
        probe = index + 1
        while probe < len(tags):
          probe_tag = tags[probe]
          if probe_tag.group(2).lower() in DSML_BLOCK_TAGS:
            if probe_tag.group(1):
              if depth == 0:
                close_index = probe
                break
              depth -= 1
            else:
              depth += 1
          probe += 1
        prefix = self.pending[:tag.start()]
        if close_index is None:
          if prefix:
            pieces.append(("text", prefix))
          self.pending = self.pending[tag.start():]
          return pieces
        block_text = self.pending[tag.start():tags[close_index].end()]
        parsed = _dsml_parse_block(block_text, self.allowed_tools, self.tool_schemas)
        if parsed:
          if prefix:
            pieces.append(("text", prefix))
          pieces.append(("calls", parsed))
          self.converted = True
        elif prefix + block_text:
          pieces.append(("text", prefix + block_text))
        self.pending = self.pending[tags[close_index].end():]
        handled = True
        break
      if handled:
        continue
      last_lt = self.pending.rfind("<")
      hold = last_lt if last_lt >= 0 and _dsml_marker_prefix(self.pending[last_lt:]) else -1
      if hold >= 0:
        if hold > 0:
          pieces.append(("text", self.pending[:hold]))
          self.pending = self.pending[hold:]
      elif self.pending:
        pieces.append(("text", self.pending))
        self.pending = ""
      return pieces

  def flush(self) -> List[tuple]:
    if self.pending:
      text = self.pending
      self.pending = ""
      return [("text", text)]
    return []


class _DsmlOpenAiStreamTransformer:
  """Transforms streamed OpenAI deltas while preserving reportable chunks."""
  def __init__(self, tool_schemas: Dict[str, Dict[str, Any]]) -> None:
    self.tool_schemas = tool_schemas
    self.allowed_tools = set(tool_schemas)
    self.states: Dict[int, _DsmlChoiceStreamState] = {}

  @staticmethod
  def _wrap(metadata: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    return {**copy.deepcopy(metadata), "choices": [copy.deepcopy(item)]}

  def _piece_outputs(
    self,
    metadata: Dict[str, Any],
    base_item: Dict[str, Any],
    source_key: str,
    state: _DsmlChoiceStreamState,
    pieces: List[tuple]
  ) -> List[Dict[str, Any]]:
    outputs: List[Dict[str, Any]] = []
    for kind, value in pieces:
      if kind == "text":
        if not value:
          continue
        item = copy.deepcopy(base_item)
        item["finish_reason"] = None
        item[source_key] = {"content": value}
        outputs.append(self._wrap(metadata, item))
      elif kind == "calls":
        for call in value:
          tool_index = state.next_tool_index
          state.next_tool_index += 1
          item = copy.deepcopy(base_item)
          item["finish_reason"] = None
          item[source_key] = {
            "tool_calls": [{
              "index": tool_index,
              "id": call["id"],
              "type": "function",
              "function": copy.deepcopy(call["function"])
            }]
          }
          outputs.append(self._wrap(metadata, item))
    return outputs

  def process(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(chunk, dict):
      return [chunk]
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
      return [chunk]
    metadata = {key: copy.deepcopy(value) for key, value in chunk.items() if key != "choices"}
    usage = metadata.pop("usage", None)
    outputs: List[Dict[str, Any]] = []
    for item in choices:
      if not isinstance(item, dict):
        continue
      try:
        index = max(0, int(item.get("index", 0)))
      except (TypeError, ValueError):
        index = 0
      state = self.states.setdefault(
        index,
        _DsmlChoiceStreamState(self.allowed_tools, self.tool_schemas)
      )
      source_key = "delta" if isinstance(item.get("delta"), dict) else (
        "message" if isinstance(item.get("message"), dict) else "delta"
      )
      delta = item.get(source_key) if isinstance(item.get(source_key), dict) else {}
      base_item = {
        key: copy.deepcopy(value)
        for key, value in item.items()
        if key not in {"delta", "message", "finish_reason", "logprobs"}
      }
      base_item["index"] = index
      content = delta.get("content")
      if isinstance(content, str):
        non_content = {key: copy.deepcopy(value) for key, value in delta.items() if key != "content"}
      else:
        non_content = copy.deepcopy(delta)
      if non_content:
        for update in non_content.get("tool_calls") or []:
          if isinstance(update, dict):
            try:
              native_index = max(0, int(update.get("index", state.next_tool_index)))
            except (TypeError, ValueError):
              native_index = state.next_tool_index
            state.next_tool_index = max(state.next_tool_index, native_index + 1)
        item_out = copy.deepcopy(base_item)
        item_out["finish_reason"] = None
        item_out[source_key] = non_content
        outputs.append(self._wrap(metadata, item_out))
      if isinstance(content, str) and content:
        outputs.extend(self._piece_outputs(metadata, base_item, source_key, state, state.feed(content)))
      finish = item.get("finish_reason")
      if finish is not None:
        outputs.extend(self._piece_outputs(metadata, base_item, source_key, state, state.flush()))
        reason = finish
        if state.converted and reason in {None, "stop"}:
          reason = "tool_calls"
        final_item = copy.deepcopy(base_item)
        final_item["finish_reason"] = reason
        final_item[source_key] = {}
        outputs.append(self._wrap(metadata, final_item))
    if usage is not None:
      if outputs:
        outputs[-1]["usage"] = usage
      else:
        outputs.append({**copy.deepcopy(metadata), "choices": [], "usage": usage})
    return outputs


def openai_stream_response(
  lines,
  on_chunk,
  runtime_name: str = "OpenAI",
  tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None
) -> Dict[str, Any]:
  """Forward OpenAI SSE chunks and assemble the ordinary Chat Completions result."""
  transformer = _DsmlOpenAiStreamTransformer(tool_schemas) if tool_schemas else None
  metadata: Dict[str, Any] = {}
  choices: Dict[int, Dict[str, Any]] = {}
  usage = None
  event_count = 0
  for data in strata_sse_data(lines):
    if data.strip() == "[DONE]":
      break
    try:
      chunk = json.loads(data)
    except (TypeError, json.JSONDecodeError) as err:
      raise RuntimeError(f"{runtime_name} returned invalid OpenAI streaming JSON") from err
    if not isinstance(chunk, dict):
      raise RuntimeError(f"{runtime_name} OpenAI streaming event must be a JSON object")
    if chunk.get("error"):
      error = chunk["error"]
      detail = normalize_text(error.get("message") if isinstance(error, dict) else error)
      raise RuntimeError(f"{runtime_name} streaming request failed: {detail or 'upstream error'}")
    outgoing = transformer.process(chunk) if transformer is not None else [chunk]
    for outgoing_chunk in outgoing:
      event_count += 1
      on_chunk(outgoing_chunk)
      for key in ("id", "created", "model", "system_fingerprint", "service_tier"):
        if key in outgoing_chunk:
          metadata[key] = copy.deepcopy(outgoing_chunk[key])
      if isinstance(outgoing_chunk.get("usage"), dict):
        usage = copy.deepcopy(outgoing_chunk["usage"])
      chunk_choices = outgoing_chunk.get("choices")
      if not isinstance(chunk_choices, list):
        continue
      for item in chunk_choices:
        if not isinstance(item, dict):
          continue
        try:
          index = max(0, int(item.get("index", 0)))
        except (TypeError, ValueError):
          index = 0
        choice = choices.setdefault(index, {
          "message": {"role": "assistant"},
          "finish_reason": None
        })
        delta = item.get("delta")
        if not isinstance(delta, dict):
          delta = item.get("message")
        if isinstance(delta, dict):
          merge_strata_stream_delta(choice["message"], delta)
        if item.get("finish_reason") is not None:
          choice["finish_reason"] = item["finish_reason"]
        logprobs = item.get("logprobs")
        if isinstance(logprobs, dict):
          target_logprobs = choice.setdefault("logprobs", {})
          for key, value in logprobs.items():
            if key == "content" and isinstance(value, list):
              target_logprobs.setdefault(key, []).extend(copy.deepcopy(value))
            else:
              target_logprobs[key] = copy.deepcopy(value)
  if not event_count:
    raise RuntimeError(f"{runtime_name} returned an empty OpenAI streaming response")
  if not choices or any(choice["finish_reason"] is None for choice in choices.values()):
    raise RuntimeError(f"incomplete {runtime_name} streaming response")
  response: Dict[str, Any] = {**metadata, "object": "chat.completion"}
  response["choices"] = [
    {"index": index, **choice}
    for index, choice in sorted(choices.items())
  ]
  if usage is not None:
    response["usage"] = usage
  return response


def normalize_chat_message_roles(payload: Dict[str, Any]) -> Dict[str, Any]:
  """Map non-standard `system*` message roles to `system` before llama.cpp.

  Some clients (pyac) send a distinct `systemOfRules` role. llama.cpp's
  Jinja chat template only accepts system/developer/user/assistant/tool
  and raises a template error (HTTP 500) on anything else, so the
  housekeeper surfaced those jobs as 502s. The content is system-level
  instruction in both cases, so rewriting the label preserves semantics.
  Other unknown roles are left alone so their template errors stay visible.
  """
  messages = payload.get("messages")
  if not isinstance(messages, list):
    return payload
  normalized = []
  for message in messages:
    role = normalize_text(message.get("role")) if isinstance(message, dict) else ""
    if role and role.lower().startswith("system") and role != "system":
      normalized.append({**message, "role": "system"})
    else:
      normalized.append(message)
  return {**payload, "messages": normalized}


def request_strata_json(pathname: str, payload: Optional[Dict[str, Any]] = None, timeout_sec: int = 30) -> Dict[str, Any]:
  """Reach loopback-only Strata directly on Apple Silicon or via the Linux helper."""
  base = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL")) or "http://127.0.0.1:8081"
  method = "GET" if payload is None else "POST"
  callback = getattr(_JOB_CONTEXT, "on_chunk", None)
  streaming = bool(payload and payload.get("stream") is True and callable(callback))
  request_payload = dict(payload) if isinstance(payload, dict) else payload
  if isinstance(request_payload, dict):
    request_payload = normalize_chat_message_roles(request_payload)
  tool_schemas = dsml_tool_schemas_from_tools(
    request_payload.get("tools") if isinstance(request_payload, dict) else None
  )
  if request_payload is not None:
    if streaming:
      stream_options = request_payload.get("stream_options")
      stream_options = dict(stream_options) if isinstance(stream_options, dict) else {}
      stream_options["include_usage"] = True
      request_payload["stream_options"] = stream_options
    elif request_payload.get("stream") is True:
      request_payload["stream"] = False
  body = json.dumps(request_payload, ensure_ascii=False, separators=(",", ":"))
  url = f"{base.rstrip('/')}/{pathname.lstrip('/')}"
  if accelerator_memory_backend() == "apple-unified":
    headers = {"Content-Type": "application/json"}
    if streaming:
      headers["Accept"] = "text/event-stream"
    key = normalize_text(os.environ.get("STRATA_API_KEY"))
    if key:
      headers["Authorization"] = f"Bearer {key}"
    request = Request(
      url,
      data=None if request_payload is None else body.encode("utf-8"),
      headers=headers,
      method=method
    )
    try:
      with urlopen(request, timeout=max(1, int(timeout_sec))) as response:
        if streaming:
          return openai_stream_response(response, callback, "Strata", tool_schemas=tool_schemas)
        raw = response.read().decode("utf-8")
    except HTTPError as err:
      detail = err.read().decode("utf-8", errors="replace")
      raise RuntimeError(f"Strata API request failed ({err.code}): {detail or 'HTTP error'}") from err
    except URLError as err:
      raise RuntimeError(f"Strata API request failed: {err.reason}") from err
    try:
      response = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError) as err:
      raise RuntimeError("Strata API returned invalid JSON") from err
    if not isinstance(response, dict):
      raise RuntimeError("Strata API response must be a JSON object")
    return normalize_chat_response_dsml(response, tool_schemas)

  helper_image = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE")) or "liberit/gpu-housekeeper:latest"
  if streaming:
    helper_script = "\n".join([
      "import json, os, sys, urllib.error, urllib.request",
      "url, method, timeout = sys.argv[1:4]",
      "headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}",
      "key = os.environ.get('STRATA_API_KEY', '').strip()",
      "if key:",
      "  headers['Authorization'] = 'Bearer ' + key",
      "raw = sys.stdin.buffer.read()",
      "data = None if method == 'GET' else raw",
      "req = urllib.request.Request(url, data=data, headers=headers, method=method)",
      "try:",
      "  with urllib.request.urlopen(req, timeout=int(timeout)) as response:",
      "    while True:",
      "      line = response.readline()",
      "      if not line:",
      "        break",
      "      sys.stdout.buffer.write(line)",
      "      sys.stdout.buffer.flush()",
      "except urllib.error.HTTPError as err:",
      "  print(json.dumps({'_httpStatus': err.code, '_httpBody': err.read().decode(errors='replace')}), file=sys.stderr)",
      "  sys.exit(1)",
      "except Exception as err:",
      "  print(str(err), file=sys.stderr)",
      "  sys.exit(1)",
    ])
  else:
    helper_script = "\n".join([
      "import json, os, sys, urllib.error, urllib.request",
      "url, method, timeout = sys.argv[1:4]",
      "headers = {'Content-Type': 'application/json'}",
      "key = os.environ.get('STRATA_API_KEY', '').strip()",
      "if key:",
      "  headers['Authorization'] = 'Bearer ' + key",
      "raw = sys.stdin.buffer.read()",
      "data = None if method == 'GET' else raw",
      "req = urllib.request.Request(url, data=data, headers=headers, method=method)",
      "try:",
      "  with urllib.request.urlopen(req, timeout=int(timeout)) as response:",
      "    print(response.read().decode())",
      "except urllib.error.HTTPError as err:",
      "  print(json.dumps({'_httpStatus': err.code, '_httpBody': err.read().decode(errors='replace')}))",
    ])
  args = ["run", "--rm", "-i", "--pull=never", "--network", "host", "--entrypoint", "python3"]
  if normalize_text(os.environ.get("STRATA_API_KEY")):
    args.extend(["-e", "STRATA_API_KEY"])
  args.extend([helper_image, "-c", helper_script, url, method, str(max(1, int(timeout_sec)))])
  if streaming:
    try:
      process = subprocess.Popen(
        ["docker", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
      )
    except OSError as err:
      raise RuntimeError(f"Strata host-network helper failed: {normalize_text(err)}") from err
    stderr_output: Dict[str, bytes] = {}
    stderr_reader = threading.Thread(
      target=lambda: stderr_output.update(raw=process.stderr.read() if process.stderr else b""),
      name="strata-stream-helper-stderr",
      daemon=True
    )
    stderr_reader.start()
    try:
      if process.stdin is None or process.stdout is None:
        raise RuntimeError("Strata host-network helper did not expose its streaming pipes")
      process.stdin.write(body.encode("utf-8"))
      process.stdin.close()
      try:
        response = openai_stream_response(process.stdout, callback, "Strata", tool_schemas=tool_schemas)
      except Exception:
        if process.poll() is None:
          process.kill()
        process.wait()
        stderr_reader.join(timeout=1)
        error_text = (stderr_output.get("raw") or b"").decode("utf-8", errors="replace")
        try:
          error = json.loads(error_text)
        except (TypeError, json.JSONDecodeError):
          error = {}
        if isinstance(error, dict) and error.get("_httpStatus") is not None:
          detail = normalize_text(error.get("_httpBody"))
          raise RuntimeError(f"Strata API request failed ({error['_httpStatus']}): {detail or 'HTTP error'}")
        raise
      return_code = process.wait(timeout=max(10, int(timeout_sec) + 10))
      stderr_reader.join(timeout=1)
      if return_code != 0:
        error_text = (stderr_output.get("raw") or b"").decode("utf-8", errors="replace")
        try:
          error = json.loads(error_text)
        except (TypeError, json.JSONDecodeError):
          error = {}
        if isinstance(error, dict) and error.get("_httpStatus") is not None:
          detail = normalize_text(error.get("_httpBody"))
          raise RuntimeError(f"Strata API request failed ({error['_httpStatus']}): {detail or 'HTTP error'}")
        raise RuntimeError(normalize_text(error_text) or "Strata host-network helper failed")
      return response
    except Exception:
      if process.poll() is None:
        process.kill()
        process.wait()
      raise
    finally:
      stderr_reader.join(timeout=1)
      for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is not None:
          pipe.close()

  result = run_docker(
    args,
    timeout_sec=max(10, int(timeout_sec) + 10),
    input_text=body
  )
  if not result.get("success"):
    raise RuntimeError(normalize_text(result.get("message")) or "Strata host-network helper failed")
  try:
    response = json.loads(result.get("stdout") or "{}")
  except (TypeError, json.JSONDecodeError) as err:
    raise RuntimeError("Strata host-network helper returned invalid JSON") from err
  if not isinstance(response, dict):
    raise RuntimeError("Strata API response must be a JSON object")
  status = response.pop("_httpStatus", None)
  if status is not None:
    detail = normalize_text(response.pop("_httpBody", ""))
    raise RuntimeError(f"Strata API request failed ({status}): {detail or 'HTTP error'}")
  return normalize_chat_response_dsml(response, tool_schemas)


def clear_job_strata_status_cache() -> None:
  cache = getattr(_JOB_CONTEXT, "strata_status_cache", None)
  if isinstance(cache, dict):
    cache.pop("result", None)
  with _STRATA_STATUS_CACHE_LOCK:
    _STRATA_STATUS_CACHE["observedAt"] = 0.0
  _STRATA_STATUS_REFRESH_EVENT.set()


def refresh_strata_runtime_status_once(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  if not isinstance(runtime_registry.get("strata"), dict):
    raise RuntimeError("Strata is not configured")
  status = request_strata_json("/v1/status", None, timeout_sec=3)
  if not isinstance(status, dict):
    raise RuntimeError("Strata status response must be a map")
  with _STRATA_STATUS_CACHE_LOCK:
    _STRATA_STATUS_CACHE.update({"observedAt": time.monotonic(), "status": copy.deepcopy(status)})
  return status


def strata_runtime_status_cache_loop(runtime_registry: Dict[str, Dict[str, Any]]) -> None:
  while True:
    try:
      refresh_strata_runtime_status_once(runtime_registry)
    except Exception as err:
      print(f"[gpu-housekeeper] Strata status poll failed: {normalize_text(err)}", flush=True)
    _STRATA_STATUS_REFRESH_EVENT.wait(1.0)
    _STRATA_STATUS_REFRESH_EVENT.clear()


def request_strata_status() -> Dict[str, Any]:
  """Reuse one Strata readiness probe across a single job admission/execution."""
  cache = getattr(_JOB_CONTEXT, "strata_status_cache", None)
  now = time.monotonic()
  cached_status = None
  cached_age = float("inf")
  if state._STRATA_STATUS_CACHE_ENABLED:
    with _STRATA_STATUS_CACHE_LOCK:
      cached_status = _STRATA_STATUS_CACHE.get("status")
      observed_at = float(_STRATA_STATUS_CACHE.get("observedAt") or 0)
      cached_age = max(0.0, now - observed_at) if observed_at else float("inf")
  if isinstance(cache, dict) and "result" not in cache:
    if (
      state._STRATA_STATUS_CACHE_ENABLED
      and isinstance(cached_status, dict)
      and cached_age <= _STRATA_STATUS_CACHE_TTL_SEC
      and cached_status.get("loaded") is True
    ):
      cache["result"] = (copy.deepcopy(cached_status), None)
    else:
      try:
        status = request_strata_json("/v1/status", None, timeout_sec=8)
        if isinstance(status, dict):
          with _STRATA_STATUS_CACHE_LOCK:
            _STRATA_STATUS_CACHE.update({"observedAt": time.monotonic(), "status": copy.deepcopy(status)})
        cache["result"] = (status, None)
      except Exception as err:
        cache["result"] = (None, err)
  elif not isinstance(cache, dict):
    if state._STRATA_STATUS_CACHE_ENABLED and isinstance(cached_status, dict):
      if cached_age > _STRATA_STATUS_CACHE_TTL_SEC:
        _STRATA_STATUS_REFRESH_EVENT.set()
      if cached_age <= _STRATA_STATUS_CACHE_STALE_SEC:
        return copy.deepcopy(cached_status)
    status = request_strata_json("/v1/status", None, timeout_sec=8)
    if isinstance(status, dict):
      with _STRATA_STATUS_CACHE_LOCK:
        _STRATA_STATUS_CACHE.update({"observedAt": time.monotonic(), "status": copy.deepcopy(status)})
    return status
  if not isinstance(cache, dict):
    return {}
  status, error = cache["result"]
  if error is not None:
    raise error
  return copy.deepcopy(status)


def llama_cpp_runtime_url(runtime_entry: Optional[Dict[str, Any]] = None) -> str:
  entry_url = normalize_text((runtime_entry or {}).get("runtimeUrl"))
  return (
    entry_url
    or normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL"))
    or "http://127.0.0.1:8082"
  ).rstrip("/")


def cancellable_llama_cpp_stream(
  url,
  body,
  headers,
  timeout_sec,
  callback,
  cancel_event,
  tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None
):
  if cancel_event.is_set():
    raise CancelledJobError("llama.cpp inference cancelled")
  parsed = urlsplit(url)
  if parsed.scheme not in {"http", "https"} or not parsed.hostname:
    raise RuntimeError("invalid llama.cpp runtime URL")
  connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
  connection = connection_type(parsed.hostname, parsed.port, timeout=max(1, int(timeout_sec)))
  finished = threading.Event()
  watcher = None
  try:
    connection.connect()
    # getresponse detaches connection.sock for close-delimited SSE responses.
    # Keep the socket itself so cancellation also wakes a blocked body read.
    transport = connection.sock

    def interrupt():
      while not finished.wait(0.02):
        if cancel_event.is_set():
          try:
            transport.shutdown(socket.SHUT_RDWR)
          except OSError:
            pass
          return

    if cancel_event.is_set():
      raise CancelledJobError("llama.cpp inference cancelled")
    watcher = threading.Thread(target=interrupt, name="llama-cancel-watch", daemon=True)
    watcher.start()
    path = parsed.path or "/"
    connection.request("POST", path + (f"?{parsed.query}" if parsed.query else ""), body, headers)
    with connection.getresponse() as response:
      if response.status >= 400:
        detail = response.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama.cpp API request failed ({response.status}): {detail or 'HTTP error'}")
      result = openai_stream_response(response, callback, "llama.cpp", tool_schemas=tool_schemas)
    if cancel_event.is_set():
      raise CancelledJobError("llama.cpp inference cancelled")
    return result
  except CancelledJobError:
    raise
  except Exception as err:
    if cancel_event.is_set():
      raise CancelledJobError("llama.cpp inference cancelled") from err
    if isinstance(err, (OSError, http.client.HTTPException)):
      raise RuntimeError(f"llama.cpp API request failed: {err}") from err
    raise
  finally:
    finished.set()
    if watcher is not None:
      watcher.join()
    connection.close()


def request_llama_cpp_json(
  pathname: str,
  payload: Optional[Dict[str, Any]] = None,
  timeout_sec: int = 30,
  runtime_entry: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
  """Call the configured llama.cpp server's OpenAI-compatible HTTP API."""
  url = f"{llama_cpp_runtime_url(runtime_entry)}/{pathname.lstrip('/')}"
  method = "GET" if payload is None else "POST"
  direct_access = (
    accelerator_memory_backend() == "apple-unified"
    or normalize_text((runtime_entry or {}).get("actionDriver")).lower() == "native-process"
    or normalize_text((runtime_entry or {}).get("containerName"))
  )
  callback = getattr(_JOB_CONTEXT, "on_chunk", None)
  request_payload = dict(payload) if isinstance(payload, dict) else payload
  if isinstance(request_payload, dict):
    request_payload = normalize_chat_message_roles(request_payload)
  tool_schemas = dsml_tool_schemas_from_tools(
    request_payload.get("tools") if isinstance(request_payload, dict) else None
  )
  streaming = bool(
    request_payload
    and request_payload.get("stream") is True
    and callable(callback)
    and direct_access
  )
  if isinstance(request_payload, dict) and request_payload.get("stream") is True and not streaming:
    request_payload["stream"] = False
  body = json.dumps(request_payload, ensure_ascii=False, separators=(",", ":"))
  api_key = normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_API_KEY"))

  def parse_response(raw: str) -> Dict[str, Any]:
    try:
      response = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError) as err:
      raise RuntimeError("llama.cpp API returned invalid JSON") from err
    if not isinstance(response, dict):
      raise RuntimeError("llama.cpp API response must be a JSON object")
    status = response.pop("_httpStatus", None)
    if status is not None:
      detail = normalize_text(response.pop("_httpBody", ""))
      raise RuntimeError(f"llama.cpp API request failed ({status}): {detail or 'HTTP error'}")
    return normalize_chat_response_dsml(response, tool_schemas)

  if direct_access:
    headers = {"Content-Type": "application/json"}
    if streaming:
      headers["Accept"] = "text/event-stream"
    if api_key:
      headers["Authorization"] = f"Bearer {api_key}"
    cancel_event = getattr(_JOB_CONTEXT, "cancel_event", None)
    if streaming and cancel_event is not None:
      return cancellable_llama_cpp_stream(
        url, body.encode("utf-8"), headers, timeout_sec, callback, cancel_event,
        tool_schemas=tool_schemas
      )
    request = Request(
      url,
      data=None if payload is None else body.encode("utf-8"),
      headers=headers,
      method=method
    )
    try:
      with urlopen(request, timeout=max(1, int(timeout_sec))) as response:
        if streaming:
          return openai_stream_response(response, callback, "llama.cpp", tool_schemas=tool_schemas)
        raw = response.read().decode("utf-8")
    except HTTPError as err:
      detail = err.read().decode("utf-8", errors="replace")
      raise RuntimeError(f"llama.cpp API request failed ({err.code}): {detail or 'HTTP error'}") from err
    except URLError as err:
      raise RuntimeError(f"llama.cpp API request failed: {err.reason}") from err
    return parse_response(raw)

  helper_image = normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_HELPER_IMAGE")) or "liberit/gpu-housekeeper:latest"
  helper_script = "\n".join([
    "import json, os, sys, urllib.error, urllib.request",
    "url, method, body = sys.argv[1:4]",
    "headers = {'Content-Type': 'application/json'}",
    "key = os.environ.get('GPU_HOUSEKEEPER_LLAMACPP_API_KEY', '').strip()",
    "if key:",
    "  headers['Authorization'] = 'Bearer ' + key",
    "data = None if method == 'GET' else body.encode()",
    "req = urllib.request.Request(url, data=data, headers=headers, method=method)",
    "try:",
    "  with urllib.request.urlopen(req, timeout=int(sys.argv[4])) as response:",
    "    print(response.read().decode())",
    "except urllib.error.HTTPError as err:",
    "  print(json.dumps({'_httpStatus': err.code, '_httpBody': err.read().decode(errors='replace')}))",
  ])
  args = ["run", "--rm", "--pull=never", "--network", "host", "--entrypoint", "python3"]
  if api_key:
    args.extend(["-e", "GPU_HOUSEKEEPER_LLAMACPP_API_KEY"])
  args.extend([helper_image, "-c", helper_script, url, method, body, str(max(1, int(timeout_sec)))])
  result = run_docker(args, timeout_sec=max(10, int(timeout_sec) + 10))
  if not result.get("success"):
    raise RuntimeError(normalize_text(result.get("message")) or "llama.cpp host-network helper failed")
  return parse_response(result.get("stdout") or "{}")


def _slot_int(slot: Dict[str, Any], key: str) -> int:
  try:
    return int(slot.get(key) or 0)
  except (TypeError, ValueError, OverflowError):
    return 0


def _slot_decoded(slot: Dict[str, Any]) -> int:
  """Tokens already emitted by this slot; authoritative decode signal."""
  next_token = slot.get("next_token")
  if isinstance(next_token, list) and next_token and isinstance(next_token[0], dict):
    return _slot_int(next_token[0], "n_decoded")
  return 0


def inference_stage_from_slots(slots: Any) -> Optional[str]:
  """Derive prefill/decoding/idle from a llama.cpp-style /slots payload."""
  if not isinstance(slots, list) or not slots:
    return None
  any_processing = False
  for slot in slots:
    if not isinstance(slot, dict) or not slot.get("is_processing"):
      continue
    any_processing = True
    if _slot_decoded(slot) > 0:
      return "decoding"
    prompt_tokens = _slot_int(slot, "n_prompt_tokens")
    processed = _slot_int(slot, "n_prompt_tokens_processed")
    # n_prompt_tokens_processed counts only uncached tokens; prompt
    # tokens served from the KV cache are already done. Prefill is
    # finished once processed + cached covers the whole prompt.
    cached = _slot_int(slot, "n_prompt_tokens_cache")
    if prompt_tokens > 0 and processed + cached < prompt_tokens:
      return "prefill"
  return "decoding" if any_processing else "idle"


def slot_prompt_progress(slots: Any) -> Optional[Dict[str, Any]]:
  """Uncached-prompt work remaining for the first busy slot, if measurable.

  Only reported while prefill is in flight and some prompt work was not
  served from the KV cache. Returns None when idle, fully cached, or the
  counters are missing or inconsistent beyond clamping.
  """
  if not isinstance(slots, list) or not slots:
    return None
  for slot in slots:
    if not isinstance(slot, dict) or not slot.get("is_processing") or _slot_decoded(slot) > 0:
      continue
    prompt_tokens = _slot_int(slot, "n_prompt_tokens")
    if prompt_tokens <= 0:
      return None
    cached = min(prompt_tokens, max(0, _slot_int(slot, "n_prompt_tokens_cache")))
    uncached = prompt_tokens - cached
    if uncached <= 0:
      return None
    processed = max(0, _slot_int(slot, "n_prompt_tokens_processed"))
    if processed > uncached or uncached - processed <= 0:
      return None
    return {
      "promptTokens": prompt_tokens,
      "cachedTokens": cached,
      "uncachedTokens": uncached,
      "uncachedLeft": uncached - processed,
      "progressPercent": round(100 * processed / uncached),
    }
  return None


def fetch_runtime_slots(runtime_entry: Dict[str, Any]) -> Optional[List[Any]]:
  """Best-effort /slots probe for llama.cpp-family runtimes.

  Returns None when the runtime is not a slot-probing kind, has no
  configured URL, or the probe fails; status consumers treat None as
  unknown rather than idle.
  """
  runtime_name = normalize_text(runtime_entry.get("runtimeName")).lower()
  runtime_mode = normalize_text(runtime_entry.get("runtimeMode")).lower()
  if runtime_name not in {"llama.cpp", "glimmer", "strata", "qwen4_fast"} and not runtime_mode.startswith("llama.cpp"):
    return None
  runtime_url = normalize_text(runtime_entry.get("runtimeUrl")).rstrip("/")
  if not runtime_url:
    return None
  try:
    with urlopen(Request(f"{runtime_url}/slots", method="GET"), timeout=2) as response:
      slots = json.loads(response.read().decode("utf-8", errors="replace"))
  except Exception:
    return None
  return slots if isinstance(slots, list) and slots else None


def runtime_slot_telemetry(runtime_entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
  """Single-probe stage, prompt progress and slot count for status."""
  slots = fetch_runtime_slots(runtime_entry)
  if slots is None:
    return None
  return {
    "stage": inference_stage_from_slots(slots),
    "promptProgress": slot_prompt_progress(slots),
    "slotCount": len(slots),
  }


def runtime_stage_from_jobs(runtime_name: str) -> Optional[str]:
  """Fallback stage from local job/chunk state when /slots is unusable.

  bel-server's /slots blocks for the whole request, so during generation
  the probe always times out. A running job with published chunks is
  decoding; a running job with none yet is still prefilling. Only
  locally executed jobs count; forwarded jobs belong to the peer.
  """
  name = normalize_text(runtime_name).lower()
  if not name:
    return None
  with _LOCK:
    jobs = list(_JOBS.values())
    chunk_counts = {
      job_id: len(window) for job_id, window in _JOB_CHUNKS.items()
    }
  running = [
    job for job in jobs
    if normalize_text(job.get("runtimeName")).lower() == name
    and normalize_text(job.get("status")).lower() == "running"
    and not bool(job.get("forwarded", False))
  ]
  if not running:
    return None
  if any(chunk_counts.get(normalize_text(job.get("remoteJobId")), 0) > 0 for job in running):
    return "decoding"
  return "prefill"


def runtime_inference_stage(runtime_entry: Dict[str, Any]) -> Optional[str]:
  """Best-effort current inference stage for llama.cpp-family runtimes."""
  job_stage = runtime_stage_from_jobs(runtime_entry.get("runtimeName"))
  if job_stage:
    return job_stage
  telemetry = runtime_slot_telemetry(runtime_entry)
  return telemetry.get("stage") if telemetry else None


def llama_cpp_model_names(runtime_entry: Optional[Dict[str, Any]] = None) -> List[str]:
  response = request_llama_cpp_json("/v1/models", None, timeout_sec=8, runtime_entry=runtime_entry)
  entries = response.get("data") if isinstance(response.get("data"), list) else []
  return sorted({normalize_text(item.get("id")) for item in entries if isinstance(item, dict) and normalize_text(item.get("id"))})


def qwen4_fast_runtime_url(runtime_entry: Optional[Dict[str, Any]] = None) -> str:
  entry_url = normalize_text((runtime_entry or {}).get("runtimeUrl"))
  return (entry_url or normalize_text(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_RUNTIME_URL"))).rstrip("/")


def request_qwen4_fast_json(
  pathname: str,
  payload: Optional[Dict[str, Any]] = None,
  timeout_sec: int = 30,
  runtime_entry: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
  base_url = qwen4_fast_runtime_url(runtime_entry)
  if not base_url:
    raise RuntimeError("qwen4_fast runtime URL is not configured")
  url = f"{base_url}/{pathname.lstrip('/')}"
  method = "GET" if payload is None else "POST"
  body = None if payload is None else json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
  request = Request(url, data=body, headers={"Content-Type": "application/json"}, method=method)
  try:
    with urlopen(request, timeout=max(1, int(timeout_sec))) as response:
      parsed = json.loads(response.read().decode("utf-8") or "{}")
  except HTTPError as err:
    detail = err.read().decode("utf-8", errors="replace")
    raise RuntimeError(f"qwen4_fast API request failed ({err.code}): {detail or 'HTTP error'}") from err
  except URLError as err:
    raise RuntimeError(f"qwen4_fast API request failed: {err.reason}") from err
  except (TypeError, json.JSONDecodeError) as err:
    raise RuntimeError("qwen4_fast API returned invalid JSON") from err
  if not isinstance(parsed, dict):
    raise RuntimeError("qwen4_fast API response must be a JSON object")
  return parsed


def qwen4_fast_model_names(runtime_entry: Optional[Dict[str, Any]] = None) -> List[str]:
  response = request_qwen4_fast_json("/v1/models", None, timeout_sec=8, runtime_entry=runtime_entry)
  entries = response.get("data") if isinstance(response.get("data"), list) else []
  return sorted({normalize_text(item.get("id")) for item in entries if isinstance(item, dict) and normalize_text(item.get("id"))})


def strata_context_options() -> List[int]:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_CONTEXT_OPTIONS"))
  values = []
  for part in raw.split(",") if raw else ["8192", "16384", "32768", "65536"]:
    try:
      value = int(part.strip())
    except (TypeError, ValueError):
      continue
    if 8192 <= value <= 262144:
      values.append(value)
  return sorted(set(values))


def strata_context_status(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get("strata") or {}
  required = (
    normalize_text(entry.get("contextConfigPath")),
    normalize_text(entry.get("contextSystemdUnit")),
    normalize_text(entry.get("contextAgentSocket"))
  )
  if not all(required):
    raise RuntimeError("Strata context restart is not configured in GPU Housekeeper")
  options = strata_context_options()
  if not options:
    raise RuntimeError("Strata context restart has no valid configured context options")
  status = request_strata_json("/v1/status", None, timeout_sec=8)
  current = status.get("max_context") or (status.get("context") or {}).get("max_positions")
  if not isinstance(current, int) or current <= 0:
    raise RuntimeError("Strata status did not report its active context length")
  return {
    "runtimeName": "strata",
    "contextLength": current,
    "defaultContextLength": int(entry.get("defaultContextLength") or 32768),
    "options": options,
    "loaded": status.get("loaded") is True,
    "configured": True
  }


def change_strata_context(context_length: Any, runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get("strata") or {}
  try:
    requested = int(context_length)
  except (TypeError, ValueError):
    raise RuntimeError("contextLength must be an integer")
  available = strata_context_status(runtime_registry)
  if requested not in available["options"]:
    raise RuntimeError(f"unsupported Strata context length {requested}; available: {', '.join(str(value) for value in available['options'])}")
  if requested == available["contextLength"]:
    return {**available, "changed": False, "message": "Strata is already configured for this context"}

  device_id = normalize_text(entry.get("deviceId")) or "gpu0"
  gate = execution_gate_for(device_id)
  if not gate.try_acquire_exclusive():
    return {
      **available,
      "changed": False,
      "busy": True,
      "message": "GPU Housekeeper cannot restart Strata while managed GPU work is active"
    }
  try:
    live = request_strata_json("/v1/status", None, timeout_sec=8)
    activity = live.get("activity") if isinstance(live.get("activity"), dict) else {}
    if int(activity.get("in_flight") or 0) > 0:
      return {
        **available,
        "changed": False,
        "busy": True,
        "message": "Strata reports an in-flight request; context was not changed"
      }
    if live.get("loaded") is True:
      request_strata_json("/v1/unload", {}, timeout_sec=300)

    agent_socket = normalize_text(entry.get("contextAgentSocket"))
    image = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_HELPER_IMAGE")) or "liberit/gpu-housekeeper:latest"
    args = [
      "run", "--rm", "--pull=never", "--network", "host",
      "-v", f"{agent_socket}:/run/pyash-strata-context-agent.sock:rw",
    ]
    args.extend([
      "--entrypoint", "python3", image,
      "/service/strata_context_client.py",
      "--socket", "/run/pyash-strata-context-agent.sock",
      "--context", str(requested),
    ])
    result = run_docker(args, timeout_sec=210)
    if not result.get("success"):
      raise RuntimeError(normalize_text(result.get("message")) or "Strata context restart helper failed")
    refreshed = strata_context_status(runtime_registry)
    if refreshed["contextLength"] != requested:
      raise RuntimeError(f"Strata restarted but reports context {refreshed['contextLength']}, expected {requested}")
    return {**refreshed, "changed": True, "message": f"Strata restarted with {requested}-token context; model remains unloaded until its next request"}
  finally:
    gate.release(shared=False)


def preview_capacity(payload: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  job_spec = payload.get("jobSpec")
  if not isinstance(job_spec, dict):
    return {
      "feasible": False,
      "error": "jobSpec must be map for capacity preview"
    }
  job = {
    "runtimeName": normalize_text(payload.get("runtimeName")),
    "profileName": normalize_text(payload.get("profileName")),
    "deviceId": normalize_text(payload.get("deviceId")),
    "dischargeAllowed": payload.get("dischargeAllowed", True) is not False,
    "jobSpec": job_spec
  }
  try:
    plan = capacity_plan_for_job(job, runtime_registry)
  except RuntimeError as err:
    return {
      "feasible": False,
      "decision": "invalid-request",
      "error": normalize_text(err)
    }
  plan["feasible"] = plan.get("decision") in {"not-requested", "fits", "reclaim-available"}
  plan["dryRun"] = True
  return plan


def list_runtime_statuses(runtime_registry: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
  out = []
  for runtime_name in sorted(runtime_registry.keys()):
    entry = runtime_registry[runtime_name]
    status = parse_runtime_status(entry)
    model_label = normalize_text(entry.get("modelLabel"))
    if model_label:
      status["modelLabel"] = model_label
    normalized_runtime_name = normalize_text(runtime_name).lower()
    launch_config = status.get("launchConfig") if isinstance(status.get("launchConfig"), dict) else {}
    if not launch_config and normalized_runtime_name in {"llama.cpp", "glimmer"}:
      launch_config = cached_launch_config(normalize_text(entry.get("containerName")))
      if launch_config:
        status["launchConfig"] = launch_config
    if normalized_runtime_name in LLM_POOL_RUNTIME_JOB_KINDS:
      status["runtimeMode"] = normalize_text(entry.get("runtimeMode")).lower()
      status["canStart"] = bool(entry.get("beginAction") or entry.get("containerName"))
      try:
        default_context = max(0, int(entry.get("defaultContextLength") or 0))
      except (TypeError, ValueError, OverflowError):
        default_context = 0
      try:
        observed_context = max(0, int(status.get("contextLength") or 0))
      except (TypeError, ValueError, OverflowError):
        observed_context = 0
      launch_context = (
        llama_cpp_launch_context_length(launch_config)
        if normalized_runtime_name in {"llama.cpp", "glimmer"}
        else 0
      )
      effective_default_context = launch_context or default_context
      if not observed_context:
        observed_context = launch_context or default_context
      status["contextLength"] = observed_context
      # When the container launch args declare a context, they replace the
      # parallel env default as the admission ceiling too; otherwise a stale
      # env value would still min() away the container's real 256k window.
      status["defaultContextLength"] = effective_default_context
      configured_capabilities = normalize_llm_capabilities(entry.get("llmCapabilities"))
      if configured_capabilities is not None:
        status["llmCapabilities"] = sorted(configured_capabilities)
      if normalized_runtime_name == "strata":
        status["modelAliases"] = strata_model_aliases(entry, status)
    if normalize_text(runtime_name).lower() == "llama.cpp":
      status["openaiModelId"] = openai_model_id({"llama.cpp": entry})
      properties = llama_cpp_runtime_properties(entry)
      status["visionAvailable"] = llama_cpp_vision_from_properties(properties)
      observed_context = llama_cpp_context_from_properties(properties)
      if observed_context:
        status["contextLength"] = observed_context
    elif normalize_text(runtime_name).lower() == "glimmer":
      status["openaiModelId"] = normalize_text(entry.get("openaiModelId"))
      properties = llama_cpp_runtime_properties(entry)
      status["visionAvailable"] = llama_cpp_vision_from_properties(properties)
      observed_context = llama_cpp_context_from_properties(properties)
      if observed_context:
        status["contextLength"] = observed_context
    if normalized_runtime_name in {"llama.cpp", "glimmer"}:
      if observed_context:
        status["observedContextLength"] = observed_context
      status["contextLength"] = admission_context(status)
    status["concurrencySafe"] = bool(entry.get("concurrencySafe", False))
    status["exclusiveHostGpu"] = bool(entry.get("exclusiveHostGpu", False))
    status["deviceId"] = normalize_text(entry.get("deviceId"))
    if normalize_text(status.get("status")).lower() == "running":
      telemetry = runtime_slot_telemetry(entry)
      if telemetry:
        if telemetry.get("promptProgress"):
          status["promptProgress"] = telemetry["promptProgress"]
        if telemetry.get("slotCount"):
          status["slotCount"] = telemetry["slotCount"]
      # When a job is executing locally, chunk activity is authoritative:
      # some builds report a stale idle / block /slots for the whole
      # request. Slot telemetry only decides the stage when idle.
      job_stage = runtime_stage_from_jobs(runtime_name)
      if job_stage:
        status["stage"] = job_stage
      elif telemetry and telemetry.get("stage"):
        status["stage"] = telemetry["stage"]
    if launch_config:
      # Effective settings verified from the container launch args.
      if "cacheRamMb" in launch_config:
        status["cacheRamMb"] = launch_config["cacheRamMb"]
      status["cacheRamKnown"] = "cacheRamMb" in launch_config
      if "cacheDiskMb" in launch_config:
        status["cacheDiskMb"] = launch_config["cacheDiskMb"]
      status["snapshotCache"] = bool(launch_config.get("slotSavePath"))
      if "parallelSlots" in launch_config:
        status["parallelSlots"] = launch_config["parallelSlots"]
      if normalize_text(runtime_name).lower() == "glimmer" and status.get("snapshotCache"):
        with _LOCK:
          snapshot_count = len(_GLIMMER_SNAPSHOTS)
          most_recent_tag = session_display_tag(next(reversed(_GLIMMER_SNAPSHOTS))) if snapshot_count else ""
        status["snapshotSummary"] = {
          "lastAction": _SNAPSHOT_HEALTH,
          "count": snapshot_count,
          "mostRecentTag": most_recent_tag,
        }
    else:
      try:
        configured_cache_ram = max(0, int(entry.get("cacheRamMb") or 0))
      except (TypeError, ValueError, OverflowError):
        configured_cache_ram = 0
      if configured_cache_ram:
        status["cacheRamMb"] = configured_cache_ram
        status["cacheRamKnown"] = True
    out.append(status)
  return out


def native_runtime_process_id(command: str, arguments: Optional[List[Any]] = None) -> Optional[int]:
  configured_arguments = arguments if arguments else ["serve"]
  expected = [normalize_text(command), *[str(value) for value in configured_arguments]]
  if not expected[0]:
    return None
  try:
    proc = subprocess.run(
      ["ps", "-axo", "pid=,command="], check=True, capture_output=True,
      text=True, timeout=5
    )
  except Exception:
    return None
  for line in normalize_text(proc.stdout).splitlines():
    fields = line.strip().split(None, 1)
    if len(fields) != 2:
      continue
    try:
      actual = shlex.split(fields[1])
    except ValueError:
      continue
    if actual != expected:
      continue
    try:
      return int(fields[0])
    except ValueError:
      return None
  return None


def stop_native_runtime_process(
  runtime_name: str,
  command: str,
  process: Optional[subprocess.Popen],
  arguments: Optional[List[Any]] = None
) -> Dict[str, Any]:
  configured_arguments = arguments if arguments else ["serve"]
  pid = int(process.pid) if process is not None else native_runtime_process_id(command, configured_arguments)
  if not pid:
    return {
      "success": False,
      "status": "unknown",
      "message": "no process matching the configured native runtime executable was found"
    }
  try:
    if process is not None:
      process.terminate()
      try:
        process.wait(timeout=15)
      except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    else:
      os.kill(pid, signal.SIGTERM)
      deadline = time.monotonic() + 15
      while native_runtime_process_id(command, configured_arguments) == pid and time.monotonic() < deadline:
        time.sleep(0.2)
      if native_runtime_process_id(command, configured_arguments) == pid:
        os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while native_runtime_process_id(command, configured_arguments) == pid and time.monotonic() < deadline:
          time.sleep(0.1)
    if native_runtime_process_id(command, configured_arguments) == pid:
      return {"success": False, "status": "running", "message": "configured native runtime did not stop"}
  except Exception as err:
    return {"success": False, "status": "defective", "message": normalize_text(err) or "native runtime stop failed"}
  _NATIVE_RUNTIME_PROCESSES.pop(runtime_name, None)
  return {"success": True, "status": "stopped", "message": "Housekeeper-stopped configured native runtime process"}


def runtime_action(runtime_registry: Dict[str, Dict[str, Any]], runtime_name: str, action_key: str) -> Dict[str, Any]:
  entry = runtime_registry.get(runtime_name)
  if not entry:
    return {
      "success": False,
      "status": "missing",
      "message": f"runtime not managed: {runtime_name}"
    }

  if normalize_text(entry.get("actionDriver")).lower() == "kubernetes":
    try:
      if action_key == "beginAction":
        return kubernetes_runtime.set_replicas(entry, 1)
      if action_key == "stopAction":
        scaled = kubernetes_runtime.set_replicas(entry, 0)
        if not scaled.get("success"):
          return scaled
        timeout_sec = max(1, int(entry.get("runtimeActionTimeoutSec") or 1800))
        if not kubernetes_runtime.wait_for_replicas(entry, 0, timeout_sec):
          return {
            "success": False,
            "status": "timeout",
            "message": "Kubernetes Ollama pod did not fully stop; GPU reservation remains active"
          }
        return {
          "success": True,
          "status": "stopped",
          "message": "Kubernetes Ollama pod stopped and released its GPU reservation"
        }
      if action_key == "restartAction":
        timeout_sec = max(2, int(entry.get("runtimeActionTimeoutSec") or 1800))
        return kubernetes_runtime.restart(entry, timeout_sec)
      return {"success": False, "status": "invalid", "message": f"unsupported Kubernetes action: {action_key}"}
    except Exception as err:
      return {"success": False, "status": "defective", "message": normalize_text(err) or "Kubernetes runtime action failed"}

  if normalize_text(entry.get("actionDriver")).lower() == "strata-cli":
    command = normalize_text(entry.get("runtimeCommand"))
    if not command:
      return {"success": False, "status": "defective", "message": "Strata runtimeCommand not configured"}
    if action_key not in {"beginAction", "stopAction", "restartAction"}:
      return {"success": False, "status": "invalid", "message": f"unsupported Strata CLI action: {action_key}"}
    if action_key == "beginAction" and parse_runtime_status(entry).get("status") == "running":
      return {"success": True, "status": "running", "message": "Strata API is already available"}
    try:
      timeout_sec = max(1, int(entry.get("runtimeActionTimeoutSec") or 1800))
    except (TypeError, ValueError):
      timeout_sec = 1800

    def invoke(configured_action: str) -> Dict[str, Any]:
      arguments = entry.get(configured_action)
      if not isinstance(arguments, list) or not arguments:
        return {"success": False, "status": "defective", "message": f"Strata {configured_action} not configured"}
      try:
        result = subprocess.run(
          [command, *[str(value) for value in arguments]],
          capture_output=True,
          text=True,
          timeout=timeout_sec
        )
      except subprocess.TimeoutExpired:
        return {"success": False, "status": "timeout", "message": f"Strata CLI {configured_action} timed out after {timeout_sec}s"}
      except Exception as err:
        return {"success": False, "status": "defective", "message": normalize_text(err) or "Strata CLI action failed"}
      detail = normalize_text(result.stderr or result.stdout)
      if result.returncode != 0:
        return {"success": False, "status": "defective", "message": detail or f"Strata CLI exited {result.returncode}"}
      return {
        "success": True,
        "status": "starting" if configured_action == "beginAction" else "stopped",
        "message": detail or "Strata CLI action completed"
      }

    if action_key == "restartAction":
      stopped = invoke("stopAction")
      if not stopped.get("success"):
        return stopped
      return invoke("beginAction")
    return invoke(action_key)

  if normalize_text(entry.get("actionDriver")).lower() == "native-process":
    with _NATIVE_RUNTIME_LOCK:
      command = normalize_text(entry.get("runtimeCommand"))
      if not command:
        return {"success": False, "status": "defective", "message": "runtimeCommand not configured"}
      current_process = _NATIVE_RUNTIME_PROCESSES.get(runtime_name)
      if current_process is not None and current_process.poll() is not None:
        _NATIVE_RUNTIME_PROCESSES.pop(runtime_name, None)
        current_process = None
      if action_key not in {"beginAction", "stopAction", "restartAction"}:
        return {"success": False, "status": "invalid", "message": f"unsupported native process action: {action_key}"}
      if action_key == "stopAction":
        arguments = entry.get("beginAction") if isinstance(entry.get("beginAction"), list) and entry.get("beginAction") else ["serve"]
        return stop_native_runtime_process(runtime_name, command, current_process, arguments)
      if action_key == "restartAction":
        arguments = entry.get("beginAction") if isinstance(entry.get("beginAction"), list) and entry.get("beginAction") else ["serve"]
        result = stop_native_runtime_process(runtime_name, command, current_process, arguments)
        if not result.get("success"):
          return result
        current_process = None
      if current_process is None:
        if parse_runtime_status(entry).get("status") == "running":
          return {"success": True, "status": "running", "message": "native runtime is already available"}
        env = os.environ.copy()
        runtime_env = entry.get("runtimeEnvironment") if isinstance(entry.get("runtimeEnvironment"), dict) else {}
        env.update({str(key): str(value) for key, value in runtime_env.items()})
        arguments = entry.get("beginAction") if isinstance(entry.get("beginAction"), list) and entry.get("beginAction") else ["serve"]
        log_path = normalize_text(entry.get("runtimeLogPath"))
        try:
          if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            log_handle = open(log_path, "a", encoding="utf-8")
          else:
            log_handle = open(os.devnull, "w", encoding="utf-8")
          try:
            process = subprocess.Popen(
              [command, *[str(value) for value in arguments]],
              stdin=subprocess.DEVNULL,
              stdout=log_handle,
              stderr=subprocess.STDOUT,
              env=env,
              cwd=normalize_text(entry.get("workingDirectory")) or None,
              start_new_session=True
            )
          finally:
            log_handle.close()
        except Exception as err:
          return {"success": False, "status": "defective", "message": normalize_text(err) or "native runtime start failed"}
        _NATIVE_RUNTIME_PROCESSES[runtime_name] = process
      return {"success": True, "status": "starting", "message": "Housekeeper started the native runtime process"}

  if normalize_text(entry.get("actionDriver")).lower() == "launchd-agent":
    label = normalize_text(entry.get("launchdLabel"))
    plist_path = normalize_text(entry.get("launchdPlist"))
    domain = normalize_text(entry.get("launchdDomain")).lower() or "gui"
    domain_target = f"{domain}/{os.getuid()}"
    target = f"{domain_target}/{label}" if label else ""
    try:
      if not label or not plist_path:
        raise RuntimeError("launchdLabel and launchdPlist are required for launchd-agent actions")
      if action_key == "stopAction":
        proc = subprocess.run(
          ["launchctl", "bootout", target],
          capture_output=True, text=True, timeout=15
        )
      elif action_key in {"beginAction", "restartAction"}:
        proc = subprocess.run(
          ["launchctl", "kickstart", "-k", target],
          capture_output=True, text=True, timeout=15
        )
        if proc.returncode != 0:
          bootstrap = subprocess.run(
            ["launchctl", "bootstrap", domain_target, plist_path],
            capture_output=True, text=True, timeout=15
          )
          if bootstrap.returncode == 0:
            proc = subprocess.run(
              ["launchctl", "kickstart", "-k", target],
              capture_output=True, text=True, timeout=15
            )
      else:
        raise RuntimeError(f"unsupported launchd action: {action_key}")
      success = proc.returncode == 0
      message = normalize_text(proc.stderr or proc.stdout) or (
        "launchd action completed" if success else "launchd action failed"
      )
    except Exception as err:
      success = False
      message = normalize_text(err) or "launchd action failed"
    current = parse_runtime_status(entry)
    if action_key == "stopAction" and success:
      current = {**current, "status": "stopped", "message": "native Ollama LaunchAgent stopped"}
    return {
      "success": success,
      "status": current.get("status", "unknown"),
      "message": message
    }

  args = entry.get(action_key)
  if not isinstance(args, list) or len(args) == 0:
    return {
      "success": False,
      "status": "defective",
      "message": f"{action_key} not configured"
    }

  docker_result = run_docker([str(value) for value in args], timeout_sec=15)
  current = parse_runtime_status(entry)
  return {
    "success": bool(docker_result.get("success")),
    "status": current.get("status", "unknown"),
    "message": docker_result.get("message") or current.get("message") or ""
  }


def ollama_runtime_url() -> str:
  return normalize_text(os.environ.get("OLLAMA_RUNTIME_URL")) or "http://host.docker.internal:11434"


def comfyui_runtime_url() -> str:
  return normalize_text(os.environ.get("COMFYUI_RUNTIME_URL")) or "http://host.docker.internal:8188"


def request_comfyui_json(
  pathname: str,
  payload: Optional[Dict[str, Any]] = None,
  timeout_sec: int = 600,
  runtime_entry: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
  base = (
    normalize_text((runtime_entry or {}).get("runtimeUrl"))
    or normalize_text(os.environ.get("COMFYUI_RUNTIME_URL"))
    or "http://host.docker.internal:8188"
  ).rstrip("/")
  url = f"{base}/{pathname.lstrip('/')}"
  data = None if payload is None else json.dumps(payload).encode("utf-8")
  req = Request(url, data=data, headers={"Content-Type": "application/json"})
  if payload is None:
    req.get_method = lambda: "GET"
  try:
    with urlopen(req, timeout=max(1, timeout_sec)) as response:
      raw = response.read().decode("utf-8")
  except HTTPError as err:
    detail = ""
    try:
      detail = err.read().decode("utf-8")
    except Exception:
      detail = str(err)
    raise RuntimeError(f"comfyui request failed {err.code}: {detail}")
  except URLError as err:
    raise RuntimeError(f"comfyui request failed: {err.reason}")

  try:
    parsed = json.loads(raw or "{}")
  except Exception:
    parsed = {}
  if isinstance(parsed, dict):
    return parsed
  return {"value": parsed}


MAX_COMFYUI_AUDIO_BYTES = 64 * 1024 * 1024


def set_nested_value(target: Dict[str, Any], dotted_path: str, value: Any) -> None:
  parts = [part for part in str(dotted_path or "").split(".") if part]
  if not parts:
    raise RuntimeError("comfyui audio prompt path is required")
  current: Any = target
  for part in parts[:-1]:
    if not isinstance(current, dict):
      raise RuntimeError("comfyui audio prompt path is invalid")
    child = current.get(part)
    if not isinstance(child, dict):
      child = {}
      current[part] = child
    current = child
  if not isinstance(current, dict):
    raise RuntimeError("comfyui audio prompt path is invalid")
  current[parts[-1]] = value


def upload_comfyui_audio(audio_input: Dict[str, Any]) -> str:
  """Upload caller-provided audio from the housekeeper's provider network."""
  if not isinstance(audio_input, dict):
    raise RuntimeError("comfyui audioInput must be a map")
  encoded = normalize_text(audio_input.get("dataBase64"))
  if not encoded:
    raise RuntimeError("comfyui audioInput.dataBase64 is required")
  try:
    audio_bytes = base64.b64decode(encoded, validate=True)
  except (ValueError, TypeError, binascii.Error) as err:
    raise RuntimeError(f"comfyui audioInput.dataBase64 is invalid: {err}") from err
  if not audio_bytes:
    raise RuntimeError("comfyui audioInput is empty")
  if len(audio_bytes) > MAX_COMFYUI_AUDIO_BYTES:
    raise RuntimeError("comfyui audioInput exceeds the 64 MiB limit")

  raw_name = normalize_text(audio_input.get("filename")) or "audio.opus"
  safe_name = Path(raw_name.replace("\\", "/")).name
  safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", safe_name).strip("._") or "audio.opus"
  content_type = normalize_text(audio_input.get("contentType")) or "application/octet-stream"
  if any(char in content_type for char in "\r\n"):
    raise RuntimeError("comfyui audioInput.contentType is invalid")
  # ComfyUI versions differ in which upload route/field they expose for
  # audio. Keep the same compatibility order as the direct runner, while
  # making every attempt from the Housekeeper's provider network.
  targets = [
    ("/upload/audio", "audio"),
    ("/upload/audio", "image"),
    ("/upload/image", "image"),
  ]
  failures: List[str] = []
  for endpoint, field in targets:
    boundary = f"----pyash-housekeeper-{uuid.uuid4().hex}"
    fields = [
      ("type", "input"),
      ("overwrite", "true"),
    ]
    chunks: List[bytes] = []
    for name, value in fields:
      chunks.extend([
        f"--{boundary}\r\n".encode("utf-8"),
        f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
        value.encode("utf-8"),
        b"\r\n",
      ])
    chunks.extend([
      f"--{boundary}\r\n".encode("utf-8"),
      f'Content-Disposition: form-data; name="{field}"; filename="{safe_name}"\r\n'.encode("utf-8"),
      f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
      audio_bytes,
      b"\r\n",
      f"--{boundary}--\r\n".encode("utf-8"),
    ])
    body = b"".join(chunks)
    url = f"{comfyui_runtime_url().rstrip('/')}{endpoint}"
    req = Request(
      url,
      data=body,
      headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
      with urlopen(req, timeout=120) as response:
        raw = response.read().decode("utf-8")
    except HTTPError as err:
      detail = ""
      try:
        detail = err.read().decode("utf-8")
      except Exception:
        detail = str(err)
      failures.append(f"{endpoint} ({field}) {err.code}: {detail}")
      continue
    except URLError as err:
      raise RuntimeError(f"comfyui audio upload failed: {err.reason}") from err
    try:
      payload = json.loads(raw or "{}")
    except Exception:
      failures.append(f"{endpoint} ({field}) returned invalid JSON")
      continue
    uploaded = normalize_text(payload.get("name") or payload.get("filename") or payload.get("file")) if isinstance(payload, dict) else ""
    if not uploaded:
      failures.append(f"{endpoint} ({field}) returned no filename")
      continue
    subfolder = normalize_text(payload.get("subfolder")) if isinstance(payload, dict) else ""
    clean_subfolder = subfolder.strip("/\\")
    return f"{clean_subfolder}/{uploaded}" if clean_subfolder else uploaded
  detail = "; ".join(failures) or "no compatible upload route"
  raise RuntimeError(f"comfyui audio upload failed: {detail}")


def read_ollama_stream(response, on_chunk) -> Dict[str, Any]:
  parts = {"content": [], "response": [], "thinking": []}
  message = {}
  tools = []
  for line in response:
    if not line.strip():
      continue
    event = json.loads(line)
    if not isinstance(event, dict) or event.get("error"):
      raise RuntimeError(event.get("error") if isinstance(event, dict) else "invalid Ollama event")
    delta = event.get("message", event)
    if "message" in event:
      message.update(delta)
      tools.extend(delta.get("tool_calls") or [])
    for field, values in parts.items():
      if isinstance(delta.get(field), str):
        values.append(delta[field])
    on_chunk(event)
    if event.get("done") is True:
      result = dict(event)
      target = result
      if message:
        target = result["message"] = message
        if tools:
          message["tool_calls"] = tools
      for field, values in parts.items():
        if values:
          target[field] = "".join(values)
      return result
  raise RuntimeError("incomplete Ollama stream")


def request_ollama_json(
  pathname: str,
  payload: Optional[Dict[str, Any]] = None,
  timeout_sec: int = 600,
  cancel_event=None,
  on_chunk=None
) -> Dict[str, Any]:
  base = ollama_runtime_url().rstrip("/")
  url = f"{base}/{pathname.lstrip('/')}"
  data = None if payload is None else json.dumps(payload).encode("utf-8")

  method = "POST" if payload is not None else "GET"
  cancel_event = cancel_event or getattr(_JOB_CONTEXT, "cancel_event", None)

  if cancel_event is not None:
    if cancel_event.is_set():
      raise CancelledJobError("Ollama inference cancelled")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
      raise RuntimeError(f"invalid Ollama runtime URL: {url}")
    connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(parsed.hostname, parsed.port, timeout=max(1, timeout_sec))
    stop_watcher = threading.Event()

    def close_connection_on_cancel() -> None:
      while not stop_watcher.wait(0.02):
        if cancel_event.is_set():
          active_socket = connection.sock
          if active_socket is not None:
            try:
              active_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
              pass
          connection.close()
          return

    watcher = threading.Thread(target=close_connection_on_cancel, name="ollama-cancel-watch", daemon=True)
    watcher.start()

    request_path = parsed.path or "/"
    if parsed.query:
      request_path = f"{request_path}?{parsed.query}"
    try:
      connection.request(
        method,

        request_path,
        body=data,
        headers={"Content-Type": "application/json"}
      )
      response = connection.getresponse()
      if on_chunk and response.status < 400:
        return read_ollama_stream(response, on_chunk)
      raw = response.read().decode("utf-8")
      if cancel_event.is_set():
        raise CancelledJobError("Ollama inference cancelled")
      if response.status >= 400:
        raise RuntimeError(f"ollama request failed {response.status}: {raw}")
    except CancelledJobError:
      raise
    except Exception as err:
      if cancel_event.is_set():
        raise CancelledJobError("Ollama inference cancelled") from err
      raise RuntimeError(f"ollama request failed: {normalize_text(err)}") from err
    finally:
      stop_watcher.set()
      connection.close()

      watcher.join(timeout=0.1)

  else:
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    if payload is None:
      req.get_method = lambda: "GET"
    try:
      with urlopen(req, timeout=max(1, timeout_sec)) as response:
        if on_chunk:
          return read_ollama_stream(response, on_chunk)
        raw = response.read().decode("utf-8")
    except HTTPError as err:
      detail = ""
      try:
        detail = err.read().decode("utf-8")
      except Exception:
        detail = str(err)
      raise RuntimeError(f"ollama request failed {err.code}: {detail}")
    except URLError as err:
      raise RuntimeError(f"ollama request failed: {err.reason}")

  try:
    parsed = json.loads(raw or "{}")
  except Exception:
    parsed = {}
  if isinstance(parsed, dict):
    return parsed
  return {"value": parsed}


def ollama_model_catalog(force: bool = False) -> Dict[str, Any]:
  now = time.monotonic()
  try:
    ttl = max(0.0, min(300.0, float(os.environ.get("GPU_HOUSEKEEPER_OLLAMA_CATALOG_TTL_SEC", "30"))))
  except (TypeError, ValueError):
    ttl = 30.0
  with _LOCK:
    cached = dict(_OLLAMA_MODEL_CATALOG_CACHE)
  if not force and cached.get("observedAt") and now - float(cached.get("observedAt") or 0) <= ttl:
    return cached

  try:
    payload = request_ollama_json("/api/tags", None, timeout_sec=5)
    raw_models = payload.get("models") if isinstance(payload, dict) else []
    if not isinstance(raw_models, list):
      raise RuntimeError("Ollama model catalog response was malformed")
    models = []
    for item in raw_models:
      if not isinstance(item, dict):
        continue
      name = normalize_text(item.get("name") or item.get("model"))
      if not name:
        continue
      record = {"name": name}
      digest = normalize_text(item.get("digest"))
      if digest:
        record["digest"] = digest
      size = item.get("size")
      if isinstance(size, (int, float)) and size >= 0:
        record["size"] = int(size)
      details = item.get("details")
      if isinstance(details, dict):
        selected = {}
        for key in ("parameter_size", "quantization_level", "family", "context_length"):
          if key in details and details[key] not in (None, ""):
            selected[key] = details[key]
        if selected:
          record["details"] = selected
      advertised = item.get("capabilities")
      if isinstance(advertised, list):
        capabilities = [normalize_text(value) for value in advertised if normalize_text(value)]
        if capabilities:
          record["capabilities"] = capabilities
      models.append(record)
    result = {
      "observedAt": now,
      "available": True,
      "models": models,
      "error": ""
    }
  except Exception as err:
    result = {
      "observedAt": now,
      "available": False,
      "models": [],
      "error": normalize_text(err) or "Ollama model catalog unavailable"
    }
  with _LOCK:
    _OLLAMA_MODEL_CATALOG_CACHE.clear()
    _OLLAMA_MODEL_CATALOG_CACHE.update(result)
  return dict(result)


def reset_ollama_model_catalog_cache() -> None:
  with _LOCK:
    _OLLAMA_MODEL_CATALOG_CACHE.clear()
    _OLLAMA_MODEL_CATALOG_CACHE.update({
      "observedAt": 0.0,
      "available": False,
      "models": [],
      "error": "not observed"
    })


# ComfyUI loader nodes whose inputs name a model file. Placement is model-aware:
# a host is only eligible for a comfyui job when its ComfyUI has every model the
# workflow graph references (e.g. z_image_turbo_bf16 lives on macstudio, not here).
_COMFYUI_LOADER_MODEL_INPUTS: Dict[str, tuple] = {
  "UNETLoader": ("unet_name",),
  "CLIPLoader": ("clip_name",),
  "VAELoader": ("vae_name",),
  "CheckpointLoaderSimple": ("ckpt_name",),
  "LoraLoader": ("lora_name",),
}


def comfyui_required_model_requests(job: Dict[str, Any]) -> List[Dict[str, str]]:
  """Loader model references (class type, input, value) inside a comfyui workflow graph."""
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  prompt = comfyui_resolved_prompt(job_spec)
  required: List[Dict[str, str]] = []
  for node in prompt.values():
    if not isinstance(node, dict):
      continue
    class_type = normalize_text(node.get("class_type"))
    inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
    for input_name in _COMFYUI_LOADER_MODEL_INPUTS.get(class_type, ()):
      value = inputs.get(input_name)
      if isinstance(value, str) and normalize_text(value):
        required.append({"classType": class_type, "input": input_name, "value": normalize_text(value)})
  return required


def comfyui_model_catalog(force: bool = False) -> Dict[str, Any]:
  """Installed ComfyUI model files per loader class, cached with a TTL (mirrors the ollama catalog)."""
  now = time.monotonic()
  try:
    ttl = max(0.0, min(300.0, float(os.environ.get("GPU_HOUSEKEEPER_COMFYUI_CATALOG_TTL_SEC", "60"))))
  except (TypeError, ValueError):
    ttl = 60.0
  with _LOCK:
    cached = dict(_COMFYUI_MODEL_CATALOG_CACHE)
  if not force and cached.get("observedAt") and now - float(cached.get("observedAt") or 0) <= ttl:
    return cached

  models: Dict[str, Dict[str, List[str]]] = {}
  observed_any = False
  error = ""
  for class_type, input_names in _COMFYUI_LOADER_MODEL_INPUTS.items():
    try:
      info = request_comfyui_json(f"/object_info/{class_type}", None, timeout_sec=5)
    except Exception as err:
      error = normalize_text(err) or "ComfyUI model catalog unavailable"
      continue
    node = info.get(class_type) if isinstance(info, dict) else None
    node_input = node.get("input") if isinstance(node, dict) else None
    required = node_input.get("required") if isinstance(node_input, dict) else {}
    for input_name in input_names:
      spec_list = required.get(input_name) if isinstance(required, dict) else None
      if isinstance(spec_list, list) and spec_list and isinstance(spec_list[0], list):
        models.setdefault(class_type, {})[input_name] = [
          normalize_text(item) for item in spec_list[0] if normalize_text(item)
        ]
        observed_any = True
  result = {
    "observedAt": now,
    "available": observed_any,
    "models": models,
    "error": "" if observed_any else (error or "no ComfyUI model loaders observed")
  }
  with _LOCK:
    _COMFYUI_MODEL_CATALOG_CACHE.clear()
    _COMFYUI_MODEL_CATALOG_CACHE.update(result)
  return dict(result)


def reset_comfyui_model_catalog_cache() -> None:
  with _LOCK:
    _COMFYUI_MODEL_CATALOG_CACHE.clear()
    _COMFYUI_MODEL_CATALOG_CACHE.update({
      "observedAt": 0.0,
      "available": False,
      "models": {},
      "error": "not observed"
    })


def comfyui_missing_models(job: Dict[str, Any], catalog: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
  """Required loader models absent from the catalog; empty when nothing is missing or verifiable."""
  required = comfyui_required_model_requests(job)
  if not required:
    return []
  if catalog is None:
    catalog = comfyui_model_catalog()
  installed = catalog.get("models") if isinstance(catalog.get("models"), dict) else {}
  missing: List[Dict[str, str]] = []
  for request in required:
    allowed = (installed.get(request["classType"]) or {}).get(request["input"])
    if allowed is None:
      continue
    if request["value"] not in allowed:
      missing.append(request)
  return missing


def strata_model_catalog(runtime_registry: Dict[str, Dict[str, Any]], force: bool = False) -> Dict[str, Any]:
  now = time.monotonic()
  try:
    ttl = max(0.0, min(300.0, float(os.environ.get("GPU_HOUSEKEEPER_STRATA_CATALOG_TTL_SEC", "15"))))
  except (TypeError, ValueError):
    ttl = 15.0
  with _LOCK:
    cached = dict(_STRATA_MODEL_CATALOG_CACHE)
  if not force and cached.get("observedAt") and now - float(cached.get("observedAt") or 0) <= ttl:
    return cached

  entry = runtime_registry.get("strata")
  status = parse_runtime_status(entry) if entry else {"status": "missing", "message": "Strata runtime is not registered"}
  try:
    if not entry or normalize_text(status.get("status")).lower() not in {"running", "ready", "available"}:
      raise RuntimeError(normalize_text(status.get("message")) or "Strata runtime is unavailable")
    payload = request_strata_json("/v1/models", timeout_sec=5)
    raw_models = payload.get("data", payload.get("models"))
    if not isinstance(raw_models, list):
      raise RuntimeError("Strata model catalog response was malformed")
    models = []
    seen = set()
    for item in raw_models:
      name = normalize_text(item if isinstance(item, str) else (
        item.get("id") or item.get("name") or item.get("model") if isinstance(item, dict) else ""
      ))
      if not name or name in seen:
        continue
      seen.add(name)
      models.append({"name": name})
    aliases = strata_model_aliases(entry, status)
    for alias, model in sorted(aliases.items()):
      if alias in seen:
        continue
      seen.add(alias)
      models.append({"name": alias, "aliasOf": model, "logical": True})
    if not models:
      raise RuntimeError("Strata model catalog contains no model IDs")
    result = {
      "observedAt": now,
      "available": True,
      "models": models,
      "runtime": status,
      "error": ""
    }
  except Exception as err:
    result = {
      "observedAt": now,
      "available": False,
      "models": [],
      "runtime": status,
      "error": normalize_text(err) or "Strata model catalog unavailable"
    }
  with _LOCK:
    _STRATA_MODEL_CATALOG_CACHE.clear()
    _STRATA_MODEL_CATALOG_CACHE.update(result)
  return dict(result)


def llama_cpp_model_catalog(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get("llama.cpp")
  status = parse_runtime_status(entry) if entry else {"status": "missing", "message": "llama.cpp runtime is not registered"}
  try:
    if not entry or normalize_text(status.get("status")).lower() not in {"running", "ready", "available"}:
      raise RuntimeError(normalize_text(status.get("message")) or "llama.cpp runtime is unavailable")
    models = [{"name": name} for name in llama_cpp_model_names(entry)]
    if not models:
      raise RuntimeError("llama.cpp model catalog contains no model IDs")
    return {"available": True, "models": models, "runtime": status, "error": ""}
  except Exception as err:
    return {
      "available": False,
      "models": [],
      "runtime": status,
      "error": normalize_text(err) or "llama.cpp model catalog unavailable"
    }


def qwen4_fast_model_catalog(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get("qwen4_fast")
  status = parse_runtime_status(entry) if entry else {"status": "missing", "message": "qwen4_fast runtime is not registered"}
  try:
    if not entry or normalize_text(status.get("status")).lower() not in {"running", "ready", "available"}:
      raise RuntimeError(normalize_text(status.get("message")) or "qwen4_fast runtime is unavailable")
    models = [{"name": name} for name in qwen4_fast_model_names(entry)]
    if not models:
      raise RuntimeError("qwen4_fast model catalog contains no model IDs")
    return {"available": True, "models": models, "runtime": status, "error": ""}
  except Exception as err:
    return {
      "available": False,
      "models": [],
      "runtime": status,
      "error": normalize_text(err) or "qwen4_fast model catalog unavailable"
    }


def reset_strata_model_catalog_cache() -> None:
  with _LOCK:
    _STRATA_MODEL_CATALOG_CACHE.clear()
    _STRATA_MODEL_CATALOG_CACHE.update({
      "observedAt": 0.0,
      "available": False,
      "models": [],
      "error": "not observed"
    })


def ollama_model_entry(model_name: str, catalog: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
  wanted = normalize_text(model_name)
  source = catalog if isinstance(catalog, dict) else ollama_model_catalog()
  models = source.get("models") if isinstance(source, dict) else []
  if not isinstance(models, list):
    return None
  return next((item for item in models if isinstance(item, dict) and normalize_text(item.get("name")) == wanted), None)


def ollama_model_for_job(job: Dict[str, Any]) -> str:
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict):
    return ""
  kind = normalize_text(job_spec.get("kind")).lower()
  if kind not in {"ollama-generate", "ollama-chat"}:
    return ""
  payload = job_spec.get("payload") if isinstance(job_spec.get("payload"), dict) else job_spec
  return normalize_text(payload.get("model")) or normalize_text(job.get("profileName"))


def ollama_model_pull_allowed(model_name: str) -> bool:
  if not parse_bool_env("GPU_HOUSEKEEPER_ALLOW_MODEL_PULL", False):
    return False
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_MODEL_ALLOWLIST"))
  allowed = {
    item.strip()
    for item in raw.replace(";", ",").split(",")
    if item.strip()
  }
  return "*" in allowed or normalize_text(model_name) in allowed


def ollama_model_pull_disk_requirement_mb(model_size_estimate_mb: int) -> Dict[str, int]:
  """Reserve the estimated model size plus 25% headroom and at least 1 GiB."""
  size_mb = max(1, int(model_size_estimate_mb))
  buffer_mb = max(
    OLLAMA_MODEL_PULL_MIN_DISK_BUFFER_MB,
    math.ceil(size_mb * OLLAMA_MODEL_PULL_DISK_BUFFER_RATIO)
  )
  return {
    "modelSizeEstimateMb": size_mb,
    "bufferMb": buffer_mb,
    "requiredMb": size_mb + buffer_mb
  }


def memory_available_mb() -> Dict[str, Any]:
  if accelerator_memory_backend() == "apple-unified":
    telemetry = parse_apple_unified_memory()
    devices = telemetry.get("devices") if isinstance(telemetry, dict) else []
    if not telemetry.get("available") or not devices:
      return {"available": False, "error": telemetry.get("error") or "macOS memory telemetry unavailable"}
    device = devices[0]
    return {
      "available": True,
      "availableMb": int(device.get("systemAvailableMb") or 0),
      "totalMb": int(device.get("physicalTotalMb") or 0)
    }
  try:
    values = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
      for line in handle:
        if ":" not in line:
          continue
        key, raw = line.split(":", 1)
        fields = raw.strip().split()
        if fields and fields[0].isdigit():
          values[key.strip()] = int(fields[0]) // 1024
    available = values.get("MemAvailable")
    total = values.get("MemTotal")
    if available is None or total is None:
      raise RuntimeError("/proc/meminfo lacks MemAvailable")
    return {"available": True, "availableMb": available, "totalMb": total}
  except Exception as err:
    return {"available": False, "error": normalize_text(err) or "memory telemetry unavailable"}


def container_disk_available_mb(container_name: str, path_name: str) -> Dict[str, Any]:
  result = run_docker(["exec", container_name, "df", "-Pk", path_name], timeout_sec=15)
  if not result.get("success"):
    return {"available": False, "error": result.get("message") or "model-store disk telemetry unavailable"}
  rows = [line.strip().split() for line in normalize_text(result.get("stdout")).splitlines() if line.strip()]
  if len(rows) < 2:
    return {"available": False, "error": "model-store disk telemetry was malformed"}
  fields = rows[-1]
  if len(fields) < 4:
    return {"available": False, "error": "model-store disk telemetry was malformed"}
  try:
    available_mb = int(fields[3]) // 1024
  except (TypeError, ValueError):
    return {"available": False, "error": "model-store disk telemetry was malformed"}
  return {"available": True, "availableMb": max(0, available_mb), "path": path_name}


def host_disk_available_mb(path_name: str) -> Dict[str, Any]:
  try:
    proc = subprocess.run(
      ["df", "-Pk", path_name], check=True, capture_output=True,
      text=True, timeout=10
    )
  except Exception as err:
    return {"available": False, "error": normalize_text(err) or "model-store disk telemetry unavailable"}
  rows = [line.strip().split() for line in normalize_text(proc.stdout).splitlines() if line.strip()]
  if len(rows) < 2 or len(rows[-1]) < 4:
    return {"available": False, "error": "model-store disk telemetry was malformed"}
  try:
    available_mb = int(rows[-1][3]) // 1024
  except (TypeError, ValueError):
    return {"available": False, "error": "model-store disk telemetry was malformed"}
  return {"available": True, "availableMb": max(0, available_mb), "path": path_name}


def ollama_min_gpu_model_fraction() -> float:
  try:
    value = float(os.environ.get("GPU_HOUSEKEEPER_OLLAMA_MIN_GPU_MODEL_FRACTION", DEFAULT_OLLAMA_MIN_GPU_MODEL_FRACTION))
  except (TypeError, ValueError):
    value = DEFAULT_OLLAMA_MIN_GPU_MODEL_FRACTION
  return max(0.0, min(1.0, value))


def ollama_running_model_status() -> Dict[str, Any]:
  try:
    payload = request_ollama_json("/api/ps", None, timeout_sec=5)
  except Exception as err:
    return {"available": False, "models": [], "error": normalize_text(err) or "Ollama residency probe failed"}
  raw_models = payload.get("models") if isinstance(payload, dict) else None
  if not isinstance(raw_models, list):
    return {"available": False, "models": [], "error": "Ollama residency response was malformed"}
  models = []
  for item in raw_models:
    if not isinstance(item, dict):
      continue
    name = normalize_text(item.get("name") or item.get("model"))
    if not name:
      continue
    try:
      size = max(0, int(item.get("size") or 0))
      size_vram = max(0, int(item.get("size_vram") or 0))
    except (TypeError, ValueError):
      size = 0
      size_vram = 0
    try:
      context_length = max(0, int(item.get("context_length") or 0))
    except (TypeError, ValueError):
      context_length = 0
    fraction = (size_vram / size) if size > 0 else None
    resident = size > 0 and size_vram > 0 and fraction >= ollama_min_gpu_model_fraction()
    reason = "model weights are resident on GPU" if resident else (
      "Ollama loaded the model without GPU VRAM" if size_vram <= 0 else
      "Ollama did not report total model size for GPU residency verification" if fraction is None else
      f"Ollama model GPU residency is below threshold ({fraction:.0%} < {ollama_min_gpu_model_fraction():.0%})"
    )
    models.append({
      "name": name,
      "size": size,
      "sizeVram": size_vram,
      "gpuFraction": round(fraction, 4) if fraction is not None else None,
      **({"contextLength": context_length} if context_length else {}),
      "loaded": True,
      "gpuResident": resident,
      "reason": reason
    })
  return {"available": True, "models": models, "error": ""}


def annotate_ollama_process_vram(
  residency: Dict[str, Any],
  process_view: Dict[str, Any],
  memory_backend: str
) -> Dict[str, Any]:
  """Attribute process VRAM to a model only when Ollama has one resident model."""
  result = dict(residency)
  models = residency.get("models") if isinstance(residency.get("models"), list) else []
  copied_models = [dict(model) for model in models if isinstance(model, dict)]
  result["models"] = copied_models
  if memory_backend != "nvidia-cuda" or len(copied_models) != 1 or not copied_models[0].get("gpuResident"):
    return result
  runtime = (process_view.get("runtimes") or {}).get("ollama") if isinstance(process_view, dict) else None
  processes = runtime.get("processes") if isinstance(runtime, dict) else None
  used_mb = max(0, int(runtime.get("usedMemoryMb") or 0)) if isinstance(runtime, dict) else 0
  if used_mb > 0 and isinstance(processes, list) and processes:
    copied_models[0]["processVramMb"] = used_mb
    copied_models[0]["processVramSource"] = "nvidia-smi-compute-processes"
  return result


def ollama_model_residency(model_name: str, models: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
  wanted = normalize_text(model_name)
  if not wanted:
    return None
  return next((item for item in models if isinstance(item, dict) and normalize_text(item.get("name")) == wanted), None)


def sync_ollama_profiles(model_statuses: List[Dict[str, Any]]) -> None:
  gpu_models = {
    normalize_text(item.get("name")): item
    for item in model_statuses
    if isinstance(item, dict) and normalize_text(item.get("name"))
  }
  with _LOCK:
    for profile in _PROFILES.values():
      if normalize_text(profile.get("runtimeName")).lower() == "ollama":
        observed = gpu_models.get(normalize_text(profile.get("profileName")))
        profile["loaded"] = bool(observed and observed.get("gpuResident"))
        profile["gpuResident"] = bool(observed and observed.get("gpuResident"))
        profile["gpuResidencyReason"] = (observed or {}).get("reason") or "model is not resident"
    for model, observed in gpu_models.items():
      _PROFILES[model] = {
        "profileName": model,
        "runtimeName": "ollama",
        "loaded": bool(observed.get("gpuResident")),
        "gpuResident": bool(observed.get("gpuResident")),
        "gpuResidencyReason": observed.get("reason") or "residency was not verified"
      }


def huggingface_runtime_url() -> str:
  return normalize_text(os.environ.get("HUGGINGFACE_RUNTIME_URL")) or "http://host.docker.internal:8020"


def request_huggingface_json(pathname: str, payload: Optional[Dict[str, Any]] = None, timeout_sec: int = 1800) -> Dict[str, Any]:
  base = huggingface_runtime_url().rstrip("/")
  url = f"{base}/{pathname.lstrip('/')}"
  data = None if payload is None else json.dumps(payload).encode("utf-8")
  req = Request(url, data=data, headers={"Content-Type": "application/json"})
  if payload is None:
    req.get_method = lambda: "GET"
  try:
    with urlopen(req, timeout=max(1, timeout_sec)) as response:
      raw = response.read().decode("utf-8")
  except HTTPError as err:
    detail = ""
    try:
      detail = err.read().decode("utf-8")
    except Exception:
      detail = str(err)
    raise RuntimeError(f"huggingface request failed {err.code}: {detail}")
  except URLError as err:
    raise RuntimeError(f"huggingface request failed: {err.reason}")

  try:
    parsed = json.loads(raw or "{}")
  except Exception:
    parsed = {}
  if isinstance(parsed, dict):
    return parsed
  return {"value": parsed}


def runtime_is_stopped(status: Dict[str, Any]) -> bool:
  value = normalize_text(status.get("status")).lower()
  return value in {"", "created", "dead", "exited", "not running", "paused", "restarting", "stopped"}


def ensure_runtime_ready(runtime_registry: Dict[str, Dict[str, Any]], runtime_name: str) -> None:
  entry = runtime_registry.get(runtime_name)
  if not entry:
    raise RuntimeError(f"runtime not managed: {runtime_name}")

  status = parse_runtime_status(entry)
  strata_cli = normalize_text(entry.get("actionDriver")).lower() == "strata-cli"
  runtime_mode = normalize_text(entry.get("runtimeMode")).lower()
  rust_vliw = runtime_mode == "rust-vliw-http"
  if rust_vliw and status.get("gpuObserved") is False:
    raise RuntimeError(status.get("message") or "Rust VLIW runtime has no verified GPU allocation")
  needs_start = runtime_is_stopped(status) or (strata_cli and status.get("status") == "unknown")
  if rust_vliw and status.get("status") not in {"running", "starting"}:
    needs_start = True
  if runtime_mode == "llama.cpp-openai" and needs_start:
    can_start = (
      normalize_text(entry.get("actionDriver")).lower() == "native-process"
      or bool(normalize_text(entry.get("containerName")))
      or bool(entry.get("beginAction"))
    )
    if not can_start:
      raise RuntimeError(
        status.get("message") or "llama.cpp endpoint is unavailable and has no configured start action"
      )
  if runtime_mode == "qwen4-fast-openai" and needs_start:
    can_start = bool(normalize_text(entry.get("containerName"))) or bool(entry.get("beginAction"))
    if not can_start:
      raise RuntimeError(status.get("message") or "qwen4_fast endpoint is unavailable and has no configured start action")
  if needs_start:
    result = runtime_action(runtime_registry, runtime_name, "beginAction")
    if not result.get("success"):
      raise RuntimeError(result.get("message") or f"runtime begin failed: {runtime_name}")
    if runtime_name == "strata":
      clear_job_strata_status_cache()
    status = parse_runtime_status(entry)
  if rust_vliw:
    timeout_sec = max(1, int(entry.get("runtimeReadyTimeoutSec") or 90))
    deadline = time.monotonic() + timeout_sec
    while status.get("status") != "running" and time.monotonic() < deadline:
      time.sleep(0.25)
      status = parse_runtime_status(entry)
    if status.get("status") != "running":
      raise RuntimeError(status.get("message") or "Rust VLIW runtime did not become ready")
  elif (
    (needs_start or (runtime_mode in {"llama.cpp-openai", "qwen4-fast-openai"} and status.get("status") == "starting"))
    and (runtime_mode in {"native-ollama", "native-comfyui", "kubernetes-ollama", "llama.cpp-openai", "qwen4-fast-openai"} or strata_cli)
  ):
    timeout_sec = 30
    if strata_cli:
      try:
        timeout_sec = max(1, int(os.environ.get("GPU_HOUSEKEEPER_STRATA_READY_TIMEOUT_SEC", "120")))
      except (TypeError, ValueError):
        timeout_sec = 120
    elif runtime_mode == "llama.cpp-openai":
      try:
        timeout_sec = max(1, int(entry.get("runtimeReadyTimeoutSec") or 300))
      except (TypeError, ValueError):
        timeout_sec = 300
    elif runtime_mode == "qwen4-fast-openai":
      try:
        timeout_sec = min(60, max(1, int(entry.get("runtimeReadyTimeoutSec") or 60)))
      except (TypeError, ValueError):
        timeout_sec = 60
    elif runtime_mode == "kubernetes-ollama":
      try:
        timeout_sec = max(1, int(entry.get("kubernetesReadyTimeoutSec") or 180))
      except (TypeError, ValueError):
        timeout_sec = 180
    elif runtime_mode == "native-comfyui":
      try:
        timeout_sec = max(1, int(entry.get("runtimeReadyTimeoutSec") or 90))
      except (TypeError, ValueError):
        timeout_sec = 90
    deadline = time.monotonic() + timeout_sec
    while status.get("status") != "running" and time.monotonic() < deadline:
      time.sleep(0.25)
      status = parse_runtime_status(entry)
    if status.get("status") != "running":
      label = "Strata" if strata_cli else (
        "Kubernetes Ollama" if runtime_mode == "kubernetes-ollama" else (
          "llama.cpp" if runtime_mode == "llama.cpp-openai" else (
            "qwen4_fast" if runtime_mode == "qwen4-fast-openai" else (
              "native ComfyUI" if runtime_mode == "native-comfyui" else "native Ollama"
            )
          )
        )
      )
      raise RuntimeError(status.get("message") or f"{label} did not become available after start")

  if runtime_name == "comfyui" and runtime_mode != "native-comfyui" and needs_start:
    # Default container ComfyUI reports "running" as soon as Docker starts the
    # container, while its HTTP API needs another ~15-30s to boot. Probe the
    # API before submitting; otherwise the first job after an idle discharge
    # fails with connection refused.
    timeout_sec = max(1, int(entry.get("runtimeReadyTimeoutSec") or 90))
    deadline = time.monotonic() + timeout_sec
    while True:
      try:
        request_comfyui_json("/system_stats", None, timeout_sec=2)
        break
      except Exception as err:
        if time.monotonic() >= deadline:
          raise RuntimeError(
            f"ComfyUI did not become ready after start: {normalize_text(err) or 'timeout'}"
          ) from err
        time.sleep(0.5)

  if runtime_mode == "native-comfyui" and status.get("gpuObserved") is not True:
    raise RuntimeError(status.get("message") or "native ComfyUI has no verified Apple Metal/MPS device")

  if (
    bool(entry.get("gpuExpected", False))
    and status.get("gpuObserved") is False
    and status.get("loaded") is not False
  ):
    if rust_vliw:
      raise RuntimeError("Rust VLIW runtime container has no verified GPU allocation")
    result = runtime_action(runtime_registry, runtime_name, "restartAction")
    if not result.get("success"):
      raise RuntimeError(result.get("message") or f"runtime restart failed: {runtime_name}")


def warm_ollama_models() -> List[str]:
  report = ollama_running_model_status()
  return [
    item["name"] for item in report.get("models", [])
    if isinstance(item, dict) and item.get("gpuResident") and normalize_text(item.get("name"))
  ]


def ollama_gpu_startup_grace_seconds() -> float:
  try:
    value = float(os.environ.get("GPU_HOUSEKEEPER_OLLAMA_GPU_STARTUP_GRACE_SEC", DEFAULT_OLLAMA_GPU_STARTUP_GRACE_SECONDS))
  except (TypeError, ValueError):
    value = DEFAULT_OLLAMA_GPU_STARTUP_GRACE_SECONDS
  return max(1.0, min(600.0, value))


def ollama_gpu_guard_poll_seconds() -> float:
  try:
    value = float(os.environ.get("GPU_HOUSEKEEPER_OLLAMA_GPU_GUARD_POLL_SEC", "1"))
  except (TypeError, ValueError):
    value = 1.0
  return max(0.05, min(10.0, value))


def restart_ollama_after_gpu_guard_failure(
  runtime_registry: Dict[str, Dict[str, Any]], model_name: str, reason: str
) -> Dict[str, Any]:
  result = runtime_action(runtime_registry, "ollama", "restartAction")
  restarted = bool(result.get("success"))
  with _LOCK:
    _PROFILES[model_name] = {
      "profileName": model_name,
      "runtimeName": "ollama",
      "loaded": not restarted,
      "gpuResident": False,
      "gpuResidencyReason": reason if restarted else f"{reason}; restart failed: {normalize_text(result.get('message'))}"
    }
  return result


def ollama_gpu_watchdog_interval_seconds() -> float:
  try:
    value = float(os.environ.get(
      "GPU_HOUSEKEEPER_OLLAMA_GPU_WATCHDOG_INTERVAL_SEC",
      DEFAULT_OLLAMA_GPU_WATCHDOG_INTERVAL_SECONDS
    ))
  except (TypeError, ValueError):
    value = DEFAULT_OLLAMA_GPU_WATCHDOG_INTERVAL_SECONDS
  return max(1.0, min(3600.0, value))


def audit_ollama_gpu_residency(runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get("ollama") or {}
  if not bool(entry.get("gpuExpected", False)):
    return {"available": True, "checked": False, "reason": "GPU residency is not required for this runtime"}
  runtime_status = parse_runtime_status(entry)
  if runtime_is_stopped(runtime_status):
    return {"available": True, "checked": False, "reason": "Ollama runtime is stopped"}

  report = ollama_running_model_status()
  if not report.get("available"):
    return {"available": False, "checked": True, "reason": report.get("error") or "Ollama residency telemetry unavailable"}
  models = report.get("models", [])
  sync_ollama_profiles(models)
  cpu_models = [item for item in models if item.get("loaded") and not item.get("gpuResident")]
  if not cpu_models:
    return {"available": True, "checked": True, "restarted": False, "models": models}

  model = cpu_models[0]
  model_name = normalize_text(model.get("name"))
  reason = model.get("reason") or "Ollama model is not sufficiently resident on GPU"
  restart_result = restart_ollama_after_gpu_guard_failure(runtime_registry, model_name, reason)
  return {
    "available": True,
    "checked": True,
    "restarted": bool(restart_result.get("success")),
    "restartError": "" if restart_result.get("success") else normalize_text(restart_result.get("message")) or "Ollama restart action failed",
    "model": model_name,
    "reason": reason,
    "models": models
  }


def ollama_gpu_watchdog_loop(runtime_registry: Dict[str, Dict[str, Any]]) -> None:
  while True:
    time.sleep(ollama_gpu_watchdog_interval_seconds())
    try:
      result = audit_ollama_gpu_residency(runtime_registry)
      if result.get("model"):
        action = "restarted" if result.get("restarted") else f"failed to restart: {result.get('restartError')}"
        print(
          f"[gpu-housekeeper] {action} Ollama after GPU residency audit: "
          f"model={result.get('model')} reason={result.get('reason')}",
          flush=True
        )
    except Exception as err:
      print(f"[gpu-housekeeper] Ollama GPU watchdog check failed: {normalize_text(err)}", flush=True)


def guarded_ollama_request(
  endpoint: str,
  payload: Dict[str, Any],
  target_model: str,
  runtime_registry: Dict[str, Dict[str, Any]],
  timeout_sec: int,
  already_gpu_resident: bool = False,
  cancel_event=None
) -> Dict[str, Any]:
  result: Dict[str, Any] = {}
  done = threading.Event()
  cancel_event = cancel_event or getattr(_JOB_CONTEXT, "cancel_event", None)
  on_chunk = getattr(_JOB_CONTEXT, "on_chunk", None) if payload.get("stream") else None

  def request() -> None:
    try:
      request_options = {"timeout_sec": timeout_sec}
      if on_chunk:
        request_options["on_chunk"] = on_chunk
      if cancel_event is not None:
        request_options["cancel_event"] = cancel_event
      result["value"] = request_ollama_json(endpoint, payload, **request_options)

    except Exception as err:
      result["error"] = err
    finally:
      done.set()

  threading.Thread(target=request, name="ollama-gpu-guard-request", daemon=True).start()
  started = time.monotonic()
  observed_gpu = already_gpu_resident
  nonresident_observations = 0
  last_nonresident_reason = ""
  grace = ollama_gpu_startup_grace_seconds()
  poll_interval = ollama_gpu_guard_poll_seconds()
  next_guard_check = started + poll_interval

  def reject_nonresident_model(reason: str) -> None:
    restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, target_model, reason)
    restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
    raise RuntimeError(f"Ollama GPU guard rejected CPU/partial-offload inference ({restart_state}): {reason}")

  while not done.is_set():
    if cancel_event is not None and cancel_event.is_set():

      done.wait(1.0)
      raise CancelledJobError("Ollama inference cancelled")
    if done.wait(min(0.1, poll_interval)):

      break
    if time.monotonic() < next_guard_check:
      continue
    next_guard_check = time.monotonic() + poll_interval
    report = ollama_running_model_status()
    residency = ollama_model_residency(target_model, report.get("models", []))
    if residency:
      if not residency.get("gpuResident"):
        reason = residency.get("reason") or "Ollama model is not sufficiently resident on GPU"
        nonresident_observations += 1
        last_nonresident_reason = reason
        if nonresident_observations >= 2:
          reject_nonresident_model(reason)
      else:
        observed_gpu = True
        nonresident_observations = 0
        last_nonresident_reason = ""
    if not observed_gpu and time.monotonic() - started >= grace:
      reason = "Ollama did not report the target model resident on GPU before the startup deadline"
      restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, target_model, reason)
      restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
      raise RuntimeError(f"Ollama GPU guard rejected unverified inference ({restart_state}): {reason}")

  if "error" in result:
    if isinstance(result["error"], CancelledJobError) or (cancel_event is not None and cancel_event.is_set()):
      raise CancelledJobError("Ollama inference cancelled")
    raise RuntimeError(f"Ollama inference request failed: {normalize_text(result['error'])}")
  if nonresident_observations:
    report = ollama_running_model_status()
    residency = ollama_model_residency(target_model, report.get("models", []))
    if residency and residency.get("gpuResident"):
      observed_gpu = True
      nonresident_observations = 0
      last_nonresident_reason = ""
    elif residency:
      nonresident_observations += 1
      last_nonresident_reason = residency.get("reason") or last_nonresident_reason
      if nonresident_observations >= 2:
        reject_nonresident_model(last_nonresident_reason or "Ollama model is not sufficiently resident on GPU")
    elif report.get("available"):
      nonresident_observations = 0
      last_nonresident_reason = ""
  if not observed_gpu:
    report = ollama_running_model_status()
    residency = ollama_model_residency(target_model, report.get("models", []))
    if residency and residency.get("gpuResident"):
      observed_gpu = True
    elif residency:
      reason = residency.get("reason") or "Ollama model is not sufficiently resident on GPU"
      reject_nonresident_model(reason)
  if not observed_gpu:
    reason = "Ollama completed inference without observable GPU model residency"
    restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, target_model, reason)
    restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
    raise RuntimeError(f"Ollama GPU guard rejected inference ({restart_state}): {reason}")
  return result.get("value") if isinstance(result.get("value"), dict) else {}


def ensure_ollama_model_gpu_resident(
  model_name: str,
  runtime_registry: Dict[str, Dict[str, Any]],
  cancel_event=None
) -> Optional[Dict[str, Any]]:
  """Load a cold model with an empty prompt, then verify placement before real inference."""
  model = normalize_text(model_name)
  grace = ollama_gpu_startup_grace_seconds()
  status = ollama_running_model_status()
  if not status.get("available"):
    raise RuntimeError(status.get("error") or "Ollama GPU residency telemetry unavailable")

  residency = ollama_model_residency(model, status.get("models", []))
  if residency and residency.get("gpuResident"):
    return None
  if residency:
    reason = residency.get("reason") or "Ollama model is not sufficiently resident on GPU"
    restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, model, reason)
    restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
    raise RuntimeError(f"Ollama GPU guard refused CPU/partial-offload model before inference ({restart_state}): {reason}")

  # Ollama loads on the first generate call. Keep the real prompt out of that
  # cold-load window, where /api/ps can briefly report zero GPU VRAM.
  load_started = time.monotonic()
  load_payload = {
    "model": model,
    "prompt": "",
    "stream": False,
    "keep_alive": 300
  }
  context_length = runtime_default_context_length(runtime_registry)
  if context_length > 0:
    load_payload["options"] = {"num_ctx": context_length}
  try:
    request_options = {"timeout_sec": max(30, int(grace))}
    if cancel_event is not None:
      request_options["cancel_event"] = cancel_event
    load_result = request_ollama_json("/api/generate", load_payload, **request_options)
  except Exception as err:
    raise RuntimeError(f"Ollama GPU model load failed for {model}: {normalize_text(err)}")
  if normalize_text(load_result.get("error")):
    raise RuntimeError(f"Ollama GPU model load failed for {model}: {normalize_text(load_result.get('error'))}")
  reported_ns = load_result.get("load_duration")
  try:
    reported_seconds = float(reported_ns) / 1_000_000_000
  except (TypeError, ValueError):
    reported_seconds = 0
  observed_seconds = max(0, time.monotonic() - load_started)
  load_sample = {
    "loadingSeconds": reported_seconds if math.isfinite(reported_seconds) and reported_seconds > 0 else observed_seconds,
    "loadSource": "ollama load_duration" if reported_seconds > 0 else "ollama cold-load request elapsed"
  }

  deadline = time.monotonic() + grace
  while True:
    status = ollama_running_model_status()
    if status.get("available"):
      residency = ollama_model_residency(model, status.get("models", []))
      if residency and residency.get("gpuResident"):
        sync_ollama_profiles(status.get("models", []))
        return load_sample
      if residency:
        reason = residency.get("reason") or "Ollama model is not sufficiently resident on GPU"
        restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, model, reason)
        restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
        raise RuntimeError(f"Ollama GPU guard refused cold-loaded CPU/partial-offload model ({restart_state}): {reason}")
    if time.monotonic() >= deadline:
      reason = "Ollama did not report the cold-loaded model resident on GPU before the startup deadline"
      restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, model, reason)
      restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
      raise RuntimeError(f"Ollama GPU guard rejected unverified model load ({restart_state}): {reason}")
    time.sleep(ollama_gpu_guard_poll_seconds())


def normalize_ollama_payload(
  job_spec: Dict[str, Any],
  profile_name: str,
  default_context_length: int = 0
) -> Dict[str, Any]:
  payload = dict(job_spec.get("payload")) if isinstance(job_spec.get("payload"), dict) else dict(job_spec)
  payload.pop("kind", None)
  payload.pop("payload", None)
  payload.pop("host", None)
  payload.pop("resourceRequest", None)
  payload.pop("resource_request", None)
  payload["model"] = normalize_text(payload.get("model")) or profile_name
  payload["stream"] = payload.get("stream") is True and callable(getattr(_JOB_CONTEXT, "on_chunk", None))
  if default_context_length > 0:
    options = dict(payload.get("options")) if isinstance(payload.get("options"), dict) else {}
    if options.get("num_ctx") is None:
      options["num_ctx"] = default_context_length
    payload["options"] = options
  if "keep_alive" not in payload:
    payload["keep_alive"] = 300
  return payload


def runtime_default_context_length(runtime_registry: Dict[str, Dict[str, Any]], runtime_name: str = "ollama") -> int:
  entry = runtime_registry.get(runtime_name) if isinstance(runtime_registry, dict) else {}
  if not isinstance(entry, dict):
    return 0
  try:
    return max(0, min(1_000_000, int(entry.get("defaultContextLength") or 0)))
  except (TypeError, ValueError):
    return 0


def is_zero_keep_alive(value: Any) -> bool:
  if value is False or value == 0:
    return True
  return normalize_text(value).lower() in {"0", "0s", "0m", "0h", "false", "off", "no"}


def ensure_ollama_resource_capacity(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]], require_storage: bool) -> Dict[str, Any]:
  try:
    request = job_resource_request(job)
  except RuntimeError as err:
    return {"state": "invalid-resource-request", "reason": normalize_text(err)}
  if not request:
    return {
      "state": "invalid-resource-request",
      "reason": "ollama-ensure-model requires resourceRequest.vramRequiredMb"
    }
  if require_storage and request.get("diskRequiredMb") is None and request.get("modelSizeEstimateMb") is None:
    return {
      "state": "invalid-resource-request",
      "reason": "pulling a missing model requires resourceRequest.modelSizeEstimateMb or diskRequiredMb"
    }

  resources: Dict[str, Any] = {}
  ram_required = request.get("ramRequiredMb")
  if require_storage and ram_required is None:
    ram_required = OLLAMA_MODEL_PULL_DEFAULT_RAM_REQUIRED_MB
  if ram_required is not None:
    memory = memory_available_mb()
    if not memory.get("available"):
      return {"state": "capacity-unknown", "reason": memory.get("error") or "memory telemetry unavailable", "resources": resources}
    resources["ram"] = {**memory, "requiredMb": ram_required}
    if int(memory.get("availableMb") or 0) < ram_required:
      return {
        "state": "insufficient-capacity",
        "reason": f"available RAM is below declared requirement ({memory.get('availableMb')} < {ram_required} MiB)",
        "resources": resources
      }

  if require_storage:
    entry = runtime_registry.get("ollama") or {}
    store_path = normalize_text(entry.get("modelStorePath")) or normalize_text(os.environ.get("GPU_HOUSEKEEPER_OLLAMA_MODEL_STORE_PATH")) or DEFAULT_OLLAMA_MODEL_STORE_PATH
    if normalize_text(entry.get("runtimeMode")).lower() == "native-ollama":
      disk = host_disk_available_mb(store_path)
    else:
      container_name = normalize_text(entry.get("containerName")) or "ollama"
      disk = container_disk_available_mb(container_name, store_path)
    resources["disk"] = disk
    if not disk.get("available"):
      return {"state": "capacity-unknown", "reason": disk.get("error") or "model-store disk telemetry unavailable", "resources": resources}
    disk_required = request.get("diskRequiredMb")
    model_size_estimate = request.get("modelSizeEstimateMb")
    disk_requirement = None
    if model_size_estimate is not None:
      disk_requirement = ollama_model_pull_disk_requirement_mb(model_size_estimate)
    required_disk_mb = max(
      int(disk_required or 0),
      int((disk_requirement or {}).get("requiredMb") or 0)
    )
    if disk_requirement:
      resources["disk"].update(disk_requirement)
    resources["disk"]["requiredMb"] = required_disk_mb
    if int(disk.get("availableMb") or 0) < required_disk_mb:
      return {
        "state": "insufficient-capacity",
        "reason": f"available model-store disk is below required pull space ({disk.get('availableMb')} < {required_disk_mb} MiB)",
        "resources": resources
      }
  try:
    capacity = ensure_capacity_for_job(job, runtime_registry)
  except RuntimeError as err:
    reason = normalize_text(err) or "declared VRAM requirement does not fit"
    return {
      "state": "capacity-unknown" if "telemetry" in reason.lower() else "insufficient-capacity",
      "reason": reason,
      "capacity": {"decision": "telemetry-unavailable" if "telemetry" in reason.lower() else "insufficient"},
      "resources": resources
    }
  resources["vram"] = capacity
  return {"state": "fits", "resources": resources}


def execute_ollama_ensure_model(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  job_spec = job.get("jobSpec")
  payload = job_spec.get("payload") if isinstance(job_spec, dict) else None
  if not isinstance(payload, dict):
    raise RuntimeError("ollama-ensure-model payload must be a map")
  profile_name = normalize_text(job.get("profileName"))
  model_name = normalize_text(payload.get("model")) or profile_name
  if not model_name or any(ord(char) < 32 or ord(char) == 127 for char in model_name):
    raise RuntimeError("ollama-ensure-model requires a valid model name")

  pull_requested = parse_bool_value(payload.get("pullIfMissing", payload.get("pull_if_missing", False)), False)
  ensure_runtime_ready(runtime_registry, "ollama")
  running_models = ollama_running_model_status()
  if not running_models.get("available"):
    raise RuntimeError(running_models.get("error") or "Ollama residency telemetry unavailable")
  sync_ollama_profiles(running_models.get("models", []))
  catalog = ollama_model_catalog(force=True)
  if not catalog.get("available"):
    raise RuntimeError(catalog.get("error") or "Ollama model catalog unavailable")
  installed = ollama_model_entry(model_name, catalog)
  resource_check = ensure_ollama_resource_capacity(
    {
      **job,
      "profileName": model_name,
    },
    runtime_registry,
    require_storage=installed is None and pull_requested
  )
  if resource_check.get("state") != "fits":
    return {
      "state": resource_check.get("state"),
      "model": model_name,
      "available": False,
      "pulled": False,
      "reason": resource_check.get("reason"),
      "resources": resource_check.get("resources", {}),
    }
  if installed:
    return {
      "state": "available",
      "model": model_name,
      "available": True,
      "pulled": False,
      "metadata": installed,
      "resources": resource_check.get("resources", {})
    }

  if not pull_requested:
    return {
      "state": "not-installed",
      "model": model_name,
      "available": False,
      "pulled": False,
      "reason": "model is not installed and pullIfMissing was not requested",
      "resources": resource_check.get("resources", {})
    }
  if not ollama_model_pull_allowed(model_name):
    return {
      "state": "not-authorized",
      "model": model_name,
      "available": False,
      "pulled": False,
      "reason": "model pull is disabled or the exact model is not on the housekeeper allowlist",
      "resources": resource_check.get("resources", {})
    }

  try:
    pull = request_ollama_json(
      "/api/pull",
      {"name": model_name, "stream": False},
      timeout_sec=int(os.environ.get("OLLAMA_MODEL_PULL_TIMEOUT_SEC", "1800"))
    )
  except Exception as err:
    raise RuntimeError(f"Ollama model pull failed for {model_name}: {normalize_text(err)}")
  if normalize_text(pull.get("error")):
    raise RuntimeError(f"Ollama model pull failed for {model_name}: {normalize_text(pull.get('error'))}")
  reset_ollama_model_catalog_cache()
  catalog = ollama_model_catalog(force=True)
  installed = ollama_model_entry(model_name, catalog)
  if not installed:
    raise RuntimeError(f"Ollama pull completed without the exact model tag: {model_name}")
  return {
    "state": "available",
    "model": model_name,
    "available": True,
    "pulled": True,
    "metadata": installed,
    "resources": resource_check.get("resources", {})
  }


def execute_ollama_job(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]],
  cancel_event=None
) -> Dict[str, Any]:
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  profile_name = normalize_text(job.get("profileName"))
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict):
    raise RuntimeError("ollama jobSpec must be a map")

  kind = normalize_text(job_spec.get("kind")).lower()
  if kind not in {"ollama-generate", "ollama-chat"}:
    raise RuntimeError(f"unsupported ollama job kind: {kind or 'missing'}")

  ensure_runtime_ready(runtime_registry, runtime_name)
  payload = normalize_ollama_payload(
    job_spec,
    profile_name,
    default_context_length=runtime_default_context_length(runtime_registry, runtime_name)
  )
  target_model = normalize_text(payload.get("model"))
  if not target_model:
    raise RuntimeError("ollama model is required")
  residency_report = ollama_running_model_status()
  if not residency_report.get("available"):
    raise RuntimeError(residency_report.get("error") or "Ollama GPU residency telemetry unavailable")
  running_models = residency_report.get("models", [])
  sync_ollama_profiles(running_models)
  target_residency = ollama_model_residency(target_model, running_models)
  gpu_expected = bool((runtime_registry.get(runtime_name) or {}).get("gpuExpected", True))
  if gpu_expected and target_residency and not target_residency.get("gpuResident"):
    reason = target_residency.get("reason") or "Ollama model is not sufficiently resident on GPU"
    restarted = restart_ollama_after_gpu_guard_failure(runtime_registry, target_model, reason)
    restart_state = "Ollama restarted" if restarted.get("success") else f"Ollama restart failed: {normalize_text(restarted.get('message'))}"
    raise RuntimeError(f"Ollama GPU guard refused CPU/partial-offload model before inference ({restart_state}): {reason}")
  loading_sample = None
  if gpu_expected and not (target_residency and target_residency.get("gpuResident")):
    if cancel_event is not None:
      loading_sample = ensure_ollama_model_gpu_resident(target_model, runtime_registry, cancel_event=cancel_event)
    else:
      loading_sample = ensure_ollama_model_gpu_resident(target_model, runtime_registry)

  endpoint = "/api/chat" if kind == "ollama-chat" else "/api/generate"
  timeout_sec = int(os.environ.get("OLLAMA_RUNTIME_TIMEOUT_SEC", "900"))
  if gpu_expected:
    # A cold model is verified by ensure_ollama_model_gpu_resident immediately
    # before inference. Preserve that evidence for fast jobs that unload at
    # completion (for example, keep_alive=0) before the guard's next poll.
    residency_verified = bool(
      (target_residency and target_residency.get("gpuResident"))
      or loading_sample is not None
    )
    result = guarded_ollama_request(
      endpoint,
      payload,
      target_model,
      runtime_registry,
      timeout_sec,
      already_gpu_resident=residency_verified,
      cancel_event=cancel_event
    )
    residency_report = ollama_running_model_status()
    if residency_report.get("available"):
      sync_ollama_profiles(residency_report.get("models", []))
  else:
    request_options = {"timeout_sec": timeout_sec}
    if cancel_event is not None:
      request_options["cancel_event"] = cancel_event
    if payload["stream"]:
      request_options["on_chunk"] = _JOB_CONTEXT.on_chunk
    result = request_ollama_json(endpoint, payload, **request_options)
  with _LOCK:
    loaded = not is_zero_keep_alive(payload.get("keep_alive"))
    if gpu_expected:
      observed = ollama_model_residency(target_model, residency_report.get("models", [])) if residency_report.get("available") else None
      loaded = bool(loaded and observed and observed.get("gpuResident"))
    _PROFILES[target_model] = {
      "profileName": target_model,
      "runtimeName": runtime_name,
      "loaded": loaded,
      "gpuResident": loaded if gpu_expected else False,
      "gpuResidencyReason": "model residency verified" if loaded else "model not currently GPU resident"
    }
  if loading_sample:
    try:
      metadata = ollama_model_entry(target_model, ollama_model_catalog()) or {}
      record_model_loading(
        host_id=normalize_text(state.HOST_ID),
        runtime_name=runtime_name,
        model_name=target_model,
        model_digest=normalize_text(metadata.get("digest")),
        loading_seconds=loading_sample.get("loadingSeconds"),
        load_source=loading_sample.get("loadSource", "ollama")
      )
    except Exception as err:
      print(f"gpu housekeeper could not persist Ollama load observation: {normalize_text(err)}", flush=True)
  return result


def execute_strata_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict) or normalize_text(job_spec.get("kind")).lower() != "strata-chat":
    raise RuntimeError("unsupported strata job kind")
  payload = job_spec.get("payload")
  if not isinstance(payload, dict):
    raise RuntimeError("strata-chat payload must be a map")

  ensure_runtime_ready(runtime_registry, "strata")
  status = parse_runtime_status(runtime_registry.get("strata") or {})
  if runtime_is_stopped(status) or status.get("status") == "unknown":
    raise RuntimeError(status.get("message") or "Strata runtime is unavailable")
  resolved_model = normalize_text(job.get("resolvedModel"))
  configured_model = normalize_text(status.get("model"))
  if resolved_model and configured_model and resolved_model != configured_model:
    raise RuntimeError(
      f"Strata model routing mismatch: Housekeeper selected {resolved_model}, runtime serves {configured_model}"
    )
  loading_seconds = None
  if status.get("loaded") is not True:
    load_started = time.monotonic()
    load_result = request_strata_json("/v1/load", {}, timeout_sec=int(os.environ.get("STRATA_LOAD_TIMEOUT_SEC", "600")))
    loading_seconds = max(0, time.monotonic() - load_started)
    if load_result.get("loaded") is True:
      status = {**status, **load_result, "loaded": True}
    else:
      clear_job_strata_status_cache()
      status = parse_runtime_status(runtime_registry.get("strata") or {})
    if status.get("loaded") is not True:
      raise RuntimeError(status.get("message") or "Strata model did not become ready after load")

  request = dict(payload)
  if resolved_model:
    request["model"] = resolved_model
  if strata_job_requires_vision(job) and strata_vision_available(status) is not True:
    raise RuntimeError("Strata runtime does not advertise image support")
  request["stream"] = payload.get("stream") is True and callable(getattr(_JOB_CONTEXT, "on_chunk", None))
  timeout_sec = int(job_spec.get("timeoutSec") or os.environ.get("STRATA_RUNTIME_TIMEOUT_SEC", "1800"))
  result = request_strata_json("/v1/chat/completions", request, timeout_sec=timeout_sec)
  profile_name = resolved_model or normalize_text(job.get("profileName"))
  if profile_name:
    with _LOCK:
      _PROFILES[profile_name] = {
        "profileName": profile_name,
        "runtimeName": "strata",
        "loaded": True
      }
  if loading_seconds is not None:
    payload_model = resolved_model or normalize_text(payload.get("model")) or profile_name
    try:
      record_model_loading(
        host_id=normalize_text(state.HOST_ID),
        runtime_name="strata",
        model_name=payload_model,
        loading_seconds=loading_seconds,
        load_source="strata /v1/load elapsed"
      )
    except Exception as err:
      print(f"gpu housekeeper could not persist Strata load observation: {normalize_text(err)}", flush=True)
  return result


COMMANDCODE_DEFAULT_MODELS = (
  "reflection/beam-contributor:free",
  "recursive/flint-v1.1:free",
  "stealth/crux-alpha:free",
)

# Effort-based overflow (e.g. llm xhigh past the queue-wait guideline) goes
# to a paid CommandCode model instead of the free low-tier list.
DEFAULT_COMMANDCODE_EFFORT_MODELS = (
  "deepseek/deepseek-v4.1-flash",
)

# Highest reasoningEfforts in CommandCode's model catalog. Flint has no
# selectable effort; omit the field for it and for unrecognized models.
COMMANDCODE_MAX_EFFORT = {
  "reflection/beam-contributor:free": "max",
  "recursive/flint-v1.1:free": None,
  "stealth/crux-alpha:free": "high",
  "stealth/glyph-cluster:free": "xhigh",
  # Effort-routed overflow target: queued glimmer/xhigh jobs land here.
  "deepseek/deepseek-v4.1-flash": "high",
}


def commandcode_config() -> Dict[str, Any]:
  """External free-model overflow capacity (CommandCode Provider API)."""
  overflow = routing_config()["commandcodeOverflow"]
  return {
    "baseUrl": normalize_text(os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_BASE_URL"))
      or "https://api.commandcode.ai/provider/v1",
    "apiKey": normalize_text(os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_API_KEY")),
    "models": overflow["models"],
    "effortModels": overflow.get("effortModels") or [],
    "efforts": overflow.get("efforts") or [],
    "threshold": overflow["threshold"],
  }


def commandcode_enabled() -> bool:
  return bool(commandcode_config()["apiKey"])


def fleet_concurrent_jobs() -> int:
  """In-flight (queued or running) jobs on this Housekeeper.

  Jobs waiting behind a GPU gate still carry status ``queued``; counting only
  ``running`` would miss a saturated fleet. The entry host sees its own load.
  """
  with _LOCK:
    return sum(1 for job in _JOBS.values()
                if normalize_text(job.get("status")).lower() in {"queued", "running"})


def commandcode_overflow_eligible(job: Dict[str, Any], route: Optional[Dict[str, Any]] = None) -> bool:
  if compaction.protected(job):
    return False
  if route and ((route.get("selected") or {}).get("immediate") or any(
      item.get("available") and item.get("immediate") for item in route.get("candidates", []))):
    return False
  if not commandcode_enabled() or dispatch_paused():
    return False
  if normalize_text(job.get("targetHostId")).lower():
    return False
  if normalize_text(job.get("sessionAffinityId")) or normalize_text(job.get("sessionAffinityKey")):
    return False
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  if not isinstance(spec.get("payload"), dict) or not isinstance(spec["payload"].get("messages"), list):
    return False
  return classify_job_tier(job) == "low" and fleet_concurrent_jobs() >= commandcode_config()["threshold"]


def commandcode_failure_eligible(job: Dict[str, Any]) -> bool:
  """Last-resort CommandCode eligibility after every GPU route failed.

  Drops the load-shedding gates of commandcode_overflow_eligible (an
  immediate candidate, fleet concurrency) but keeps the safety gates:
  low-tier text only, no host pin, chat payload, provider configured.
  """
  if compaction.protected(job):
    return False
  if not commandcode_enabled() or dispatch_paused():
    return False
  if normalize_text(job.get("targetHostId")).lower():
    return False
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  if not isinstance(spec.get("payload"), dict) or not isinstance(spec["payload"].get("messages"), list):
    return False
  return classify_job_tier(job) == "low"


def codex_failure_eligible(job: Dict[str, Any]) -> bool:
  """Last-resort Codex eligibility after every GPU route failed."""
  if compaction.protected(job):
    return False
  if dispatch_paused():
    return False
  if normalize_text(job.get("targetHostId")).lower():
    return False
  if not external_overflow_eligible_runtime(job.get("runtimeName")) \
      and not is_logical_llm_pool_job(job):
    return False
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  if not isinstance(spec.get("payload"), dict) or not isinstance(spec["payload"].get("messages"), list):
    return False
  return external_overflow_backend_for_job(job) == "codex"


def commandcode_effort_failure_eligible(job: Dict[str, Any]) -> bool:
  """Last-resort CommandCode eligibility for effort-routed overflow.

  Mirrors codex_failure_eligible's safety gates (text-only chat payload,
  no host pin, not compaction-protected, dispatch live) but targets the
  effort model list (e.g. DeepSeek) instead of the free low-tier list.
  """
  if compaction.protected(job):
    return False
  if dispatch_paused():
    return False
  if normalize_text(job.get("targetHostId")).lower():
    return False
  if not external_overflow_eligible_runtime(job.get("runtimeName")) \
      and not is_logical_llm_pool_job(job):
    return False
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  if not isinstance(spec.get("payload"), dict) or not isinstance(spec["payload"].get("messages"), list):
    return False
  if _payload_contains_image(spec.get("payload")):
    return False
  return commandcode_enabled() and external_overflow_backend_for_job(job) == "commandcode"


def convert_job_to_external(job: Dict[str, Any], runtime_name: str) -> Dict[str, Any]:
  """Rewrite a failed GPU job to an external runtime and return its synthetic route."""
  job["runtimeName"] = runtime_name
  job["profileName"] = runtime_name if runtime_name == "commandcode" else codex_overflow_config()["model"]
  job["deviceId"] = runtime_name
  job["jobSpec"] = {
    **(job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}),
    "kind": runtime_name + "-chat",
  }
  return {
    "selected": {"hostId": runtime_name, "deviceId": runtime_name,
                 "available": True, "immediate": True, "routePriority": 0},
    "candidates": [],
    "forwarded": False,
    "selectionPolicy": runtime_name + "-fallback",
    "reason": f"all GPU routes failed; fell back to external {runtime_name}",
  }


FAILURE_RECOVERY_CHAT_KINDS = frozenset({
  "llm-chat", "glimmer-chat", "llama.cpp-chat", "strata-chat", "qwen4-fast-chat"
})
FAILURE_RECOVERY_RUNTIMES = frozenset({"llm", "glimmer", "llama.cpp", "strata", "qwen4_fast"})
FAILURE_RECOVERY_MAX_ATTEMPTS = 6


def failure_recovery_eligible(job: Dict[str, Any]) -> bool:
  """Whether this is a chat job whose failed execution may be retried or moved."""
  if compaction.protected(job):
    return False
  if normalize_text(job.get("targetHostId")):
    return False
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  if normalize_text(spec.get("kind")).lower() not in FAILURE_RECOVERY_CHAT_KINDS:
    return False
  if normalize_text(job.get("runtimeName")).lower() not in FAILURE_RECOVERY_RUNTIMES:
    return False
  payload = spec.get("payload")
  return isinstance(payload, dict) and isinstance(payload.get("messages"), list) and bool(payload.get("messages"))


def failure_recovery_error_recoverable(err: BaseException) -> bool:
  message = normalize_text(err).lower()
  if not message:
    return True
  for marker in ("unsupported ", "payload must be a map", "requires a model", "must be a map", "invalid job"):
    if marker in message:
      return False
  return True


def failure_recovery_state(job: Dict[str, Any]) -> Dict[str, Any]:
  recovery = job.get("failureRecovery")
  if not isinstance(recovery, dict):
    recovery = {}
    job["failureRecovery"] = recovery
  return recovery


def failure_recovery_remember_original(job: Dict[str, Any], recovery: Dict[str, Any]) -> None:
  if isinstance(recovery.get("original"), dict):
    return
  recovery["original"] = {
    key: job.get(key)
    for key in ("runtimeName", "profileName", "deviceId", "jobSpec", "resolvedModel")
    if key in job
  }


def failure_recovery_restore_original(job: Dict[str, Any], recovery: Dict[str, Any]) -> None:
  original = recovery.get("original")
  if isinstance(original, dict):
    for key in ("runtimeName", "profileName", "deviceId", "jobSpec", "resolvedModel"):
      if key in original:
        job[key] = original[key]
      else:
        job.pop(key, None)
  job.pop("failureFailoverBackend", None)


def failure_recovery_record_error(
  job: Dict[str, Any],
  err: BaseException,
  *,
  host: str = "",
  backend: str = "",
) -> Dict[str, Any]:
  recovery = failure_recovery_state(job)
  failure_recovery_remember_original(job, recovery)
  recovery["attempts"] = int(recovery.get("attempts") or 0) + 1
  recovery["lastError"] = normalize_text(err) or "job failed"
  if host:
    hosts = recovery.setdefault("failedHosts", [])
    normalized_host = normalize_text(host).lower()
    if normalized_host and normalized_host not in hosts:
      hosts.append(normalized_host)
  if backend:
    backends = recovery.setdefault("failedBackends", [])
    normalized_backend = normalize_text(backend).lower()
    if normalized_backend and normalized_backend not in backends:
      backends.append(normalized_backend)
  return recovery


def failure_recovery_peer_candidates(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]],
  host_id: str,
  failed_hosts: Any,
) -> List[Dict[str, Any]]:
  local_host_id = normalize_text(host_id).lower()
  failed = {
    normalize_text(item).lower()
    for item in (failed_hosts if isinstance(failed_hosts, list) else [])
    if normalize_text(item)
  }
  # Never bounce a failed forwarded job back to a host that already holds a
  # proxy for the same handleId (the origin): that peer rejects the duplicate
  # handle and wastes a recovery attempt. Let the origin recover it instead.
  routing = job.get("routing") if isinstance(job.get("routing"), dict) else {}
  for host in routing.get("visitedHosts") or []:
    normalized_host = normalize_text(host).lower()
    if normalized_host:
      failed.add(normalized_host)
  source = job.get("source") if isinstance(job.get("source"), dict) else {}
  source_host = normalize_text(source.get("hostId")).lower()
  if source_host and source_host != "unknown":
    failed.add(source_host)
  candidates: List[Dict[str, Any]] = []
  if is_logical_llm_pool_job(job):
    try:
      raw_candidates = llm_pool_route_candidates({}, job, runtime_registry, host_id)
    except Exception:
      return []
    for candidate in raw_candidates:
      if not isinstance(candidate, dict):
        continue
      candidate_host = normalize_text(candidate.get("hostId")).lower()
      if not candidate_host or candidate_host == local_host_id or candidate_host in failed:
        continue
      if not candidate.get("available") or llm_pool_tier(candidate) >= 2:
        continue
      if not rehome_allowed(job, candidate_host):
        continue
      candidates.append(candidate)
  else:
    for peer_host_id, peer_urls in configured_peers().items():
      peer_name = normalize_text(peer_host_id).lower()
      if not peer_name or peer_name == local_host_id or peer_name in failed:
        continue
      if not rehome_allowed(job, peer_host_id):
        continue
      try:
        candidate = peer_route_candidate_with_fallback(peer_host_id, peer_urls, job)
      except Exception:
        continue
      if not isinstance(candidate, dict) or not candidate.get("available"):
        continue
      if not normalize_text(candidate.get("url")):
        candidate = {**candidate, "url": normalize_text(peer_urls).split("|")[0]}
      candidates.append(candidate)
  candidates.sort(key=lambda item: (
    0 if item.get("immediate") else 1,
    int(item.get("queueDepth") or 0),
    -int(item.get("score") or 0),
    normalize_text(item.get("hostId")).lower()
  ))
  return candidates


def select_recovery_pool_execution(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]],
  host_id: str,
) -> Optional[Dict[str, Any]]:
  """Pick the next route for a recovering logical llm job via pool routing."""
  recovery = job.get("failureRecovery") if isinstance(job.get("failureRecovery"), dict) else {}
  failed = {
    normalize_text(item).lower()
    for item in (recovery.get("failedHosts") if isinstance(recovery.get("failedHosts"), list) else [])
    if normalize_text(item)
  }
  try:
    candidates = llm_pool_route_candidates({}, job, runtime_registry, host_id)
  except Exception:
    return None
  available = [
    candidate for candidate in candidates
    if isinstance(candidate, dict)
    and candidate.get("available")
    and llm_pool_tier(candidate) < 2
    and normalize_text(candidate.get("hostId")).lower() not in failed
  ]
  if not available:
    return None
  selected, _policy = select_llm_pool_candidate(
    available,
    normalize_text(host_id).lower(),
    max_queue_depth=routing_config()["maxQueueDepth"],
  )
  return selected


def forward_failed_chat_job(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]],
  host_id: str,
  error: BaseException,
) -> bool:
  """Forward a failed local chat job to an alternate local peer."""
  remote_job_id = normalize_text(job.get("remoteJobId"))
  recovery = failure_recovery_state(job)
  local_host = normalize_text(host_id).lower()
  if local_host:
    hosts = recovery.setdefault("failedHosts", [])
    if local_host not in hosts:
      hosts.append(local_host)
  candidates = failure_recovery_peer_candidates(
    job, runtime_registry, host_id, recovery.get("failedHosts") or []
  )
  for candidate in candidates:
    host = normalize_text(candidate.get("hostId"))
    route = {
      "selected": candidate,
      "candidates": candidates,
      "forwarded": True,
      "selectionPolicy": "failure-failover",
      "reason": f"failed over after runtime error: {normalize_text(error)[:240]}"
    }
    payload = {"routing": job.get("routing") or {}}
    try:
      result = forward_job_to_peer(payload, job, route)
    except Exception as err:
      result = {"accepted": False, "error": normalize_text(err)}
    if result.get("accepted"):
      with _LOCK:
        current = _JOBS.get(remote_job_id) if remote_job_id else None
        tracked = current or job
        tracked["failureRecovery"] = recovery
        tracked["message"] = (
          f"failed over to {host} after runtime error: {normalize_text(error)[:160]}"
        )
        try:
          persist_durable_job(tracked)
        except Exception as persist_error:
          print(
            f"[gpu-housekeeper] could not persist failed-over job {remote_job_id}: "
            f"{normalize_text(persist_error)}",
            flush=True
          )
      print(
        f"[gpu-housekeeper] failed over job {remote_job_id} to {host} after: "
        f"{normalize_text(error)}",
        flush=True
      )
      return True
    hosts = recovery.setdefault("failedHosts", [])
    failed_host = host.lower()
    if failed_host and failed_host not in hosts:
      hosts.append(failed_host)
    print(
      f"[gpu-housekeeper] failed-over attempt for {remote_job_id} to {host} rejected: "
      f"{normalize_text(result.get('error')) or 'peer rejected'}",
      flush=True
    )
  return False


def failure_recovery_external_backends(job: Dict[str, Any], recovery: Dict[str, Any]) -> List[str]:
  if dispatch_paused() or compaction.protected(job) or normalize_text(job.get("targetHostId")):
    return []
  spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  payload = spec.get("payload") if isinstance(spec.get("payload"), dict) else {}
  if _payload_contains_image(payload):
    return []
  failed = {
    normalize_text(item).lower()
    for item in (recovery.get("failedBackends") if isinstance(recovery.get("failedBackends"), list) else [])
    if normalize_text(item)
  }
  preferred = external_overflow_backend_for_job(job)
  has_tools = isinstance(payload.get("tools"), list) and bool(payload.get("tools"))
  backends: List[str] = []
  if preferred == "codex":
    if codex_auth_available():
      backends.append("codex-overflow")
    if commandcode_enabled():
      backends.append("commandcode")
  else:
    if commandcode_enabled():
      backends.append("commandcode")
    # Codex responses input drops tool definitions/results; only use it as a
    # fallback for text-only requests unless the request's effort partition
    # explicitly targets Codex.
    if codex_auth_available() and not has_tools:
      backends.append("codex-overflow")
  return [backend for backend in backends if backend not in failed]


def prepare_failure_external_job(job: Dict[str, Any], backend: str) -> None:
  runtime_name = "commandcode" if backend == "commandcode" else "codex-overflow"
  convert_job_to_external(job, runtime_name)
  if backend == "commandcode" and not external_overflow_uses_effort_models(job):
    job.pop("failureFailoverBackend", None)
  else:
    job["failureFailoverBackend"] = backend


def execute_failure_external_job(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Any],
  backend: str,
  cancel_event=None
) -> Dict[str, Any]:
  if backend == "commandcode":
    return execute_commandcode_job(job, runtime_registry, cancel_event=cancel_event)
  if backend == "codex-overflow":
    return execute_codex_overflow_job(job, runtime_registry, cancel_event=cancel_event)
  raise RuntimeError(f"unknown failure failover backend: {backend}")


def execute_commandcode_job(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Any],
  cancel_event=None
) -> Dict[str, Any]:
  """Chat completion via the CommandCode Provider API, with model fallback."""
  config = commandcode_config()
  if not config["apiKey"]:
    raise RuntimeError("commandcode overflow is not configured (no API key)")
  payload = job.get("jobSpec", {}).get("payload", {})
  # Free models spend tokens on hidden reasoning; a small caller budget
  # can return empty content, so enforce a floor for overflow work.
  requested = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
  request = {
    "messages": payload.get("messages"),
    "temperature": payload.get("temperature", 0),
    "max_tokens": max(requested, 256),
    "stream": False,
  }
  for key in ("tools", "tool_choice", "parallel_tool_calls", "stop"):
    if payload.get(key) is not None:
      request[key] = payload[key]
  session_id = normalize_text(job.get("sessionAffinityId")) or str(uuid.uuid4())
  errors = []
  started = time.monotonic()
  # Effort-based overflow (e.g. xhigh past the queue-wait guideline) uses
  # the paid effort model list; submission-time low-tier overflow uses
  # the free list.
  use_effort_models = (
    job.get("externalOverflowBackend") == "commandcode"
    or job.get("failureFailoverBackend") == "commandcode"
  )
  models = (config["effortModels"] if use_effort_models else []) or config["models"]
  for model in models:
    if cancel_event is not None and cancel_event.is_set():
      raise CancelledJobError("job cancelled before commandcode execution")
    attempt = {**request, "model": model}
    effort = COMMANDCODE_MAX_EFFORT.get(model)
    if effort:
      attempt["reasoning_effort"] = effort
    body = json.dumps(attempt, ensure_ascii=False).encode("utf-8")
    req = Request(
      config["baseUrl"].rstrip("/") + "/chat/completions",
      data=body,
      headers={
        "Authorization": f"Bearer {config['apiKey']}",
        "Content-Type": "application/json",
        "CommandCode-Session-Id": session_id,
        # Cloudflare rejects non-browser signatures with 1010.
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
      },
      method="POST",
    )
    try:
      with urlopen(req, timeout=max(5, int(os.environ.get("GPU_HOUSEKEEPER_COMMANDCODE_TIMEOUT_SEC", "120")))) as resp:
        data = json.loads(resp.read().decode("utf-8"))
      if not data.get("choices"):
        raise RuntimeError("empty choices from commandcode")
      record_commandcode_offload({**job, "executionSeconds": round(time.monotonic() - started, 3)}, model, "success")
      return {**data, "commandcodeModel": model}
    except (HTTPError, URLError, json.JSONDecodeError, KeyError, RuntimeError) as err:
      detail = normalize_text(getattr(err, "reason", err)) or "commandcode request failed"
      errors.append(f"{model}: {detail}")
  record_commandcode_offload({**job, "executionSeconds": round(time.monotonic() - started, 3)}, "", "fail")
  raise RuntimeError("all commandcode models failed: " + "; ".join(errors))


# Codex external overflow: llm-pool jobs at high/xhigh reasoning effort that
# stay queued past the guideline go to gpt-6-luna on the ChatGPT Codex backend
# (chatgpt.com/backend-api/codex/responses), not CommandCode. This mirrors the
# wire shape DSH's pi-ai openai-codex provider uses, but talks to it directly:
# a Bearer access token from ~/.codex/auth.json (the Codex CLI login), read
# fresh on every call because the CLI/DSH refresh it, with a refresh_token
# grant against auth.openai.com on 401. The backend requires streaming
# (stream: true with SSE events) and rejects service_tier "flex"
# (400 Unsupported service_tier), so requests omit service_tier and the
# account default tier applies; effort is xhigh.
DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api"
DEFAULT_CODEX_AUTH_FILE = "~/.codex/auth.json"
DEFAULT_CODEX_TOKEN_URL = "https://auth.openai.com/oauth/token"
DEFAULT_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
DEFAULT_CODEX_MODEL = "gpt-6-luna"
DEFAULT_CODEX_EFFORT = "xhigh"
DEFAULT_CODEX_SERVICE_TIER = ""
# Match the peer-rehome queue-wait guideline: with no idle local destination
# After 2 minutes from first arrival (across forwarding hops), a high/xhigh
# job should overflow to an external provider instead of waiting for a GPU.
DEFAULT_EXTERNAL_OVERFLOW_QUEUE_WAIT_SECONDS = 120.0


def external_overflow_queue_wait_seconds() -> float:
  return routing_config()["externalOverflowWaitSeconds"]


def codex_overflow_config() -> Dict[str, Any]:
  try:
    timeout = max(5, int(os.environ.get("GPU_HOUSEKEEPER_CODEX_TIMEOUT_SEC", "600")))
  except (TypeError, ValueError):
    timeout = 600
  return {
    "baseUrl": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_BASE_URL")) or DEFAULT_CODEX_BASE_URL,
    "authFile": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_AUTH_FILE")) or DEFAULT_CODEX_AUTH_FILE,
    "tokenUrl": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_TOKEN_URL")) or DEFAULT_CODEX_TOKEN_URL,
    "clientId": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_CLIENT_ID")) or DEFAULT_CODEX_CLIENT_ID,
    "model": routing_config()["codexOverflow"]["model"],
    "effort": routing_config()["codexOverflow"]["effort"],
    "serviceTier": normalize_text(os.environ.get("GPU_HOUSEKEEPER_CODEX_SERVICE_TIER")) or DEFAULT_CODEX_SERVICE_TIER,
    "timeoutSec": timeout,
  }


def read_codex_auth_file(path: Optional[str] = None) -> Dict[str, Any]:
  """Fresh read of the Codex CLI auth file; {} on any read/parse problem."""
  try:
    with open(os.path.expanduser(path or codex_overflow_config()["authFile"]), encoding="utf-8") as handle:
      data = json.load(handle)
  except (OSError, ValueError):
    return {}
  return data if isinstance(data, dict) else {}


def _jwt_claims(token: str) -> Dict[str, Any]:
  try:
    import base64
    payload = token.split(".")[1]
    payload += "=" * (-len(payload) % 4)
    claims = json.loads(base64.urlsafe_b64decode(payload).decode("utf-8"))
    return claims if isinstance(claims, dict) else {}
  except Exception:
    return {}


def _jwt_claim_account_id(token: str) -> str:
  claims = _jwt_claims(token)
  return normalize_text((claims.get("https://api.openai.com/auth") or {}).get("chatgpt_account_id"))


def codex_credentials() -> Dict[str, str]:
  """Current Codex bearer credentials, read fresh from the auth file."""
  tokens = read_codex_auth_file().get("tokens")
  if not isinstance(tokens, dict):
    return {}
  access_token = normalize_text(tokens.get("access_token"))
  return {
    "accessToken": access_token,
    "refreshToken": normalize_text(tokens.get("refresh_token")),
    "accountId": normalize_text(tokens.get("account_id")) or _jwt_claim_account_id(access_token),
  }


def codex_auth_available() -> bool:
  """True when this host holds a Codex access token that is still usable.

  A token that exists but is expired must not count: a stale token makes
  the local overflow path execute and fail with 403 instead of forwarding
  the job to a peer whose key is still valid."""
  access_token = codex_credentials().get("accessToken")
  if not access_token:
    return False
  exp = _jwt_claims(access_token).get("exp")
  if isinstance(exp, (int, float)):
    # Small skew: a token about to expire is no better than an expired one.
    return float(exp) > time.time() + 60
  return True


def _persist_refreshed_codex_tokens(new_tokens: Dict[str, str]) -> None:
  """Best-effort write-back of refreshed tokens to the auth file."""
  config = codex_overflow_config()
  path = os.path.expanduser(config["authFile"])
  try:
    current = read_codex_auth_file(path)
    tokens = current.get("tokens") if isinstance(current.get("tokens"), dict) else {}
    tokens.update({key: value for key, value in new_tokens.items() if value})
    current["tokens"] = tokens
    current["last_refresh"] = utc_now_iso()
    payload = json.dumps(current, indent=2) + "\n"
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".auth-", suffix=".tmp")
    try:
      with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
      try:
        os.replace(tmp_path, path)
      except OSError:
        # The auth file is often a single-file bind mount (compose mounts
        # ~/.codex/auth.json directly), where rename over the mount point
        # fails with EBUSY and refreshed tokens would never persist. Fall
        # back to writing in place through the mount.
        with open(path, "w", encoding="utf-8") as handle:
          handle.write(payload)
          handle.flush()
          os.fsync(handle.fileno())
    except Exception:
      try:
        os.unlink(tmp_path)
      except OSError:
        pass
      raise
  except Exception as err:
    print(f"[gpu-housekeeper] could not persist refreshed Codex tokens: {normalize_text(err)}", flush=True)


def refresh_codex_credentials() -> Dict[str, str]:
  """Exchange the stored refresh_token for a fresh access_token."""
  config = codex_overflow_config()
  credentials = codex_credentials()
  if not credentials.get("refreshToken"):
    raise RuntimeError("no Codex refresh token available")
  body = urlencode({
    "grant_type": "refresh_token",
    "refresh_token": credentials["refreshToken"],
    "client_id": config["clientId"],
  }).encode("utf-8")
  req = Request(
    config["tokenUrl"], data=body,
    headers={"Content-Type": "application/x-www-form-urlencoded"},
    method="POST",
  )
  with urlopen(req, timeout=30) as resp:
    data = json.loads(resp.read().decode("utf-8"))
  access_token = normalize_text(data.get("access_token"))
  if not access_token:
    raise RuntimeError("Codex token refresh returned no access token")
  new_tokens = {"access_token": access_token}
  if normalize_text(data.get("refresh_token")):
    new_tokens["refresh_token"] = normalize_text(data["refresh_token"])
  _persist_refreshed_codex_tokens(new_tokens)
  return {**credentials, "accessToken": access_token,
          "refreshToken": new_tokens.get("refresh_token") or credentials["refreshToken"]}


def codex_responses_input(messages: List[Any]) -> List[Dict[str, Any]]:
  """Convert chat messages to Responses API input items."""
  input_items: List[Dict[str, Any]] = []
  for message in messages:
    if not isinstance(message, dict):
      continue
    role = normalize_text(message.get("role")).lower()
    if role not in {"system", "developer", "user", "assistant"}:
      continue
    content = message.get("content")
    if isinstance(content, str):
      input_items.append({"role": role, "content": content})
    elif isinstance(content, list):
      parts: List[Dict[str, Any]] = []
      for part in content:
        if isinstance(part, str):
          parts.append({"type": "input_text" if role != "assistant" else "output_text", "text": part})
        elif isinstance(part, dict):
          part_type = normalize_text(part.get("type")).lower()
          text = normalize_text(part.get("text") or part.get("content"))
          if part_type in {"text", "input_text", "output_text"} and text:
            parts.append({"type": "output_text" if role == "assistant" else "input_text", "text": text})
          elif part_type in {"image_url", "input_image"} and normalize_text(part.get("image_url") or part.get("imageUrl")):
            parts.append({"type": "input_image", "image_url": normalize_text(part.get("image_url") or part.get("imageUrl"))})
      if parts:
        input_items.append({"role": role, "content": parts})
  return input_items


def parse_codex_responses_text(data: Dict[str, Any]) -> str:
  texts: List[str] = []
  for item in data.get("output") or []:
    if not isinstance(item, dict) or normalize_text(item.get("type")).lower() != "message":
      continue
    for part in item.get("content") or []:
      if isinstance(part, dict) and normalize_text(part.get("type")).lower() == "output_text":
        text = normalize_text(part.get("text"))
        if text:
          texts.append(text)
  return "".join(texts)


def parse_codex_sse_events(raw: bytes) -> List[Dict[str, Any]]:
  """Parse a Codex responses SSE stream into its data events."""
  events: List[Dict[str, Any]] = []
  for block in raw.decode("utf-8", "replace").split("\n\n"):
    for line in block.split("\n"):
      if not line.startswith("data: "):
        continue
      try:
        event = json.loads(line[6:])
      except json.JSONDecodeError:
        continue
      if isinstance(event, dict):
        events.append(event)
  return events


def codex_completed_response(events: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
  """The response payload of a response.completed SSE event, if any."""
  for event in events:
    if normalize_text(event.get("type")).lower() != "response.completed":
      continue
    response = event.get("response")
    if isinstance(response, dict):
      return response
  return None


def codex_incomplete_response(events: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
  """The response payload of a response.incomplete SSE event, if any."""
  for event in events:
    if normalize_text(event.get("type")).lower() != "response.incomplete":
      continue
    response = event.get("response")
    if isinstance(response, dict):
      return response
  return None


def execute_codex_overflow_job(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]],
  cancel_event=None
) -> Dict[str, Any]:
  """Chat completion via the ChatGPT Codex backend (gpt-6-luna, xhigh, streaming SSE)."""
  config = codex_overflow_config()
  credentials = codex_credentials()
  if not credentials.get("accessToken"):
    raise RuntimeError("codex overflow is not configured (no Codex access token)")
  payload = job.get("jobSpec", {}).get("payload", {}) if isinstance(job.get("jobSpec"), dict) else {}
  messages = payload.get("messages") if isinstance(payload, dict) else None
  if not isinstance(messages, list) or not messages:
    raise RuntimeError("codex overflow requires a messages payload")
  try:
    requested = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
  except (TypeError, ValueError):
    requested = 1024
  request: Dict[str, Any] = {
    "model": config["model"],
    "store": False,
    "stream": True,
    "input": codex_responses_input(messages),
    "reasoning": {"effort": config["effort"], "summary": "auto"},
    "max_output_tokens": max(requested, 256),
  }
  if config["serviceTier"]:
    request["service_tier"] = config["serviceTier"]
  if isinstance(payload.get("temperature"), (int, float)):
    request["temperature"] = payload["temperature"]
  started = time.monotonic()
  last_error = "codex request failed"
  for attempt in range(2):
    if cancel_event is not None and cancel_event.is_set():
      raise CancelledJobError("job cancelled before codex overflow execution")
    headers = {
      "Authorization": f"Bearer {credentials['accessToken']}",
      "Content-Type": "application/json",
    }
    if credentials.get("accountId"):
      headers["chatgpt-account-id"] = credentials["accountId"]
    body = json.dumps(request, ensure_ascii=False).encode("utf-8")
    req = Request(
      config["baseUrl"].rstrip("/") + "/codex/responses",
      data=body, headers=headers, method="POST",
    )
    try:
      with urlopen(req, timeout=config["timeoutSec"]) as resp:
        events = parse_codex_sse_events(resp.read())
      completed = codex_completed_response(events)
      incomplete = codex_incomplete_response(events)
      if completed is None and incomplete is None:
        last = normalize_text(events[-1].get("type")) if events else "none"
        raise RuntimeError(
          f"codex overflow stream ended without a terminal response event (last event: {last})")
      response = completed if completed is not None else incomplete
      finish_reason = "stop" if completed is not None else "length"
      text = parse_codex_responses_text(response)
      if not text:
        reason = ""
        if isinstance(response.get("incomplete_details"), dict):
          reason = normalize_text(response.get("incomplete_details").get("reason"))
        raise RuntimeError(
          "empty output from Codex backend" + (f" (incomplete reason: {reason})" if reason else ""))
      usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
      result = {
        "id": response.get("id"),
        "object": "chat.completion",
        "model": response.get("model") or config["model"],
        "choices": [{
          "index": 0,
          "message": {"role": "assistant", "content": text},
          "finish_reason": finish_reason,
        }],
        "usage": {
          "prompt_tokens": usage.get("input_tokens"),
          "completion_tokens": usage.get("output_tokens"),
          "total_tokens": usage.get("total_tokens"),
        },
        "codexModel": config["model"],
        "codexOverflow": True,
      }
      record_codex_offload({**job, "executionSeconds": round(time.monotonic() - started, 3)}, config["model"], "success")
      return result
    except HTTPError as err:
      if err.code == 401 and attempt == 0:
        try:
          credentials = refresh_codex_credentials()
          continue
        except Exception as refresh_err:
          last_error = f"Codex token refresh failed: {normalize_text(refresh_err)}"
          break
      last_error = normalize_text(getattr(err, "reason", err)) or "codex request failed"
      break
    except (URLError, json.JSONDecodeError, RuntimeError) as err:
      last_error = normalize_text(getattr(err, "reason", err)) or "codex request failed"
      break
  record_codex_offload({**job, "executionSeconds": round(time.monotonic() - started, 3)}, "", "fail")
  raise RuntimeError(last_error)


def _transcode_webp_data_url(url: str) -> str:
  """Decode a WebP data URL and re-encode it as a PNG data URL via ffmpeg."""
  marker = ";base64,"
  payload = url.split(marker, 1)[1]
  try:
    raw = base64.b64decode(payload, validate=True)
  except (binascii.Error, ValueError) as err:
    raise RuntimeError(f"WebP image data is not valid base64: {normalize_text(err)}") from err
  with tempfile.TemporaryDirectory(prefix="gpu-housekeeper-webp-") as tmp:
    source = os.path.join(tmp, "input.webp")
    target = os.path.join(tmp, "output.png")
    with open(source, "wb") as handle:
      handle.write(raw)
    try:
      subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source, "-frames:v", "1", target],
        check=True, timeout=30, capture_output=True,
      )
    except FileNotFoundError as err:
      raise RuntimeError("WebP image transcoding requires ffmpeg, which is not installed") from err
    except subprocess.TimeoutExpired as err:
      raise RuntimeError("WebP image transcoding timed out") from err
    except subprocess.CalledProcessError as err:
      detail = normalize_text(err.stderr.decode("utf-8", "replace")) if err.stderr else ""
      raise RuntimeError(f"WebP image transcoding failed: {detail or 'ffmpeg exited non-zero'}") from err
    with open(target, "rb") as handle:
      png = handle.read()
  return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def transcode_webp_images(request: Dict[str, Any]) -> Dict[str, Any]:
  """Rewrite WebP data-URL images in a chat request to PNG.

  The DSH attachment service encodes alpha images as WebP, but llama.cpp's
  vision loader (stb_image) cannot decode WebP and answers with a cryptic
  "Failed to load image or audio file" 400. ffmpeg is in the Housekeeper
  image, so transcode here instead of depending on each runtime's decoder
  (Glimmer's mtmd needs a modern ffmpeg; llamampere has none). Payloads
  without WebP images are returned unchanged.
  """
  messages = request.get("messages")
  if not isinstance(messages, list):
    return request
  changed = False
  new_messages = []
  for message in messages:
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
      new_messages.append(message)
      continue
    new_content = []
    for part in message["content"]:
      if isinstance(part, dict) and part.get("type") == "image_url":
        image_url = part.get("image_url")
        if isinstance(image_url, dict) and isinstance(image_url.get("url"), str) \
            and image_url["url"].startswith("data:image/webp") and ";base64," in image_url["url"]:
          new_content.append({**part, "image_url": {**image_url, "url": _transcode_webp_data_url(image_url["url"])}})
          changed = True
          continue
        if isinstance(image_url, str) and image_url.startswith("data:image/webp") and ";base64," in image_url:
          new_content.append({**part, "image_url": _transcode_webp_data_url(image_url)})
          changed = True
          continue
      new_content.append(part)
    new_messages.append({**message, "content": new_content})
  return {**request, "messages": new_messages} if changed else request


def execute_llama_cpp_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict) or normalize_text(job_spec.get("kind")).lower() != "llama.cpp-chat":
    raise RuntimeError("unsupported llama.cpp job kind")
  payload = job_spec.get("payload")
  if not isinstance(payload, dict):
    raise RuntimeError("llama.cpp-chat payload must be a map")
  model = (
    normalize_text(job.get("resolvedModel"))
    or normalize_text(payload.get("model"))
    or normalize_text(job.get("profileName"))
  )
  if not model:
    raise RuntimeError("llama.cpp-chat requires a model name or alias")

  ensure_runtime_ready(runtime_registry, "llama.cpp")
  runtime_entry = runtime_registry.get("llama.cpp") or {}
  status = parse_runtime_status(runtime_entry)
  if status.get("status") != "running" or status.get("loaded") is not True:
    raise RuntimeError(status.get("message") or "llama.cpp model is not ready")

  request = transcode_webp_images(dict(payload))
  if status.get("model") in TURN_SCOPED_THINKING_MODELS:
    options = payload.get("chat_template_kwargs", {})
    if isinstance(options, dict) and "preserve_thinking" not in options:
      request["chat_template_kwargs"] = {**options, "preserve_thinking": False}
  request["model"] = model
  request["stream"] = payload.get("stream") is True and callable(getattr(_JOB_CONTEXT, "on_chunk", None))
  timeout_sec = int(job_spec.get("timeoutSec") or os.environ.get("LLAMACPP_RUNTIME_TIMEOUT_SEC", "1800"))
  def complete(body):
    return request_llama_cpp_json(
      "/v1/chat/completions", body, timeout_sec=timeout_sec, runtime_entry=runtime_entry
    )

  parse_error = "Failed to parse tool call arguments as JSON"
  try:
    try:
      result = complete(request)
    except RuntimeError as first:
      # HTTP rejection precedes any streamed deltas. Never replay a partial
      # stream. Keep the original tools and budget; free reasoning tokens.
      # A no-tools request whose output tripped the peg-native chat parser
      # (e.g. a compaction summary echoing tool syntax) gets one retry with
      # reasoning freed; tool-using requests keep their original tools.
      retry = str(first).startswith("llama.cpp API request failed (500):") \
        and request.get("reasoning_effort") != "none" \
        and ((request.get("tools") and parse_error in str(first))
             or (not request.get("tools") and "peg-native" in str(first)))
      if not retry:
        raise
      result = complete(dict(request, reasoning_effort="none"))
  except RuntimeError as err:
    message = normalize_text(err)
    if "image input is not supported" in message:
      # This llama.cpp model was loaded without a multimodal projector (mmproj),
      # so it cannot process images. Failing the job with an opaque 500 kills
      # the agent's turn. Instead return a normal completion carrying an
      # assistant message: the harness treats it as a model response, the turn
      # ends gracefully, and the agent can adapt (continue with text only).
      result = {
        "choices": [{
          "message": {
            "role": "assistant",
            "content": (
              "I could not process the image in this request: the model handling "
              "it was loaded without a vision projector, so it accepts text "
              "only. Please continue without the image, or describe what the "
              "image shows in text."
            )
          },
          "finish_reason": "stop"
        }],
        "model": model,
        "usage": None
      }
    elif parse_error in message:
      # A parser error alone cannot establish truncation or execution history.
      result = {
        "choices": [{
          "message": {
            "role": "assistant",
            "content": "Housekeeper: llama.cpp reported invalid tool-call JSON. No valid call was returned for this step."
          },
          "finish_reason": "stop"
        }],
        "model": model,
        "usage": None
      }
    else:
      raise
  profile_name = normalize_text(job.get("profileName")) or model
  with _LOCK:
    _PROFILES[profile_name] = {
      "profileName": profile_name,
      "runtimeName": "llama.cpp",
      "loaded": True
    }
  return result


def execute_glimmer_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict) or normalize_text(job_spec.get("kind")).lower() != "glimmer-chat":
    raise RuntimeError("unsupported glimmer job kind")
  payload = job_spec.get("payload")
  if not isinstance(payload, dict):
    raise RuntimeError("glimmer-chat payload must be a map")
  model = normalize_text(payload.get("model")) or normalize_text(job.get("profileName"))
  if not model:
    raise RuntimeError("glimmer-chat requires a model name or alias")

  runtime_entry = runtime_registry.get("glimmer") or {}
  model = resolve_glimmer_model(model, runtime_entry)
  ensure_runtime_ready(runtime_registry, "glimmer")
  status = parse_runtime_status(runtime_entry)
  if status.get("status") != "running" or status.get("loaded") is not True:
    raise RuntimeError(status.get("message") or "glimmer model is not ready")
  # parse_runtime_status returns early for llama.cpp-openai without a
  # visionAvailable field; probe /props directly, as the route guard does.
  if glimmer_job_requires_vision(job) and llama_cpp_vision_available(runtime_entry) is not True:
    raise RuntimeError("glimmer runtime does not advertise image support")

  request = transcode_webp_images(dict(payload))
  request["model"] = model
  request["stream"] = payload.get("stream") is True and callable(getattr(_JOB_CONTEXT, "on_chunk", None))
  timeout_sec = int(job_spec.get("timeoutSec") or os.environ.get("GLIMMER_RUNTIME_TIMEOUT_SEC", "1800"))
  def complete(body):
    return request_llama_cpp_json(
      "/v1/chat/completions", body, timeout_sec=timeout_sec, runtime_entry=runtime_entry
    )

  parse_error = "Failed to parse tool call arguments as JSON"
  try:
    try:
      result = complete(request)
    except RuntimeError as first:
      # HTTP rejection precedes any streamed deltas. Never replay a partial
      # stream. Keep the original tools and budget; free reasoning tokens.
      # A no-tools request whose output tripped the peg-native chat parser
      # (e.g. a compaction summary echoing tool syntax) gets one retry with
      # reasoning freed; tool-using requests keep their original tools.
      retry = str(first).startswith("llama.cpp API request failed (500):") \
        and request.get("reasoning_effort") != "none" \
        and ((request.get("tools") and parse_error in str(first))
             or (not request.get("tools") and "peg-native" in str(first)))
      if not retry:
        raise
      result = complete(dict(request, reasoning_effort="none"))
  except RuntimeError as err:
    message = normalize_text(err)
    if parse_error in message:
      # A parser error alone cannot establish truncation or execution history.
      result = {
        "choices": [{
          "message": {
            "role": "assistant",
            "content": "Housekeeper: glimmer reported invalid tool-call JSON. No valid call was returned for this step."
          },
          "finish_reason": "stop"
        }],
        "model": model,
        "usage": None
      }
    else:
      raise
  profile_name = model
  with _LOCK:
    _PROFILES[profile_name] = {
      "profileName": profile_name,
      "runtimeName": "glimmer",
      "loaded": True
    }
  return result


def execute_qwen4_fast_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict) or normalize_text(job_spec.get("kind")).lower() != "qwen4-fast-chat":
    raise RuntimeError("unsupported qwen4_fast job kind")
  payload = job_spec.get("payload")
  if not isinstance(payload, dict):
    raise RuntimeError("qwen4_fast-chat payload must be a map")
  profile_name = normalize_text(job.get("profileName"))
  model = normalize_text(payload.get("model")) or profile_name
  if not model:
    raise RuntimeError("qwen4_fast-chat requires a model name or profile")

  ensure_runtime_ready(runtime_registry, "qwen4_fast")
  runtime_entry = runtime_registry.get("qwen4_fast") or {}
  status = parse_runtime_status(runtime_entry)
  if status.get("status") != "running" or status.get("loaded") is not True:
    raise RuntimeError(status.get("message") or "qwen4_fast model is not ready")

  request = transcode_webp_images(dict(payload))
  request.pop("resourceRequest", None)
  request.pop("resource_request", None)
  request["model"] = model
  request["stream"] = False
  timeout_sec = int(job_spec.get("timeoutSec") or os.environ.get("QWEN4_FAST_RUNTIME_TIMEOUT_SEC", "1800"))
  result = request_qwen4_fast_json(
    "/v1/chat/completions",
    request,
    timeout_sec=timeout_sec,
    runtime_entry=runtime_entry
  )
  profile_name = profile_name or model
  with _LOCK:
    _PROFILES[profile_name] = {
      "profileName": profile_name,
      "runtimeName": "qwen4_fast",
      "loaded": True
    }
  return result


def execute_huggingface_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  profile_name = normalize_text(job.get("profileName"))
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict):
    raise RuntimeError("huggingface jobSpec must be a map")
  kind = normalize_text(job_spec.get("kind")).lower()
  if kind != "huggingface-generate":
    raise RuntimeError(f"unsupported huggingface job kind: {kind or 'missing'}")
  payload = job_spec.get("payload")
  if not isinstance(payload, dict):
    raise RuntimeError("huggingface payload must be a map")
  payload = dict(payload)
  payload.pop("resourceRequest", None)
  payload.pop("resource_request", None)

  with _LOCK:
    was_loaded = bool(_PROFILES.get(profile_name, {}).get("loaded", False))
  ensure_runtime_ready(runtime_registry, runtime_name)
  result = request_huggingface_json(
    "/generate",
    payload,
    timeout_sec=int(payload.get("timeoutSec") or os.environ.get("HUGGINGFACE_RUNTIME_TIMEOUT_SEC", "1800"))
  )
  if result.get("error"):
    raise RuntimeError(normalize_text(result.get("error")))
  with _LOCK:
    _PROFILES[profile_name] = {
      "profileName": profile_name,
      "runtimeName": runtime_name,
      "loaded": True
    }
  if not was_loaded:
    try:
      timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
      metadata = result.get("metadataRecord") if isinstance(result.get("metadataRecord"), dict) else {}
      load_ms = float(timing.get("loadTimeMs"))
      if math.isfinite(load_ms) and load_ms > 0:
        loaded_at = normalize_text(metadata.get("loadedAt"))
        record_model_loading(
          host_id=normalize_text(state.HOST_ID),
          runtime_name=runtime_name,
          model_name=normalize_text(payload.get("model")) or profile_name,
          model_digest=normalize_text(metadata.get("modelDigest")),
          load_identity=loaded_at,
          observed_at=loaded_at,
          loading_seconds=load_ms / 1000,
          load_source="criterion-huggingface loadTimeMs"
        )
    except (TypeError, ValueError):
      pass
    except Exception as err:
      print(f"gpu housekeeper could not persist Hugging Face load observation: {normalize_text(err)}", flush=True)
  return result


COMFYUI_SPEC_TEMPLATES: Dict[str, tuple[str, str]] = {
  # job kind -> (env override, shipped default filename)
  "comfyui-draw": ("GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE", "t2i.json"),
  "comfyui-say": ("GPU_HOUSEKEEPER_COMFYUI_TTS_TEMPLATE", "tts.json"),
  "comfyui-hear": ("GPU_HOUSEKEEPER_COMFYUI_STT_TEMPLATE", "stt.json"),
}


def is_simple_comfyui_prompt(prompt: Any, kind: str = "") -> bool:
  """A flat prompt spec rather than a ComfyUI API graph.

  A graph has node-shaped values (dicts with `class_type`); a spec is flat
  and carries the kind's required field: `positive` for draw, `text` for
  say, and nothing required for hear (the audio arrives via audioInput).
  `comfyui-prompt` jobs always take a full graph.
  """
  if not isinstance(prompt, dict):
    return False
  # A graph maps node ids to node dicts; a spec only carries scalar values.
  if any(isinstance(value, dict) for value in prompt.values()):
    return False
  kind = normalize_text(kind).lower()
  if kind == "comfyui-draw":
    return bool(normalize_text(prompt.get("positive")))
  if kind == "comfyui-say":
    return bool(normalize_text(prompt.get("text")))
  if kind == "comfyui-hear":
    return True
  return False


def comfyui_template_path(kind: str) -> str:
  env_name, default_file = COMFYUI_SPEC_TEMPLATES[normalize_text(kind).lower()]
  return normalize_text(os.environ.get(env_name)) or str(
    Path(__file__).resolve().parent / "comfyui_templates" / default_file
  )


def load_comfyui_template(kind: str) -> Dict[str, Any]:
  env_name, _default_file = COMFYUI_SPEC_TEMPLATES[normalize_text(kind).lower()]
  path = comfyui_template_path(kind)
  try:
    template = json.loads(Path(path).read_text(encoding="utf-8"))
  except (OSError, ValueError) as err:
    raise RuntimeError(
      f"{kind} prompt spec needs a template at {path} "
      f"(set {env_name} to a ComfyUI API-format graph): {normalize_text(err)}"
    ) from err
  if not isinstance(template, dict) or not template:
    raise RuntimeError(f"{kind} template at {path} must be a non-empty graph map")
  return template


def _set_literal(node_inputs: Dict[str, Any], key: str, value: Any) -> None:
  # Only overwrite literal inputs; linked inputs (lists) stay wired.
  if isinstance(node_inputs.get(key), list):
    return
  node_inputs[key] = value


def _set_first_literal(graph: Dict[str, Any], input_names: List[str], value: Any) -> bool:
  """Set the first literal input matching any of input_names; False if none."""
  for node in graph.values():
    if not isinstance(node, dict):
      continue
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
      continue
    for name in input_names:
      if name in inputs and not isinstance(inputs[name], list):
        inputs[name] = value
        return True
  return False


def _build_draw_graph(spec: Dict[str, Any]) -> Dict[str, Any]:
  positive = normalize_text(spec.get("positive"))
  if not positive:
    raise RuntimeError("comfyui prompt spec requires a non-empty 'positive' prompt")
  graph = copy.deepcopy(load_comfyui_template("comfyui-draw"))
  clip_nodes: List[Dict[str, Any]] = []
  for node in graph.values():
    if not isinstance(node, dict):
      continue
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
      continue
    class_type = normalize_text(node.get("class_type"))
    if class_type == "CLIPTextEncode":
      clip_nodes.append(inputs)
    elif class_type == "EmptyLatentImage":
      for key in ("width", "height"):
        if key in spec:
          try:
            value = int(spec[key])
          except (TypeError, ValueError, OverflowError) as err:
            raise RuntimeError(f"comfyui prompt spec '{key}' must be a positive integer") from err
          if value <= 0:
            raise RuntimeError(f"comfyui prompt spec '{key}' must be a positive integer")
          _set_literal(inputs, key, value)
    elif class_type == "KSampler":
      for key in ("seed", "steps"):
        if key in spec:
          try:
            value = int(spec[key])
          except (TypeError, ValueError, OverflowError) as err:
            raise RuntimeError(f"comfyui prompt spec '{key}' must be an integer") from err
          _set_literal(inputs, key, value)
      if "cfg" in spec:
        try:
          _set_literal(inputs, "cfg", float(spec["cfg"]))
        except (TypeError, ValueError, OverflowError) as err:
          raise RuntimeError("comfyui prompt spec 'cfg' must be a number") from err
      for key in ("sampler_name", "scheduler"):
        if key in spec:
          _set_literal(inputs, key, normalize_text(spec[key]))
  if not clip_nodes:
    raise RuntimeError("comfyui-draw template has no CLIPTextEncode node to receive the prompt")
  _set_literal(clip_nodes[0], "text", positive)
  if len(clip_nodes) > 1 and normalize_text(spec.get("negative")):
    _set_literal(clip_nodes[1], "text", normalize_text(spec.get("negative")))
  return graph


def _build_say_graph(spec: Dict[str, Any]) -> Dict[str, Any]:
  text = normalize_text(spec.get("text"))
  if not text:
    raise RuntimeError("comfyui-say prompt spec requires a non-empty 'text' field")
  graph = copy.deepcopy(load_comfyui_template("comfyui-say"))
  # Script text and tone/style instruction use different input names
  # across TTS nodes (e.g. `script`/`default_instruct` on Qwen3-TTS).
  if not _set_first_literal(graph, ["text", "script"], text):
    raise RuntimeError("comfyui-say template has no literal 'text'/'script' input to receive the script")
  if normalize_text(spec.get("instruct")):
    _set_first_literal(graph, ["instruct", "default_instruct"], normalize_text(spec.get("instruct")))
  for key, value in spec.items():
    if key in {"text", "instruct"}:
      continue
    _set_first_literal(graph, [key], value)
  return graph


def build_comfyui_prompt_from_spec(spec: Dict[str, Any], kind: str = "") -> Dict[str, Any]:
  """Build a ComfyUI API graph from a simple prompt spec using the template.

  The template carries the operator's model and voice names; linked
  inputs stay wired. `comfyui-hear` specs expand to the template as-is
  (the audio is injected by audioInput handling at execution).
  """
  kind = normalize_text(kind).lower()
  if kind == "comfyui-draw":
    return _build_draw_graph(spec)
  if kind == "comfyui-say":
    return _build_say_graph(spec)
  if kind == "comfyui-hear":
    return copy.deepcopy(load_comfyui_template("comfyui-hear"))
  raise RuntimeError(f"comfyui prompt specs are not supported for kind {kind or 'missing'}")


def comfyui_audio_input_path(prompt: Dict[str, Any]) -> str:
  """`{nodeId}.inputs.audio` for the unique LoadAudio node, else ""."""
  matches = [
    node_id for node_id, node in prompt.items()
    if isinstance(node, dict) and normalize_text(node.get("class_type")) == "LoadAudio"
  ]
  return f"{matches[0]}.inputs.audio" if len(matches) == 1 else ""


def comfyui_resolved_prompt(job_spec: Dict[str, Any]) -> Dict[str, Any]:
  """The API graph a comfyui job will run: simple specs are expanded."""
  prompt = job_spec.get("prompt") if isinstance(job_spec.get("prompt"), dict) else job_spec.get("workflow")
  if not isinstance(prompt, dict):
    return {}
  if is_simple_comfyui_prompt(prompt, job_spec.get("kind")):
    try:
      return build_comfyui_prompt_from_spec(prompt, job_spec.get("kind"))
    except RuntimeError:
      return {}
  return prompt


def normalize_comfyui_prompt(job_spec: Dict[str, Any]) -> Dict[str, Any]:
  prompt = job_spec.get("prompt") if isinstance(job_spec.get("prompt"), dict) else job_spec.get("workflow")
  if not isinstance(prompt, dict):
    raise RuntimeError("comfyui prompt is required")
  if is_simple_comfyui_prompt(prompt, job_spec.get("kind")):
    return build_comfyui_prompt_from_spec(prompt, job_spec.get("kind"))
  return prompt


def is_comfyui_cuda_context_error(error: BaseException) -> bool:
  """Return true only for the stale CUDA context failure ComfyUI can recover from."""
  message = normalize_text(error)
  return bool(re.search(r"cuda(?:error|.*error).*operation not permitted|cudaErrorNotPermitted", message, re.IGNORECASE))


def poll_comfyui_history(prompt_id: str, timeout_sec: int, interval_sec: float = 0.5) -> Dict[str, Any]:
  deadline = time.time() + max(1, timeout_sec)
  while time.time() <= deadline:
    history = request_comfyui_json(f"/history/{prompt_id}", None, timeout_sec=10)
    entry = history.get(prompt_id) if isinstance(history, dict) else None
    if isinstance(entry, dict):
      status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
      if isinstance(status, dict):
        status_str = normalize_text(status.get("status_str")).lower()
        completed = bool(status.get("completed", False))
        if status_str in {"error", "failed", "fail"}:
          raise RuntimeError(json.dumps(status, ensure_ascii=False))
        if completed or status_str in {"success", "completed"}:
          return entry
      if entry.get("outputs"):
        return entry
    time.sleep(max(0.05, interval_sec))
  raise RuntimeError(f"comfyui timed out waiting for prompt {prompt_id}")



def katago_model_path(job_spec: Dict[str, Any], profile_name: str) -> str:
  return normalize_text(job_spec.get("modelPath") or os.environ.get("KATAGO_MODEL_PATH")) or f"/models/{profile_name}.bin.gz"


def katago_config_path(job_spec: Dict[str, Any]) -> str:
  return normalize_text(job_spec.get("configPath") or os.environ.get("KATAGO_CONFIG_PATH")) or "/katago/analysis.cfg"


def docker_exec_json_line(container_name: str, args: List[str], payload: Dict[str, Any], timeout_sec: int) -> Dict[str, Any]:
  try:
    proc = subprocess.run(
      ["docker", "exec", "-i", container_name, *args],
      input=json.dumps(payload, ensure_ascii=False) + "\n",
      capture_output=True,
      text=True,
      timeout=max(1, timeout_sec)
    )
  except FileNotFoundError:
    raise RuntimeError("docker CLI unavailable")
  except subprocess.TimeoutExpired:
    raise RuntimeError("katago analysis timed out")

  stdout = proc.stdout or ""
  stderr = normalize_text(proc.stderr)
  if proc.returncode != 0:
    raise RuntimeError(stderr or f"katago exited {proc.returncode}")

  for raw_line in stdout.splitlines():
    line = raw_line.strip()
    if not line or not (line.startswith("{") or line.startswith("[")):
      continue
    try:
      parsed = json.loads(line)
    except Exception:
      continue
    if isinstance(parsed, dict):
      return parsed
  raise RuntimeError(stderr or "katago returned no JSON result")


def execute_katago_lifecycle(kind: str, runtime_name: str, profile_name: str, runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  entry = runtime_registry.get(runtime_name)
  if not entry:
    raise RuntimeError(f"runtime not managed: {runtime_name}")

  if kind == "katago-status":
    status = parse_runtime_status(entry)
    return {"message": status.get("message") or status.get("status") or "status", "runtime": status}
  if kind == "katago-begin":
    ensure_runtime_ready(runtime_registry, runtime_name)
    status = parse_runtime_status(entry)
    return {"message": "katago begun", "runtime": status}
  if kind == "katago-discharge":
    result = runtime_action(runtime_registry, runtime_name, "stopAction")
    with _LOCK:
      if profile_name in _PROFILES:
        _PROFILES[profile_name]["loaded"] = False
    if not result.get("success"):
      raise RuntimeError(result.get("message") or "katago discharge failed")
    return {"message": "katago discharged", "runtime": result}
  if kind == "katago-restart":
    result = runtime_action(runtime_registry, runtime_name, "restartAction")
    if not result.get("success"):
      raise RuntimeError(result.get("message") or "katago restart failed")
    status = parse_runtime_status(entry)
    return {"message": "katago restarted", "runtime": status}
  raise RuntimeError(f"unsupported katago lifecycle kind: {kind}")


def execute_katago_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  profile_name = normalize_text(job.get("profileName")) or "default"
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict):
    raise RuntimeError("katago jobSpec must be a map")

  kind = normalize_text(job_spec.get("kind")).lower()
  if kind in {"katago-begin", "katago-discharge", "katago-restart", "katago-status"}:
    return execute_katago_lifecycle(kind, runtime_name, profile_name, runtime_registry)
  if kind != "katago-analyze":
    raise RuntimeError(f"unsupported katago job kind: {kind or 'missing'}")

  ensure_runtime_ready(runtime_registry, runtime_name)
  entry = runtime_registry.get(runtime_name) or {}
  container_name = normalize_text(entry.get("containerName")) or "katago"
  query = job_spec.get("query")
  if not isinstance(query, dict):
    raise RuntimeError("katago query is required")
  model_path = katago_model_path(job_spec, profile_name)
  config_path = katago_config_path(job_spec)
  timeout_sec = int(job_spec.get("timeoutSec") or os.environ.get("KATAGO_RUNTIME_TIMEOUT_SEC", "120"))
  args = ["env", "APPIMAGE_EXTRACT_AND_RUN=1", "katago", "analysis", "-model", model_path, "-config", config_path]
  result = docker_exec_json_line(container_name, args, query, timeout_sec=timeout_sec)
  with _LOCK:
    _PROFILES[profile_name] = {
      "profileName": profile_name,
      "runtimeName": runtime_name,
      "loaded": True
    }
  return result


def execute_comfyui_job_once(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  profile_name = normalize_text(job.get("profileName"))
  job_spec = job.get("jobSpec")
  if not isinstance(job_spec, dict):
    raise RuntimeError("comfyui jobSpec must be a map")

  kind = normalize_text(job_spec.get("kind")).lower()
  if kind not in {"comfyui-draw", "comfyui-say", "comfyui-hear", "comfyui-prompt"}:
    raise RuntimeError(f"unsupported comfyui job kind: {kind or 'missing'}")

  ensure_runtime_ready(runtime_registry, runtime_name)
  prompt = copy.deepcopy(normalize_comfyui_prompt(job_spec))
  audio_input = job_spec.get("audioInput")
  if audio_input is not None:
    if kind != "comfyui-hear":
      raise RuntimeError("comfyui audioInput is only supported for comfyui-hear")
    prompt_path = normalize_text(audio_input.get("promptPath")) if isinstance(audio_input, dict) else ""
    if not prompt_path:
      prompt_path = comfyui_audio_input_path(prompt)
    if not prompt_path:
      raise RuntimeError(
        "comfyui-hear needs audioInput.promptPath (for example '4.inputs.audio'), "
        "or a graph with exactly one LoadAudio node to auto-detect it"
      )
    uploaded_audio = upload_comfyui_audio(audio_input)
    set_nested_value(prompt, prompt_path, uploaded_audio)
  client_id = normalize_text(job_spec.get("clientId")) or f"pyash-{uuid.uuid4().hex[:12]}"
  queued = request_comfyui_json("/prompt", {"client_id": client_id, "prompt": prompt}, timeout_sec=30)
  if queued.get("error"):
    raise RuntimeError(f"comfyui prompt rejected: {queued.get('error')}")
  node_errors = queued.get("node_errors")
  if isinstance(node_errors, dict) and len(node_errors) > 0:
    raise RuntimeError(f"comfyui prompt node_errors: {json.dumps(node_errors, ensure_ascii=False)}")
  prompt_id = normalize_text(queued.get("prompt_id"))
  if not prompt_id:
    raise RuntimeError("comfyui prompt_id missing")

  timeout_sec = int(job_spec.get("timeoutSec") or os.environ.get("COMFYUI_RUNTIME_TIMEOUT_SEC", "900"))
  history_entry = poll_comfyui_history(prompt_id, timeout_sec=timeout_sec)
  with _LOCK:
    if profile_name:
      _PROFILES[profile_name] = {
        "profileName": profile_name,
        "runtimeName": runtime_name,
        "loaded": True
      }
  return {
    "promptId": prompt_id,
    "kind": kind,
    "history": history_entry
  }


def execute_comfyui_job(job: Dict[str, Any], runtime_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
  """Run one ComfyUI job, recovering once from a stale CUDA context.

  A provider-level CUDA context can remain defective after a failed model load
  even when the GPU has plenty of free memory.  The housekeeper owns the
  ComfyUI container, so an idle provider may be restarted and the same
  checkpointed job retried exactly once.  Other failures are surfaced without
  restarting anything.
  """
  try:
    return execute_comfyui_job_once(job, runtime_registry)
  except Exception as first_error:
    if not is_comfyui_cuda_context_error(first_error):
      raise
    runtime_name = normalize_text(job.get("runtimeName")).lower() or "comfyui"
    runtime_entry = runtime_registry.get(runtime_name) or {}
    activity = observe_runtime_activity(runtime_name, runtime_entry)
    if activity.get("state") not in {"idle", "cooldown"}:
      raise RuntimeError(
        f"ComfyUI CUDA recovery refused while provider is {activity.get('state') or 'not idle'}: {first_error}"
      ) from first_error
    restarted = runtime_action(runtime_registry, runtime_name, "restartAction")
    if not restarted.get("success"):
      raise RuntimeError(
        f"ComfyUI CUDA recovery restart failed: {restarted.get('message') or first_error}"
      ) from first_error
    try:
      return execute_comfyui_job_once(job, runtime_registry)
    except Exception as retry_error:
      raise RuntimeError(f"ComfyUI CUDA recovery retry failed: {retry_error}") from retry_error


def execute_job(
  job: Dict[str, Any],
  runtime_registry: Dict[str, Dict[str, Any]],
  on_capacity_wait=None,
  on_capacity_ready=None,
  cancel_event=None,
  pause_event=None
) -> Dict[str, Any]:
  def check_runtime_pause() -> None:
    if pause_event is not None and pause_event.is_set():
      raise RuntimePausedError("runtime dispatch paused for maintenance")

  def _mark_inferring() -> None:
    remote_job_id = normalize_text(job.get("remoteJobId"))
    if remote_job_id:
      set_job_phase(remote_job_id, "inferring")

  check_runtime_pause()
  if cancel_event is not None and cancel_event.is_set():
    raise CancelledJobError("job cancelled before execution")
  runtime_name = normalize_text(job.get("runtimeName")).lower()
  job_spec = job.get("jobSpec") if isinstance(job.get("jobSpec"), dict) else {}
  if runtime_name == "commandcode":
    # Start the execution clock (and mark the job running) like every
    # other runtime: without it the call-observation recorder in
    # execute_registered_job's finally block never runs for external
    # offloads, so their tokens never reach tokenUsage24h.
    if callable(on_capacity_ready):
      on_capacity_ready()
    _mark_inferring()
    return execute_commandcode_job(job, runtime_registry, cancel_event=cancel_event)
  if runtime_name == "codex-overflow":
    if callable(on_capacity_ready):
      on_capacity_ready()
    _mark_inferring()
    return execute_codex_overflow_job(job, runtime_registry, cancel_event=cancel_event)
  if runtime_name == "ollama" and normalize_text(job_spec.get("kind")).lower() == "ollama-ensure-model":
    if callable(on_capacity_ready):
      on_capacity_ready()
    _mark_inferring()
    return execute_ollama_ensure_model(job, runtime_registry)
  strata_status_cache = getattr(_JOB_CONTEXT, "strata_status_cache", None)
  while True:
    check_runtime_pause()
    if cancel_event is not None and cancel_event.is_set():
      raise CancelledJobError("job cancelled while waiting for GPU capacity")
    if isinstance(strata_status_cache, dict):
      strata_status_cache.clear()
    try:
      ensure_capacity_for_job(job, runtime_registry)
      break
    except RuntimeError as err:
      if not capacity_waitable_error(err):
        raise
      if callable(on_capacity_wait):
        on_capacity_wait(err)
      else:
        with _LOCK:
          current = _JOBS.get(normalize_text(job.get("remoteJobId")))
          if current:
            current["message"] = "waiting for GPU capacity"
        wait_seconds = min(capacity_poll_seconds(), max(0.1, capacity_wait_seconds(job)))
        if cancel_event is not None:
          if cancel_event.wait(wait_seconds):
            raise CancelledJobError("job cancelled while waiting for GPU capacity")
        else:
          time.sleep(wait_seconds)
  check_runtime_pause()
  if callable(on_capacity_ready):
    on_capacity_ready()
  _mark_inferring()
  if runtime_name == "ollama":
    return execute_ollama_job(job, runtime_registry, cancel_event=cancel_event)
  if runtime_name == "strata":
    return execute_strata_job(job, runtime_registry)
  if runtime_name == "llama.cpp":
    return execute_llama_cpp_job(job, runtime_registry)
  if runtime_name == "glimmer":
    return execute_glimmer_job(job, runtime_registry)
  if runtime_name == "qwen4_fast":
    return execute_qwen4_fast_job(job, runtime_registry)
  if runtime_name == "comfyui":
    return execute_comfyui_job(job, runtime_registry)
  if runtime_name == "katago":
    return execute_katago_job(job, runtime_registry)
  if runtime_name == "huggingface":
    return execute_huggingface_job(job, runtime_registry)
  if runtime_name == "vliw":
    kind = normalize_text(job_spec.get("kind")).lower()
    if kind == "pyac-pack-execute":
      ensure_runtime_ready(runtime_registry, "vliw")
      return execute_vliw_pack_gpu(job)
    raise RuntimeError("unsupported vliw job kind")

  sleep_ms = 200
  if isinstance(job.get("jobSpec"), dict):
    requested = job["jobSpec"].get("sleepMs")
    try:
      sleep_ms = int(requested)
    except Exception:
      sleep_ms = 200
  sleep_ms = max(10, min(30000, sleep_ms))
  time.sleep(sleep_ms / 1000.0)
  return {"message": "completed"}


def load_runtime_registry() -> Dict[str, Dict[str, Any]]:
  raw = normalize_text(os.environ.get("GPU_HOUSEKEEPER_RUNTIME_REGISTRY"))
  entries: List[Dict[str, Any]] = []
  if raw:
    try:
      parsed = json.loads(raw)
      if isinstance(parsed, list):
        entries = [item for item in parsed if isinstance(item, dict)]
    except Exception:
      entries = []

  registry: Dict[str, Dict[str, Any]] = {}
  if entries:
    # The JSON registry is additive: configured entries layer over the default
    # fleet runtimes (ollama, comfyui, katago, huggingface, vliw) so a single
    # extra runtime such as glimmer never silently drops the defaults.
    registry = {key: dict(value) for key, value in DEFAULT_RUNTIME_REGISTRY.items()}
    for item in entries:
      runtime_name = normalize_text(item.get("runtimeName")).lower()
      container_name = normalize_text(item.get("containerName"))
      discharge_kind = normalize_text(item.get("dischargeKind")).lower()
      runtime_mode = normalize_text(item.get("runtimeMode")).lower()
      runtime_url = normalize_text(item.get("runtimeUrl"))
      if runtime_name == "llama.cpp":
        runtime_url = runtime_url or normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL"))
      action_driver = normalize_text(item.get("actionDriver")).lower()
      housekeeper_vliw = runtime_name == "vliw" and runtime_mode == "housekeeper-vliw"
      rust_vliw_http = runtime_name == "vliw" and runtime_mode == "rust-vliw-http"
      external_strata = runtime_name == "strata" and discharge_kind == "strata"
      external_llama_cpp = runtime_name == "llama.cpp" and runtime_mode == "llama.cpp-openai" and bool(runtime_url)
      native_ollama = runtime_name == "ollama" and runtime_mode == "native-ollama"
      native_comfyui = runtime_name == "comfyui" and runtime_mode == "native-comfyui" and bool(runtime_url)
      kubernetes_ollama = (
        runtime_name == "ollama"
        and runtime_mode == "kubernetes-ollama"
        and action_driver == "kubernetes"
      )
      if not runtime_name or (not container_name and not external_strata and not external_llama_cpp and not native_ollama and not native_comfyui and not kubernetes_ollama and not housekeeper_vliw and not rust_vliw_http):
        continue
      try:
        default_context_length = max(0, min(1_000_000, int(item.get("defaultContextLength") or 0)))
      except (TypeError, ValueError):
        default_context_length = 0
      try:
        minimum_vram_required_mb = max(0, int(item.get("minimumVramRequiredMb") or 0))
      except (TypeError, ValueError):
        minimum_vram_required_mb = 0
      try:
        runtime_action_timeout_sec = max(1, int(item.get("runtimeActionTimeoutSec") or 1800))
      except (TypeError, ValueError):
        runtime_action_timeout_sec = 1800
      try:
        kubernetes_ready_timeout_sec = max(1, int(item.get("kubernetesReadyTimeoutSec") or 180))
      except (TypeError, ValueError):
        kubernetes_ready_timeout_sec = 180
      try:
        runtime_ready_timeout_sec = max(1, int(item.get("runtimeReadyTimeoutSec") or 90))
      except (TypeError, ValueError):
        runtime_ready_timeout_sec = 90
      llm_capabilities = normalize_llm_capabilities(item.get("llmCapabilities"))
      registry[runtime_name] = {
        "runtimeName": runtime_name,
        "containerName": container_name,
        "runtimeMode": runtime_mode,
        "actionDriver": action_driver,
        "launchdDomain": normalize_text(item.get("launchdDomain")).lower(),
        "launchdLabel": normalize_text(item.get("launchdLabel")),
        "launchdPlist": normalize_text(item.get("launchdPlist")),
        "runtimeCommand": normalize_text(item.get("runtimeCommand")),
        "runtimeLogPath": normalize_text(item.get("runtimeLogPath")),
        "workingDirectory": normalize_text(item.get("workingDirectory")),
        "runtimeEnvironment": item.get("runtimeEnvironment") if isinstance(item.get("runtimeEnvironment"), dict) else {},
        "defaultContextLength": default_context_length,
        "minimumVramRequiredMb": minimum_vram_required_mb,
        "runtimeActionTimeoutSec": runtime_action_timeout_sec,
        "runtimeReadyTimeoutSec": runtime_ready_timeout_sec,
        "runtimeUrl": runtime_url,
        "openaiModelId": normalize_text(item.get("openaiModelId")),
        "modelLabel": normalize_text(item.get("modelLabel")),
        "llmCapabilities": sorted(llm_capabilities) if llm_capabilities is not None else None,
        "kubernetesApiUrl": normalize_text(item.get("kubernetesApiUrl")),
        "kubernetesTokenFile": normalize_text(item.get("kubernetesTokenFile")),
        "kubernetesCaFile": normalize_text(item.get("kubernetesCaFile")),
        "kubernetesNamespace": normalize_text(item.get("kubernetesNamespace")),
        "kubernetesDeployment": normalize_text(item.get("kubernetesDeployment")),
        "kubernetesNodeName": normalize_text(item.get("kubernetesNodeName")),
        "kubernetesReadyTimeoutSec": kubernetes_ready_timeout_sec,
        "exclusiveHostGpu": parse_bool_value(item.get("exclusiveHostGpu", False), False),
        "contextConfigPath": normalize_text(item.get("contextConfigPath")),
        "contextSystemdUnit": normalize_text(item.get("contextSystemdUnit")),
        "contextAgentSocket": normalize_text(item.get("contextAgentSocket")),
        "deviceId": normalize_text(item.get("deviceId")),
        "gpuExpected": parse_bool_value(item.get("gpuExpected", True), True),
        "beginAction": item.get("beginAction") if isinstance(item.get("beginAction"), list) else (["start", container_name] if container_name else []),
        "stopAction": item.get("stopAction") if isinstance(item.get("stopAction"), list) else (["stop", container_name] if container_name else []),
        "restartAction": item.get("restartAction") if isinstance(item.get("restartAction"), list) else (["restart", container_name] if container_name else []),
        "activityProbe": normalize_text(item.get("activityProbe")) or "unknown",
        "dischargeKind": discharge_kind,
        "concurrencySafe": parse_bool_value(item.get("concurrencySafe", False), False),
        "keepWarm": parse_bool_value(item.get("keepWarm", False), False),
        "allowCapacityPreemption": parse_bool_value(item.get("allowCapacityPreemption", False), False),
        "modelStorePath": normalize_text(item.get("modelStorePath")) or DEFAULT_OLLAMA_MODEL_STORE_PATH
      }
      if runtime_name == "strata":
        registry[runtime_name]["modelAliases"] = normalize_model_aliases(item.get("modelAliases"))

  if not registry:
    registry = {key: dict(value) for key, value in DEFAULT_RUNTIME_REGISTRY.items()}
  vliw = {**DEFAULT_RUNTIME_REGISTRY["vliw"], **(registry.get("vliw") or {})}
  vliw["runtimeMode"] = "rust-vliw-http"
  vliw["containerName"] = normalize_text(vliw.get("containerName")) or DEFAULT_RUNTIME_REGISTRY["vliw"]["containerName"]
  vliw["runtimeUrl"] = (
    normalize_text(os.environ.get("GPU_HOUSEKEEPER_VLIW_RUNTIME_URL"))
    or normalize_text(vliw.get("runtimeUrl"))
    or DEFAULT_RUNTIME_REGISTRY["vliw"]["runtimeUrl"]
  )
  for action_key in ("beginAction", "stopAction", "restartAction"):
    if not isinstance(vliw.get(action_key), list) or not vliw[action_key]:
      vliw[action_key] = list(DEFAULT_RUNTIME_REGISTRY["vliw"][action_key])
  vliw["activityProbe"] = "housekeeper-vliw"
  vliw["dischargeKind"] = "vliw"
  vliw["concurrencySafe"] = False
  registry["vliw"] = vliw
  if normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_RUNTIME_URL")):
    registry.setdefault("strata", {
      "runtimeName": "strata",
      "containerName": "",
      "gpuExpected": True,
      "beginAction": [],
      "stopAction": [],
      "restartAction": [],
      "activityProbe": "strata-status",
      "dischargeKind": "strata",
      "concurrencySafe": False
    })
  if "strata" in registry:
    strata = registry["strata"]
    configured_aliases = normalize_model_aliases(strata.get("modelAliases"))
    environment_aliases = normalize_model_aliases(os.environ.get("GPU_HOUSEKEEPER_STRATA_MODEL_ALIASES", "{}"))
    strata["modelAliases"] = {**configured_aliases, **environment_aliases}
    strata["keepWarm"] = parse_bool_value(
      os.environ.get("GPU_HOUSEKEEPER_STRATA_KEEP_WARM", strata.get("keepWarm", False)),
      False
    )
    strata["contextConfigPath"] = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_CONTEXT_CONFIG_PATH"))
    strata["contextSystemdUnit"] = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_CONTEXT_SYSTEMD_UNIT"))
    strata["contextAgentSocket"] = normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_CONTEXT_AGENT_SOCKET"))
    try:
      strata["defaultContextLength"] = int(os.environ.get("GPU_HOUSEKEEPER_STRATA_DEFAULT_CONTEXT_LENGTH", "32768"))
    except (TypeError, ValueError):
      strata["defaultContextLength"] = 32768
    try:
      strata["minimumVramRequiredMb"] = max(0, int(
        os.environ.get("GPU_HOUSEKEEPER_STRATA_VRAM_REQUIRED_MB")
        or strata.get("minimumVramRequiredMb")
        or 0
      ))
    except (TypeError, ValueError):
      strata["minimumVramRequiredMb"] = 0
    strata["deviceId"] = (
      normalize_text(os.environ.get("GPU_HOUSEKEEPER_STRATA_DEVICE_ID"))
      or normalize_text(strata.get("deviceId"))
      or ("apple0" if accelerator_memory_backend() == "apple-unified" else "gpu0")
    )
  if normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL")):
    llama_command = normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_COMMAND"))
    llama_args = []
    try:
      parsed_args = json.loads(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_ARGS", "[]"))
      if isinstance(parsed_args, list):
        llama_args = [str(value) for value in parsed_args]
    except (TypeError, json.JSONDecodeError):
      llama_args = []
    registry.setdefault("llama.cpp", {
      "runtimeName": "llama.cpp",
      "runtimeMode": "llama.cpp-openai",
      "runtimeUrl": normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL")),
      "containerName": normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_CONTAINER")),
      "actionDriver": "native-process" if llama_command else "",
      "runtimeCommand": llama_command,
      "beginAction": llama_args,
      "gpuExpected": True,
      "stopAction": [],
      "restartAction": [],
      "activityProbe": "llama.cpp-housekeeper",
      "dischargeKind": "",
      "concurrencySafe": False
    })
  if "llama.cpp" in registry:
    llama_cpp = registry["llama.cpp"]
    llama_cpp["runtimeMode"] = "llama.cpp-openai"
    llama_cpp["runtimeUrl"] = (
      normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_URL"))
      or normalize_text(llama_cpp.get("runtimeUrl"))
    )
    llama_cpp["openaiModelId"] = (
      normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_MODEL_ID"))
      or normalize_text(llama_cpp.get("openaiModelId"))
      or DEFAULT_LLAMACPP_MODEL_ID
    )
    llama_cpp["keepWarm"] = parse_bool_value(
      os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_KEEP_WARM", llama_cpp.get("keepWarm", False)),
      False
    )
    if not max(0, int(llama_cpp.get("defaultContextLength") or 0)):
      # JSON registry entries carry defaultContextLength explicitly; the
      # env-configured llama.cpp path needs the same admission ceiling or the
      # runtime advertises an unknown (0) context and cannot be judged for
      # large prompts.
      for context_env in (
        "GPU_HOUSEKEEPER_LLAMACPP_CONTEXT_LENGTH",
        "GPU_HOUSEKEEPER_LLAMACPP_DEFAULT_CONTEXT_LENGTH",
      ):
        raw_context = normalize_text(os.environ.get(context_env))
        if not raw_context:
          continue
        try:
          configured_context = max(0, min(1_000_000, int(raw_context)))
        except (TypeError, ValueError):
          continue
        if configured_context > 0:
          llama_cpp["defaultContextLength"] = configured_context
          break
    llama_cpp["activityProbe"] = "llama.cpp-housekeeper"
    try:
      configured_floor = os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_VRAM_REQUIRED_MB")
      llama_cpp["minimumVramRequiredMb"] = max(0, int(configured_floor or llama_cpp.get("minimumVramRequiredMb") or 0))
    except (TypeError, ValueError):
      llama_cpp["minimumVramRequiredMb"] = 0
    try:
      llama_cpp["runtimeReadyTimeoutSec"] = min(60, max(1, int(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_READY_TIMEOUT_SEC") or llama_cpp.get("runtimeReadyTimeoutSec") or 60)))
    except (TypeError, ValueError):
      llama_cpp["runtimeReadyTimeoutSec"] = 60
    llama_cpp["deviceId"] = (
      normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_DEVICE_ID"))
      or normalize_text(llama_cpp.get("deviceId"))
      or ("apple0" if accelerator_memory_backend() == "apple-unified" else "gpu0")
    )
    llama_cpp["containerName"] = (
      normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_CONTAINER"))
      or normalize_text(llama_cpp.get("containerName"))
    )
    llama_command = normalize_text(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_COMMAND"))
    if llama_command:
      llama_cpp["actionDriver"] = "native-process"
      llama_cpp["runtimeCommand"] = llama_command
      try:
        parsed_args = json.loads(os.environ.get("GPU_HOUSEKEEPER_LLAMACPP_ARGS", "[]"))
        if isinstance(parsed_args, list):
          llama_cpp["beginAction"] = [str(value) for value in parsed_args]
      except (TypeError, json.JSONDecodeError):
        llama_cpp["beginAction"] = []
    container_name = normalize_text(llama_cpp.get("containerName"))
    if container_name and normalize_text(llama_cpp.get("actionDriver")).lower() != "native-process":
      if not isinstance(llama_cpp.get("beginAction"), list) or not llama_cpp["beginAction"]:
        llama_cpp["beginAction"] = ["start", container_name]
      if not isinstance(llama_cpp.get("stopAction"), list) or not llama_cpp["stopAction"]:
        llama_cpp["stopAction"] = ["stop", container_name]
      if not isinstance(llama_cpp.get("restartAction"), list) or not llama_cpp["restartAction"]:
        llama_cpp["restartAction"] = ["restart", container_name]
    if normalize_text(llama_cpp.get("dischargeKind")).lower() != "llama.cpp":
      if normalize_text(llama_cpp.get("containerName")) or normalize_text(llama_cpp.get("actionDriver")).lower() == "native-process":
        llama_cpp["dischargeKind"] = "llama.cpp"

  qwen_url = normalize_text(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_RUNTIME_URL"))
  qwen_container = normalize_text(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_CONTAINER"))
  if qwen_url or qwen_container:
    registry.setdefault("qwen4_fast", {
      "runtimeName": "qwen4_fast",
      "runtimeMode": "qwen4-fast-openai",
      "runtimeUrl": qwen_url,
      "containerName": qwen_container,
      "gpuExpected": True,
      "beginAction": [],
      "stopAction": [],
      "restartAction": [],
      "activityProbe": "qwen4-fast-housekeeper",
      "dischargeKind": "qwen4_fast",
      "concurrencySafe": False,
      "keepWarm": False
    })
  if "qwen4_fast" in registry:
    qwen = registry["qwen4_fast"]
    qwen["runtimeMode"] = "qwen4-fast-openai"
    qwen["runtimeUrl"] = qwen_url or normalize_text(qwen.get("runtimeUrl"))
    qwen["containerName"] = qwen_container or normalize_text(qwen.get("containerName"))
    qwen["deviceId"] = normalize_text(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_DEVICE_ID")) or normalize_text(qwen.get("deviceId")) or "gpu0"
    try:
      qwen["defaultContextLength"] = max(0, min(1_048_576, int(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_CONTEXT_LENGTH") or qwen.get("defaultContextLength") or 0)))
    except (TypeError, ValueError):
      qwen["defaultContextLength"] = 0
    try:
      qwen["minimumVramRequiredMb"] = max(0, int(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_VRAM_REQUIRED_MB") or qwen.get("minimumVramRequiredMb") or 0))
    except (TypeError, ValueError):
      qwen["minimumVramRequiredMb"] = 0
    try:
      qwen["runtimeReadyTimeoutSec"] = min(60, max(1, int(os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_READY_TIMEOUT_SEC") or qwen.get("runtimeReadyTimeoutSec") or 60)))
    except (TypeError, ValueError):
      qwen["runtimeReadyTimeoutSec"] = 60
    try:
      qwen["runtimeActionTimeoutSec"] = max(1, int(qwen.get("runtimeActionTimeoutSec") or 1800))
    except (TypeError, ValueError):
      qwen["runtimeActionTimeoutSec"] = 1800
    qwen["activityProbe"] = "qwen4-fast-housekeeper"
    qwen["dischargeKind"] = "qwen4_fast" if qwen["containerName"] else ""
    qwen["gpuExpected"] = True
    qwen["concurrencySafe"] = False
    qwen["keepWarm"] = parse_bool_value(
      os.environ.get("GPU_HOUSEKEEPER_QWEN4_FAST_KEEP_WARM", qwen.get("keepWarm", False)),
      False
    )
    if qwen["containerName"]:
      for action_key, action in (("beginAction", "start"), ("stopAction", "stop"), ("restartAction", "restart")):
        if not isinstance(qwen.get(action_key), list) or not qwen[action_key]:
          qwen[action_key] = [action, qwen["containerName"]]
  return registry


def runtime_pause_event(runtime_name: str) -> threading.Event:
  name = normalize_text(runtime_name).lower()
  with _LOCK:
    return _RUNTIME_PAUSE_EVENTS.setdefault(name, threading.Event())


def runtime_lifecycle_lock(runtime_name: str) -> threading.Lock:
  name = normalize_text(runtime_name).lower()
  with _LOCK:
    return _RUNTIME_LIFECYCLE_LOCKS.setdefault(name, threading.Lock())


def hold_job_for_runtime_maintenance(remote_job_id: str) -> None:
  with _LOCK:
    job = _JOBS.get(remote_job_id)
    if not job or normalize_text(job.get("status")).lower() in {"success", "fail", "cancelled"}:
      return
    job.update({
      "status": "queued",
      "message": "held for VLIW runtime maintenance",
      "startedAt": "",
      "startedEpoch": None,
      "finishedAt": "",
      "result": None,
      "error": None
    })
    try:
      persist_durable_job(job)
    except Exception as err:
      job["message"] = f"maintenance hold checkpoint failed; job will resume after restart: {normalize_text(err)}"
      print(f"[gpu-housekeeper] could not checkpoint VLIW maintenance hold for {remote_job_id}: {normalize_text(err)}", flush=True)
    device_id = execution_device_id(job)
    running = _RUNNING_JOB_IDS.get(device_id, set())
    running.discard(remote_job_id)
    if not running:
      _RUNNING_JOB_IDS.pop(device_id, None)
    state._RUNNING_JOB_ID = first_running_job_id()


def pause_runtime_dispatch(runtime_name: str, timeout_seconds: float = 1800) -> Dict[str, Any]:
  name = normalize_text(runtime_name).lower()
  event = runtime_pause_event(name)
  with _LOCK:
    _RUNTIME_PAUSED.add(name)
    event.set()
  deadline = time.monotonic() + max(0.1, float(timeout_seconds))
  while True:
    with _LOCK:
      active = sorted(
        remote_job_id for remote_job_id in _STARTED_JOB_IDS
        if normalize_text((_JOBS.get(remote_job_id) or {}).get("runtimeName")).lower() == name
      )
    if not active:
      return {"success": True, "runtimeName": name, "drained": True, "activeJobs": []}
    if time.monotonic() >= deadline:
      return {
        "success": False,
        "runtimeName": name,
        "drained": False,
        "activeJobs": active,
        "message": f"timed out draining {name} runtime jobs"
      }
    time.sleep(0.05)


def resume_runtime_dispatch(runtime_name: str, runtime_registry: Dict[str, Dict[str, Any]]) -> List[str]:
  name = normalize_text(runtime_name).lower()
  event = runtime_pause_event(name)
  with _LOCK:
    _RUNTIME_PAUSED.discard(name)
    event.clear()
    queued = sorted(
      [
        (normalize_text(remote_job_id), normalize_text(job.get("submittedAt")))
        for remote_job_id, job in _JOBS.items()
        if normalize_text(job.get("runtimeName")).lower() == name
        and normalize_text(job.get("status")).lower() == "queued"
        and not bool(job.get("forwarded", False))
      ],
      key=lambda item: (item[1], item[0])
    )
  resumed = []
  for remote_job_id, _submitted_at in queued:
    if start_registered_job(remote_job_id, runtime_registry):
      resumed.append(remote_job_id)
  return resumed


def summary_capacity(registry, host):
  # Summary children are pool-routed, so placement (including idle hosts)
  # is the pool router's job. This only bounds fragment sizing: the largest
  # context among running glimmer/llama.cpp runtimes, local or peer.
  capacities = []

  def consider(runtime, model, capacity):
    if runtime in {"glimmer", "llama.cpp"} and model and str(capacity).isdigit() and int(capacity) >= 16384:
      capacities.append(int(capacity))

  local = {name: entry for name, entry in registry.items() if name in {"llama.cpp", "glimmer"}}
  for entry in list_runtime_statuses(local):
    if entry.get("status") == "running":
      consider(entry.get("runtimeName"), entry.get("openaiModelId") or entry.get("model"), entry.get("contextLength"))
  for peer, urls in configured_peers().items():
    if peer_is_quarantined(peer):
      continue
    for url in urls.split("|"):
      try:
        snapshot = peer_request_json(url, "/snapshot", timeout_ms=peer_timeout_ms())
      except Exception:
        continue
      learn_peers_from_snapshot(peer, snapshot)
      for entry in snapshot.get("runtimes", []):
        if entry.get("status") == "running":
          consider(entry.get("runtimeName"), entry.get("openaiModelId") or entry.get("model"), entry.get("contextLength"))
      break
  if not capacities:
    raise RuntimeError("No running local summary model with a known context window")
  return max(capacities)


def compact_job(job, registry, cancel):
  host = job["executionHostId"]
  capacity = summary_capacity(registry, host)
  deadline = time.monotonic() + 1800

  def summarize(body):
    if cancel.is_set():
      raise CancelledJobError("cancelled during compaction")
    # Summary children run through the llm pool, not pinned to one host's
    # concrete runtime: pool placement (and latency-guideline rehome) can
    # put them on any idle large-context runtime anywhere. The requirement
    # is the payload's own estimated size, so a chosen runtime always fits
    # the fragment; summary_capacity only bounds fragment sizing.
    request = {
      "handleId": f"summary-{uuid.uuid4().hex}", "runtimeName": "llm", "profileName": "llm",
      "priority": job_priority(job),
      "jobSpec": {
        "kind": "llm-chat",
        "localSummary": True,
        "poolRequirements": {
          "capabilities": ["text"],
          "contextLength": estimated_prompt_tokens({"jobSpec": {"payload": body}}),
        },
        "payload": dict(body, model="llm"),
      },
    }
    accepted = submit_job(request, registry, host)
    if not accepted.get("accepted"):
      raise RuntimeError(accepted.get("error") or "Local summary rejected")
    child = accepted["remoteJobId"]
    if not accepted.get("forwarded"):
      start_registered_job(child, registry)
    while not cancel.is_set() and time.monotonic() < deadline:
      status = wait_job_status(child, timeout_ms=1000)
      if not status or status["status"] in {"fail", "cancelled"}:
        raise RuntimeError((status or {}).get("message") or "Local summary unavailable")
      if status["status"] == "success":
        choice = status["result"]["choices"][0]
        if choice.get("finish_reason") != "stop":
          raise compaction.IncompleteCheckpointError(choice.get("finish_reason"))
        return choice["message"]["content"]
    cancel_job({"remoteJobId": child})
    if cancel.is_set():
      raise CancelledJobError("cancelled during compaction")
    raise RuntimeError("Local compaction timed out")

  spec = job["jobSpec"]
  body = spec["payload"]
  messages = compaction.compact(body["messages"], capacity, summarize)
  compacted = dict(job, jobSpec=dict(spec, payload=dict(body, messages=messages)))
  placement = local_route_state(compacted, registry, host)
  if not placement.get("available"):
    raise RuntimeError(placement.get("reason") or "Compacted conversation does not fit")
  return compacted


def execute_registered_job(remote_job_id: str, runtime_registry: Dict[str, Dict[str, Any]]) -> None:
  execution_host_id = ""
  call_identity: Dict[str, str] = {}
  execution_started: Optional[float] = None
  gate_held = False
  last_capacity_reaper_check = None
  outcome = "fail"
  call_result: Any = None
  with _LOCK:
    initial = _JOBS.get(remote_job_id)
    if not initial or normalize_text(initial.get("status")).lower() not in {"queued", "running"}:
      return
    cancel_event = _JOB_CANCEL_EVENTS.setdefault(remote_job_id, threading.Event())
    rehome_event = _JOB_REHOME_EVENTS.setdefault(remote_job_id, threading.Event())
  execution_job = initial
  local_host_id = normalize_text(state.HOST_ID).lower()
  if (
    is_logical_llm_pool_job(initial)
    and normalize_text(initial.get("runtimeName")).lower() == "llm"
    and not bool(initial.get("forwarded", False))
  ):
    selected = select_recovery_pool_execution(initial, runtime_registry, local_host_id)
    if not selected:
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if current:
          message = "no executable llm-pool route remained for recovery"
          current.update(status="fail", message=message, error={"message": message},
                         finishedAt=utc_now_iso(), finishedEpoch=time.time())
          try:
            persist_durable_job(current)
          except Exception:
            pass
      return
    selected_host = normalize_text(selected.get("hostId")).lower()
    if selected_host and selected_host != local_host_id:
      route = {
        "selected": selected,
        "candidates": [selected],
        "forwarded": True,
        "selectionPolicy": "failure-failover",
        "reason": "recovering logical llm job on an idle pool peer",
      }
      try:
        forwarded = forward_job_to_peer({"routing": initial.get("routing") or {}}, initial, route)
      except Exception as err:
        forwarded = {"accepted": False, "error": normalize_text(err)}
      if forwarded.get("accepted"):
        with _LOCK:
          current = _JOBS.get(remote_job_id)
          if current:
            current["message"] = f"recovering on peer {selected_host}"
            try:
              persist_durable_job(current)
            except Exception:
              pass
        return
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if current:
          message = normalize_text(forwarded.get("error")) or "peer rejected recovered llm job"
          current.update(status="fail", message=message, error={"message": message},
                         finishedAt=utc_now_iso(), finishedEpoch=time.time())
          try:
            persist_durable_job(current)
          except Exception:
            pass
      return
    try:
      execution_job = llm_pool_job_for_runtime(
        initial,
        normalize_text(selected.get("runtimeName")),
        normalize_text(selected.get("resolvedModel") or selected.get("modelName")),
      )
      selected_device = normalize_text(selected.get("deviceId"))
      if selected_device:
        execution_job["deviceId"] = selected_device
      execution_job["failureRecovery"] = initial.get("failureRecovery")
    except Exception as err:
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if current:
          message = normalize_text(err) or "could not materialize recovered llm route"
          current.update(status="fail", message=message, error={"message": message},
                         finishedAt=utc_now_iso(), finishedEpoch=time.time())
          try:
            persist_durable_job(current)
          except Exception:
            pass
      return
  with _LOCK:
    runtime_name = normalize_text(execution_job.get("runtimeName")).lower()
    if runtime_name == "commandcode":
      # External HTTP capacity: no GPU gate, unlimited concurrency.
      device_id = "commandcode"
      vram_required_mb = 0
      shared = True
    elif runtime_name == "codex-overflow":
      # Codex external overflow: no GPU gate, unlimited concurrency.
      device_id = "codex-overflow"
      vram_required_mb = 0
      shared = True
    else:
      device_id = execution_device_id(execution_job)
    pause_event = _RUNTIME_PAUSE_EVENTS.setdefault(runtime_name, threading.Event())
    if runtime_name not in {"commandcode", "codex-overflow"}:
      vram_required_mb = declared_vram_mb(execution_job)
      shared = bool(
        (runtime_registry.get(runtime_name) or {}).get("concurrencySafe", False)
        and vram_required_mb > 0
      )
  gate = execution_gate_for(device_id)
  try:
    wait_for_dispatch_resume(cancel_event)
    # Child jobs need the same GPU gate. Never hold it while waiting on them.
    compacted = None
    if initial.get("compactHistory"):
      try:
        compacted = compact_job(initial, runtime_registry, cancel_event)
      except CancelledJobError:
        raise
      except Exception as err:
        if cancel_event.is_set():
          raise CancelledJobError("cancelled during compaction") from err
        with _LOCK:
          message = f"Local compaction failed: {err}"
          initial.update(status="fail", message=message, error={"message": message},
                         finishedAt=utc_now_iso(), finishedEpoch=time.time())
          persist_durable_job(initial)
        return
    if latency_guideline_preflight_rehome(remote_job_id, initial):
      return
    if try_external_overflow_job(remote_job_id, runtime_registry):
      # The external-overflow sweep flagged this job; it now runs as a
      # codex-overflow job re-dispatched through the non-GPU gate path.
      return
    while True:
      try:
        gate.acquire(
          shared,
          vram_required_mb,
          can_share=(
            (lambda reserved: True if vram_required_mb <= 0
             else shared_vram_can_admit(device_id, vram_required_mb, reserved))
            if shared else None
          ),
          cancel_event=cancel_event,
          pause_event=pause_event,
          rehome_event=rehome_event,
          waiter_id=remote_job_id,
          priority=job_priority(initial),
          submitted_at=normalize_text(initial.get("submittedAt"))
        )
        break
      except RehomeRequestedError:
        # The latency guideline picked a peer for this job. Hand it over; if
        # the handoff is not possible, clear the request and keep waiting
        # locally. An external-overflow flag (set by the sweep) takes
        # priority over the peer rehome.
        with _LOCK:
          tracked = _JOBS.get(remote_job_id)
          overflow_pending = bool(tracked and tracked.get("externalOverflow"))
        if overflow_pending:
          if try_external_overflow_job(remote_job_id, runtime_registry):
            return
          rehome_event.clear()
          continue
        if try_rehome_job(remote_job_id, initial):
          return
        rehome_event.clear()
    gate_held = True
  except RuntimePausedError:
    hold_job_for_runtime_maintenance(remote_job_id)
    return
  except CancelledJobError:
    with _LOCK:
      current = _JOBS.get(remote_job_id)

      if current and normalize_text(current.get("status")).lower() not in {"success", "fail", "cancelled"}:
        current["status"] = "cancelled"
        current["message"] = "cancelled before execution"
        current["finishedAt"] = utc_now_iso()
        current["result"] = None

        current["error"] = None
        try:
          persist_durable_job(current)
        except Exception as persist_error:
          print(f"[gpu-housekeeper] could not persist cancelled job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
    return

  _JOB_CONTEXT.cancel_event = cancel_event
  _JOB_CONTEXT.strata_status_cache = {}
  def _on_chunk(chunk):
    set_job_phase(remote_job_id, "streaming")
    publish_job_chunk(remote_job_id, chunk)

  _JOB_CONTEXT.on_chunk = _on_chunk

  try:
    while True:
      if pause_event.is_set():
        raise RuntimePausedError("runtime dispatch paused for maintenance")
      with _LOCK:
        job = _JOBS.get(remote_job_id)
        if not job:
          return
        if state._DISPATCH_PAUSED:
          pause_before_start = True
        else:
          pause_before_start = False
          if cancel_event.is_set() or normalize_text(job.get("status")).lower() not in {"queued", "running"}:
            job["status"] = "cancelled"
            job["message"] = "cancelled before execution"
            job["finishedAt"] = utc_now_iso()
            job["result"] = None
            job["error"] = None
            try:
              persist_durable_job(job)
            except Exception as persist_error:
              print(f"[gpu-housekeeper] could not persist cancelled job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
            return
          job["status"] = "running"
          job["message"] = "running"
          job["startedAt"] = utc_now_iso()
          job["startedEpoch"] = None
          try:
            persist_durable_job(job)
          except Exception as err:
            job["status"] = "queued"
            job["message"] = f"durable queue checkpoint failed; job remains queued: {normalize_text(err)}"
            job["startedAt"] = ""
            print(f"[gpu-housekeeper] refusing to run uncheckpointed job {remote_job_id}: {normalize_text(err)}", flush=True)
            return
          _RUNNING_JOB_IDS.setdefault(device_id, set()).add(remote_job_id)
          state._RUNNING_JOB_ID = remote_job_id
          runtime_name = normalize_text(execution_job.get("runtimeName"))
          call_identity = job_call_identity(execution_job)
          execution_host_id = normalize_text(job.get("executionHostId"))
      if not pause_before_start:
        break
      if gate_held:
        gate.release(shared, vram_required_mb)
        gate_held = False
      try:
        wait_for_dispatch_resume(cancel_event)
      except CancelledJobError:
        with _LOCK:
          current = _JOBS.get(remote_job_id)
          if current and normalize_text(current.get("status")).lower() not in {"success", "fail", "cancelled"}:
            current["status"] = "cancelled"
            current["message"] = "cancelled before execution"
            current["finishedAt"] = utc_now_iso()
            current["result"] = None
            current["error"] = None
            try:
              persist_durable_job(current)
            except Exception as persist_error:
              print(f"[gpu-housekeeper] could not persist cancelled job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
        return
      gate.acquire(
        shared,
        vram_required_mb,
        can_share=lambda reserved: shared_vram_can_admit(device_id, vram_required_mb, reserved)
        if shared else None,
        cancel_event=cancel_event,
        pause_event=pause_event,
        waiter_id=remote_job_id,
        priority=job_priority(job),
        submitted_at=normalize_text(job.get("submittedAt"))
      )
      gate_held = True

    def wait_for_capacity(_error: BaseException) -> None:
      nonlocal gate_held, last_capacity_reaper_check
      if pause_event.is_set():
        raise RuntimePausedError("runtime dispatch paused for maintenance")
      if cancel_event.is_set():
        raise CancelledJobError("job cancelled while waiting for GPU capacity")
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if not current:
          raise RuntimeError(f"job disappeared while waiting for GPU capacity: {remote_job_id}")
        if current.get("status") != "queued" or current.get("message") != "waiting for GPU capacity":
          previous = (current.get("status"), current.get("message"), current.get("startedAt"), current.get("startedEpoch"))
          current["status"] = "queued"
          current["message"] = "waiting for GPU capacity"
          current["startedAt"] = ""
          current["startedEpoch"] = None
          try:
            persist_durable_job(current)
          except Exception as persist_error:
            current["status"], current["message"], current["startedAt"], current["startedEpoch"] = previous
            raise RuntimeError(
              f"could not checkpoint capacity wait for {remote_job_id}: {normalize_text(persist_error)}"
            ) from persist_error
          _RUNNING_JOB_IDS.get(device_id, set()).discard(remote_job_id)
          if not _RUNNING_JOB_IDS.get(device_id):
            _RUNNING_JOB_IDS.pop(device_id, None)
          state._RUNNING_JOB_ID = first_running_job_id()
          record_transition = True
        else:
          record_transition = False

      if record_transition:
        record_queue_transition(execution_host_id, "capacity-wait")
      if job_priority(current) > 0:
        gate.enqueue_waiter(
          remote_job_id,
          job_priority(current),
          normalize_text(current.get("submittedAt"))
        )
      if gate_held:
        gate.release(shared, vram_required_mb)
        gate_held = False

      should_reacquire_gate = True
      try:
        now = time.monotonic()
        if last_capacity_reaper_check is None or now - last_capacity_reaper_check >= idle_runtime_reaper_interval_seconds():
          last_capacity_reaper_check = now
          try:
            run_idle_runtime_reaper_once(runtime_registry)
          except Exception as reaper_error:
            print(
              f"[gpu-housekeeper] capacity-wait idle reaper failed: {normalize_text(reaper_error)}",
              flush=True
            )
        wait_seconds = min(capacity_poll_seconds(), max(0.1, capacity_wait_seconds(job)))
        wait_deadline = time.monotonic() + wait_seconds
        while time.monotonic() < wait_deadline:
          if pause_event.is_set():
            should_reacquire_gate = False
            raise RuntimePausedError("runtime dispatch paused for maintenance")
          if cancel_event.is_set():
            should_reacquire_gate = False
            raise CancelledJobError("job cancelled while waiting for GPU capacity")
          time.sleep(min(0.1, max(0.0, wait_deadline - time.monotonic())))
      finally:
        if should_reacquire_gate:
          while True:
            wait_for_dispatch_resume(cancel_event)
            gate.acquire(
              shared,
              vram_required_mb,
              can_share=lambda reserved: shared_vram_can_admit(device_id, vram_required_mb, reserved)
              if shared else None,
              cancel_event=cancel_event,
              pause_event=pause_event,
              waiter_id=remote_job_id,
              priority=job_priority(initial),
              submitted_at=normalize_text(initial.get("submittedAt"))
            )
            gate_held = True
            with _LOCK:
              current = _JOBS.get(remote_job_id)
              if not current:
                raise RuntimeError(f"job disappeared while resuming capacity check: {remote_job_id}")
              if state._DISPATCH_PAUSED:
                pause_before_capacity_check = True
              else:
                pause_before_capacity_check = False
                current["status"] = "running"
                current["message"] = "checking GPU capacity"
                current["startedAt"] = utc_now_iso()
                current["startedEpoch"] = None
                try:
                  persist_durable_job(current)
                except Exception as persist_error:
                  current["status"] = "queued"
                  current["message"] = f"durable queue checkpoint failed; job remains queued: {normalize_text(persist_error)}"
                  current["startedAt"] = ""
                  current["startedEpoch"] = None
                  raise RuntimeError(
                    f"could not checkpoint resumed capacity check for {remote_job_id}: {normalize_text(persist_error)}"
                  ) from persist_error
                _RUNNING_JOB_IDS.setdefault(device_id, set()).add(remote_job_id)
                state._RUNNING_JOB_ID = remote_job_id
            if not pause_before_capacity_check:
              break
            gate.release(shared, vram_required_mb)
            gate_held = False

    def capacity_ready() -> None:
      nonlocal execution_started
      if pause_event.is_set():
        raise RuntimePausedError("runtime dispatch paused for maintenance")
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if not current:
          raise RuntimeError(f"job disappeared before GPU execution: {remote_job_id}")
        current["status"] = "running"
        current["message"] = "running"
        current["phase"] = "preloading"
        current["phaseAt"] = utc_now_iso()
        current["startedAt"] = utc_now_iso()
        current["startedEpoch"] = time.time()
        try:
          persist_durable_job(current)
        except Exception as persist_error:
          current["status"] = "queued"
          current["message"] = f"durable queue checkpoint failed; job remains queued: {normalize_text(persist_error)}"
          current["startedAt"] = ""
          current["startedEpoch"] = None
          raise RuntimeError(
            f"could not checkpoint GPU execution for {remote_job_id}: {normalize_text(persist_error)}"
          ) from persist_error
        _RUNNING_JOB_IDS.setdefault(device_id, set()).add(remote_job_id)
        state._RUNNING_JOB_ID = remote_job_id
        # Fresh execution attempt: liveness restarts here so a previous
        # attempt's chunk history cannot mask a fresh stall.
        _JOB_PROGRESS.pop(remote_job_id, None)
        record_job_progress(remote_job_id)
      record_queue_transition(execution_host_id, "started")
      execution_started = time.monotonic()
    if normalize_text(execution_job.get("runtimeName")).lower() == "glimmer":
      # Gate held and slot idle: save the previous session's KV, then
      # restore this session's snapshot when one exists. Best-effort.
      try:
        snapshot_result = glimmer_snapshot_switch(execution_job, runtime_registry)
        if snapshot_result:
          with _LOCK:
            current = _JOBS.get(remote_job_id)
            if current:
              current["snapshotRestore"] = snapshot_result
              try:
                persist_durable_job(current)
              except Exception:
                pass
      except Exception as err:
        print(f"[gpu-housekeeper] glimmer snapshot switch failed (continuing cold): {normalize_text(err)}", flush=True)

    if compacted:
      active_chat_job = dict(execution_job)
      active_spec = dict(execution_job.get("jobSpec") if isinstance(execution_job.get("jobSpec"), dict) else {})
      active_payload = dict(active_spec.get("payload") if isinstance(active_spec.get("payload"), dict) else {})
      compact_spec = compacted.get("jobSpec") if isinstance(compacted.get("jobSpec"), dict) else {}
      compact_payload = compact_spec.get("payload") if isinstance(compact_spec.get("payload"), dict) else {}
      if isinstance(compact_payload.get("messages"), list):
        active_payload["messages"] = compact_payload["messages"]
      active_spec["payload"] = active_payload
      active_chat_job["jobSpec"] = active_spec
    else:
      active_chat_job = execution_job
    try:
      recovery_external_backends: Optional[List[str]] = None
      result = None
      while True:
        try:
          result = execute_job(
            active_chat_job,
            runtime_registry,
            on_capacity_wait=wait_for_capacity,
            on_capacity_ready=capacity_ready,
            cancel_event=cancel_event,
            pause_event=pause_event
          )
          break
        except (RuntimePausedError, CancelledJobError, RehomeRequestedError):
          raise
        except Exception as err:
          if cancel_event.is_set():
            raise CancelledJobError("job cancelled during execution") from err
          if (
            not failure_recovery_eligible(active_chat_job)
            or not failure_recovery_error_recoverable(err)
          ):
            raise
          recovery = failure_recovery_record_error(active_chat_job, err)
          recovery["lastError"] = normalize_text(err) or "job failed"
          attempts = int(recovery.get("attempts") or 0)
          print(
            f"[gpu-housekeeper] chat job {remote_job_id} attempt failed: "
            f"{normalize_text(err)}; recovery attempt {attempts}",
            flush=True
          )

          # 1. One local retry: a transient stream close or a runtime that
          # needs its start action can succeed without moving the job.
          if int(recovery.get("localRetries") or 0) < 1 and attempts <= FAILURE_RECOVERY_MAX_ATTEMPTS:
            recovery["localRetries"] = 1
            with _LOCK:
              current = _JOBS.get(remote_job_id)
              if current:
                current["failureRecovery"] = recovery
                current["message"] = (
                  f"recovering after runtime error: {normalize_text(err)[:160]} (local retry)"
                )
                current["phase"] = "recovering"
                current["phaseAt"] = utc_now_iso()
                _JOB_PROGRESS.pop(remote_job_id, None)
                record_job_progress(remote_job_id)
                try:
                  persist_durable_job(current)
                except Exception as persist_error:
                  print(
                    f"[gpu-housekeeper] could not persist recovery attempt {remote_job_id}: "
                    f"{normalize_text(persist_error)}",
                    flush=True
                  )
            print(
              f"[gpu-housekeeper] retrying {remote_job_id} locally after: {normalize_text(err)}",
              flush=True
            )
            continue

          # 2. Transfer to another local peer when one can serve the request.
          forward_target = active_chat_job
          if (
            is_logical_llm_pool_job(initial)
            and normalize_text(initial.get("runtimeName")).lower() == "llm"
          ):
            # Keep the origin's pool contract: the proxy record stays logical
            # llm (forward_job_to_peer rewrites only the peer envelope).
            forward_target = dict(initial)
            forward_target["failureRecovery"] = recovery
          if attempts <= FAILURE_RECOVERY_MAX_ATTEMPTS and forward_failed_chat_job(
            forward_target,
            runtime_registry,
            normalize_text(state.HOST_ID) or execution_host_id,
            err
          ):
            outcome = "rehomed"
            return

          # 3. Fail over to a configured external provider. Each backend is
          # tried once and the job keeps its id/chunk history; DSH reconciles
          # the canonical final response over any partial attempt output.
          if recovery_external_backends is None:
            recovery_external_backends = failure_recovery_external_backends(active_chat_job, recovery)
          external_succeeded = False
          while recovery_external_backends:
            backend = recovery_external_backends.pop(0)
            prepare_failure_external_job(active_chat_job, backend)
            with _LOCK:
              current = _JOBS.get(remote_job_id)
              if current:
                if current is not active_chat_job and normalize_text(current.get("runtimeName")).lower() != "llm":
                  for key in ("runtimeName", "profileName", "deviceId", "failureFailoverBackend"):
                    if key in active_chat_job:
                      current[key] = active_chat_job.get(key)
                current["failureRecovery"] = recovery
                current["message"] = (
                  f"failed over to external provider {backend} after runtime error: "
                  f"{normalize_text(err)[:140]}"
                )
                current["phase"] = "recovering"
                current["phaseAt"] = utc_now_iso()
                try:
                  persist_durable_job(current)
                except Exception as persist_error:
                  print(
                    f"[gpu-housekeeper] could not persist external failover {remote_job_id}: "
                    f"{normalize_text(persist_error)}",
                    flush=True
                  )
            if gate_held:
              gate.release(shared, vram_required_mb)
              gate_held = False
            print(
              f"[gpu-housekeeper] failing over {remote_job_id} to {backend} after: "
              f"{normalize_text(err)}",
              flush=True
            )
            try:
              result = execute_failure_external_job(
                active_chat_job, runtime_registry, backend, cancel_event=cancel_event
              )
              if cancel_event.is_set():
                raise CancelledJobError("job cancelled during execution")
              external_succeeded = True
              break
            except (RuntimePausedError, CancelledJobError, RehomeRequestedError):
              raise
            except Exception as external_err:
              if cancel_event.is_set():
                raise CancelledJobError("job cancelled during external failover") from external_err
              failure_recovery_record_error(active_chat_job, external_err, backend=backend)
              recovery["lastError"] = normalize_text(external_err) or "external provider failed"
              print(
                f"[gpu-housekeeper] external failover {backend} failed for {remote_job_id}: "
                f"{normalize_text(external_err)}",
                flush=True
              )
          if external_succeeded:
            break
          failure_recovery_restore_original(active_chat_job, recovery)
          with _LOCK:
            current = _JOBS.get(remote_job_id)
            if current:
              original = recovery.get("original") if isinstance(recovery.get("original"), dict) else {}
              if current is not active_chat_job and normalize_text(current.get("runtimeName")).lower() != "llm":
                for key in ("runtimeName", "profileName", "deviceId"):
                  if key in original:
                    current[key] = original[key]
                current.pop("failureFailoverBackend", None)
              current["failureRecovery"] = recovery
              try:
                persist_durable_job(current)
              except Exception:
                pass
          failed_backends = recovery.get("failedBackends") if isinstance(
            recovery.get("failedBackends"), list
          ) else []
          summary = normalize_text(err) or "job failed"
          if failed_backends:
            summary = f"{summary}; failover exhausted ({', '.join(failed_backends)})"
          raise RuntimeError(summary) from err
      # Some local and external chat backends occasionally emit DSML tool-call
      # markup as message text. Normalize it here for non-streaming routes and
      # for streams whose provider did not go through openai_stream_response.
      result = normalize_chat_result_dsml(result, active_chat_job)
      if cancel_event.is_set():
        raise CancelledJobError("job cancelled during execution")
      call_result = result
      outcome = "success"
      with _LOCK:
        current = _JOBS.get(remote_job_id)
        if current:
          current["status"] = "success"
          current["message"] = "completed"
          current["result"] = result
          current["error"] = None
          current["finishedAt"] = utc_now_iso()
          current["finishedEpoch"] = time.time()
          current["executionSeconds"] = max(0.0, time.monotonic() - execution_started) if execution_started is not None else None
          try:
            persist_durable_job(current)
          except Exception as persist_error:
            print(f"[gpu-housekeeper] could not persist completed job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
    except Exception as err:
      if isinstance(err, RuntimePausedError):
        outcome = "paused"
        hold_job_for_runtime_maintenance(remote_job_id)
      elif isinstance(err, RehomeRequestedError) and try_rehome_job(remote_job_id, initial):
        outcome = "rehomed"
      else:
        with _LOCK:
          current = _JOBS.get(remote_job_id)
          if current:
            cancelled = cancel_event.is_set() or isinstance(err, CancelledJobError)
            outcome = "cancelled" if cancelled else "fail"
            current["status"] = "cancelled" if cancelled else "fail"
            current["message"] = "cancelled" if cancelled else (normalize_text(err) or "job failed")
            current["result"] = None
            current["error"] = None if cancelled else {"message": normalize_text(err) or "job failed"}
            current["finishedAt"] = utc_now_iso()
            current["finishedEpoch"] = time.time()
            current["executionSeconds"] = max(0.0, time.monotonic() - execution_started) if execution_started is not None else None
            try:
              persist_durable_job(current)
            except Exception as persist_error:
              print(f"[gpu-housekeeper] could not persist failed job {remote_job_id}: {normalize_text(persist_error)}", flush=True)
    finally:
      if normalize_text(execution_job.get("runtimeName")).lower() == "glimmer":
        note_glimmer_job_outcome(normalize_text(execution_job.get("runtimeName")).lower(), execution_job, outcome)
      if execution_started is not None and call_identity:
        try:
          generation = ollama_generation_metrics(call_result) if call_identity["runtimeName"] == "ollama" else {}
          usage = chat_generation_metrics(call_result)
          # External offloads answer under their remote model, not the
          # origin alias ("glimmer"/"llm"): attribute usage to the model
          # that actually ran so fleet history shows DeepSeek/Luna.
          remote_model = normalize_text(
            call_result.get("commandcodeModel") or call_result.get("codexModel")
          ) if isinstance(call_result, dict) else ""
          record_runtime_call(
            host_id=execution_host_id,
            runtime_name=call_identity["runtimeName"],
            model_name=remote_model or call_identity["modelName"],
            job_kind=call_identity["jobKind"],
            execution_seconds=max(0.000001, time.monotonic() - execution_started),
            outcome=outcome,
            output_tokens=generation.get("output_tokens") or usage.get("output_tokens"),
            generation_seconds=generation.get("generation_seconds") or usage.get("generation_seconds"),
            prompt_tokens=generation.get("prompt_tokens") or usage.get("prompt_tokens"),
            cached_prompt_tokens=usage.get("cached_prompt_tokens"),
            prompt_seconds=generation.get("prompt_seconds") or usage.get("prompt_seconds"),
            workload_metrics=(
              comfyui_workload_metrics(call_result)
              if call_identity["runtimeName"] == "comfyui" else None
            )
          )
          record_housekeeper_latency(
            "runtime",
            max(0.0, time.monotonic() - execution_started) * 1000
          )
        except Exception as err:
          print(f"[gpu-housekeeper] could not persist call observation: {normalize_text(err)}", flush=True)
      with _LOCK:
        if runtime_name.lower() == "ollama":
          _RUNTIME_ACTIVITY[runtime_name.lower()] = {
            "lastActivityAt": utc_now_iso(),
            "idleSince": time.time()
          }
        elif normalize_text((runtime_registry.get(runtime_name.lower()) or {}).get("activityProbe")).lower() == "comfyui-queue":
          _RUNTIME_ACTIVITY[runtime_name.lower()] = {
            "lastActivityAt": utc_now_iso(),
            "idleSince": time.time()
          }
        elif runtime_name.lower() == "vliw":
          _RUNTIME_ACTIVITY[runtime_name.lower()] = {
            "lastActivityAt": utc_now_iso(),
            "idleSince": time.time()
          }
        running_on_device = _RUNNING_JOB_IDS.get(device_id, set())
        running_on_device.discard(remote_job_id)
        if not running_on_device:
          _RUNNING_JOB_IDS.pop(device_id, None)
        state._RUNNING_JOB_ID = first_running_job_id()
        if execution_started is not None and outcome in {"success", "fail", "cancelled"}:
          current = _JOBS.get(remote_job_id)
          if current:
            current["executionSeconds"] = max(0.0, time.monotonic() - execution_started)
            current["finishedEpoch"] = current.get("finishedEpoch") or time.time()
            submitted_epoch = float(current.get("submittedEpoch") or 0)
            started_epoch = float(current.get("startedEpoch") or 0)
            if submitted_epoch and started_epoch:
              record_housekeeper_latency("queue", max(0.0, started_epoch - submitted_epoch) * 1000)
            try:
              persist_durable_job(current)
            except Exception as persist_error:
              print(f"[gpu-housekeeper] could not persist completed job timing {remote_job_id}: {normalize_text(persist_error)}", flush=True)
  finally:
    if getattr(_JOB_CONTEXT, "cancel_event", None) is cancel_event:
      del _JOB_CONTEXT.cancel_event
    if isinstance(getattr(_JOB_CONTEXT, "strata_status_cache", None), dict):
      del _JOB_CONTEXT.strata_status_cache
    del _JOB_CONTEXT.on_chunk
    with _LOCK:
      _JOB_CHUNKS.pop(remote_job_id, None)
    gate.remove_waiter(remote_job_id)
    if gate_held:
      gate.release(shared, vram_required_mb)
    if execution_started is not None:
      record_queue_transition(execution_host_id, "finished")


def start_registered_job(remote_job_id: str, runtime_registry: Dict[str, Dict[str, Any]]) -> bool:
  with _LOCK:
    job = _JOBS.get(remote_job_id)
    if not job:
      return False
    runtime_name = normalize_text(job.get("runtimeName")).lower()
    if runtime_name in _RUNTIME_PAUSED or remote_job_id in _STARTED_JOB_IDS:
      return False
    if normalize_text(job.get("status")).lower() != "queued":
      return False
    _STARTED_JOB_IDS.add(remote_job_id)

  def run_registered() -> None:
    try:
      execute_registered_job(remote_job_id, runtime_registry)
    finally:
      with _LOCK:
        _STARTED_JOB_IDS.discard(remote_job_id)

  try:
    threading.Thread(
      target=run_registered,
      name=f"gpu-job-{remote_job_id}",
      daemon=True
    ).start()
    return True
  except Exception:
    with _LOCK:
      _STARTED_JOB_IDS.discard(remote_job_id)
    raise


def prepare_pyac_upload_job(
  upload_stream: bytes,
  *,
  options: Dict[str, Any],
  runtime_registry: Optional[Dict[str, Dict[str, Any]]] = None,
  host_id: str = "",
  source_address: str = ""
) -> Dict[str, Any]:
  secret = pyac_wire.load_shared_secret()
  identity, pack = pyac_wire.verify_upload_stream(upload_stream, secret)
  validate_vliw_pack_bytes(pack)
  pack_reference = pyac_wire.persist_pack(pya_loading_dir(), pack)
  codelet_count = int.from_bytes(pack[16:20], "little")
  reserve_bytes = 64 * 1024 * 1024
  gpu_buffer_bytes = codelet_count * (16 * 4 + 36 * 4)
  vram_required_mb = max(64, math.ceil(((reserve_bytes + gpu_buffer_bytes) * 1.25) / (1024 * 1024)))
  handle_id = identity["handleId"]
  device_id = normalize_text(options.get("deviceId"))
  target_host_id = normalize_text(options.get("targetHostId")).lower()
  worker_id = normalize_text(options.get("workerId")) or "pyash-vliw-client"
  routing = options.get("routing") if isinstance(options.get("routing"), dict) else {}
  payload = {
    "handleId": handle_id,
    "runtimeName": "vliw",
    "profileName": "pyac-vliw-rust-gpu",
    "workerId": worker_id,
    "deviceId": device_id,
    "targetHostId": target_host_id,
    "dischargeAllowed": options.get("dischargeAllowed") is not False,
    "source": {
      "username": identity["username"],
      "hostId": identity["hostId"],
      "workerId": worker_id
    },
    "routing": routing,
    "_pyac_upload_stream": upload_stream,
    "jobSpec": {
      "kind": "pyac-pack-execute",
      "resourceRequest": {
        "vramRequiredMb": vram_required_mb,
        **({"deviceId": device_id} if device_id else {})
      },
      "uploadDigest": identity["digest"].hex(),
      "payload": {"packFile": pack_reference}
    }
  }
  return submit_job(payload, runtime_registry, host_id, source_address)



def _ollama_done_reason_to_finish_reason(done_reason: Any) -> str:
  return "length" if normalize_text(done_reason).lower() == "length" else "stop"


def is_ollama_chat_payload(payload: Any) -> bool:
  """True for raw Ollama /api/chat results and chunks (no OpenAI `choices`)."""
  return (
    isinstance(payload, dict)
    and "choices" not in payload
    and (isinstance(payload.get("message"), dict) or isinstance(payload.get("response"), str))
  )


def _ollama_created_epoch(result: Dict[str, Any]) -> int:
  raw = normalize_text(result.get("created_at"))
  if raw:
    try:
      return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp())
    except ValueError:
      pass
  return int(time.time())


def ollama_chat_result_to_openai(result: Dict[str, Any], response_model: str = "") -> Dict[str, Any]:
  """Translate a completed Ollama /api/chat result to OpenAI chat.completion shape."""
  message = result.get("message") if isinstance(result.get("message"), dict) else {}
  content = normalize_text(message.get("content"))
  if not content and isinstance(result.get("response"), str):
    content = normalize_text(result.get("response"))
  out_message: Dict[str, Any] = {
    "role": normalize_text(message.get("role")) or "assistant",
    "content": content,
  }
  thinking = normalize_text(message.get("thinking"))
  if thinking:
    out_message["reasoning_content"] = thinking
  tool_calls = message.get("tool_calls")
  if isinstance(tool_calls, list) and tool_calls:
    out_message["tool_calls"] = tool_calls
  prompt_tokens = result.get("prompt_eval_count")
  completion_tokens = result.get("eval_count")
  translated: Dict[str, Any] = {
    "id": f"chatcmpl-{uuid.uuid4().hex}",
    "object": "chat.completion",
    "created": _ollama_created_epoch(result),
    "model": normalize_text(response_model) or normalize_text(result.get("model")),
    "choices": [{
      "index": 0,
      "message": out_message,
      "finish_reason": _ollama_done_reason_to_finish_reason(result.get("done_reason")),
    }],
  }
  if isinstance(prompt_tokens, (int, float)) and isinstance(completion_tokens, (int, float)):
    translated["usage"] = {
      "prompt_tokens": int(prompt_tokens),
      "completion_tokens": int(completion_tokens),
      "total_tokens": int(prompt_tokens + completion_tokens),
    }
  return translated


def ollama_chat_chunk_to_openai(event: Dict[str, Any]) -> Dict[str, Any]:
  """Translate one Ollama /api/chat NDJSON chunk to an OpenAI delta chunk."""
  message = event.get("message") if isinstance(event.get("message"), dict) else {}
  delta: Dict[str, Any] = {}
  if message.get("role"):
    delta["role"] = normalize_text(message.get("role")) or "assistant"
  if isinstance(message.get("content"), str) and message.get("content"):
    delta["content"] = message["content"]
  thinking = message.get("thinking")
  if isinstance(thinking, str) and thinking:
    delta["reasoning_content"] = thinking
  tool_calls = message.get("tool_calls")
  if isinstance(tool_calls, list) and tool_calls:
    delta["tool_calls"] = tool_calls
  return {"choices": [{
    "index": 0,
    "delta": delta,
    "finish_reason": _ollama_done_reason_to_finish_reason(event.get("done_reason")) if event.get("done") is True else None,
  }]}


class Handler(BaseHTTPRequestHandler):
  host_id = "gpu-housekeeper"
  runtime_registry = DEFAULT_RUNTIME_REGISTRY

  def parse_request(self) -> bool:
    if not super().parse_request():
      return False
    try:
      _JOB_CONTEXT.peer_hops = max(0, int(self.headers.get("X-Pyash-Job-Hops", "0")))
    except ValueError:
      self.send_error(400, "Invalid job hop count")
      return False
    return True

  def handle_one_request(self) -> None:
    """Serve one request while holding a slot, so slow peers cannot spawn threads without bound."""
    slots = getattr(self.server, "request_slots", None)
    if slots is None:
      super().handle_one_request()
      return
    slots.acquire()
    try:
      super().handle_one_request()
    finally:
      slots.release()

  def write_openai_sse(self, payload: Any) -> bool:
    try:
      data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
      self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
      self.wfile.flush()
      return True
    except OSError:
      return False

  def write_openai_sse_comment(self, comment: str) -> bool:
    try:
      self.wfile.write(f": {comment}\n\n".encode("utf-8"))
      self.wfile.flush()
      return True
    except OSError:
      return False

  def stream_openai_job(self, remote_job_id: str, model: str = "") -> None:
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    self.close_connection = True
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
    self.send_header("Cache-Control", "no-cache")
    self.send_header("Connection", "close")
    self.end_headers()

    def write_chunk(chunk: Dict[str, Any]) -> bool:
      outgoing = copy.deepcopy(chunk)
      outgoing["id"] = completion_id
      outgoing["object"] = "chat.completion.chunk"
      outgoing["created"] = created
      outgoing["model"] = model or openai_model_id(state.RUNTIME_REGISTRY)
      return self.write_openai_sse(outgoing)

    if not write_chunk({
      "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]
    }):
      return

    cursor = 0
    while True:
      status = wait_job_status(remote_job_id, timeout_ms=25000, after=cursor)
      if status is None:
        self.write_openai_sse(openai_error_payload("Housekeeper lost the queued completion", "server_error"))
        self.write_openai_sse("[DONE]")
        return
      chunks = status.get("chunks") if isinstance(status.get("chunks"), list) else []
      for chunk in chunks:
        cursor += 1
        if isinstance(chunk, dict) and not write_chunk(
          ollama_chat_chunk_to_openai(chunk) if is_ollama_chat_payload(chunk) else chunk
        ):
          return

      runtime_state = normalize_text(status.get("status")).lower()
      if runtime_state in {"success", "fail", "cancelled"}:
        if runtime_state == "success":
          if cursor == 0:
            result = status.get("result") if isinstance(status.get("result"), dict) else {}
            if is_ollama_chat_payload(result):
              result = ollama_chat_result_to_openai(result, model)
            choices = result.get("choices") if isinstance(result.get("choices"), list) else []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            if message:
              write_chunk({"choices": [{
                "index": 0,
                "delta": message,
                "finish_reason": choice.get("finish_reason") or "stop"
              }]})
          self.write_openai_sse("[DONE]")
        else:
          message = normalize_text(status.get("error", {}).get("message") if isinstance(status.get("error"), dict) else "")
          self.write_openai_sse(openai_error_payload(message or status.get("message") or f"job {runtime_state}", "server_error"))
          self.write_openai_sse("[DONE]")
        return
      if not chunks and not self.write_openai_sse_comment("keep-alive"):
        return

  def handle_openai_chat_completion(self) -> None:
    if not openai_api_authorized(self):
      json_response(
        self, 401,
        openai_error_payload("Invalid bearer token", "authentication_error", "invalid_api_key"),
        headers={"WWW-Authenticate": "Bearer"}
      )
      return
    if not wait_for_startup_ready():
      json_response(
        self, 503,
        openai_error_payload("Housekeeper is restoring its durable queue", "server_error", "housekeeper_starting"),
        headers={"Retry-After": "2"}
      )
      return

    payload = read_json_body(self)
    model = normalize_text(payload.get("model"))
    model_id = openai_model_id(state.RUNTIME_REGISTRY)
    alias_route = openai_alias_route(model, state.RUNTIME_REGISTRY)
    if alias_route is None:
      if llama_cpp_model_is_disabled(model_id):
        json_response(
          self, 404,
          openai_error_payload(
            f"Model not found: {model or '(missing)'}",
            "invalid_request_error", "model_not_found"
          )
        )
        return
      if model != model_id and model not in LEGACY_LLAMACPP_MODEL_IDS:
        json_response(self, 404, openai_error_payload(f"Model not found: {model or '(missing)'}", "invalid_request_error", "model_not_found"))
        return
    if not isinstance(payload.get("messages"), list) or not payload["messages"]:
      json_response(self, 400, openai_error_payload("messages must be a non-empty array"))
      return
    if payload.get("stream") is not None and not isinstance(payload.get("stream"), bool):
      json_response(self, 400, openai_error_payload("stream must be a boolean"))
      return
    if alias_route is not None:
      runtime_name, job_kind, profile_name = alias_route
      if runtime_name == "llm" and not any(
        name in state.RUNTIME_REGISTRY
        for name in ("llama.cpp", "strata", "glimmer", "qwen4_fast")
      ):
        json_response(self, 503, openai_error_payload("llm pool is not configured", "server_error", "runtime_unavailable"))
        return
      if runtime_name in {"glimmer", "strata"} and runtime_name not in state.RUNTIME_REGISTRY:
        json_response(self, 503, openai_error_payload(f"{runtime_name} runtime is not configured", "server_error", "runtime_unavailable"))
        return
    elif "llama.cpp" not in state.RUNTIME_REGISTRY:
      json_response(self, 503, openai_error_payload("JakeATX coding runtime is not configured", "server_error", "runtime_unavailable"))
      return

    stream = payload.get("stream") is True
    if alias_route is not None:
      runtime_name, job_kind, profile_name = alias_route
      response_model = model
      request_payload = dict(payload)
      request_payload["stream"] = stream
      runtime_entry = state.RUNTIME_REGISTRY.get(runtime_name) or {}
    else:
      runtime_name = "llama.cpp"
      job_kind = "llama.cpp-chat"
      profile_name = model_id
      response_model = model_id
      request_payload = dict(payload)
      request_payload["model"] = model_id
      request_payload["stream"] = stream
      runtime_entry = state.RUNTIME_REGISTRY.get("llama.cpp") or {}
    try:
      vram_required_mb = max(0, int(runtime_entry.get("minimumVramRequiredMb") or 0))
    except (TypeError, ValueError):
      vram_required_mb = 0
    resource_request = {}
    if vram_required_mb:
      resource_request = {
        "vramRequiredMb": vram_required_mb,
        "deviceId": normalize_text(runtime_entry.get("deviceId")) or "gpu0"
      }
    job_spec = {"kind": job_kind, "payload": request_payload}
    if resource_request:
      job_spec["resourceRequest"] = resource_request
    job_payload = {
      "handleId": f"openai-{uuid.uuid4().hex}",
      "runtimeName": runtime_name,
      "profileName": profile_name,
      # Alias routes must not pin a host: the pool picks one, and a
      # `qwen4-<host>` pin is derived from the profile name at routing time.
      **({"targetHostId": state.HOST_ID} if alias_route is None else {}),
      "priority": 100,
      "jobSpec": job_spec
    }
    accepted = submit_job(job_payload, state.RUNTIME_REGISTRY, state.HOST_ID, self.client_address[0])
    if not accepted.get("accepted"):
      code = 503 if accepted.get("retryable") else 400
      json_response(self, code, openai_error_payload(accepted.get("error") or "Housekeeper rejected the completion", "server_error" if code == 503 else "invalid_request_error"), headers={"Retry-After": "1"} if code == 503 else None)
      return

    remote_job_id = normalize_text(accepted.get("remoteJobId"))
    if not remote_job_id:
      json_response(self, 502, openai_error_payload("Housekeeper accepted a completion without a job id", "server_error"))
      return
    if not accepted.get("forwarded"):
      start_registered_job(remote_job_id, state.RUNTIME_REGISTRY)
    if stream:
      self.stream_openai_job(remote_job_id, model=response_model)
      return

    while True:
      status = wait_job_status(remote_job_id, timeout_ms=25000)
      if status is None:
        json_response(self, 502, openai_error_payload("Housekeeper lost the queued completion", "server_error"))
        return
      runtime_state = normalize_text(status.get("status")).lower()
      if runtime_state in {"success", "fail", "cancelled"}:
        if runtime_state == "success" and isinstance(status.get("result"), dict):
          result = dict(status["result"])
          if is_ollama_chat_payload(result):
            result = ollama_chat_result_to_openai(result, response_model)
          result["model"] = response_model
          json_response(self, 200, result)
        else:
          error = status.get("error") if isinstance(status.get("error"), dict) else {}
          message = normalize_text(error.get("message") or status.get("message") or f"job {runtime_state}")
          json_response(self, 502, openai_error_payload(message, "server_error"))
        return

  def handle_openai_embeddings(self) -> None:
    if not openai_api_authorized(self):
      json_response(
        self, 401,
        openai_error_payload("Invalid bearer token", "authentication_error", "invalid_api_key"),
        headers={"WWW-Authenticate": "Bearer"}
      )
      return
    if not wait_for_startup_ready():
      json_response(
        self, 503,
        openai_error_payload("Housekeeper is restoring its durable queue", "server_error", "housekeeper_starting"),
        headers={"Retry-After": "2"}
      )
      return
    payload = read_json_body(self)
    model = normalize_text(payload.get("model"))
    if not model:
      json_response(self, 400, openai_error_payload("model is required"))
      return
    if "input" not in payload:
      json_response(self, 400, openai_error_payload("input is required"))
      return
    if "ollama" not in state.RUNTIME_REGISTRY:
      json_response(self, 503, openai_error_payload("Ollama runtime is not configured", "server_error", "runtime_unavailable"))
      return
    try:
      installed = ollama_model_entry(model)
      if installed is None and ":" not in model:
        installed = ollama_model_entry(f"{model}:latest")
    except Exception as err:
      json_response(self, 503, openai_error_payload(normalize_text(err) or "Ollama model catalog is unavailable", "server_error"))
      return
    if installed is None:
      json_response(self, 404, openai_error_payload(f"Model not found: {model}", "invalid_request_error", "model_not_found"))
      return
    try:
      result = request_ollama_json(
        "/v1/embeddings",
        dict(payload),
        timeout_sec=int(os.environ.get("OLLAMA_EMBEDDINGS_TIMEOUT_SEC", "120"))
      )
    except Exception as err:
      json_response(self, 502, openai_error_payload(normalize_text(err) or "Ollama embeddings request failed", "server_error"))
      return
    json_response(self, 200, result)

  def do_GET(self) -> None:
    request_path = urlsplit(self.path).path
    if request_path == "/v1/models":
      if not openai_api_authorized(self):
        json_response(
          self, 401,
          openai_error_payload("Invalid bearer token", "authentication_error", "invalid_api_key"),
          headers={"WWW-Authenticate": "Bearer"}
        )
        return
      json_response(self, 200, openai_model_catalog(state.RUNTIME_REGISTRY))
      return

    if self.path == "/health":
      startup = startup_status()
      if not startup["ready"]:
        runtime_state = startup.get("runtime_state") or "starting"
        json_response(self, 503, {
          "status": runtime_state,
          "ready": False,
          "startup": startup,
          "timestamp": utc_now_iso()
        }, headers={"Retry-After": "2"})
        return
      telemetry = parse_nvidia_smi()
      status = "ok" if telemetry["available"] else "degraded"
      json_response(self, 200, {
        "status": status,
        "ready": True,
        "dispatchPaused": dispatch_paused(),
        "acceptingJobs": True,
        "startup": startup,
        "federation": {
          "enabled": bool(configured_peers()),
          "peers": federation_peer_entries()
        },
        "timestamp": utc_now_iso()
      })
      return

    if self.path == "/snapshot":
      json_response(self, 200, make_snapshot(state.HOST_ID))
      return

    if self.path == "/queue":
      json_response(self, 200, queue_view())
      return

    if self.path == "/runtime":
      json_response(self, 200, {
        "runtimes": list_runtime_statuses(state.RUNTIME_REGISTRY)
      })
      return

    if self.path == "/runtime/ollama/models":
      json_response(self, 200, ollama_model_catalog())
      return

    if self.path == "/runtime/strata/models":
      json_response(self, 200, strata_model_catalog(state.RUNTIME_REGISTRY))
      return

    if self.path == "/runtime/llama.cpp/models":
      json_response(self, 200, llama_cpp_model_catalog(state.RUNTIME_REGISTRY))
      return

    if self.path == "/runtime/qwen4_fast/models":
      json_response(self, 200, qwen4_fast_model_catalog(state.RUNTIME_REGISTRY))
      return

    if self.path == "/runtime/strata/context":
      try:
        json_response(self, 200, strata_context_status(state.RUNTIME_REGISTRY))
      except Exception as err:
        json_response(self, 503, {"error": normalize_text(err) or "Strata context status unavailable"})
      return

    if self.path.startswith("/runtime/"):
      runtime_name = unquote(self.path[len("/runtime/"):]).strip().lower()
      if not runtime_name:
        json_response(self, 400, {"error": "runtime name required"})
        return
      entry = state.RUNTIME_REGISTRY.get(runtime_name)
      if not entry:
        json_response(self, 404, {"error": f"runtime not managed: {runtime_name}"})
        return
      json_response(self, 200, parse_runtime_status(entry))
      return

    request_url = urlsplit(self.path)
    if request_url.path.startswith("/job-by-handle/"):
      handle_id = unquote(request_url.path[len("/job-by-handle/"):].strip("/"))
      if not handle_id:
        json_response(self, 400, {"error": "handleId required"})
        return
      record = job_by_handle(handle_id)
      if not record:
        json_response(self, 404, {"error": "handleId not accepted on this host"})
        return
      json_response(self, 200, record)
      return
    if request_url.path.startswith("/job/"):
      path_parts = request_url.path[len("/job/"):].strip("/").split("/")
      wait_requested = len(path_parts) == 2 and path_parts[1] == "wait"
      if len(path_parts) not in {1, 2} or (len(path_parts) == 2 and not wait_requested):
        json_response(self, 404, {"error": "not found"})
        return
      remote_job_id = unquote(path_parts[0]).strip()
      if not remote_job_id:
        json_response(self, 400, {"error": "job id required"})
        return
      with _LOCK:
        at_limit = (getattr(_JOB_CONTEXT, "peer_hops", 0) >= MAX_ROUTE_FORWARD_DEPTH
                    and (_JOBS.get(remote_job_id) or {}).get("forwarded"))
      if at_limit:
        status = job_status(remote_job_id, refresh=False)
      elif wait_requested:
        raw_timeout = (parse_qs(request_url.query).get("timeoutMs") or ["20000"])[0]
        try:
          timeout_ms = max(0, min(25000, int(raw_timeout)))
        except (TypeError, ValueError):
          json_response(self, 400, {"error": "timeoutMs must be an integer"})
          return
        query = parse_qs(request_url.query, keep_blank_values=True)
        try:
          after = int(query["after"][0]) if "after" in query else None
          if after is not None and after < 0:
            raise ValueError
        except ValueError:
          json_response(self, 400, {"error": "after must be a nonnegative integer"})
          return
        status = wait_job_status(remote_job_id, timeout_ms, after)
      else:
        status = job_status(remote_job_id)
      if status is None:
        json_response(self, 404, {"error": "job not found"})
        return
      json_response(self, 200, status)
      return

    json_response(self, 404, {"error": "not found"})

  def do_POST(self) -> None:
    if urlsplit(self.path).path == "/v1/chat/completions":
      self.handle_openai_chat_completion()
      return
    if urlsplit(self.path).path == "/v1/embeddings":
      self.handle_openai_embeddings()
      return
    if self.path in {"/cancel", "/prioritize"} and getattr(_JOB_CONTEXT, "peer_hops", 0) > MAX_ROUTE_FORWARD_DEPTH:
      self.close_connection = True
      json_response(self, 200, {"accepted": False, "error": "job forwarding depth exceeded"})
      return
    if self.path in {"/maintenance/drain", "/maintenance/resume"}:
      if not maintenance_request_is_local(self.client_address):
        json_response(self, 403, {"error": "maintenance controls are available from loopback only"})
        return
      paused = self.path == "/maintenance/drain"
      status = set_dispatch_paused(paused)
      status["message"] = (
        "dispatch paused; accepted jobs remain queued until Housekeeper resumes"
        if paused else "dispatch resumed"
      )
      json_response(self, 200, status)
      return

    if self.path == "/cancel":
      payload = read_json_body(self)
      result = cancel_job(payload)
      json_response(self, 200 if result.get("accepted") else 400, result)
      return

    if self.path == "/prioritize":
      payload = read_json_body(self)
      result = prioritize_job(payload)
      json_response(self, 200 if result.get("accepted") else 400, result)
      return

    if self.path == "/runtime/strata/context":
      payload = read_json_body(self)
      try:
        # Fail before attempting a mutation if this Housekeeper has no configured restart path.
        strata_context_status(state.RUNTIME_REGISTRY)
      except Exception as err:
        json_response(self, 503, {"error": normalize_text(err) or "Strata context control unavailable"})
        return
      try:
        result = change_strata_context(payload.get("contextLength"), state.RUNTIME_REGISTRY)
      except Exception as err:
        message = normalize_text(err) or "Strata context change failed"
        code = 400 if "unsupported Strata context" in message or "contextLength must" in message else 503
        json_response(self, code, {"error": message})
        return
      json_response(self, 409 if result.get("busy") else 200, result)
      return

    if self.path == "/capacity/preview":
      payload = read_json_body(self)
      json_response(self, 200, preview_capacity(payload, state.RUNTIME_REGISTRY))
      return

    if self.path == "/capacity/prepare":
      payload = read_json_body(self)
      result = prepare_capacity(payload, state.RUNTIME_REGISTRY)
      json_response(self, 200 if result.get("prepared") else (409 if result.get("busy") else 503), result)
      return

    if self.path == "/submit-pyac":
      if not wait_for_startup_ready():
        json_response(self, 503, {
          "accepted": False,
          "code": "housekeeper_starting",
          "error": "Housekeeper is restoring its durable queue",
          "retryAfterSeconds": 2,
          "startup": startup_status()
        }, headers={"Retry-After": "2"})
        return
      if normalize_text(self.headers.get("Content-Type")).split(";", 1)[0].lower() != "application/vnd.pyac-vliw-upload":
        json_response(self, 415, {"accepted": False, "error": "Content-Type must be application/vnd.pyac-vliw-upload"})
        return
      try:
        length = int(self.headers.get("Content-Length", "0"))
      except ValueError:
        json_response(self, 400, {"accepted": False, "error": "Content-Length must be an integer"})
        return
      if length < VLIW_PACK_HEADER_BYTES * 2 or length > MAX_PYAC_UPLOAD_BYTES:
        json_response(self, 413, {"accepted": False, "error": "authenticated PyAC upload length is outside its limit"})
        return
      upload_stream = self.rfile.read(length)
      if len(upload_stream) != length:
        json_response(self, 400, {"accepted": False, "error": "authenticated PyAC upload body is truncated"})
        return
      try:
        routing_header = self.headers.get("X-Pyash-Routing", "")
        routing = json.loads(routing_header) if routing_header else {}
        if not isinstance(routing, dict):
          raise ValueError("routing metadata must be a map")
        result = prepare_pyac_upload_job(
          upload_stream,
          options={
            "deviceId": self.headers.get("X-Pyash-Device-Id", ""),
            "targetHostId": self.headers.get("X-Pyash-Target-Host-Id", ""),
            "dischargeAllowed": self.headers.get("X-Pyash-Discharge-Allowed", "true").lower() != "false",
            "workerId": self.headers.get("X-Pyash-Worker-Id", ""),
            "routing": routing
          },
          runtime_registry=state.RUNTIME_REGISTRY,
          host_id=state.HOST_ID,
          source_address=self.client_address[0]
        )
      except pyac_wire.PyacWireError as err:
        message = normalize_text(err)
        status = 503 if "shared secret" in message else (401 if "authentication failed" in message else 400)
        json_response(self, status, {"accepted": False, "error": message})
        return
      except (ValueError, RuntimeError) as err:
        json_response(self, 400, {"accepted": False, "error": normalize_text(err)})
        return
      if result.get("accepted"):
        if not result.get("forwarded"):
          start_registered_job(normalize_text(result.get("remoteJobId")), state.RUNTIME_REGISTRY)
        json_response(self, 200, result)
      else:
        status = 503 if result.get("retryable") else 400
        json_response(
          self,
          status,
          result,
          headers={"Retry-After": "1"} if status == 503 else None
        )
      return

    if self.path == "/submit":
      if not wait_for_startup_ready():
        json_response(self, 503, {
          "accepted": False,
          "code": "housekeeper_starting",
          "error": "Housekeeper is restoring its durable queue",
          "retryAfterSeconds": 2,
          "startup": startup_status()
        }, headers={"Retry-After": "2"})
        return
      payload = read_json_body(self)
      result = submit_job(payload, state.RUNTIME_REGISTRY, state.HOST_ID, self.client_address[0])
      if result.get("accepted"):
        if not result.get("forwarded"):
          start_registered_job(normalize_text(result.get("remoteJobId")), state.RUNTIME_REGISTRY)
        json_response(self, 200, result)
      else:
        status = 503 if result.get("retryable") else 400
        json_response(
          self,
          status,
          result,
          headers={"Retry-After": "1"} if status == 503 else None
        )
      return

    if self.path == "/cancel":
      payload = read_json_body(self)
      result = cancel_job(payload)
      json_response(self, 200 if result.get("accepted") else 404, result)
      return

    if self.path == "/discharge":
      payload = read_json_body(self)
      json_response(self, 200, discharge(payload, state.RUNTIME_REGISTRY))
      return

    if self.path == "/runtime/begin":
      payload = read_json_body(self)
      runtime_name = normalize_text(payload.get("runtimeName")).lower()
      if not runtime_name:
        json_response(self, 400, {"success": False, "status": "invalid", "message": "runtimeName required"})
        return
      if normalize_text((state.RUNTIME_REGISTRY.get(runtime_name) or {}).get("runtimeMode")).lower() == "rust-vliw-http":
        with runtime_lifecycle_lock(runtime_name):
          try:
            ensure_runtime_ready(state.RUNTIME_REGISTRY, runtime_name)
            resumed = resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
            result = {
              "success": True,
              "status": "running",
              "message": "Rust VLIW runtime is ready",
              "resumedJobs": resumed
            }
          except Exception as err:
            result = {"success": False, "status": "defective", "message": normalize_text(err)}
      else:
        result = runtime_action(state.RUNTIME_REGISTRY, runtime_name, "beginAction")
      json_response(self, 200 if result.get("success") else 400, result)
      return

    if self.path == "/runtime/stop":
      payload = read_json_body(self)
      runtime_name = normalize_text(payload.get("runtimeName")).lower()
      if not runtime_name:
        json_response(self, 400, {"success": False, "status": "invalid", "message": "runtimeName required"})
        return
      if normalize_text((state.RUNTIME_REGISTRY.get(runtime_name) or {}).get("runtimeMode")).lower() == "rust-vliw-http":
        entry = state.RUNTIME_REGISTRY[runtime_name]
        with runtime_lifecycle_lock(runtime_name):
          try:
            timeout_sec = max(1, float(entry.get("runtimeActionTimeoutSec") or 1800))
          except (TypeError, ValueError):
            timeout_sec = 1800
          paused = pause_runtime_dispatch(runtime_name, timeout_sec)
          if not paused.get("success"):
            resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
            result = {"success": False, "status": "timeout", "message": paused.get("message")}
          else:
            result = runtime_action(state.RUNTIME_REGISTRY, runtime_name, "stopAction")
            if not result.get("success"):
              resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
            else:
              result["message"] = "VLIW jobs drained; Rust runtime stopped and dispatch remains held until /runtime/begin"
      else:
        result = runtime_action(state.RUNTIME_REGISTRY, runtime_name, "stopAction")
      json_response(self, 200 if result.get("success") else 400, result)
      return

    if self.path == "/runtime/restart":
      payload = read_json_body(self)
      runtime_name = normalize_text(payload.get("runtimeName")).lower()
      if not runtime_name:
        json_response(self, 400, {"success": False, "status": "invalid", "message": "runtimeName required"})
        return
      if normalize_text((state.RUNTIME_REGISTRY.get(runtime_name) or {}).get("runtimeMode")).lower() == "rust-vliw-http":
        entry = state.RUNTIME_REGISTRY[runtime_name]
        with runtime_lifecycle_lock(runtime_name):
          try:
            timeout_sec = max(1, float(entry.get("runtimeActionTimeoutSec") or 1800))
          except (TypeError, ValueError):
            timeout_sec = 1800
          paused = pause_runtime_dispatch(runtime_name, timeout_sec)
          if not paused.get("success"):
            resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
            result = {"success": False, "status": "timeout", "message": paused.get("message")}
          else:
            result = runtime_action(state.RUNTIME_REGISTRY, runtime_name, "restartAction")
            if result.get("success"):
              try:
                ensure_runtime_ready(state.RUNTIME_REGISTRY, runtime_name)
                resumed = resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
                result["status"] = "running"
                result["message"] = "Rust VLIW runtime restarted and healthy; queued jobs resumed"
                result["resumedJobs"] = resumed
              except Exception as err:
                result = {"success": False, "status": "unhealthy", "message": normalize_text(err)}
            else:
              resume_runtime_dispatch(runtime_name, state.RUNTIME_REGISTRY)
      json_response(self, 200 if result.get("success") else 400, result)
      return

    json_response(self, 404, {"error": "not found"})

  def log_message(self, _format: str, *_args: Any) -> None:
    return


def housekeeper_server_class(host: str):
  if ":" not in host:
    return ThreadingHTTPServer

  class IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6

    def server_bind(self) -> None:
      self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
      super().server_bind()

  return IPv6ThreadingHTTPServer


def create_housekeeper_server(host: str, port: int) -> ThreadingHTTPServer:
  """Bind each listener with an enlarged backlog, then serve it through bounded slots."""
  server = housekeeper_server_class(host)((host, port), Handler, bind_and_activate=False)
  try:
    # The backlog must be set before listen(), and a default of five drops probe bursts.
    server.request_queue_size = REQUEST_BACKLOG
    server.server_bind()
    server.server_activate()
  except Exception:
    server.server_close()
    raise
  server.request_slots = threading.BoundedSemaphore(MAX_REQUEST_THREADS)
  return server


DEFAULT_PORT = 18886


def parse_server_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--host", default="0.0.0.0")
  parser.add_argument("--also-host", action="append", default=[])
  parser.add_argument("--port", type=int, default=DEFAULT_PORT)
  parser.add_argument("--host-id", default="gpu-housekeeper")
  return parser.parse_args(argv)


DEFAULT_OPEN_FILE_LIMIT = 65536
# Each request costs a thread and a socket. Peers answer slowly under load, so an
# unbounded pool turns a slow peer into thousands of threads and exhausts memory.
MAX_REQUEST_THREADS = 128
# The default listen backlog of 5 drops connections under any burst and turns a
# filtered SYN into a silent retry stall; a modest queue absorbs probe traffic.
REQUEST_BACKLOG = 128


def raise_open_file_limit() -> None:
  """Every client and peer request holds a socket, so the fd ceiling must not be the stock 1024."""
  if resource is None:
    return
  try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
  except (OSError, ValueError) as err:
    print(f"[gpu-housekeeper] could not read open file limit: {normalize_text(err)}", flush=True)
    return
  if hard == resource.RLIM_INFINITY:
    # An unlimited hard ceiling lets us pick a bound high enough for many peers.
    target, new_hard = DEFAULT_OPEN_FILE_LIMIT, hard
  else:
    target, new_hard = int(hard), hard
  if soft != resource.RLIM_INFINITY and soft >= target:
    return
  try:
    resource.setrlimit(resource.RLIMIT_NOFILE, (target, new_hard))
    print(f"[gpu-housekeeper] open file limit raised from {soft} to {target}", flush=True)
  except (OSError, ValueError) as err:
    print(f"[gpu-housekeeper] could not raise open file limit from {soft}: {normalize_text(err)}", flush=True)


def main() -> None:
  args = parse_server_args()

  raise_open_file_limit()
  state.HOST_ID = normalize_text(args.host_id) or "gpu-housekeeper"
  set_startup_status("starting", restored_jobs=0)

  listen_hosts = list(dict.fromkeys([args.host, *args.also_host]))
  servers = []
  try:
    for host in listen_hosts:
      servers.append(create_housekeeper_server(host, args.port))
  except Exception:
    for server in servers:
      server.server_close()
    raise

  listener_threads = []
  try:
    for server in servers:
      listener = threading.Thread(
        target=server.serve_forever,
        name=f"housekeeper-listener-{server.server_address[0]}",
        daemon=True
      )
      listener.start()
      listener_threads.append(listener)

    def initialize_housekeeper() -> None:
      set_startup_status("restoring", phase="loading runtime registry")
      try:
        state.RUNTIME_REGISTRY = load_runtime_registry()
        set_startup_status("restoring", phase="restoring session affinity and snapshots")
        restore_session_affinity_state()
        restore_glimmer_snapshots()
        threading.Thread(
          target=session_affinity_persistence_loop,
          name="gpu-session-affinity-state",
          daemon=True
        ).start()
        if "strata" in state.RUNTIME_REGISTRY:
          try:
            refresh_strata_runtime_status_once(state.RUNTIME_REGISTRY)
          except Exception as err:
            print(f"[gpu-housekeeper] initial Strata status poll failed: {normalize_text(err)}", flush=True)
          state._STRATA_STATUS_CACHE_ENABLED = True
          threading.Thread(
            target=strata_runtime_status_cache_loop,
            args=(state.RUNTIME_REGISTRY,),
            name="gpu-strata-status-cache",
            daemon=True
          ).start()
        set_startup_status("restoring", phase="restoring queued jobs")
        restored_job_ids = restore_persisted_jobs()
        global _metrics_cache
        # Expose peer capability and dispatch immediately; the expensive
        # historical observation scans run after ready in the background so
        # external offload/recovery never waits for local metrics warming.
        _metrics_cache = MetricsCache(pya_loading_dir())
        set_startup_status("restoring", phase="starting background loops")
        threading.Thread(
          target=ollama_gpu_watchdog_loop,
          args=(state.RUNTIME_REGISTRY,),
          name="ollama-gpu-residency-watchdog",
          daemon=True
        ).start()
        threading.Thread(
          target=idle_runtime_reaper_loop,
          args=(state.RUNTIME_REGISTRY,),
          name="gpu-idle-runtime-reaper",
          daemon=True
        ).start()
        threading.Thread(
          target=peer_health_monitor_loop,
          name="gpu-peer-health-monitor",
          daemon=True
        ).start()
        threading.Thread(
          target=forwarded_job_watchdog_loop,
          name="gpu-forwarded-job-watchdog",
          daemon=True
        ).start()
        threading.Thread(
          target=stalled_job_watchdog_loop,
          name="gpu-stalled-job-watchdog",
          daemon=True
        ).start()
        threading.Thread(
          target=strata_cache_metrics_loop,
          args=(state.RUNTIME_REGISTRY,),
          name="gpu-strata-cache-metrics",
          daemon=True
        ).start()
        threading.Thread(
          target=latency_guideline_loop,
          name="gpu-latency-guideline",
          daemon=True
        ).start()
        for remote_job_id in restored_job_ids:
          start_registered_job(remote_job_id, state.RUNTIME_REGISTRY)
        set_startup_status("ready", restored_jobs=len(minimal_jobs()))

        def warm_startup_observations() -> None:
          try:
            backfill_call_observations_from_durable_jobs()
          except Exception as err:
            print(f"[gpu-housekeeper] call-observation backfill failed: {normalize_text(err)}", flush=True)
          try:
            _metrics_cache.refresh()
            invalidate_routing_estimate_snapshot()
          except Exception as err:
            print(f"[gpu-housekeeper] startup metrics warm failed: {normalize_text(err)}", flush=True)
          threading.Thread(target=_metrics_cache.reconcile, name="metrics-refresh", daemon=True).start()

        threading.Thread(
          target=warm_startup_observations,
          name="gpu-startup-observations",
          daemon=True
        ).start()
        ollama_entry = state.RUNTIME_REGISTRY.get("ollama") or {}
        if normalize_text(ollama_entry.get("runtimeMode")).lower() == "native-ollama":
          threading.Thread(
            target=ensure_runtime_ready,
            args=(state.RUNTIME_REGISTRY, "ollama"),
            name="gpu-housekeeper-native-ollama-startup",
            daemon=True
          ).start()
      except Exception as err:
        message = normalize_text(err) or "unknown startup error"
        set_startup_status("failed", error=message)
        print(f"[gpu-housekeeper] startup failed: {message}", flush=True)

    threading.Thread(
      target=initialize_housekeeper,
      name="gpu-housekeeper-startup-restore",
      daemon=True
    ).start()
    listener_threads[0].join()
  finally:
    for server in servers:
      server.shutdown()
      server.server_close()


if __name__ == "__main__":
  main()
