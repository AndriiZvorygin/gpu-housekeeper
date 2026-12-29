"""Shared mutable state for the GPU housekeeper.

This module owns every module-level global that more than one part of
server.py reads or mutates: job/profile stores, locks, device gates,
caches, and the four flags that are rebound by `global` statements
(_DISPATCH_PAUSED, _RUNNING_JOB_ID, _LAST_QUEUE_OVER_SOFT_CAP,
_STRATA_STATUS_CACHE_ENABLED). server.py imports the mutable containers
by name (same objects, so mutation through either name is visible) and
addresses the rebound flags as state.<name> so reassignment is seen
everywhere. Keep this module dependency-free except for the standard
library and housekeeper_policy.
"""

import subprocess
import threading
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from housekeeper_policy import normalize_text


_JOBS: Dict[str, Dict[str, Any]] = {}
_JOB_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_JOB_REHOME_EVENTS: Dict[str, threading.Event] = {}
_JOB_REHOME_TARGETS: Dict[str, Dict[str, Any]] = {}
# Host ids a latency-guideline rehome recently failed to forward to, mapped to
# a monotonic expiry. Keeps the sweep from retrying a rejecting peer every
# interval and lets a job with no other idle peer reach external overflow.
_JOB_REHOME_FAILED_TARGETS: Dict[str, Dict[str, float]] = {}
_LATENCY_GUIDELINE_STATS: Dict[str, int] = {"requested": 0, "rehomed": 0, "failed": 0}
_JOB_STATUS_EVENTS: Dict[str, threading.Event] = {}
# Forwarded proxies still awaiting a terminal peer status. Polling iterates this
# set instead of every job, so completed records cannot stay "running" unobserved.
_ACTIVE_FORWARDED_JOB_IDS: set = set()
_PROFILES: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_PEER_ROUTE_LOCK = threading.RLock()
_PEER_ROUTE_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="gpu-peer-route")
_PEER_ROUTE_CACHE: Dict[tuple, Dict[str, Any]] = {}
# Exact Qwen4 model each peer advertised on its last successful probe, keyed by host.
_PEER_QWEN4_MODELS: Dict[str, str] = {}
_PEER_QWEN4_MODELS_LOCK = threading.Lock()
_PEER_ROUTE_INFLIGHT: Dict[tuple, Any] = {}
_PEER_ROUTE_STATS = {"cacheHits": 0, "probeDeferrals": 0, "completedProbes": 0}
_QWEN4_ROUTE_LOCK = threading.RLock()
_QWEN4_ROUTE_RESERVATIONS: Dict[str, list[float]] = {}
_QWEN4_ROUTE_RESERVATION_SEC = 5.0
_GLIMMER_ROUTE_LOCK = threading.RLock()
_GLIMMER_ROUTE_RESERVATIONS: Dict[str, list[float]] = {}
_GLIMMER_ROUTE_RESERVATION_SEC = 5.0
_GLIMMER_SNAPSHOTS: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_GLIMMER_SNAPSHOT_PERSIST_LOCK = threading.Lock()
_GLIMMER_SNAPSHOT_TTL_SEC = 24 * 60 * 60
_GLIMMER_SNAPSHOT_MAX_ENTRIES = 8
# runtimeName -> affinity id of the last successfully executed job.
_GLIMMER_SNAPSHOT_LAST_SESSION: Dict[str, str] = {}
_GLIMMER_SNAPSHOT_STATE_ROOT = "gpu housekeeper glimmer snapshots"
_SESSION_AFFINITY: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_SESSION_AFFINITY_PERSIST_EVENT = threading.Event()
_SESSION_AFFINITY_PERSIST_LOCK = threading.Lock()
_SESSION_AFFINITY_TTL_SEC = 24 * 60 * 60
_SESSION_AFFINITY_MAX_ENTRIES = 1024
_PEER_ROUTE_CACHE_TTL_SEC = 1.0
_PEER_ROUTE_WAIT_SEC = 0.075
# ComfyUI peer routes need a snapshot + capacity preview round trip; 75ms
# misses an idle peer behind the macstudio tunnel and strands the job locally.
_COMFYUI_PEER_ROUTE_WAIT_SEC = 1.5
# Give a cold Qwen4 peer probe time to finish its snapshot and capacity preview.
_QWEN4_PEER_ROUTE_WAIT_SEC = 0.75
_QWEN4_BUSY_PEER_ROUTE_WAIT_SEC = 0.75
_PEER_ROUTE_MAX_INFLIGHT = 128
# Transient no-route states (peer probes still in flight) resolve as the async
# probe lands and fills the route cache; submissions wait this long, bounded,
# before reporting retryable instead of failing the turn outright. Keep the
# budget below the client's 30s /submit timeout.
_ROUTE_RETRY_BUDGET_SEC = 10.0
_ROUTE_RETRY_INTERVAL_SEC = 0.25
_LATENCY_LOCK = threading.Lock()
_LATENCY_OBSERVATIONS = deque(maxlen=1024)

_STARTUP_LOCK = threading.Lock()
_STARTUP_STATUS: Dict[str, Any] = {
  "state": "ready",
  "ready": True,
  "restoredJobs": 0,
  "phase": "",
  "error": ""
}
_JOB_CONTEXT = threading.local()

# Kept for compatibility with older imports; device locks below are the
# execution boundary used by the current housekeeper.
_EXECUTION_LOCK = threading.Lock()
_SUBMISSION_LOCK = threading.Lock()
_DISPATCH_PAUSED = False
_RUNNING_JOB_ID: Optional[str] = None
_RUNNING_JOB_IDS: Dict[str, set] = {}
_RUNTIME_ACTIVITY: Dict[str, Dict[str, Any]] = {}
_LAST_QUEUE_OVER_SOFT_CAP = False
_NATIVE_RUNTIME_PROCESSES: Dict[str, subprocess.Popen] = {}
_NATIVE_RUNTIME_LOCK = threading.Lock()
_RUNTIME_PAUSED: set[str] = set()
_RUNTIME_PAUSE_EVENTS: Dict[str, threading.Event] = {}
_STARTED_JOB_IDS: set[str] = set()
_RUNTIME_LIFECYCLE_LOCKS: Dict[str, threading.Lock] = {}
_OLLAMA_MODEL_CATALOG_CACHE: Dict[str, Any] = {
  "observedAt": 0.0,
  "available": False,
  "models": [],
  "error": "not observed"
}
_STRATA_MODEL_CATALOG_CACHE: Dict[str, Any] = {
  "observedAt": 0.0,
  "available": False,
  "models": [],
  "error": "not observed"
}
_COMFYUI_MODEL_CATALOG_CACHE: Dict[str, Any] = {
  "observedAt": 0.0,
  "available": False,
  "models": {},
  "error": "not observed"
}
_STRATA_CACHE_METRICS_LOCK = threading.Lock()
_STRATA_CACHE_METRICS: Dict[str, Any] = {
  "available": False,
  "observedAt": "",
  "conversationCache": None,
  "error": "not sampled"
}
_STRATA_STATUS_CACHE_LOCK = threading.Lock()
_STRATA_STATUS_CACHE: Dict[str, Any] = {"observedAt": 0.0, "status": None}
_STRATA_STATUS_CACHE_ENABLED = False
_STRATA_STATUS_REFRESH_EVENT = threading.Event()
_STRATA_STATUS_CACHE_TTL_SEC = 2.0
_STRATA_STATUS_CACHE_STALE_SEC = 5.0
_ROUTING_ESTIMATE_CACHE_LOCK = threading.Lock()
_ROUTING_ESTIMATE_CACHE: Dict[str, Dict[str, Any]] = {}
_ROUTING_ESTIMATE_CACHE_TTL_SEC = 5.0
_PEER_HEALTH: Dict[str, Dict[str, Any]] = {}
# Peers learned from other peers' federation advertisements. The configured
# GPU_HOUSEKEEPER_PEERS list is only a seed/hint; this map lets the fleet mesh
# itself without every host naming every other host upfront.
_DISCOVERED_PEERS: Dict[str, str] = {}
_DISCOVERED_PEERS_LOCK = threading.RLock()

DEFAULT_OLLAMA_MODEL_STORE_PATH = "/root/.ollama"
DEFAULT_OLLAMA_GPU_STARTUP_GRACE_SECONDS = 60
DEFAULT_OLLAMA_MIN_GPU_MODEL_FRACTION = 0.99
DEFAULT_OLLAMA_GPU_WATCHDOG_INTERVAL_SECONDS = 300
MAX_VLIW_PACK_BYTES = 0xFFFF_FFFF
MAX_PYAC_UPLOAD_BYTES = MAX_VLIW_PACK_BYTES + 64 * 1024 + 64
VLIW_PACK_HEADER_BYTES = 32
VLIW_PACK_CODELET_BYTES = 32
OLLAMA_VRAM_DEFAULT_WEIGHT_HEADROOM = 1.20
OLLAMA_VRAM_DEFAULT_FIXED_HEADROOM_MB = 512
OLLAMA_VRAM_DEFAULT_PER_4K_CONTEXT_MB = 512
OLLAMA_VRAM_NVIDIA_WEIGHT_HEADROOM = 1.10
OLLAMA_VRAM_NVIDIA_FIXED_HEADROOM_MB = 256
OLLAMA_VRAM_NVIDIA_PER_4K_CONTEXT_MB = 160
OLLAMA_VRAM_CONTEXT_BASE_TOKENS = 4096
OLLAMA_MODEL_PULL_DISK_BUFFER_RATIO = 0.25
OLLAMA_MODEL_PULL_MIN_DISK_BUFFER_MB = 1024
OLLAMA_MODEL_PULL_DEFAULT_RAM_REQUIRED_MB = 2048
DEFAULT_PYA_LOADING_DIR = "/var/lib/pyash/gpu-housekeeper"
MODEL_LOADING_OBSERVATION_ROOT = "gpu runtime loading observation"
MODEL_CALL_OBSERVATION_ROOT = "gpu runtime call observation"
QUEUE_OBSERVATION_ROOT = "gpu housekeeper queue observation"
JOB_RECORD_ROOT = "gpu housekeeper durable job"
ROUTING_CONFIG_ROOT = "gpu housekeeper routing configuration"
SESSION_AFFINITY_STATE_ROOT = "gpu housekeeper session affinity state"
DEFAULT_SOFT_QUEUE_CAP = 500
# Call/queue observations must survive a full 24h usage window. At fleet
# rates 500 files span only ~100 minutes, which froze "Usage 24h" at
# ~500 jobs per host; 20,000 files cover ~2.8 days at ~300 calls/hour.
METRIC_OBSERVATION_RETENTION = 20_000
DEFAULT_LLAMACPP_MODEL_ID = "jakeatx/Swift-Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF"
LEGACY_LLAMACPP_MODEL_IDS = {"jakeatx-coding"}


DEFAULT_RUNTIME_REGISTRY = {
  "ollama": {
    "runtimeName": "ollama",
    "containerName": "ollama",
    "defaultContextLength": 32768,
    "gpuExpected": True,
    "beginAction": ["start", "ollama"],
    "stopAction": ["stop", "ollama"],
    "restartAction": ["restart", "ollama"],
    "activityProbe": "ollama-access-log",
    "dischargeKind": "ollama",
    "concurrencySafe": False,
    "modelStorePath": DEFAULT_OLLAMA_MODEL_STORE_PATH
  },
  "comfyui": {
    "runtimeName": "comfyui",
    "containerName": "comfyui",
    "gpuExpected": True,
    "beginAction": ["start", "comfyui"],
    "stopAction": ["stop", "comfyui"],
    "restartAction": ["restart", "comfyui"],
    "activityProbe": "comfyui-queue",
    "dischargeKind": "comfyui",
    "concurrencySafe": False
  },
  "katago": {
    "runtimeName": "katago",
    "containerName": "katago",
    "gpuExpected": True,
    "beginAction": ["start", "katago"],
    "stopAction": ["stop", "katago"],
    "restartAction": ["restart", "katago"],
    "activityProbe": "provider-owned",
    "dischargeKind": "",
    "concurrencySafe": False
  },
  "huggingface": {
    "runtimeName": "huggingface",
    "containerName": "criterion-huggingface",
    "gpuExpected": True,
    "beginAction": ["start", "criterion-huggingface"],
    "stopAction": ["stop", "criterion-huggingface"],
    "restartAction": ["restart", "criterion-huggingface"],
    "activityProbe": "provider-owned",
    "dischargeKind": "huggingface",
    "concurrencySafe": False
  },
  "vliw": {
    "runtimeName": "vliw",
    "containerName": "pyac-vliw-runtime",
    "runtimeMode": "rust-vliw-http",
    "runtimeUrl": "http://pyac-vliw-runtime:18887",
    "gpuExpected": True,
    "deviceId": "",
    "minimumVramRequiredMb": 64,
    "runtimeReadyTimeoutSec": 90,
    "runtimeActionTimeoutSec": 1800,
    "beginAction": ["start", "pyac-vliw-runtime"],
    "stopAction": ["stop", "pyac-vliw-runtime"],
    "restartAction": ["restart", "pyac-vliw-runtime"],
    "activityProbe": "housekeeper-vliw",
    "dischargeKind": "vliw",
    "concurrencySafe": False
  }
}

# Server identity set by main() at startup. Kept in state (not on the
# Handler class) so any module can read them without importing server.
HOST_ID: str = "gpu-housekeeper"
RUNTIME_REGISTRY: Dict[str, Any] = DEFAULT_RUNTIME_REGISTRY



class PeerRequestError(RuntimeError):
  def __init__(self, message: str, *, status_code: Optional[int] = None, retryable: bool = False) -> None:
    super().__init__(message)
    self.status_code = status_code
    self.retryable = retryable



class CancelledJobError(RuntimeError):
  pass


class RuntimePausedError(RuntimeError):
  pass


class RehomeRequestedError(RuntimeError):
  pass


def parse_job_priority(value: Any) -> int:
  if isinstance(value, bool):
    raise ValueError("priority must be an integer")
  if isinstance(value, int):
    parsed = value
  elif isinstance(value, str) and value.strip():
    try:
      parsed = int(value.strip())
    except ValueError as err:
      raise ValueError("priority must be an integer") from err
  else:
    raise ValueError("priority must be an integer")
  return max(-100_000, min(100_000, parsed))


def job_priority(job: Dict[str, Any]) -> int:
  try:
    return parse_job_priority(job.get("priority", 0))
  except ValueError:
    return 0


class DeviceExecutionGate:
  """Shared/exclusive admission for one physical device."""

  def __init__(self) -> None:
    self.condition = threading.Condition()
    self.shared = 0
    self.shared_vram_mb = 0
    self.exclusive = False
    self.waiters: Dict[str, Dict[str, Any]] = {}
    self.next_waiter_order = 0

  def acquire(
    self,
    shared: bool,
    vram_required_mb: int = 0,
    can_share=None,
    cancel_event=None,
    pause_event=None,
    rehome_event=None,
    waiter_id: str = "",
    priority: int = 0,
    submitted_at: str = ""
  ) -> None:
    key = normalize_text(waiter_id) or f"thread-{threading.get_ident()}"
    with self.condition:
      waiter = self.waiters.get(key)
      if waiter is None:
        self.next_waiter_order += 1
        waiter = {
          "priority": int(priority),
          "submittedAt": normalize_text(submitted_at),
          "order": self.next_waiter_order,
          "active": True
        }
        self.waiters[key] = waiter
      else:
        waiter["priority"] = int(priority)
        waiter["active"] = True

      def remove_waiter() -> None:
        if self.waiters.pop(key, None) is not None:
          self.condition.notify_all()

      def is_first_waiter() -> bool:
        if not self.waiters:
          return False
        first = min(
          self.waiters.items(),
          key=lambda item: (
            -int(item[1].get("priority") or 0),
            normalize_text(item[1].get("submittedAt")),
            int(item[1].get("order") or 0),
            item[0]
          )
        )[0]
        return first == key

      def can_acquire() -> bool:
        if shared:
          return not self.exclusive and not (
            self.shared > 0
            and can_share is not None
            and not can_share(self.shared_vram_mb)
          )
        return not self.exclusive and not self.shared

      while True:
        if cancel_event is not None and cancel_event.is_set():
          remove_waiter()
          raise CancelledJobError("job cancelled while waiting for GPU capacity")
        if pause_event is not None and pause_event.is_set():
          remove_waiter()
          raise RuntimePausedError("runtime dispatch paused for maintenance")
        if rehome_event is not None and rehome_event.is_set():
          remove_waiter()
          raise RehomeRequestedError("job rehomed to another host while waiting for GPU capacity")
        if is_first_waiter() and can_acquire():
          remove_waiter()
          if shared:
            self.shared += 1
            self.shared_vram_mb += max(0, int(vram_required_mb or 0))
          else:
            self.exclusive = True
          self.condition.notify_all()
          return
        self.condition.wait(timeout=0.1)

  def enqueue_waiter(self, waiter_id: str, priority: int, submitted_at: str = "") -> None:
    key = normalize_text(waiter_id)
    with self.condition:
      waiter = self.waiters.get(key)
      if waiter is None:
        self.next_waiter_order += 1
        self.waiters[key] = {
          "priority": int(priority),
          "submittedAt": normalize_text(submitted_at),
          "order": self.next_waiter_order,
          "active": False
        }
      else:
        waiter["priority"] = int(priority)
      self.condition.notify_all()

  def update_waiter_priority(self, waiter_id: str, priority: int) -> None:
    key = normalize_text(waiter_id)
    with self.condition:
      waiter = self.waiters.get(key)
      if waiter is not None:
        if int(priority) <= 0 and not waiter.get("active"):
          self.waiters.pop(key, None)
        else:
          waiter["priority"] = int(priority)
        self.condition.notify_all()

  def remove_waiter(self, waiter_id: str) -> None:
    key = normalize_text(waiter_id)
    with self.condition:
      if self.waiters.pop(key, None) is not None:
        self.condition.notify_all()

  def release(self, shared: bool, vram_required_mb: int = 0) -> None:
    with self.condition:
      if shared:
        self.shared = max(0, self.shared - 1)
        self.shared_vram_mb = max(0, self.shared_vram_mb - max(0, int(vram_required_mb or 0)))
      else:
        self.exclusive = False
      self.condition.notify_all()

  def try_acquire_exclusive(self) -> bool:
    """Acquire the device only when no managed job is using it."""
    with self.condition:
      if self.exclusive or self.shared:
        return False
      self.exclusive = True
      return True


_EXECUTION_GATES: Dict[str, DeviceExecutionGate] = {}
