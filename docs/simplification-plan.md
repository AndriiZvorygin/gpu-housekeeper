# GPU Housekeeper simplification plan

Status as of 2026-12-22: **Phase 1 done. Phases 2–4 not started.**

The housekeeper works (449 tests green, live fleet on mriczo, macstudio,
swac) and this plan is about reducing blast radius, not fixing behavior.
No phase changes behavior: extractions are pure moves, pruning only
removes paths proven unused, and every step keeps the full test suite
green before deployment.

## Current state (measured 2026-12-22)

| Item | Size |
|---|---|
| `service/server.py` | 12,844 lines, 516 KB, 323 top-level functions |
| `service/server_test.py` | 10,092 lines, 449 tests |
| `service/housekeeper_policy/` | 574 lines total (models 346, routing 139, metrics 89) — well factored, leave alone |
| Other modules | pyac_wire 254, kubernetes_runtime 268, strata_context_* 336 |

`server.py` is a monolith containing: global state (`_JOBS`, `_PROFILES`,
`_LOCK`, `_JOB_CONTEXT`, `_DISPATCH_PAUSED`), admission/routing glue,
durable queue, peer forwarding, runtime lifecycle and status parsing,
13 `execute_*` runtime executors, job execution plumbing, the HTTP
`Handler`, and `main()`.

Deployment: this repo (`github:AndriiZvorygin/gpu-housekeeper`) is the
single source of truth. mriczo runs it in Docker; macstudio runs a
native copy under `/Library/LaunchDaemons` kept in sync by
`command/sync-macstudio.sh`; swac uses `service/compose.swac.yaml`.

## Phase 1 — kill copy drift ✅ done 2026-12-22

- Ported the chat role-normalization fix to this repo (449 tests green).
- `command/sync-macstudio.sh`: refuses unless the macstudio queue is
  idle, backs up `server.py` + `housekeeper_policy/` +
  `comfyui_templates/`, copies all three atomically, restarts the
  LaunchDaemon, verifies health. server.py imports the policy package,
  so partial syncs crash on import — sync is all-or-nothing.

## Phase 2 — split the monolith (not started)

Extract `server.py` into modules, one extraction at a time, each a pure
move with the full suite green before the next. `server.py` becomes a
thin entry point that imports the modules and runs `main()`.

Target layout (under `service/`):

- `state.py` — `_JOBS`, `_PROFILES`, `_LOCK`, `_JOB_CONTEXT`,
  `_DISPATCH_PAUSED`, `DeviceExecutionGate`, exceptions.
- `http_handlers.py` — the `Handler` class (lines 11992–12730) and
  request helpers.
- `admission.py` — job validation, capacity/admission, routing glue,
  `local_execution_slot_busy`, `shared_vram_can_admit`.
- `runtime_lifecycle.py` — `parse_runtime_status`, `ensure_runtime_ready`,
  begin/discharge, runtime registry loading.
- `queue.py` — durable queue, `queue_view`, job persistence.
- `peers.py` — peer forwarding, `peer_request_json`, rehome.
- `executors/` — one module per runtime, moved from the current
  `execute_*` functions: `llama_cpp.py`, `strata.py`, `ollama.py`,
  `glimmer.py`, `qwen4_fast.py`, `huggingface.py`, `katago.py`,
  `comfyui.py`, `vliw.py`, plus `execute_job` dispatch.
- `openai_compat.py` — `/v1` handlers, `openai_alias_route`,
  `openai_model_catalog`, streaming.

Rules: no logic changes during extraction; shared state lives in
`state.py` and is imported, never duplicated; tests import the new
module paths; deploy via the Docker rebuild (mriczo) and
`sync-macstudio.sh` after the phase, not after every extraction.

## Phase 3 — prune dead paths after audit (not started)

Only after the audit proves a path unused by any host or client:

- `execute_strata_job` / `strata-chat` / `qwen4` alias — no host
  currently runs a strata runtime, but the alias still routes to
  strata-chat. Audit first: check every host's registry and any
  client that still submits `qwen4`.
- `execute_qwen4_fast_job` / `qwen4_fast` — 82 references; unclear
  liveness. Audit registries and clients before touching.
- `strata_context_agent.py`, `strata_context_helper.py`,
  `strata_context_client.py` — strata context control; remove only
  if the strata runtime itself is confirmed retired everywhere.

Pruning is a behavior change by definition, so each removal gets its
own commit, its own test run, and a fleet check before deploy.

## Phase 4 — apple0 sharing decision (pending user choice)

Macstudio's registry marks llama.cpp `exclusiveHostGpu: true` and all
runtimes `concurrencySafe: false`, so apple0 is effectively
single-tenant (confirmed live: comfyui-draw rejected with "GPU
reserved by llama.cpp runtime (running)"). This is plausibly justified
at `-c 262144` (registry estimates 38.9 GB minimum of a 49 GB budget).
Options: keep exclusive at 262k; share at lower context (flip flags,
declare VRAM on comfyui jobs); or let only ollama embeddings share.
Decide before any registry change — the parallelism skill forbids
flipping `concurrencySafe` just for throughput.

## Guardrails for all phases

- Full suite green (`python3 -m unittest discover -s service -p
  '*_test.py'`) before every commit and every deploy.
- Never deploy while a host's queue is active; never force a restart,
  clear durable state, or unload models manually.
- One commit per extraction or removal; keep the pyash copy in sync
  with this repo (`command/push_all.sh` from pyash).
- Backups before every macstudio sync (the script does this).
