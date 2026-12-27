![GPU Housekeeper](icon.png)

# GPU Housekeeper

**One GPU or many. Let your AI applications share them.**

Running Ollama, llama.cpp, ComfyUI and AI coding agents on the same
hardware? GPU Housekeeper is a host-side GPU resource manager: it records
GPU duties, checks real device capacity, queues competing work, manages
model residency, and routes jobs across your machines. No cloud account,
no Kubernetes, no changes to your models. Standard-library Python, Apache
2.0.

```text
       coding agents      image generation
             │                   │
             └─────────┬─────────┘
                       ▼
              GPU Housekeeper
           queue · route · admit
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
       RTX 3090     RTX 3060    Mac Studio
        24 GB        12 GB      unified RAM
          │            │            │
        glimmer       qwen4        qwen4
        comfyui       ollama       comfyui
```

## Who it's for

- **People running local models across more than one GPU host.** The entry
  Housekeeper queues work and forwards it to the idle or fastest peer, so
  a second host is capacity, not a second manual job queue.
- **Agents and automation that submit GPU work programmatically.** One HTTP
  API (`/submit`, `/job/...`, `/v1`) instead of remembering which container
  is up, which model is loaded, and whether the GPU has room.
- **Operators of several runtime kinds on one GPU.** Ollama, llama.cpp,
  ComfyUI and others share one admission decision instead of fighting over
  VRAM independently.
- **Small research labs and homelabs** sharing a handful of consumer GPUs.

## Why it helps

- **Admission before execution.** A job is only started when the estimated
  VRAM (model size, context, runtime overhead) fits what the device actually
  reports free — oversubscription is rejected at submit time instead of
  crashing a resident model mid-run.
- **One queue, best host.** The `llm` pool is idle-first across hosts: a
  configured route priority wins among idle hosts, then a warm idle entry
  host beats peers, then destinations are tiered Glimmer > Qwen4 family
  with expected-finish time (or measured throughput after three samples)
  deciding within a tier. Ollama is never a generic-pool destination —
  it is used only when a caller specifically requests an Ollama job
  or model (a warm Ollama model cannot win merely because a
  Glimmer/Qwen4 host is busy), and embedding-only Ollama models are
  never chat candidates.
- **Runtimes managed for you.** The Housekeeper starts, stops and restarts
  registered containers and keeps warm models loaded, so a client never has
  to babysit container state.
- **Deterministic decisions.** Admission, routing and pruning decisions are
  deterministic. The only inference the Housekeeper itself ever runs is a
  local context-compaction summary for an oversized conversation (see below),
  submitted through the same admission path as any client job.

## Runtimes

First-class job kinds, all through the same queue and admission path:

| Runtime | Job kinds | Notes |
| --- | --- | --- |
| llama.cpp | `llama.cpp-chat` | OpenAI-compatible chat; hosts the Qwen4-family and Glimmer chat destinations in the author's fleet |
| Glimmer | `glimmer-chat` | Muse Glimmer 30B (llama.cpp-openai); first tier of the `llm` pool when no route priority is configured |
| Strata | `strata-chat` | Qwen4-family serving with context-length management |
| Ollama | `ollama-generate`, `ollama-chat`, `ollama-ensure-model` | Built-in default; admission calibrated against live VRAM readings |
| ComfyUI | `comfyui-draw`, `comfyui-say`, `comfyui-hear`, `comfyui-prompt` | Image/audio generation and prompt jobs |
| Hugging Face | `huggingface-generate` | Built-in default |
| Katago | `katago-analyze`, `katago-begin`, `katago-discharge`, `katago-restart`, `katago-status` | Go engine management |
| PyAC VLIW | `vliw-*` | Compiled `.pya` packs, submitted as authenticated uploads |
| Generic pool | `llm-chat` | Capability-aware, idle-first pool across Glimmer and Qwen4 destinations (route priority, then warm entry host, then tiers; Ollama only when specifically requested) |

The `qwen4` and `llm` model aliases in the DSH plugin
([dsh-gpu-housekeeper](https://github.com/AndriiZvorygin/dsh-gpu-housekeeper))
route through these kinds.

### Betelgeuse Glimmer (12 GB SM86 hosts)

On a 12 GB RTX 3060 (SM86), Glimmer runs as the Betelgeuse
[packed MT12 / DFlash-2 build](https://github.com/Betelgeuse-AI/Betelgeuse)
instead of the stock llama.cpp image: FQ4-G256 weights, host-backed
BasinKV KV cache, 256K context in the `agent` profile, and text/tools
only (no vision projector). Register it under the same `glimmer`
runtime name as the stock build, host-locally, so routing, admission,
and the `llm` pool fallback behavior are unchanged; only the container,
model ID, and capability set differ:

1. Install Betelgeuse v0.10.1 (CUDA 13) with its installer and download
   the `Muse-Glimmer-1.5-30B-Betelgeuse-GGUF` target plus the
   `Muse-Glimmer-DFlash-mix.gguf` draft. `bel-server` needs glibc
   ≥ 2.38, so on Debian 12 / Ubuntu 22.04 hosts it runs in the
   `betelgeuse-glimmer` compose service (CUDA 13 / Ubuntu 24.04, install
   and models bind-mounted read-only), not natively.
2. Set `GPU_HOUSEKEEPER_BETELGEUSE_DIR` and
   `GPU_HOUSEKEEPER_BETELGEUSE_MODEL_DIR` in `service/.env`, plus a
   `glimmer` registry entry with `containerName: betelgeuse-glimmer`,
   `minimumVramRequiredMb: 11600` (the startup idle-device guard),
   `llmCapabilities: ["text", "tools"]`, and `keepWarm: false` (see
   `.env.example`). Deploying with `command/begin.sh` creates the
   container without starting it; Housekeeper owns start/stop.
3. A Glimmer job on a shared GPU discharges the incumbent runtime
   (Qwen4) through capacity admission, starts Betelgeuse, and discharges
   it again after the idle grace. Jobs submitted without a
   `jobSpec.resourceRequest.vramRequiredMb` skip capacity admission, so
   callers must declare one (the DSH adapter always does).

## How it compares

| Tool | Primary purpose |
| --- | --- |
| Ollama | local model serving |
| llama.cpp | efficient inference |
| LiteLLM | LLM API gateway and routing |
| llama-swap | on-demand model swapping |
| Kubernetes | general container orchestration |
| **GPU Housekeeper** | coordinating GPU resources across different AI runtimes and hosts |

## Quick start (single host)

Requirements: Docker with NVIDIA GPU support (NVIDIA Container Toolkit),
plus one chat runtime — Ollama or llama.cpp. The Housekeeper manages the
runtime containers; you do not need a GPU-aware model server of your own.

### 1. Configure

```bash
cp .env.example service/.env
# edit service/.env: set GPU_HOUSEKEEPER_HOST_ID (command/begin.sh derives
# it from the hostname if left unset) and the runtime URL for your variant.
# begin.sh reads service/.env, not a root .env.
```

### 2. Deploy

Use `command/begin.sh` — it is the canonical deploy path. Besides
`docker compose up --build`, it derives the host IPv6 `/80` from the
Docker bridge, migrates the Compose network when it drifts, and refuses
a migration unless the running queue is verifiable and idle.

```bash
command/begin.sh
docker ps --filter name=^gpu-housekeeper$   # should become healthy
curl -sS http://127.0.0.1:18886/health
```

`docker compose up -d --build` also works for a first boot, but skips
the network and queue guards; use `begin.sh` for redeploys.

### Prebuilt image

The Housekeeper service itself is published as
[`liberit/gpu-housekeeper`](https://hub.docker.com/r/liberit/gpu-housekeeper)
(`v1.0.0` and `latest`, built from the tagged release by CI). For a first
boot you can run it directly:

```bash
docker run --rm -p 18886:18886 liberit/gpu-housekeeper:v1.0.0
```

The runtime containers (Ollama, llama.cpp, …) are still started and managed
by the Housekeeper from your compose setup, so the published image replaces
only the service build — `begin.sh` remains the canonical deploy path.

### 3. Install a model first

The Housekeeper does not download models by default. Install one in
your runtime before submitting jobs:

- **Ollama only:** `ollama pull qwen3.5:9b` (any chat model works).
  Set `GPU_HOUSEKEEPER_OLLAMA_DOCKER_NETWORK` to the Docker network
  your Ollama container is on and `OLLAMA_RUNTIME_URL=http://ollama:11434`.
- **llama.cpp only:** run a llama.cpp OpenAI-compatible server
  container (image `ghcr.io/ggml-org/llama.cpp:server-cuda`) with a
  GGUF mounted, and set the `GPU_HOUSEKEEPER_LLAMACPP_*` values in
  `.env` (runtime URL, model id, container name, VRAM floor).

To let the Housekeeper fetch models instead, opt in explicitly: set
`GPU_HOUSEKEEPER_ALLOW_MODEL_PULL=true` and an exact-tag
`GPU_HOUSEKEEPER_MODEL_ALLOWLIST` (for example `qwen3.5:9b`), then
submit an `ollama-ensure-model` job. It pulls only allowlisted tags.

### Managed runtime images (Glimmer / Qwen4)

Only the Housekeeper service image is published (see "Prebuilt image"
above). The managed model runtimes are built or staged locally:

- **Glimmer** — the `glimmer` service builds
  [`container/glimmer`](https://github.com/AndriiZvorygin/pyash/tree/dev/container/glimmer)
  from the Pyash superproject: a llama.cpp build pinned at the revision
  that first shipped Muse Glimmer 1.5 (text + vision), on CUDA 12.8 /
  Ubuntu 22.04. The default build context (`../../glimmer`) resolves
  only when this repo is checked out inside Pyash; for a standalone
  checkout, set `GPU_HOUSEKEEPER_GLIMMER_CONTEXT` to a clone of that
  directory. The image is never published to a registry — build it
  locally with `command/begin.sh` or `docker compose --profile
  managed-runtimes up --build glimmer`.
- **Qwen4 (llamampere)** — there is no Qwen4 container. The
  `llamampere-qwen4` service runs the Housekeeper image with an upstream
  llamampere release directory bind-mounted read-only at
  `/opt/llamampere`. Extract a llamampere server release (for example
  `llamampere-v0.9.0.5-linux-x86_64-cuda12-server`), point
  `GPU_HOUSEKEEPER_LLAMACPP_RUNTIME_DIR` at the extracted directory, and
  use `service/compose.swac.yaml` as a worked example for the model
  flags and VRAM floor.

### 4. Submit a job

```bash
python3 examples/submit_job.py --model my-model.gguf "Say hello in one sentence."
```

Or use the OpenAI-compatible endpoints:

- `POST /v1/chat/completions` — models `llm` (generic idle-first pool),
  `qwen4` / `qwen4-<host>` (Qwen4 family), `glimmer`, and the
  local llama.cpp model id when enabled
- `POST /v1/embeddings`
- `GET /v1/models` — everything this Housekeeper advertises

The `/v1` endpoints require a bearer token when
`GPU_HOUSEKEEPER_OPENAI_API_KEY` is set. Other Housekeeper routes
(`/submit`, `/job/...`, `/snapshot`, `/queue`, `/runtime/...`) are
unauthenticated: keep the service on loopback or a trusted private /
overlay network and restrict inbound access with the host firewall. Do not
publish it to the public internet.

### 5. Any host is the fleet's front door

Every host accepts every job kind; the Housekeeper that receives a
request forwards it to whichever host can run it soonest (idle-first,
then VRAM-fit, then queue depth). You never need to know which machine
has a model resident or a ComfyUI graph installed. For example, a
ComfyUI image job submitted to a host without ComfyUI:

```bash
curl -s http://host-without-comfyui:18886/submit \
  -H "Content-Type: application/json" \
  -d @examples/submit-comfyui-draw.json
```

```json
{
  "handleId": "img-1",
  "runtimeName": "comfyui",
  "profileName": "comfyui-draw",
  "jobSpec": {
    "kind": "comfyui-draw",
    "prompt": {
      "positive": "a red kite against a clear sky",
      "width": 768,
      "height": 432,
      "steps": 8,
      "seed": 42
    }
  }
}
```

The response carries the `remoteJobId`; poll `GET /job/<remoteJobId>`
(or `/job/<remoteJobId>/wait?timeoutMs=…`) for status, and the queue
view shows `executionHostId` — the machine that actually ran it, which
may differ from the one you submitted to. Chat works the same way:
`POST /v1/chat/completions` with `model: "llm"` is admitted on an idle
host anywhere in the fleet. See
[docs/agent-guide.md](docs/agent-guide.md) for the full contract.

### 6. Check fleet status

`command/fleet_status.py` is a stdlib-only client that reports the whole
fleet — health, queue, devices, runtime residency and 24h usage — from
`/health`, `/queue` and `/snapshot` on each host:

```bash
python3 command/fleet_status.py
```

Out of the box it auto-discovers the fleet from the local Housekeeper's
`/snapshot` federation registry, so a fresh clone reports every host the
server knows about. Hosts also come from `--host id=url` flags or a JSON
config file (`--config PATH`, default
`~/.config/gpu-housekeeper/hosts.json`), either a list of
`{"id", "label", "baseUrl"}` objects or a `{"hosts": ..., "precedence": [...]}`
wrapper. The shipped `command/hosts.json` is only a fallback when the
local seed is unreachable; without any hosts it reports just the local
Housekeeper (`GPU_HOUSEKEEPER_URL`, default `http://127.0.0.1:18886`).
`--json` prints the normalized report; exit code is 1 when any host
reports an error.

For local runtime lifecycle operations (restart, deploy, model
disable/load/verify), use `command/housekeeper.py` instead.

### Oversized conversations are compacted locally

When an estimated prompt plus output exceeds the destination's context
window, the Housekeeper does not reject the turn outright. It probes a
checkpointed route (reserving room for a summary) and, once admitted, runs
pinned **local** summary jobs — preferring the largest available local
context window, splitting older history into chunks when needed — before
acquiring the destination GPU. The latest request and active tool exchanges
are preserved; the compacted history is then retried on the original target
model. Compaction jobs never rehome and never overflow externally. If the
history cannot be split (for example a single oversized message or image
history), the job fails with the context-size error instead. See
[docs/agent-guide.md](docs/agent-guide.md#oversized-conversations-are-compacted-locally).

## Using from an agent

An agent should not need to learn this API. Start with `/v1` and model
`llm` — it is a normal OpenAI chat request, and the Housekeeper picks the
best model and host. Copy-paste payloads are in `examples/` (`chat-llm.json`,
`chat-glimmer.json`, `submit-llm-chat.json`, `submit-comfyui-draw.json`,
`submit-comfyui-say.json`, `submit-comfyui-hear.json`). ComfyUI kinds
accept simple prompt specs expanded from operator templates: `comfyui-draw`
(`positive`, `width`, `height`, `steps`, `seed`) from
`service/comfyui_templates/t2i.json`
(`GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE`), `comfyui-say` (`text`,
`instruct` for tone/style, `voice`, …) from
`GPU_HOUSEKEEPER_COMFYUI_TTS_TEMPLATE`, and `comfyui-hear` (empty spec
plus `audioInput`) from `GPU_HOUSEKEEPER_COMFYUI_STT_TEMPLATE`. Full
API-format graphs still work for every kind. The full agent-facing contract — when to use the raw
`/submit` API, how to poll, and what every error means — is
[docs/agent-guide.md](docs/agent-guide.md). In DSH, the
`pyash-gpu-housekeeper` plugin exposes the same models as a dropdown and
hides the job API entirely.

## Configuration

Copy `.env.example` and edit. Only `GPU_HOUSEKEEPER_HOST_ID` is required to
start; everything else has a built-in default. The most useful knobs:

| Variable | Meaning |
| --- | --- |
| `GPU_HOUSEKEEPER_HOST_ID` | This host's id in peer routing and status reports |
| `GPU_HOUSEKEEPER_PEERS` | Semicolon-separated `host=http://...` peer pairs, e.g. `swac=http://swac:18886` |
| `GPU_HOUSEKEEPER_OPENAI_API_KEY` | Bearer token for `/v1` (empty = `/v1` unauthenticated) |
| `GPU_HOUSEKEEPER_LLAMACPP_*` | URL, model id, container, VRAM floor for the llama.cpp runtime |
| `GPU_HOUSEKEEPER_RUNTIME_REGISTRY` | JSON array overriding the default runtime registry |
| `GPU_HOUSEKEEPER_OLLAMA_DOCKER_NETWORK` / `OLLAMA_RUNTIME_URL` | Ollama placement |

## HTTP API

- `POST /submit` — submit a job (`handleId`, `runtimeName`, `profileName`,
  `jobSpec.kind` + `jobSpec.payload`). Accepted kinds include
  `llama.cpp-chat`, `ollama-chat`, `strata-chat`, `glimmer-chat`,
  `llm-chat` (capability-aware pool), `comfyui-draw`, `katago-analyze`,
  `huggingface-generate`, and `vliw-*`.
- `GET /job/<remoteJobId>` and `GET /job/<remoteJobId>/wait?timeoutMs=...` —
  status and long-poll for completion. `remoteJobId` is issued by the
  Housekeeper on acceptance; the client-chosen `handleId` is only the
  deduplication key (resubmitting the same envelope replays the
  original `remoteJobId`). The envelope contract is described by
  [docs/submit.schema.json](docs/submit.schema.json).
- `GET /snapshot`, `GET /queue`, `GET /health` — fleet and queue state.
- `POST /cancel`, `POST /prioritize` — job control.
- `POST /maintenance/drain` / `/maintenance/resume` — pause/resume dispatch
  (loopback only).

## Benchmarks

The repo ships a reproducible harness, `benchmarks/bench.py`, that submits
jobs to a live Housekeeper and reports wall latency, queue wait, runtime
time and the executing host. Scenarios: the generic `llm` pool, direct
`glimmer-chat`, and `comfyui-draw` with your own API-format graph. See
[benchmarks/README.md](benchmarks/README.md) and the real runs recorded in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md).

The headline experiment it is built for:

> **Can you run a local coding agent and generate images on the same GPU
> without manually unloading models?**

### Measured behavior

Admission estimates are calibrated against live GPU readings, not guessed.
Reference measurements from the author's fleet for one Ollama model (Qwen
3.5 9B Q4_K_M, same digest on both hosts), read from
`nvidia-smi --query-compute-apps`:

| GPU | Context | Measured `llama-server` VRAM | Admission estimate | Headroom |
| --- | ---: | ---: | ---: | ---: |
| RTX 3060, 12 GiB | 4,096 | 6,448 MiB | 7,334 MiB | 13.7% above measured |
| RTX 3090, 24 GiB | 32,768 | 7,656 MiB | 8,454 MiB | 10.4% above measured |

The estimate formula is `ceil(model_size_MiB * 1.10 + 256 +
ceil(context_tokens / 4096) * 160)`. These are two data points for one model
family, not a universal guarantee — measure your own model with
`GET /snapshot` before trusting the estimate for a new quantization.

Throughput is measured by the Housekeeper itself: after three successful
samples on a route, pool selection uses measured tokens/second instead of
configured priors. Until then it uses priors or expected-latency estimates,
so early routing is approximate by design.

## Tests

The service is dependency-free Python (standard library only). Run the full
suite from this repository:

```bash
python3 -m unittest discover -s service -p '*_test.py'
```

## Relationship to Pyash

This package was extracted from the [Pyash](https://github.com/AndriiZvorygin/pyash)
repository, where a richer deployment (multi-host peers, Strata context
switching, ComfyUI, glimmer, VLIW pack uploads) runs on top of the same
service. The PyAC pack framing in `service/pyac_wire.py` is pure Python
(magic, struct framing, HMAC verification); the Housekeeper never calls the
`pyac` binary — clients compile `.pya` sources to packs themselves.

License: Apache-2.0.
