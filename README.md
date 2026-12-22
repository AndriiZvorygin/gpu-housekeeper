# GPU Housekeeper

A host-side service for managed GPU runtimes. A client records a GPU duty
and submits it to one Housekeeper URL; the Housekeeper checks device
capacity, manages registered runtimes, runs the job, and returns its
result. In a multi-host deployment, the entry Housekeeper can route
eligible work to configured peer Housekeepers.

The Housekeeper is runtime-agnostic: runtimes are declared in a registry
(container name, URL, model id, begin/stop actions, VRAM floor), not
hardcoded. The built-in default registry covers Ollama, ComfyUI, Katago,
Hugging Face, the PyAC VLIW runtime, llama.cpp, and Strata; override it
with `GPU_HOUSEKEEPER_RUNTIME_REGISTRY` for your own runtimes.

## Quick start (single host)

Requirements: Docker with NVIDIA GPU support, and Docker runtime
containers for the models you want managed.

```bash
cp .env.example .env
# edit .env: set GPU_HOUSEKEEPER_HOST_ID and your llama.cpp / Ollama URLs
docker compose up -d --build
docker compose ps        # gpu-housekeeper should become healthy
```

Then submit a job with the reference client:

```bash
python3 examples/submit_job.py --model my-model.gguf "Say hello in one sentence."
```

Or use the OpenAI-compatible endpoints:

- `POST /v1/chat/completions`
- `POST /v1/embeddings`
- `GET /v1/models` (llama.cpp model, when enabled)

The `/v1` endpoints require a bearer token when
`GPU_HOUSEKEEPER_OPENAI_API_KEY` is set. Other Housekeeper routes
(`/submit`, `/job/...`, `/snapshot`, `/queue`, `/runtime/...`) are
unauthenticated: keep the service on loopback or a trusted private /
overlay network and restrict inbound access with the host firewall. Do
not publish it to the public internet.

## Configuration

Copy `.env.example` and edit. Only `GPU_HOUSEKEEPER_HOST_ID` is required
to start; everything else has a built-in default. The most useful knobs:

| Variable | Meaning |
| --- | --- |
| `GPU_HOUSEKEEPER_HOST_ID` | This host's id in peer routing and status reports |
| `GPU_HOUSEKEEPER_PEERS` | Comma-separated peer Housekeeper base URLs |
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
- `GET /job/<handleId>` and `GET /job/<handleId>/wait?timeoutMs=...` —
  status and long-poll for completion.
- `GET /snapshot`, `GET /queue`, `GET /health` — fleet and queue state.
- `POST /cancel`, `POST /prioritize` — job control.
- `POST /maintenance/drain` / `/maintenance/resume` — pause/resume dispatch
  (loopback only).

## Tests

The service is dependency-free Python (standard library only). Run the
full suite from this repository:

```bash
python3 -m unittest discover -s service -p '*_test.py'
```

## Relationship to Pyash

This package was extracted from the [Pyash](https://github.com/AndriiZvorygin/pyash)
repository, where a richer deployment (multi-host peers, Strata context
switching, ComfyUI, glimmer, VLIW pack uploads) runs on top of the same
service. The PyAC pack framing in `service/pyac_wire.py` is pure Python
(magic, struct framing, HMAC verification); the Housekeeper never calls
the `pyac` binary — clients compile `.pya` sources to packs themselves.

License: Apache-2.0.
