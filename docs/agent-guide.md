# Using a GPU Housekeeper from an agent

You are talking to a GPU Housekeeper. It is not a model. It is a small
service that queues GPU work, checks that a model fits in VRAM, starts
the right runtime, and returns the result. It serves several models and
can forward work to peer hosts. Your job is only to submit a request and
wait for it.

## The one path you need

Use the OpenAI-compatible chat endpoint. It is the same shape as any
OpenAI client, and the Housekeeper does the routing for you.

```bash
curl http://<housekeeper>:18886/v1/chat/completions \
  -H "Authorization: Bearer <key-if-set>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llm",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}]
  }'
```

- **Model `llm` is the default choice.** It picks an eligible chat
  model idle-first: a configured route priority wins among idle hosts,
  then a warm idle entry host beats peers, then destinations are tiered
  Glimmer > Qwen4 family with expected-finish time deciding within a
  tier. Ollama is never selected by this alias; use it only by
  requesting an Ollama model specifically. Do not pick a specific
  model unless you have a reason.
- **Model `qwen4`** routes to the Qwen4 family (Strata). `qwen4-<host>`
  pins one host (for example `qwen4-swac`).
- **Model `glimmer`** routes to the Glimmer 30B runtime.
- **Model `<llama.cpp model id>`** runs on the local llama.cpp runtime
  only. Use this only when you specifically need that model.
- `GET /v1/models` lists what this Housekeeper advertises. If a model
  returns 404 `model_not_found`, it is not configured here; try `llm`.
- Set `"stream": true` to receive Server-Sent Events. Streaming is
  supported for every alias above.
- If `GET /v1/models` returns 401, the Housekeeper requires a bearer
  token; use the one you were given. Do not retry without it.

## If you must use the raw job API

The `/v1` endpoints cover chat. Everything else (image generation,
embeddings, runtime control) goes through `POST /submit` followed by
polling. A job is a small JSON envelope; the Housekeeper validates it
and replies `{"accepted": true, "remoteJobId": "..."}` or
`{"accepted": false, "error": "..."}`.

Chat through the generic pool:

```json
{
  "handleId": "my-unique-job-1",
  "runtimeName": "llm",
  "profileName": "llm",
  "jobSpec": {
    "kind": "llm-chat",
    "payload": {
      "messages": [{"role": "user", "content": "Reply with one short sentence."}]
    }
  }
}
```

Rules that matter:

- `handleId` must be unique per job. Reusing one with different content
  is rejected.
- `runtimeName` and `jobSpec.kind` must pair up: `llm` → `llm-chat`,
  `glimmer` → `glimmer-chat`, `strata` → `strata-chat`,
  `llama.cpp` → `llama.cpp-chat`, `comfyui` → `comfyui-draw` (its
  `jobSpec` needs a `prompt` or `workflow` map, not a message list).
- Poll `GET /job/<remoteJobId>/wait?timeoutMs=20000`. The `status` field
  is `queued`, `running`, `success`, `fail`, or `cancelled`. Only
  `success`, `fail`, and `cancelled` are terminal. On `success`, the
  answer is in `result`. On `fail`, read `error` and `message`.
- `timings` in the status response breaks the wait into `routeMs`,
  `queueWaitMs`, and `runtimeMs` — useful when you report why a job was
  slow.
- Do not submit the same work twice with a new `handleId`. If a
  submission was accepted but you lost the response, resubmit the
  identical envelope: the Housekeeper deduplicates by `handleId` and
  returns the original `remoteJobId` (`replayed: true`).

## Forwarding and queue waits

Queue-wait clocks run from **first arrival at any housekeeper**, not
from receipt on the current host, so forwarding does not reset them.

- **30 seconds** — a queued pool chat job that has not started is
  rehomed to the peer that can run it soonest (shortest queue among
  idle peers). `llm` jobs are probed against every peer's chat
  runtimes (Glimmer, llama.cpp, Qwen4, …); the rewritten runtime of
  the current holder does not limit where the job can go. Rehoming is
  not blocked by visit history.
- **30 seconds** — a queued `high`/`xhigh` chat job overflows to its
  external provider (Codex for `high`, CommandCode for `xhigh`) when no
  idle pool destination could take it. An active peer rehome wins over
  overflow; the origin host's Codex credentials are used directly when
  present, otherwise the job is forwarded to a Codex-capable peer.
- A forwarded job whose peer goes unreachable is reclaimed into the
  origin's local queue after repeated failed polls, so it can rehome
  or overflow again instead of waiting on a down host.

## Oversized conversations are compacted locally

If your estimated prompt plus output exceeds the destination model's
context window, do not trim the history yourself first. The Housekeeper
handles it:

1. It probes whether a checkpointed version of the conversation would fit
   the same target model (reserving room for a summary).
2. If it fits, the job is admitted as a compaction job. Before the
   destination GPU is acquired, the Housekeeper runs pinned **local**
   summary jobs — preferring the largest available local context window
   (for example a 524,288-token host) and splitting older history into
   chunks when needed.
3. The latest request and active tool exchanges are preserved verbatim;
   older history is replaced by a historical checkpoint. The compacted
   conversation is then retried on the original target model.

Compaction summaries stay strictly inside the fleet: they never rehome
and never overflow to external providers. If the history cannot be split
(for example one single oversized message, or image history), the job
fails with a `too small for estimated prompt + output` error — only then
should you shorten the request yourself. Expect the turn to take longer
when compaction runs: one summary call per chunk, in sequence.

## When things go wrong

| What you see | What it means | What to do |
| --- | --- | --- |
| 401 `invalid_api_key` | `/v1` bearer token missing or wrong | Use the configured key; do not retry unauthenticated |
| 404 `model_not_found` | Model not advertised here | Use `llm`, or check `GET /v1/models` |
| 503 `runtime_unavailable` | The model exists but no backing runtime is configured | Use `llm` (it picks a configured member) |
| 503 `housekeeper_starting` | The Housekeeper is restoring its queue | Check `startup.phase` in `GET /health` to see which sub-step it is on (registry, queued jobs, backfill, metrics cache, background loops), then wait the `Retry-After` seconds and retry |
| 400 with a `jobSpec.kind must be ...` error | Runtime/kind mismatch | Fix the pairing above; the error names the right kind |
| `accepted: false` on `/submit` | Validation failed | Read `error`; fix exactly that field and resubmit with a new `handleId` |
| Job stuck on `queued` | Waiting for VRAM or a peer | Wait. Jobs relocate automatically at 30s (peer rehome) and 120s (external overflow for `high`/`xhigh`); resubmitting only duplicates work |
| Job `fail` | Runtime error | Read `error`/`message`; if it says the model does not fit, pick a smaller model or use `llm` |

## Speech with ComfyUI: `comfyui-say` and `comfyui-hear`

TTS and STT also go through `/submit`. Both take a simple prompt spec
expanded from an operator template (`GPU_HOUSEKEEPER_COMFYUI_TTS_TEMPLATE`
/ `GPU_HOUSEKEEPER_COMFYUI_STT_TEMPLATE`, API-format graphs exported
from ComfyUI). A full graph works too, as with draw.

**Say (text to speech)** — `text` is the script, `instruct` is the
tone/style instruction (for example `"cheerful, bright tone"` or
`"calm, slow narration"`), and other literal template inputs are set by
matching spec key (`voice`, `language`, …):

```json
{
  "handleId": "say-1",
  "runtimeName": "comfyui",
  "profileName": "comfyui-say",
  "jobSpec": {
    "kind": "comfyui-say",
    "prompt": {
      "text": "Welcome back to the show.",
      "instruct": "cheerful, bright tone",
      "voice": "andrii"
    }
  }
}
```

**Hear (speech to text)** — the prompt spec is empty (`{}`); the audio
arrives in `audioInput` as base64. The Housekeeper uploads it and injects
the uploaded name into the template's `LoadAudio` node (auto-detected when
the graph has exactly one; otherwise set `audioInput.promptPath` to
`"<nodeId>.inputs.audio"`):

```json
{
  "handleId": "hear-1",
  "runtimeName": "comfyui",
  "profileName": "comfyui-hear",
  "jobSpec": {
    "kind": "comfyui-hear",
    "prompt": {},
    "audioInput": {
      "filename": "meeting.opus",
      "contentType": "audio/ogg",
      "dataBase64": "<base64 of the audio bytes>"
    }
  }
}
```

## Generating an image with ComfyUI

ComfyUI jobs go through `/submit` (kind `comfyui-draw`). You have two
forms. Prefer the first.

**Simple prompt spec** — give a prompt and, optionally, size and sampler
fields. The Housekeeper expands it into a graph from the operator's
template (`service/comfyui_templates/t2i.json`, or whatever
`GPU_HOUSEKEEPER_COMFYUI_T2I_TEMPLATE` points at):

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

Supported spec fields: `positive` (required), `negative`, `width`,
`height`, `steps`, `seed`, `cfg`, `sampler_name`, `scheduler`. The result
contains the generated image reference; poll `/job/<remoteJobId>/wait`
as above (draws take one to two minutes).

**Full graph** — if you need a custom workflow, pass a ComfyUI
API-format graph as `jobSpec.prompt` (or `jobSpec.workflow`) instead.
The Housekeeper passes it to ComfyUI verbatim and rejects it when a
loader model it references is not installed on the executing host; the
error names the missing model.

Do not bypass the Housekeeper by calling model runtimes directly. The
whole point is admission and routing; a direct call can crash a resident
model or oversubscribe the GPU.
