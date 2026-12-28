# Calling the `llm` pool instead of a pinned Ollama model

This guide is for callers that already go through the Housekeeper but
pin an Ollama model — for example debtcollecting.ca, whose Pyash
`mind` calls submit `runtimeName: "ollama"` jobs with
`profileName: "qwen3.5:9b"`. The Housekeeper then routes each job to
an Ollama host running that 9B model.

The `llm` pool is a different route, not a different Ollama model:
each request is picked up by the best eligible managed chat model
across the fleet — idle-first, with capability and context filtering
(route-priority idle hosts first, then warm idle entry host, then
Glimmer > Qwen4 tiers). Ollama is never a generic-pool destination:
it is used only when a caller specifically requests an Ollama job or
model (a warm Ollama model cannot win merely because a Glimmer/Qwen4
host is busy), and embedding-only models are never chat candidates.
Switching means changing the call shape, not just the model string.

## Why changing the model name alone does not work

The Ollama mind runner (`command/mind_ollama_runner.mjs`) always
submits `runtimeName: "ollama"` with the configured model as
`profileName`. Setting that model to `"llm"` would send an Ollama job
asking Ollama for a model called `llm`, which does not exist. The
`llm` pool is only reachable through the OpenAI-compatible chat
endpoint or the raw job API below.

## Option A: OpenAI-compatible chat endpoint (recommended)

```bash
curl http://<housekeeper-host>:18886/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llm",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}],
    "temperature": 0,
    "max_tokens": 256
  }'
```

```python
import httpx

resp = httpx.post(
    "http://<housekeeper-host>:18886/v1/chat/completions",
    json={
        "model": "llm",
        "messages": [{"role": "user", "content": "Reply with one short sentence."}],
        "temperature": 0,
        "max_tokens": 256,
    },
    timeout=300,
)
print(resp.json()["choices"][0]["message"]["content"])
```

This is the OpenAI shape: a `messages` array, not Ollama's
`prompt`/`options`. Use `http://<housekeeper-host>:18886` for
whichever Housekeeper the caller can reach on a trusted network
(your entry Housekeeper). Verify reachability with
`GET /v1/models`, which lists `llm` and `glimmer`.

## Option B: raw job API

Submit `runtimeName: "llm"` with `jobSpec.kind: "llm-chat"` and a
`messages` payload, then poll `GET /job/<remoteJobId>/wait`. See
[agent-guide.md](agent-guide.md) for the polling and error rules.
This is the shape Pyash's own runners use for `strata-chat` and
`llama.cpp-chat`, but no shipped Pyash runner submits `llm-chat`
yet — callers need a small submit-and-poll helper.

## Authentication

`/v1` requires `Authorization: Bearer <key>` only when the
Housekeeper sets `GPU_HOUSEKEEPER_OPENAI_API_KEY`. The fleet
currently leaves it empty, so no header is needed — but the port
must stay on a trusted private/overlay network and must not be
published to the internet.

## What changes in behavior

- **Model varies per request.** `llm` is capability- and
  context-filtered: image input, tool calls, and large contexts only
  route to destinations that support them, and the choice follows
  idle-first routing (route priority, then warm idle entry host, then
  Glimmer > Qwen4 tiers). Ollama is not a generic-pool destination at
  all. Pin `"model": "glimmer"` only if you specifically need Glimmer.
- **Requests queue.** Admission, VRAM checks, and runtime switching
  (Qwen4 ↔ Glimmer on a shared GPU) happen inside the Housekeeper, so
  a request may wait while another job runs. Keep client timeouts long
  (minutes, not seconds) and use `"stream": true` for long
  generations. A queued `llm` job that has not started within 30s is
  rehomed to an idle peer across all chat runtimes (the pool
  origin is preserved through the runtime rewrite, so a job that
  landed on Glimmer can still move to Qwen4). If no idle peer takes it,
  a `high`/`xhigh` job overflows to its external provider (Codex /
  CommandCode) at 30s. See
  [agent-guide.md](agent-guide.md#forwarding-and-queue-waits).
- **Context and quality.** Pool destinations serve up to 262144-token
  contexts with tool calling, versus the 9B Ollama default. Responses
  will differ from `qwen3.5:9b` for the same prompt — re-check any
  prompt tuned specifically to that model.
