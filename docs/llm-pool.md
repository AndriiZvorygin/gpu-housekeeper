# Calling the `llm` pool instead of a pinned Ollama model

This guide is for callers outside the Pyash fleet (for example
debtcollecting.ca) that currently chat with a fixed Ollama model such as
`qwen3.5:9b`. The Housekeeper exposes an OpenAI-compatible chat endpoint
whose `llm` model routes each request to the best eligible managed chat
model across the fleet — Qwen4 destinations first, Glimmer as fallback —
instead of pinning one 9B model on one host.

## The change

Two substitutions; the request shape stays OpenAI-compatible:

| Before (Ollama) | After (Housekeeper) |
| --- | --- |
| `http://localhost:11434` | `http://<housekeeper-host>:18886` |
| `"model": "qwen3.5:9b"` | `"model": "llm"` |

`messages`, `temperature`, `max_tokens`, `stream`, and `tools` behave as
usual. Do not use `qwen3.5:9b` (or any Ollama tag) against the
Housekeeper `/v1` endpoint — it is not an Ollama proxy.

## Example

```bash
curl http://mriczo:18886/v1/chat/completions \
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
    "http://mriczo:18886/v1/chat/completions",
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

Use `http://<housekeeper-host>:18886` for whichever Housekeeper the
caller can reach on a trusted network (mriczo is the usual entry
point). Verify reachability with `GET /v1/models`, which lists `llm`
and `glimmer`.

## Authentication

`/v1` requires `Authorization: Bearer <key>` only when the Housekeeper
sets `GPU_HOUSEKEEPER_OPENAI_API_KEY`. The fleet currently leaves it
empty, so no header is needed — but the port must stay on a trusted
private/overlay network and must not be published to the internet.

## What changes in behavior

- **Model varies per request.** `llm` is capability- and
  context-filtered: image input, tool calls, and large contexts only
  route to destinations that support them, and the choice follows
  expected completion time. Pin `"model": "glimmer"` only if you
  specifically need Glimmer.
- **Requests queue.** Admission, VRAM checks, and runtime switching
  (Qwen4 ↔ Glimmer on a shared GPU) happen inside the Housekeeper, so a
  request may wait while another job runs. Keep client timeouts long
  (minutes, not seconds) and use `"stream": true` for long generations.
- **No Ollama lifecycle to manage.** Do not start, stop, or unload
  models yourself; the Housekeeper owns residency and discharge.
- **Context and quality.** Pool destinations serve up to 262144-token
  contexts with tool calling, versus the 9B Ollama default. Responses
  will differ from `qwen3.5:9b` for the same prompt — re-check any
  prompt tuned specifically to that model.

For the full agent-facing contract (raw `/submit` jobs, polling,
error meanings), see [agent-guide.md](agent-guide.md).
