# Benchmark Results

Recorded with `benchmarks/bench.py` on 2026-12-22 against the author's
fleet. Raw JSON detail is in `results/`.

## Fleet

| Host | GPU | Runtimes at test time |
| --- | --- | --- |
| mriczo | RTX 3090, 24 GiB | glimmer (Muse-Glimmer-1.5-30B-INT4-Q4_K, 512k context), comfyui, ollama, huggingface |
| swac | RTX 3060, 12 GiB | Qwen4 (llama.cpp); one job already running when the test started |
| macstudio | Apple Silicon | qwen4 and others; busy at test start, not selected |

## `llm` pool — 6 jobs, model alias `qwen4`

| # | status | wall ms | runtime ms | host |
| --- | --- | ---: | ---: | --- |
| 1 | success | 2,622 | 1,867 | swac |
| 2 | success | 48,630 | 1,884 | swac |
| 3 | success | 1,252 | 454 | swac |
| 4 | success | 1,120 | 378 | swac |
| 5 | success | 505 | 359 | swac |
| 6 | success | 496 | 357 | swac |

Success 6/6. p50 wall 1,120 ms · p95 wall 2,622 ms · mean runtime 883 ms.

Notes:

- All six jobs routed to **swac**, the only host with a qwen4 destination —
  the qwen4-first routing rule in action (glimmer on mriczo was never used
  even though it was idle).
- Jobs 1–2 were slow because swac already had a job running when the test
  started; job 2's 48.6 s wall is queue time behind that job (runtime was
  only 1.9 s). Jobs 3–6 ran 0.5–1.2 s wall once the queue cleared.
- `queueWaitMs` was not recorded for forwarded peer jobs, so wall time
  includes the peer round trip; the queue effect shows up as the wall/runtime
  gap on job 2.

## `glimmer` direct — 3 jobs

| # | status | wall ms | queue ms | runtime ms | host |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | success | 5,386 | 191 | 5,167 | mriczo |
| 2 | success | 4,097 | 112 | 3,968 | mriczo |
| 3 | success | 2,072 | 44 | 2,010 | mriczo |

Success 3/3. p50 wall 4,097 ms · mean queue 116 ms · mean runtime 3,715 ms.

Notes:

- Runtime fell 5.2 s → 4.0 s → 2.0 s across the three jobs as the model
  stayed warm — the residency benefit, visible without any manual model
  management.

## Reproduce

```bash
python3 benchmarks/bench.py --scenario llm --jobs 6 --out results/llm-YYYYMMDD.json
python3 benchmarks/bench.py --scenario glimmer --jobs 3 --out results/glimmer-YYYYMMDD.json
```

These are one fleet's numbers on one day. Your models, GPUs and queue state
will differ; rerun the harness and record your own.

## Stress probes — 2026-12-24 (`benchmarks/stress.py`)

Bounded, public-API-only probes against the live fleet, all with the
entry queue verified idle first. Run:

```bash
python3 benchmarks/stress.py embeddings --count 6
python3 benchmarks/stress.py comfyui --count 3
python3 benchmarks/stress.py loadbalance --count 6
```

### `loadbalance` — 6 concurrent `llm-chat` jobs via the `llm` pool

All 6 succeeded, spread across all three hosts:

| Probe | Host | Latency (s) | Route (ms) | Queue (ms) | Runtime (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | mriczo | 12.3 | 3,362 | 3,380 | 8,899 |
| 1 | swac | 15.1 | 4,218 | — | 7,409 |
| 2 | macstudio | 69.5 | 6,064 | — | 43,354 |
| 3 | mriczo | 23.5 | 3,342 | 17,004 | 6,526 |
| 4 | swac | 22.1 | 3,340 | — | 1,659 |
| 5 | mriczo | 35.2 | 4,081 | 24,436 | 10,716 |

Idle-first routing is visible: once mriczo's single slot was busy, the
pool forwarded to idle peers (swac, macstudio) instead of queueing
everything locally. No oversubscription, no failures. macstudio's
43 s runtime is the slow tail (warm glimmer, large context).

### `embeddings` — 6 concurrent `/v1/embeddings` requests

0 succeeded; all 6 failed cleanly in ~0.02 s with HTTP 502
(`Ollama ... does not support embeddings. Start it with --embeddings`).
The handler routes and validates correctly, but no fleet host can
serve embeddings: mriczo's Ollama was started without `--embeddings`
and its only model (`bespoke-minicheck:latest`) is completion-only; no
host has an embedding model installed. Fix is deployment-side: start
Ollama with `--embeddings` and `ollama pull` an embedding model (for
example `nomic-embed-text`).

### `comfyui` — 3 concurrent `comfyui-draw` jobs

All 3 rejected at submit (HTTP 503, `no local or peer route is
executable`): mriczo's ComfyUI lacks `qwen3vl_4b_fp8_scaled.safetensors`
required by the shipped t2i template (it has
`qwen3vl_4b_int8_convrot.safetensors` instead); swac has no ComfyUI
runtime; macstudio's apple0 is reserved by the running llama.cpp.
Admission correctly refused instead of starting doomed jobs.

Follow-up probes with a full graph using the installed text encoder:

- Without a declared VRAM requirement: admitted, then ComfyUI crashed
  with `VRAM grow failed` because keep-warm glimmer held the device
  (336 MB free). Jobs must declare `resourceRequest.vramRequiredMb`.
- With `vramRequiredMb: 16000`: admission queued the job
  (`waiting for GPU capacity`) instead of oversubscribing. It stayed
  queued 7–10 minutes while glimmer stayed warm; probes were
  cancelled to restore the fleet. End-to-end ComfyUI success on
  mriczo is unconfirmed until glimmer is discharged or the template
  is aligned with the installed models.
