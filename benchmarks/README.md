# Benchmarks

A reproducible harness for measuring what the Housekeeper actually does on
your fleet: queue admission, routing across hosts, model residency and
cross-runtime coordination. Standard library only; run it against a live
Housekeeper.

## Scenarios

| Scenario | What it measures |
| --- | --- |
| `llm` | The generic `llm` pool: qwen4 destinations first, glimmer as fallback. Shows routing and queue behavior under load. |
| `glimmer` | Direct `glimmer-chat` on the local Housekeeper: single-model latency and residency. |
| `comfyui` | `comfyui-draw` with a ComfyUI API-format graph: cross-runtime coordination on the same GPU. |

## Running

```bash
# 6 chat jobs through the llm pool
python3 benchmarks/bench.py --scenario llm --jobs 6 --out results/llm.json

# 3 direct glimmer jobs
python3 benchmarks/bench.py --scenario glimmer --jobs 3 --out results/glimmer.json

# 2 image generations (export your graph from ComfyUI in API format first)
python3 benchmarks/bench.py --scenario comfyui --workflow my-graph.json --jobs 2
```

For the ComfyUI scenario, export a workflow from ComfyUI using
"Save (API Format)" and adapt the model filenames to the ones installed on
your ComfyUI host. The graph is passed through unchanged as `jobSpec.workflow`.

## What it reports

Per job: status, wall time, queue wait, runtime time, executing host.
Aggregate: success count, p50/p95 wall latency, mean queue wait, mean
runtime time, hosts used. `--out` writes the full JSON detail.

## Interpreting results

- **wall** is what a client experiences end to end; **queue** is time spent
  waiting for admission; **runtime** is the actual execution on the host.
- Compare cold vs warm runs to see the residency benefit: a warm model skips
  load time, which shows up as a smaller `queue`/`runtime` split.
- Run scenarios back to back to see cross-runtime coordination: submit
  `llm` and `comfyui` jobs together and watch the queue interleave them
  instead of one starving the other.
- Numbers depend on your fleet. Record the fleet (GPU per host), the models
  and the queue state before and after each run, and keep the raw JSON.

`RESULTS.md` in this directory records real runs on the author's fleet
(RTX 3090, RTX 3060, Mac Studio) with the same harness.
