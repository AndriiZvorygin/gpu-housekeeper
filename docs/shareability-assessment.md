# GPU Housekeeper: shareability assessment

Assessment date: 2026-12-24. Scope: this repository only
(`container/gpu-housekeeper`), plus the DSH plugin
(`dsh-gpu-housekeeper`) and the `./housekeeper` client in the parent
Pyash repo where they are part of the user experience. Evidence is from
reading the code, docs, and compose files, plus live fleet status.

## Verdict

The core is strong and already shareable for a technically inclined
user: a dependency-free Python service, a clean single-host
`docker-compose.yml`, an OpenAI-compatible `/v1` surface, and an
excellent `docs/agent-guide.md`. What blocks wider sharing is not the
engine — it is that the docs and defaults still describe the
maintainer's three-host fleet (Qwen4/Strata, Glimmer, Betelgeuse,
VLIW) rather than a generic "one GPU, one model" first run, and that
the operator surface (deploy, status, disable a model) lives outside
this repo or hardcodes fleet names. Fixing the stale routing docs and
adding a truly generic first-run path gets this to "shareable with a
README link"; the rest is polish.

## Functionality

**Strengths**

- Admission before execution: VRAM estimates are calibrated against
  live `nvidia-smi` readings, so oversubscription is rejected at
  submit time instead of crashing a resident model. (`README.md`
  "Measured behavior"; `service/housekeeper_policy/models.py`.)
- One queue across runtimes (llama.cpp, Ollama, ComfyUI, Strata,
  Glimmer, Hugging Face, Katago, VLIW) with demand-started runtimes
  and idle-grace discharge, so clients never babysit containers.
- The `llm` pool filters by capability (text/tools/image) and context
  before ranking, uses measured throughput after three samples, and
  forwards to idle peers. Embedding-only Ollama models are excluded
  from chat candidacy via advertised `/api/tags` capabilities
  (fixed 2026-12-24).
- Two clean caller surfaces: OpenAI-compatible `/v1` (chat, streaming,
  embeddings, models) and the raw `POST /submit` + `/job/<id>/wait`
  API. `examples/` covers both.
- 534 unit tests pass (`python3 -m unittest discover -s service
  -p '*_test.py'`), including policy tests for routing, effort
  promotion, and embedding exclusion.

**Gaps**

- `service/server.py` is 13.6k lines in one module. Policy is already
  factored into `housekeeper_policy/`; the remaining handlers, state,
  and runtime drivers are still monolithic, which raises the cost of
  contributing a new runtime.
- The generic path (llama.cpp + Ollama only) is buried under
  fleet-specific material: Betelgeuse install steps, Strata context
  switching, VLIW pack framing, and a `llm` pool described around
  Qwen4/Glimmer. A new user cannot tell in 60 seconds whether the
  package works without those.
- No OpenAPI/JSON-Schema description of `/submit`; the contract lives
  in prose (`docs/agent-guide.md`) plus error strings.
- Docs are stale on routing policy: `README.md`, `docs/agent-guide.md`
  and `docs/llm-pool.md` still say "qwen4 destinations first, glimmer
  as fallback" / "by expected completion time", while the deployed
  policy is idle-first, highest `routePriority` among immediate
  candidates. `docs/llm-pool.md` also still uses `http://mriczo:18886`
  as the example entry point.
- `README.md` config table says `GPU_HOUSEKEEPER_PEERS` is
  "comma-separated"; `command/begin.sh` rejects commas and requires
  `host=http://...` pairs separated by `;`.

## User friendliness

**Strengths**

- Root `docker-compose.yml` is a real single-host quick start:
  `cp .env.example .env`, `docker compose up -d --build`, healthy
  check, one NVIDIA device reservation. `command/begin.sh` is
  defensive in the right ways (malformed-registry validation,
  queue guards before network migration, fail-closed when the env
  file is missing).
- `.env.example` is honest: only `GPU_HOUSEKEEPER_HOST_ID` is required,
  and it warns the API is unauthenticated except `/v1`.
- The DSH plugin README is a good model for the housekeeper README:
  install, defaults, behavior, configuration, all in one place.

**Gaps**

- First run still requires Docker + NVIDIA Container Toolkit, and
  there is no guided path for "I have Ollama installed and want the
  pool to use it" — the `.env.example` Ollama section points at a
  Docker network name (`hmas_default`) that only exists on the
  maintainer's fleet.
- The operator CLI (`./housekeeper status/deploy`) lives in the parent
  Pyash repo, not here. In this repo the user gets `begin.sh`,
  `stop.sh`, `soft-restart.sh` and raw curl. Disabling a model on a
  host (e.g. qwen4 on mriczo, done 2026-12-24) is an undocumented
  `GPU_HOUSEKEEPER_LLAMACPP_DISABLED_MODELS` env edit plus a
  redeploy.
- macOS support exists (`command/install-macos.sh`,
  `command/sync-macstudio.sh`) but hardcodes the host id `macstudio`
  and the SSH target `ai@macstudio`. A second Mac user cannot reuse
  it without editing the script.
- No upgrade, rollback, or uninstall documentation; no version tags
  or GitHub releases (`git tag -l` is empty), so "which version do I
  have?" is unanswerable.
- No CI in the repo. The test suite is only run locally by hand.

## Agent friendliness

**Strengths**

- `docs/agent-guide.md` is the best document in the package: one
  recommended path (`/v1/chat/completions`, model `llm`), raw-API
  rules that actually matter (unique `handleId`, runtime/kind
  pairing, poll `/job/<id>/wait`), and an error table mapping every
  common status to the correct next action.
- `examples/*.json` + `examples/submit_job.py` are copy-paste ready.
- Error responses name the fix (e.g. `jobSpec.kind must be ...`).

**Gaps**

- `README.md` says `GET /job/<handleId>`; the service and agent guide
  use `remoteJobId`. Pick one name everywhere.
- The raw `/submit` contract is prose-only; an agent generating a
  ComfyUI graph or a `llm-chat` payload has no schema to validate
  against before submitting.
- `/submit`, `/runtime/*`, `/discharge`, `/snapshot`, `/queue` are
  unauthenticated. Agents are told to stay on trusted networks, which
  is correct for a homelab, but there is no optional bearer token for
  these routes for anyone who exposes the port through a tunnel.

## Subagents through the Housekeeper (added 2026-12-24)

DSH subagent delegation is gated by an `allowedModels` list in the
profile patch (`subagent-model-selection-settings`); adding a model
there only takes effect for fresh top-level sessions, and only
`qwen4` and `glimmer` were allowlisted. The `llm` pool — the only
route that spreads work idle-first across all hosts — was not
selectable as a subagent model at all.

Two mitigations now exist:

- `llm` was added to the web profile's `allowedModels`
  (2026-12-24, backed up as `cordis.patch.yml.bak-llm-allow-*`).
  It will appear in new sessions; existing sessions keep their
  recorded allowlist.
- `command/subagent.py` (stdlib only) delegates one bounded task
  through `POST /v1/chat/completions` on the `llm` pool and prints
  the reply. It works from any agent or shell, needs no DSH
  allowlist, and inherits idle-first routing, VRAM admission, and
  `high → xhigh` effort promotion. Verified live against the
  mriczo entry point.

Observed distribution during this assessment: with qwen4 disabled
on mriczo, three parallel qwen4 subagents serialized on SWAC
(1 running, 2 queued) while Mac Studio stayed idle — qwen4 has
exactly one host. The `llm` pool is the fix for that: it can use
Mac Studio's Glimmer as well as SWAC's Qwen4.

Limit of the helper, found by redeploying the audits through it:
`command/subagent.py` submits a single chat completion. The model
has no filesystem, grep, or shell access, so it cannot audit a
repo. Low-effort runs produced plausible-looking findings with
invented `file:line` citations; a high-effort run correctly
refused and asked for the files to be pasted. DSH subagents remain
the right tool for file-reading work; the Housekeeper helper is
for one-shot tasks (summaries, drafts, reviews of pasted content)
that should route through the pool instead of a pinned model.

## Portability, security, packaging

- **Dependencies:** service is standard-library Python only — a real
  distribution advantage. Node is needed only for the DSH plugin and
  the parent-repo status client.
- **Portability:** Linux + Docker + NVIDIA is the primary path.
  macOS is native launchd (no Docker). Kubernetes manifests exist
  under `kubernetes/` but are not linked from the README and appear
  to be single-host examples. Core routing contains no hardcoded
  fleet hostnames (they appear only in comments, benchmarks, and the
  macOS installer).
- **Security:** `service/state/` and `.env` are gitignored and
  untracked (verified). The container mounts `/var/run/docker.sock`
  (required for runtime lifecycle control) — that is root-equivalent
  on the host and should be called out prominently for new users.
  `/v1` bearer auth exists when `GPU_HOUSEKEEPER_OPENAI_API_KEY` is
  set; other routes have none by design.
- **Packaging:** Apache-2.0 LICENSE present; single GitHub remote;
  no releases, tags, container registry publishing, or PyPI/npm
  package. Distribution is "clone and `docker compose up`", which is
  fine for v1 but limits discoverability.

## Prioritized roadmap

**P0 — correct and de-fleet the first impression (docs only)**

1. Rewrite the `llm` routing description everywhere (README,
   `docs/agent-guide.md`, `docs/llm-pool.md`) to idle-first /
   highest-priority-immediate, and replace `mriczo` example URLs with
   `<housekeeper-host>`.
2. Fix the `GPU_HOUSEKEEPER_PEERS` separator inconsistency.
3. Add a "Single host, Ollama only" quick start (no llama.cpp, no
   registry JSON) and a "Single host, llama.cpp only" variant; make
   the default registry obviously optional.
4. Parameterize `command/install-macos.sh` (host id, SSH target,
   user) instead of hardcoding `macstudio` / `ai@macstudio`.

**P1 — make it operable without the parent repo**

5. Ship a status/deploy client in this repo (Python, stdlib) or a
   documented curl equivalent for `status`, `deploy`, and
   "disable a model" (the `*_DISABLED_MODELS` env vars).
6. Optional bearer token for `/submit` and control routes, reusing
   the `/v1` key check; keep the default unauthenticated for
   loopback.
7. Publish version tags + GitHub releases; add a minimal CI job
   running the unittest suite and `bash -n command/*.sh`.
8. Unify `/job/<id>` naming; add a JSON Schema for `POST /submit`
   (and reference it from `docs/agent-guide.md`).

**P2 — distribution and depth**

9. Publish the housekeeper image to a container registry so the
   quick start can be `docker run` without a build.
10. Split `server.py` along existing seams (HTTP handlers, runtime
    drivers, state) now that policy is already factored out.
11. Document the Kubernetes path in the README or remove the
    manifests if they are not maintained.
12. A worked "share it" example: two hosts, one Ollama model, peer
    forwarding, with measured timings from `benchmarks/bench.py`.

## Bottom line

For a homelab or small lab that already runs Docker/NVIDIA and one
of the supported runtimes, this is already a better starting point
than Ollama-plus-scripts: admission, queueing, and residency are
solved. The work to make it shareable is mostly editorial (P0) plus
one small operator client and optional auth (P1) — no engine changes
are required to reach "hand the repo link to someone".

## Fresh verification (2026-12-24, independent re-check)

Re-verified against the current tree and live fleet; prior claims
hold, with these corrections and additions:

- **Tests:** 536 pass (`python3 -m unittest discover -s service -p
  '*_test.py'`, 20s), up from the 534 recorded above. `server.py`
  is 13,631 lines; policy package is factored out as described.
- **Live fleet:** `./housekeeper status` shows mriczo, SWAC and
  Mac Studio all `ready`/`accepting jobs`, queues idle — the
  deployment the docs describe is the one running.
- **Routing description needs three regimes, not a relabel.**
  `service/housekeeper_policy/routing.py` (`select_llm_pool_candidate`)
  is: (1) idle-immediate hosts with `routePriority > 0` win by
  priority; (2) otherwise a warm idle entry host wins; (3) otherwise
  tier order is Glimmer (0) > Qwen4 family (1) > Ollama (2), then
  expected-finish latency within a tier. The docs' "qwen4 first,
  glimmer fallback" is inverted against the tier code (though
  priority configuration can make Qwen4 win in practice), and
  "expected completion time" describes only regime (3).
- **Peer separator confirmed:** `command/begin.sh` exits on `,`
  and requires `host=http://...` pairs separated by `;`; README and
  `.env.example` still say comma-separated.
- **Auth confirmed:** bearer checks exist only in `/v1` handlers;
  `POST /submit` and the control routes have none.
- **Open-weights onboarding gap (new):** model pulling is off by
  default and requires both `GPU_HOUSEKEEPER_ALLOW_MODEL_PULL=true`
  and an exact-tag allowlist (`service/server.py`, pull gate), and
  `.env.example` points Ollama at the fleet-only Docker network
  `hmas_default`. A new user must pre-install models in Ollama /
  llama.cpp themselves; the housekeeper will not fetch an open
  weight for them out of the box. This is the single biggest
  friction for "easier access to open weights" and should get a
  documented, opt-in first-run path (e.g. `ollama-ensure-model`
  with a worked example) rather than relying on the default-off
  gate.
- **README quick start understates the real deploy path.**
  `docker compose up -d --build` is shown, but `command/begin.sh`
  also derives the host IPv6 `/80` from the Docker bridge, migrates
  the Compose network when it drifts, and refuses migration unless
  the running queue is verifiable/idle. The quick start should say
  which path is canonical and why.
- **DSH plugin location:** the `dsh-plugin-gpu-housekeeper/`
  directory in the parent Pyash checkout is empty except
  `node_modules/`; the plugin source lives in its own repo
  (`dsh-gpu-housekeeper`). The README link is the only pointer —
  fine, but the parent checkout should not imply a vendored copy.
- Still true: no git tags, no CI, `.env`/`service/state/`
  gitignored, `docker.sock` mounted (root-equivalent), `command/subagent.py`
  present and stdlib-only, fleet hostnames absent from core code
  (only installers/comments/benchmarks).

**Updated P0 for open-weights sharing:** (1) describe the three
routing regimes accurately; (2) fix the `PEERS` separator; (3)
add single-host Ollama-only and llama.cpp-only quick starts that
state which models must be pre-installed and how to opt into
housekeeper-mediated pulls; (4) canonicalize the deploy path
(`begin.sh` vs `docker compose up`).
