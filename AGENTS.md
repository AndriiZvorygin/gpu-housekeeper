# GPU Housekeeper maintenance

From this repository's root, deploy with `command/begin.sh` and check
health with the `housekeeper` client in the consuming checkout
(`./housekeeper status`). See the [operator guide](README.md) for
platform prerequisites, [docs/agent-guide.md](docs/agent-guide.md) for
the caller contract, and [.env.example](.env.example) for configuration.

Rules that apply to every change:

- Status reads the whole fleet. Changes are local only: confirm the
  requested Linux host, authorization and idle queue first. Unknown is
  not idle. Never force a restart, clear durable state, unload models
  manually or bypass admission. Queued work does not block ordinary
  bounded submissions.
- Never test or deploy against the live Housekeeper until the change is
  thoroughly tested in a sandbox: run unit tests, `bash -n`, and config
  validation against a temp env file / temp copy first (for example
  `python3 -c ...` or a throwaway compose project name), and never point
  `begin.sh` / `docker compose up` / restart commands at the live service
  as a test. Only touch the live service after sandbox checks pass, the
  queue is confirmed idle, and the exact command/impact is known.
- Keep host settings private. Build artifacts before activation; no
  startup downloads, compilation, CPU fallback or readiness beyond
  60 seconds. Report host, command, before/after state and any
  unresolved error.

For code changes, start with [model selection](service/housekeeper_policy/models.py), [routing](service/housekeeper_policy/routing.py) or [metrics](service/housekeeper_policy/metrics.py). Use [the server](service/server.py) for HTTP handlers and state transitions. Run `python3 -m unittest discover -s service -p 'housekeeper_policy_test.py'` before the full `npm run test:gpu-housekeeper` in the consuming checkout.
