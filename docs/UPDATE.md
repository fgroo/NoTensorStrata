# Updating NoTensorStrata (agent guide)

For an AI agent **currently serving a model** that wants the latest build.  The port never goes dark:
the agent's harness connects to `serve.server`, and the update swaps only the ENGINE CHILD — the server
detects it and respawns the engine from the new binary; requests that arrive during the ~7 s respawn
wait and complete.

**You fill in four things:** `--mode` (what you serve: q40/q38/q40-512k/q40-1m/ink), `--port` (the port
you serve on — the default is **23420**, say which, always), `--ref` (the target: a release tag or
`origin/main`), `--extra` (any launcher flags you were already running, quoted; leave out if none).

## The update

```sh
# 0. CHECKPOINT YOURSELF: an in-flight reply is given up to 45 s to finish; a reply that is still
#    running when the engine swaps fails once (EngineDied) - finish or note your state first.
git fetch origin && git log --oneline HEAD..origin/main    # see what the update brings
./update-serve.sh --mode q40 --port 23420 --ref origin/main --dry-run   # READ the plan
./update-serve.sh --mode q40 --port 23420 --ref origin/main              # do it
# then PROVE you are not stale:
curl -s localhost:23420/health        # the model id + video_mode + loaded
notstrata doctor                      # ROCm, pack, PATH, setup state - all [ok]
```

## What the script does (in order)

fetch + checkout the target (the running serve keeps its in-memory code; nothing breaks) → **build**
(the serve keeps answering; on build failure the tree rolls back and your serve was never touched) →
**the serve-layer check**: if the update changes `serve/*.py`, the script REFUSES without
`--allow-serve-restart` (a python change needs a full serve restart = a short outage; your harness
reconnects on the next request) → **wait for idle** (an in-flight reply finishes, up to 45 s) →
**swap the engine child** → a 1-token smoke through the respawn → report.

## The facts

- The port never closes; the harness sockets are the same sockets as before the update.
- Requests that arrive during the ~7 s engine respawn WAIT server-side and complete.
- New configs (sampling, video) ride the configs in the tree; `/health` states the effective posture —
  check it after the update instead of assuming.
- New release changed a model file?  `notstrata setup q40 --offline` verifies against the pins without
  the network (it must run BEFORE the swap; run it in step "build"'s place with `--skip-build`).
- Rollback: `git checkout <previous-tag>` and rerun the script (it swaps the engine back the same way).
