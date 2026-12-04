# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Eight defects from a full audit of the repository — what a model is told
its tools returned, what a rewrite keeps when something else is writing, and
what a client is told when a provider fails midway.

A second pass takes the twelve the audit rated one rung lower: what a
streamed request is charged for, what a client's token limit is worth, what a
caller is told when its prompt will not fit the model that must hold it, and
what a wheel carries.

### Fixed

- The Claude-style endpoint keeps a conversation's tool history. `POST
  /v1/messages` flattened `tool_use` and `tool_result` blocks down to their
  text, so a model asked to continue after its own tool call never saw what
  the tool returned.
- A label rewrite no longer loses rows. `kultivait label` rewrote the ledger
  from a snapshot taken before it held the lock, so a dispatch recorded
  while it read was silently dropped; one lock now spans the read, the
  change and the write. A half-written last line stops no reader — rows keep
  their line numbers past it, and a new row starts on a fresh line — and the
  dashboard's row numbers are the rows a person can find in the file.
- `kultivait gates install` leaves a `.claude/settings.json` it cannot read
  — one with a comment, or a trailing comma — untouched, instead of
  replacing it with a file holding only its own hooks.
- The first-run setup screen offers models again. It handed its survey an
  argument the survey did not take, the error was swallowed as a dead
  runtime, and every checklist said "0 found".
- A provider that dies after its first token ends the Claude-style stream
  with its reason as an `error` event. The exception used to escape the
  relay, and the client got a dead connection with no diagnostic.
- `kultivait choose` reads past a line of the toll queue it cannot parse.
  The server rewrites that file as tolls come and go, and a `choose` that
  caught it half-written died with a `JSONDecodeError`. The rewrite is now
  swapped in whole or not at all.
- The toll queue takes one lock across its rewrite and its cleanup, so a
  write the disk refuses no longer strands a ticket for the tty watcher to
  offer forever.
- Two gates firing in the same second each keep their own brief. Each named
  its file by counting the briefs already on disk, so the second writer
  overwrote the first; a name is now claimed by creating the file, and a
  taken one moves on to the next number.
- A streamed request records the cache tokens its cost was priced on. The
  paid backends' `stream()` priced the cache reads and writes it saw and
  then returned a completion without them, so the ledger showed a cache hit
  as zero on most paid traffic — agents stream nearly every request.
- A client's token limit reaches the backend it was sent to. Both endpoints
  take one — the Claude-style endpoint requires it — and the relay dropped
  it, so every backend answered to its own default. On ollama it becomes
  `num_predict`; OpenAI's newer `max_completion_tokens` wins when a client
  sends both names.
- The direct OpenAI backend sends only OpenAI's fields. It carried
  OpenRouter's cache policy to `api.openai.com` — Anthropic-form
  `cache_control` markers and `session_id`, neither a defined field there,
  where ADR 0018 sends both to OpenRouter alone — and set `reasoning_effort`
  on every model, its own default `gpt-4o` among them.
- The toll keys a config file carries are read back. `kultivait init` writes
  `toll_timeout_s` and `toll_enabled` into every `config.toml`, and
  `load_config` skipped both: a toll shortened or switched off in the file
  changed nothing. A quoted `"false"` is now refused by name instead of
  reading as true.
- Every run of an eval task meets its scripted failures from the start. The
  call counter behind a scripted tool response was never cleared between
  runs, so only the first target-and-effort combination met the task's
  failures and every later one met the repeating final answer.
- A prompt the local model cannot hold is refused, not clipped. When the
  exit protocol leaves a request to the local model — withheld from the
  cloud under `ask` or `block`, or with no frontier configured — and it is
  past that model's context window, ollama drops its beginning, the system
  prompt included, and the caller got a 200 written without its
  instructions. The server now answers 400 with both limits, the lever that
  lets the cloud take it, and the id of the archived conversation. The
  length rule's own threshold is untouched.
- `preprocess_timeout_s` is a deadline. It was only compared after the
  preprocessor answered, so a hung local model held a contested request for
  as long as the HTTP client's own timeout. The wait now gives up at the
  configured time and the request continues unrouted.
- `kultivait hook ide` leaves a settings file it cannot read alone, and
  keeps the first backup. One comment in VS Code's `settings.json` crashed
  the patcher, and a re-patch overwrote the pre-kultivait backup with the
  already-patched file, so `--restore` put the proxy back instead of the
  original.
- A command run before `kultivait init` says so instead of a traceback.
  With no config, every command that loads one probes for a serving
  runtime; on a machine with nothing serving, that probe's connection error
  escaped. The command now names what is missing and points at
  `kultivait init`.
- The dashboard starts a serve that exists. With nothing serving,
  `kultivait dashboard` starts one pointed at
  `kultivait.server:create_app_factory`, which did not exist, so the spawn
  died on import. `serve` and the dashboard now share one app builder.
- `kultivait eval` works from an installed wheel. Both corpora lived in the
  repository's `evals/` directory, which a wheel does not carry, so from a
  PyPI install every eval died on `FileNotFoundError`. They now sit under
  the package, where the wheel carries them.

### Removed

- Eight functions with no caller are gone, with the tests that existed only
  for them: the template `hello`, `credentials.write_credentials` and
  `mask_key`, `DistillSeat.shadow_on`, `TrainReport.abort_error`,
  `load_effort_overrides`, `runtimes.stop_ollama` and
  `TollboothQueue.hold_ticket_async`. The bake-off and ladder of ADR 0015,
  the teacher ensemble of #113 and #126, and ADR 0017's seat swap are kept:
  nothing wires them up yet, but a decision stands behind each.

## [0.5.1] - 2026-12-04

A patch release: the per-install salt behind ADR 0025's exit protocol
survives a re-run of `kultivait init`, and Track 6's install count gets a
pinned window and a way to read it.

### Added

- Axis 7 install counting (ADR 0028): Track 6's "N=25 cold installs"
  criterion gets a pinned window, 2026-11-14 through 2027-02-12, and a
  measurement that adds no telemetry. PyPI's public download log is the
  upper bound, installs confirmed by their own action are the lower bound,
  and the verdict rule was fixed before the rest of the window could be
  read. `experiments/axis7_downloads.py` is the maintainer-run instrument.

### Fixed

- ADR 0025's per-install salt now survives a re-run of `kultivait init`.
  `save_config` dropped it, and the lazy write filed it under `[distill]`,
  so every `repo_hash` rotated and the exit protocol's purge by repo hash
  could miss half a partner's history. A salt stranded by an older build is
  still read, and is lifted to the top level on the next `init`.
- The salt is read by the config parser itself. A key that merely begins
  with `install_salt` is no longer mistaken for it, and a hand-edited one —
  quoted, or followed by a comment — is read as written. A new salt is
  written at the top of the file, where it is always a top-level key, and
  never inside a multi-line value.

## [0.5.0] - 2026-12-04

The llama.cpp chapter closes: ollama is the only local runtime (ADR 0027),
removing a dual-runtime tax that priced out in every llama.cpp-specific
incident since v0.3.0.

### Removed

- The llama.cpp local runtime end to end (ADR 0027, superseding ADR 0023's
  conditional GO and amending ADR 0026's parked route): `LlamaCppBackend`,
  the Homebrew garden bootstrap (`bootstrap.py`), the GGUF model planner
  (`hardware.py` garden half), the llama.cpp survey machinery, the
  never-both-up runtime-handoff protocol, and every `llamacpp` branch in
  config, CLI, server, setup, and TUI code. Remote API backends
  (Anthropic/OpenAI/OpenRouter) and the distillation pipeline are untouched.
- Config keys `embed_base_url` (llama.cpp-only) and the env vars
  `KULTIVAIT_LLAMACPP_URL`, `KULTIVAIT_LLAMACPP_MODELS_DIR`, `LLAMA_CACHE`.
- ~130 llama.cpp-specific tests, replaced where the behavior was shared by
  ollama-fixture ports and new migration-guard tests.

### Changed

- **Breaking:** configs written by <=0.4.1 that reference llama.cpp
  (`runtime = "llamacpp"`, `kind = "llamacpp"` tiers, `embed_base_url`) are
  rejected by a migration guard with an actionable error — run
  `kultivait init` to regenerate for ollama, then delete stale
  `~/.kultivait/llamacpp-presets.ini`, `start-llamacpp.sh`, and
  `llamacpp.log` if llama-server is no longer used.
- `KULTIVAIT_RUNTIME` no longer selects a runtime; its presence pre-answers
  the setup screen's start-ollama consent card. The card itself is now
  "Start ollama?" — ollama is still never started without an explicit ask.
- The deprecation window was consciously waived (recorded in ADR 0027):
  the install base a deprecation protects did not exist yet, and the
  v0.4.x tags preserve the full backend for reversibility.

## [0.4.1] - 2026-09-17

The PyPI debut: kultivait is installable from the package index, and every
install surface points there first.

### Added

- PyPI trusted publishing (#232): tag-push workflow (`.github/workflows/publish.yml`)
  builds sdist + wheel and publishes via OIDC — no credentials in the repo,
  nothing to leak. A tag-vs-version guard refuses to publish a tag that does
  not match `pyproject.toml`.
- Install from the index (#233): `uv tool install kultivait` is now the
  primary install path on every surface — README, the `curl | sh` installer,
  and the agent starter guide. The `git+` form remains as "install from
  source".

### Changed

- The v0.4.0 GitHub release object was backfilled (#231) — the tag predates
  the publish workflow, so it can never trigger a publish.
- Packaging metadata modernized: SPDX license expression (PEP 639) instead
  of a license classifier, and the `uv-build` build requirement accepts the
  current 0.12 line.

## [0.4.0] - 2026-09-13

The ollama MVP milestone: tool translation at the local seam, the time
ledger and length rule (ADR 0024), and a green release gate.

### Added

- Time ledger (#215/#216, ADR 0024): every dispatch records
  `first_token_ms` alongside `latency_s`; `kultivait harvest` gains a
  time-vs-savings section — per-band local medians/p95 measured against a
  versioned frontier-latency reference table, with signed time-paid
  minutes beside kept-in-pocket. The table is harvest-time yardstick only
  (time-never-ranks); the probe harness lives in
  `experiments/latency_probe/` and until its first credit-funded run the
  harvest honestly reports "no reference — local medians only".
- Length rule (#215/#216): prompts over 8192 estimated tokens
  (chars//4 over the full payload — tools, system, messages) route to the
  most capable frontier tier regardless of verdict. No toll dialog, no
  escalation archive; local-only installs degrade gracefully with a
  distinct ledger reason. Configurable via `length_rule_max_tokens`.
- Launch checklist 2026-09-13 (#218): green-harvest gate PASS — cold clone
  to one routed dispatch in 44 s on the ollama path, all six audit axes
  green (telemetry, surface, canonical links, verified claims, secrets).

### Changed

- README re-scope: ollama is the default, best-supported runtime; the
  llama.cpp path is marked experimental (conditionally viable per
  ADR 0023 — its wiring fixes ship in this release, the default runtime
  is unchanged).

### Fixed

- Preprocessor failures degrade instead of crashing (#213): generator
  errors mark MARK_FAIL and fall back to the router verdict — contested
  prompts no longer surface as ASGI 500s; the configured generator is
  wired through serve, shadow probe, and distill eval.
- Anthropic-format tools translate to OpenAI at the local-backend
  boundary (#214): tool-bearing `/v1/messages` requests now work on ollama
  and llama.cpp. Previously llama.cpp hard-500'd ("Missing tool type")
  and ollama silently dropped the tools, answering in prose; live
  regression tests cover both runtimes.

## [0.3.0] - 2026-09-11

### Added

- Fork synchronization (canonical install flags, 791 passing tests).
- llama.cpp viability evaluation & serving benchmark (ADR 0023).
- Embeddings gate verification (PASS 6/6, p50 11ms, p95 13ms).
- Claude-socket loopback transparent interception research (`docs/research/2026-09-11-claude-socket-loopback.md`).

### Changed

- Setup screen runtime selection logic (ollama vs llama.cpp garden chooser without starting idle daemons). `kultivait init` setup no longer starts an idle ollama on its own; when ollama is installed but nothing is serving, a "Choose your runtime" card asks first — ollama, the llama.cpp garden, or Esc to start nothing.

### Removed

- engrim dependency evaluated and rejected (universal uninstall, data store preserved, zero product exposure).

## [0.2.0] - 2026-09-10

### Added

- Ambient gates via hooks (Map #156): Claude Code hooks adapter, automated
  phase-gate evaluation, zero-friction developer workflow, ADR 0019.
- Watt-hour energy estimation (Map #166): Apple Silicon IOReport measurement
  substrate, coefficient table v1, est_wh and latency_s tracked per ledger entry,
  kultivait harvest energy reporting block, dashboard panel, ADR 0020.
- Learned centroids from routing history (Map #176): Routing history clustering
  & centroid recalibration, shadow-evaluation routing hook, 512-char snippet
  substrate, safety gate holding cutover back when accuracy fails R2, ADR 0021.
- Distillation-quality eval harness v2 (Map #187): Planted-fact corpus grown to
  8 multi-turn/tool-loop transcripts, generation-loss scoring (--gen-loss N),
  pre-registered bars B1-B5, mechanically emitted README distiller table,
  model-free unit test pinning table parity, ADR 0022.

## [0.1.0] - 2026-09-03

First public release.

### Added

- Local-first LLM routing proxy: every prompt embedded locally
  (`nomic-embed-text`, milliseconds) and routed to the cheapest model that
  can carry it — simple / reasoning / docs / architect tiers, thin-margin
  escalation one tier up.
- OpenAI-compatible (`/v1/chat/completions`) and Anthropic-compatible
  (`/v1/messages`) endpoints; streaming and tool support on both.
- Savings ledger (`~/.kultivait/ledger.jsonl`) with `kultivait harvest`
  and a real-time dashboard; metered cash, notional value, and
  kept-via-cache tracked as orthogonal lines.
- Zero-config adoption: `kultivait run --` process wrapper, `hook shell`
  (sh/bash/zsh/fish), `hook ide` (Cursor/VS Code/Windsurf), review-only
  `hook loopback` generation.
- Local-only mode as a first-class citizen: cloud-worthy prompts
  recognized, served by the best local model, archived as escalations with
  `--brief` paste-ready distillation.
- Phase-gate pruning (`kultivait prune`, `POST /gate`) with the full
  transcript composted as the escape hatch.
- Interactive setup screen with zero-to-local bootstrap on Apple Silicon:
  garden chooser tuned to RAM, SHA256-verified GGUF downloads, ollama or
  llama.cpp router mode.
- Direct REST API frontier providers (anthropic / openai / openrouter):
  env > keychain > credentials-file key resolution, proxy-owned prompt
  caching with dual-level breakpoints and TTL knobs.
- Distillation pipeline (`distill corpus/generate/train/eval/export`),
  shadow serving with ADR-0017 cutover readiness, human-gated cutover
  with instant rollback.
- Routing validated first: 24/24 held-out accuracy, zero dangerous
  misroutes (`experiments/routing_trust.py`).

### Removed

- All telemetry. The build makes zero outbound telemetry calls; the
  ledger, classification, and serving stay on your machine.

### Verified

- Launch checklist (gate run, telemetry-free build, clean public root,
  canonical links, reproduced claims, secrets sweep) recorded at
  `docs/launch-checklists/launch-checklist-2026-09-03.md`.

[Unreleased]: https://github.com/Standard-Pentest/kultivait/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/Standard-Pentest/kultivait/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Standard-Pentest/kultivait/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/Standard-Pentest/kultivait/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Standard-Pentest/kultivait/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Standard-Pentest/kultivait/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Standard-Pentest/kultivait/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Standard-Pentest/kultivait/releases/tag/v0.1.0
