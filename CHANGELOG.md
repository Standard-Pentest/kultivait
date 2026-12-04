# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Eight defects from a full audit of the repository — what a model is told
its tools returned, what a rewrite keeps when something else is writing, and
what a client is told when a provider fails midway.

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
