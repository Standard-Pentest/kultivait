# Remove llama.cpp runtime — design

**Date:** 2026-12-03
**Request:** Discontinue llama.cpp completely; ollama becomes the only local
serving engine (ADR 0027). Hard delete in the 0.5.0 slice — no deprecation
window (override recorded in the ADR; reversibility via the v0.4.x tags).

## Problem

llama.cpp is the original local runtime (ADR 0023, conditional GO) but has
cost a dual-runtime tax ever since: the GGUF garden bootstrap (`bootstrap.py`,
`hardware.py` plan half), a second SSE/tool dialect (`LlamaCppBackend`), the
never-both-up exclusivity protocol, llamacpp-only config pivots (#211), the
setup-screen garble (#198), and the provider-error hardening (5fe8736) that
llama-server 400s forced. ADR 0026 already rejected runtime expansion and
pinned ollama as default; the operator now removes the second runtime outright.

## Design

Selection is a string `kind` on `TierSpec` dispatched in four if/else chains,
plus `RUNTIME_URLS` and `Config.runtime`. Removal = deleting the `"llamacpp"`
arm at every point and collapsing the branches to ollama-only:

- **Deleted wholesale:** `bootstrap.py`; `LlamaCppBackend` (keep
  `merge_tool_call_deltas` + `anthropic_tools_to_openai` — shared with
  api_backends/OpenRouter); `hardware.py` garden half (`scan()`/`HardwareProfile`
  kept only if a surviving caller displays them); `runtimes.llama_up` /
  `LLAMA_URL` / `stop_llama`; the cli llama.cpp survey block
  (`_survey_llamacpp`, `_local_llamacpp_models`, `match_gguf_sizes`,
  `_gguf_dirs`).
- **Collapsed to ollama-only:** `_embed_batch` (cli), `_distill_generate_for`
  (cli), `server._default_preprocess_generate_for`, `_running_runtime` /
  `_detect_runtime`. `build_backends` loses the llamacpp leg.
- **Config:** `RUNTIME_URLS` → ollama-only; `embed_base_url` deleted (existed
  only for llama.cpp's `--embedding` server); `Config.runtime` +
  `chat_base_url` kept for forward-compat but validated to `"ollama"` only.
  `load_config` gains a migration guard: stale `runtime = "llamacpp"`, any
  `kind = "llamacpp"` tier, or `embed_base_url` → actionable error prompting
  `kultivait init` (a ≤0.4.1 config must fail clearly, never crash).
- **Setup stack:** `Preparation.have_llamacpp`, `SetupState.started_llamacpp`,
  the chooser/switch rows and `outcome_of` llama arm go; the "Choose your
  runtime" card becomes an ollama-consent card that still asks before starting
  (runtime-consent principle intact). `KULTIVAIT_RUNTIME` stays as a consent
  pre-answer; its value no longer selects a runtime.
- **Env vars deleted:** `KULTIVAIT_LLAMACPP_URL`, `KULTIVAIT_LLAMACPP_MODELS_DIR`,
  `LLAMA_CACHE` handling.
- The `#211` seat rule survives minus its llamacpp clause: a distill seat
  follows `distill_model`, never a hardcoded tag.

## Out of scope

Remote API backends, router, distill pipeline proper, dashboard, egress,
evals — structurally untouched. Historical docs (ADR bodies, specs, research,
launch checklists) stay as history. The two llama-server Homebrew services on
this Mac (:8080, :65101) are machine-level cleanup, not repo work.

## Verification

- `pytest -q` fully green; suite shrinks only by llama-specific deletions
  (~130 tests across `test_llamacpp_survey.py`, `test_bootstrap.py`,
  `test_hardware.py`, and partial prunes), plus new migration-guard and
  ollama-only-flow tests.
- `grep -ri 'llamacpp\|llama.cpp\|llama-server\|LlamaCpp' src/ tests/` → zero.
- Stale-config rejection covered by new tests (all three triggers).
- `python -m kultivait --help` + import smoke.
