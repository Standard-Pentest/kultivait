# Setup

`kultivait init` surveys your machine and writes `~/.kultivait/config.toml`.
On first run it opens an interactive setup screen. This guide covers what
that screen does. (llama.cpp support was removed in v0.5.0 — ADR 0027;
ollama is the only local runtime.)

## The setup screen

The screen runs a preparation checklist — hardware, runtime, survey — then
lands on one of two cards:

- **Nothing serving, ollama installed:** a "Start ollama?" consent card.
  Enter starts ollama (`brew services start ollama`, falling back to
  `ollama serve`) and lists its models as offerings, each with a parameter
  analysis. Esc moves on without starting anything. kultivait never starts
  ollama on its own — the card is the consent.
- **Already serving:** the chooser lists the models that runtime serves,
  with sizes and analysis. Enter on a model completes setup.

If ollama is neither installed nor running, the screen says there is nothing
to set up and Esc writes a virtual-tier config.

## Skipping and re-running

Esc on the setup screen is a normal way out. It still writes a virtual-tier
config and an onboarding marker (`~/.kultivait/onboarding.json`).
`kultivait init` is safe to re-run: finished steps are skipped.

`kultivait init --no-setup` skips the screen, and so does running with a
stdin that is not a TTY. `kultivait init --setup` reopens it on a completed
setup. Setting the `KULTIVAIT_RUNTIME` environment variable counts as
having answered the consent card, so the card is skipped (the value itself
no longer selects a runtime — there is only one).

## Upgrading from 0.4.x with a llama.cpp config

Configs written by 0.4.x that reference llama.cpp (`runtime = "llamacpp"`,
`kind = "llamacpp"` tiers, or `embed_base_url`) are rejected with an
actionable error instead of misbehaving. Run `kultivait init` to regenerate
`~/.kultivait/config.toml` for ollama, and delete the stale artifacts if you
no longer use llama-server: `~/.kultivait/llamacpp-presets.ini`,
`~/.kultivait/start-llamacpp.sh`, and `~/.kultivait/llamacpp.log`.

## Related

- [Runtime consent design](../superpowers/specs/2026-09-10-runtime-consent-design.md): why the start is always asked
- [ADR 0027](../adr/0027-remove-llamacpp-runtime.md): the removal decision
