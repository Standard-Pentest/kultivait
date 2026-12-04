# Launch checklists

Release qualification records, one per release. Each checklist walks the
launch axes against a fresh clone with an isolated `$HOME`, records a verdict
per axis, and ends with reproduction snippets. Each is a dated record of one
candidate tree.

| Release | Date | Record | Wayfinder ticket | Verdict | Suite at artifact time |
|---|---|---|---|---|---|
| v0.5.1 | 2026-12-04 | none — see below | — | not walked | 805 passed, 4 skipped |
| v0.5.0 | 2026-12-04 | none — see below | — | not walked | 763 passed, 4 skipped |
| v0.4.1 | 2026-09-17 | [launch-checklist-2026-09-17.md](launch-checklist-2026-09-17.md) | [#234](https://github.com/Standard-Pentest/kultivait/issues/234) | all 7 axes pass | 869 passed, 4 skipped |
| v0.4.0 | 2026-09-13 | [launch-checklist-2026-09-13.md](launch-checklist-2026-09-13.md) | [#218](https://github.com/Standard-Pentest/kultivait/issues/218) | all 6 axes pass (axis 3 after one fix) | 815 passed, 2 skipped |
| v0.3.0 | 2026-09-11 | none on record | — | — | — |
| v0.2.0 | 2026-09-10 | [launch-checklist-2026-09-10.md](launch-checklist-2026-09-10.md) | [#194](https://github.com/Standard-Pentest/kultivait/issues/194) | all 6 axes pass | 771 passed, 2 skipped |
| v0.1.0 | 2026-09-03 | [launch-checklist-2026-09-03.md](launch-checklist-2026-09-03.md) | [#140](https://github.com/Standard-Pentest/kultivait/issues/140) | all 6 axes pass | 713 passed, 2 skipped |

## The axes

1. **Green-harvest gate** — the README quickstart on a fresh clone: install,
   `init`, `serve`, one local completion, `harvest`, inside the 15-minute gate.
2. **No telemetry in the build** — no telemetry dependency in `pyproject.toml`,
   `uv.lock`, `src/`, or `landing/`, and every word-hit enumerated.
3. **No internal working files in the repo** — the public root is exactly the
   shipped surface.
4. **Canonical-home links** — upstream metadata set, the fork redirecting to it,
   and no fork-as-door links on shipped surfaces.
5. **README / landing / eval claims verified-true** — the public claims
   reproduced from the tree.
6. **Secrets sweep** — full history scanned for token shapes and committed key
   files.
7. **Cold install from PyPI index** — `uv tool install kultivait==<version>`
   from the live index, then the quickstart. Added with the PyPI debut and
   first walked for v0.4.1.

## v0.5.1

v0.5.1 is a patch release — the per-install salt survives a re-run of
`kultivait init` — and it added no install surface, no dependency and no
public claim. It shipped the lean way, like v0.5.0: no axis was formally
walked. The evidence that exists for it is the CI run on the tagged commit
and the publish run, both linked from its release object.

## v0.5.0

v0.5.0 removed the llama.cpp runtime (ADR 0027) and added no install surface,
and it shipped without a checklist: no axis was formally walked. The evidence
that exists for it is [CI run 47299445328](https://github.com/Standard-Pentest/kultivait/actions/runs/47299445328)
on the tagged commit, [publish run 47300253843](https://github.com/Standard-Pentest/kultivait/actions/runs/47300253843),
a cold install of `kultivait==0.5.0` from the index into a throwaway venv, and
a live `kultivait route` on a development machine.

## For the next release

Copy the newest checklist, walk every axis against the candidate tree in a
fresh clone, and add the row here before tagging.
