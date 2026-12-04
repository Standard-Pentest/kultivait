# Axis 7 install counting — design

**Date:** 2026-12-04
**Request:** Track 6's exit criterion is "N=25 cold installs in 90d (Axis
7)". Nothing defines how a cold install is counted, and the product cannot
count one: ADR 0025 holds that no network transmit code path exists. This
spec proposes a measurement protocol and a clock, for the operator to pin.

**Status: pinned 2026-12-04.** The operator took both recommendations below
the day this was written; ADR 0028 is the record of the clock and the
estimator, and this document is the reasoning that led to it.

## Problem

Three things are wrong with the criterion as it stands.

1. **Its wording survives only secondhand.** The decision memo was discarded
   with the AIWG control plane on 2026-12-03. `STATE.md` says "N=25 cold
   installs in 90d (Axis 7)"; a session memory adds "within 90d of
   release-object publication". Neither is the pin.
2. **The clock has three readings**, and they differ by twelve weeks.
3. **"Distinct cold install" is not observable** under the zero-telemetry
   invariant, and cannot be made observable without breaking it.

| Reading | Window | Downloads so far |
|---|---|---|
| Release object (v0.4.0's, published 2026-09-17) | 2026-09-17 → 2026-12-16 | 175 |
| Acceptance (2026-11-14); the gate review is the window's 90th day | 2026-11-14 → 2027-02-12 | 16 |
| v0.5.0 publication (2026-12-04) | 2026-12-04 → 2027-03-04 | none recorded yet |

## What the index already shows

PyPI publishes a download log for every project. Reading it through
pypistats.org (the series runs a day behind; through 2026-12-03):

| Window | Downloads |
|---|---|
| Whole series, 78 days | 175 |
| Launch day, 2026-09-17 | 90 |
| 2026-09-18 → 2026-11-13 | 69, on 30 distinct days |
| 2026-11-14 → 2026-12-03, since the Track 6 decision | 16, on 8 distinct days |

A download is one fetched distribution file: not a person, and not
necessarily a first install. Only 13 of the 175 came from clients that report
a platform (5 macOS, 8 Linux); the other 162 report nothing, so no filter can
separate people from machines. Maintainer installs are in there too: every
Axis 7 run and every cold-install smoke is a download, and nothing records
which. The repository side agrees with the index: 4 stars, 1 fork, 17 unique
cloners in GitHub's 14-day traffic view.

So the ceiling on installs is 85 outside launch day for the whole 78 days,
and 16 in the 20 days since the decision. The number of human strangers among
them is unknown and probably small. That is the finding that matters for the
gate review: the instrument is the easy part, and there is little to count.

## Constraints

- ADR 0025: pull-only exports, no network transmit code path, the launch
  checklist's telemetry axis, the landing's "0 bytes of telemetry phoned
  home". All stay untouched.
- The repo's measurement culture: bars are committed before runs (ADR 0022)
  and yardsticks are pinned for a season (ADR 0024). An estimator chosen
  after seeing the numbers is not a measurement.

## Considered options

- **Passive index statistics — recommended.** Free, retrospective (the
  whole window already has data), and no product code. It yields an upper
  bound only, and it cannot be cleaned up much.
- **Pull-only confirmations — recommended, alongside.** The project already
  works this way. An intake application, a partner export received, or a
  reply to an install roll-call is one confirmed install by that person's
  own action. It yields a lower bound, and only from people who engage.
- **An install-receipt command** (`kultivait report --install-receipt`):
  pull-only, so compliant, and gives a distinct install id to count. It needs
  the salt fix below first, and it only helps if strangers are willing to
  run a command and paste its output. Deferred until the upper bound shows
  enough volume for the lower bound's blind spot to matter.
- **An opt-in install ping at first `init`.** Near-exact counts, and it adds
  a network transmit code path to the product. Rejected: it contradicts
  ADR 0025, launch axis 2, and a public claim, and would need all three
  amended.
- **Social proxies** (stars, clones, views). Directionally useful, not
  installs. Not part of the number.

## Design

**Upper bound, U.** Downloads of any kultivait distribution file during the
window, minus a maintained exclusion table of maintainer installs (date,
count, what). U is reported together with the raw count and the table, so a
reader can re-derive it.

**Lower bound, C.** Distinct installs confirmed by their own action: an
intake application, an export received, or a roll-call reply. Each source is
named in the record with its count.

**Verdict rule, committed before the numbers are read.**

- `C ≥ 25`: met.
- `U < 25`: failed.
- Anything between: unproven. The gate review decides on the rest of the
  evidence, and should expect this outcome: at the current rate U will clear
  the bar on raw downloads while C stays near zero.

**Where the record lives.** ADR 0028 carries the clock, this estimator, the
verdict rule, and the exclusion table, so the criterion stops depending on a
gitignored state file. A maintainer-run script,
`experiments/axis7_downloads.py`, prints the series and U for the window. It
uses only the standard library, lives outside the package, and is the first
implementation step after the pin.

## Found along the way: `kultivait init` rotates the install salt

`privacy.ensure_install_salt` appends `install_salt` to the config file, so
it lands inside `[distill]`, and `save_config` does not write it back.
Verified 2026-12-04: the salt survives repeated reads but not a second
`kultivait init`, after which every `repo_hash` for the same repository
changes. ADR 0025 calls the salt per-install. This splits one partner's
history across two hashes and makes the exit protocol's purge by repo hash
incomplete. It is a prerequisite for any receipt-based counting and a defect
in its own right; it is not fixed here.

## Out of scope

- Distribution. Nothing here makes an install likelier; that is Path A's own
  work (installer friction, agent auto-integration).
- The second exit criterion, two herd dogfood integrations.
- Any transmit code path.

## Verification

The series, today, with no tooling:

```bash
curl -s https://pypistats.org/api/packages/kultivait/overall?mirrors=false \
  | python3 -c "import json,sys; [print(r['date'], r['downloads']) for r in json.load(sys.stdin)['data']]"
```

After the pin: the script's window sums match a hand sum of this series; an
exclusion row lowers U by what its day's downloads can cover, and not
before the log reaches that day; and the suite stays green.

## Decisions, taken 2026-12-04

Both recommendations were put to the operator the day this was written and
both were taken. ADR 0028 carries them.

1. **The clock.** *Recommended: the acceptance reading, 2026-11-14 →
   2027-02-12.* The gate review falls on that window's 90th day exactly,
   which is what a review of a 90-day criterion would be expected to do, and
   "retunable at the gate review" only makes sense if the window ends there.
   Choosing the v0.5.0 reading instead is a re-pin and should be recorded as
   one.
2. **The mechanism.** *Recommended: passive index statistics as the upper
   bound plus pull-only confirmations as the lower bound, with the three-way
   verdict.* It is the only option that changes no product code and no
   public claim, and it can be in place before the next download.

The bar itself: the pin calls it retunable. Leave N=25 where it is until the
gate review and let the verdict rule speak; retune there if the verdict is
unproven.
