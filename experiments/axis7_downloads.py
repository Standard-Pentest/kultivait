"""Axis 7 install counting — the upper-bound instrument (ADR 0028).

Track 6's exit criterion is "N=25 cold installs in 90 days". The product
cannot count installs (ADR 0025: no transmit code path exists), so this
reads the one signal that does not need it: PyPI's public download log,
through pypistats.org. It prints the pinned window's raw downloads,
subtracts the installs by the project's own machines recorded in
MAINTAINER_INSTALLS, and prints the upper bound U. The lower bound C —
installs confirmed by their own action — is in no log; pass it with
--confirmed.

A download is one fetched distribution file: not a person, and not
necessarily a first install. U is a ceiling.

Usage:
    uv run python experiments/axis7_downloads.py [--confirmed N] [--json]
"""

import argparse
import json
import urllib.request
from datetime import date

WINDOW_START = date(2026, 11, 14)  # Track 6 acceptance
WINDOW_END = date(2027, 2, 12)     # the gate review: the window's 90th day
BAR = 25
SERIES_URL = "https://pypistats.org/api/packages/kultivait/overall?mirrors=false"

# (day, downloads, what): every install from the index by a project machine.
# Add a row whenever one happens — an unrecorded install inflates U.
MAINTAINER_INSTALLS = (
    ("2026-09-17", 1, "v0.4.1 Axis 7 verification (isolated $HOME)"),
    ("2026-12-04", 2, "v0.5.0 closeout: dev-box reinstall + isolated-venv cold install"),
)


def parse_series(payload: dict) -> "list[tuple[date, int]]":
    """[(day, downloads)] from a pypistats `overall` payload, sorted. Days
    with no downloads are simply absent from the log."""
    return sorted(
        (date.fromisoformat(row["date"]), int(row["downloads"])) for row in payload["data"]
    )


def in_window(series, start: date, end: date) -> "list[tuple[date, int]]":
    return [(day, n) for day, n in series if start <= day <= end]


def upper_bound(
    series, start: date = WINDOW_START, end: date = WINDOW_END,
    exclusions=MAINTAINER_INSTALLS,
) -> dict:
    """U: every download in the window a distinct stranger, less the
    installs known to be the project's own. An exclusion waits until the
    log covers its day (the log runs behind) and takes only what that day
    still holds, so the table never subtracts more than a day's downloads
    — two rows can name one day."""
    rows = in_window(series, start, end)
    left = dict(rows)  # what each day still holds, taken down row by row
    through = series[-1][0] if series else None
    applied, excluded = [], 0
    for day, recorded, what in sorted(exclusions):
        day = date.fromisoformat(day)
        if not start <= day <= end or (through is not None and day > through):
            continue
        taken = min(recorded, left.get(day, 0))
        left[day] = left.get(day, 0) - taken
        applied.append((day, recorded, taken, what))
        excluded += taken
    return {
        "raw_downloads": sum(n for _, n in rows),
        "active_days": len(rows),
        "excluded": excluded,
        "upper_bound": sum(n for _, n in rows) - excluded,
        "exclusions_applied": applied,
    }


def verdict(upper: int, confirmed: int, bar: int = BAR) -> str:
    """ADR 0028's rule, committed before the rest of the window was read:
    confirmations clear the bar on their own; even the ceiling falls short;
    in between, the gate review decides."""
    if confirmed >= bar:
        return "met"
    if upper < bar:
        return "failed"
    return "unproven"


def fetch_series(url: str = SERIES_URL, urlopen=urllib.request.urlopen) -> "list[tuple[date, int]]":
    with urlopen(url, timeout=30) as response:
        return parse_series(json.load(response))


def format_report(ub: dict, confirmed: int, series) -> str:
    through = f"{series[-1][0]}" if series else "no data"
    lines = [
        f"Axis 7 — cold installs, {WINDOW_START} .. {WINDOW_END} (ADR 0028)",
        f"  log through     {through} (the PyPI download log runs about a day behind)",
        f"  raw downloads   {ub['raw_downloads']} on {ub['active_days']} days",
    ]
    # the window's days, so the total above can be re-summed by hand
    lines += [f"    {day}  {n}" for day, n in in_window(series, WINDOW_START, WINDOW_END)]
    lines.append(f"  ours excluded   {ub['excluded']}")
    for day, recorded, taken, what in ub["exclusions_applied"]:
        # "taken of recorded" flags a row the day's downloads could not cover
        count = f"{taken}" if taken == recorded else f"{taken} of {recorded}"
        lines.append(f"    {day}  {count}  {what}")
    lines += [
        f"  upper bound U   {ub['upper_bound']}   every remaining download a distinct stranger",
        f"  confirmed C     {confirmed}   installs confirmed by their own action",
        f"  verdict         {verdict(ub['upper_bound'], confirmed)}   "
        f"bar {BAR}: C >= {BAR} met · U < {BAR} failed · else unproven",
    ]
    return "\n".join(lines)


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--confirmed", type=int, default=0,
                        help="lower bound C: installs confirmed by their own action")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    series = fetch_series()
    ub = upper_bound(series)
    if args.json:
        print(json.dumps({
            "window": [str(WINDOW_START), str(WINDOW_END)],
            "log_through": str(series[-1][0]) if series else None,
            "bar": BAR,
            "series": [[str(day), n] for day, n in in_window(series, WINDOW_START, WINDOW_END)],
            **{k: v for k, v in ub.items() if k != "exclusions_applied"},
            "exclusions_applied": [
                [str(d), recorded, taken, what]
                for d, recorded, taken, what in ub["exclusions_applied"]
            ],
            "confirmed": args.confirmed,
            "verdict": verdict(ub["upper_bound"], args.confirmed),
        }, indent=2))
    else:
        print(format_report(ub, args.confirmed, series))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
