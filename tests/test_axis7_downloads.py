"""experiments/axis7_downloads: the Axis 7 upper-bound instrument (ADR 0028).

Pure functions over an injected series; the one fetch goes through an
injected opener. No test touches the network."""

import io
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import axis7_downloads as ax  # noqa: E402


def _series(*pairs):
    return [(date.fromisoformat(day), n) for day, n in pairs]


def test_parse_series_sorts_and_types():
    payload = {"data": [
        {"date": "2026-12-03", "downloads": 4},
        {"date": "2026-11-14", "downloads": 2},
    ]}
    assert ax.parse_series(payload) == _series(("2026-11-14", 2), ("2026-12-03", 4))


def test_the_window_is_the_pinned_one():
    # ADR 0028: acceptance through the gate review. Changing these is a
    # re-pin, not a code change.
    assert (ax.WINDOW_START, ax.WINDOW_END) == (date(2026, 11, 14), date(2027, 2, 12))
    assert ax.BAR == 25


def test_window_cuts_both_ends():
    series = _series(
        ("2026-11-13", 9), ("2026-11-14", 2), ("2027-02-12", 3), ("2027-02-13", 7)
    )
    assert ax.in_window(series, ax.WINDOW_START, ax.WINDOW_END) == _series(
        ("2026-11-14", 2), ("2027-02-12", 3)
    )


def test_upper_bound_subtracts_only_in_window_exclusions():
    series = _series(("2026-11-14", 2), ("2026-12-03", 4), ("2026-12-04", 5))
    ours = (("2026-09-17", 1, "before the window"), ("2026-12-04", 2, "closeout"))
    ub = ax.upper_bound(series, exclusions=ours)
    assert ub["raw_downloads"] == 11 and ub["active_days"] == 3
    assert ub["excluded"] == 2  # the launch-day row is outside the window
    assert ub["upper_bound"] == 9
    assert [what for _, _, _, what in ub["exclusions_applied"]] == ["closeout"]


def test_an_exclusion_waits_until_the_log_covers_its_day():
    # the log runs about a day behind: an install made today is not in the
    # raw count yet, so subtracting it now would take it off twice
    ub = ax.upper_bound(_series(("2026-12-03", 4)), exclusions=(("2026-12-04", 2, "today"),))
    assert ub["excluded"] == 0 and ub["upper_bound"] == 4
    assert ub["exclusions_applied"] == []


def test_an_exclusion_is_capped_by_its_days_downloads():
    # a row that claims more than the day holds removes only what is there
    ub = ax.upper_bound(_series(("2026-12-03", 1)), exclusions=(("2026-12-03", 3, "over-recorded"),))
    assert ub["upper_bound"] == 0 and ub["excluded"] == 1
    assert ub["exclusions_applied"] == [(date(2026, 12, 3), 3, 1, "over-recorded")]


def test_two_exclusion_rows_on_one_day_take_only_what_the_day_holds():
    # the table is kept by hand, so two rows can name one day: the second
    # must not subtract the whole day again and drive U below zero
    series = _series(("2026-12-03", 2))
    ours = (("2026-12-03", 2, "dev box"), ("2026-12-03", 2, "cold install"))
    ub = ax.upper_bound(series, exclusions=ours)
    assert ub["excluded"] == 2 and ub["upper_bound"] == 0
    # rows are applied in table order, so "cold install" sorts first and
    # takes the day; "dev box" finds it spent
    assert [(what, taken) for _, _, taken, what in ub["exclusions_applied"]] == [
        ("cold install", 2), ("dev box", 0)
    ]
    assert "2026-12-03  2  cold install" in ax.format_report(ub, confirmed=0, series=series)
    assert "2026-12-03  0 of 2  dev box" in ax.format_report(ub, confirmed=0, series=series)


def test_upper_bound_is_a_ceiling_not_a_count():
    # nothing excluded: U is every download, whoever made it
    ub = ax.upper_bound(_series(("2026-12-01", 3)), exclusions=())
    assert ub["upper_bound"] == 3
    assert ub["excluded"] == 0 and ub["exclusions_applied"] == []


def test_verdict_three_way():
    assert ax.verdict(upper=5, confirmed=25) == "met"       # confirmations clear the bar alone
    assert ax.verdict(upper=24, confirmed=0) == "failed"    # even the ceiling falls short
    assert ax.verdict(upper=100, confirmed=0) == "unproven"
    assert ax.verdict(upper=100, confirmed=24) == "unproven"
    assert ax.verdict(upper=25, confirmed=0) == "unproven"  # exactly at the bar is not below it


def test_fetch_series_reads_the_log_through_the_injected_opener():
    seen = {}

    class _Response(io.StringIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(url, timeout=None):
        seen["url"], seen["timeout"] = url, timeout
        return _Response(json.dumps({"data": [{"date": "2026-12-03", "downloads": 4}]}))

    assert ax.fetch_series(urlopen=fake_urlopen) == _series(("2026-12-03", 4))
    assert seen["url"] == ax.SERIES_URL
    assert seen["timeout"] > 0


def test_exclusion_table_is_well_formed():
    # maintained by hand: a malformed row would silently vanish from U
    assert ax.MAINTAINER_INSTALLS, "record every install from the index by a project machine"
    for day, n, what in ax.MAINTAINER_INSTALLS:
        date.fromisoformat(day)
        assert isinstance(n, int) and n > 0
        assert what


def test_report_states_the_range_and_the_verdict():
    ours = (("2026-12-04", 2, "closeout smoke"),)
    quiet = _series(("2026-11-20", 2), ("2026-12-04", 5))
    out = ax.format_report(ax.upper_bound(quiet, exclusions=ours), confirmed=0, series=quiet)
    assert "raw downloads   7 on 2 days" in out
    assert "upper bound U   5" in out       # 7 raw, 2 ours
    assert "2026-12-04  2  closeout smoke" in out
    assert "log through     2026-12-04" in out
    assert "verdict         failed" in out  # even the ceiling is under the bar

    busy = quiet + _series(("2026-12-05", 40))
    out = ax.format_report(ax.upper_bound(busy, exclusions=ours), confirmed=0, series=busy)
    assert "upper bound U   45" in out
    assert "verdict         unproven" in out  # downloads clear the bar; nobody has confirmed

    over = _series(("2026-12-03", 1))
    ub = ax.upper_bound(over, exclusions=(("2026-12-03", 3, "over-recorded"),))
    assert "2026-12-03  1 of 3  over-recorded" in ax.format_report(ub, confirmed=0, series=over)


def test_report_lists_the_series_so_the_total_can_be_re_summed():
    # the design promised "the series and U"; a total nobody can re-add by
    # hand is not re-derivable. Only the window's days, not the whole log.
    series = _series(("2026-11-13", 9), ("2026-11-20", 2), ("2026-12-04", 5), ("2027-02-13", 7))
    ub = ax.upper_bound(series)
    out = ax.format_report(ub, confirmed=0, series=series)
    # two tokens: a day and its count, unlike the exclusion rows below them
    listed = [line for line in out.splitlines()
              if line.startswith("    20") and len(line.split()) == 2]
    assert listed == ["    2026-11-20  2", "    2026-12-04  5"]
    assert sum(int(line.split()[-1]) for line in listed) == ub["raw_downloads"]  # re-derivable


def test_main_prints_json_without_touching_the_network(monkeypatch, capsys):
    monkeypatch.setattr(ax, "fetch_series",
                        lambda: _series(("2026-12-03", 4), ("2026-12-04", 5)))
    assert ax.main(["--confirmed", "1", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["window"] == ["2026-11-14", "2027-02-12"]
    assert out["log_through"] == "2026-12-04"
    assert out["series"] == [["2026-12-03", 4], ["2026-12-04", 5]]
    assert out["raw_downloads"] == 9 and out["excluded"] == 2 and out["upper_bound"] == 7
    assert out["confirmed"] == 1 and out["verdict"] == "failed"  # ceiling under the bar
