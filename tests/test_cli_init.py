"""cmd_init routing: TTY first-runs (or --setup) go through the setup
screen; --no-setup and non-TTY keep today's linear survey path. All probes
monkeypatched — no terminal, no runtimes, no real home dir."""

import argparse

import httpx

import kultivait.cli as cli
from kultivait import onboarding


def _linear_env(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_running_runtime", lambda: None)
    monkeypatch.setattr(cli, "_available_clis", lambda: [])
    monkeypatch.delenv("KULTIVAIT_RUNTIME", raising=False)
    monkeypatch.setattr(cli, "CONFIG_PATH", tmp_path / "config.toml")


def test_cmd_init_survives_bare_machine(monkeypatch, tmp_path):
    """No runtime anywhere: --no-setup init writes a virtual-tier config
    instead of crashing with a connection error."""
    _linear_env(monkeypatch, tmp_path)

    def refuse():
        raise httpx.ConnectError("nothing listening")

    monkeypatch.setattr(cli, "_survey_ollama", refuse)
    cli.cmd_init(argparse.Namespace(no_setup=True, setup=False))
    assert 'kind = "virtual"' in (tmp_path / "config.toml").read_text()


def test_cmd_init_no_setup_never_opens_screen(monkeypatch, tmp_path):
    _linear_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)  # TTY, but opted out
    monkeypatch.setattr(cli, "_run_setup_screen", lambda first_run: 1 / 0)
    monkeypatch.setattr(cli, "_survey_ollama", lambda: ([], {}))
    cli.cmd_init(argparse.Namespace(no_setup=True, setup=False))  # ZeroDivision if routed


def test_cmd_init_non_tty_stays_linear_even_on_first_run(monkeypatch, tmp_path):
    _linear_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: False)
    monkeypatch.setattr(cli, "_run_setup_screen", lambda first_run: 1 / 0)
    monkeypatch.setattr(cli, "_survey_ollama", lambda: ([], {}))
    monkeypatch.setattr(cli.onboarding, "ONBOARDING_PATH", tmp_path / "onboarding.json")
    cli.cmd_init(argparse.Namespace(no_setup=False, setup=False))
    assert (tmp_path / "config.toml").exists()
    assert not (tmp_path / "onboarding.json").exists()  # linear path never marks


def test_a_command_before_init_says_so_instead_of_a_traceback(monkeypatch, tmp_path):
    """With no config and nothing serving, any command that loads config
    died on httpx.ConnectError out of the runtime probe. A machine that has
    not been set up is not a dead proxy, and the way forward is
    `kultivait init`."""
    import pytest

    monkeypatch.setattr(cli, "CONFIG_PATH", tmp_path / "config.toml")

    def nothing_listening(url, timeout=None):
        raise httpx.ConnectError("nothing listening")

    monkeypatch.setattr(httpx, "get", nothing_listening)
    with pytest.raises(SystemExit) as stopped:
        cli.get_config()
    assert "kultivait init" in stopped.value.code
    assert not (tmp_path / "config.toml").exists()  # it points the way; it does not invent a config


def test_the_setup_screen_survives_the_production_survey_wiring(monkeypatch):
    """The screen hands its survey the runtime name. The survey it is wired
    to (cli.py: RealDriver(survey=_survey_ollama)) must take it, or the
    chooser lists no model; the screen swallows the error, so only this
    wiring test can see it."""
    from types import SimpleNamespace

    from kultivait import setup_screen

    models = [{"name": "qwen3:14b", "size": 9 << 30}, {"name": "llama3.1:8b", "size": 5 << 30}]

    def serving_models(url, timeout=None):
        return httpx.Response(200, json={"models": models}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", serving_models)
    driver = setup_screen.RealDriver(
        scan=lambda: SimpleNamespace(chip="fake", ram_gb=16.0),
        probe=lambda: "ollama",
        survey=cli._survey_ollama,
        clis=lambda: [],
    )
    prep = driver.prepare(lambda *event: None)
    assert prep.models == ("qwen3:14b", "llama3.1:8b")
    assert prep.sizes["qwen3:14b"] == 9 << 30


def _routing_env(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(cli.onboarding, "ONBOARDING_PATH", tmp_path / "onboarding.json")
    monkeypatch.setattr(cli, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(cli, "_survey_ollama", lambda: ([], {}))
    monkeypatch.setattr(cli, "_available_clis", lambda: [])
    monkeypatch.delenv("KULTIVAIT_RUNTIME", raising=False)


def _fake_screen(monkeypatch, exit, runtime=None, seen=None):
    """Patch the module boundary: routing tests exercise what cmd_init does
    with an outcome, not the screen itself (its suite covers that)."""
    def fake(first_run):
        if seen is not None:
            seen["first_run"] = first_run
        return cli.setup_screen.SetupOutcome(exit=exit, runtime=runtime)

    monkeypatch.setattr(cli, "_run_setup_screen", fake)


import re

def strip_ansi(text: str) -> str:
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)


def test_first_run_routes_to_screen_and_skip_writes_marker(monkeypatch, tmp_path, capsys):
    _routing_env(monkeypatch, tmp_path)
    _fake_screen(monkeypatch, "skipped")
    cli.cmd_init(argparse.Namespace(no_setup=False, setup=False))
    marker = (tmp_path / "onboarding.json").read_text()
    assert '"completed": true' in marker
    assert '"skipped": true' in marker
    assert (tmp_path / "config.toml").exists()  # skip still writes a virtual-tier config
    out = strip_ansi(capsys.readouterr().out)
    assert "re-run kultivait init anytime" in out


def test_completed_outcome_writes_unskipped_marker(monkeypatch, tmp_path):
    _routing_env(monkeypatch, tmp_path)
    _fake_screen(monkeypatch, "completed", runtime="ollama")
    cli.cmd_init(argparse.Namespace(no_setup=False, setup=False))
    assert '"skipped": false' in (tmp_path / "onboarding.json").read_text()
    assert (tmp_path / "config.toml").exists()


def test_closed_re_run_writes_nothing(monkeypatch, tmp_path):
    _routing_env(monkeypatch, tmp_path)
    _fake_screen(monkeypatch, "closed")
    cli.cmd_init(argparse.Namespace(no_setup=False, setup=False))
    assert not (tmp_path / "onboarding.json").exists()
    assert not (tmp_path / "config.toml").exists()


def test_setup_flag_reopens_screen_when_marker_complete(monkeypatch, tmp_path):
    onboarding.complete(path=tmp_path / "onboarding.json")
    _routing_env(monkeypatch, tmp_path)
    seen = {}
    _fake_screen(monkeypatch, "completed", runtime="ollama", seen=seen)
    cli.cmd_init(argparse.Namespace(no_setup=False, setup=True))
    assert seen["first_run"] is False
    assert (tmp_path / "config.toml").exists()
    # marker-complete re-runs never rewrite the marker
    assert '"skipped": false' in (tmp_path / "onboarding.json").read_text()
