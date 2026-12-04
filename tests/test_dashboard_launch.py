"""`kultivait dashboard` with nothing serving: it starts a serve of its own."""

import argparse
import importlib
import subprocess
import time

import httpx
import numpy as np

import kultivait.cli as cli
from kultivait.config import Config, TierSpec, save_config


def _nothing_serving(url, timeout=None):
    raise httpx.ConnectError("nothing serving")


def test_dashboard_spawns_a_factory_that_exists(tmp_path, monkeypatch, capsys):
    """With nothing serving, kultivait dashboard starts one: uvicorn pointed
    at kultivait.server:create_app_factory. No such factory existed, so the
    spawn died on import and the dashboard could only report that serve
    never came up."""
    spawned = []

    class NeverComesUp:
        pid = 4242

    monkeypatch.setattr(httpx, "get", _nothing_serving)
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: (spawned.append(argv), NeverComesUp())[1])
    monkeypatch.setattr(time, "sleep", lambda s: None)

    cli.cmd_dashboard(argparse.Namespace(host="127.0.0.1", port=4114, no_open=True))

    assert "did not come up" in capsys.readouterr().err
    module, _, attr = spawned[0][3].partition(":")  # what uvicorn is told to import
    assert callable(getattr(importlib.import_module(module), attr))


def test_the_factory_builds_the_app_serve_builds(tmp_path, monkeypatch):
    """What the dashboard spawns is what serve runs: one builder. Paths are
    pointed at the temp dir — the queue's constructor removes a stale queue
    file, and this is a test."""
    for name in ("LEDGER_PATH", "ESCALATIONS_DIR", "PENDING_TOLLS_PATH", "PRESENCE_PATH", "TOLL_ANSWERS_DIR"):
        monkeypatch.setattr(cli, name, tmp_path / name.lower())
    # the router embeds its seed prompts at construction; nothing is serving
    monkeypatch.setattr(cli, "_embed_batch", lambda config, texts: np.array([[1.0, 0.0]] * len(texts)))
    config_path = tmp_path / "config.toml"
    save_config(Config(tiers=[TierSpec(name="llama3.1:8b", role="reasoning", kind="ollama",
                                       model="llama3.1:8b")]), config_path)
    monkeypatch.setattr(cli, "CONFIG_PATH", config_path)

    from kultivait.server import create_app_factory

    app = create_app_factory()
    assert {getattr(r, "path", None) for r in app.routes} >= {
        "/dashboard", "/v1/chat/completions", "/v1/messages",
    }
