"""Runtime detection and dispatch: the seam where cli.py talks to ollama
(ADR 0027: the only local runtime). HTTP is faked at the httpx boundary;
no server required."""

import numpy as np

import kultivait.cli as cli
from kultivait.config import Config


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_running_runtime_ollama(monkeypatch):
    monkeypatch.setattr(cli, "_reachable", lambda url: True)
    assert cli._running_runtime() == "ollama"


def test_running_runtime_none_when_nothing_answers(monkeypatch):
    monkeypatch.setattr(cli, "_reachable", lambda url: False)
    assert cli._running_runtime() is None


def test_embed_batch_uses_ollama_embed_endpoint(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen["url"] = url
        return FakeResponse({"embeddings": [[0.5, 0.5]]})

    monkeypatch.setattr(cli.httpx, "post", fake_post)
    config = Config(embed_model="nomic-embed-text")
    cli._embed_batch(config, ["a"])
    assert seen["url"] == "http://localhost:11434/api/embed"


def test_distiller_uses_ollama_chat(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen["url"] = url
        seen["payload"] = json
        return FakeResponse({"message": {"content": "<think>hmm</think>the brief"}})

    monkeypatch.setattr(cli.httpx, "post", fake_post)
    config = Config(chat_base_url="http://localhost:11434", distill_model="qwen3:4b")
    generate = cli._distill_generate_for(config)
    assert generate("distill this") == "the brief"
    assert seen["url"] == "http://localhost:11434/api/chat"
    # num_ctx is an ollama option: the local payload must carry it
    assert seen["payload"]["options"]["num_ctx"] == config.num_ctx


def test_build_backends_with_api_tiers(monkeypatch):
    from kultivait.config import TierSpec
    from kultivait.api_backends import OpenRouterBackend, AnthropicBackend, OpenAIBackend

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-123")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-456")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("kultivait.credentials._get_keychain_key", lambda s, a: None)
    monkeypatch.setattr("kultivait.credentials._get_file_key", lambda p, credentials_path=None: None)

    config = Config(
        tiers=[
            TierSpec(name="router", role="frontier", kind="api", model="anthropic/claude-3.7-sonnet"),
            TierSpec(name="claude", role="frontier", kind="api", model="claude-3-7-sonnet-20250219"),
            TierSpec(name="openai", role="frontier", kind="api", model="gpt-4o"),
        ]
    )

    backends = cli.build_backends(config)
    assert isinstance(backends.get("router"), OpenRouterBackend)
    assert isinstance(backends.get("claude"), AnthropicBackend)
    # openai key is not resolvable -> not in backends (registered but not served)
    assert "openai" not in backends


def test_embed_batch_connect_error_provides_clean_exit(monkeypatch):
    import pytest
    import httpx

    def fake_post_fail(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(cli.httpx, "post", fake_post_fail)

    config = Config(embed_model="nomic-embed-text")
    with pytest.raises(SystemExit) as exc:
        cli._embed_batch(config, ["a"])
    assert "Cannot connect to ollama at http://localhost:11434" in str(exc.value)
    assert "ollama serve" in str(exc.value)


def test_cmd_serve_passes_configured_preprocess_generator(monkeypatch):
    import argparse

    captured = {}

    def fake_create_app(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("kultivait.server.create_app", fake_create_app)
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    monkeypatch.setattr(cli, "build_router", lambda c: None)
    monkeypatch.setattr(cli, "build_backends", lambda c: {})
    monkeypatch.setattr(cli, "build_gate", lambda c: None)
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: False)

    config = Config(distill_model="my-distill-model")
    monkeypatch.setattr(cli, "get_config", lambda: config)

    cli.cmd_serve(argparse.Namespace(port=4114))
    assert "preprocess_generate" in captured
    assert callable(captured["preprocess_generate"])
