import os
import subprocess
from pathlib import Path
import pytest

from kultivait.credentials import (
    _get_keychain_key,
    resolve_provider_key,
)


def test_resolve_provider_key_env_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-secret-key")
    cred_file = tmp_path / "credentials.toml"
    cred_file.write_text('[anthropic]\napi_key = "file-secret-key"\n')

    # Mock keychain to return keychain-key
    monkeypatch.setattr("kultivait.credentials._get_keychain_key", lambda s, a: "keychain-secret-key")

    # Env must win
    assert resolve_provider_key("anthropic", credentials_path=cred_file) == "env-secret-key"


def test_resolve_provider_key_keychain_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cred_file = tmp_path / "credentials.toml"
    cred_file.write_text('[openai]\napi_key = "file-secret-key"\n')

    # Mock keychain returning valid key
    monkeypatch.setattr("kultivait.credentials._get_keychain_key", lambda s, a: "keychain-openai-key")

    # Keychain must win over file
    assert resolve_provider_key("openai", credentials_path=cred_file) == "keychain-openai-key"


def test_resolve_provider_key_file_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("kultivait.credentials._get_keychain_key", lambda s, a: None)

    cred_file = tmp_path / "credentials.toml"
    cred_file.write_text('[openrouter]\napi_key = "sk-or-v1-abc123xyz"\n')

    assert resolve_provider_key("openrouter", credentials_path=cred_file) == "sk-or-v1-abc123xyz"


def test_resolve_provider_key_none_when_unconfigured(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("kultivait.credentials._get_keychain_key", lambda s, a: None)

    cred_file = tmp_path / "credentials.toml"
    assert resolve_provider_key("anthropic", credentials_path=cred_file) is None


def test_keychain_query_error_handling(monkeypatch):
    # Missing security binary
    monkeypatch.setattr("shutil.which", lambda cmd: None)
    assert _get_keychain_key("kultivait", "anthropic") is None

    # Subprocess execution error / timeout
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/security")

    def mock_run_error(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="security", timeout=2.0)

    monkeypatch.setattr("subprocess.run", mock_run_error)
    assert _get_keychain_key("kultivait", "anthropic") is None

    # Non-zero returncode (key not found in keychain)
    class FakeResult:
        returncode = 44  # errSecItemNotFound
        stdout = ""
        stderr = "security: SecKeychainSearchCopyNext: The specified item could not be found in the keychain."

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: FakeResult())
    assert _get_keychain_key("kultivait", "anthropic") is None
