from kultivait.config import Config, TierSpec, detect, load_config, save_config


def test_embed_url_is_the_chat_url():
    assert Config(chat_base_url="http://x:1").embed_url() == "http://x:1"


def test_detect_rejects_non_ollama_runtime():
    # ADR 0027: ollama is the only local runtime — anything else is a
    # loud error, never a silently miswired config
    import pytest

    with pytest.raises(ValueError, match="llama.cpp support was removed"):
        detect(["qwen3:14b"], [], runtime="llamacpp")


def test_detect_sizes_unparseable_names_by_bytes():
    # a model whose name carries no parameter count: disk size decides
    config = detect(
        ollama_models=["mystery-model", "tiny"],
        available_clis=[],
        sizes={"mystery-model": 9_000_000_000, "tiny": 500_000_000},
    )
    roles = {t.role: t for t in config.tiers}
    # 9 GB / 0.75 ≈ 12B: above the simple floor; 0.5 GB is sub-floor
    assert roles["reasoning"].model == "mystery-model"
    assert roles["simple"].model == "mystery-model"


# --- ADR 0027 migration guard: <=0.4.1 configs fail with the fix -------------

MIGRATION_MSG = "llama.cpp support was removed in kultivait 0.5.0"


def _write(tmp_path, body: str):
    path = tmp_path / "config.toml"
    path.write_text(body)
    return path


def test_load_config_rejects_llamacpp_runtime(tmp_path):
    import pytest

    path = _write(
        tmp_path,
        'runtime = "llamacpp"\nchat_base_url = "http://localhost:8080"\n',
    )
    with pytest.raises(ValueError, match=MIGRATION_MSG):
        load_config(path)


def test_load_config_rejects_llamacpp_tier(tmp_path):
    import pytest

    path = _write(
        tmp_path,
        'runtime = "ollama"\n'
        'chat_base_url = "http://localhost:11434"\n'
        "[[tiers]]\n"
        'name = "gemma-q4"\n'
        'role = "simple"\n'
        'kind = "llamacpp"\n',
    )
    with pytest.raises(ValueError, match=MIGRATION_MSG):
        load_config(path)


def test_load_config_rejects_embed_base_url(tmp_path):
    import pytest

    path = _write(
        tmp_path,
        'runtime = "ollama"\n'
        'chat_base_url = "http://localhost:11434"\n'
        'embed_base_url = "http://localhost:8081"\n',
    )
    with pytest.raises(ValueError, match=MIGRATION_MSG):
        load_config(path)


def test_load_config_error_names_the_tier_and_the_fix(tmp_path):
    import pytest

    path = _write(
        tmp_path,
        "[[tiers]]\n"
        'name = "gemma-q4"\n'
        'role = "simple"\n'
        'kind = "llamacpp"\n',
    )
    with pytest.raises(ValueError) as ei:
        load_config(path)
    assert "gemma-q4" in str(ei.value)
    assert "kultivait init" in str(ei.value)


def test_config_roundtrip(tmp_path):
    config = Config(
        num_ctx=16384,
        embed_model="nomic-embed-text",
        distill_model="qwen2.5:14b",
        tiers=[
            TierSpec(name="mistral:7b", role="simple", kind="ollama", model="mistral:7b"),
            TierSpec(name="qwen2.5:14b", role="reasoning", kind="ollama", model="qwen2.5:14b"),
            TierSpec(
                name="claude", role="architect", kind="cli",
                command=["claude"], price_in=3.0, price_out=15.0,
            ),
        ],
    )
    path = tmp_path / "config.toml"
    save_config(config, path)
    loaded = load_config(path)
    # #211: the written seat follows the runtime-native distill_model
    assert loaded.distill.model == "qwen2.5:14b"
    assert loaded.capability_order() == ["mistral:7b", "qwen2.5:14b", "claude"]
    assert loaded.num_ctx == 16384
    assert [t.model for t in loaded.tiers if t.kind == "ollama"] == [
        "mistral:7b", "qwen2.5:14b",
    ]


def test_the_toll_keys_a_config_file_carries_are_read_back(tmp_path):
    """save_config writes toll_timeout_s and toll_enabled into every
    config.toml, and load_config skipped both: a toll shortened or switched
    off in the file changed nothing."""
    import pytest

    path = tmp_path / "config.toml"
    save_config(Config(toll_timeout_s=12.5, toll_enabled=False), path)
    assert "toll_timeout_s = 12.5" in path.read_text()  # the file does carry them
    loaded = load_config(path)
    assert loaded.toll_timeout_s == 12.5
    assert loaded.toll_enabled is False

    # a quoted false is not a false; say so rather than read it as true
    path.write_text(path.read_text().replace("toll_enabled = false", 'toll_enabled = "false"'))
    with pytest.raises(ValueError, match="toll_enabled"):
        load_config(path)


def test_detect_maps_models_to_tiers_by_size():
    config = detect(
        ollama_models=["mistral:7b", "qwen2.5:14b", "nomic-embed-text:latest"],
        available_clis=["claude"],
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["simple"].model == "mistral:7b"
    assert roles["reasoning"].model == "qwen2.5:14b"
    assert roles["architect"].command == ["claude"]
    assert config.embed_model == "nomic-embed-text:latest"
    assert config.distill_model == "qwen2.5:14b"  # largest general model distills


def test_detect_local_only_keeps_virtual_frontier_tier():
    # No cloud CLIs: classification must still recognize cloud-worthy prompts
    # so the escalation-brief path fires. The tier exists; no backend will.
    config = detect(
        ollama_models=["llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=[],
    )
    kinds = {t.role: t.kind for t in config.tiers}
    assert kinds["architect"] == "virtual"
    assert kinds["docs"] == "virtual"


def test_detect_single_model_covers_both_local_roles():
    config = detect(
        ollama_models=["llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=[],
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["simple"].model == "llama3.1:8b"
    assert roles["reasoning"].model == "llama3.1:8b"


def test_unparseable_model_names_fall_back_to_byte_size():
    # "gemma4:latest" has no parameter count in its name; without a size
    # estimate it sorted as smallest and became the simple tier. Bytes tell
    # the truth: ~9.6GB q4 is a ~13B-class model.
    config = detect(
        ollama_models=["gemma4:latest", "llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=[],
        sizes={"gemma4:latest": 9_600_000_000, "llama3.1:8b": 4_900_000_000},
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["simple"].model == "llama3.1:8b"
    assert roles["reasoning"].model == "gemma4:latest"


def test_simple_tier_has_a_4b_floor():
    # A 1.7B model is too weak to be anyone's default; prefer the smallest
    # model at or above 4B when one exists.
    config = detect(
        ollama_models=["qwen3:1.7b", "llama3.1:8b", "qwen3:14b", "nomic-embed-text:latest"],
        available_clis=[],
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["simple"].model == "llama3.1:8b"
    assert roles["reasoning"].model == "qwen3:14b"


def test_detect_flags_missing_embedding_model():
    config = detect(ollama_models=["llama3.1:8b"], available_clis=[])
    assert config.embed_model is None  # init must offer to pull one


def test_detect_ignores_embedding_models_for_generation():
    config = detect(
        ollama_models=["bge-m3:latest", "llama3.1:8b"], available_clis=[]
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["simple"].model == "llama3.1:8b"
    assert config.embed_model == "bge-m3:latest"


def test_detect_recognizes_codex_as_architect_when_claude_absent():
    config = detect(
        ollama_models=["llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=["codex"],
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["architect"].name == "codex"
    assert roles["architect"].kind == "cli"
    assert roles["architect"].command == ["codex"]
    assert roles["architect"].price_in == 1.25
    assert roles["architect"].price_out == 10.0


def test_detect_recognizes_opencode_as_architect_when_claude_absent():
    config = detect(
        ollama_models=["llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=["opencode"],
    )
    roles = {t.role: t for t in config.tiers}
    assert roles["architect"].name == "opencode"
    assert roles["architect"].kind == "cli"
    assert roles["architect"].command == ["opencode"]
    assert roles["architect"].price_in == 3.0
    assert roles["architect"].price_out == 15.0


def test_detect_first_seen_cli_wins_per_role():
    config_claude_first = detect(
        ollama_models=["llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=["claude", "codex", "opencode"],
    )
    roles1 = {t.role: t for t in config_claude_first.tiers}
    assert roles1["architect"].name == "claude"

    config_codex_first = detect(
        ollama_models=["llama3.1:8b", "nomic-embed-text:latest"],
        available_clis=["codex", "claude"],
    )
    roles2 = {t.role: t for t in config_codex_first.tiers}
    assert roles2["architect"].name == "codex"


def test_config_roundtrip_api_tier(tmp_path):
    config = Config(
        tiers=[
            TierSpec(name="local", role="simple", kind="ollama", model="qwen3:14b"),
            TierSpec(
                name="anthropic-direct",
                role="architect",
                kind="api",
                model="claude-3-7-sonnet-20250219",
                price_in=3.0,
                price_out=15.0,
            ),
            TierSpec(
                name="openai-direct",
                role="architect",
                kind="api",
                model="gpt-4o",
                price_in=2.5,
                price_out=10.0,
            ),
        ],
    )
    path = tmp_path / "config.toml"
    save_config(config, path)
    loaded = load_config(path)
    assert loaded == config
    assert loaded.tiers[1].kind == "api"
    assert loaded.tiers[1].model == "claude-3-7-sonnet-20250219"
    assert loaded.tiers[2].price_in == 2.5
    assert loaded.tiers[2].price_out == 10.0


def test_load_config_unpriced_api_tier_emits_warning(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
runtime = "ollama"
chat_base_url = "http://localhost:11434"

[[tiers]]
name = "unpriced-api"
role = "architect"
kind = "api"
model = "custom-model"
"""
    )
    import pytest
    with pytest.warns(UserWarning, match="Tier 'unpriced-api' has kind='api' but no pricing configured"):
        config = load_config(path)

    api_tier = config.tiers[0]
    assert api_tier.name == "unpriced-api"
    assert api_tier.kind == "api"
    assert api_tier.price_in == 3.0
    assert api_tier.price_out == 15.0


def test_provider_defaults_table():
    from kultivait.config import PROVIDER_DEFAULTS, ProviderDefaults
    assert "anthropic" in PROVIDER_DEFAULTS
    assert "openai" in PROVIDER_DEFAULTS
    assert "openrouter" in PROVIDER_DEFAULTS

    anthropic = PROVIDER_DEFAULTS["anthropic"]
    assert anthropic.model == "claude-3-7-sonnet-20250219"
    assert anthropic.token_field == "max_tokens"
    assert anthropic.price_in == 3.0
    assert anthropic.price_out == 15.0

    openai = PROVIDER_DEFAULTS["openai"]
    assert openai.token_field == "max_completion_tokens"
    assert openai.price_in > 0
    assert openai.price_out > 0

    openrouter = PROVIDER_DEFAULTS["openrouter"]
    assert openrouter.token_field == "max_tokens"




# --- ADR 0025: the per-install salt outlives a re-run of init -----------------


def test_reinit_keeps_the_install_salt_and_the_hashes_it_salts(tmp_path):
    from kultivait import privacy

    path = tmp_path / "config.toml"
    save_config(Config(), path)
    salt = privacy.ensure_install_salt(path)
    before = privacy.repo_hash_for(tmp_path, salt)
    save_config(load_config(path), path)  # what a second `kultivait init` does
    assert privacy.ensure_install_salt(path) == salt  # no new salt generated
    assert privacy.repo_hash_for(tmp_path, privacy.ensure_install_salt(path)) == before
    # a top-level key: above the first table, or TOML files it under that table
    lines = path.read_text().splitlines()
    assert lines.index(f'install_salt = "{salt}"') < next(
        i for i, line in enumerate(lines) if line.startswith("[")
    )


def test_reinit_lifts_a_salt_an_older_build_stranded_in_a_table(tmp_path):
    # <=0.5.0 appended the salt after [distill], the file's last table
    from kultivait import privacy

    path = tmp_path / "config.toml"
    save_config(Config(), path)
    with path.open("a") as f:
        f.write('install_salt = "abc"\n')
    save_config(load_config(path), path)
    assert 'install_salt = "abc"' in path.read_text().split("[[tiers]]")[0]
    assert privacy.ensure_install_salt(path) == "abc"


def test_a_first_init_writes_no_salt(tmp_path):
    # the salt is created lazily on first need: a fresh init must not invent one
    path = tmp_path / "config.toml"
    save_config(Config(), path)
    assert "install_salt" not in path.read_text()


def test_init_on_a_config_that_no_longer_parses_keeps_its_salt(tmp_path):
    # a hand-edit that broke the file is what sends someone to `kultivait
    # init`; regenerating must not cost the install its salt
    from kultivait import privacy

    path = tmp_path / "config.toml"
    path.write_text('port = 4114\ninstall_salt = "abc"\nmodel = \n')
    save_config(Config(), path)  # what `kultivait init` does
    assert privacy.read_install_salt(path) == "abc"
