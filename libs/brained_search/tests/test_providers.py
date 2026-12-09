"""Tests for provider catalog helpers."""

from brained_search.providers import is_configured, parse_model_ref, resolve_provider_config


def test_parse_model_ref_splits_only_first_slash() -> None:
    assert parse_model_ref("openai/gpt-4o") == ("openai", "gpt-4o")
    assert parse_model_ref("openrouter/anthropic/claude-x") == (
        "openrouter",
        "anthropic/claude-x",
    )
    assert parse_model_ref("model-without-provider") == ("", "model-without-provider")


def test_is_configured_checks_provider_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert not is_configured("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert is_configured("openai")
    assert not is_configured("unknown")


def test_environment_overrides_catalog_base_url(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://proxy.example/v1")
    resolved = resolve_provider_config("openai")
    assert resolved is not None
    assert resolved["base_url"] == "https://proxy.example/v1"
    assert resolved["api_key_env"] == "OPENAI_API_KEY"
