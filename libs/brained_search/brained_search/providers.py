"""Catalog and environment resolution for supported chat model providers."""

import os

PROVIDERS: dict[str, dict[str, str | None]] = {
    "openai": {"label": "OpenAI", "api": "openai", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY", "default_chat_model_env": None},
    "anthropic": {"label": "Anthropic", "api": "anthropic", "base_url": "https://api.anthropic.com", "api_key_env": "ANTHROPIC_API_KEY", "default_chat_model_env": None},
    "google": {"label": "Google", "api": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "api_key_env": "GOOGLE_API_KEY", "default_chat_model_env": None},
    "mistral": {"label": "Mistral", "api": "openai", "base_url": "https://api.mistral.ai/v1", "api_key_env": "MISTRAL_API_KEY", "default_chat_model_env": None},
    "deepseek": {"label": "DeepSeek", "api": "openai", "base_url": "https://api.deepseek.com", "api_key_env": "DEEPSEEK_API_KEY", "default_chat_model_env": None},
    "zai": {"label": "Z.AI", "api": "openai", "base_url": "https://open.bigmodel.cn/api/paas/v4", "api_key_env": "ZAI_API_KEY", "default_chat_model_env": None},
    "moonshot": {"label": "Moonshot AI", "api": "openai", "base_url": "https://api.moonshot.ai/v1", "api_key_env": "MOONSHOT_API_KEY", "default_chat_model_env": None},
    "llmgateway": {"label": "LLMGateway", "api": "openai", "base_url": "https://api.llmgateway.io/v1", "api_key_env": "LLMGATEWAY_API_KEY", "default_chat_model_env": None},
    "ollama": {"label": "Ollama", "api": "openai", "base_url": "https://ollama.com/v1", "api_key_env": "OLLAMA_API_KEY", "default_chat_model_env": None},
    "openrouter": {"label": "OpenRouter", "api": "openai", "base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY", "default_chat_model_env": None},
}


def parse_model_ref(ref: str) -> tuple[str, str]:
    """Split a provider/model reference on its first slash."""
    provider, separator, model = ref.partition("/")
    if not separator:
        return "", ref
    return provider.strip().lower(), model


def resolve_provider_config(provider: str) -> dict[str, str | None] | None:
    """Resolve catalog defaults with environment overrides for URL and key."""
    entry = PROVIDERS.get(provider.strip().lower())
    if entry is None:
        return None
    resolved = dict(entry)
    base_env = f"{provider.strip().upper()}_API_BASE"
    resolved["base_url"] = os.getenv(base_env) or entry["base_url"]
    key_env = entry["api_key_env"]
    resolved["api_key"] = os.getenv(key_env or "") or ""
    return resolved


def is_configured(provider: str) -> bool:
    """Return whether the provider has an API key available in the environment."""
    resolved = resolve_provider_config(provider)
    return bool(resolved and resolved["api_key"])
