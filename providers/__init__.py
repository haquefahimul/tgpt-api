"""
Provider registry - auto-discovers all providers and manages model routing.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from providers.base import BaseProvider, ModelInfo
from providers.pollinations import PollinationsProvider
from providers.duckduckgo import DuckDuckGoProvider
from providers.sky import SkyProvider
from providers.koboldai import KoboldAIProvider
from providers.isou import ISouProvider
from providers.kimi import KimiProvider
from providers.openai_compat import OpenAICompatProvider, KEY_PROVIDERS
from providers.ollama import OllamaProvider
from providers.imagegen import ImageGenProvider

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Model aliases - common names mapped to working free models
# ------------------------------------------------------------------
ALIASES: Dict[str, str] = {
    "gpt-4": "openai",
    "gpt-4o": "openai",
    "gpt-3.5-turbo": "openai-fast",
    "gpt-4o-mini": "openai-fast",
    "chatgpt": "openai",
    "chatgpt-4o": "openai",
    "mistral-large": "mistral-large",
    "llama-3": "llama",
    "llama-3.1": "llama",
    "llama3": "llama",
    "qwen": "qwen-coder",
    "deepseek-r1": "pollinations/deepseek",
    "deepseek-chat": "pollinations/deepseek",
    "gemini-pro": "gemini-fast",
    "gemini-flash": "gemini-fast",
    "searchgpt": "gemini-search",
    "perplexity": "perplexity-fast",
}

# ------------------------------------------------------------------
# Instantiate all providers
# ------------------------------------------------------------------
_PROVIDERS: Dict[str, BaseProvider] = {}
_MODEL_MAP: Dict[str, Tuple[str, str]] = {}  # model_id -> (provider_key, provider_name)


def _register_provider(key: str, provider: BaseProvider, is_key_based: bool = False):
    _PROVIDERS[key] = provider
    for m in provider.models:
        # Free providers take priority: don't overwrite a free model with a key-based one
        if m.id not in _MODEL_MAP or not is_key_based:
            _MODEL_MAP[m.id] = (key, provider.provider_name)
        # Also register provider-prefixed version (always unique)
        _MODEL_MAP[f"{key}/{m.id}"] = (key, provider.provider_name)


def _init_providers():
    """Register all providers."""
    _register_provider("pollinations", PollinationsProvider())
    _register_provider("sky", SkyProvider())
    _register_provider("koboldai", KoboldAIProvider())
    _register_provider("isou", ISouProvider())
    _register_provider("kimi", KimiProvider())
    _register_provider("duckduckgo", DuckDuckGoProvider())
    _register_provider("ollama", OllamaProvider())
    _register_provider("imagegen", ImageGenProvider())

    # Key-based providers: each gets its own key
    compat = OpenAICompatProvider()
    for pname in KEY_PROVIDERS:
        _register_provider(pname, compat, is_key_based=True)


_init_providers()


def get_all_models() -> List[ModelInfo]:
    """Return flat list of all models across all providers."""
    models = []
    seen = set()
    for provider in _PROVIDERS.values():
        for m in provider.models:
            if m.id not in seen:
                models.append(m)
                seen.add(m.id)
    return models


def resolve_model(model_id: str, api_key: Optional[str] = None) -> Tuple[BaseProvider, str, str]:
    """
    Resolve a model string to (provider, provider_key, resolved_model_id).

    Resolution order:
    1. Check aliases
    2. Exact match with "provider/model" prefix
    3. Exact match on model id
    4. Fuzzy match: check if model_id contains a known model name
    5. Default to pollinations provider with the model id passed through
    """
    # 0. Check aliases
    model_id = ALIASES.get(model_id, model_id)

    # 1. Provider-prefixed
    if "/" in model_id:
        parts = model_id.split("/", 1)
        provider_key = parts[0]
        model_name = parts[1]
        if provider_key in _PROVIDERS:
            return _PROVIDERS[provider_key], provider_key, model_name

    # 2. Exact match
    if model_id in _MODEL_MAP:
        provider_key, _ = _MODEL_MAP[model_id]
        return _PROVIDERS[provider_key], provider_key, model_id

    # 3. Fuzzy - check if model_id is part of any registered model
    model_lower = model_id.lower().replace("-", "").replace("_", "").replace(".", "")
    for registered_id, (provider_key, _) in _MODEL_MAP.items():
        reg_lower = registered_id.lower().replace("-", "").replace("_", "").replace(".", "")
        if model_lower in reg_lower or reg_lower in model_lower:
            return _PROVIDERS[provider_key], provider_key, registered_id

    # 4. Default to pollinations (pass-through) - they support arbitrary model names
    return _PROVIDERS["pollinations"], "pollinations", model_id


def get_provider(provider_key: str) -> Optional[BaseProvider]:
    return _PROVIDERS.get(provider_key)


def get_provider_names() -> List[str]:
    return list(_PROVIDERS.keys())


def is_key_based_provider(provider_key: str) -> bool:
    return provider_key in KEY_PROVIDERS
