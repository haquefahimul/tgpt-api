"""
OpenAI-compatible provider - supports any OpenAI-compatible API.

This covers:
- OpenAI (api.openai.com)
- DeepSeek (api.deepseek.com)
- Gemini (generativelanguage.googleapis.com/v1beta/openai)
- Groq (api.groq.com/openai/v1)
- Cerebras (via CEREBRAS_API_KEY / CEREBRAS_BASE_URL env)
- Any custom OpenAI-compatible endpoint

All require API keys except where noted.
"""
from __future__ import annotations

import logging
import os
from typing import Any, AsyncGenerator, Dict, List, Optional

from providers.base import (
    BaseProvider,
    ModelInfo,
    get_http_client,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Pre-configured key-based providers (default models)
# ------------------------------------------------------------------
KEY_PROVIDERS = {
    "openai": {
        "default_url": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4.1",
        "env_key": "OPENAI_API_KEY",
        "env_url": "OPENAI_URL",
        "env_model": "OPENAI_MODEL",
        "extra_env_keys": ["AI_API_KEY", "CEREBRAS_API_KEY"],
        "extra_env_urls": ["CEREBRAS_BASE_URL"],
        "extra_env_models": ["CEREBRAS_MODEL"],
        "models": [
            "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
            "gpt-4o", "gpt-4o-mini",
            "o3", "o3-mini", "o4-mini",
            "gpt-3.5-turbo",
        ],
    },
    "deepseek": {
        "default_url": "https://api.deepseek.com/chat/completions",
        "default_model": "deepseek-reasoner",
        "env_key": "DEEPSEEK_API_KEY",
        "models": [
            "deepseek-reasoner", "deepseek-chat",
        ],
    },
    "gemini": {
        "default_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.0-flash",
        "env_key": "GEMINI_API_KEY",
        "env_model": "GEMINI_MODEL",
        "extra_env_keys": ["AI_API_KEY"],
        "models": [
            "gemini-2.0-flash", "gemini-2.0-flash-lite",
            "gemini-2.5-pro", "gemini-2.5-flash",
            "gemini-1.5-pro", "gemini-1.5-flash",
        ],
    },
    "groq": {
        "default_url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "env_key": "GROQ_API_KEY",
        "models": [
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
    },
}


class OpenAICompatProvider(BaseProvider):
    """Generic OpenAI-compatible provider that routes by provider name."""

    provider_name = "openai_compat"

    def __init__(self):
        models = []
        for pname, cfg in KEY_PROVIDERS.items():
            for m in cfg["models"]:
                models.append(ModelInfo(m, pname, free=False, requires_key=True,
                                        description=f"Requires {cfg.get('env_key', 'API key')}"))
        self.models = models

    def _resolve_config(
        self,
        provider: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple:
        """Resolve the API key, URL, and model for a given provider."""
        cfg = KEY_PROVIDERS.get(provider, {})

        # Resolve API key
        resolved_key = api_key
        if not resolved_key:
            env_key_name = cfg.get("env_key", "")
            if env_key_name:
                resolved_key = os.environ.get(env_key_name, "")
            # Check extra env keys
            if not resolved_key:
                for ek in cfg.get("extra_env_keys", []):
                    resolved_key = os.environ.get(ek, "")
                    if resolved_key:
                        break

        # Resolve URL
        resolved_url = base_url
        if not resolved_url:
            env_url_name = cfg.get("env_url", "")
            if env_url_name:
                env_url = os.environ.get(env_url_name, "")
                if env_url and provider == "openai":
                    if "cerebras" in env_url_name.lower() and not env_url.endswith("/chat/completions"):
                        env_url += "/chat/completions"
                    resolved_url = env_url
                elif env_url:
                    resolved_url = env_url
            if not resolved_url:
                for eu in cfg.get("extra_env_urls", []):
                    val = os.environ.get(eu, "")
                    if val:
                        if "cerebras" in eu.lower() and not val.endswith("/chat/completions"):
                            val += "/chat/completions"
                        resolved_url = val
                        break
            if not resolved_url:
                resolved_url = cfg.get("default_url", "https://api.openai.com/v1/chat/completions")

        # Resolve model
        resolved_model = model
        if not resolved_model:
            env_model_name = cfg.get("env_model", "")
            if env_model_name:
                resolved_model = os.environ.get(env_model_name, "")
            if not resolved_model:
                for em in cfg.get("extra_env_models", []):
                    resolved_model = os.environ.get(em, "")
                    if resolved_model:
                        break
            if not resolved_model:
                resolved_model = cfg.get("default_model", "gpt-4.1")

        return resolved_key, resolved_url, resolved_model

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()
        resolved_key, resolved_url, resolved_model = self._resolve_config(
            provider or "openai", api_key, base_url, model
        )

        headers = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        payload = {
            "model": resolved_model,
            "stream": False,
            "messages": messages,
        }

        resp = await client.post(resolved_url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

        # Standard OpenAI response format
        content = ""
        choices = data.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content", "")

        from providers.base import _make_non_stream_response
        return _make_non_stream_response(resolved_model, content)

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        client = await get_http_client()
        resolved_key, resolved_url, resolved_model = self._resolve_config(
            provider or "openai", api_key, base_url, model
        )

        headers = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        payload = {
            "model": resolved_model,
            "stream": True,
            "messages": messages,
        }

        async with client.stream("POST", resolved_url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for chunk in self._parse_openai_sse(resp, resolved_model):
                yield chunk
