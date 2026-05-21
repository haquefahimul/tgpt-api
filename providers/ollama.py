"""
Ollama provider - LOCAL, no API key needed (runs on localhost).

Supports any model available on the local Ollama instance.
Default URL: http://localhost:11434/v1/chat/completions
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

OLLAMA_MODELS = ["mistral", "llama3", "llama3.1", "qwen2", "gemma2", "codellama", "deepseek-coder", "phi3"]
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1/chat/completions"


class OllamaProvider(BaseProvider):
    provider_name = "ollama"

    def __init__(self):
        self.models = [ModelInfo(m, "ollama", free=True, requires_key=False,
                                 description="Requires local Ollama server") for m in OLLAMA_MODELS]

    def _get_url(self, base_url: Optional[str] = None) -> str:
        if base_url:
            return base_url
        env_url = os.environ.get("OLLAMA_URL", "")
        if env_url:
            return env_url
        return DEFAULT_OLLAMA_URL

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()
        url = self._get_url(base_url)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model or "mistral",
            "stream": False,
            "messages": messages,
        }

        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            return await self._collect_full_response(resp, model)

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        client = await get_http_client()
        url = self._get_url(base_url)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model or "mistral",
            "stream": True,
            "messages": messages,
        }

        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for chunk in self._parse_openai_sse(resp, model):
                yield chunk
