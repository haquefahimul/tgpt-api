"""
Sky AI provider - FREE, no API key needed.

Uses api.sky.foresko.com with ktor-client style headers.
Returns standard OpenAI SSE format.
Server uses deepseek-v4-flash as backend.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

from providers.base import (
    BaseProvider,
    ModelInfo,
    get_http_client,
)

logger = logging.getLogger(__name__)

SKY_MODELS = [
    "gpt-4.1-mini",
    "deepseek-v4-flash",
]

SKY_HEADERS = {
    "accept-charset": "UTF-8",
    "accept-encoding": "gzip",
    "connection": "Keep-Alive",
    "content-type": "application/json",
    "user-agent": "ktor-client",
}


class SkyProvider(BaseProvider):
    provider_name = "sky"

    def __init__(self):
        self.models = [ModelInfo(m, "sky", free=True, requires_key=False) for m in SKY_MODELS]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        return await self._collect_full(messages, model)

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        client = await get_http_client()
        payload = {"messages": messages}

        async with client.stream(
            "POST",
            "https://api.sky.foresko.com/v1/create-chat-completion",
            json=payload,
            headers=SKY_HEADERS,
        ) as resp:
            resp.raise_for_status()
            async for chunk in self._parse_openai_sse(resp, model):
                yield chunk

    async def _collect_full(self, messages, model):
        client = await get_http_client()
        payload = {"messages": messages}
        async with client.stream(
            "POST",
            "https://api.sky.foresko.com/v1/create-chat-completion",
            json=payload,
            headers=SKY_HEADERS,
        ) as resp:
            resp.raise_for_status()
            return await self._collect_full_response(resp, model)
