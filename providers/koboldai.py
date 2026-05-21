"""
KoboldAI provider - FREE, no API key needed.

Uses koboldcpp/HF_SPACE_Tiefighter-13B on HuggingFace Spaces.
Returns SSE with "data: {...}" format containing a "token" field.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

from providers.base import (
    BaseProvider,
    ModelInfo,
    _make_non_stream_response,
    _make_sse_chunk,
    _make_done_chunk,
    get_http_client,
)

logger = logging.getLogger(__name__)

KOBOLDAI_MODELS = ["tiefighter", "koboldcpp/HF_SPACE_Tiefighter-13B"]

KOBOLDAI_URL = "https://koboldai-koboldcpp-tiefighter.hf.space/api/extra/generate/stream"


class KoboldAIProvider(BaseProvider):
    provider_name = "koboldai"

    def __init__(self):
        self.models = [ModelInfo(m, "koboldai", free=True, requires_key=False) for m in KOBOLDAI_MODELS]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()
        prompt = self._messages_to_prompt(messages)
        payload = {
            "prompt": prompt,
            "temperature": 0.5,
            "top_p": 0.5,
            "max_length": 300,
        }

        full_text = ""
        async with client.stream(
            "POST", KOBOLDAI_URL, json=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or "data:" not in line:
                    continue
                try:
                    obj = line.split("data: ", 1)[1] if "data: " in line else line
                    data = json.loads(obj)
                    token = data.get("token", "")
                    if token:
                        full_text += token
                except (json.JSONDecodeError, IndexError):
                    pass

        return _make_non_stream_response(model, full_text)

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        client = await get_http_client()
        prompt = self._messages_to_prompt(messages)
        payload = {
            "prompt": prompt,
            "temperature": 0.5,
            "top_p": 0.5,
            "max_length": 300,
        }

        async with client.stream(
            "POST", KOBOLDAI_URL, json=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or "data:" not in line:
                    continue
                try:
                    obj = line.split("data: ", 1)[1] if "data: " in line else line
                    data = json.loads(obj)
                    token = data.get("token", "")
                    if token:
                        yield _make_sse_chunk(model, content=token)
                except (json.JSONDecodeError, IndexError):
                    pass

            yield _make_sse_chunk(model, finish_reason="stop")
            yield _make_done_chunk()

    @staticmethod
    def _messages_to_prompt(messages: List[Dict[str, str]]) -> str:
        """Convert OpenAI messages format to a simple text prompt for KoboldAI."""
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(f"User: {content}")
        return "\n".join(parts)
