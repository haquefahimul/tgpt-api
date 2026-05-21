"""
iSou provider - FREE, no API key needed.

Uses isou.chat with siliconflow as the backend provider.
Returns SSE with nested JSON data: data: {"data": "{\"content\":\"...\"}"}

NOTE: This provider may be unreliable as the isou.chat API can change.
Provides DeepSeek R1 and Qwen models for free.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional
from urllib.parse import quote

from providers.base import (
    BaseProvider,
    ModelInfo,
    _make_non_stream_response,
    _make_sse_chunk,
    _make_done_chunk,
    get_http_client,
)

logger = logging.getLogger(__name__)

ISOU_MODELS = [
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai/DeepSeek-V3",
    "Qwen/Qwen2.5-72B-Instruct",
]

ISOU_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://isou.chat/search",
    "Origin": "https://isou.chat",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0",
}


class ISouProvider(BaseProvider):
    provider_name = "isou"

    def __init__(self):
        self.models = [ModelInfo(m, "isou", free=True, requires_key=False,
                                 description="May be unreliable - API can change") for m in ISOU_MODELS]

    def _build_url(self, query: str) -> str:
        return f"https://isou.chat/api/search?q={quote(query)}"

    def _build_payload(self, model: str) -> Dict[str, Any]:
        return {
            "stream": True,
            "model": model or "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            "provider": "siliconflow",
            "mode": "deep",
            "language": "all",
            "categories": ["science"],
            "engine": "SEARXNG",
            "locally": False,
            "reload": False,
        }

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()
        query = self._extract_query(messages)
        url = self._build_url(query)
        payload = self._build_payload(model)

        full_text = ""
        reasoning = ""
        async with client.stream("POST", url, json=payload, headers=ISOU_HEADERS) as resp:
            if resp.status_code == 404:
                raise RuntimeError("iSou API returned 404 - the endpoint may have changed. Try a different provider.")
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                content, reason = self._parse_line(line)
                if content:
                    full_text += content
                if reason:
                    reasoning += reason

        if reasoning:
            full_text = f"<thinking>\n{reasoning}\n</thinking>\n\n{full_text}"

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
        query = self._extract_query(messages)
        url = self._build_url(query)
        payload = self._build_payload(model)

        async with client.stream("POST", url, json=payload, headers=ISOU_HEADERS) as resp:
            if resp.status_code == 404:
                raise RuntimeError("iSou API returned 404 - the endpoint may have changed. Try a different provider.")
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                content, reasoning = self._parse_line(line)
                if reasoning:
                    yield _make_sse_chunk(model, content=reasoning)
                if content:
                    yield _make_sse_chunk(model, content=content)

            yield _make_sse_chunk(model, finish_reason="stop")
            yield _make_done_chunk()

    @staticmethod
    def _extract_query(messages: List[Dict[str, str]]) -> str:
        """Get the last user message as query."""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg.get("content", "")
        return messages[-1].get("content", "") if messages else ""

    @staticmethod
    def _parse_line(line: str) -> tuple:
        """Parse a single SSE line from iSou. Returns (content, reasoning)."""
        content = ""
        reasoning = ""
        try:
            if "data:" in line:
                obj = line.split("data:", 1)[1].strip()
            else:
                return "", ""

            outer = json.loads(obj)
            inner_str = outer.get("data", "")
            if not inner_str:
                return "", ""

            inner = json.loads(inner_str)

            # Context/reference entries
            if inner.get("context"):
                return "", ""

            rc = inner.get("reasoningContent", "")
            c = inner.get("content", "")

            if rc:
                reasoning = rc
            if c:
                content = c
        except (json.JSONDecodeError, KeyError, IndexError):
            pass

        return content, reasoning
