"""
DuckDuckGo AI Chat provider - FREE, no API key needed.

Uses the DuckDuckGo AI Chat API which provides access to models like:
- o3-mini (default)
- meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo
- mistralai/Mixtral-8x7B-Instruct-v0.1
- claude-3-haiku-20240307
- gpt-4o-mini

Requires getting a VQD token from the status endpoint.
NOTE: VQD token acquisition may fail due to JS challenges. This provider
is marked as unreliable and should be used as a fallback only.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from providers.base import (
    BaseProvider,
    ModelInfo,
    _make_non_stream_response,
    _make_sse_chunk,
    _make_done_chunk,
    get_http_client,
)

logger = logging.getLogger(__name__)

DDG_MODELS = [
    "o3-mini",
    "gpt-4o-mini",
    "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "claude-3-haiku-20240307",
]

DDG_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0",
    "Accept": "text/event-stream",
    "Accept-Language": "en-US;q=0.7,en;q=0.3",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://duckduckgo.com/",
    "Content-Type": "application/json",
    "Origin": "https://duckduckgo.com",
    "Connection": "keep-alive",
    "Cookie": "dcm=1; dcs=1",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "Pragma": "no-cache",
    "Cache-Control": "no-store",
    "TE": "trailers",
}

# Module-level VQD cache
_vqd: Optional[str] = None
_vqd_time: float = 0
_VQD_TTL = 300  # Refresh VQD every 5 minutes


async def _get_vqd() -> str:
    """Get a VQD token from DuckDuckGo status endpoint."""
    global _vqd, _vqd_time

    now = time.time()
    if _vqd and (now - _vqd_time) < _VQD_TTL:
        return _vqd

    client = await get_http_client()
    headers = {**DDG_HEADERS}
    headers["x-vqd-accept"] = "1"

    try:
        resp = await client.get(
            "https://duckduckgo.com/duckchat/v1/status",
            headers=headers,
            timeout=15.0,
        )
        vqd = resp.headers.get("x-vqd-4", "")
        if vqd:
            _vqd = vqd
            _vqd_time = now
            logger.info("Successfully obtained DDG VQD token")
        else:
            logger.warning("VQD token not found in response headers")
    except Exception as e:
        logger.warning(f"Failed to get VQD token: {e}")

    return _vqd or ""


class DuckDuckGoProvider(BaseProvider):
    provider_name = "duckduckgo"

    def __init__(self):
        self.models = [ModelInfo(m, "duckduckgo", free=True, requires_key=False,
                                 description="Unreliable - VQD token may fail") for m in DDG_MODELS]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()
        vqd = await _get_vqd()
        if not vqd:
            raise RuntimeError("Could not obtain VQD token from DuckDuckGo. Try a different provider.")
        headers, payload = self._build_request(messages, model, vqd)

        full_text = ""
        async with client.stream(
            "POST", "https://duckduckgo.com/duckchat/v1/chat",
            json=payload, headers=headers,
        ) as resp:
            if resp.status_code == 418:
                raise RuntimeError("DuckDuckGo AI rate limiting. Try again later or use a different provider.")
            if resp.status_code == 401:
                raise RuntimeError("DuckDuckGo VQD token invalid. Try again later.")
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data: "):
                    continue
                payload_str = line[6:]
                try:
                    data = json.loads(payload_str)
                    msg = data.get("message", "")
                    if msg:
                        full_text += msg.replace("\\n", "\n")
                except json.JSONDecodeError:
                    pass
            # Update VQD from response headers
            new_vqd = resp.headers.get("x-vqd-4")
            if new_vqd:
                global _vqd
                _vqd = new_vqd
                _vqd_time = time.time()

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
        vqd = await _get_vqd()
        if not vqd:
            raise RuntimeError("Could not obtain VQD token from DuckDuckGo. Try a different provider.")
        headers, payload = self._build_request(messages, model, vqd)

        async with client.stream("POST", "https://duckduckgo.com/duckchat/v1/chat", json=payload, headers=headers) as resp:
            if resp.status_code == 418:
                raise RuntimeError("DuckDuckGo AI rate limiting. Try again later.")
            if resp.status_code == 401:
                raise RuntimeError("DuckDuckGo VQD token invalid. Try again later.")
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data: "):
                    continue
                payload_str = line[6:]
                try:
                    data = json.loads(payload_str)
                    msg = data.get("message", "")
                    if msg:
                        yield _make_sse_chunk(model, content=msg.replace("\\n", "\n"))
                except json.JSONDecodeError:
                    pass
            # Update VQD
            new_vqd = resp.headers.get("x-vqd-4")
            if new_vqd:
                global _vqd
                _vqd = new_vqd
                _vqd_time = time.time()

            yield _make_sse_chunk(model, finish_reason="stop")
            yield _make_done_chunk()

    def _build_request(self, messages: List[Dict[str, str]], model: str, vqd: str) -> tuple:
        headers = {**DDG_HEADERS}
        if vqd:
            headers["x-vqd-4"] = vqd
        headers["x-vqd-hash-1"] = "abcdefg"
        headers.pop("x-vqd-accept", None)

        payload = {
            "model": model or "o3-mini",
            "messages": messages,
        }
        return headers, payload
