"""
Kimi AI provider - FREE, no API key needed.

Uses anonymous device registration to get an access token and chat ID,
then streams responses from kimi.com API.

Models: k2, k1.5

NOTE: Subject to anonymous usage limits. May require retrying with new credentials.
"""
from __future__ import annotations

import asyncio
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
from utils.helpers import generate_random_number

logger = logging.getLogger(__name__)

KIMI_MODELS = ["k2", "k1.5"]

# Module-level cached credentials (with TTL)
_access_token: Optional[str] = None
_chat_id: Optional[str] = None
_device_id: Optional[str] = None
_traffic_id: Optional[str] = None
_creds_time: float = 0
_CREDS_TTL = 600  # Refresh credentials every 10 minutes

REGISTER_URL = "https://www.kimi.com/api/device/register"
CHAT_CREATE_URL = "https://www.kimi.com/api/chat"

COMMON_HEADERS = {
    "accept": "application/json, text/plain, */*",
    "accept-language": "en-US,en;q=0.9",
    "content-type": "application/json",
    "origin": "https://www.kimi.com",
    "priority": "u=1, i",
    "user-agent": "Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/133.0",
    "x-language": "en-US",
    "x-msh-platform": "web",
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-origin",
    "sec-gpc": "1",
}


async def _ensure_credentials() -> tuple:
    """Get or create access_token and chat_id with TTL-based refresh."""
    global _access_token, _chat_id, _device_id, _traffic_id, _creds_time

    import time
    now = time.time()

    if _access_token and _chat_id and (now - _creds_time) < _CREDS_TTL:
        return _access_token, _chat_id

    # Reset credentials
    _device_id = generate_random_number(19)
    _traffic_id = generate_random_number(19)

    client = await get_http_client()

    # Register device
    reg_headers = {**COMMON_HEADERS}
    reg_headers["referer"] = "https://www.kimi.com/"
    reg_headers["x-msh-device-id"] = _device_id
    reg_headers["x-traffic-id"] = _traffic_id

    try:
        resp = await client.post(REGISTER_URL, json={}, headers=reg_headers)
        resp.raise_for_status()
        body = resp.json()
        _access_token = body.get("access_token", "")

        if not _access_token:
            raise RuntimeError("Failed to get Kimi access token")
    except Exception as e:
        raise RuntimeError(f"Kimi device registration failed: {e}")

    # Create chat
    chat_headers = {**reg_headers}
    chat_headers["Cookie"] = f"kimi-auth={_access_token}"
    chat_headers["Authorization"] = f"Bearer {_access_token}"

    chat_body = {
        "name": "Unnamed Chat",
        "born_from": "home",
        "kimiplus_id": "kimi",
        "is_example": False,
        "source": "web",
        "tags": [],
    }

    try:
        resp = await client.post(CHAT_CREATE_URL, json=chat_body, headers=chat_headers)
        if resp.status_code == 400:
            body = resp.json()
            if "anonymous_usage_exceeded" in str(body):
                # Reset and retry with new credentials
                _access_token = None
                _chat_id = None
                raise RuntimeError("Kimi anonymous usage exceeded. Try again later or use a different provider.")
        resp.raise_for_status()
        chat_data = resp.json()
        _chat_id = chat_data.get("id", "")

        if not _chat_id:
            raise RuntimeError("Failed to create Kimi chat")
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Kimi chat creation failed: {e}")

    _creds_time = now
    return _access_token, _chat_id


def _reset_credentials():
    """Force credential refresh on next request."""
    global _access_token, _chat_id, _creds_time
    _access_token = None
    _chat_id = None
    _creds_time = 0


class KimiProvider(BaseProvider):
    provider_name = "kimi"

    def __init__(self):
        self.models = [ModelInfo(m, "kimi", free=True, requires_key=False,
                                 description="Free with anonymous usage limits") for m in KIMI_MODELS]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()
        access_token, chat_id = await _ensure_credentials()
        url, headers, payload = self._build_request(messages, model, access_token, chat_id)

        full_text = ""
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or "data: " not in line:
                    continue
                try:
                    obj = line.split("data: ", 1)[1]
                    data = json.loads(obj)
                    if data.get("event") == "cmpl":
                        full_text += data.get("text", "")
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
        access_token, chat_id = await _ensure_credentials()
        url, headers, payload = self._build_request(messages, model, access_token, chat_id)

        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or "data: " not in line:
                    continue
                try:
                    obj = line.split("data: ", 1)[1]
                    data = json.loads(obj)
                    if data.get("event") == "cmpl":
                        text = data.get("text", "")
                        if text:
                            yield _make_sse_chunk(model, content=text)
                except (json.JSONDecodeError, IndexError):
                    pass

            yield _make_sse_chunk(model, finish_reason="stop")
            yield _make_done_chunk()

    def _build_request(self, messages, model, access_token, chat_id) -> tuple:
        api_messages = []
        for msg in messages:
            api_messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        payload = {
            "kimiplus_id": "kimi",
            "extend": {"sidebar": True},
            "model": model or "k2",
            "use_search": True,
            "messages": api_messages,
            "refs": [],
            "history": [],
            "scene_labels": [],
            "use_semantic_memory": False,
            "use_deep_research": False,
        }

        url = f"https://www.kimi.com/api/chat/{chat_id}/completion/stream"

        headers = {
            **COMMON_HEADERS,
            "authorization": f"Bearer {access_token}",
            "Cookie": f"kimi-auth={access_token}",
            "referer": f"https://www.kimi.com/chat/{chat_id}",
            "x-msh-device-id": _device_id or generate_random_number(19),
            "x-traffic-id": _traffic_id or generate_random_number(19),
        }

        return url, headers, payload
