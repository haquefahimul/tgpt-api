"""
Base provider interface and shared HTTP/SSE utilities.
"""
from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from utils.helpers import generate_chat_id, current_timestamp, get_model_owner

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Shared httpx client (reused across all providers)
# ------------------------------------------------------------------
_http_client: Optional[httpx.AsyncClient] = None


async def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=30.0),
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0"},
        )
    return _http_client


# ------------------------------------------------------------------
# SSE helpers
# ------------------------------------------------------------------
def _make_sse_chunk(
    model: str,
    content: Optional[str] = None,
    finish_reason: Optional[str] = None,
    role: Optional[str] = None,
    chat_id: Optional[str] = None,
) -> str:
    """Build a single SSE data chunk in OpenAI format."""
    cid = chat_id or generate_chat_id()
    delta: Dict[str, Any] = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if finish_reason is not None:
        delta = {}  # final chunk: empty delta

    chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": current_timestamp(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def _make_done_chunk() -> str:
    return "data: [DONE]\n\n"


def _make_non_stream_response(model: str, content: str, chat_id: Optional[str] = None) -> Dict[str, Any]:
    """Build a full non-streaming response object."""
    cid = chat_id or generate_chat_id()
    return {
        "id": cid,
        "object": "chat.completion",
        "created": current_timestamp(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


# ------------------------------------------------------------------
# Upstream error detection
# ------------------------------------------------------------------
ERROR_PATTERNS = [
    r"\[Error \d+\]",
    r"Model not found",
    r"rate limit",
    r"too many requests",
    r"unauthorized",
    r"forbidden",
    r"service unavailable",
]


def _is_error_response(content: str) -> bool:
    """Check if response content is actually an error from the upstream provider."""
    if not content:
        return True
    content_lower = content.lower()
    for pattern in ERROR_PATTERNS:
        if re.search(pattern, content_lower):
            return True
    return False


# ------------------------------------------------------------------
# Model descriptor
# ------------------------------------------------------------------
class ModelInfo:
    def __init__(self, id: str, provider: str, free: bool = True, requires_key: bool = False,
                 description: str = ""):
        self.id = id
        self.provider = provider
        self.free = free
        self.requires_key = requires_key
        self.description = description

    def to_openai_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "object": "model",
            "created": current_timestamp(),
            "owned_by": get_model_owner(self.id),
        }
        if self.description:
            d["description"] = self.description
        return d


# ------------------------------------------------------------------
# Abstract base provider
# ------------------------------------------------------------------
class BaseProvider(ABC):
    """Every provider must implement generate() and generate_stream()."""

    provider_name: str = "base"
    models: List[ModelInfo] = []

    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Return a full non-streaming response dict."""
        ...

    @abstractmethod
    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Yield SSE-formatted strings."""
        ...

    # ------------------------------------------------------------------
    # Shared SSE line parser (OpenAI "data: {...}" format)
    # ------------------------------------------------------------------
    @staticmethod
    async def _parse_openai_sse(
        response: httpx.Response, model: str
    ) -> AsyncGenerator[str, None]:
        """Parse a standard OpenAI SSE stream and yield content chunks."""
        chat_id = generate_chat_id()
        async for line in response.aiter_lines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    yield _make_sse_chunk(model, finish_reason="stop", chat_id=chat_id)
                    yield _make_done_chunk()
                    return
                try:
                    data = json.loads(payload)
                    choices = data.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield _make_sse_chunk(model, content=content, chat_id=chat_id)
                except json.JSONDecodeError:
                    pass
        yield _make_sse_chunk(model, finish_reason="stop", chat_id=chat_id)
        yield _make_done_chunk()

    # ------------------------------------------------------------------
    # Shared full-response collector
    # ------------------------------------------------------------------
    @staticmethod
    async def _collect_full_response(
        response: httpx.Response, model: str
    ) -> Dict[str, Any]:
        """Collect entire SSE stream into a single response dict."""
        full_text = ""
        async for line in response.aiter_lines():
            line = line.strip()
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
                choices = data.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    full_text += content
            except json.JSONDecodeError:
                pass
        return _make_non_stream_response(model, full_text)
