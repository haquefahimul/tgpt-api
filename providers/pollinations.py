"""
Pollinations AI provider - FREE, no API key needed.

Supports both:
  - gen.pollinations.ai/v1/...   (anonymous, 16+ free models verified working)
  - With API key for premium models (openai-large, claude, gpt-5.5, etc.)

Dynamic model discovery: fetches available models from the API on startup.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from providers.base import (
    BaseProvider,
    ModelInfo,
    _make_non_stream_response,
    _make_sse_chunk,
    _make_done_chunk,
    _is_error_response,
    get_http_client,
)

logger = logging.getLogger(__name__)

# Models verified to work WITHOUT an API key (tested 2026-05-14)
FREE_TEXT_MODELS = [
    "openai",
    "openai-fast",
    "qwen-coder",
    "mistral",
    "gemini-fast",
    "gemini-search",
    "perplexity-fast",
    "nova-fast",
    "nova",
    "llama",
    "llama-scout",
    "minimax",
    "mistral-large",
    "polly",
    "qwen-vision",
    "qwen-safety",
]

# Models that require a Pollinations API key (401 without key)
PREMIUM_TEXT_MODELS = [
    "openai-large",
    "gpt-5.5",
    "gemini",
    "gemini-flash-lite-3.1",
    "deepseek",
    "deepseek-pro",
    "gemma",
    "grok",
    "grok-large",
    "claude-fast",
    "claude",
    "claude-large",
    "claude-opus-4.7",
    "perplexity-reasoning",
    "kimi",
    "kimi-k2.6",
    "gemini-large",
    "glm",
    "llama-maverick",
    "qwen-coder-large",
    "qwen-large",
]

# Dynamic models discovered from API
_discovered_models: List[str] = []


class PollinationsProvider(BaseProvider):
    provider_name = "pollinations"

    def __init__(self):
        all_models = FREE_TEXT_MODELS + PREMIUM_TEXT_MODELS
        self.models = []
        for m in FREE_TEXT_MODELS:
            self.models.append(ModelInfo(m, "pollinations", free=True, requires_key=False,
                                         description="Free - no API key needed"))
        for m in PREMIUM_TEXT_MODELS:
            self.models.append(ModelInfo(m, "pollinations", free=False, requires_key=True,
                                         description="Requires Pollinations API key"))
        for m in _discovered_models:
            if m not in all_models:
                self.models.append(ModelInfo(m, "pollinations", free=True, requires_key=False,
                                             description="Dynamically discovered"))

    @classmethod
    async def discover_models(cls):
        """Discover available models from the Pollinations API."""
        global _discovered_models
        try:
            client = await get_http_client()
            resp = await client.get("https://gen.pollinations.ai/v1/models", timeout=15.0)
            if resp.status_code == 200:
                data = resp.json()
                model_ids = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
                # Filter to text-only models (exclude image/audio/video models)
                exclude_types = {
                    "midijourney", "midijourney-large", "kontext",
                    "nanobanana", "nanobanana-2", "nanobanana-pro",
                    "seedream5", "gptimage", "gptimage-large", "gpt-image-2",
                    "flux", "zimage", "veo", "seedance", "seedance-pro", "seedance-2.0",
                    "wan", "wan-fast", "wan-image", "wan-image-pro",
                    "qwen-image", "grok-imagine", "grok-imagine-pro", "grok-video-pro",
                    "ltx-2", "p-image", "p-image-edit", "p-video",
                    "nova-canvas", "nova-reel",
                    "elevenlabs", "elevenflash", "elevenmusic", "whisper", "scribe",
                    "universal-2", "universal-3-pro", "acestep",
                    "qwen-tts", "qwen-tts-instruct",
                    "klein", "openai-audio", "openai-audio-large",
                }
                text_models = [m for m in model_ids if m not in exclude_types and not m.startswith("openai-3")]
                _discovered_models = text_models
                logger.info(f"Discovered {len(text_models)} text models from Pollinations API")
        except Exception as e:
            logger.warning(f"Failed to discover models: {e}")

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        client = await get_http_client()

        # Try with streaming first, fall back to non-streaming
        for attempt in range(2):
            stream_mode = attempt == 0
            url, headers, payload = self._build_request(messages, model, api_key, stream=stream_mode)

            full_text = ""
            try:
                if stream_mode:
                    async with client.stream("POST", url, json=payload, headers=headers) as resp:
                        if resp.status_code == 401:
                            # Auth required - if no key, try the text endpoint as fallback
                            if not api_key:
                                logger.warning(f"Model {model} got 401, trying text.pollinations.ai fallback")
                                fallback_url = "https://text.pollinations.ai/openai"
                                fb_payload = {"model": model, "stream": False, "messages": messages}
                                fb_headers = {"Content-Type": "application/json"}
                                fb_resp = await client.post(fallback_url, json=fb_payload, headers=fb_headers, timeout=30)
                                if fb_resp.status_code == 200:
                                    try:
                                        data = fb_resp.json()
                                        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                                        if content:
                                            return _make_non_stream_response(model, content)
                                    except Exception:
                                        pass
                                # If fallback also fails, raise the original error
                            await resp.aread()
                            raise httpx.HTTPStatusError(
                                f"Auth required for '{model}'. Provide a Pollinations API key.",
                                request=resp.request, response=resp,
                            )
                        if resp.status_code == 404:
                            await resp.aread()
                            raise httpx.HTTPStatusError(
                                f"Model '{model}' not found at Pollinations.",
                                request=resp.request, response=resp,
                            )
                        resp.raise_for_status()

                        async for line in resp.aiter_lines():
                            line = line.strip()
                            if not line or not line.startswith("data: "):
                                continue
                            payload_str = line[6:]
                            if payload_str == "[DONE]":
                                break
                            try:
                                data = json.loads(payload_str)
                                choices = data.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    msg = choices[0].get("message", {})
                                    content = delta.get("content", "") or msg.get("content", "")
                                    full_text += content
                            except json.JSONDecodeError:
                                pass
                else:
                    resp = await client.post(url, json=payload, headers=headers, timeout=60)
                    resp.raise_for_status()
                    try:
                        data = resp.json()
                        choices = data.get("choices", [])
                        if choices:
                            content = choices[0].get("message", {}).get("content", "")
                            if content:
                                full_text = content
                    except Exception:
                        full_text = resp.text

                if full_text:
                    break

            except httpx.HTTPStatusError:
                raise
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"Streaming attempt failed for {model}: {e}, retrying non-streaming")
                    continue
                raise RuntimeError(f"All attempts failed for model {model}: {e}")

        # Detect upstream errors in content
        if _is_error_response(full_text):
            raise RuntimeError(f"Upstream error from Pollinations: {full_text[:200]}")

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
        url, headers, payload = self._build_request(messages, model, api_key, stream=True)

        try:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code == 401:
                    # Auth required - fall back to text.pollinations.ai streaming
                    if not api_key:
                        logger.warning(f"Model {model} got 401 on stream, trying text.pollinations.ai fallback")
                        async for chunk in self._stream_text_fallback(messages, model):
                            yield chunk
                        return
                    await resp.aread()
                    raise httpx.HTTPStatusError(
                        f"Authentication required for model '{model}'. Provide a Pollinations API key.",
                        request=resp.request, response=resp,
                    )
                if resp.status_code == 404:
                    await resp.aread()
                    raise httpx.HTTPStatusError(
                        f"Model '{model}' not found at Pollinations.",
                        request=resp.request, response=resp,
                    )
                resp.raise_for_status()
                chat_id = None
                first_content = True

                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        payload_str = line[6:]
                        if payload_str == "[DONE]":
                            yield _make_sse_chunk(model, finish_reason="stop", chat_id=chat_id)
                            yield _make_done_chunk()
                            return
                        try:
                            data = json.loads(payload_str)
                            if chat_id is None:
                                chat_id = data.get("id", None)
                            choices = data.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    # Check for error content
                                    if first_content and _is_error_response(content):
                                        raise RuntimeError(f"Upstream error: {content[:200]}")
                                    first_content = False
                                    yield _make_sse_chunk(model, content=content, chat_id=chat_id)
                        except json.JSONDecodeError:
                            pass

                yield _make_sse_chunk(model, finish_reason="stop", chat_id=chat_id)
                yield _make_done_chunk()
        except httpx.HTTPStatusError:
            raise
        except RuntimeError:
            raise
        except Exception as e:
            # If primary streaming fails, try text fallback
            if not api_key:
                logger.warning(f"Streaming failed for {model}: {e}, trying text.pollinations.ai fallback")
                async for chunk in self._stream_text_fallback(messages, model):
                    yield chunk
                return
            raise

    async def _stream_text_fallback(
        self,
        messages: List[Dict[str, str]],
        model: str,
    ) -> AsyncGenerator[str, None]:
        """Fallback streaming via text.pollinations.ai endpoint."""
        client = await get_http_client()
        fallback_url = "https://text.pollinations.ai/openai"
        fb_payload = {"model": model, "stream": True, "messages": messages}
        fb_headers = {"Content-Type": "application/json"}

        try:
            async with client.stream("POST", fallback_url, json=fb_payload, headers=fb_headers, timeout=60) as resp:
                if resp.status_code != 200:
                    await resp.aread()
                    # If streaming fallback also fails, try non-streaming and emit as single chunk
                    logger.warning(f"Text fallback streaming got {resp.status_code}, trying non-streaming")
                    fb_payload["stream"] = False
                    fb_resp = await client.post(fallback_url, json=fb_payload, headers=fb_headers, timeout=60)
                    if fb_resp.status_code == 200:
                        try:
                            data = fb_resp.json()
                            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                            if content:
                                yield _make_sse_chunk(model, content=content)
                        except Exception:
                            content = fb_resp.text
                            if content:
                                yield _make_sse_chunk(model, content=content)
                    yield _make_sse_chunk(model, finish_reason="stop")
                    yield _make_done_chunk()
                    return

                chat_id = None
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        payload_str = line[6:]
                        if payload_str == "[DONE]":
                            yield _make_sse_chunk(model, finish_reason="stop", chat_id=chat_id)
                            yield _make_done_chunk()
                            return
                        try:
                            data = json.loads(payload_str)
                            if chat_id is None:
                                chat_id = data.get("id", None)
                            choices = data.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                msg = choices[0].get("message", {})
                                content = delta.get("content", "") or msg.get("content", "")
                                if content:
                                    yield _make_sse_chunk(model, content=content, chat_id=chat_id)
                        except json.JSONDecodeError:
                            pass

                yield _make_sse_chunk(model, finish_reason="stop", chat_id=chat_id)
                yield _make_done_chunk()
        except Exception as e:
            logger.error(f"Text fallback also failed: {e}")
            yield _make_sse_chunk(model, finish_reason="stop")
            yield _make_done_chunk()

    def _build_request(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str],
        stream: bool = True,
    ) -> tuple:
        """Build URL, headers, and JSON payload."""
        if api_key:
            url = "https://gen.pollinations.ai/v1/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            }
        else:
            url = "https://gen.pollinations.ai/v1/chat/completions"
            headers = {"Content-Type": "application/json"}

        payload = {
            "model": model or "openai",
            "stream": stream,
            "messages": messages,
        }
        return url, headers, payload
