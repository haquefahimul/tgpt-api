"""
Image generation providers - Pollinations and Arta.

Pollinations: Free, no API key needed. Returns direct image URL.
Arta: Free, uses Firebase auth for token generation. Async generate+poll.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlencode

from providers.base import BaseProvider, ModelInfo, get_http_client

logger = logging.getLogger(__name__)

POLLINATIONS_IMG_MODELS = ["flux", "turbo", "sana"]
ARTA_MODELS = [
    "SDXL 1.0", "GPT4o", "GPT4o Ghibli", "Flux", "F Dev",
    "Dreamshaper-xl", "Photographic", "Cinematic Art",
    "F Epic Realism", "F Midjorney", "F Anime", "F Realism",
    "Yamers-realistic-xl", "Realistic-stock-xl", "Juggernaut-xl",
    "Playground-xl", "Anything-xl", "Cheyenne-xl",
]

ALL_IMG_MODELS = [f"pollinations/{m}" for m in POLLINATIONS_IMG_MODELS] + [f"arta/{m}" for m in ARTA_MODELS]


class ImageGenProvider(BaseProvider):
    """Image generation via Pollinations and Arta - returns image URLs."""

    provider_name = "imagegen"

    def __init__(self):
        self.models = [ModelInfo(m, "imagegen", free=True, requires_key=False) for m in ALL_IMG_MODELS]

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        prompt = self._extract_prompt(messages)
        width = kwargs.get("width", 1024)
        height = kwargs.get("height", 1024)

        if model.startswith("pollinations/"):
            img_model = model.split("/", 1)[1]
            url = await self._pollinations_url(prompt, img_model, width, height)
        elif model.startswith("arta/"):
            img_model = model.split("/", 1)[1]
            url = await self._arta_generate(prompt, img_model, kwargs)
        else:
            # Default to pollinations
            url = await self._pollinations_url(prompt, model, width, height)

        content = f"![Generated Image]({url})\n\nImage URL: {url}"
        from providers.base import _make_non_stream_response
        return _make_non_stream_response(model, content)

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> Any:
        """Image generation doesn't stream, but we wrap it for API compatibility."""
        result = await self.generate(messages, model, api_key, base_url, **kwargs)
        from providers.base import _make_sse_chunk, _make_done_chunk
        content = result["choices"][0]["message"]["content"]
        yield _make_sse_chunk(model, content=content)
        yield _make_sse_chunk(model, finish_reason="stop")
        yield _make_done_chunk()

    @staticmethod
    def _extract_prompt(messages: List[Dict[str, str]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg.get("content", "")
        return messages[-1].get("content", "") if messages else ""

    @staticmethod
    async def _pollinations_url(prompt: str, model: str, width: int = 1024, height: int = 1024) -> str:
        """Generate Pollinations image URL."""
        encoded_prompt = quote(prompt)
        import random
        seed = random.randint(10000, 99999)
        params = urlencode({
            "model": model or "flux",
            "width": width,
            "height": height,
            "nologo": "true",
            "seed": seed,
            "private": "true",
            "enhance": "true",
            "referer": "tgpt",
        })
        return f"https://image.pollinations.ai/prompt/{encoded_prompt}?{params}"

    @staticmethod
    async def _arta_generate(prompt: str, model: str, kwargs: dict) -> str:
        """Generate image via Arta (requires Firebase auth token)."""
        client = await get_http_client()

        # Step 1: Get Firebase token
        token_url = "https://www.googleapis.com/identitytoolkit/v3/relyingparty/signupNewUser?key=AIzaSyB3-71wG0fIt0shj0ee4fvx1shcjJHGrrQ"
        token_headers = {
            "X-Android-Cert": "ADC09FCA89A2CE4D0D139031A2A587FA87EE4155",
            "X-Firebase-Gmpid": "1:713239656559:android:f9e37753e9ee7324cb759a",
            "User-Agent": "Dalvik/2.1.0 (Linux; U; Android 15;)",
            "X-Android-Package": "ai.generated.art.maker.image.picture.photo.generator.painting",
        }
        resp = await client.post(token_url, json={"clientType": "CLIENT_TYPE_ANDROID"}, headers=token_headers)
        token_data = resp.json()
        id_token = token_data.get("idToken", "")

        if not id_token:
            raise RuntimeError("Failed to get Arta auth token")

        # Step 2: Submit image generation request
        gen_url = "https://img-gen-prod.ai-arta.com/api/v1/text2image"
        gen_headers = {
            "Authorization": id_token,
            "User-Agent": "AiArt/4.18.6 okHttp/4.12.0 Android R",
        }

        import random
        boundary = "----FormBoundary" + "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=8))
        negative_prompt = kwargs.get("negative_prompt", "")
        count = kwargs.get("count", "1")
        ratio = kwargs.get("ratio", "1:1")
        body = (
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="prompt"\r\n\r\n{prompt}\r\n'
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="negative_prompt"\r\n\r\n{negative_prompt}\r\n'
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="style"\r\n\r\n{model or "SDXL 1.0"}\r\n'
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="images_num"\r\n\r\n{count}\r\n'
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="cfg_scale"\r\n\r\n7\r\n'
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="steps"\r\n\r\n40\r\n'
            f"------{boundary}\r\n"
            f'Content-Disposition: form-data; name="aspect_ratio"\r\n\r\n{ratio}\r\n'
            f"------{boundary}--\r\n"
        )
        gen_headers["Content-Type"] = f"multipart/form-data; boundary=----{boundary}"

        resp = await client.post(gen_url, content=body.encode(), headers=gen_headers)
        gen_data = resp.json()
        record_id = gen_data.get("record_id", "")

        if not record_id:
            raise RuntimeError(f"Failed to submit Arta generation: {gen_data}")

        # Step 3: Poll for result
        import asyncio
        status_url = f"https://img-gen-prod.ai-arta.com/api/v1/text2image/{record_id}/status"
        status_headers = {
            "Authorization": id_token,
            "User-Agent": "AiArt/3.23.12 okHttp/4.12.0 Android VANILLA_ICE_CREAM",
        }

        for _ in range(60):  # Max 5 minutes
            await asyncio.sleep(5)
            resp = await client.get(status_url, headers=status_headers)
            status_data = resp.json()
            if status_data.get("status") == "DONE":
                images = status_data.get("response", [])
                if images:
                    return images[0].get("url", "")
                break

        raise RuntimeError("Arta image generation timed out")
