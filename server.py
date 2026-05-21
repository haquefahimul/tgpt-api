"""
tgpt-api v3.0: OpenAI-compatible API server powered by free AI providers.

Based on reverse-engineered APIs from https://github.com/aandrew-me/tgpt

Features:
  - 8+ providers (5 free + 3 key-based) with dynamic model discovery
  - 30+ verified working free models
  - Streaming (SSE) and non-streaming responses
  - Image generation (Pollinations)
  - Web search via AI (Pollinations search model)
  - Automatic provider failover
  - Optional server API key authentication
  - Rate limiting (per-IP)
  - Usage statistics and provider health monitoring
  - Model aliases for common names
  - Conversation history support
  - Render free tier compatible
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from providers import (
    get_all_models,
    get_provider,
    get_provider_names,
    is_key_based_provider,
    resolve_model,
    ALIASES,
)
from providers.base import BaseProvider

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
SERVER_API_KEY = os.environ.get("SERVER_API_KEY", "")
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))
DEFAULT_PROVIDER = os.environ.get("DEFAULT_PROVIDER", "pollinations")
FAILOVER_ENABLED = os.environ.get("FAILOVER_ENABLED", "true").lower() == "true"
DYNAMIC_MODELS = os.environ.get("DYNAMIC_MODELS", "true").lower() == "true"

# ------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tgpt-api")

# ------------------------------------------------------------------
# Usage Statistics
# ------------------------------------------------------------------
class UsageStats:
    """Track API usage statistics."""
    def __init__(self):
        self.total_requests = 0
        self.total_errors = 0
        self.start_time = time.time()
        self.provider_stats: Dict[str, Dict] = defaultdict(lambda: {
            "requests": 0, "errors": 0, "total_latency": 0.0
        })
        self.model_stats: Dict[str, Dict] = defaultdict(lambda: {
            "requests": 0, "errors": 0
        })
        self.ip_requests: Dict[str, List[float]] = defaultdict(list)

    def record_request(self, provider: str, model: str, latency: float, error: bool = False):
        self.total_requests += 1
        if error:
            self.total_errors += 1
        self.provider_stats[provider]["requests"] += 1
        self.provider_stats[provider]["total_latency"] += latency
        if error:
            self.provider_stats[provider]["errors"] += 1
        self.model_stats[model]["requests"] += 1
        if error:
            self.model_stats[model]["errors"] += 1

    def check_rate_limit(self, ip: str) -> bool:
        now = time.time()
        # Clean old entries
        self.ip_requests[ip] = [t for t in self.ip_requests[ip] if now - t < 60]
        if len(self.ip_requests[ip]) >= RATE_LIMIT_PER_MINUTE:
            return False
        self.ip_requests[ip].append(now)
        return True

    def get_stats(self) -> Dict:
        uptime = time.time() - self.start_time
        provider_info = {}
        for name, stats in self.provider_stats.items():
            avg_lat = stats["total_latency"] / max(stats["requests"], 1)
            provider_info[name] = {
                "requests": stats["requests"],
                "errors": stats["errors"],
                "error_rate": round(stats["errors"] / max(stats["requests"], 1) * 100, 2),
                "avg_latency_ms": round(avg_lat * 1000, 2),
            }
        return {
            "uptime_seconds": round(uptime),
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "error_rate": round(self.total_errors / max(self.total_requests, 1) * 100, 2),
            "requests_per_minute": round(self.total_requests / max(uptime / 60, 1), 2),
            "provider_stats": provider_info,
            "top_models": dict(sorted(
                {m: s["requests"] for m, s in self.model_stats.items()}.items(),
                key=lambda x: x[1], reverse=True
            )[:20]),
        }


stats = UsageStats()


# ------------------------------------------------------------------
# Provider Health Monitor
# ------------------------------------------------------------------
class HealthMonitor:
    """Track provider health status."""
    def __init__(self):
        self.provider_status: Dict[str, Dict] = {}
        self.last_check: Dict[str, float] = {}

    def record_result(self, provider: str, success: bool, latency: float, error_msg: str = ""):
        if provider not in self.provider_status:
            self.provider_status[provider] = {
                "healthy": True, "consecutive_failures": 0,
                "last_error": "", "last_success": 0, "avg_latency": 0,
                "total_checks": 0, "total_failures": 0,
            }
        s = self.provider_status[provider]
        s["total_checks"] += 1
        s["avg_latency"] = round((s["avg_latency"] * (s["total_checks"] - 1) + latency) / s["total_checks"] * 1000, 2)
        if success:
            s["healthy"] = True
            s["consecutive_failures"] = 0
            s["last_success"] = time.time()
        else:
            s["consecutive_failures"] += 1
            s["total_failures"] += 1
            s["last_error"] = error_msg[:200]
            if s["consecutive_failures"] >= 3:
                s["healthy"] = False
        self.last_check[provider] = time.time()

    def is_healthy(self, provider: str) -> bool:
        return self.provider_status.get(provider, {}).get("healthy", True)

    def get_status(self) -> Dict:
        result = {}
        for name, s in self.provider_status.items():
            result[name] = {
                "healthy": s["healthy"],
                "consecutive_failures": s["consecutive_failures"],
                "last_error": s["last_error"],
                "last_success_ago": round(time.time() - s["last_success"]) if s["last_success"] else None,
                "avg_latency_ms": s["avg_latency"],
                "success_rate": round((1 - s["total_failures"] / max(s["total_checks"], 1)) * 100, 2),
            }
        return result


health_monitor = HealthMonitor()


# ------------------------------------------------------------------
# Lifespan
# ------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("=== tgpt-api v3.0 starting ===")
    logger.info("=" * 60)

    # Dynamic model discovery
    if DYNAMIC_MODELS:
        try:
            from providers.pollinations import PollinationsProvider
            await PollinationsProvider.discover_models()
            logger.info("Dynamic Pollinations model discovery completed")
        except Exception as e:
            logger.warning(f"Dynamic model discovery failed: {e}")

    models = get_all_models()
    free = sum(1 for m in models if m.free)
    key = sum(1 for m in models if m.requires_key)
    logger.info(f"Loaded {len(models)} models ({free} free, {key} key-based) across {len(get_provider_names())} providers")
    logger.info(f"Providers: {', '.join(get_provider_names())}")
    logger.info(f"Rate limit: {RATE_LIMIT_PER_MINUTE}/min per IP")
    logger.info(f"Server auth: {'ENABLED' if SERVER_API_KEY else 'DISABLED'}")
    logger.info(f"Failover: {'ENABLED' if FAILOVER_ENABLED else 'DISABLED'}")

    yield

    logger.info("=== tgpt-api shutting down ===")


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------
app = FastAPI(
    title="tgpt-api",
    description="OpenAI-compatible API powered by free AI providers (based on tgpt)",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Request/Response models
# ------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "openai"
    messages: List[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[List[str]] = None
    # Extended fields
    provider: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    # Image generation
    width: Optional[int] = None
    height: Optional[int] = None
    # Failover
    failover: Optional[bool] = None


class ImageGenerationRequest(BaseModel):
    prompt: str
    model: Optional[str] = "pollinations/flux"
    n: Optional[int] = 1
    size: Optional[str] = "1024x1024"
    provider: Optional[str] = None
    negative_prompt: Optional[str] = ""
    ratio: Optional[str] = "1:1"


class SearchRequest(BaseModel):
    query: str
    model: Optional[str] = "openai"
    provider: Optional[str] = None


# ------------------------------------------------------------------
# Auth helpers
# ------------------------------------------------------------------
def _extract_api_key(authorization: Optional[str], body_api_key: Optional[str]) -> Optional[str]:
    if body_api_key:
        return body_api_key
    if authorization:
        if authorization.startswith("Bearer "):
            return authorization[7:]
        return authorization
    return None


def _check_server_auth(authorization: Optional[str]):
    """Check server-level API key if configured."""
    if not SERVER_API_KEY:
        return True
    if not authorization:
        return False
    key = authorization[7:] if authorization.startswith("Bearer ") else authorization
    return key == SERVER_API_KEY


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "service": "tgpt-api",
        "version": "3.0.0",
        "description": "OpenAI-compatible API powered by free AI providers",
        "providers": get_provider_names(),
        "total_models": len(get_all_models()),
        "features": [
            "streaming", "non-streaming", "image-generation", "web-search",
            "auto-failover", "rate-limiting", "usage-stats", "health-monitor",
            "model-aliases", "dynamic-discovery",
        ],
        "endpoints": {
            "chat": "/v1/chat/completions",
            "models": "/v1/models",
            "images": "/v1/images/generations",
            "search": "/v1/search",
            "providers": "/v1/providers",
            "health": "/health",
            "stats": "/stats",
            "admin": "/admin/status",
        },
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    providers_health = health_monitor.get_status()
    all_healthy = all(p.get("healthy", True) for p in providers_health.values()) if providers_health else True
    return {
        "status": "ok" if all_healthy else "degraded",
        "timestamp": int(time.time()),
        "uptime": round(time.time() - stats.start_time),
        "providers": providers_health,
        "total_requests": stats.total_requests,
    }


@app.get("/stats")
async def get_stats(authorization: Optional[str] = Header(None)):
    if not _check_server_auth(authorization):
        return stats.get_stats()  # Stats are public
    return stats.get_stats()


# ------------------------------------------------------------------
# Models endpoints
# ------------------------------------------------------------------
@app.get("/v1/models")
@app.get("/models")
async def list_models(provider: Optional[str] = None, free_only: bool = False):
    models = get_all_models()
    if provider:
        models = [m for m in models if m.provider == provider]
    if free_only:
        models = [m for m in models if m.free]
    return {
        "object": "list",
        "data": [m.to_openai_dict() for m in models],
    }


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    from providers import _MODEL_MAP
    # Check aliases
    resolved = ALIASES.get(model_id, model_id)
    if resolved in _MODEL_MAP:
        provider_key, _ = _MODEL_MAP[resolved]
        provider = get_provider(provider_key)
        for m in provider.models:
            if m.id == resolved:
                return m.to_openai_dict()
    if model_id in _MODEL_MAP:
        provider_key, _ = _MODEL_MAP[model_id]
        provider = get_provider(provider_key)
        for m in provider.models:
            if m.id == model_id:
                return m.to_openai_dict()
    raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")


# ------------------------------------------------------------------
# Chat completions endpoint
# ------------------------------------------------------------------
@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    authorization: Optional[str] = Header(None),
    req: Request = None,
):
    start_time = time.time()

    # Server auth check
    if SERVER_API_KEY and not _check_server_auth(authorization):
        raise HTTPException(status_code=401, detail="Invalid server API key")

    # Rate limiting
    client_ip = req.client.host if req else "unknown"
    if not stats.check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE}/min). Try again later.",
        )

    api_key = _extract_api_key(authorization, request.api_key)
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    # Resolve aliases
    model_id = ALIASES.get(request.model, request.model)

    # Resolve provider and model
    if request.provider:
        provider_key = request.provider
        provider = get_provider(provider_key)
        if not provider:
            raise HTTPException(status_code=400, detail=f"Unknown provider: {provider_key}")
    else:
        provider, provider_key, model_id = resolve_model(model_id, api_key)

    # Check if key-based provider needs an API key
    if is_key_based_provider(provider_key) and not api_key:
        env_key_name = ""
        from providers.openai_compat import KEY_PROVIDERS
        cfg = KEY_PROVIDERS.get(provider_key, {})
        env_key_name = cfg.get("env_key", "")
        raise HTTPException(
            status_code=401,
            detail=f"Provider '{provider_key}' requires an API key. Set '{env_key_name}' or pass 'api_key'.",
        )

    # Check provider health
    if FAILOVER_ENABLED and not health_monitor.is_healthy(provider_key):
        logger.warning(f"Provider {provider_key} is unhealthy, attempting failover")
        provider, provider_key, model_id = _find_healthy_alternative(model_id, provider_key)

    logger.info(f"Request: provider={provider_key}, model={model_id}, stream={request.stream}, messages={len(messages)}, ip={client_ip}")

    try:
        extra_kwargs = {}
        if request.width:
            extra_kwargs["width"] = request.width
        if request.height:
            extra_kwargs["height"] = request.height

        should_failover = request.failover if request.failover is not None else FAILOVER_ENABLED

        if request.stream:
            return StreamingResponse(
                _stream_response(provider, messages, model_id, api_key, request.base_url, provider_key, extra_kwargs, should_failover),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            result = await provider.generate(
                messages, model_id, api_key=api_key, base_url=request.base_url,
                provider=provider_key, **extra_kwargs,
            )
            latency = time.time() - start_time
            stats.record_request(provider_key, model_id, latency)
            health_monitor.record_result(provider_key, True, latency)
            return JSONResponse(content=result)

    except httpx.HTTPStatusError as e:
        latency = time.time() - start_time
        stats.record_request(provider_key, model_id, latency, error=True)
        health_monitor.record_result(provider_key, False, latency, str(e))
        # Read response content safely (may be streaming)
        try:
            await e.response.aread()
            error_text = e.response.text[:500]
        except Exception:
            error_text = str(e)[:500]
        logger.error(f"HTTP error from upstream: {e.response.status_code} - {error_text}")

        # Try failover
        if should_failover:
            alt_provider, alt_key, alt_model = _find_healthy_alternative(model_id, provider_key)
            if alt_provider and alt_key != provider_key:
                logger.info(f"Failing over from {provider_key} to {alt_key}")
                try:
                    result = await alt_provider.generate(
                        messages, alt_model, api_key=api_key, base_url=request.base_url,
                        provider=alt_key, **extra_kwargs,
                    )
                    latency = time.time() - start_time
                    stats.record_request(alt_key, alt_model, latency)
                    health_monitor.record_result(alt_key, True, latency)
                    return JSONResponse(content=result)
                except Exception as fallback_err:
                    logger.error(f"Failover also failed: {fallback_err}")

        raise HTTPException(
            status_code=e.response.status_code,
            detail=f"Upstream error: {error_text}",
        )
    except Exception as e:
        latency = time.time() - start_time
        stats.record_request(provider_key, model_id, latency, error=True)
        health_monitor.record_result(provider_key, False, latency, str(e))
        logger.error(f"Error processing request: {e}", exc_info=True)

        # Try failover
        if should_failover:
            alt_provider, alt_key, alt_model = _find_healthy_alternative(model_id, provider_key)
            if alt_provider and alt_key != provider_key:
                logger.info(f"Failing over from {provider_key} to {alt_key}")
                try:
                    result = await alt_provider.generate(
                        messages, alt_model, api_key=api_key, base_url=request.base_url,
                        provider=alt_key, **extra_kwargs,
                    )
                    latency = time.time() - start_time
                    stats.record_request(alt_key, alt_model, latency)
                    health_monitor.record_result(alt_key, True, latency)
                    return JSONResponse(content=result)
                except Exception as fallback_err:
                    logger.error(f"Failover also failed: {fallback_err}")

        raise HTTPException(status_code=500, detail=str(e))


def _find_healthy_alternative(model_id: str, failed_provider: str):
    """Find a healthy alternative provider for a model."""
    from providers import _MODEL_MAP, _PROVIDERS

    # Try to find the same model on another provider
    for registered_id, (provider_key, _) in _MODEL_MAP.items():
        if provider_key != failed_provider and health_monitor.is_healthy(provider_key):
            if registered_id == model_id or registered_id.endswith(f"/{model_id}"):
                return _PROVIDERS[provider_key], provider_key, model_id

    # Try any free healthy provider with default model
    free_providers = ["pollinations", "sky", "koboldai"]
    for pkey in free_providers:
        if pkey != failed_provider and health_monitor.is_healthy(pkey) and pkey in _PROVIDERS:
            return _PROVIDERS[pkey], pkey, "openai"

    # Fallback to the original if no healthy alternative
    return None, failed_provider, model_id


async def _stream_response(
    provider: BaseProvider,
    messages: List[Dict[str, str]],
    model_id: str,
    api_key: Optional[str],
    base_url: Optional[str],
    provider_key: str,
    extra_kwargs: Dict[str, Any],
    should_failover: bool = False,
):
    """Stream SSE response chunks with proper OpenAI format."""
    start_time = time.time()
    try:
        # Emit initial role chunk
        from providers.base import _make_sse_chunk
        yield _make_sse_chunk(model_id, role="assistant")

        async for chunk in provider.generate_stream(
            messages, model_id, api_key=api_key, base_url=base_url,
            provider=provider_key, **extra_kwargs,
        ):
            yield chunk

        latency = time.time() - start_time
        stats.record_request(provider_key, model_id, latency)
        health_monitor.record_result(provider_key, True, latency)
    except Exception as e:
        latency = time.time() - start_time
        stats.record_request(provider_key, model_id, latency, error=True)
        health_monitor.record_result(provider_key, False, latency, str(e))
        logger.error(f"Stream error: {e}", exc_info=True)
        error_data = json.dumps({"error": {"message": str(e), "type": "upstream_error"}})
        yield f"data: {error_data}\n\n"
        yield "data: [DONE]\n\n"


# ------------------------------------------------------------------
# Image generation endpoint
# ------------------------------------------------------------------
@app.post("/v1/images/generations")
async def image_generations(
    request: ImageGenerationRequest,
    authorization: Optional[str] = Header(None),
):
    api_key = _extract_api_key(authorization, None)

    width, height = 1024, 1024
    if request.size:
        parts = request.size.split("x")
        if len(parts) == 2:
            try:
                width, height = int(parts[0]), int(parts[1])
            except ValueError:
                pass

    model = request.model or "pollinations/flux"
    if request.provider:
        model = f"{request.provider}/{model.split('/')[-1]}"

    from providers.imagegen import ImageGenProvider
    img_provider = ImageGenProvider()

    messages = [{"role": "user", "content": request.prompt}]

    try:
        result = await img_provider.generate(
            messages, model, api_key=api_key,
            width=width, height=height,
            negative_prompt=request.negative_prompt or "",
            ratio=request.ratio or "1:1",
            count=str(request.n or 1),
        )

        content = result["choices"][0]["message"]["content"]
        url_start = content.find("Image URL: ")
        image_url = content[url_start + 11:] if url_start != -1 else content

        return {
            "created": int(time.time()),
            "data": [
                {
                    "url": image_url.strip(),
                    "revised_prompt": request.prompt,
                }
            ],
        }
    except Exception as e:
        logger.error(f"Image generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------
# Web search endpoint
# ------------------------------------------------------------------
@app.post("/v1/search")
async def web_search(
    request: SearchRequest,
    authorization: Optional[str] = Header(None),
):
    """AI-powered web search using Pollinations search model."""
    api_key = _extract_api_key(authorization, None)
    model = request.model or "gemini-search"

    from providers.pollinations import PollinationsProvider
    provider = PollinationsProvider()

    messages = [{"role": "user", "content": request.query}]

    try:
        result = await provider.generate(messages, model, api_key=api_key)
        content = result["choices"][0]["message"]["content"]
        return {
            "query": request.query,
            "model": model,
            "result": content,
            "created": int(time.time()),
        }
    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------
# Provider info endpoint
# ------------------------------------------------------------------
@app.get("/v1/providers")
async def list_providers():
    from providers.openai_compat import KEY_PROVIDERS
    result = []
    for name in get_provider_names():
        p = get_provider(name)
        models = [m.id for m in p.models]
        is_key = is_key_based_provider(name)
        env_key = KEY_PROVIDERS.get(name, {}).get("env_key", "") if is_key else ""
        is_healthy = health_monitor.is_healthy(name)
        result.append({
            "name": name,
            "free": not is_key,
            "requires_key": is_key,
            "env_key": env_key,
            "healthy": is_healthy,
            "model_count": len(models),
            "models": models[:20],
        })
    return {"providers": result}


# ------------------------------------------------------------------
# Admin endpoints
# ------------------------------------------------------------------
@app.get("/admin/status")
async def admin_status(authorization: Optional[str] = Header(None)):
    if SERVER_API_KEY and not _check_server_auth(authorization):
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {
        "version": "3.0.0",
        "config": {
            "rate_limit_per_minute": RATE_LIMIT_PER_MINUTE,
            "failover_enabled": FAILOVER_ENABLED,
            "dynamic_models": DYNAMIC_MODELS,
            "server_auth": bool(SERVER_API_KEY),
            "default_provider": DEFAULT_PROVIDER,
        },
        "stats": stats.get_stats(),
        "health": health_monitor.get_status(),
        "models_count": len(get_all_models()),
        "providers_count": len(get_provider_names()),
    }


@app.post("/admin/reload-models")
async def reload_models(authorization: Optional[str] = Header(None)):
    if SERVER_API_KEY and not _check_server_auth(authorization):
        raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        from providers.pollinations import PollinationsProvider
        await PollinationsProvider.discover_models()
        return {"status": "ok", "message": "Models reloaded", "total": len(get_all_models())}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/admin/reset-health/{provider}")
async def reset_provider_health(provider: str, authorization: Optional[str] = Header(None)):
    if SERVER_API_KEY and not _check_server_auth(authorization):
        raise HTTPException(status_code=401, detail="Unauthorized")
    if provider in health_monitor.provider_status:
        health_monitor.provider_status[provider]["healthy"] = True
        health_monitor.provider_status[provider]["consecutive_failures"] = 0
        return {"status": "ok", "message": f"Provider {provider} health reset"}
    raise HTTPException(status_code=404, detail=f"Provider {provider} not found in health monitor")


# ------------------------------------------------------------------
# Catch-all for undefined OpenAI endpoints
# ------------------------------------------------------------------
@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def catchall(path: str):
    return JSONResponse(
        status_code=404,
        content={"error": f"Endpoint /v1/{path} not found. Available: /v1/chat/completions, /v1/models, /v1/images/generations, /v1/search, /v1/providers"},
    )


# ------------------------------------------------------------------
# Run server
# ------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        log_level="info",
        access_log=True,
    )
