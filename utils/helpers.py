"""
Utility helpers for the tgpt-api server.
"""
import random
import string
import time
import uuid
from typing import Optional


def generate_random_number(length: int = 19) -> str:
    """Generate a random numeric string of given length."""
    return "".join(random.choices(string.digits, k=length))


def generate_random_string(length: int = 36) -> str:
    """Generate a random alphanumeric string of given length."""
    chars = string.ascii_letters + string.digits + "-"
    return "".join(random.choices(chars, k=length))


def generate_chat_id() -> str:
    """Generate a unique chat completion ID."""
    return f"chatcmpl-{uuid.uuid4().hex[:29]}"


def current_timestamp() -> int:
    """Return current Unix timestamp in seconds."""
    return int(time.time())


def get_model_owner(model: str) -> str:
    """Derive an owner string from the model name for the model listing."""
    model_lower = model.lower()
    if "gpt" in model_lower or "openai" in model_lower or "o3" in model_lower or "o4" in model_lower:
        return "openai"
    elif "claude" in model_lower:
        return "anthropic"
    elif "gemini" in model_lower:
        return "google"
    elif "deepseek" in model_lower:
        return "deepseek"
    elif "llama" in model_lower:
        return "meta"
    elif "mistral" in model_lower:
        return "mistral"
    elif "qwen" in model_lower:
        return "alibaba"
    elif "grok" in model_lower:
        return "xai"
    elif "kimi" in model_lower:
        return "moonshot"
    elif "nova" in model_lower:
        return "amazon"
    elif "glm" in model_lower:
        return "zhipu"
    elif "minimax" in model_lower:
        return "minimax"
    elif "polly" in model_lower:
        return "pollinations"
    elif "gemma" in model_lower:
        return "google"
    elif "perplexity" in model_lower:
        return "perplexity"
    elif "tiefighter" in model_lower or "kobold" in model_lower:
        return "koboldai"
    elif "flux" in model_lower or "turbo" in model_lower or "sana" in model_lower:
        return "pollinations"
    else:
        return "tgpt-api"
