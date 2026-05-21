# tgpt-api v3.0

OpenAI-compatible API server powered by **free AI providers**. Host it on Render free tier, fly.io, Railway, or any Docker-capable platform.

Based on reverse-engineered APIs from [tgpt](https://github.com/aandrew-me/tgpt).

## Features

- **16+ Free AI Models** — No API key needed (GPT-4o, Mistral, Llama, Qwen, Gemini, etc.)
- **OpenAI-Compatible** — Drop-in replacement for OpenAI API (`/v1/chat/completions`, `/v1/models`)
- **Streaming & Non-Streaming** — Full SSE streaming support
- **Image Generation** — Via Pollinations (free, no key needed)
- **AI Web Search** — Search endpoint powered by AI
- **Auto-Failover** — If one provider fails, automatically tries alternatives
- **Rate Limiting** — Per-IP rate limiting to protect quotas
- **Health Monitoring** — Track provider health and response times
- **Usage Statistics** — Request counts, error rates, latency tracking
- **Model Aliases** — Use familiar names like `gpt-4`, `chatgpt`, `llama3`
- **Dynamic Model Discovery** — Fetches available models from Pollinations API on startup
- **Server Auth** — Optional API key protection for your server
- **Key-Based Providers** — Add your own OpenAI, DeepSeek, Gemini, or Groq API keys

## Quick Start

### Local Development

```bash
# Clone or download
cd tgpt-api

# Install dependencies
pip install -r requirements.txt

# Start the server
python server.py

# Server runs on http://localhost:10000
```

### Docker

```bash
# Build and run
docker build -t tgpt-api .
docker run -p 10000:10000 tgpt-api

# Or with environment variables
docker run -p 10000:10000 \
  -e RATE_LIMIT_PER_MINUTE=60 \
  -e SERVER_API_KEY=your-secret-key \
  tgpt-api
```

### Deploy to Render (Free Tier)

**Option A: Using render.yaml (Blueprint)**
1. Push this repo to your GitHub account
2. Go to [render.com](https://render.com) → New → Blueprint
3. Connect your repo — Render auto-detects `render.yaml`
4. Click Apply — Done! Your API will be live at `https://your-service.onrender.com`

**Option B: Manual Setup**
1. Push this repo to your GitHub account
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo
4. Set:
   - **Runtime**: Docker
   - **Port**: 10000 (Render auto-sets the PORT env var)
   - **Plan**: Free
5. Optionally add environment variables for API keys (OPENAI_API_KEY, etc.)
6. Deploy — Your API will be live at `https://your-service.onrender.com`

> **Note**: Render free tier spins down after 15 minutes of inactivity. First request after spin-down takes ~30 seconds to wake up.

## Free Models (No API Key Needed)

### Pollinations (16 models)
| Model | Description |
|-------|-------------|
| `openai` | GPT-4o-class model (default) |
| `openai-fast` | Fast GPT-4o-mini-class |
| `qwen-coder` | Qwen coding assistant |
| `mistral` | Mistral AI |
| `gemini-fast` | Google Gemini (fast) |
| `gemini-search` | Gemini with web search |
| `perplexity-fast` | Perplexity AI (fast) |
| `nova-fast` | Amazon Nova (fast) |
| `nova` | Amazon Nova |
| `llama` | Meta Llama |
| `llama-scout` | Llama Scout |
| `minimax` | MiniMax AI |
| `mistral-large` | Mistral Large |
| `polly` | Pollinations assistant |
| `qwen-vision` | Qwen with vision |
| `qwen-safety` | Qwen safety-checked |

### Sky (2 models)
| Model | Description |
|-------|-------------|
| `gpt-4.1-mini` | GPT-4.1-mini via Sky |
| `deepseek-v4-flash` | DeepSeek v4 Flash |

### KoboldAI (1 model)
| Model | Description |
|-------|-------------|
| `tiefighter` | Tiefighter-13B creative model |

### Unreliable Providers (may work intermittently)
| Provider | Models | Note |
|----------|--------|------|
| `kimi` | k2, k1.5 | Anonymous usage limits |
| `duckduckgo` | o3-mini, gpt-4o-mini | VQD token acquisition unreliable |
| `isou` | DeepSeek R1, V3, Qwen 72B | API may have changed |

## Key-Based Providers (Need API Keys)

Set environment variables to enable:

| Provider | Env Variable | Models |
|----------|-------------|--------|
| OpenAI | `OPENAI_API_KEY` | gpt-4.1, gpt-4o, o3, o4-mini, etc. |
| DeepSeek | `DEEPSEEK_API_KEY` | deepseek-reasoner, deepseek-chat |
| Gemini | `GEMINI_API_KEY` | gemini-2.0-flash, gemini-2.5-pro |
| Groq | `GROQ_API_KEY` | llama-4-scout, mixtral-8x7b |
| Cerebras | `CEREBRAS_API_KEY` | (via OPENAI provider) |

## API Reference

### Chat Completions

```bash
# Non-streaming
curl http://localhost:10000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false
  }'

# Streaming
curl http://localhost:10000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'

# With provider prefix
curl http://localhost:10000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sky/gpt-4.1-mini",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Using aliases
curl http://localhost:10000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### List Models

```bash
# All models
curl http://localhost:10000/v1/models

# Free models only
curl "http://localhost:10000/v1/models?free_only=true"

# Models for a specific provider
curl "http://localhost:10000/v1/models?provider=pollinations"
```

### Image Generation

```bash
curl http://localhost:10000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A beautiful sunset over mountains",
    "model": "pollinations/flux",
    "size": "1024x1024"
  }'
```

### AI Web Search

```bash
curl http://localhost:10000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?"}'
```

### Health & Stats

```bash
# Health check
curl http://localhost:10000/health

# Usage statistics
curl http://localhost:10000/stats

# Provider info
curl http://localhost:10000/v1/providers
```

### Admin Endpoints

```bash
# Full status (requires SERVER_API_KEY if set)
curl http://localhost:10000/admin/status

# Reload models from API
curl -X POST http://localhost:10000/admin/reload-models

# Reset provider health
curl -X POST http://localhost:10000/admin/reset-health/pollinations
```

## Use with OpenAI SDK

```python
from openai import OpenAI

# Point to your tgpt-api server
client = OpenAI(
    base_url="http://localhost:10000/v1",
    api_key="not-needed"  # Free models don't need a key
)

# Chat completion
response = client.chat.completions.create(
    model="openai",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)

# Streaming
for chunk in client.chat.completions.create(
    model="openai",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
```

## Use with LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:10000/v1",
    api_key="not-needed",
    model="openai"
)

result = llm.invoke("What is the meaning of life?")
print(result.content)
```

## Use with JavaScript

```javascript
import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: 'http://localhost:10000/v1',
  apiKey: 'not-needed',
});

const response = await client.chat.completions.create({
  model: 'openai',
  messages: [{ role: 'user', content: 'Hello!' }],
});

console.log(response.choices[0].message.content);
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | 10000 | Server port |
| `SERVER_API_KEY` | (empty) | Optional auth key for the server |
| `RATE_LIMIT_PER_MINUTE` | 60 | Max requests per IP per minute |
| `DEFAULT_PROVIDER` | pollinations | Default provider for model resolution |
| `FAILOVER_ENABLED` | true | Auto-failover on provider errors |
| `DYNAMIC_MODELS` | true | Discover models from Pollinations API |
| `OPENAI_API_KEY` | (empty) | OpenAI API key |
| `DEEPSEEK_API_KEY` | (empty) | DeepSeek API key |
| `GEMINI_API_KEY` | (empty) | Google Gemini API key |
| `GROQ_API_KEY` | (empty) | Groq API key |
| `CEREBRAS_API_KEY` | (empty) | Cerebras API key |
| `OLLAMA_URL` | localhost:11434 | Ollama server URL |

## Model Aliases

Common model names are automatically resolved:

| Alias | Resolves To |
|-------|-------------|
| `gpt-4` | `openai` |
| `gpt-4o` | `openai` |
| `gpt-3.5-turbo` | `openai-fast` |
| `chatgpt` | `openai` |
| `llama3` | `llama` |
| `deepseek-r1` | `pollinations/deepseek` |
| `gemini-pro` | `gemini-fast` |
| `perplexity` | `perplexity-fast` |

## Architecture

```
tgpt-api/
├── server.py              # FastAPI main server (v3.0)
├── providers/
│   ├── __init__.py        # Provider registry & model routing
│   ├── base.py            # BaseProvider ABC + SSE helpers
│   ├── pollinations.py    # Pollinations (16+ free models)
│   ├── sky.py             # Sky AI (2 free models)
│   ├── koboldai.py        # KoboldAI (1 free model)
│   ├── isou.py            # iSou (unreliable, 3 models)
│   ├── kimi.py            # Kimi (rate-limited, 2 models)
│   ├── duckduckgo.py      # DuckDuckGo (unreliable, 5 models)
│   ├── ollama.py          # Local Ollama (8 models)
│   ├── openai_compat.py   # OpenAI/DeepSeek/Gemini/Groq (key-based)
│   └── imagegen.py        # Image generation (Pollinations + Arta)
├── utils/
│   ├── __init__.py
│   └── helpers.py         # Utility functions
├── requirements.txt
├── Dockerfile
├── render.yaml
├── .env.example
└── test_comprehensive.py  # Full test suite
```

## Tips

1. **Best free model**: `openai` is the most reliable free model
2. **Fastest responses**: `openai-fast` or `sky/gpt-4.1-mini`
3. **Creative writing**: `koboldai/tiefighter` is uncensored
4. **Search queries**: Use the `/v1/search` endpoint
5. **Rate limits**: Free providers have per-IP limits. Space out requests.
6. **Auto-failover**: If a model fails, the server tries alternatives automatically
7. **Add API keys**: For premium models, add your own OpenAI/DeepSeek/Gemini keys via env vars

## Limitations

- Free providers may rate-limit under heavy use
- Some models may become temporarily unavailable
- DuckDuckGo and iSou providers are unreliable
- Kimi has anonymous usage limits
- No conversation persistence (stateless API)
- No embeddings endpoint (coming soon)

## License

MIT — Based on [tgpt](https://github.com/aandrew-me/tgpt) by aandrew-me
