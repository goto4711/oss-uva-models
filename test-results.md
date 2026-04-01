# UvA LLM Proxy — Team Readiness Report

![header](https://aichat.uva.nl/api/images/?t=TRHP7Oy15NuQIyIAe0gGxNCxPOes3sBPD1GV&img=KU8ZprdeU7v0Y7DPe4xvmT5GiSAi1ny0rEkc.png)

**Prepared by:** FGW / ILLC — Tobias Blanke  
**Date:** 1 April 2026  
**Proxy:** https://llmproxy.uva.nl  
**LiteLLM version:** 1.80.7 (Enterprise)  
**Key alias:** expires 31 July 2026

---

## 1. Overview

This report documents a full technical investigation of the UvA LLM Proxy, a
LiteLLM Enterprise gateway running on SURF HPC infrastructure. The proxy provides
UvA researchers with OpenAI-compatible API access to a set of open-source language
and image models hosted on Dutch academic compute. All experiments were conducted
on 1 April 2026 using a dedicated API key with no budget or rate limits.

The investigation covered:
- Proxy health and available models
- Chat completion (streaming and non-streaming)
- Reasoning and content extraction
- Image generation and visual understanding
- GPU energy consumption and environmental impact

All scripts produced during this investigation are available as standalone Python
files and are described in Section 7.

---

## 2. Infrastructure

### 2.1 Proxy

The proxy is a **LiteLLM Enterprise** instance (v1.80.7) running at
`https://llmproxy.uva.nl`. It exposes an OpenAI-compatible REST API
(`/v1/chat/completions`, `/v1/images/generations`, etc.) and acts as a gateway
to models hosted on SURF GPU infrastructure.

**Key proxy properties:**
- License valid until 13 October 2026
- Uses `aiohttp` async transport
- Logging via `_ProxyDBLogger` and `ServiceLogging`
- Response caching: **not enabled** (`cache: null`)
- Parallel request limiting: active (`_PROXY_MaxParallelRequestsHandler_v3`)

### 2.2 API Key

| Property | Value |
|---|---|
| Alias | `XYZ` |
| Expires | 31 July 2026 |
| Max budget | None |
| RPM limit | None |
| TPM limit | None |
| Spend to date | $0.00 (internal SURF allocation) |

### 2.3 SURF Metadata

A non-standard `surf` field is appended to non-streaming chat completion
responses by the SURF backend. It contains:

```json
"surf": {
  "gpu_power": 260.1,        // GPU power draw in Watts
  "compute_time_s": 0.153    // Actual GPU compute time in seconds
}
```

This field is **only present in non-streaming responses** and was confirmed on
all three chat models. It is not present in streaming responses or image
generation responses.

---

## 3. Available Models

| Model | Type | Streaming | SURF metadata | Notes |
|---|---|---|---|---|
| `Qwen-2.5-VL` | Vision-language, chat | ✅ | ✅ | Fastest; supports image input |
| `mistral-small-3.2` | Chat | ✅ | ✅ | Most verbose outputs |
| `gpt-oss-120b` | Chat | ❌ | ✅ | Most energy-efficient; intermittent empty responses on short prompts |
| `default-image` | Image generation | N/A | ❌ | ~5.5s per 1024×1024 image |

### 3.1 Known Issues

**`gpt-oss-120b` — intermittent empty responses**  
This model intermittently returns empty `content` on short or highly constrained
prompts (e.g. `"Reply with one word: yes"`). The issue is non-deterministic and
appears to be a SURF backend bug. It does not affect longer conversational
prompts. Workaround: use non-streaming mode and validate response content before
use.

**Streaming does not return token counts**  
Streaming responses do not include a `usage` chunk by default. Fix: add
`"stream_options": {"include_usage": true}` to the request body.

**SURF backend has no outbound internet access**  
The model inference backend cannot fetch external URLs. Any image passed to
`Qwen-2.5-VL` for visual understanding must be sent as a **base64 data URI**,
not as a URL. This applies to both locally generated images and images fetched
from the web.

**External image hosts may block plain requests**  
Some hosts (e.g. Wikimedia) return HTTP 403 unless a browser-like `User-Agent`
header is sent. Always use a proper `User-Agent` when fetching images
client-side.

---

## 4. Chat Completion & Reasoning

### 4.1 API Usage

All three chat models use the standard OpenAI chat completions endpoint:

```
POST /v1/chat/completions
{
  "model":      "Qwen-2.5-VL",
  "messages":   [{"role": "user", "content": "..."}],
  "max_tokens": 512,
  "stream":     true,
  "stream_options": {"include_usage": true}
}
```

For `gpt-oss-120b`, set `"stream": false`.

### 4.2 Reasoning

None of the three models return a dedicated `reasoning_content` field. They are
instruction-tuned models that embed their reasoning as prose inside the `content`
field. This is referred to as **inline reasoning**.

A dedicated `reasoning_content` field (as used by DeepSeek-R1 / QwQ-style
models) would require a different model to be added to the proxy.

| Reasoning type | Field | Models on this proxy |
|---|---|---|
| Dedicated / separated | `message.reasoning_content` | None currently |
| Inline (prose) | `message.content` | Qwen, Mistral, gpt-oss-120b |

### 4.3 Multi-turn Conversations

Multi-turn conversations work correctly on all models. Maintain a `messages`
list and append each assistant reply before sending the next user turn:

```python
messages = [{"role": "system", "content": "You are a concise assistant."}]
messages.append({"role": "user",      "content": "..."})
# after response:
messages.append({"role": "assistant", "content": reply})
messages.append({"role": "user",      "content": "follow-up..."})
```

### 4.4 Model Comparison — CRT Reasoning Task

All three models correctly solved the bat-and-ball problem ($0.05), avoiding the
common intuitive error ($0.10). Response styles differ significantly:

| Model | Tokens | Latency | Style |
|---|---|---|---|
| `gpt-oss-120b` | 478 | 3.9s | Concise — answer first, then proof |
| `Qwen-2.5-VL` | 514 | 7.6s | Step-by-step with boxed final answer |
| `mistral-small-3.2` | 868 | 27.2s | Verbose — includes common mistake analysis |

---

## 5. Image Capabilities

### 5.1 Image Generation (`default-image`)

```
POST /v1/images/generations
{
  "model":           "default-image",
  "prompt":          "...",
  "n":               1,
  "size":            "1024x1024",
  "response_format": "b64_json"
}
```

**Response format:** The response includes non-standard keys
(`background`, `output_format`, `quality`, `usage`) alongside the standard
`data` array, suggesting a custom SURF wrapper (likely around a Stable Diffusion
or similar open model).

**Performance:** ~5.5s per 1024×1024 image.  
**Quality:** Photorealistic outputs with good scene composition. Known weakness:
text rendering on signs and displays is garbled (common to all diffusion models).

**Test result:** A prompt for *"a red double-decker bus on a rainy Amsterdam
street at dusk"* produced a high-quality photorealistic image with correct
architecture, lighting, and weather. The model's training bias associated the
red bus with London rather than Amsterdam — a known VL model limitation.

### 5.2 Image Understanding (`Qwen-2.5-VL`)

`Qwen-2.5-VL` accepts image inputs via the multimodal message format:

```python
{
  "role": "user",
  "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text",      "text": "Describe this image."}
  ]
}
```

**Important:** Always send images as base64 data URIs. The SURF backend cannot
fetch external URLs.

**Performance:** 2–14s depending on response length. Image tokens dominate
prompt token counts (typically 1400–2100 total tokens for a 1024×1024 image).

**Quality:** Detailed, accurate descriptions. The model correctly identified:
- Scene composition, lighting, and weather conditions
- Fine-grained details (license plates, destination displays, signage)
- Time-of-day reasoning from visual cues (blue-hour sky, wet reflections,
  artificial lighting)

**Recommended `max_tokens`:** Use ≥ 512 for descriptive questions; Qwen is
verbose and will truncate at 256.

### 5.3 Image Workflow

The recommended end-to-end workflow for image tasks:

```
1. Generate image     →  POST /v1/images/generations
                          save response b64_json to local file

2. Load for VL model  →  read file, encode as base64 data URI

3. Understand image   →  POST /v1/chat/completions
                          with image_url content block (base64)

4. Fetch external img →  requests.get(url, headers={"User-Agent": "..."})
                          encode response bytes as base64 data URI
```

---

## 6. GPU & Environmental Impact

All measurements used non-streaming mode to ensure consistent SURF metadata
availability. Each condition was run 3 times; values below are means.

### 6.1 Energy per Token (J/token)

| Model | Short | Medium | Long | Trend |
|---|---|---|---|---|
| `gpt-oss-120b` | 0.58 | 1.08 | **1.20** | Low, stable |
| `Qwen-2.5-VL` | 0.97 | 3.56 | **3.76** | Medium |
| `mistral-small-3.2` | 2.50 | 6.22 | **6.48** | High |

`gpt-oss-120b` is **3.1× more efficient than Qwen** and **5.4× more efficient
than Mistral** per token on long outputs.

### 6.2 GPU Power Draw

| Model | Power (W) | Notes |
|---|---|---|
| `Qwen-2.5-VL` | ~260 W | Highest draw |
| `gpt-oss-120b` | ~231 W | Mid draw, highest throughput |
| `mistral-small-3.2` | ~207 W | Lowest draw, lowest throughput |

Power draw is **stable across output lengths** for all models (< 2W variance),
indicating consistent GPU utilisation rather than dynamic scaling.

### 6.3 Non-GPU Overhead

The fraction of wall-clock time spent outside GPU compute (network, queuing,
tokenisation):

| Model | Short | Medium | Long |
|---|---|---|---|
| `gpt-oss-120b` | 81% | 42% | 18% |
| `Qwen-2.5-VL` | 75% | 12% | 4% |
| `mistral-small-3.2` | 70% | 6% | 3% |

**Key insight:** For short prompts, the majority of latency is non-GPU overhead.
Batching short requests or using async calls will yield significant wall-clock
improvements without any change to energy consumption.

### 6.4 Carbon Footprint

Using Dutch grid carbon intensity of **270 gCO₂/kWh** (CBS, 2024):

$$\text{gCO}_2 = \text{Joules} \times 2.78 \times 10^{-7} \times 270$$

| Model | Short | Medium | Long |
|---|---|---|---|
| `gpt-oss-120b` | 0.006 gCO₂ | 0.031 gCO₂ | **0.080 gCO₂** |
| `Qwen-2.5-VL` | 0.003 gCO₂ | 0.089 gCO₂ | **0.237 gCO₂** |
| `mistral-small-3.2` | 0.005 gCO₂ | 0.148 gCO₂ | **0.401 gCO₂** |

In absolute terms these are small. At scale — say 10,000 long requests per day —
the difference between `gpt-oss-120b` and `mistral-small-3.2` is
**~3.2 kg CO₂/day**, or ~1.2 tonnes CO₂/year.

### 6.5 Model Selection Guidance

| Priority | Recommended model |
|---|---|
| Lowest energy / token | `gpt-oss-120b` |
| Fastest response | `Qwen-2.5-VL` (streaming) |
| Image understanding | `Qwen-2.5-VL` (only VL model) |
| Image generation | `default-image` |
| Avoid for large-scale use | `mistral-small-3.2` (5× less efficient) |

---

## 7. Scripts

All scripts are self-contained Python files. Set `UVA_LLM_API_KEY` in a `.env`
file before running.

| Script | Purpose |
|---|---|
| `uva_llm_proxy_tester.py` | Full proxy health check, model listing, chat, streaming, multi-turn, token counting, embeddings, latency benchmark, key info |
| `reasoning_demo.py` | Extracts and displays `content` and `reasoning_content` across all chat models; handles both dedicated and inline reasoning |
| `image_demo.py` | Image generation (`default-image`) + visual understanding (`Qwen-2.5-VL`); includes base64 encoding utilities and external image fetching |
| `gpu_benchmark.py` | GPU energy benchmark across models and output lengths; outputs timestamped `.csv` and `.log` files |

### Common dependencies

```
pip install requests python-dotenv
```

### Shared patterns used across all scripts

```python
# Always request token counts in streaming mode
"stream_options": {"include_usage": True}

# Always send images as base64, never as URLs
f"data:{mime};base64,{base64.b64encode(img_bytes).decode()}"

# Always use a User-Agent when fetching external images
requests.get(url, headers={"User-Agent": "Mozilla/5.0 ..."})

# Always use non-streaming for gpt-oss-120b
if model == "gpt-oss-120b":
    # stream=False
```

---

## 8. Quick Reference

### Endpoint summary

| Endpoint | Use |
|---|---|
| `GET  /health/readiness` | Proxy health check |
| `GET  /v1/models` | List available models |
| `GET  /model_group/info` | Detailed model metadata |
| `POST /v1/chat/completions` | Chat (all chat models) |
| `POST /v1/images/generations` | Image generation |
| `POST /v1/embeddings` | Embeddings (not available on this key) |
| `POST /utils/token_counter` | Count tokens for a given model |
| `GET  /key/info` | Key spend and limits |

### Request checklist

- [ ] `Authorization: Bearer sk-...` header on every request
- [ ] `"stream_options": {"include_usage": true}` for token counts in streaming
- [ ] `"stream": false` for `gpt-oss-120b`
- [ ] Images as base64 data URIs, not URLs
- [ ] `max_tokens` ≥ 512 for Qwen image description tasks
- [ ] Validate response content for `gpt-oss-120b` (may return empty on short prompts)

