"""
UvA LLM Proxy — Test & Investigation Script
Proxy: https://llmproxy.uva.nl  (LiteLLM Enterprise, OpenAI-compatible)

Usage:
    Set your API key via environment variable or .env file:
        UVA_LLM_API_KEY=sk-...
    Then run:
        python uva_llm_proxy_tester.py
"""

import os
import time
import json
import requests
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
BASE_URL = "https://llmproxy.uva.nl"
API_KEY  = os.getenv("UVA_LLM_API_KEY", "YOUR_API_KEY_HERE")

# Models that are not chat models — skip in chat tests
NON_CHAT_MODELS = {"default-image"}

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

def get(path: str, params: dict = None) -> dict:
    r = requests.get(f"{BASE_URL}{path}", headers=HEADERS, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def post(path: str, body: dict) -> dict:
    r = requests.post(f"{BASE_URL}{path}", headers=HEADERS, json=body, timeout=60)
    r.raise_for_status()
    return r.json()

def extract_content(data: dict) -> tuple[str, str]:
    """
    Safely extract (content, reasoning_content) from a non-streaming response.
    Reasoning models put their output in reasoning_content instead of content.
    """
    msg = data["choices"][0]["message"]
    content   = (msg.get("content")           or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    return content, reasoning

def stream_content(model: str, messages: list, max_tokens: int = 100) -> tuple[str, str, float]:
    """
    Stream a chat completion and return (content, reasoning_content, elapsed_seconds).
    Handles both normal and reasoning models.
    """
    t0 = time.perf_counter()
    r = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=HEADERS,
        json={"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True},
        stream=True,
        timeout=60,
    )
    r.raise_for_status()
    content_parts   = []
    reasoning_parts = []
    for line in r.iter_lines():
        if line and line != b"data: [DONE]":
            raw = line.decode().removeprefix("data: ")
            try:
                chunk = json.loads(raw)
                delta = chunk["choices"][0]["delta"]
                content_parts.append(  delta.get("content")           or "")
                reasoning_parts.append(delta.get("reasoning_content") or "")
            except (json.JSONDecodeError, KeyError):
                pass
    elapsed = time.perf_counter() - t0
    return "".join(content_parts).strip(), "".join(reasoning_parts).strip(), elapsed

def print_surf(data: dict):
    """Print SURF-specific metadata if present."""
    surf = data.get("surf")
    if surf:
        print(f"  GPU power   : {surf.get('gpu_power', 'N/A'):.2f} W")
        print(f"  Compute time: {surf.get('compute_time_s', 'N/A'):.3f} s")

def print_response(content: str, reasoning: str):
    """Print content and reasoning, labelling clearly which is which."""
    if reasoning:
        # Truncate long reasoning for readability
        preview = reasoning[:300] + ("..." if len(reasoning) > 300 else "")
        print(f"  Reasoning: {preview}")
    if content:
        print(f"  Response : {content}")
    if not content and not reasoning:
        print("  Response : (empty)")

# ── 1. Health check ───────────────────────────────────────────────────────────
def check_health():
    section("1. Health Check")
    data = get("/health/readiness")
    print(json.dumps(data, indent=2))

# ── 2. List available models ──────────────────────────────────────────────────
def list_models() -> list[str]:
    section("2. Available Models")
    data = get("/v1/models")
    models = [m["id"] for m in data.get("data", [])]
    for m in models:
        print(f"  • {m}")
    print(f"\n  Total: {len(models)} model(s)")
    return models

# ── 3. Detailed model info ────────────────────────────────────────────────────
def model_info():
    section("3. Model Group Info")
    try:
        data = get("/model_group/info")
        groups = data.get("data", [])
        for g in groups:
            name = g.get("model_group", "?")
            providers = [d.get("litellm_params", {}).get("model", "?")
                         for d in g.get("model_info", [])]
            print(f"  Group: {name}")
            print(f"    Providers: {providers}")
            print(f"    Max tokens: {g.get('max_input_tokens', 'N/A')}")
            print()
    except Exception as e:
        print(f"  (skipped — {e})")

# ── 4. Simple chat completion ─────────────────────────────────────────────────
def chat_completion(model: str, prompt: str = "Say hello in one sentence.") -> str:
    section(f"4. Chat Completion  [{model}]")
    t0 = time.perf_counter()
    data = post("/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 100,
        "temperature": 0.7,
    })
    elapsed = time.perf_counter() - t0
    content, reasoning = extract_content(data)
    usage = data.get("usage", {})
    print(f"  Prompt   : {prompt}")
    print_response(content, reasoning)
    print(f"  Tokens   : prompt={usage.get('prompt_tokens','?')}  "
          f"completion={usage.get('completion_tokens','?')}  "
          f"total={usage.get('total_tokens','?')}")
    print(f"  Latency  : {elapsed:.2f}s")
    print_surf(data)
    return content or reasoning

# ── 5. Streaming chat completion ──────────────────────────────────────────────
def chat_completion_stream(model: str, prompt: str = "Count from 1 to 5."):
    section(f"5. Streaming Chat  [{model}]")
    messages = [{"role": "user", "content": prompt}]
    print(f"  Prompt: {prompt}")
    content, reasoning, elapsed = stream_content(model, messages, max_tokens=150)
    print_response(content, reasoning)
    print(f"  Latency: {elapsed:.2f}s")

# ── 6. Multi-turn conversation ────────────────────────────────────────────────
def multi_turn(model: str):
    section(f"6. Multi-turn Conversation  [{model}]")
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user",   "content": "What is the capital of France?"},
    ]
    for turn in range(2):
        data = post("/v1/chat/completions", {
            "model": model,
            "messages": messages,
            "max_tokens": 80,
        })
        content, reasoning = extract_content(data)
        reply = content or reasoning
        print(f"  User : {messages[-1]['content']}")
        print(f"  Bot  : {reply}\n")
        messages.append({"role": "assistant", "content": reply})
        if turn == 0:
            messages.append({"role": "user", "content": "And what language do they speak there?"})

# ── 7. Token counting ─────────────────────────────────────────────────────────
def count_tokens(model: str, text: str = "The quick brown fox jumps over the lazy dog."):
    section(f"7. Token Counter  [{model}]")
    try:
        data = post("/utils/token_counter", {
            "model": model,
            "messages": [{"role": "user", "content": text}],
        })
        print(f"  Text  : {text}")
        print(f"  Tokens: {data.get('total_tokens', data)}")
    except Exception as e:
        print(f"  (skipped — {e})")

# ── 8. Embeddings ─────────────────────────────────────────────────────────────
def test_embeddings(models: list[str]):
    section("8. Embeddings")
    embedding_candidates = [m for m in models if any(
        kw in m.lower() for kw in ["embed", "ada", "text-embed"]
    )]
    if not embedding_candidates:
        print("  No obvious embedding model found — trying 'text-embedding-ada-002'")
        embedding_candidates = ["text-embedding-ada-002"]
    model = embedding_candidates[0]
    try:
        data = post("/v1/embeddings", {
            "model": model,
            "input": "Hello, world!",
        })
        vec = data["data"][0]["embedding"]
        print(f"  Model : {model}")
        print(f"  Dim   : {len(vec)}")
        print(f"  First5: {vec[:5]}")
    except Exception as e:
        print(f"  (skipped — {e})")

# ── 9. Benchmark: streaming latency across all chat models ────────────────────
def benchmark(models: list[str], prompt: str = "Reply with exactly one word: yes."):
    section("9. Latency Benchmark (streaming)")
    chat_models = [m for m in models if m not in NON_CHAT_MODELS]
    results = []
    for model in chat_models[:5]:
        try:
            messages = [{"role": "user", "content": prompt}]
            content, reasoning, elapsed = stream_content(model, messages, max_tokens=20)
            reply = content or reasoning
            kind  = " [reasoning]" if reasoning and not content else ""
            flag  = "  ⚠ empty" if not reply else ""
            results.append((model, elapsed, reply))
            print(f"  {model:<40} {elapsed:.2f}s  →  {reply!r}{kind}{flag}")
        except Exception as e:
            print(f"  {model:<40} ERROR: {e}")
    if results:
        non_empty = [r for r in results if r[2]]
        if non_empty:
            fastest = min(non_empty, key=lambda x: x[1])
            print(f"\n  Fastest (non-empty): {fastest[0]} ({fastest[1]:.2f}s)")

# ── 10. Key / spend info ──────────────────────────────────────────────────────
def key_info():
    section("10. Key Info & Spend")
    try:
        data = get("/key/info")
        info = data.get("info", {})
        print(f"  Alias     : {info.get('key_alias', 'N/A')}")
        print(f"  Spend     : ${info.get('spend', 0):.4f}")
        print(f"  Expires   : {info.get('expires', 'N/A')}")
        print(f"  Models    : {info.get('models', [])}")
        print(f"  Max budget: {info.get('max_budget', 'unlimited')}")
        print(f"  RPM limit : {info.get('rpm_limit', 'unlimited')}")
        print(f"  TPM limit : {info.get('tpm_limit', 'unlimited')}")
        model_spend = info.get("model_spend", {})
        if model_spend:
            print("  Spend by model:")
            for m, s in model_spend.items():
                print(f"    {m}: ${s:.4f}")
    except Exception as e:
        print(f"  (skipped — {e})")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("UvA LLM Proxy — Test & Investigation")
    print(f"Base URL : {BASE_URL}")
    print(f"API Key  : {API_KEY[:8]}{'*' * max(0, len(API_KEY)-8)}")

    check_health()
    models = list_models()
    model_info()

    if not models:
        print("\nNo models returned — check your API key.")
    else:
        chat_model = next((m for m in models if m not in NON_CHAT_MODELS), models[0])

        chat_completion(chat_model)
        chat_completion_stream(chat_model)
        multi_turn(chat_model)
        count_tokens(chat_model)
        test_embeddings(models)
        benchmark(models)
        key_info()

    print("\n✓ Done.")
