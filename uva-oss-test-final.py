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

SCRIPT_VERSION = "9"

# ── Configuration ────────────────────────────────────────────────────────────
BASE_URL = "https://llmproxy.uva.nl"
API_KEY  = os.getenv("UVA_LLM_API_KEY", "YOUR_API_KEY_HERE")

NON_CHAT_MODELS = {"default-image"}

# Models that return empty content in streaming mode — use non-streaming instead
FORCE_NON_STREAMING = {"gpt-oss-120b"}

# Known model quirks — shown in the model list and benchmark output
MODEL_NOTES = {
    "gpt-oss-120b": "intermittent empty responses on short prompts (SURF backend bug)",
}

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

def extract_content(data: dict) -> str:
    """Safely extract message content from a non-streaming response."""
    return (data["choices"][0]["message"].get("content") or "").strip()

def stream_collect(model: str, messages: list, max_tokens: int = 100) -> tuple[str, float]:
    """
    Stream a completion and return (assembled_text, elapsed_seconds).
    Uses iter_content with a manual buffer to handle SSE blank-line separators.
    """
    t0 = time.perf_counter()
    r = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=HEADERS,
        json={"model": model, "messages": messages,
              "max_tokens": max_tokens, "stream": True},
        stream=True,
        timeout=60,
    )
    r.raise_for_status()
    tokens = []
    buffer = ""
    for raw_bytes in r.iter_content(chunk_size=None):
        buffer += raw_bytes.decode("utf-8")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                try:
                    chunk = json.loads(line[6:])
                    token = chunk["choices"][0]["delta"].get("content") or ""
                    tokens.append(token)
                except (json.JSONDecodeError, KeyError):
                    pass
    elapsed = time.perf_counter() - t0
    return "".join(tokens).strip(), elapsed

def complete(model: str, messages: list, max_tokens: int = 100) -> tuple[str, float, str]:
    """
    Smart completion: streams by default, falls back to non-streaming for
    models in FORCE_NON_STREAMING. Returns (reply, elapsed, mode).
    """
    if model in FORCE_NON_STREAMING:
        t0 = time.perf_counter()
        data = post("/v1/chat/completions",
                    {"model": model, "messages": messages, "max_tokens": max_tokens})
        elapsed = time.perf_counter() - t0
        return extract_content(data), elapsed, "non-streaming"
    else:
        reply, elapsed = stream_collect(model, messages, max_tokens)
        return reply, elapsed, "streaming"

def print_surf(data: dict):
    """Print SURF HPC metadata if present."""
    surf = data.get("surf")
    if surf:
        print(f"  GPU power   : {surf.get('gpu_power', 'N/A'):.2f} W")
        print(f"  Compute time: {surf.get('compute_time_s', 'N/A'):.3f} s")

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
        tags = []
        if m in FORCE_NON_STREAMING:
            tags.append("non-streaming")
        if m in NON_CHAT_MODELS:
            tags.append("image")
        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        note_str = f"\n      ⚠ {MODEL_NOTES[m]}" if m in MODEL_NOTES else ""
        print(f"  • {m}{tag_str}{note_str}")
    print(f"\n  Total: {len(models)} model(s)")
    return models

# ── 3. Detailed model info ────────────────────────────────────────────────────
def model_info():
    section("3. Model Group Info")
    try:
        data = get("/model_group/info")
        for g in data.get("data", []):
            name = g.get("model_group", "?")
            providers = [d.get("litellm_params", {}).get("model", "?")
                         for d in g.get("model_info", [])]
            print(f"  Group: {name}")
            print(f"    Providers : {providers}")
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
    reply = extract_content(data)
    usage = data.get("usage", {})
    print(f"  Prompt   : {prompt}")
    print(f"  Response : {reply}")
    print(f"  Tokens   : prompt={usage.get('prompt_tokens','?')}  "
          f"completion={usage.get('completion_tokens','?')}  "
          f"total={usage.get('total_tokens','?')}")
    print(f"  Latency  : {elapsed:.2f}s")
    print_surf(data)
    return reply

# ── 5. Streaming chat completion ──────────────────────────────────────────────
def chat_completion_stream(model: str, prompt: str = "Count from 1 to 5."):
    section(f"5. Streaming Chat  [{model}]")
    messages = [{"role": "user", "content": prompt}]
    print(f"  Prompt  : {prompt}")
    reply, elapsed = stream_collect(model, messages, max_tokens=150)
    print(f"  Response: {reply}")
    print(f"  Latency : {elapsed:.2f}s")

# ── 6. Multi-turn conversation ────────────────────────────────────────────────
def multi_turn(model: str):
    section(f"6. Multi-turn Conversation  [{model}]")
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user",   "content": "What is the capital of France?"},
    ]
    for turn in range(2):
        reply, _, _ = complete(model, messages, max_tokens=80)
        print(f"  User : {messages[-1]['content']}")
        print(f"  Bot  : {reply}\n")
        messages.append({"role": "assistant", "content": reply})
        if turn == 0:
            messages.append({"role": "user",
                             "content": "And what language do they speak there?"})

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
    candidates = [m for m in models if any(
        kw in m.lower() for kw in ["embed", "ada", "text-embed"]
    )]
    if not candidates:
        print("  No embedding model found in model list — trying 'text-embedding-ada-002'")
        candidates = ["text-embedding-ada-002"]
    try:
        data = post("/v1/embeddings", {"model": candidates[0], "input": "Hello, world!"})
        vec = data["data"][0]["embedding"]
        print(f"  Model : {candidates[0]}")
        print(f"  Dim   : {len(vec)}")
        print(f"  First5: {vec[:5]}")
    except Exception as e:
        print(f"  (skipped — {e})")

# ── 9. Benchmark ─────────────────────────────────────────────────────────────
def benchmark(models: list[str], prompt: str = "Reply with exactly one word: yes."):
    section("9. Latency Benchmark")
    chat_models = [m for m in models if m not in NON_CHAT_MODELS]
    results = []
    for model in chat_models[:5]:
        try:
            messages = [{"role": "user", "content": prompt}]
            reply, elapsed, mode = complete(model, messages, max_tokens=50)
            tags = []
            if mode != "streaming":
                tags.append(mode)
            if not reply:
                known_bug = model in MODEL_NOTES
                tags.append("empty — known backend issue" if known_bug else "⚠ empty")
            tag_str = f"  [{', '.join(tags)}]" if tags else ""
            results.append((model, elapsed, reply))
            print(f"  {model:<40} {elapsed:.2f}s  →  {reply!r}{tag_str}")
        except Exception as e:
            print(f"  {model:<40} ERROR: {e}")
    if results:
        non_empty = [r for r in results if r[2]]
        if non_empty:
            fastest = min(non_empty, key=lambda x: x[1])
            print(f"\n  Fastest: {fastest[0]} ({fastest[1]:.2f}s)")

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
    print(f"Script version: {SCRIPT_VERSION}")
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
