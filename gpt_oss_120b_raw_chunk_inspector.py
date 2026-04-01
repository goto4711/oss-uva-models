"""
Quick standalone script to inspect exactly what gpt-oss-120b returns,
chunk by chunk, with no filtering.

Run with:
    python inspect_gpt_oss.py
"""

import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://llmproxy.uva.nl"
API_KEY  = os.getenv("UVA_LLM_API_KEY", "YOUR_API_KEY_HERE")
MODEL    = "gpt-oss-120b"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
}

print(f"Inspecting model: {MODEL}\n")

# ── 1. Non-streaming: dump the full message object ────────────────────────────
print("=== Non-streaming: full message ===")
r = requests.post(
    f"{BASE_URL}/v1/chat/completions",
    headers=HEADERS,
    json={
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 50,
    },
    timeout=60,
)
data = r.json()
print(f"HTTP status : {r.status_code}")
print(f"Full message object:")
print(json.dumps(data["choices"][0]["message"], indent=2))
print(f"\nFull usage:")
print(json.dumps(data.get("usage", {}), indent=2))
print(f"\nExtra fields (surf etc.):")
for k, v in data.items():
    if k not in ("id", "created", "model", "object", "choices", "usage"):
        print(f"  {k}: {v}")

# ── 2. Streaming: dump every raw chunk ───────────────────────────────────────
print("\n=== Streaming: every raw delta ===")
r = requests.post(
    f"{BASE_URL}/v1/chat/completions",
    headers=HEADERS,
    json={
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 50,
        "stream": True,
    },
    stream=True,
    timeout=60,
)
print(f"HTTP status : {r.status_code}\n")
for i, line in enumerate(r.iter_lines()):
    if not line:
        continue
    if line == b"data: [DONE]":
        print(f"[{i:03d}] DONE")
        continue
    raw = line.decode().removeprefix("data: ")
    try:
        chunk = json.loads(raw)
        delta = chunk["choices"][0]["delta"]
        finish = chunk["choices"][0].get("finish_reason")
        # Print ALL keys in delta, not just content
        print(f"[{i:03d}] finish={finish!r:6}  delta keys={list(delta.keys())}  delta={delta}")
    except json.JSONDecodeError:
        print(f"[{i:03d}] (raw, not JSON) {line.decode()}")
