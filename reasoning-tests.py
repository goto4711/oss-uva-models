"""
UvA LLM Proxy — Reasoning & Content Demo
=========================================
Demonstrates how to extract both `content` and `reasoning_content` from
models that support chain-of-thought / extended thinking.

Not all models expose a separate reasoning field — this script handles
both cases and is designed to be readable for a team experiment.

Usage:
    Set your API key in .env:
        UVA_LLM_API_KEY=sk-...
    Then run:
        python reasoning_demo.py
"""

import os
import json
import time
import requests
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_URL = "https://llmproxy.uva.nl"
API_KEY  = os.getenv("UVA_LLM_API_KEY", "YOUR_API_KEY_HERE")

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
}

# Models to demo — add or remove as needed
MODELS = [
    "Qwen-2.5-VL",
    "mistral-small-3.2",
    "gpt-oss-120b",
]

# Models known to have broken streaming — always use non-streaming for these
FORCE_NON_STREAMING = {"gpt-oss-120b"}

# A prompt that encourages visible reasoning
DEMO_PROMPT = (
    "A bat and a ball together cost $1.10. "
    "The bat costs $1.00 more than the ball. "
    "How much does the ball cost? Show your reasoning."
)

# ── Response class ────────────────────────────────────────────────────────────
class ModelResponse:
    """
    Holds the parsed result of a single model call.

    Two types of reasoning are possible:
      - reasoning_content : a dedicated field returned by reasoning models
                            (e.g. DeepSeek-R1 style). Separate from the answer.
      - inline reasoning  : the model writes its reasoning inside `content`
                            as prose. No separate field — common for instruction-
                            tuned models like Qwen and Mistral.
    """
    def __init__(self, model: str, content: str, reasoning: str,
                 elapsed: float, usage: dict, raw: dict):
        self.model     = model
        self.content   = content    # final answer (or full response if no split)
        self.reasoning = reasoning  # dedicated reasoning_content field, if present
        self.elapsed   = elapsed
        self.usage     = usage
        self.raw       = raw

    @property
    def has_dedicated_reasoning(self) -> bool:
        """True if the model returned a separate reasoning_content field."""
        return bool(self.reasoning)

    def display(self):
        bar = "─" * 60
        print(f"\n{bar}")
        print(f"  Model   : {self.model}")
        print(f"  Latency : {self.elapsed:.2f}s")
        u = self.usage
        print(f"  Tokens  : prompt={u.get('prompt_tokens','?')}  "
              f"completion={u.get('completion_tokens','?')}  "
              f"total={u.get('total_tokens','?')}")
        print(bar)

        if self.has_dedicated_reasoning:
            # Model returned a separate reasoning_content field
            print("\n  ── Reasoning (dedicated field) ────────────────────")
            for line in self.reasoning.splitlines():
                print(f"  {line}")
            print("\n  ── Answer ─────────────────────────────────────────")
            for line in self.content.splitlines():
                print(f"  {line}")
        elif self.content:
            # Model embedded reasoning inside content as prose
            print("\n  ── Response (reasoning embedded in content) ───────")
            for line in self.content.splitlines():
                print(f"  {line}")
        else:
            print("\n  ── (empty response) ───────────────────────────────")
            print(f"  Raw message: "
                  f"{json.dumps(self.raw['choices'][0]['message'], indent=4)}")
        print()

# ── API calls ─────────────────────────────────────────────────────────────────
def call_non_streaming(model: str, prompt: str, max_tokens: int = 1024) -> ModelResponse:
    """
    Non-streaming call.

    Extracts from message object:
      - message.content           → the answer
      - message.reasoning_content → dedicated reasoning (reasoning models only)
    """
    t0 = time.perf_counter()
    r = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=HEADERS,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    r.raise_for_status()
    elapsed = time.perf_counter() - t0
    data = r.json()

    msg       = data["choices"][0]["message"]
    content   = (msg.get("content")           or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()

    return ModelResponse(
        model=model,
        content=content,
        reasoning=reasoning,
        elapsed=elapsed,
        usage=data.get("usage", {}),
        raw=data,
    )


def call_streaming(model: str, prompt: str, max_tokens: int = 1024) -> ModelResponse:
    """
    Streaming call.

    Assembles from delta chunks:
      - delta.content           → answer tokens
      - delta.reasoning_content → reasoning tokens (reasoning models only)

    Also requests stream_options.include_usage=True so that token counts
    are returned in the final chunk — otherwise usage is not available
    in streaming mode.
    """
    t0 = time.perf_counter()
    r = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=HEADERS,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},  # request token counts
        },
        stream=True,
        timeout=120,
    )
    r.raise_for_status()

    content_parts   = []
    reasoning_parts = []
    usage           = {}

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
                    # Usage arrives in a final chunk with no choices
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("choices"):
                        delta = chunk["choices"][0]["delta"]
                        content_parts.append(  delta.get("content")           or "")
                        reasoning_parts.append(delta.get("reasoning_content") or "")
                except (json.JSONDecodeError, KeyError):
                    pass

    elapsed   = time.perf_counter() - t0
    content   = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()

    raw = {
        "choices": [{"message": {
            "content": content,
            "reasoning_content": reasoning,
            "role": "assistant",
        }}],
        "usage": usage,
    }

    return ModelResponse(
        model=model,
        content=content,
        reasoning=reasoning,
        elapsed=elapsed,
        usage=usage,
        raw=raw,
    )


# ── Demo runner ───────────────────────────────────────────────────────────────
def run_demo(models: list[str], prompt: str):
    print("=" * 60)
    print("  UvA LLM Proxy — Reasoning & Content Demo")
    print("=" * 60)
    print(f"\n  Prompt:\n  {prompt}\n")

    results = []
    for model in models:
        print(f"  Querying {model}...", end="", flush=True)
        try:
            if model in FORCE_NON_STREAMING:
                resp = call_non_streaming(model, prompt)
            else:
                resp = call_streaming(model, prompt)
            results.append(resp)
            tag = " [dedicated reasoning field]" if resp.has_dedicated_reasoning else \
                  " [reasoning embedded in content]" if resp.content else " [empty]"
            print(f" done ({resp.elapsed:.2f}s){tag}")
        except Exception as e:
            print(f" ERROR: {e}")

    print("\n" + "=" * 60)
    print("  Results")
    print("=" * 60)

    for resp in results:
        resp.display()

    # Summary table
    print("=" * 60)
    print("  Summary")
    print("=" * 60)
    print(f"  {'Model':<25} {'Latency':>8}  {'Reasoning type':<26}  {'Tokens':>6}")
    print(f"  {'─'*25} {'─'*8}  {'─'*26}  {'─'*6}")
    for resp in results:
        total = resp.usage.get("total_tokens", "?")
        if resp.has_dedicated_reasoning:
            r_type = f"dedicated ({len(resp.reasoning)} chars)"
        elif resp.content:
            r_type = "inline (in content)"
        else:
            r_type = "none / empty"
        print(f"  {resp.model:<25} {resp.elapsed:>7.2f}s  {r_type:<26}  {str(total):>6}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_demo(MODELS, DEMO_PROMPT)
