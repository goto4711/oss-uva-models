"""
UvA LLM Proxy — Image Generation & Understanding Demo
======================================================
Tests two image-related capabilities of the proxy:

  1. IMAGE GENERATION  (default-image)
     POST /v1/images/generations
     Generates an image from a text prompt and saves it locally.

  2. IMAGE UNDERSTANDING  (Qwen-2.5-VL)
     POST /v1/chat/completions  with a multimodal message
     Sends an image as a base64 data URI and asks the model to
     describe or reason about it.

  The two tests are linked: the image generated in step 1 is fed
  directly into step 2, so we can see how well the VL model understands
  what was generated.

  NOTE: The SURF backend cannot reach external URLs directly.
  All images must be sent as base64 data URIs. When fetching external
  images, a browser-like User-Agent header is required for some hosts.

Usage:
    Set your API key in .env:
        UVA_LLM_API_KEY=sk-...
    Then run:
        python image_demo.py
"""

import os
import json
import time
import base64
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_URL    = "https://llmproxy.uva.nl"
API_KEY     = os.getenv("UVA_LLM_API_KEY", "YOUR_API_KEY_HERE")

IMAGE_MODEL = "default-image"
VL_MODEL    = "Qwen-2.5-VL"

# Image generation prompt
GEN_PROMPT  = (
    "A red double-decker bus driving through a rainy Amsterdam street at dusk, "
    "photorealistic"
)

# Questions to ask the VL model about the generated image
# Each entry: (question_text, max_tokens)
VL_QUESTIONS = [
    ("Describe this image in detail.",                                              1024),
    ("What is the main subject of this image?",                                      256),
    ("What time of day does this image depict, and what visual cues support that?",  512),
]

# Where to save the generated image
OUTPUT_PATH = Path("generated_image.png")

# Sanity-check image — a freely accessible JPEG from picsum.photos (no auth needed)
SANITY_IMAGE_URL     = "https://picsum.photos/id/10/400/300"
SANITY_QUESTION      = "What do you see in this image? Describe the objects and colours."
SANITY_MAX_TOKENS    = 512   # Qwen is verbose; 256 is too low for a full description

# Browser-like User-Agent — required by some image hosts (e.g. Wikimedia)
FETCH_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; UvA-LLM-Demo/1.0; "
        "+https://www.uva.nl)"
    )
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

def fetch_as_base64(url: str) -> str:
    """
    Download an image from a URL and return it as a base64 data URI.

    - Sends a browser-like User-Agent to avoid 403s from hosts like Wikimedia.
    - Use this instead of passing URLs directly to the model — the SURF
      backend cannot reach external hosts.
    """
    print(f"  Downloading : {url}")
    r = requests.get(url, headers=FETCH_HEADERS, timeout=30, allow_redirects=True)
    r.raise_for_status()
    content_type = r.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
    if content_type in ("application/octet-stream", "binary/octet-stream"):
        content_type = "image/jpeg"
    b64 = base64.b64encode(r.content).decode("utf-8")
    print(f"  Downloaded  : {len(r.content):,} bytes  ({content_type})")
    return f"data:{content_type};base64,{b64}"

def file_as_base64(path: Path) -> str:
    """Read a local image file and return it as a base64 data URI."""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    suffix = path.suffix.lstrip(".").lower()
    mime   = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64,{data}"

def stream_collect(model: str, messages: list, max_tokens: int = 512):
    """Stream a chat completion; return (text, elapsed, usage, finish_reason)."""
    t0 = time.perf_counter()
    r = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        headers=HEADERS,
        json={
            "model":          model,
            "messages":       messages,
            "max_tokens":     max_tokens,
            "stream":         True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=120,
    )
    r.raise_for_status()
    parts  = []
    usage  = {}
    finish = None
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
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("choices"):
                        choice = chunk["choices"][0]
                        parts.append(choice["delta"].get("content") or "")
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                except (json.JSONDecodeError, KeyError):
                    pass
    return "".join(parts).strip(), time.perf_counter() - t0, usage, finish

def ask_about_image(image_b64: str, question: str, max_tokens: int) -> None:
    """Send one image (as base64 data URI) + question to the VL model."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_b64}},
                {"type": "text",      "text": question},
            ],
        }
    ]
    try:
        reply, elapsed, usage, finish = stream_collect(VL_MODEL, messages, max_tokens)
        tokens = usage.get("total_tokens", "?")
        trunc  = "  ⚠ truncated (increase max_tokens)" if finish == "length" else ""
        print(f"  Latency : {elapsed:.2f}s  |  tokens: {tokens}  |  finish: {finish}{trunc}")
        print(f"  Answer  :")
        if reply:
            for line in reply.splitlines():
                print(f"    {line}")
        else:
            print("    (empty — model returned no content)")
    except Exception as e:
        print(f"  ERROR: {e}")

# ── 1. Image Generation ───────────────────────────────────────────────────────
def test_image_generation(prompt: str) -> dict:
    """Call /v1/images/generations and save the result locally."""
    section(f"1. Image Generation  [{IMAGE_MODEL}]")
    print(f"  Prompt : {prompt}")
    print(f"  Calling {BASE_URL}/v1/images/generations ...")

    t0 = time.perf_counter()
    r  = requests.post(
        f"{BASE_URL}/v1/images/generations",
        headers=HEADERS,
        json={
            "model":           IMAGE_MODEL,
            "prompt":          prompt,
            "n":               1,
            "size":            "1024x1024",
            "response_format": "b64_json",
        },
        timeout=120,
    )
    elapsed = time.perf_counter() - t0

    print(f"  HTTP status  : {r.status_code}")
    if not r.ok:
        print(f"  ERROR: {r.text}")
        return {}

    data = r.json()
    print(f"  Latency      : {elapsed:.2f}s")
    print(f"  Response keys: {list(data.keys())}")

    item    = data.get("data", [{}])[0]
    b64     = item.get("b64_json")
    url     = item.get("url")
    revised = item.get("revised_prompt")

    if revised:
        print(f"  Revised prompt: {revised}")

    saved_path = None
    if b64:
        OUTPUT_PATH.write_bytes(base64.b64decode(b64))
        saved_path = OUTPUT_PATH
        print(f"  Image saved  : {OUTPUT_PATH.resolve()}")
    elif url:
        print(f"  Image URL    : {url}")
        OUTPUT_PATH.write_bytes(requests.get(url, timeout=30).content)
        saved_path = OUTPUT_PATH
        print(f"  Image saved  : {OUTPUT_PATH.resolve()}")
    else:
        print("  ⚠ No image data in response — full response:")
        print(json.dumps(data, indent=2))

    return {"url": url, "b64_json": b64, "saved_path": saved_path,
            "elapsed": elapsed, "raw": data}

# ── 2. Image Understanding — generated image ──────────────────────────────────
def test_image_understanding(image_path: Path, questions: list[tuple[str, int]]):
    """Ask the VL model a series of questions about a local image file."""
    section(f"2. Image Understanding — generated image  [{VL_MODEL}]")
    print(f"  Source : local file ({image_path})")
    image_b64 = file_as_base64(image_path)

    for i, (question, max_tokens) in enumerate(questions, 1):
        print(f"\n  ── Question {i} (max_tokens={max_tokens}): {question}")
        ask_about_image(image_b64, question, max_tokens)

# ── 3. External image sanity check ───────────────────────────────────────────
def test_external_image(url: str, question: str, max_tokens: int = 512):
    """
    Download a public image and send it as base64 to the VL model.
    Direct URL passing is not supported — the SURF backend cannot
    reach external hosts.
    """
    section(f"3. External Image Sanity Check  [{VL_MODEL}]")
    print(f"  Question : {question}\n")
    try:
        image_b64 = fetch_as_base64(url)
        ask_about_image(image_b64, question, max_tokens)
    except requests.HTTPError as e:
        print(f"  ERROR fetching image ({e.response.status_code}): {e}")
        print(f"  Try replacing SANITY_IMAGE_URL with a different public image.")
    except Exception as e:
        print(f"  ERROR: {e}")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  UvA LLM Proxy — Image Generation & Understanding Demo")
    print("=" * 60)

    # Step 1: Generate
    gen_result = test_image_generation(GEN_PROMPT)

    # Step 2: Understand the generated image
    if gen_result.get("saved_path"):
        test_image_understanding(gen_result["saved_path"], VL_QUESTIONS)
    else:
        print("\n  ⚠ Skipping image understanding — no image was produced.")

    # Step 3: Sanity check — download external image, send as base64
    test_external_image(SANITY_IMAGE_URL, SANITY_QUESTION, SANITY_MAX_TOKENS)

    print("\n✓ Done.")
