"""
UvA LLM Proxy — GPU & Environmental Impact Benchmark
=====================================================
Measures GPU energy consumption and environmental impact across models
and output lengths.

Metrics collected per run:
  - wall_s       : total wall-clock time (s)
  - compute_s    : actual GPU compute time from SURF metadata (s)
  - gpu_w        : GPU power draw from SURF metadata (W)
  - joules       : gpu_w × compute_s  (energy per request)
  - tokens       : total tokens (prompt + completion)
  - j_per_token  : joules / tokens  (efficiency)
  - overhead_pct : (wall_s - compute_s) / wall_s × 100  (non-GPU fraction)

Outputs:
  - results.csv      : one row per run, all metrics
  - benchmark.log    : human-readable log of every run + summary table

Usage:
    Set your API key in .env:
        UVA_LLM_API_KEY=sk-...
    Then run:
        python gpu_benchmark.py
"""

import os
import csv
import json
import time
import logging
import requests
import statistics
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_URL = "https://llmproxy.uva.nl"
API_KEY  = os.getenv("UVA_LLM_API_KEY", "YOUR_API_KEY_HERE")

# Output files
TIMESTAMP   = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH    = Path(f"results_{TIMESTAMP}.csv")
LOG_PATH    = Path(f"benchmark_{TIMESTAMP}.log")

# Models to benchmark (non-streaming only — needed to get SURF metadata reliably)
# gpt-oss-120b is already forced non-streaming; we use non-streaming for all here
# so that the `surf` field is consistently present in the response body.
MODELS = [
    "Qwen-2.5-VL",
    "mistral-small-3.2",
    "gpt-oss-120b",
]

# Prompts at three output-length levels: short / medium / long
# Each entry: (label, prompt, max_tokens)
PROMPTS = [
    (
        "short",
        "What is the capital of the Netherlands? Answer in one sentence.",
        50,
    ),
    (
        "medium",
        "Explain how a transformer neural network works. Be concise but complete.",
        300,
    ),
    (
        "long",
        (
            "Write a detailed essay on the environmental impact of large language "
            "models, covering training costs, inference costs, and mitigation strategies."
        ),
        800,
    ),
]

# Number of repeated runs per (model, prompt) combination
N_RUNS = 3

# Seconds to wait between runs to avoid rate-limit bursts
INTER_RUN_DELAY = 1.0

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
}

# ── Logging setup ─────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("gpu_benchmark")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    # File handler — full detail
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    # Console handler — info and above
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

# ── CSV setup ─────────────────────────────────────────────────────────────────
CSV_FIELDS = [
    "timestamp", "model", "prompt_label", "run",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "wall_s", "compute_s", "gpu_w", "joules", "j_per_token",
    "overhead_pct", "finish_reason", "surf_present",
]

def init_csv():
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

def append_csv(row: dict):
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

# ── Single run ────────────────────────────────────────────────────────────────
def run_once(model: str, prompt: str, max_tokens: int, logger: logging.Logger) -> dict:
    """
    Execute one non-streaming chat completion and return a metrics dict.
    Non-streaming is used throughout so that the `surf` metadata field
    is reliably present in the response body.
    """
    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            headers=HEADERS,
            json={
                "model":      model,
                "messages":   [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
            },
            timeout=120,
        )
        wall_s = time.perf_counter() - t0
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        wall_s = time.perf_counter() - t0
        logger.error(f"Request failed after {wall_s:.2f}s: {e}")
        return {"error": str(e), "wall_s": wall_s}

    # ── Usage ──────────────────────────────────────────────────────────────
    usage          = data.get("usage", {})
    prompt_tokens  = usage.get("prompt_tokens",     0)
    comp_tokens    = usage.get("completion_tokens", 0)
    total_tokens   = usage.get("total_tokens",      0)
    finish_reason  = (data.get("choices") or [{}])[0].get("finish_reason", "?")

    # ── SURF metadata ──────────────────────────────────────────────────────
    surf        = data.get("surf") or {}
    gpu_w       = surf.get("gpu_power",      None)
    compute_s   = surf.get("compute_time_s", None)
    surf_present = bool(surf)

    # ── Derived metrics ────────────────────────────────────────────────────
    joules      = (gpu_w * compute_s) if (gpu_w and compute_s) else None
    j_per_token = (joules / total_tokens) if (joules and total_tokens) else None
    overhead_pct = (
        round((wall_s - compute_s) / wall_s * 100, 1)
        if compute_s else None
    )

    logger.debug(
        f"  wall={wall_s:.3f}s  compute={compute_s}s  "
        f"gpu={gpu_w}W  J={joules}  tokens={total_tokens}  "
        f"finish={finish_reason}  surf={surf_present}"
    )

    return {
        "wall_s":        round(wall_s, 3),
        "compute_s":     round(compute_s, 4) if compute_s else None,
        "gpu_w":         round(gpu_w, 2)     if gpu_w     else None,
        "joules":        round(joules, 4)    if joules    else None,
        "j_per_token":   round(j_per_token, 6) if j_per_token else None,
        "overhead_pct":  overhead_pct,
        "prompt_tokens": prompt_tokens,
        "comp_tokens":   comp_tokens,
        "total_tokens":  total_tokens,
        "finish_reason": finish_reason,
        "surf_present":  surf_present,
        "raw":           data,
    }

# ── Aggregation ───────────────────────────────────────────────────────────────
def summarise(runs: list[dict]) -> dict:
    """Compute mean ± stdev for key metrics across repeated runs."""
    def stats(key):
        vals = [r[key] for r in runs if r.get(key) is not None]
        if not vals:
            return None, None
        mean = round(statistics.mean(vals), 4)
        std  = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        return mean, std

    return {
        "wall_s":       stats("wall_s"),
        "compute_s":    stats("compute_s"),
        "gpu_w":        stats("gpu_w"),
        "joules":       stats("joules"),
        "j_per_token":  stats("j_per_token"),
        "total_tokens": stats("total_tokens"),
        "overhead_pct": stats("overhead_pct"),
    }

# ── Summary table ─────────────────────────────────────────────────────────────
def print_summary_table(all_results: list[dict], logger: logging.Logger):
    """Write a formatted summary table to both console and log."""
    header = (
        f"\n{'='*100}\n"
        f"  SUMMARY TABLE  (mean ± stdev over {N_RUNS} runs)\n"
        f"{'='*100}\n"
        f"  {'Model':<22} {'Prompt':<8} {'Tokens':>7}  "
        f"{'Wall(s)':>8}  {'Compute(s)':>10}  {'GPU(W)':>7}  "
        f"{'Joules':>8}  {'J/token':>9}  {'Overhead%':>10}  {'SURF':>5}\n"
        f"  {'-'*22} {'-'*8} {'-'*7}  {'-'*8}  {'-'*10}  {'-'*7}  "
        f"{'-'*8}  {'-'*9}  {'-'*10}  {'-'*5}"
    )
    logger.info(header)

    for entry in all_results:
        s = entry["summary"]

        def fmt(val_std, decimals=3):
            v, sd = val_std
            if v is None:
                return f"{'N/A':>10}"
            return f"{v:.{decimals}f}±{sd:.{decimals}f}"

        surf_flag = "✓" if entry["surf_present"] else "✗"
        row = (
            f"  {entry['model']:<22} {entry['label']:<8} "
            f"{fmt(s['total_tokens'], 0):>10}  "
            f"{fmt(s['wall_s']):>12}  "
            f"{fmt(s['compute_s'], 4):>14}  "
            f"{fmt(s['gpu_w'], 1):>10}  "
            f"{fmt(s['joules'], 4):>12}  "
            f"{fmt(s['j_per_token'], 6):>13}  "
            f"{fmt(s['overhead_pct'], 1):>13}  "
            f"{surf_flag:>5}"
        )
        logger.info(row)

    logger.info("=" * 100)

    # Environmental footnote
    logger.info(
        "\n  Energy reference:\n"
        "  • 1 Joule = 2.78×10⁻⁷ kWh\n"
        "  • Dutch grid carbon intensity ≈ 270 gCO₂/kWh  (2024, CBS)\n"
        "  • gCO₂ per request = joules × 2.78e-7 × 270\n"
        "  • N/A in GPU column = model did not return SURF metadata\n"
    )

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    logger = setup_logging()
    init_csv()

    logger.info("=" * 70)
    logger.info("  UvA LLM Proxy — GPU & Environmental Impact Benchmark")
    logger.info("=" * 70)
    logger.info(f"  Models   : {MODELS}")
    logger.info(f"  Prompts  : {[p[0] for p in PROMPTS]}")
    logger.info(f"  Runs     : {N_RUNS} per condition")
    logger.info(f"  CSV      : {CSV_PATH}")
    logger.info(f"  Log      : {LOG_PATH}")
    logger.info(f"  Started  : {datetime.now(timezone.utc).isoformat()}")
    logger.info("=" * 70)

    all_results = []
    total_conditions = len(MODELS) * len(PROMPTS)
    condition = 0

    for model in MODELS:
        for label, prompt, max_tokens in PROMPTS:
            condition += 1
            logger.info(
                f"\n[{condition}/{total_conditions}]  "
                f"model={model}  prompt={label}  max_tokens={max_tokens}"
            )
            logger.info(f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")

            runs = []
            surf_seen = False

            for run_i in range(1, N_RUNS + 1):
                logger.info(f"  Run {run_i}/{N_RUNS} ...")
                result = run_once(model, prompt, max_tokens, logger)

                if "error" in result:
                    logger.warning(f"  Run {run_i} failed: {result['error']}")
                else:
                    runs.append(result)
                    if result["surf_present"]:
                        surf_seen = True
                    logger.info(
                        f"  Run {run_i} done — "
                        f"wall={result['wall_s']:.2f}s  "
                        f"compute={result.get('compute_s')}s  "
                        f"gpu={result.get('gpu_w')}W  "
                        f"J={result.get('joules')}  "
                        f"tokens={result.get('total_tokens')}  "
                        f"surf={'yes' if result['surf_present'] else 'NO'}"
                    )
                    # Write to CSV immediately (don't lose data on crash)
                    append_csv({
                        "timestamp":         datetime.now(timezone.utc).isoformat(),
                        "model":             model,
                        "prompt_label":      label,
                        "run":               run_i,
                        "prompt_tokens":     result["prompt_tokens"],
                        "completion_tokens": result["comp_tokens"],
                        "total_tokens":      result["total_tokens"],
                        "wall_s":            result["wall_s"],
                        "compute_s":         result.get("compute_s"),
                        "gpu_w":             result.get("gpu_w"),
                        "joules":            result.get("joules"),
                        "j_per_token":       result.get("j_per_token"),
                        "overhead_pct":      result.get("overhead_pct"),
                        "finish_reason":     result.get("finish_reason"),
                        "surf_present":      result["surf_present"],
                    })

                if run_i < N_RUNS:
                    time.sleep(INTER_RUN_DELAY)

            if runs:
                summary = summarise(runs)
                all_results.append({
                    "model":       model,
                    "label":       label,
                    "summary":     summary,
                    "surf_present": surf_seen,
                })
                logger.info(
                    f"  → mean: wall={summary['wall_s'][0]}s  "
                    f"compute={summary['compute_s'][0]}s  "
                    f"gpu={summary['gpu_w'][0]}W  "
                    f"J={summary['joules'][0]}  "
                    f"J/tok={summary['j_per_token'][0]}"
                )
            else:
                logger.warning(f"  All runs failed for {model} / {label}")

    print_summary_table(all_results, logger)
    logger.info(f"\n  CSV saved : {CSV_PATH.resolve()}")
    logger.info(f"  Log saved : {LOG_PATH.resolve()}")
    logger.info("✓ Done.")

if __name__ == "__main__":
    main()
