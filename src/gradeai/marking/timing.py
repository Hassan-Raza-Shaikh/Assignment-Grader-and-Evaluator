"""Summarise a timing log of model calls: where does marking time go? (DECISIONS D16)

`llm.ask` appends one JSON line per model call when GRADEAI_TIMING_LOG is set. Each line has the stage
(transcribe, transcribe_half, grade, grade_retry, moderate, ...), the number of images, and Ollama's own
split of the time: reading the prompt and images (`prompt_s`), writing the reply (`reply_s`) and loading the
model (`load_s`). Knowing which of these dominates tells us which speed-up is worth trying: fewer calls,
smaller images, or shorter replies.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

FIELDS = ("wall_s", "prompt_s", "reply_s", "load_s", "prompt_tokens", "reply_tokens")


def load(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarise(records: list[dict]) -> dict:
    """Per-stage totals and means, plus each stage's share of all model time."""
    by_stage: dict[str, dict] = defaultdict(lambda: {"calls": 0, **{f: 0.0 for f in FIELDS}})
    for r in records:
        s = by_stage[r.get("stage", "?")]
        s["calls"] += 1
        for f in FIELDS:
            s[f] += float(r.get(f, 0) or 0)
    total_wall = sum(s["wall_s"] for s in by_stage.values()) or 1.0
    out = {}
    for name, s in sorted(by_stage.items(), key=lambda kv: -kv[1]["wall_s"]):
        n = s["calls"]
        out[name] = {
            "calls": n,
            "total_s": round(s["wall_s"], 1),
            "share": round(s["wall_s"] / total_wall, 3),
            "mean_s": round(s["wall_s"] / n, 1),
            "mean_prompt_s": round(s["prompt_s"] / n, 1),
            "mean_reply_s": round(s["reply_s"] / n, 1),
            "mean_load_s": round(s["load_s"] / n, 2),
            "mean_prompt_tokens": round(s["prompt_tokens"] / n),
            "mean_reply_tokens": round(s["reply_tokens"] / n),
            "reply_tokens_per_s": round(s["reply_tokens"] / s["reply_s"], 1) if s["reply_s"] else None,
        }
    return {"calls": len(records), "model_s": round(total_wall, 1), "stages": out}


def table(summary: dict) -> str:
    """Markdown table of `summarise` output."""
    rows = ["| Stage | Calls | Total (s) | Share | Mean (s) | Reading prompt (s) | Writing reply (s) "
            "| Prompt tokens | Reply tokens | Reply tok/s |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summary["stages"].items():
        rows.append(f"| {name} | {s['calls']} | {s['total_s']} | {s['share']:.0%} | {s['mean_s']} "
                    f"| {s['mean_prompt_s']} | {s['mean_reply_s']} | {s['mean_prompt_tokens']} "
                    f"| {s['mean_reply_tokens']} | {s['reply_tokens_per_s']} |")
    rows.append(f"| **all** | {summary['calls']} | {summary['model_s']} | 100% | | | | | | |")
    return "\n".join(rows)
