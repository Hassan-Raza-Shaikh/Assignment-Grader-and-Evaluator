"""Replay the marking app's model calls with made-up content to measure another machine's speed (D16).

Why: we want to know how long marking would take on a GPU without sending student work anywhere. Model speed
depends on how many tokens a call reads and writes and on the image sizes, not on what the page says. The
timing log (GRADEAI_TIMING_LOG, see gradeai.marking.llm) holds only those counts. This script rebuilds each
call from them: a generated lined page of the same pixel size, filler text up to the same prompt token count,
and a reply forced to the same length. It reads Ollama's own timings, so network and Python overhead are left
out on both machines.

Projection: for each stage (page reading, marking, ...) the ratio of replay time to the time the Mac really
took on the same calls; the full run's stage totals are scaled by it. Run it on the Mac too: there the ratio
should come out near 1, which checks the method.

Standalone on purpose (needs only `requests` and `Pillow`), so it runs on Colab or Kaggle without installing
the project.

    python scripts/replay_benchmark.py --calls experiments/results/speed_D16/baseline/calls.jsonl \
        --model qwen3-vl:8b-instruct --out replay_gpu.json [--per-stage 10] [--url http://localhost:11434]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import platform
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image, ImageDraw

WORDS = ("alpha beta gamma delta matrix vector gradient layer weight bias loss train test value input output "
         "kernel stride pool softmax entropy batch epoch neuron signal").split()
REPLY_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


def fake_page(w: int, h: int, seed: int) -> str:
    """A lined page with random pen strokes, as base64 PNG. Only its size matters to the model's speed."""
    rnd = random.Random(seed)
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    for y in range(60, h, 45):
        d.line([(0, y), (w, y)], fill=(200, 210, 230), width=1)
        x = 40
        while x < w - 80 and rnd.random() < 0.97:
            seg = rnd.randint(20, 90)
            d.line([(x, y - rnd.randint(5, 25)), (x + seg, y - rnd.randint(5, 25))], fill=(30, 30, 60), width=2)
            x += seg + rnd.randint(5, 30)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def filler(n_words: int, seed: int) -> str:
    rnd = random.Random(seed)
    return " ".join(rnd.choice(WORDS) for _ in range(max(n_words, 0)))


class Replayer:
    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model
        self.words_per_token = 1.0
        self.base_tokens = 0
        self.image_tokens: dict[tuple[int, int], int] = {}

    def chat(self, text: str, images: list[str], num_predict: int, num_ctx: int) -> dict:
        msg = {"role": "user", "content": text}
        if images:
            msg["images"] = images
        payload = {"model": self.model, "messages": [msg], "stream": False, "format": REPLY_SCHEMA, "think": False,
                   "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": num_ctx}}
        r = requests.post(f"{self.url}/api/chat", json=payload, timeout=1800)
        if r.status_code == 400 and "think" in r.text:
            payload.pop("think")
            r = requests.post(f"{self.url}/api/chat", json=payload, timeout=1800)
        r.raise_for_status()
        return r.json()

    def calibrate(self) -> None:
        """How many prompt tokens a filler word and each image size cost on this model."""
        self.chat("warm up", [], 1, 4096)  # loads the model; not timed
        a = self.chat(filler(200, 1), [], 1, 8192)["prompt_eval_count"]
        b = self.chat(filler(1200, 2), [], 1, 8192)["prompt_eval_count"]
        self.words_per_token = 1000 / max(b - a, 1)
        self.base_tokens = a - round(200 / self.words_per_token)

    def tokens_for_image(self, w: int, h: int) -> int:
        if (w, h) not in self.image_tokens:
            with_img = self.chat(filler(50, 3), [fake_page(w, h, 0)], 1, 16384)["prompt_eval_count"]
            without = self.chat(filler(50, 3), [], 1, 16384)["prompt_eval_count"]
            self.image_tokens[(w, h)] = with_img - without
        return self.image_tokens[(w, h)]

    def replay(self, call: dict, seed: int) -> dict:
        sizes = [tuple(s) for s in call.get("image_px") or []] or [(1271, 1800)] * call.get("images", 0)
        images = [fake_page(w, h, seed + i) for i, (w, h) in enumerate(sizes)]
        img_tok = sum(self.tokens_for_image(w, h) for w, h in sizes)
        text_tok = call["prompt_tokens"] - img_tok - self.base_tokens
        prompt = (filler(round(text_tok * self.words_per_token), seed)
                  + "\nIn the text field, count upwards from 1 in words, separated by spaces, and never stop.")
        target = max(int(call["reply_tokens"]), 1)
        res = self.chat(prompt, images, target, int(call.get("num_ctx") or 16384))
        prompt_s = res.get("prompt_eval_duration", 0) / 1e9
        reply_s = res.get("eval_duration", 0) / 1e9
        got = max(res.get("eval_count", 0), 1)
        reply_scaled = reply_s / got * target  # a reply that stopped early is scaled to the real length
        return {"stage": call["stage"], "prompt_tokens_target": call["prompt_tokens"],
                "prompt_tokens": res.get("prompt_eval_count", 0), "prompt_s": round(prompt_s, 3),
                "reply_tokens_target": target, "reply_tokens": got, "reply_s_scaled": round(reply_scaled, 3),
                "replay_s": round(prompt_s + reply_scaled, 3),
                "original_s": round(call.get("prompt_s", 0) + call.get("reply_s", 0), 3)}


def pick(calls: list[dict], per_stage: int) -> list[dict]:
    """Up to `per_stage` calls of each stage, spread evenly through the run (deterministic)."""
    by: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        by[c["stage"]].append(c)
    out = []
    for stage_calls in by.values():
        if per_stage <= 0 or len(stage_calls) <= per_stage:
            out += stage_calls
        else:
            step = len(stage_calls) / per_stage
            out += [stage_calls[int(i * step)] for i in range(per_stage)]
    return out


def hardware() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or platform.processor()
    except (OSError, subprocess.SubprocessError):
        return platform.platform()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", required=True, help="Timing log (calls.jsonl) from a real run")
    ap.add_argument("--model", default="qwen3-vl:8b-instruct")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--per-stage", type=int, default=10, help="Calls replayed per stage; 0 = all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--against", help="A replay of the same log on the original machine (its --out file). "
                                      "Then each stage's ratio is replay here / replay there, which cancels any "
                                      "difference between replayed and real calls.")
    a = ap.parse_args()

    calls = [json.loads(line) for line in Path(a.calls).read_text().splitlines() if line.strip()]
    calls = [c for c in calls if c.get("prompt_tokens")]  # server errors carry no counts
    rp = Replayer(a.url, a.model)
    t0 = time.time()
    rp.calibrate()
    rows = []
    sample = pick(calls, a.per_stage)
    for i, c in enumerate(sample):
        rows.append(rp.replay(c, seed=1000 + i))
        print(f"{i + 1}/{len(sample)} {rows[-1]['stage']}: {rows[-1]['replay_s']:.1f}s "
              f"(original {rows[-1]['original_s']:.1f}s)", flush=True)

    base_rows = json.loads(Path(a.against).read_text())["rows"] if a.against else None
    if base_rows is not None and len(base_rows) != len(rows):
        raise SystemExit("--against replayed a different sample; use the same --calls and --per-stage")
    stages: dict[str, dict] = {}
    for stage in {c["stage"] for c in calls}:
        idx = [i for i, r in enumerate(rows) if r["stage"] == stage]
        mine = [rows[i] for i in idx]
        orig_total = sum(c.get("prompt_s", 0) + c.get("reply_s", 0) for c in calls if c["stage"] == stage)
        there = sum(base_rows[i]["replay_s"] for i in idx) if base_rows else sum(r["original_s"] for r in mine)
        ratio = sum(r["replay_s"] for r in mine) / there if mine and there else None
        stages[stage] = {"calls": sum(1 for c in calls if c["stage"] == stage), "replayed": len(mine),
                         "original_model_s": round(orig_total, 1),
                         "speed_ratio": round(ratio, 3) if ratio else None,
                         "projected_model_s": round(orig_total * ratio, 1) if ratio else None,
                         "prompt_tokens_per_s": round(sum(r["prompt_tokens"] for r in mine)
                                                      / max(sum(r["prompt_s"] for r in mine), 1e-9), 1) if mine else None,
                         "reply_tokens_per_s": round(sum(r["reply_tokens_target"] for r in mine)
                                                     / max(sum(r["reply_s_scaled"] for r in mine), 1e-9), 1) if mine else None}
    orig = sum(s["original_model_s"] for s in stages.values())
    proj = sum(s["projected_model_s"] or s["original_model_s"] for s in stages.values())
    out = {"hardware": hardware(), "model": a.model, "against": a.against, "calls_in_log": len(calls), "replayed": len(rows),
           "calibration": {"words_per_token": round(rp.words_per_token, 3), "base_tokens": rp.base_tokens,
                           "image_tokens": {f"{w}x{h}": t for (w, h), t in rp.image_tokens.items()}},
           "original_model_s": round(orig, 1), "projected_model_s": round(proj, 1),
           "speedup": round(orig / proj, 2) if proj else None, "stages": stages,
           "benchmark_wall_s": round(time.time() - t0, 1), "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\n{out['hardware']}: model time {orig / 60:.1f} min on the original machine -> "
          f"{proj / 60:.1f} min here (x{out['speedup']})")


if __name__ == "__main__":
    main()
