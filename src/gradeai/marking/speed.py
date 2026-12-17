"""Speed experiment for the marking app (DECISIONS D16): time and accuracy of each speed option.

Each arm marks the same scripts from an empty reply cache (so every model call is really made), with one
setting changed from the baseline. Model calls are logged by `llm.ask` (GRADEAI_TIMING_LOG); accuracy is
scored against reference marks with `evaluate.evaluate_results_file`.

A laptop that sleeps during a run (lid closed) adds the sleep to the call times. The first D16 baseline was
spoiled this way: one page took 610 s instead of 30 s. So each arm waits for mains power before it starts,
and an arm is marked invalid if macOS logged a sleep while it ran.

Arms run as separate processes because the settings are read when the package is imported.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from gradeai.marking.evaluate import evaluate_results_file
from gradeai.marking.timing import load, summarise, table

PARALLEL_PORT = 11435  # a second, private Ollama server with parallel slots; the app's server is left alone


def on_mains() -> bool:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in out


def wait_for_mains(say=print, poll_s: int = 30) -> None:
    warned = False
    while not on_mains():
        if not warned:
            say("Waiting for the charger: plug the laptop in and keep the lid open.")
            warned = True
        time.sleep(poll_s)


def sleeps_between(start: datetime, end: datetime) -> list[str]:
    """macOS sleep events logged between start and end (lid closed, idle sleep, maintenance sleep)."""
    log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True).stdout
    found = []
    for line in log.splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) [+-]\d{4} Sleep\s", line)
        if m and start <= datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") <= end:
            found.append(line[:120])
    return found


def start_parallel_server(slots: int, log_path: Path, port: int = PARALLEL_PORT) -> subprocess.Popen:
    """A private `ollama serve` on `port` that serves `slots` requests at once. It uses the same
    downloaded models; only its owner (an experiment arm, or the app) talks to it, and the owner stops it."""
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_NUM_PARALLEL": str(slots),
           "OLLAMA_MAX_LOADED_MODELS": "2"}  # a separate reader model stays loaded
    proc = subprocess.Popen([shutil.which("ollama") or "ollama", "serve"], env=env,
                            stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    import requests
    for _ in range(60):
        try:
            requests.get(f"http://127.0.0.1:{port}/api/tags", timeout=2)
            return proc
        except requests.RequestException:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("The parallel Ollama server did not start")


def run_arm(name: str, env: dict[str, str], folder: Path, rubric: Path, reference: Path, work: Path,
            results: Path, model: str, reuse_reading_from: Path | None = None,
            parallel_slots: int = 0, consistency: bool = True, say=print) -> dict:
    """Mark `folder` with `env` added; write timing, accuracy and settings to results/<name>/."""
    arm_work, arm_out = work / name, results / name
    if arm_work.exists():
        shutil.rmtree(arm_work)
    arm_out.mkdir(parents=True, exist_ok=True)
    cache = arm_work / "cache"
    if reuse_reading_from is not None:
        # Marking-only arms reuse the baseline's page readings, so only the marking calls are new.
        for sub in ("pages", "llm"):
            src = reuse_reading_from / sub
            if sub == "llm":
                for d in src.glob("*/transcribe"):
                    shutil.copytree(d, cache / "llm" / d.parent.name / "transcribe")
            elif src.exists():
                shutil.copytree(src, cache / sub)
    calls = arm_out / "calls.jsonl"
    calls.unlink(missing_ok=True)
    full_env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "GRADEAI_CACHE_DIR": str(cache),
                "GRADEAI_TIMING_LOG": str(calls), **env}
    server = None
    if parallel_slots:
        server = start_parallel_server(parallel_slots, arm_work.parent / f"{name}_ollama.log")
        full_env["GRADEAI_OLLAMA_URL"] = f"http://127.0.0.1:{PARALLEL_PORT}"
    wait_for_mains(say)
    say(f"[{name}] started {datetime.now():%H:%M}")
    start = datetime.now()
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, "scripts/mark_folder.py", "grade", "--folder", str(folder),
                               "--rubric", str(rubric), "--model", model, "--out", str(arm_work / "run")]
                              + ([] if consistency else ["--no-consistency"]),
                              env=full_env, capture_output=True, text=True)
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=30)
    wall = time.time() - t0
    end = datetime.now()
    (arm_work / "run.log").write_text(proc.stdout + proc.stderr)
    record = {"arm": name, "settings": env, "model": model, "parallel_slots": parallel_slots,
              "reused_page_readings": reuse_reading_from is not None, "consistency_check": consistency,
              "exit_code": proc.returncode,
              "wall_s": round(wall, 1), "started": start.isoformat(timespec="seconds"),
              "slept_during_run": sleeps_between(start, end), "on_mains_at_end": on_mains()}
    record["valid"] = proc.returncode == 0 and not record["slept_during_run"]
    if calls.exists():
        s = summarise(load(calls))
        record["timing"] = s
        (arm_out / "timing.md").write_text(table(s) + "\n")
    results_json = arm_work / "run" / "results.json"
    if results_json.exists():
        meta = json.loads(results_json.read_text())["meta"]
        record["pages"], record["students"] = meta["pages"], meta["students"]
        summary, rows = evaluate_results_file(results_json, reference)
        record["accuracy"] = summary
    (arm_out / "metrics.json").write_text(json.dumps(record, indent=2))
    say(f"[{name}] {'ok' if record['valid'] else 'INVALID'} in {wall / 60:.1f} min")
    return record
