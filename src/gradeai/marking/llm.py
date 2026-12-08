"""Minimal client for a local Ollama vision-language model.

Everything runs on this computer (http://localhost:11434), so student work never leaves it
(CLAUDE.md rule 6). Structured output: the pydantic schema is passed as `format`, the reply is
validated, and on failure the model gets one retry with the validation error.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import TypeVar

import requests
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

OLLAMA_URL = os.environ.get("GRADEAI_OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("GRADEAI_VLM", "qwen3-vl:8b-instruct")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")


class LLMError(RuntimeError):
    pass


def _check_local(url: str) -> None:
    """Refuse non-local endpoints: student scans must not be sent off this machine."""
    host = url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]
    if host not in LOCAL_HOSTS:
        raise LLMError(f"Refusing non-local model endpoint {url!r}; student data must stay on this computer.")


def list_local_models() -> list[str]:
    _check_local(OLLAMA_URL)
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException as exc:
        raise LLMError(f"Ollama is not reachable at {OLLAMA_URL}. Start the Ollama app. ({exc})") from exc
    return sorted(m["name"] for m in r.json().get("models", []))


VISION_HINTS = ("vl", "vision", "mistral-small3", "gemma3", "llava", "minicpm")


def vision_models(installed: list[str]) -> list[str]:
    """Installed models that can read images; instruct (non-thinking) models first, because thinking
    variants reason at length before every answer and were far too slow in our tests (D9)."""
    found = [m for m in installed if any(h in m for h in VISION_HINTS)]
    def rank(m: str) -> int:
        if m == DEFAULT_MODEL:
            return 0
        if "instruct" in m:
            return 1
        return 2 if "mistral" in m else 3  # mistral was the least accurate in our comparison
    return sorted(found, key=lambda m: (rank(m), m))


def model_note(model: str) -> tuple[str, str]:
    """(level, text) shown next to the model picker; level is 'good', 'info' or 'warn'. From our comparison
    runs in experiments/results/summary/vlm_comparison/."""
    if model == DEFAULT_MODEL:
        return "good", "Recommended: most accurate on the clean test batch, needs about 8 GB of memory."
    if "30b" in model:
        return "info", "Strong reader, about 20% faster per page, needs about 20 GB of memory."
    if "mistral" in model:
        return "warn", "Least accurate in our tests and sometimes fails to read a page."
    if model.startswith("qwen3-vl") and "instruct" not in model:
        return "warn", "'Thinking' version: very slow. Prefer an -instruct model."
    return "info", "Not tested by us yet. Check a few scripts by hand."


def unload_other_models(keep: str) -> list[str]:
    """Ask Ollama to drop every loaded model except `keep`. Ollama keeps a model in memory for minutes
    after use; on a 32 GB Mac a 19 GB and a 15 GB model loaded together pushed the system into swap and
    made grading about 4x slower. Returns the models it unloaded."""
    _check_local(OLLAMA_URL)
    try:
        loaded = [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=5).json().get("models", [])]
        dropped = [m for m in loaded if m not in (keep, f"{keep}:latest")]
        for m in dropped:
            requests.post(f"{OLLAMA_URL}/api/generate", json={"model": m, "keep_alive": 0}, timeout=30)
        return dropped
    except requests.RequestException:
        return []  # best effort: grading still works, just maybe slower


def _encode_image(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def ask(
    prompt: str,
    schema: type[T],
    model: str = DEFAULT_MODEL,
    images: list[str | Path] | None = None,
    system: str = "",
    num_ctx: int = 16384,
    max_tokens: int = 2048,
    timeout: float = 600.0,
) -> T:
    """Send one prompt (with optional page images) and return a validated `schema` instance."""
    _check_local(OLLAMA_URL)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    user: dict = {"role": "user", "content": prompt}
    if images:
        user["images"] = [_encode_image(p) for p in images]
    messages.append(user)

    first = list(messages)
    last_err = ""
    temperature = 0.0
    for attempt in range(3):
        if attempt == 1:
            messages.append({"role": "user", "content": f"Your last reply was invalid: {last_err[:500]}. "
                                                         "Reply again with JSON that matches the schema exactly."})
        elif attempt == 2:
            # Some models (seen with mistral-small3.2) repeat the same broken JSON when shown it again;
            # a clean start with a little randomness usually gets a valid reply.
            messages, temperature = list(first), 0.3
        payload = {
            "model": model,
            "messages": messages,
            "format": schema.model_json_schema(),
            "stream": False,
            "think": False,  # we want the answer, not a long hidden chain of thought
            # max_tokens caps runaway generations (a stuck model otherwise runs until the timeout)
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens},
        }
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
            if r.status_code == 400 and "think" in r.text:
                payload.pop("think")  # model without a thinking switch
                r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed for model {model!r}: {exc}") from exc
        msg = r.json().get("message", {})
        content = msg.get("content", "")
        if not content.strip() and msg.get("thinking"):
            raise LLMError(f"Model {model!r} spent its whole reply on hidden reasoning and gave no answer. "
                           "Use a non-thinking version (e.g. qwen3-vl:8b-instruct).")
        messages.append({"role": "assistant", "content": content})
        try:
            return schema.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_err = str(exc)
    raise LLMError(f"Model {model!r} did not return valid {schema.__name__}: {last_err[:300]}")
