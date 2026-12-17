"""Minimal client for a local Ollama vision-language model.

Everything runs on this computer (http://localhost:11434), so student work never leaves it
(CLAUDE.md rule 6). Structured output: the pydantic schema is passed as `format`, the reply is
validated, and on failure the model gets one retry with the validation error.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import TypeVar

import requests
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

OLLAMA_URL = os.environ.get("GRADEAI_OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("GRADEAI_VLM", "qwen3-vl:8b-instruct")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")
# Set GRADEAI_TIMING_LOG to a file path to append one JSON line per model call: stage, image count, token
# counts and Ollama's own timings. Used to find where marking time goes (DECISIONS D16). No prompt or reply
# text is written, only counts and seconds, so the log holds no student work.
TIMING_LOG = os.environ.get("GRADEAI_TIMING_LOG", "")
# One context size for every call. Ollama reloads the model when a request asks for a different num_ctx, and
# parallel requests can share a loaded model only if they agree on it (D16). Unset: each call's own size.
FIXED_CTX = int(os.environ.get("GRADEAI_NUM_CTX", "0"))
_NS = 1e9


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


def _image_px(paths) -> list[list[int]]:
    """Pixel sizes of the images in a call, for the timing log (a GPU replay needs pages of the same size)."""
    from PIL import Image
    out = []
    for p in paths or []:
        try:
            with Image.open(p) as im:
                out.append(list(im.size))
        except OSError:
            out.append([0, 0])
    return out


def _encode_image(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def strict_schema(schema: type[BaseModel]) -> dict:
    """The JSON schema sent to Ollama, with every property marked required (in declared order).

    Ollama turns the schema into a grammar. Fields with defaults are optional there, and optional fields
    may come in any order or not at all. On real handwritten scripts qwen3-vl jumped straight to the free
    `notes` field, wrote one sentence a hundred times until the token cap, and never gave `answers`
    (found on the real AI341 batch, DECISIONS D12). Requiring every field, in order, makes the model
    transcribe first; `maxLength` on short free-text fields (set with json_schema_extra) bounds a loop.
    Pydantic still validates replies against the normal model, so defaults keep working."""
    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
        return node
    return fix(schema.model_json_schema())


# Ends of a reply that was cut inside a string, for the schemas the app uses (fields in schema order, see
# strict_schema). Tried in turn; the first that gives a valid object wins.
_CLOSERS = (
    '"}',                                                              # inside the last field
    '", "legible": false}], "notes": ""}',                             # inside an answer's text
    '"}], "notes": ""}',                                               # inside an answer's last field
    '", "answers": [], "notes": ""}',                                  # inside the continuation
    '", "evidence": ""}], "comment": "", "confidence": "low"}',        # inside a criterion's reason
    '"}], "comment": "", "confidence": "low"}',                       # inside a criterion's evidence
    '", "confidence": "low"}',                                         # inside the comment
)
CUT_NOTE = "The model started repeating itself on this page, so its reply was cut there. Check this page."


def repeat_start(text: str, min_span: int = 150) -> int | None:
    """Where a run of one repeated chunk (5+ copies, 150+ characters) at the end of `text` begins, keeping
    one copy; None if the text does not end in such a loop.

    On real scripts qwen3-vl transcribes a page correctly and then, instead of closing the JSON, writes the
    same line ("= sum Ckm Bmj", "[illegible]") until the token cap: about 3 minutes wasted per attempt and
    the whole page lost (DECISIONS D12). Short repeats such as a row of zeros are below `min_span`."""
    tail = text[-4000:]
    for m in re.finditer(r"(.{4,300}?)\1{4,}", tail, re.S):
        unit = m.group(1)
        if len(m.group(0)) >= min_span and len(tail) - m.end() < len(unit) + 5:
            start = len(text) - len(tail) + m.start()
            while start >= len(unit) and text[start - len(unit):start] == unit:
                start -= len(unit)  # the loop may have begun before the window we searched
            return start + len(unit)
    return None


def salvage(text: str, schema: type[T]) -> T | None:
    """Close a reply that was cut inside a string and validate it; None if no ending fits."""
    body = text.rstrip()
    while body.endswith("\\") and not body.endswith("\\\\"):
        body = body[:-1]  # do not leave half an escape sequence before the closing quote
    for closer in _CLOSERS:
        try:
            obj = schema.model_validate(json.loads(body + closer))
        except (json.JSONDecodeError, ValidationError):
            continue
        # Make sure a person looks: the last answer is marked unreadable and the reason is noted.
        if getattr(obj, "answers", None):
            obj.answers[-1].legible = False
        if hasattr(obj, "notes"):
            obj.notes = CUT_NOTE
        if hasattr(obj, "confidence"):
            obj.confidence = "low"
        return obj
    return None


_LAST_STATS: dict = {}


def _keep_stats(chunk: dict) -> None:
    """Ollama's final chunk carries token counts and timings; keep them for the timing log."""
    _LAST_STATS.clear()
    _LAST_STATS.update({
        "prompt_tokens": chunk.get("prompt_eval_count", 0),
        "prompt_s": chunk.get("prompt_eval_duration", 0) / _NS,
        "reply_tokens": chunk.get("eval_count", 0),
        "reply_s": chunk.get("eval_duration", 0) / _NS,
        "load_s": chunk.get("load_duration", 0) / _NS,
    })


def _log_timing(record: dict) -> None:
    if not TIMING_LOG:
        return
    path = Path(TIMING_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _chat(payload: dict, timeout: float) -> tuple[str, str, bool]:
    """Stream one reply. Returns (content, thinking, cut): `cut` is True when the reply was stopped because
    it began repeating, or ran into the token cap."""
    _LAST_STATS.clear()
    content: list[str] = []
    thinking: list[str] = []
    with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout, stream=True) as r:
        if r.status_code == 400 and "think" in r.text:
            raise _NoThinkSwitch()
        r.raise_for_status()
        for i, line in enumerate(r.iter_lines()):
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise requests.HTTPError(chunk["error"])
            msg = chunk.get("message", {})
            content.append(msg.get("content", ""))
            thinking.append(msg.get("thinking", "") or "")
            if chunk.get("done"):
                _keep_stats(chunk)
                return "".join(content), "".join(thinking), chunk.get("done_reason") == "length"
            if i % 40 == 39:
                text = "".join(content)
                cut = repeat_start(text)
                if cut is not None:
                    return text[:cut], "".join(thinking), True  # closing the stream stops the generation
    return "".join(content), "".join(thinking), True


class _NoThinkSwitch(Exception):
    pass


def ask(
    prompt: str,
    schema: type[T],
    model: str = DEFAULT_MODEL,
    images: list[str | Path] | None = None,
    system: str = "",
    num_ctx: int = 16384,
    max_tokens: int = 2048,
    timeout: float = 600.0,
    stage: str = "",
) -> T:
    """Send one prompt (with optional page images) and return a validated `schema` instance.

    Up to three attempts. A reply that was cut (looping or token cap) is closed and kept if it validates,
    marked for checking (see `salvage`); otherwise the next attempt starts fresh, because showing a model
    its own 3000-token loop only makes the next reply loop too. A short invalid reply is shown back with
    the error. Server errors in the middle of a reply (Ollama returned HTTP 500 a few times on the real
    batch) count as a failed attempt instead of losing the page."""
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
    use_think_switch = True
    for attempt in range(3):
        if attempt == 2:
            # Some models (seen with mistral-small3.2) repeat the same broken JSON when shown it again;
            # a clean start with a little randomness usually gets a valid reply.
            messages, temperature = list(first), 0.3
        payload = {
            "model": model,
            "messages": messages,
            "format": strict_schema(schema),
            "stream": True,
            # max_tokens caps runaway generations (a stuck model otherwise runs until the timeout)
            "options": {"temperature": temperature, "num_ctx": FIXED_CTX or num_ctx, "num_predict": max_tokens},
        }
        if use_think_switch:
            payload["think"] = False  # we want the answer, not a long hidden chain of thought
        t0 = time.time()
        try:
            try:
                content, thinking, cut = _chat(payload, timeout)
            except _NoThinkSwitch:
                use_think_switch = False  # model without a thinking switch
                payload.pop("think")
                content, thinking, cut = _chat(payload, timeout)
        except requests.ConnectionError as exc:
            raise LLMError(f"Ollama is not reachable at {OLLAMA_URL} (model {model!r}): {exc}") from exc
        except requests.RequestException as exc:
            last_err = f"Ollama error: {exc}"
            messages = list(first)
            _log_timing({"stage": stage or schema.__name__, "attempt": attempt, "images": len(images or []),
                         "wall_s": round(time.time() - t0, 2), "outcome": "server_error"})
            continue
        _log_timing({"stage": stage or schema.__name__, "attempt": attempt, "images": len(images or []),
                     "image_px": _image_px(images) if TIMING_LOG else [], "model": model,
                     "num_ctx": FIXED_CTX or num_ctx, "wall_s": round(time.time() - t0, 2), "cut": cut, **_LAST_STATS})
        if not content.strip() and thinking:
            raise LLMError(f"Model {model!r} spent its whole reply on hidden reasoning and gave no answer. "
                           "Use a non-thinking version (e.g. qwen3-vl:8b-instruct).")
        try:
            return schema.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_err = str(exc)
        if cut:
            kept = salvage(content, schema)
            if kept is not None:
                return kept
            messages = list(first)
        else:
            messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": f"Your last reply was invalid: {last_err[:500]}. "
                                            "Reply again with JSON that matches the schema exactly."}]
    raise LLMError(f"Model {model!r} did not return valid {schema.__name__}: {last_err[:300]}")
