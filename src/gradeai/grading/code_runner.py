"""Run student code against instructor tests INSIDE A DOCKER SANDBOX (CLAUDE.md rule 7).

Command shape:
  docker run --rm --network none --memory 256m --cpus 0.5 --pids-limit 64 --read-only ...

Never executes untrusted student code on the host machine.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

MAX_STDERR_CHARS = 2000

_HARNESS_TEMPLATE = '''
import json
import sys
import traceback

sys.path.insert(0, "/sandbox")

def main():
    with open("/sandbox/tests.json", "r", encoding="utf-8") as f:
        cases = json.load(f)
    results = []
    try:
        import student_code
    except Exception as exc:
        print(json.dumps({"import_error": str(exc), "results": []}))
        return

    for idx, case in enumerate(cases):
        fn_name = case["function"]
        args = case.get("args", [])
        kwargs = case.get("kwargs", {})
        expected = case["expected"]
        try:
            fn = getattr(student_code, fn_name)
            actual = fn(*args, **kwargs)
            passed = actual == expected
            results.append({"case": idx, "passed": bool(passed), "actual": repr(actual), "expected": repr(expected)})
        except Exception as exc:
            results.append({"case": idx, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps({"import_error": None, "results": results}))

if __name__ == "__main__":
    main()
'''


def build_docker_command(sandbox_dir: Path, image: str = "python:3.11-slim", name: str | None = None) -> list[str]:
    """Build the locked-down Docker CLI invocation for running untrusted student code."""
    mount = f"{sandbox_dir.resolve()}:/sandbox:ro"
    # A known name lets us `docker kill` the container on timeout: killing the docker CLI
    # process alone leaves the container (and an infinite loop) running.
    name_args = ["--name", name] if name else []
    return [
        "docker",
        "run",
        "--rm",
        *name_args,
        "--network",
        "none",
        "--memory",
        "256m",
        "--cpus",
        "0.5",
        "--pids-limit",
        "64",
        "--read-only",
        "--pull",
        "never",  # never fetch images at grading time; a missing image is reported instead
        "-v",
        mount,
        image,
        "python",
        "/sandbox/run_tests.py",
    ]


def _kill_container(name: str) -> None:
    """Best-effort stop of a timed-out sandbox container (it is auto-removed by --rm)."""
    try:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=10, check=False)
    except Exception:
        pass


def _image_missing(image: str) -> bool:
    """True only if Docker answers that `image` is not available locally.

    Without this check the first run silently pulls the image inside the grading timeout and
    is misreported as a student timeout. Unknown outcomes return False so the run proceeds."""
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, text=True, timeout=10, check=False
        )
    except Exception:
        return False
    return getattr(proc, "returncode", 0) != 0


def run_student_code(
    student_code: str,
    test_cases: list[dict[str, Any]],
    timeout_sec: float = 5.0,
    image: str = "python:3.11-slim",
) -> dict[str, Any]:
    """Execute `student_code` against `test_cases` inside an isolated Docker container.

    Each test case dict must specify `function`, `expected`, and optional `args` / `kwargs`.
    Returns a structured dict with per-test pass/fail, pass_rate, truncated stderr, and
    `review_required=True` if Docker is unavailable or execution times out.
    """
    if shutil.which("docker") is None:
        return {
            "docker_available": False,
            "timed_out": False,
            "passed_count": 0,
            "total_count": len(test_cases),
            "results": [],
            "stderr": "Docker CLI not found on PATH.",
            "review_required": True,
        }

    if _image_missing(image):
        return {
            "docker_available": True,
            "timed_out": False,
            "passed_count": 0,
            "total_count": len(test_cases),
            "results": [],
            "stderr": f"Sandbox image '{image}' is not available locally. Run once: docker pull {image}",
            "review_required": True,
        }

    with tempfile.TemporaryDirectory(prefix="gradeai_sandbox_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "student_code.py").write_text(student_code, encoding="utf-8")
        (tmp_path / "tests.json").write_text(json.dumps(test_cases), encoding="utf-8")
        (tmp_path / "run_tests.py").write_text(_HARNESS_TEMPLATE, encoding="utf-8")

        container = f"gradeai_sandbox_{uuid.uuid4().hex[:12]}"
        cmd = build_docker_command(tmp_path, image=image, name=container)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            _kill_container(container)
            stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return {
                "docker_available": True,
                "timed_out": True,
                "passed_count": 0,
                "total_count": len(test_cases),
                "results": [],
                "stderr": (stderr_txt or f"Execution timed out after {timeout_sec}s")[:MAX_STDERR_CHARS],
                "review_required": True,
            }

    stderr_trunc = (proc.stderr or "")[:MAX_STDERR_CHARS]
    if proc.returncode != 0:
        return {
            "docker_available": True,
            "timed_out": False,
            "passed_count": 0,
            "total_count": len(test_cases),
            "results": [],
            "stderr": stderr_trunc or f"Docker exited with code {proc.returncode}",
            "review_required": True,
        }

    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {
            "docker_available": True,
            "timed_out": False,
            "passed_count": 0,
            "total_count": len(test_cases),
            "results": [],
            "stderr": f"Failed to parse sandbox output: {exc}\n{stderr_trunc}"[:MAX_STDERR_CHARS],
            "review_required": True,
        }

    results = payload.get("results", [])
    passed = sum(1 for r in results if r.get("passed"))
    return {
        "docker_available": True,
        "timed_out": False,
        "import_error": payload.get("import_error"),
        "passed_count": passed,
        "total_count": len(test_cases),
        "results": results,
        "stderr": stderr_trunc,
        "review_required": payload.get("import_error") is not None,
    }
