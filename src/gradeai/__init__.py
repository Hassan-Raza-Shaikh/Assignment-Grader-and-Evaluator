"""Classify: rubric-aware multimodal grading model and prototype (AI341)."""

import sys

try:
    import torchvision  # noqa: F401
except Exception:
    # Prevent transformers from crashing when torchvision's C++ extension is blocked on Windows.
    for _k in [k for k in list(sys.modules) if k == "torchvision" or k.startswith("torchvision.")]:
        sys.modules.pop(_k, None)
    sys.modules["torchvision"] = None  # type: ignore[assignment]

__version__ = "0.0.1"
