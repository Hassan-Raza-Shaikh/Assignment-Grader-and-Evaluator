"""Pick the fastest available PyTorch device: NVIDIA GPU, then Apple GPU (MPS), then CPU.

Apple-silicon Macs have no CUDA; without this, training silently falls back to CPU.
Set PYTORCH_ENABLE_MPS_FALLBACK=1 so the few ops MPS lacks run on CPU instead of crashing.
"""

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
