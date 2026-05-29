"""Device management — auto-detect best available backend.

Priority: CUDA > MPS > CPU

MPS gotchas handled here:
- torch.amp.autocast doesn't support MPS → fall back to no AMP
- torch.amp.GradScaler is CUDA-only → skip on MPS
- Some ops (e.g., some reductions) may need fallback to CPU on MPS
- MPS available since PyTorch 2.0 on Apple Silicon
"""
from __future__ import annotations

import logging
import torch

logger = logging.getLogger("hybrid_ts.utils.device")


def get_device() -> torch.device:
    """Auto-detect the best available device.

    Returns torch.device in priority order: cuda > mps > cpu.
    Logs which device was selected.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple MPS (Metal Performance Shaders)")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    return device


def supports_amp(device: torch.device) -> bool:
    """Check if the device supports automatic mixed precision.

    - CUDA: full AMP support (float16)
    - MPS: no AMP support (torch.amp.autocast doesn't work reliably)
    - CPU: technically supports bfloat16 AMP but not worth it
    """
    return device.type == "cuda"


def to_device(tensor_or_dict, device: torch.device):
    """Move a tensor or dict of tensors to the given device.

    Handles the common pattern of moving a batch dict from DataLoader.
    """
    if isinstance(tensor_or_dict, torch.Tensor):
        return tensor_or_dict.to(device)
    elif isinstance(tensor_or_dict, dict):
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in tensor_or_dict.items()}
    return tensor_or_dict