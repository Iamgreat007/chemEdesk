"""Device-agnostic NVIDIA Warp initialization with workspace-local JIT cache."""

from __future__ import annotations

import os
from pathlib import Path
import warp as wp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".warp_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

if not os.environ.get("WARP_CACHE_PATH") and wp.config.kernel_cache_dir is None:
    wp.config.kernel_cache_dir = str(CACHE_DIR)

wp.config.quiet = True
wp.init()

DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

__all__ = ["wp", "DEVICE", "PROJECT_ROOT", "CACHE_DIR"]
