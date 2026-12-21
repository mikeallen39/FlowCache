# SPDX-FileCopyrightText: 2026 FlowCache Authors
# SPDX-License-Identifier: MIT
# See LICENSE at the repository root.

"""
Cache management module for MAGI inference.

This module provides optimized implementations for:
- TeaCache: Full output reuse (all chunks together)
- ChunkWiseCache: Per-chunk output reuse (used in FlowCache)
- KVCacheCompressor: Dynamic KV cache compression
"""

from .base import CacheStrategy, OutputCache, KVCompressor
from .cachereuse import TeaCache, ChunkWiseCache
from .kv_compressor import KVCacheCompressor
from .utils import generate_dynamic_kv_range

__all__ = [
    "CacheStrategy",
    "OutputCache",
    "KVCompressor",
    "TeaCache",
    "ChunkWiseCache",
    "generate_dynamic_kv_range",
]
