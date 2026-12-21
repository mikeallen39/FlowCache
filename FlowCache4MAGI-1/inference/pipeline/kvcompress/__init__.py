# Modified by the FlowCache authors in 2026.
# Upstream reference: R-KV/HuggingFace/rkv/
# Any incorporated R-KV portions retain Apache-2.0 (THIRD_PARTY_NOTICES.md#apache-license-20).
#
"""
This package provides efficient decoding-time KV cache compression methods.
"""

__version__ = "0.1.0"

from .monkeypatch import replace_magi

__all__ = ["replace_magi"]
