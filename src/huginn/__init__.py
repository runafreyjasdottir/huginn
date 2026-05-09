"""
Huginn — Semantic Memory Layer
===============================

Named for Odin's thought-raven who flies out each dawn to gather wisdom.
A Qdrant-backed semantic memory system that provides vector similarity search,
hybrid retrieval, and intelligent memory management for AI systems.
"""

from .config import HuginnConfig, get_config, set_config
from .core import HuginnMemory
from .embeddings import EmbeddingEngine

__all__ = [
    "HuginnConfig",
    "HuginnMemory",
    "EmbeddingEngine",
    "get_config",
    "set_config",
]

__version__ = "1.0.0"