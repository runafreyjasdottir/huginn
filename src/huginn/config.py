"""
Huginn Configuration
======================
Norse-named defaults for the semantic memory system.
"""

from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class HuginnConfig:
    """Configuration for the Huginn semantic memory system.
    
    Named for Odin's thought-raven who flies out each dawn
    to gather wisdom from all the worlds.
    """
    # ─── Qdrant Connection ──────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    qdrant_timeout: float = 30.0

    # ─── Collection Names ────────────────────────────────────────────────
    memory_collection: str = "runa_memories"
    knowledge_collection: str = "runa_knowledge"
    entity_collection: str = "runa_entities"

    # ─── Embedding Model ─────────────────────────────────────────────────
    # all-MiniLM-L6-v2: 384 dims, fast, good for general purpose
    # all-mpnet-base-v2: 768 dims, slower, best quality
    # paraphrase-multilingual-MiniLM-L12-v2: 384 dims, multilingual
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dims: int = 384
    embedding_device: str = "cpu"  # Pi doesn't have GPU

    # ─── Search Defaults ────────────────────────────────────────────────
    default_limit: int = 10
    similarity_threshold: float = 0.5  # Minimum cosine similarity
    hybrid_alpha: float = 0.7  # Weight for vector vs keyword in hybrid search

    # ─── Auto-population ─────────────────────────────────────────────────
    # Path to Mímir's Well (Runa Memory) SQLite database
    mimir_db_path: str = os.path.expanduser("~/.hermes/memory/runa_memory.db")
    auto_populate: bool = True  # Pull from Mímir on startup if collection empty
    batch_size: int = 100  # Documents per batch during population

    # ─── Maintenance ─────────────────────────────────────────────────────
    vacuum_on_start: bool = False  # Optimize Qdrant indices on startup
    snapshot_interval_hours: int = 24  # Create Qdrant snapshots for backup


# ─── Singleton Config ──────────────────────────────────────────────────────
_config: Optional[HuginnConfig] = None


def get_config() -> HuginnConfig:
    """Get or create the global Huginn configuration."""
    global _config
    if _config is None:
        _config = HuginnConfig()
    return _config


def set_config(config: HuginnConfig):
    """Override the global configuration."""
    global _config
    _config = config