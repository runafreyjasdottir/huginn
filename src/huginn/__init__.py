"""
Huginn — Semantic Memory Layer
===============================

*"Huginn flies out each dawn to gather wisdom for Odin.
  So too does this module fly across memories, finding meaning in the gaps."*

A Qdrant-backed semantic memory system that sits beside Mímir's Well,
providing vector similarity search, hybrid retrieval, and intelligent
memory management for the Runa AI system.

Architecture:
    Mímir's Well (SQLite) ──→ Huginn (Qdrant) ──→ Semantic Search
           │                        │
           └── FTS5 text search ────┘── Vector similarity search
                                           └── Hybrid (RRF fusion)

Dependencies:
    - qdrant-client >= 1.7
    - sentence-transformers (for local embeddings)
    - numpy
"""