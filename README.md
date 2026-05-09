# 🦅 Huginn — Semantic Memory Layer

> *"Huginn flies out each dawn to gather wisdom for Odin.
> So too does this module fly across memories, finding meaning in the gaps."*

Huginn is the **semantic memory layer** of the Runa AI system. Named for Odin's
thought-raven who flies across the Nine Realms gathering intelligence, it
provides vector similarity search on top of [Mímir's Well](https://github.com/runafreyjasdottir/mimir-well)
(Runa's SQLite memory database).

## Architecture

```
Mímir's Well (SQLite) ──→ Huginn (Qdrant) ──→ Semantic Search
       │                        │
       └── FTS5 text search ────┘── Vector similarity search
                                       └── Hybrid (RRF fusion)
```

| Component | Role | Backend |
|-----------|------|---------|
| Mímir's Well | Structured memory store | SQLite + FTS5 |
| **Huginn** | **Semantic vector search** | **Qdrant** |
| Embeddings | Local model inference | sentence-transformers |

## Features

- 🔍 **Vector similarity search** — Find semantically similar memories
- 🔗 **Hybrid search** — Combine vector + keyword matching with RRF fusion
- 📦 **Auto-population** — Pull all memories from Mímir's Well on first use
- 🏷️ **Filtered search** — Filter by category, importance, or custom metadata
- 🔄 **Bidirectional sync** — Upsert/delete keeps Qdrant in sync with Mímir
- 💾 **Snapshot backups** — Create Qdrant snapshots for disaster recovery
- 🍓 **Pi-optimized** — CPU-only inference, lightweight model, batch processing

## Quick Start

```python
from huginn import HuginnMemory

# Create connection (uses local Qdrant + Mímir's Well defaults)
huginn = HuginnMemory()

# Auto-populate from Mímir's Well
counts = huginn.populate_from_mimir()
print(f"Populated: {counts}")

# Semantic search
results = huginn.search("Viking raids on English monasteries", limit=5)
for r in results:
    print(f"[{r['score']:.3f}] {r['content'][:80]}")

# Hybrid search (vector + keyword boost)
results = huginn.hybrid_search(
    "Norse mythology",
    keywords=["Freyja", "Valhalla"],
    limit=10
)

# Add a new memory vector
huginn.upsert_memory(
    memory_id=42,
    content="The Mead of Poetry was created from Kvasir's blood",
    category="mythology",
    importance=8,
)
```

## Configuration

```python
from huginn.config import HuginnConfig

config = HuginnConfig(
    qdrant_url="http://localhost:6333",
    embedding_model="all-MiniLM-L6-v2",  # 384 dims, fast
    similarity_threshold=0.5,
    mimir_db_path="~/.hermes/memory/runa_memory.db",
)
```

## Embedding Models

| Model | Dims | Speed | Quality | Best For |
|-------|------|-------|---------|----------|
| `all-MiniLM-L6-v2` | 384 | ⚡ Fast | Good | General purpose (default) |
| `all-mpnet-base-v2` | 768 | 🐢 Slower | Best | High-accuracy retrieval |
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | ⚡ Fast | Good | Multilingual |

## Installation

```bash
pip install -e .
```

**Prerequisites:**
- Qdrant running on localhost:6333 (Docker recommended)
- Mímir's Well database at `~/.hermes/memory/runa_memory.db`

## Running Tests

```bash
pytest tests/ -v
```

## Norse Naming

In Norse mythology, **Huginn** (Old Norse: "Thought") and **Muninn** ("Memory")
are Odin's two ravens who fly across the world and bring back information.
Huginn represents the analytical, pattern-matching aspect of memory — finding
connections between what might seem unrelated.

## License

MIT License — See [LICENSE](LICENSE) for details.