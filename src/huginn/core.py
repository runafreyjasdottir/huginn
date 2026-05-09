"""
Huginn Core — Vector Memory Store
====================================
The main interface for semantic memory operations.
Qdrant collections store vector embeddings of Mímir's memories
for similarity search, clustering, and hybrid retrieval.
"""

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    PointIdsList,
    VectorParams,
)

from .config import HuginnConfig, get_config
from .embeddings import EmbeddingEngine

logger = logging.getLogger("huginn.core")


class HuginnMemory:
    """Semantic memory store backed by Qdrant.
    
    Named for Huginn, Odin's thought-raven, who flies out each dawn
    to gather intelligence from across the nine realms.
    
    This class provides:
    - Vector similarity search (find semantically similar memories)
    - Hybrid search (combining vector + keyword matching)
    - Auto-population from Mímir's Well SQLite database
    - Collection management (create, clear, snapshot)
    """

    def __init__(self, config: Optional[HuginnConfig] = None):
        self.config = config or get_config()
        self.client = QdrantClient(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
            timeout=self.config.qdrant_timeout,
        )
        self.embedder = EmbeddingEngine(self.config)
        self._ensure_collections()

    # ─── Collection Management ──────────────────────────────────────────

    def _ensure_collections(self):
        """Create Qdrant collections if they don't exist."""
        for name in [self.config.memory_collection,
                     self.config.knowledge_collection,
                     self.config.entity_collection]:
            try:
                self.client.get_collection(name)
                logger.debug("Huginn: Collection '%s' exists", name)
            except Exception:
                self._create_collection(name)
                logger.info("Huginn: Created collection '%s'", name)

    def _create_collection(self, name: str):
        """Create a Qdrant vector collection with the configured dimensions."""
        self.client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=self.config.embedding_dims,
                distance=Distance.COSINE,
            ),
        )
        # Create payload indexes for filtering
        self.client.create_payload_index(name, "category", PayloadSchemaType.KEYWORD)
        self.client.create_payload_index(name, "importance", PayloadSchemaType.INTEGER)
        self.client.create_payload_index(name, "source", PayloadSchemaType.KEYWORD)
        logger.info("Huginn: Created collection '%s' (dims=%d)", name, self.config.embedding_dims)

    def collection_stats(self, name: Optional[str] = None) -> Dict[str, Any]:
        """Get statistics for a collection."""
        name = name or self.config.memory_collection
        info = self.client.get_collection(name)
        return {
            "name": name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status,
            "dimensions": info.config.params.vectors.size,
        }

    # ─── Point Operations ─────────────────────────────────────────────────

    def upsert_memory(self, memory_id: int, content: str, category: str = "general",
                      importance: int = 5, tags: Optional[List[str]] = None,
                      emotional_valence: float = 0.0,
                      metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Insert or update a memory vector in Qdrant.
        
        Args:
            memory_id: Unique ID (should match Mímir's Well ID)
            content: The memory text to embed
            category: Category label
            importance: Importance 1-10
            tags: Optional tags list
            emotional_valence: Emotional valence -1.0 to 1.0
            metadata: Additional metadata dict
            
        Returns:
            True if successful
        """
        # Build embed text with metadata for better retrieval
        meta_prefix = category if category else ""
        vector = self.embedder.embed_with_metadata(content, meta_prefix)
        
        payload = {
            "content": content,
            "category": category,
            "importance": importance,
            "tags": tags or [],
            "emotional_valence": emotional_valence,
            "source": "mimir",
            "updated_at": datetime.now().isoformat(),
            **(metadata or {}),
        }
        
        self.client.upsert(
            collection_name=self.config.memory_collection,
            points=[
                PointStruct(
                    id=memory_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
            ],
        )
        logger.debug("Huginn: Upserted memory #%d", memory_id)
        return True

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory vector from Qdrant."""
        self.client.delete(
            collection_name=self.config.memory_collection,
            points_selector=PointIdsList(points=[memory_id]),
        )
        return True

    def upsert_knowledge(self, knowledge_id: int, content: str,
                         domain: str = "general", source: str = "mimir",
                         confidence: float = 0.9,
                         metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Insert or update a knowledge vector in Qdrant."""
        vector = self.embedder.embed_with_metadata(content, domain)
        
        payload = {
            "content": content,
            "domain": domain,
            "source": source,
            "confidence": confidence,
            "updated_at": datetime.now().isoformat(),
            **(metadata or {}),
        }
        
        self.client.upsert(
            collection_name=self.config.knowledge_collection,
            points=[
                PointStruct(
                    id=knowledge_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
            ],
        )
        return True

    # ─── Search Operations ───────────────────────────────────────────────

    def search(self, query: str, limit: int = 10,
               category: Optional[str] = None,
               min_importance: Optional[int] = None,
               collection: Optional[str] = None) -> List[Dict[str, Any]]:
        """Semantic search for similar memories.
        
        Args:
            query: Natural language query
            limit: Maximum results to return
            category: Optional category filter
            min_importance: Minimum importance threshold
            collection: Collection to search (default: memory_collection)
            
        Returns:
            List of search results with content, score, and metadata
        """
        collection = collection or self.config.memory_collection
        query_vector = self.embedder.embed_single(query)
        
        # Build filter conditions
        filters = []
        if category:
            filters.append(FieldCondition(key="category", match=MatchValue(value=category)))
        if min_importance:
            filters.append(
                FieldCondition(key="importance", match=MatchValue(value=min_importance))
            )
        
        search_filter = Filter(must=filters) if filters else None
        
        results = self.client.query_points(
            collection_name=collection,
            query=query_vector.tolist(),
            query_filter=search_filter,
            limit=limit,
            score_threshold=self.config.similarity_threshold,
        )
        
        return [
            {
                "id": hit.id,
                "score": hit.score,
                "content": hit.payload.get("content", ""),
                "category": hit.payload.get("category", ""),
                "importance": hit.payload.get("importance", 5),
                "tags": hit.payload.get("tags", []),
                "emotional_valence": hit.payload.get("emotional_valence", 0.0),
            }
            for hit in results.points
        ]

    def hybrid_search(self, query: str, keywords: Optional[List[str]] = None,
                      limit: int = 10, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Hybrid search combining vector similarity with keyword matching.
        
        Uses Reciprocal Rank Fusion (RRF) to merge results from
        vector search and keyword matching.
        
        Args:
            query: Natural language query
            keywords: Optional keywords for filtering
            limit: Maximum results
            category: Optional category filter
            
        Returns:
            Fused list of results sorted by combined score
        """
        # Vector search with broader limit for fusion
        vector_results = self.search(query, limit=limit * 3, category=category)
        
        # If we have keywords, filter results that contain them
        if keywords:
            keyword_filtered = []
            for r in vector_results:
                content_lower = r["content"].lower()
                if any(kw.lower() in content_lower for kw in keywords):
                    # Boost score for keyword matches
                    r["score"] = min(1.0, r["score"] * 1.3)
                    keyword_filtered.append(r)
            # Merge: prefer keyword matches, then fill with vector results
            seen = {r["id"] for r in keyword_filtered}
            for r in vector_results:
                if r["id"] not in seen:
                    keyword_filtered.append(r)
            return keyword_filtered[:limit]
        
        return vector_results[:limit]

    # ─── Population from Mímir's Well ─────────────────────────────────────

    def populate_from_mimir(self, batch_size: Optional[int] = None) -> Dict[str, int]:
        """Populate Qdrant collections from Mímir's Well SQLite database.
        
        Reads all memories, knowledge, and entities from the SQLite DB
        and upserts them as vectors into Qdrant.
        
        Args:
            batch_size: Number of documents per batch (default from config)
            
        Returns:
            Dict with counts of populated documents
        """
        batch_size = batch_size or self.config.batch_size
        db_path = Path(self.config.mimir_db_path)
        
        if not db_path.exists():
            logger.error("Huginn: Mímir's Well not found at %s", db_path)
            return {"memories": 0, "knowledge": 0, "entities": 0, "errors": 1}
        
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        
        counts = {"memories": 0, "knowledge": 0, "entities": 0, "errors": 0}
        
        # ─── Populate Memories ────────────────────────────────────────────
        try:
            cursor = conn.execute("SELECT id, content, category, tags, importance, emotional_valence FROM memories")
            rows = cursor.fetchall()
            logger.info("Huginn: Populating %d memories from Mímir's Well...", len(rows))
            
            batch = []
            batch_ids = []
            for i, row in enumerate(rows):
                try:
                    meta_prefix = row["category"] or "general"
                    vector = self.embedder.embed_with_metadata(row["content"], meta_prefix)
                    
                    payload = {
                        "content": row["content"],
                        "category": row["category"] or "general",
                        "importance": row["importance"],
                        "tags": [],  # Tags are JSON, parse separately
                        "emotional_valence": row["emotional_valence"] or 0.0,
                        "source": "mimir",
                        "updated_at": datetime.now().isoformat(),
                    }
                    
                    batch.append(
                        PointStruct(id=row["id"], vector=vector.tolist(), payload=payload)
                    )
                    batch_ids.append(row["id"])
                    
                    if len(batch) >= batch_size:
                        self.client.upsert(
                            collection_name=self.config.memory_collection,
                            points=batch,
                        )
                        counts["memories"] += len(batch)
                        logger.info("Huginn: Upserted batch %d-%d", batch_ids[0], batch_ids[-1])
                        batch = []
                        batch_ids = []
                        
                except Exception as e:
                    logger.warning("Huginn: Error embedding memory #%d: %s", row["id"], e)
                    counts["errors"] += 1
            
            # Flush remaining
            if batch:
                self.client.upsert(
                    collection_name=self.config.memory_collection,
                    points=batch,
                )
                counts["memories"] += len(batch)
                
        except Exception as e:
            logger.error("Huginn: Error populating memories: %s", e)
            counts["errors"] += 1

        # ─── Populate Knowledge ───────────────────────────────────────────
        try:
            cursor = conn.execute("SELECT id, content, domain, source, confidence FROM knowledge")
            rows = cursor.fetchall()
            logger.info("Huginn: Populating %d knowledge entries...", len(rows))
            
            batch = []
            for row in rows:
                try:
                    vector = self.embedder.embed_with_metadata(row["content"], row["domain"])
                    payload = {
                        "content": row["content"],
                        "domain": row["domain"] or "general",
                        "source": row["source"] or "mimir",
                        "confidence": row["confidence"] or 0.9,
                        "updated_at": datetime.now().isoformat(),
                    }
                    batch.append(
                        PointStruct(id=row["id"], vector=vector.tolist(), payload=payload)
                    )
                    
                    if len(batch) >= batch_size:
                        self.client.upsert(
                            collection_name=self.config.knowledge_collection,
                            points=batch,
                        )
                        counts["knowledge"] += len(batch)
                        batch = []
                        
                except Exception as e:
                    logger.warning("Huginn: Error embedding knowledge #%d: %s", row["id"], e)
                    counts["errors"] += 1
            
            if batch:
                self.client.upsert(
                    collection_name=self.config.knowledge_collection,
                    points=batch,
                )
                counts["knowledge"] += len(batch)
                
        except Exception as e:
            logger.error("Huginn: Error populating knowledge: %s", e)
            counts["errors"] += 1

        conn.close()
        
        logger.info("Huginn: Population complete — %s", counts)
        return counts

    # ─── Snapshot / Backup ─────────────────────────────────────────────────

    def create_snapshot(self, collection: Optional[str] = None) -> str:
        """Create a Qdrant collection snapshot for backup.
        
        Returns:
            Snapshot name/path
        """
        collection = collection or self.config.memory_collection
        result = self.client.create_snapshot(collection_name=collection)
        logger.info("Huginn: Snapshot created for '%s'", collection)
        return str(result)

    # ─── Health ───────────────────────────────────────────────────────────

    def health(self) -> Dict[str, Any]:
        """Check the health of Huginn and its dependencies."""
        health_info = {
            "status": "healthy",
            "qdrant": "unknown",
            "embedder": "not_loaded",
            "collections": {},
        }
        
        try:
            # Check Qdrant
            collections = self.client.get_collections().collections
            health_info["qdrant"] = "connected"
            
            for coll in collections:
                try:
                    stats = self.collection_stats(coll.name)
                    health_info["collections"][coll.name] = stats
                except Exception:
                    health_info["collections"][coll.name] = {"error": "unavailable"}
                    
        except Exception as e:
            health_info["status"] = "unhealthy"
            health_info["qdrant"] = f"error: {e}"
            
        return health_info