"""Tests for Huginn Semantic Memory Layer."""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

# ─── Config Tests ────────────────────────────────────────────────────────


class TestHuginnConfig:
    """Configuration tests."""

    def test_default_config(self):
        from huginn.config import HuginnConfig
        config = HuginnConfig()
        assert config.qdrant_url == "http://localhost:6333"
        assert config.embedding_model == "all-MiniLM-L6-v2"
        assert config.embedding_dims == 384
        assert config.default_limit == 10
        assert config.similarity_threshold == 0.5

    def test_custom_config(self):
        from huginn.config import HuginnConfig
        config = HuginnConfig(
            qdrant_url="http://custom:6333",
            embedding_model="all-mpnet-base-v2",
            embedding_dims=768,
        )
        assert config.qdrant_url == "http://custom:6333"
        assert config.embedding_dims == 768


# ─── Embedding Tests ─────────────────────────────────────────────────────


class TestEmbeddingEngine:
    """Embedding engine tests (using mock for speed)."""

    def test_embed_with_mock(self):
        """Test embedding with a mocked model to avoid loading sentence-transformers."""
        from huginn.embeddings import EmbeddingEngine
        from huginn.config import HuginnConfig

        config = HuginnConfig(embedding_dims=384)
        engine = EmbeddingEngine(config)

        # Mock the model to avoid loading
        mock_model = MagicMock()
        import numpy as np
        mock_model.encode.return_value = np.random.randn(2, 384)
        engine._model = mock_model

        result = engine.embed(["hello world", "test text"])
        assert result.shape == (2, 384)
        mock_model.encode.assert_called_once()

    def test_embed_single(self):
        from huginn.embeddings import EmbeddingEngine
        from huginn.config import HuginnConfig

        config = HuginnConfig(embedding_dims=384)
        engine = EmbeddingEngine(config)

        mock_model = MagicMock()
        import numpy as np
        mock_model.encode.return_value = np.random.randn(1, 384)
        engine._model = mock_model

        result = engine.embed_single("hello world")
        assert result.shape == (384,)

    def test_embed_empty_list(self):
        from huginn.embeddings import EmbeddingEngine
        from huginn.config import HuginnConfig

        config = HuginnConfig(embedding_dims=384)
        engine = EmbeddingEngine(config)

        result = engine.embed([])
        assert len(result) == 0

    def test_embed_with_metadata(self):
        from huginn.embeddings import EmbeddingEngine
        from huginn.config import HuginnConfig

        config = HuginnConfig(embedding_dims=384)
        engine = EmbeddingEngine(config)

        mock_model = MagicMock()
        import numpy as np
        mock_model.encode.return_value = np.random.randn(1, 384)
        engine._model = mock_model

        result = engine.embed_with_metadata("test content", "mythology")
        assert result.shape == (384,)
        # Verify it prepends metadata
        call_args = mock_model.encode.call_args[0][0]
        assert "[mythology]" in call_args[0]


# ─── Core Tests ───────────────────────────────────────────────────────────


class TestHuginnMemoryMocked:
    """Test HuginnMemory with mocked Qdrant client."""

    @pytest.fixture
    def mock_huginn(self):
        """Create a HuginnMemory with mocked Qdrant client."""
        from huginn.config import HuginnConfig

        config = HuginnConfig(embedding_dims=384)

        with patch("huginn.core.QdrantClient") as MockQdrant:
            mock_client = MagicMock()
            # Mock get_collection to raise (collection doesn't exist)
            mock_client.get_collection.side_effect = Exception("not found")
            MockQdrant.return_value = mock_client

            from huginn.core import HuginnMemory
            huginn = HuginnMemory(config)
            huginn.client = mock_client

            return huginn

    def test_upsert_memory(self, mock_huginn):
        with patch.object(mock_huginn.embedder, 'embed_with_metadata') as mock_embed:
            import numpy as np
            mock_embed.return_value = np.random.randn(384)

            result = mock_huginn.upsert_memory(
                memory_id=1,
                content="Test memory content",
                category="test",
                importance=7,
            )
            assert result is True
            mock_huginn.client.upsert.assert_called_once()

    def test_delete_memory(self, mock_huginn):
        result = mock_huginn.delete_memory(memory_id=1)
        assert result is True
        mock_huginn.client.delete.assert_called_once()

    def test_search(self, mock_huginn):
        # Mock search results — use query_points API
        mock_hit = MagicMock()
        mock_hit.id = 1
        mock_hit.score = 0.95
        mock_hit.payload = {"content": "Found memory", "category": "test", "importance": 7, "tags": [], "emotional_valence": 0.0}
        mock_response = MagicMock()
        mock_response.points = [mock_hit]
        mock_huginn.client.query_points.return_value = mock_response

        with patch.object(mock_huginn.embedder, 'embed_single') as mock_embed:
            import numpy as np
            mock_embed.return_value = np.random.randn(384)

            results = mock_huginn.search("test query", limit=5)
            assert len(results) == 1
            assert results[0]["score"] == 0.95
            assert results[0]["content"] == "Found memory"

    def test_health_check(self, mock_huginn):
        from qdrant_client.models import CollectionDescription
        mock_huginn.client.get_collections.return_value = MagicMock(
            collections=[CollectionDescription(name="runa_memories")]
        )
        mock_huginn.client.get_collection.return_value = MagicMock(
            vectors_count=100, points_count=100, status="green",
            config=MagicMock(params=MagicMock(vectors=MagicMock(size=384)))
        )

        health = mock_huginn.health()
        assert health["status"] == "healthy"
        assert health["qdrant"] == "connected"

    def test_upsert_knowledge(self, mock_huginn):
        with patch.object(mock_huginn.embedder, 'embed_with_metadata') as mock_embed:
            import numpy as np
            mock_embed.return_value = np.random.randn(384)

            result = mock_huginn.upsert_knowledge(
                knowledge_id=1,
                content="Freyja is the Norse goddess of love",
                domain="mythology",
                source="edda",
                confidence=0.95,
            )
            assert result is True


class TestHuginnPopulation:
    """Test population from Mímir's Well."""

    @pytest.fixture
    def temp_db(self, tmp_path):
        """Create a temporary Mímir's Well database."""
        import sqlite3
        db_path = tmp_path / "test_mimir.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""CREATE TABLE memories (
            id INTEGER PRIMARY KEY,
            content TEXT NOT NULL,
            category TEXT,
            tags TEXT,
            importance INTEGER DEFAULT 5,
            emotional_valence REAL DEFAULT 0.0
        )""")
        conn.execute("""CREATE TABLE knowledge (
            id INTEGER PRIMARY KEY,
            content TEXT NOT NULL,
            domain TEXT,
            source TEXT,
            confidence REAL DEFAULT 0.9
        )""")
        # Insert test data
        conn.execute("INSERT INTO memories (content, category, importance) VALUES ('Test memory 1', 'test', 7)")
        conn.execute("INSERT INTO memories (content, category, importance) VALUES ('Test memory 2', 'general', 5)")
        conn.execute("INSERT INTO knowledge (content, domain, source) VALUES ('Norse gods live in Asgard', 'mythology', 'edda')")
        conn.commit()
        conn.close()
        return db_path

    def test_populate_from_mimir(self, temp_db):
        from huginn.config import HuginnConfig
        from huginn.core import HuginnMemory

        config = HuginnConfig(
            mimir_db_path=str(temp_db),
            embedding_dims=384,
        )

        with patch("huginn.core.QdrantClient") as MockQdrant:
            mock_client = MagicMock()
            mock_client.get_collection.side_effect = Exception("not found")
            MockQdrant.return_value = mock_client

            huginn = HuginnMemory(config)
            huginn.client = mock_client

            with patch.object(huginn.embedder, 'embed_with_metadata') as mock_embed:
                import numpy as np
                mock_embed.return_value = np.random.randn(384)

                counts = huginn.populate_from_mimir()
                assert counts["memories"] == 2
                assert counts["knowledge"] == 1
                assert counts["errors"] == 0

    def test_populate_missing_db(self):
        from huginn.config import HuginnConfig
        from huginn.core import HuginnMemory

        config = HuginnConfig(
            mimir_db_path="/nonexistent/path.db",
            embedding_dims=384,
        )

        with patch("huginn.core.QdrantClient") as MockQdrant:
            mock_client = MagicMock()
            mock_client.get_collection.side_effect = Exception("not found")
            MockQdrant.return_value = mock_client

            huginn = HuginnMemory(config)
            counts = huginn.populate_from_mimir()
            assert counts["errors"] == 1