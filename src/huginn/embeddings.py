"""
Huginn Embeddings
===================
Local embedding model management using sentence-transformers.
Named for the ravens who carry Odin's thoughts across realms.
"""

import logging
from typing import List, Optional

import numpy as np

from .config import HuginnConfig, get_config

logger = logging.getLogger("huginn.embeddings")


class EmbeddingEngine:
    """Local embedding engine using sentence-transformers.
    
    Loads a model on first use and caches it for subsequent calls.
    Designed for Raspberry Pi — uses CPU-only inference by default.
    """

    def __init__(self, config: Optional[HuginnConfig] = None):
        self.config = config or get_config()
        self._model = None

    @property
    def model(self):
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            logger.info("Huginn: Loading embedding model '%s' on %s...",
                       self.config.embedding_model, self.config.embedding_device)
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                self.config.embedding_model,
                device=self.config.embedding_device,
            )
            logger.info("Huginn: Model loaded. Dimensions: %d", self.config.embedding_dims)
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts into vectors.
        
        Args:
            texts: List of strings to embed
            
        Returns:
            numpy array of shape (len(texts), embedding_dims)
        """
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            batch_size=32,
            normalize_embeddings=True,  # Cosine similarity ready
        )
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text into a vector.
        
        Args:
            text: String to embed
            
        Returns:
            numpy array of shape (embedding_dims,)
        """
        return self.embed([text])[0]

    def embed_with_metadata(self, text: str, metadata: str = "") -> np.ndarray:
        """Embed text with optional metadata prefix for better retrieval.
        
        Prepends metadata (e.g., category, tags) to improve semantic
        matching. The metadata is weighted less than the main content.
        
        Args:
            text: Primary text content
            metadata: Optional metadata string to prepend
            
        Returns:
            numpy array of shape (embedding_dims,)
        """
        if metadata:
            combined = f"[{metadata}] {text}"
        else:
            combined = text
        return self.embed_single(combined)