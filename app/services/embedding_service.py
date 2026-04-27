import numpy as np
import hashlib
import os
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging
from ..core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    _instance = None
    _fallback_dim = 384
    _known_model_dims = {
        "BAAI/bge-m3": 1024,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "all-MiniLM-L6-v2": 384,
    }
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        try:
            if settings.hf_token:
                os.environ["HF_TOKEN"] = settings.hf_token
                os.environ["HUGGINGFACE_HUB_TOKEN"] = settings.hf_token

            self.model = SentenceTransformer(
                settings.embedding_model,
                device=settings.embedding_device
            )
            self.embedding_dim = self.model.get_embedding_dimension()
            self.using_fallback = False
            self._initialized = True
            logger.info(f"Loaded embedding model: {settings.embedding_model}")
        except Exception as e:
            self.model = None
            self.embedding_dim = self._known_model_dims.get(settings.embedding_model, self._fallback_dim)
            self.using_fallback = True
            self._initialized = True
            logger.warning(
                "Failed to load embedding model '%s'. Falling back to local hash embeddings. Error: %s",
                settings.embedding_model,
                str(e)
            )
    
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Encode texts to embeddings"""
        try:
            if not texts:
                return []

            if self.model is None:
                return [self._encode_with_fallback(text) for text in texts]

            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            return embeddings.tolist()
        except Exception as e:
            logger.warning(f"Error encoding texts with model, switching to fallback embeddings: {str(e)}")
            self.model = None
            self.using_fallback = True
            return [self._encode_with_fallback(text) for text in texts]
    
    def encode_text(self, text: str) -> List[float]:
        """Encode single text to embedding"""
        return self.encode_texts([text])[0]
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim

    def _encode_with_fallback(self, text: str) -> List[float]:
        """Create a deterministic local embedding without external model downloads."""
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        tokens = text.lower().split()

        if not tokens:
            return vector.tolist()

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.embedding_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + (digest[5] / 255.0)
            vector[index] += sign * weight

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector.tolist()


# Singleton instance
embedding_service = EmbeddingService()
