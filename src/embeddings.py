"""Embedding model wrapper for RAG pipeline."""

import numpy as np


class EmbeddingModel:
    """Wrapper for text embedding models.

    Supports sentence-transformers for generating dense vector representations.
    Falls back to TF-IDF for lightweight deployments.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazy-load the embedding model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                from sklearn.feature_extraction.text import TfidfVectorizer

                self._model = TfidfVectorizer(max_features=384)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into dense vectors.

        Args:
            texts: List of text strings.

        Returns:
            Array of shape (len(texts), embedding_dim).
        """
        self._load_model()

        if hasattr(self._model, "encode"):
            return self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        else:
            # TF-IDF fallback
            return self._model.fit_transform(texts).toarray().astype(np.float32)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        self._load_model()
        if hasattr(self._model, "get_sentence_embedding_dimension"):
            return self._model.get_sentence_embedding_dimension()
        return 384
