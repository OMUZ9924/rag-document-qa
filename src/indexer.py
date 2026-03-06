"""FAISS index management for RAG pipeline."""

import numpy as np

from .embeddings import EmbeddingModel


class FAISSIndexer:
    """Manages FAISS index for document chunk retrieval."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model = EmbeddingModel(model_name)
        self.index = None
        self.chunks: list[str] = []
        self.metadata: list[dict] = []
        self.is_built = False

    def build(self, chunks: list[str], metadata: list[dict]):
        """Build FAISS index from text chunks.

        Args:
            chunks: List of text chunks.
            metadata: List of metadata dicts per chunk.
        """
        import faiss

        embeddings = self.embedding_model.encode(chunks)
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine with normalized vectors)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        self.chunks = chunks
        self.metadata = metadata
        self.is_built = True

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search the index for relevant chunks.

        Args:
            query: Query string.
            top_k: Number of results to return.

        Returns:
            List of dicts with text, metadata, and score.
        """
        if not self.is_built:
            return []

        import faiss

        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            results.append({
                "text": self.chunks[idx],
                "metadata": self.metadata[idx],
                "score": float(scores[0][i]),
            })

        return results
