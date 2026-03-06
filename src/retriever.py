"""Retrieval logic for RAG pipeline."""

from .indexer import FAISSIndexer


def retrieve_context(indexer: FAISSIndexer, query: str, top_k: int = 5) -> list[dict]:
    """Retrieve relevant document chunks for a query.

    Args:
        indexer: Built FAISS indexer.
        query: User question.
        top_k: Number of chunks to retrieve.

    Returns:
        List of relevant chunks with metadata and scores.
    """
    return indexer.search(query, top_k=top_k)
