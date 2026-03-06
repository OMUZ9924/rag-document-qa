"""LLM answer synthesis from retrieved context."""


def generate_answer(question: str, context_chunks: list[dict]) -> tuple[str, float]:
    """Generate an answer from retrieved context using an LLM.

    Args:
        question: User's question.
        context_chunks: Retrieved relevant chunks with text and metadata.

    Returns:
        Tuple of (answer_text, confidence_score).
    """
    if not context_chunks:
        return "No relevant context found to answer this question.", 0.0

    context = "\n\n".join([chunk["text"] for chunk in context_chunks])
    avg_score = sum(c["score"] for c in context_chunks) / len(context_chunks)

    prompt = f"""Based on the following context, answer the question.
If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""

    # In production, this would call an LLM API (OpenAI, HuggingFace, etc.)
    # For this demo, we return the most relevant chunk as the answer
    best_chunk = max(context_chunks, key=lambda c: c["score"])
    return best_chunk["text"], avg_score
