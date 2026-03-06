"""FastAPI application for RAG Document QA."""

import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from .chunker import chunk_document
from .indexer import FAISSIndexer
from .retriever import retrieve_context
from .synthesizer import generate_answer

logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document QA",
    description="Retrieval-Augmented Generation for document question-answering",
    version="1.0.0",
)

# Global state
indexer = FAISSIndexer()
documents: dict[str, list[str]] = {}


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "indexed_documents": len(documents)}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document for indexing."""
    allowed_extensions = {".pdf", ".md", ".txt"}
    ext = Path(file.filename).suffix.lower()

    if ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    content = await file.read()
    text = content.decode("utf-8", errors="ignore")
    chunks = chunk_document(text, chunk_size=512, overlap=50)
    documents[file.filename] = chunks

    logger.info(f"Uploaded {file.filename}: {len(chunks)} chunks")
    return {"filename": file.filename, "chunks": len(chunks)}


@app.post("/index")
def build_index():
    """Build FAISS index from all uploaded documents."""
    all_chunks = []
    chunk_metadata = []

    for filename, chunks in documents.items():
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            chunk_metadata.append({"filename": filename, "chunk_id": i})

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No documents uploaded")

    indexer.build(all_chunks, chunk_metadata)
    return {"status": "indexed", "total_chunks": len(all_chunks)}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Query the indexed documents."""
    if not indexer.is_built:
        raise HTTPException(status_code=400, detail="Index not built. Call /index first.")

    results = retrieve_context(indexer, request.question, top_k=request.top_k)
    answer, confidence = generate_answer(request.question, results)

    return QueryResponse(
        answer=answer,
        sources=[{"text": r["text"][:200], "source": r["metadata"]["filename"]} for r in results],
        confidence=confidence,
    )


@app.get("/documents")
def list_documents():
    """List all uploaded documents."""
    return {
        "documents": [
            {"filename": name, "chunks": len(chunks)}
            for name, chunks in documents.items()
        ]
    }
