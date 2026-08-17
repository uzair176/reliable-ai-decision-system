"""A tiny local vector index for Step 2.2.

Vectors stay in memory because the sample project is intentionally small.
For larger data, replace LocalVectorStore with FAISS or Chroma.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np
from google import genai


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class GeminiEmbeddings:
    """Create embeddings with the same Gemini account used for answering."""

    def __init__(self, model: str | None = None) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.models.embed_content(model=self.model, contents=texts)
        return [embedding.values for embedding in response.embeddings]


class LocalVectorStore:
    """Cosine-similarity search over embeddings, with source metadata."""

    def __init__(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Every chunk needs exactly one embedding")
        self.chunks = chunks
        matrix = np.asarray(embeddings, dtype=np.float32)
        self.matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)

    def search(self, query_embedding: list[float], top_k: int = 3) -> list[dict]:
        query = np.asarray(query_embedding, dtype=np.float32)
        query = query / max(float(np.linalg.norm(query)), 1e-12)
        scores = self.matrix @ query
        best_indices = np.argsort(scores)[::-1][: min(top_k, len(self.chunks))]
        return [{**self.chunks[index], "score": float(scores[index])} for index in best_indices]


def build_vector_store(chunks: list[dict], embedder: EmbeddingProvider) -> LocalVectorStore:
    if not chunks:
        raise ValueError("No text chunks were found in the documents folder.")
    return LocalVectorStore(chunks, embedder.embed([chunk["text"] for chunk in chunks]))
