"""Retrieval semantic cu filtrare pe destinație + formatare citări."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag.destinations import DESTINATIONS, normalize_destination

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
EMB_PATH = DATA_DIR / "embeddings.npy"


@lru_cache(maxsize=1)
def _load() -> tuple[list[dict], np.ndarray]:
    if not CHUNKS_PATH.exists() or not EMB_PATH.exists():
        raise FileNotFoundError(
            "Corpus RAG lipsă. Rulează: python -m rag.ingest"
        )
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    matrix = np.load(EMB_PATH)
    if len(chunks) != matrix.shape[0]:
        raise RuntimeError("chunks.json și embeddings.npy nu au aceeași lungime")
    # normalize rows for cosine via dot product
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms
    return chunks, matrix


def _embed_query(query: str) -> np.ndarray:
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vec = np.asarray(emb.embed_query(query), dtype=np.float32)
    n = np.linalg.norm(vec)
    if n > 0:
        vec = vec / n
    return vec


def retrieve(
    query: str,
    *,
    destination: Optional[str] = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """
    Caută chunk-uri relevante.
    `destination` poate fi cheie canonică (barcelona) sau text liber (Barcelona).
    """
    chunks, matrix = _load()
    dest_key = normalize_destination(destination) if destination else None
    if destination and not dest_key:
        # încearcă match pe destination_title
        dlow = destination.strip().lower()
        for k, meta in DESTINATIONS.items():
            if meta["title"].lower() == dlow:
                dest_key = k
                break

    indices = list(range(len(chunks)))
    if dest_key:
        indices = [i for i in indices if chunks[i].get("destination") == dest_key]

    if not indices:
        return []

    q = _embed_query(query)
    sub = matrix[indices]
    scores = sub @ q
    order = np.argsort(-scores)[:top_k]
    results: list[dict[str, Any]] = []
    for rank in order:
        i = indices[int(rank)]
        c = dict(chunks[i])
        c["score"] = float(scores[int(rank)])
        results.append(c)
    return results


def format_context(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return (
            "Nu am găsit pasaje relevante în corpusul Wikivoyage pentru această "
            "întrebare/destinație. Recunoaște limita corpusului; nu inventa detalii."
        )
    blocks: list[str] = []
    for i, h in enumerate(hits, 1):
        blocks.append(
            f"[{i}] {h.get('destination_title')} / {h.get('section')}\n"
            f"Source: {h.get('source_name')} ({h.get('license')}) — {h.get('source_url')}\n"
            f"{h.get('text')}"
        )
    return "\n\n".join(blocks)


def citation_footer(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return ""
    seen: list[str] = []
    for h in hits:
        url = h.get("source_url") or ""
        name = h.get("source_name") or "Wikivoyage"
        line = f"- {name} — {url} (CC BY-SA)"
        if line not in seen:
            seen.append(line)
    return "Surse:\n" + "\n".join(seen)
