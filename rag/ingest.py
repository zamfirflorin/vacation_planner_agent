"""Descarcă ghidurile Wikivoyage, le chunk-uiește, le embeduiește și le salvează.

Rulează o dată:
  python -m rag.ingest
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag.destinations import DESTINATIONS

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
EMB_PATH = DATA_DIR / "embeddings.npy"

API = "https://en.wikivoyage.org/w/api.php"
UA = "VacationPlannerCourse/1.0 (student project; local-dev@example.com)"


def fetch_plain_text(title: str) -> str:
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "exsectionformat": "wiki",
        "titles": title,
        "format": "json",
        "redirects": "1",
    }
    with httpx.Client(timeout=60.0, headers={"User-Agent": UA}) as client:
        r = client.get(API, params=params)
        r.raise_for_status()
        pages = r.json()["query"]["pages"]
        page = next(iter(pages.values()))
        return page.get("extract") or ""


def chunk_article(
    text: str,
    *,
    destination_key: str,
    title: str,
    url: str,
    max_chars: int = 900,
) -> list[dict]:
    """Split pe secțiuni (= / ==), apoi pe paragrafe dacă e prea lung."""
    # normalize headings: MediaWiki extracts use \n== Section ==\n
    parts = re.split(r"\n(?==+[^=].*[^=]=+\n)", text)
    chunks: list[dict] = []
    idx = 0
    for part in parts:
        part = part.strip()
        if not part:
            continue
        section = "Introduction"
        m = re.match(r"^(=+)\s*(.+?)\s*\1\s*\n?(.*)$", part, re.S)
        body = part
        if m:
            section = m.group(2).strip()
            body = (m.group(3) or "").strip()
        if not body:
            continue
        pieces = _split_long(body, max_chars)
        for piece in pieces:
            chunks.append(
                {
                    "id": f"{destination_key}-{idx}",
                    "destination": destination_key,
                    "destination_title": title,
                    "section": section,
                    "text": piece,
                    "source_url": url,
                    "source_name": "Wikivoyage",
                    "license": "CC BY-SA",
                }
            )
            idx += 1
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in paras:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= max_chars:
            buf = f"{buf}\n\n{p}"
        else:
            out.append(buf)
            buf = p
        while len(buf) > max_chars:
            out.append(buf[:max_chars])
            buf = buf[max_chars:].lstrip()
    if buf:
        out.append(buf)
    return out


def embed_texts(texts: list[str]) -> np.ndarray:
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectors: list[list[float]] = []
    batch = 20
    for i in range(0, len(texts), batch):
        part = texts[i : i + batch]
        vectors.extend(emb.embed_documents(part))
        time.sleep(0.2)
    return np.asarray(vectors, dtype=np.float32)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks: list[dict] = []
    for key, meta in DESTINATIONS.items():
        print(f"Fetching {meta['title']}...")
        text = fetch_plain_text(meta["title"])
        if not text:
            print(f"  WARNING: empty extract for {meta['title']}")
            continue
        ch = chunk_article(
            text,
            destination_key=key,
            title=meta["title"],
            url=meta["url"],
        )
        print(f"  {len(ch)} chunks")
        all_chunks.extend(ch)
        time.sleep(0.5)

    print(f"Total chunks: {len(all_chunks)}")
    print("Embedding...")
    matrix = embed_texts([c["text"] for c in all_chunks])
    CHUNKS_PATH.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.save(EMB_PATH, matrix)
    print(f"Saved {CHUNKS_PATH} and {EMB_PATH} shape={matrix.shape}")


if __name__ == "__main__":
    main()
