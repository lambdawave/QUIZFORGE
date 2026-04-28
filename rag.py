"""
rag.py — chunk the notes file, embed the chunks, retrieve by similarity.

Chunking strategy: paragraph-level, tagged with the parent topic (section).
The notes file is already organized into 10 numbered sections of 4-7
paragraphs each, and each paragraph is one self-contained idea (definition,
example, contrast, list...). Paragraph chunks therefore give us:

  - retrieval precision  — searching for "K-means" pulls just the K-means
                           paragraph, not the whole unsupervised section
  - sufficient context   — each paragraph is a complete thought, so the LLM
                           can ground a question in it without ambiguity
  - cheap topic tagging  — every paragraph inherits its section number, which
                           is exactly the granularity at which performance
                           tracking and adaptive difficulty operate

See DECISIONS.md §1 for the chunk-size tradeoff write-up.

Embeddings are cached on disk keyed by a hash of the notes file content +
chunking-strategy version, so we re-embed only when notes change.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass, asdict
from typing import List, Tuple

from notes import parse_notes

# Bumped if the chunking algorithm changes — invalidates the embedding cache.
CHUNK_STRATEGY_VERSION = 1
EMBED_CACHE_PATH = ".embeddings_cache.json"


@dataclass
class Chunk:
    chunk_id: int
    text: str
    topic_num: int
    topic_title: str
    paragraph_idx: int  # 0-based index of paragraph within the topic


def chunk_notes(notes_path: str) -> List[Chunk]:
    topics = parse_notes(notes_path)
    chunks: List[Chunk] = []
    cid = 0
    for topic in topics:
        for i, para in enumerate(topic.paragraphs):
            chunks.append(Chunk(
                chunk_id=cid,
                text=para,
                topic_num=topic.number,
                topic_title=topic.title,
                paragraph_idx=i,
            ))
            cid += 1
    return chunks


def _hash_notes(notes_path: str) -> str:
    with open(notes_path, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    return f"{h}-v{CHUNK_STRATEGY_VERSION}"


def _load_cache(notes_hash: str):
    if not os.path.exists(EMBED_CACHE_PATH):
        return None
    try:
        with open(EMBED_CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if cache.get("notes_hash") != notes_hash:
        return None
    return cache


def _save_cache(notes_hash: str, chunks: List[Chunk], embeddings: List[List[float]]):
    payload = {
        "notes_hash": notes_hash,
        "chunks": [asdict(c) for c in chunks],
        "embeddings": embeddings,
    }
    with open(EMBED_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)


class VectorStore:
    """In-memory vector store with cosine similarity search.

    Avoids pulling in FAISS / Chroma; for ~50 chunks the brute-force cosine
    search is essentially free (microseconds per query). DECISIONS.md §1 calls
    out the upgrade path if notes ever grow large.
    """

    def __init__(self, chunks: List[Chunk], embeddings: List[List[float]]):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        self.chunks = chunks
        self.embeddings = embeddings
        # Pre-normalise so search is just a dot product.
        self._norms = [self._l2(e) for e in embeddings]

    @staticmethod
    def _l2(v: List[float]) -> float:
        return math.sqrt(sum(x * x for x in v)) or 1.0

    @staticmethod
    def _dot(a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def search(self, query_embedding: List[float], k: int = 3) -> List[Tuple[Chunk, float]]:
        qn = self._l2(query_embedding)
        scored = []
        for i, emb in enumerate(self.embeddings):
            sim = self._dot(query_embedding, emb) / (qn * self._norms[i])
            scored.append((i, sim))
        scored.sort(key=lambda x: -x[1])
        return [(self.chunks[i], sim) for i, sim in scored[:k]]

    def chunks_for_topic(self, topic_num: int) -> List[Chunk]:
        return [c for c in self.chunks if c.topic_num == topic_num]


def build_store(notes_path: str, *, force_reembed: bool = False, verbose: bool = True) -> VectorStore:
    """Top-level factory: parse → chunk → embed (cached) → return VectorStore."""
    chunks = chunk_notes(notes_path)
    notes_hash = _hash_notes(notes_path)

    cache = None if force_reembed else _load_cache(notes_hash)
    if cache and len(cache["chunks"]) == len(chunks):
        if verbose:
            print(f"  Loaded {len(chunks)} chunk embeddings from cache.")
        return VectorStore(chunks, cache["embeddings"])

    if verbose:
        print(f"  Embedding {len(chunks)} chunks (one-time cost)...")
    # Lazy import so a missing openai install fails only when an LLM call is made.
    from llm import embed_texts
    embeddings = embed_texts([c.text for c in chunks])
    _save_cache(notes_hash, chunks, embeddings)
    return VectorStore(chunks, embeddings)


def retrieve_for_topic(store: VectorStore, topic_num: int, *, k: int = 3,
                       extra_query: str = "") -> List[Chunk]:
    """Pull the most relevant chunks for a topic. We use the topic title (and
    optional extra query terms) as the search query so we get the most
    informative paragraphs first; falls back to all chunks for the topic if
    there are fewer than k.

    The result is restricted to chunks that belong to the requested topic —
    this keeps each generated question pinned to its declared topic, which is
    what performance tracking and adaptive difficulty rely on.
    """
    topic_chunks = store.chunks_for_topic(topic_num)
    if not topic_chunks:
        return []
    if len(topic_chunks) <= k:
        return topic_chunks

    title = topic_chunks[0].topic_title
    query = f"{title}. {extra_query}".strip()
    from llm import embed_texts
    [qemb] = embed_texts([query])

    # Score only this topic's chunks (avoid bleed across topics).
    scored = []
    for c in topic_chunks:
        emb = store.embeddings[c.chunk_id]
        n = store._norms[c.chunk_id]
        qn = VectorStore._l2(qemb)
        sim = VectorStore._dot(qemb, emb) / (qn * n)
        scored.append((c, sim))
    scored.sort(key=lambda x: -x[1])
    return [c for c, _ in scored[:k]]
