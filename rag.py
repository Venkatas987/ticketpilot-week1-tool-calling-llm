"""Week 3 RAG Module — Policy Knowledge Base Chunking, Cached Embeddings & Retrieval.

Uses the official Google Gen AI SDK (`gemini-embedding-001`) with a local JSON
vector cache keyed by SHA-256 hash of each chunk so re-runs never re-embed
unchanged policy documents.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from google import genai

PROJECT_DIR = Path(__file__).resolve().parent
POLICIES_DIR = PROJECT_DIR / "policies"
CACHE_PATH = PROJECT_DIR / "policy_embeddings_cache.json"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"


def chunk_text(
    text: str,
    source: str,
    max_words: int = 220,
    overlap_words: int = 40,
) -> list[dict[str, str]]:
    """Split a policy document into focused citable chunks.

    Each numbered policy section/paragraph is emitted as its own chunk when
    concise (under max_words) so semantic retrieval pinpoints exact rules
    (e.g., 14-day return window vs 5-day delay refund) without dilution.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[dict[str, str]] = []

    def _append(body: str) -> None:
        clean = body.strip()
        if not clean:
            return
        chunks.append(
            {
                "chunk_id": f"{source}#chunk-{len(chunks)}",
                "source": source,
                "hash": hashlib.sha256(clean.encode("utf-8")).hexdigest(),
                "text": clean,
            }
        )

    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            _append(para)
        else:
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                _append(" ".join(words[start : start + max_words]))

    return chunks


def load_policy_chunks(policies_dir: Path = POLICIES_DIR) -> list[dict[str, str]]:
    """Read and chunk all .txt policy files from the policies/ directory."""
    all_chunks: list[dict[str, str]] = []
    for path in sorted(policies_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_text(raw, source=path.name))
    return all_chunks


def _load_cache(cache_path: Path = CACHE_PATH) -> dict[str, list[float]]:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: dict[str, list[float]], cache_path: Path = CACHE_PATH) -> None:
    cache_path.write_text(json.dumps(cache), encoding="utf-8")


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class PolicyRetriever:
    """Lazy, hash-cached cosine-similarity retriever over policy .txt docs."""

    def __init__(
        self,
        client: genai.Client,
        embed_model: str = DEFAULT_EMBED_MODEL,
        policies_dir: Path = POLICIES_DIR,
        cache_path: Path = CACHE_PATH,
    ) -> None:
        self.client = client
        self.embed_model = embed_model
        self.policies_dir = policies_dir
        self.cache_path = cache_path
        self.chunks: list[dict[str, str]] = []
        self.vectors: list[list[float]] = []
        self.last_build_stats: dict[str, int] = {"cache_hits": 0, "api_embeds": 0, "total_chunks": 0}
        self._initialized = False

    def ensure_index(self) -> dict[str, int]:
        """Load policy chunks and embed only chunks missing from the hash cache."""
        if self._initialized:
            return self.last_build_stats

        self.chunks = load_policy_chunks(self.policies_dir)
        cache = _load_cache(self.cache_path)
        cache_hits = 0
        api_embeds = 0
        dirty = False
        self.vectors = []

        for chunk in self.chunks:
            h = chunk["hash"]
            if h in cache:
                self.vectors.append(cache[h])
                cache_hits += 1
            else:
                res = self.client.models.embed_content(
                    model=self.embed_model,
                    contents=chunk["text"],
                )
                vec = list(res.embeddings[0].values)
                cache[h] = vec
                self.vectors.append(vec)
                api_embeds += 1
                dirty = True

        if dirty:
            _save_cache(cache, self.cache_path)

        self.last_build_stats = {
            "cache_hits": cache_hits,
            "api_embeds": api_embeds,
            "total_chunks": len(self.chunks),
        }
        self._initialized = True
        return self.last_build_stats

    def search_policy_docs(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Search policy documents using cosine similarity and return top chunks."""
        if not isinstance(query, str) or not query.strip():
            return {"found": False, "error": "Query cannot be empty.", "chunks": []}

        top_k = max(1, min(int(top_k or 3), 5))
        stats = self.ensure_index()

        q_res = self.client.models.embed_content(
            model=self.embed_model,
            contents=query.strip(),
        )
        q_vec = list(q_res.embeddings[0].values)

        scored: list[tuple[float, dict[str, str]]] = []
        for chunk, vec in zip(self.chunks, self.vectors):
            sim = _cosine_similarity(q_vec, vec)
            scored.append((sim, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_matches = scored[:top_k]

        results = [
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "score": round(score, 4),
                "text": chunk["text"],
            }
            for score, chunk in top_matches
        ]

        return {
            "found": bool(results),
            "query": query.strip(),
            "top_k": top_k,
            "cache_hits": stats["cache_hits"],
            "api_embeds": stats["api_embeds"],
            "chunks": results,
        }


def run_sensitivity_test() -> None:
    """Stretch goal: compare top_k=1 vs top_k=3 retrieval on 3 tricky tickets."""
    from config import load_config

    cfg = load_config()
    client = genai.Client(api_key=cfg.api_key)
    retriever = PolicyRetriever(client=client)
    stats = retriever.ensure_index()
    print(f"Index ready: {stats}")

    tricky_queries = [
        "My delayed order E202 hasn't arrived and I missed the courier — can I get a refund or reshipment?",
        "I was charged twice on my card and want to return opened headphones missing a cable.",
        "Do you offer student discounts or cryptocurrency refunds?",
    ]

    for q in tricky_queries:
        print("\n" + "=" * 72)
        print(f"QUERY: {q}")
        for k in (1, 3):
            res = retriever.search_policy_docs(q, top_k=k)
            ids = [f"{c['chunk_id']} ({c['score']:.3f})" for c in res["chunks"]]
            print(f"  top_k={k}: {ids}")


if __name__ == "__main__":
    run_sensitivity_test()
