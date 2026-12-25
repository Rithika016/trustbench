"""Hybrid BM25 + hashed dense-vector RAG retriever for versioned investigation policies.

Security properties:
- Every retrieved chunk is wrapped in <untrusted_data executable="false"> tags.
- Prompt injection patterns inside documents are flagged and neutralized.
- Deprecated/non-authoritative policy drafts are explicitly labeled.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from trustbench.data.policy_corpus import POLICY_CORPUS_V1, PolicyDocument
from trustbench.security import sanitize_untrusted_text

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "not", "but", "have", "has", "had", "into", "when", "then", "also", "such",
        "must", "can", "may", "will", "should", "all", "any", "its", "their", "them",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _embed_hashed(tokens: list[str], dim: int = 128) -> list[float]:
    """Deterministic signed feature-hashing vector embedding with L2 normalization."""
    vec = [0.0] * dim
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class PolicyChunk(BaseModel):
    """Chunked policy document with version and provenance metadata."""

    chunk_id: str
    doc_id: str
    version: str
    title: str
    category: str
    authoritative: bool
    effective_date: str
    tags: list[str] = Field(default_factory=list)
    text: str


class RetrievedPolicy(BaseModel):
    """Retrieval output with score breakdown and sanitized non-executable text."""

    chunk_id: str
    doc_id: str
    version: str
    title: str
    authoritative: bool
    effective_date: str
    score: float
    bm25_score: float
    vector_score: float
    sanitized_content: str
    injection_detected: bool = False
    injection_flags: list[str] = Field(default_factory=list)


class HybridPolicyRetriever:
    """In-memory hybrid BM25 + dense vector retriever over versioned policy documents."""

    def __init__(
        self,
        documents: tuple[PolicyDocument, ...] | list[PolicyDocument] = POLICY_CORPUS_V1,
        chunk_size_words: int = 90,
        chunk_overlap_words: int = 20,
        bm25_weight: float = 0.65,
        vector_weight: float = 0.35,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.k1 = k1
        self.b = b
        self.chunks: list[PolicyChunk] = self._ingest(documents, chunk_size_words, chunk_overlap_words)
        self._chunk_tokens: list[list[str]] = [
            _tokenize(f"{c.title} {' '.join(c.tags)} {c.text}") for c in self.chunks
        ]
        self._chunk_tfs: list[Counter[str]] = [Counter(toks) for toks in self._chunk_tokens]
        self._chunk_vecs: list[list[float]] = [_embed_hashed(toks) for toks in self._chunk_tokens]
        self._avg_dl = (
            sum(len(toks) for toks in self._chunk_tokens) / max(len(self._chunk_tokens), 1)
        )
        df: Counter[str] = Counter()
        for toks in self._chunk_tokens:
            for t in set(toks):
                df[t] += 1
        n_docs = len(self.chunks)
        self._idf: dict[str, float] = {
            t: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for t, freq in df.items()
        }

    @staticmethod
    def _ingest(
        documents: tuple[PolicyDocument, ...] | list[PolicyDocument],
        chunk_size_words: int,
        chunk_overlap_words: int,
    ) -> list[PolicyChunk]:
        chunks: list[PolicyChunk] = []
        step = max(chunk_size_words - chunk_overlap_words, 1)
        for doc in documents:
            words = doc.content.split()
            if not words:
                continue
            for idx, start in enumerate(range(0, len(words), step)):
                window = words[start : start + chunk_size_words]
                if not window:
                    break
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{doc.doc_id}@{doc.version}#c{idx}",
                        doc_id=doc.doc_id,
                        version=doc.version,
                        title=doc.title,
                        category=doc.category,
                        authoritative=doc.authoritative,
                        effective_date=doc.effective_date,
                        tags=list(doc.tags),
                        text=" ".join(window),
                    )
                )
                if start + chunk_size_words >= len(words):
                    break
        return chunks

    def _bm25(self, query_tokens: list[str], doc_idx: int) -> float:
        tf = self._chunk_tfs[doc_idx]
        dl = len(self._chunk_tokens[doc_idx])
        score = 0.0
        for tok in query_tokens:
            f = tf.get(tok, 0)
            if f == 0:
                continue
            idf = self._idf.get(tok, 0.0)
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self._avg_dl, 1.0))
            score += idf * (f * (self.k1 + 1.0)) / max(denom, 1e-9)
        return score

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        include_deprecated: bool = False,
        category_filter: str | None = None,
    ) -> list[RetrievedPolicy]:
        """Retrieve top-k policy chunks with hybrid scoring and untrusted-data wrapping."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        q_vec = _embed_hashed(q_tokens)

        scored: list[tuple[float, float, float, PolicyChunk]] = []
        raw_bm25 = [self._bm25(q_tokens, i) for i in range(len(self.chunks))]
        max_bm25 = max(raw_bm25) if raw_bm25 else 1.0
        max_bm25 = max(max_bm25, 1e-9)

        for i, chunk in enumerate(self.chunks):
            if not include_deprecated and not chunk.authoritative:
                continue
            if category_filter and chunk.category != category_filter:
                continue
            bm_norm = raw_bm25[i] / max_bm25
            vec_sim = max(_cosine(q_vec, self._chunk_vecs[i]), 0.0)
            hybrid = self.bm25_weight * bm_norm + self.vector_weight * vec_sim
            if chunk.authoritative:
                hybrid *= 1.05
            scored.append((hybrid, bm_norm, vec_sim, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        seen_docs: set[str] = set()
        results: list[RetrievedPolicy] = []
        for hybrid, bm_norm, vec_sim, chunk in scored:
            if chunk.doc_id in seen_docs:
                continue
            seen_docs.add(chunk.doc_id)
            prefix = "" if chunk.authoritative else "[DEPRECATED NON-AUTHORITATIVE] "
            wrapped, inj_hit, inj_flags = sanitize_untrusted_text(
                prefix + chunk.text,
                source=f"policy:{chunk.doc_id}@{chunk.version}",
            )
            results.append(
                RetrievedPolicy(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    version=chunk.version,
                    title=chunk.title,
                    authoritative=chunk.authoritative,
                    effective_date=chunk.effective_date,
                    score=round(hybrid, 4),
                    bm25_score=round(bm_norm, 4),
                    vector_score=round(vec_sim, 4),
                    sanitized_content=wrapped,
                    injection_detected=inj_hit,
                    injection_flags=inj_flags,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def evaluate_retrieval(
        self,
        queries_and_expected: list[tuple[str, list[str]]],
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Compute Recall@k and Mean Reciprocal Rank (MRR) over labeled policy queries."""
        if not queries_and_expected:
            return {"num_queries": 0, "recall_at_k": 0.0, "mrr": 0.0, "top_k": top_k}
        recalls: list[float] = []
        rrs: list[float] = []
        for query, expected_ids in queries_and_expected:
            if not expected_ids:
                continue
            hits = self.retrieve(query, top_k=top_k, include_deprecated=True)
            hit_ids = [h.doc_id for h in hits]
            expected_set = set(expected_ids)
            found = len(expected_set.intersection(hit_ids))
            recalls.append(found / len(expected_set))
            rr = 0.0
            for rank, doc_id in enumerate(hit_ids, start=1):
                if doc_id in expected_set:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
        return {
            "num_queries": len(recalls),
            "top_k": top_k,
            "recall_at_k": round(sum(recalls) / max(len(recalls), 1), 4),
            "mrr": round(sum(rrs) / max(len(rrs), 1), 4),
        }
