"""Stage 2 — Retrieve. Hybrid BM25 + dense + cross-encoder rerank.

`Retriever` is constructed once, indexes loaded lazily per domain. Queries
return top-5 RetrievedChunk by default.
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np

from .chunker import walk_corpus
from .ingest import CACHE, EMBED_MODEL, tokenize, DOMAINS
from .schemas import Chunk, RetrievedChunk, Domain


def _rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. rankings[i] is a list of doc IDs sorted by rank."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: -x[1])


class Retriever:
    def __init__(self, cache_dir: Path = CACHE, use_dense: bool = True,
                 use_rerank: bool = True, embed_model: str = EMBED_MODEL):
        self.cache_dir = cache_dir
        self.use_dense = use_dense
        self.use_rerank = use_rerank
        self.embed_model_name = embed_model
        self._chunks: dict[str, list[Chunk]] = {}
        self._bm25: dict[str, object] = {}
        self._dense: dict[str, np.ndarray] = {}
        self._embed_model = None
        self._reranker = None

    # ---- Lazy loaders ---- #
    def _load_domain(self, domain: str) -> bool:
        if domain in self._chunks:
            return True
        cpath = self.cache_dir / f"chunks_{domain}.pkl"
        if not cpath.exists():
            return False
        self._chunks[domain] = pickle.loads(cpath.read_bytes())
        self._bm25[domain] = pickle.loads((self.cache_dir / f"bm25_{domain}.pkl").read_bytes())
        if self.use_dense:
            arr_path = self.cache_dir / f"dense_{domain}.npy"
            if arr_path.exists():
                self._dense[domain] = np.load(arr_path)
        return True

    def _embedder(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            self._embed_model = SentenceTransformer(self.embed_model_name)
        return self._embed_model

    def _rerank_model(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
        return self._reranker

    # ---- Public API ---- #
    def domains_available(self) -> list[str]:
        out = []
        for d in DOMAINS:
            if (self.cache_dir / f"chunks_{d}.pkl").exists():
                out.append(d)
        return out

    def retrieve(self, query: str, domain: Domain, top_k: int = 5,
                 fanout: int = 60, mid: int = 40) -> list[RetrievedChunk]:
        """Hybrid retrieval. domain='none_inferable' triggers cross-domain fusion."""
        targets = self._target_domains(domain)
        if not targets:
            return []

        # Aggregate candidates from each domain
        global_chunks: list[Chunk] = []
        global_origin_index: list[tuple[str, int]] = []  # (domain, local_idx)
        for d in targets:
            if not self._load_domain(d):
                continue
            for i, ch in enumerate(self._chunks[d]):
                global_origin_index.append((d, i))
                global_chunks.append(ch)
        if not global_chunks:
            return []

        # ---- BM25 ranking across all targets (concat scores) ---- #
        bm25_scores = np.zeros(len(global_chunks), dtype=np.float32)
        offset = 0
        q_tok = tokenize(query)
        for d in targets:
            if d not in self._chunks:
                continue
            local = self._bm25[d].get_scores(q_tok)  # type: ignore[attr-defined]
            n = len(local)
            bm25_scores[offset: offset + n] = local
            offset += n
        bm25_top = np.argsort(-bm25_scores)[:fanout].tolist()

        # ---- Dense ranking ---- #
        dense_top: list[int] = []
        if self.use_dense:
            try:
                qv = self._embedder().encode([query], normalize_embeddings=True,
                                             convert_to_numpy=True).astype(np.float32)[0]
                # Stack matching dense matrices
                blocks = []
                offsets = []
                offset = 0
                for d in targets:
                    if d in self._dense:
                        blocks.append(self._dense[d])
                        offsets.append(offset)
                        offset += self._dense[d].shape[0]
                if blocks:
                    M = np.concatenate(blocks, axis=0)
                    sims = M @ qv  # cosine since normalized
                    dense_top = np.argsort(-sims)[:fanout].tolist()
            except Exception as e:
                # Fail open to BM25 only
                print(f"[retriever] dense disabled: {e}")
                dense_top = []

        # ---- RRF fusion ---- #
        if dense_top:
            fused = _rrf([bm25_top, dense_top], k=60)
        else:
            fused = [(idx, 1.0 / (60 + i)) for i, idx in enumerate(bm25_top)]
        candidates = [global_chunks[idx] for idx, _ in fused[:mid]]

        # ---- Cross-encoder rerank ---- #
        if self.use_rerank and candidates:
            try:
                pairs = [(query, c.text[:1500]) for c in candidates]
                ce_scores = list(self._rerank_model().predict(pairs))
                
                # Path-based query-dependent boosting: penalize integrations if not mentioned
                query_lower = query.lower()
                has_integration_kw = any(kw in query_lower for kw in [
                    "integration", "ats", "workday", "ashby", "jobvite", 
                    "brassring", "greenhouse", "applicant tracking", "kenexa"
                ])
                if not has_integration_kw:
                    for idx, c in enumerate(candidates):
                        path_lower = c.header_path.lower()
                        src_lower = c.source_path.lower()
                        if "integrations" in path_lower or "integrations" in src_lower:
                            ce_scores[idx] -= 3.0  # Apply a significant penalty to logit

                # Query-dependent boosting for conversation deletion
                if "delete" in query_lower and any(w in query_lower for w in ["chat", "conversation", "history"]):
                    for idx, c in enumerate(candidates):
                        path_lower = c.header_path.lower()
                        src_lower = c.source_path.lower()
                        if "delete" in path_lower or "delete" in src_lower or "remove" in path_lower or "remove" in src_lower:
                            ce_scores[idx] += 3.5  # Apply a boost to logit

                ranked = sorted(zip(candidates, ce_scores), key=lambda x: -x[1])[:top_k]
                # Normalize cross-encoder scores to 0..1 via sigmoid for thresholding
                def _sig(x: float) -> float:
                    import math
                    return 1.0 / (1.0 + math.exp(-x))
                return [
                    RetrievedChunk(chunk=c, score=float(_sig(s)), rank=i)
                    for i, (c, s) in enumerate(ranked)
                ]
            except Exception as e:
                print(f"[retriever] rerank failed, falling back to RRF: {e}")

        # Fallback: RRF order, top_k
        out: list[RetrievedChunk] = []
        for i, (idx, sc) in enumerate(fused[:top_k]):
            out.append(RetrievedChunk(chunk=global_chunks[idx], score=float(sc), rank=i))
        return out

    def _target_domains(self, domain: Domain) -> list[str]:
        if domain == "none_inferable":
            return self.domains_available()
        return [domain] if (self.cache_dir / f"chunks_{domain}.pkl").exists() else []
