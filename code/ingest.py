"""Build per-domain BM25 + dense indices over the support corpora.

Outputs (all under code/.cache/indices/):
  chunks_<domain>.pkl        — list[Chunk]
  bm25_<domain>.pkl          — BM25Okapi instance
  dense_<domain>.npy         — float32 [N, 384] embeddings (MiniLM)
"""
from __future__ import annotations
import os
import re
import pickle
import argparse
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from .chunker import walk_corpus
from .schemas import Chunk
from .cache import get as cache_get, put as cache_put

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
CACHE = Path(__file__).parent / ".cache" / "indices"
CACHE.mkdir(parents=True, exist_ok=True)
DOMAINS = ("hackerrank", "claude", "visa")

# Local model name (downloads to HF cache on first use)
EMBED_MODEL = "all-MiniLM-L6-v2"

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def _embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(EMBED_MODEL)
    arr = m.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True,
                   normalize_embeddings=True)
    return arr.astype(np.float32)


def _get_gemini_client():
    from google import genai
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    return genai.Client(api_key=api_key)


def _generate_context_gemini(chunk_text: str, parent_doc_text: str) -> str:
    """Generate a situating context sentence using Gemini Flash and disk-cache it."""
    # Use disk cache to avoid duplicate API calls
    payload = {
        "task": "contextual_retrieval",
        "chunk": chunk_text,
        "parent": parent_doc_text[:10000]  # truncate to prevent excessive costs/tokens
    }
    hit = cache_get(payload)
    if hit:
        return hit.get("context", "")

    client = _get_gemini_client()
    prompt = (
        "You are an assistant that situates a document chunk within its parent document. "
        "Provide a 1-sentence context statement explaining how this chunk fits in. "
        "Output ONLY the 1-sentence statement, nothing else.\n\n"
        f"PARENT DOCUMENT:\n{parent_doc_text}\n\n"
        f"CHUNK:\n{chunk_text}\n\n"
        "Context statement:"
    )
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"temperature": 0.0, "max_output_tokens": 100}
        )
        context = (response.text or "").strip()
        cache_put(payload, {"context": context})
        return context
    except Exception as e:
        print(f"Contextual generation failed: {e}")
        return ""


def _build_one(domain: str, contextual: bool = False) -> int:
    print(f"=== Ingesting {domain} (contextual={contextual}) ===")
    root = DATA_ROOT / domain
    if not root.exists():
        print(f"  missing {root}, skipping")
        return 0
    chunks = list(walk_corpus(root, domain))
    print(f"  chunks: {len(chunks)}")
    if not chunks:
        return 0

    if contextual:
        print("Generating contextual segments using Gemini...")
        parent_docs = {}
        for ch in chunks:
            if ch.source_path not in parent_docs:
                p = root / ch.source_path
                parent_docs[ch.source_path] = p.read_text(encoding="utf-8", errors="ignore")
        
        for ch in tqdm(chunks, desc=f"contextualize {domain}"):
            parent_text = parent_docs.get(ch.source_path, "")
            context = _generate_context_gemini(ch.text, parent_text)
            if context:
                new_text = f"{context}\n\n{ch.text}"
                # dataclass is frozen; bypass using object.__setattr__
                object.__setattr__(ch, 'text', new_text)

    # BM25
    tokenized = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    # Dense
    texts = [c.text for c in chunks]
    dense = _embed(texts)

    (CACHE / f"chunks_{domain}.pkl").write_bytes(pickle.dumps(chunks))
    (CACHE / f"bm25_{domain}.pkl").write_bytes(pickle.dumps(bm25))
    np.save(CACHE / f"dense_{domain}.npy", dense)
    print(f"  saved indices for {domain}")
    return len(chunks)


def main(domains: list[str] | None = None, contextual: bool = False) -> None:
    domains = domains or list(DOMAINS)
    total = 0
    for d in domains:
        total += _build_one(d, contextual)
    print(f"\nTotal chunks: {total}")
    print(f"Indices in: {CACHE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", nargs="*", default=None,
                    help="Subset of domains to ingest (default: all)")
    ap.add_argument("--contextual", action="store_true",
                    help="Prepend a 1-sentence context using Gemini Flash to each chunk")
    a = ap.parse_args()
    main(a.domain, a.contextual)
