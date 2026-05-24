"""Markdown-aware chunker with header-path metadata.

Splits documents on header boundaries (`# `, `## `, `### `), then on paragraphs.
Targets 200-500 tokens (4-char proxy) with 50-token overlap. Each chunk carries
the header path used as `product_area` candidate by the decider.
"""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schemas import Chunk


_HEADER_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
_PARA_RE = re.compile(r"\n\s*\n")
TARGET_TOKENS = 350
MIN_TOKENS = 50
MAX_TOKENS = 600
OVERLAP_TOKENS = 50


def _approx_tokens(text: str) -> int:
    # Rough: 1 token ≈ 4 chars (works well enough for chunk-size budgeting)
    return max(1, len(text) // 4)


def _chunk_id(source_path: str, idx: int, text: str) -> str:
    h = hashlib.sha1(f"{source_path}|{idx}|{text[:64]}".encode("utf-8")).hexdigest()[:12]
    return h


def _split_by_headers(text: str) -> list[tuple[list[str], str]]:
    """Returns [(header_stack, section_body), ...] segmenting by H1-H4."""
    sections: list[tuple[list[str], str]] = []
    stack: list[str] = []  # current header path

    last_end = 0
    last_stack = list(stack)
    for m in _HEADER_RE.finditer(text):
        # Emit prior segment
        body = text[last_end:m.start()]
        if body.strip():
            sections.append((list(last_stack), body))
        level = len(m.group(1))
        title = m.group(2).strip()
        # Truncate stack to depth (level - 1), then push new header
        stack = stack[: max(0, level - 1)] + [title]
        last_stack = list(stack)
        last_end = m.end()
    # Tail
    tail = text[last_end:]
    if tail.strip():
        sections.append((list(last_stack), tail))
    if not sections:
        sections.append(([], text))
    return sections


def _split_by_paragraphs(body: str) -> list[str]:
    paras = _PARA_RE.split(body.strip())
    return [p.strip() for p in paras if p.strip()]


def _pack_paragraphs(paras: list[str]) -> list[str]:
    """Pack paragraphs into chunks targeting TARGET_TOKENS, with overlap."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for p in paras:
        ptok = _approx_tokens(p)
        if cur and cur_tok + ptok > MAX_TOKENS:
            chunks.append("\n\n".join(cur))
            # Overlap: keep tail paragraphs whose summed tokens ~OVERLAP
            overlap: list[str] = []
            otok = 0
            for x in reversed(cur):
                otok += _approx_tokens(x)
                overlap.insert(0, x)
                if otok >= OVERLAP_TOKENS:
                    break
            cur = list(overlap)
            cur_tok = sum(_approx_tokens(x) for x in cur)
        cur.append(p)
        cur_tok += ptok
        if cur_tok >= TARGET_TOKENS and len(cur) >= 2:
            chunks.append("\n\n".join(cur))
            overlap = []
            otok = 0
            for x in reversed(cur):
                otok += _approx_tokens(x)
                overlap.insert(0, x)
                if otok >= OVERLAP_TOKENS:
                    break
            cur = list(overlap)
            cur_tok = sum(_approx_tokens(x) for x in cur)
    if cur and _approx_tokens("\n\n".join(cur)) >= MIN_TOKENS:
        chunks.append("\n\n".join(cur))
    return chunks


def chunk_markdown(text: str, source_path: str, domain_root: str = "") -> list[Chunk]:
    """Split a markdown document into Chunks. Carries header path metadata."""
    chunks: list[Chunk] = []
    sections = _split_by_headers(text)
    for stack, body in sections:
        paras = _split_by_paragraphs(body)
        if not paras:
            continue
        # Header path string
        prefix = [domain_root] if domain_root else []
        header_path = " > ".join(prefix + stack) if (prefix or stack) else "root"
        # Pack into size-bounded chunks
        for i, packed in enumerate(_pack_paragraphs(paras)):
            cid = _chunk_id(source_path, len(chunks), packed)
            chunks.append(Chunk(
                text=packed,
                source_path=source_path,
                header_path=header_path,
                chunk_id=cid,
                ))
    # Tiny fallback: if a doc is shorter than MIN_TOKENS, keep the whole thing as one chunk
    if not chunks and text.strip():
        cid = _chunk_id(source_path, 0, text)
        chunks.append(Chunk(
            text=text.strip(),
            source_path=source_path,
            header_path=domain_root or "root",
            chunk_id=cid,
            ))
    return chunks


def walk_corpus(root: Path, domain: str) -> Iterable[Chunk]:
    """Yield all chunks under a corpus subtree (e.g. data/hackerrank)."""
    domain_label = domain.capitalize()
    for path in sorted(root.rglob("*.md")):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = str(path.relative_to(root))
        # Use folder structure as initial header path baseline
        folders = list(path.relative_to(root).parts[:-1])
        domain_root = " > ".join([domain_label] + folders) if folders else domain_label
        yield from chunk_markdown(text, source_path=rel, domain_root=domain_root)
