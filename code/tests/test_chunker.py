"""Coverage for code/chunker.py — pure function over text."""
from __future__ import annotations
from pathlib import Path
import pytest
from code.chunker import (
    chunk_markdown, _split_by_headers, _split_by_paragraphs, _pack_paragraphs,
    _approx_tokens, _chunk_id, walk_corpus,
)


def test_approx_tokens_minimum_one():
    assert _approx_tokens("") == 1
    assert _approx_tokens("ab") == 1
    assert _approx_tokens("a" * 4000) == 1000


def test_chunk_id_is_deterministic():
    assert _chunk_id("a", 0, "hello") == _chunk_id("a", 0, "hello")
    assert _chunk_id("a", 0, "hello") != _chunk_id("a", 1, "hello")
    assert _chunk_id("a", 0, "hello") != _chunk_id("b", 0, "hello")


def test_split_by_headers_empty_text():
    s = _split_by_headers("")
    assert s == [([], "")]


def test_split_by_headers_no_headers():
    s = _split_by_headers("just a body")
    assert len(s) == 1
    assert s[0][0] == []
    assert "just a body" in s[0][1]


def test_split_by_headers_h1_h2_nesting():
    text = "# Top\n\nintro\n\n## Sub\n\nbody1\n\n## Sub2\n\nbody2"
    s = _split_by_headers(text)
    # First section should be Top intro, then Sub body1, then Sub2 body2
    assert any("intro" in body and "Top" in stack for stack, body in s)
    assert any("body1" in body and "Sub" in stack for stack, body in s)
    assert any("body2" in body and "Sub2" in stack for stack, body in s)


def test_split_by_headers_h1_resets_h2_stack():
    text = "# A\n\n## A.1\n\na1\n\n# B\n\nb"
    s = _split_by_headers(text)
    # The B section should have stack ['B'] not ['A', 'A.1', 'B']
    last = s[-1]
    assert last[0] == ["B"]
    assert "b" in last[1]


def test_split_by_paragraphs_drops_blank():
    paras = _split_by_paragraphs("p1\n\n\np2\n\n  \n\np3")
    assert paras == ["p1", "p2", "p3"]


def test_pack_paragraphs_handles_short_input():
    paras = ["short"]
    out = _pack_paragraphs(paras)
    # MIN_TOKENS=50 — short input may yield zero packed chunks (filtered as too small)
    assert isinstance(out, list)


def test_pack_paragraphs_splits_when_over_max():
    big = "word " * 200  # ~250 tokens via 4-char proxy
    paras = [big] * 4  # ~1000 tokens total
    out = _pack_paragraphs(paras)
    assert len(out) >= 2  # must produce multiple chunks


def test_chunk_markdown_root_section_when_no_header():
    chunks = chunk_markdown("plain body of the document " * 50, source_path="x.md")
    assert chunks
    assert all(c.source_path == "x.md" for c in chunks)


def test_chunk_markdown_carries_header_path():
    md = "# Top\n\n" + "para text " * 80 + "\n\n## Sub\n\n" + "more " * 80
    chunks = chunk_markdown(md, source_path="x.md", domain_root="HR > faqs")
    assert chunks
    assert all(c.header_path.startswith("HR > faqs") for c in chunks)
    paths = {c.header_path for c in chunks}
    # Should have at least one with Top in the path
    assert any("Top" in p for p in paths)


def test_chunk_markdown_short_doc_falls_back_to_single_chunk():
    chunks = chunk_markdown("tiny", source_path="t.md", domain_root="X")
    assert len(chunks) == 1
    assert chunks[0].text == "tiny"
    assert chunks[0].header_path == "X"


def test_chunk_markdown_empty_text_yields_no_chunks():
    chunks = chunk_markdown("", source_path="e.md")
    assert chunks == []


def test_walk_corpus_yields_chunks_for_real_subtree(tmp_path):
    # Create a tiny synthetic subtree
    sub = tmp_path / "hackerrank" / "category"
    sub.mkdir(parents=True)
    (sub / "doc.md").write_text("# Hello\n\n" + "para " * 100, encoding="utf-8")
    chunks = list(walk_corpus(tmp_path / "hackerrank", "hackerrank"))
    assert chunks
    assert all(c.source_path.endswith("doc.md") for c in chunks)


def test_walk_corpus_skips_undecodable(tmp_path):
    sub = tmp_path / "x"
    sub.mkdir()
    (sub / "good.md").write_text("# G\n\n" + "ok " * 80, encoding="utf-8")
    (sub / "bad.md").write_bytes(b"\xff\xfe\xfd")  # not utf-8
    chunks = list(walk_corpus(tmp_path / "x", "x"))
    paths = {c.source_path for c in chunks}
    assert any(p.endswith("good.md") for p in paths)
    assert not any(p.endswith("bad.md") for p in paths)
