"""TDD spec for code/verifier.py — Jaccard + cost-tier'd Haiku gate."""
from __future__ import annotations
import pytest
from code.schemas import DraftResult, Citation, RetrievedChunk, Chunk, TriageResult
from code.verifier import verify, VerifierThresholds


THRESH = VerifierThresholds(jaccard_min=0.15, t_high=0.70, haiku_strict=0.7, haiku_lenient=0.5)


def _draft(text: str, cited_text: str, source_path="f1.md") -> DraftResult:
    return DraftResult(
        response_text=text,
        citations=(Citation(cited_text=cited_text, source_path=source_path),),
    )


def _chunks(score: float, text: str = "the candidate test settings include time accommodation"):
    c = Chunk(text=text, source_path="f1.md", header_path="X > Y > screen", chunk_id="c0")
    return [RetrievedChunk(chunk=c, score=score, rank=0)]


def _triage(risk=()):
    return TriageResult(domain="hackerrank", intent="product_issue", risk_flags=tuple(risk),
                        injection_score=0.0, sub_requests=("a",), scope_status="in_scope")


# ---- Jaccard (always free, runs first) ---- #

def test_jaccard_pass_when_overlap_strong():
    draft = _draft("Time accommodation is available in test settings.",
                   "candidate test settings include time accommodation")
    r = verify(draft, _chunks(0.85), _triage(), thresholds=THRESH, haiku_call=None)
    assert r.passed
    assert not r.used_haiku_gate  # safe path skips Haiku


def test_jaccard_fail_with_no_overlap_runs_haiku():
    calls = {"n": 0}

    def fake_haiku(draft_text, cited_chunks):
        calls["n"] += 1
        return 0.4  # below lenient (0.5) → fail

    draft = _draft("Completely unrelated sentence about apples and oranges.",
                   "test settings have time accommodation")
    r = verify(draft, _chunks(0.85), _triage(), thresholds=THRESH, haiku_call=fake_haiku)
    assert calls["n"] == 1
    assert not r.passed
    assert r.used_haiku_gate


# ---- Cost-tier'd gate logic ---- #

def test_safe_path_skips_haiku_entirely():
    """Jaccard passes + no risk + high retrieval score → skip Haiku call."""
    draft = _draft("test settings include time accommodation.",
                   "candidate test settings include time accommodation")
    r = verify(draft, _chunks(0.85), _triage(), thresholds=THRESH, haiku_call=None)
    assert r.passed
    assert not r.used_haiku_gate


def test_risk_flagged_always_runs_haiku_with_strict_threshold():
    calls = []

    def fake_haiku(draft_text, cited_chunks):
        calls.append(1)
        return 0.65  # below strict (0.7)

    draft = _draft("test settings include time accommodation.",
                   "candidate test settings include time accommodation")
    r = verify(draft, _chunks(0.85), _triage(risk=("fraud_or_scam",)),
               thresholds=THRESH, haiku_call=fake_haiku)
    assert len(calls) == 1
    assert not r.passed  # 0.65 < strict 0.7
    assert r.used_haiku_gate


def test_risk_flagged_passes_at_strict_threshold():
    def fake_haiku(_d, _c):
        return 0.75

    draft = _draft("test settings include time accommodation.",
                   "candidate test settings include time accommodation")
    r = verify(draft, _chunks(0.85), _triage(risk=("fraud_or_scam",)),
               thresholds=THRESH, haiku_call=fake_haiku)
    assert r.passed
    assert r.used_haiku_gate


def test_low_retrieval_score_runs_haiku_even_when_jaccard_passes():
    calls = []

    def fake_haiku(_d, _c):
        calls.append(1)
        return 0.6

    draft = _draft("test settings include time accommodation.",
                   "candidate test settings include time accommodation")
    r = verify(draft, _chunks(0.40), _triage(), thresholds=THRESH, haiku_call=fake_haiku)
    assert len(calls) == 1
    assert r.passed  # 0.6 >= lenient 0.5
    assert r.used_haiku_gate


def test_no_citations_fails_immediately():
    draft = DraftResult(response_text="Some answer.", citations=())
    r = verify(draft, _chunks(0.85), _triage(), thresholds=THRESH, haiku_call=None)
    assert not r.passed
    assert "citation" in r.reason.lower()
