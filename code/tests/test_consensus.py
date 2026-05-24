"""Coverage for code/consensus.py — parsers, resolution, voting logic."""
from __future__ import annotations
import importlib
import os
import pytest

from code.schemas import Chunk, RetrievedChunk
from code import consensus


def _ck(text: str = "alpha beta gamma", header: str = "X > Y > z"):
    c = Chunk(text=text, source_path="x.md", header_path=header, chunk_id="c0")
    return [RetrievedChunk(chunk=c, score=0.9, rank=0)]


# ---- Parsers ---- #

def test_parse_hallucination_ratio_clean():
    assert consensus._parse_hallucination_ratio("4/0") == 1.0
    assert consensus._parse_hallucination_ratio("5/2") == pytest.approx(0.6)
    assert consensus._parse_hallucination_ratio("2/2") == 0.0


def test_parse_hallucination_ratio_zero_total_treats_as_pass():
    assert consensus._parse_hallucination_ratio("0/0") == 1.0


def test_parse_hallucination_ratio_handles_garbage():
    assert consensus._parse_hallucination_ratio("not a number") == 0.0
    assert consensus._parse_hallucination_ratio("") == 0.0
    assert consensus._parse_hallucination_ratio("3") == 0.0  # no slash


def test_parse_hallucination_ratio_strips_extra_words():
    assert consensus._parse_hallucination_ratio("4/1 -- one unsupported claim") == 0.75


def test_parse_final_score_extracts_explicit_marker():
    raw = "Reasoning ...\nClaim 1: SUPPORTED.\nFINAL_SCORE: 0.8"
    assert consensus._parse_final_score(raw) == 0.8


def test_parse_final_score_falls_back_to_last_number():
    raw = "Some reasoning. 0.6 confidence overall.\nMy score is 0.9"
    assert 0.0 <= consensus._parse_final_score(raw) <= 1.0


def test_parse_final_score_returns_zero_on_no_number():
    assert consensus._parse_final_score("no number here at all") == 0.0


def test_parse_final_score_clamps_to_unit_interval():
    assert consensus._parse_final_score("FINAL_SCORE: 1.5") == 1.0


# ---- Voting logic with injected mock judges ---- #

def test_consensus_returns_mean_when_judges_agree():
    p_call = lambda dt, ch: 0.85
    s_call = lambda dt, ch: 0.80
    a_call = lambda dt, ch: 0.50
    r = consensus.consensus_faithfulness(
        "draft", _ck(),
        primary_call=p_call, secondary_call=s_call, arbiter_call=a_call,
    )
    assert r.agreed is True
    assert r.arbiter is None
    assert r.score == pytest.approx(0.825)


def test_consensus_invokes_arbiter_when_judges_disagree():
    p_call = lambda dt, ch: 0.95
    s_call = lambda dt, ch: 0.30
    a_call = lambda dt, ch: 0.55
    r = consensus.consensus_faithfulness(
        "draft", _ck(),
        primary_call=p_call, secondary_call=s_call, arbiter_call=a_call,
    )
    assert r.agreed is False
    assert r.arbiter == 0.55
    assert r.score == 0.55


def test_consensus_disagreement_threshold_is_strict_inequality():
    cfg = consensus.ConsensusConfig(agree_delta=0.10)
    p_call = lambda dt, ch: 0.50
    s_call = lambda dt, ch: 0.60
    a_call = lambda dt, ch: 0.0
    r = consensus.consensus_faithfulness("d", _ck(), config=cfg,
                                         primary_call=p_call, secondary_call=s_call,
                                         arbiter_call=a_call)
    assert r.agreed is True


# ---- Resolution: which judges fire under which env ---- #

def test_resolve_judges_picks_gemini_and_openai(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("OPENAI_API_KEY", "ok")
    importlib.reload(consensus)
    assert consensus._resolve_judges()[3] == "gemini_and_openai"


def test_resolve_judges_picks_gemini_only(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    importlib.reload(consensus)
    assert consensus._resolve_judges()[3] == "gemini_only"


def test_resolve_judges_picks_openai_only(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "ok")
    importlib.reload(consensus)
    assert consensus._resolve_judges()[3] == "openai_only"


def test_active_flavor_matches_resolution(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("OPENAI_API_KEY", "ok")
    importlib.reload(consensus)
    assert consensus.active_flavor() == consensus._resolve_judges()[3]
