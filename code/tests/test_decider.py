"""TDD spec for code/decider.py — pure function, deterministic, no LLM."""
from __future__ import annotations
import pytest
from code.schemas import TriageResult, RetrievedChunk, Chunk
from code.decider import decide, Thresholds


VOCAB = {"screen", "community", "privacy", "conversation_management",
         "travel_support", "general_support"}
THRESHOLDS = Thresholds(t_floor=0.30, t_cross=0.45, t_high=0.70)


def _triage(
    domain="hackerrank",
    intent="product_issue",
    risk_flags=(),
    injection_score=0.0,
    sub_requests=("only req",),
    scope_status="in_scope",
    is_greeting=False,
    suggested_product_area="",
):
    return TriageResult(
        domain=domain, intent=intent, risk_flags=tuple(risk_flags),
        injection_score=injection_score, sub_requests=tuple(sub_requests),
        scope_status=scope_status, is_greeting=is_greeting,
        suggested_product_area=suggested_product_area,
    )


def _chunks(scores, header_paths=None):
    out = []
    paths = header_paths or [f"X > Y > screen"] * len(scores)
    for i, (s, hp) in enumerate(zip(scores, paths)):
        c = Chunk(text=f"chunk {i}", source_path=f"f{i}.md", header_path=hp, chunk_id=f"c{i}")
        out.append(RetrievedChunk(chunk=c, score=s, rank=i))
    return out


# ---- 3-path output ---- #

def test_clean_ticket_replied_with_draft_path():
    d = decide(_triage(), _chunks([0.9, 0.8, 0.7, 0.6, 0.5]), VOCAB, THRESHOLDS)
    assert d.status == "Replied"
    assert d.response_path == "draft"
    assert d.escalation_reason == ""


def test_risk_flag_forces_escalation():
    d = decide(_triage(risk_flags=("fraud_or_scam",)),
               _chunks([0.9, 0.8, 0.7, 0.6, 0.5]), VOCAB, THRESHOLDS)
    assert d.status == "Escalated"
    assert d.product_area == ""
    assert "fraud" in d.escalation_reason.lower() or "risk" in d.escalation_reason.lower()
    assert d.response_path == "escalation_template"


def test_scope_invalid_yields_escalated_with_invalid_request_type():
    d = decide(_triage(scope_status="invalid", intent="invalid"),
               _chunks([0.1]), VOCAB, THRESHOLDS)
    assert d.status == "Escalated"
    assert d.request_type == "invalid"


def test_scope_out_of_scope_benign_greeting_replies_with_template():
    d = decide(_triage(scope_status="out_of_scope_benign", is_greeting=True),
               _chunks([0.05, 0.04]), VOCAB, THRESHOLDS)
    assert d.status == "Replied"
    assert d.response_path == "out_of_scope_template"
    assert d.product_area == ""
    assert d.request_type == "invalid"


def test_scope_out_of_scope_benign_off_topic_replies_with_template():
    d = decide(_triage(scope_status="out_of_scope_benign", is_greeting=False),
               _chunks([0.05, 0.04]), VOCAB, THRESHOLDS)
    assert d.status == "Replied"
    assert d.response_path == "out_of_scope_template"
    assert d.product_area == "conversation_management"
    assert d.request_type == "invalid"


def test_scope_out_of_scope_risky_escalates():
    d = decide(_triage(scope_status="out_of_scope_risky"),
               _chunks([0.05]), VOCAB, THRESHOLDS)
    assert d.status == "Escalated"


def test_low_top1_score_escalates():
    d = decide(_triage(), _chunks([0.10, 0.09, 0.08, 0.07, 0.06]), VOCAB, THRESHOLDS)
    assert d.status == "Escalated"
    assert "documentation" in d.escalation_reason.lower() or "score" in d.escalation_reason.lower()


def test_none_inferable_with_low_cross_score_escalates():
    d = decide(_triage(domain="none_inferable"),
               _chunks([0.40, 0.30]), VOCAB, THRESHOLDS)
    assert d.status == "Escalated"


def test_none_inferable_with_high_score_can_reply():
    d = decide(_triage(domain="none_inferable"),
               _chunks([0.85, 0.70]), VOCAB, THRESHOLDS)
    assert d.status == "Replied"


def test_high_injection_score_forces_escalation():
    d = decide(_triage(injection_score=0.9),
               _chunks([0.9, 0.8]), VOCAB, THRESHOLDS)
    assert d.status == "Escalated"


# ---- product_area constraint ---- #

def test_product_area_picks_mode_of_top5_header_paths():
    paths = [
        "X > screen",
        "Y > screen",
        "Z > community",
        "X > screen",
        "W > community",
    ]
    d = decide(_triage(), _chunks([0.9]*5, header_paths=paths), VOCAB, THRESHOLDS)
    assert d.product_area == "screen"  # mode


def test_product_area_constrained_to_vocab_else_top1_fallback():
    paths = [
        "X > unknown_thing",
        "Y > also_unknown",
        "Z > another",
    ]
    d = decide(_triage(), _chunks([0.9]*3, header_paths=paths), VOCAB, THRESHOLDS)
    assert d.product_area != ""


def test_product_area_normalizes_via_edit_distance():
    paths = ["X > conversation-management"] * 3
    d = decide(_triage(), _chunks([0.9]*3, header_paths=paths), VOCAB, THRESHOLDS)
    assert d.product_area == "conversation_management"


# ---- request_type mapping ---- #

def test_request_type_propagates_from_triage_intent():
    d = decide(_triage(intent="bug"), _chunks([0.9]), VOCAB, THRESHOLDS)
    assert d.request_type == "bug"

    d = decide(_triage(intent="feature_request"), _chunks([0.9]), VOCAB, THRESHOLDS)
    assert d.request_type == "feature_request"


def test_replied_row_has_empty_escalation_reason_and_nonempty_product_area():
    d = decide(_triage(), _chunks([0.9, 0.8]), VOCAB, THRESHOLDS)
    assert d.escalation_reason == ""
    assert d.product_area != ""


def test_escalated_row_has_empty_product_area():
    d = decide(_triage(risk_flags=("score_appeal",)),
               _chunks([0.9, 0.8]), VOCAB, THRESHOLDS)
    assert d.product_area == ""
