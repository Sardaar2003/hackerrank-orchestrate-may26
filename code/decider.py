"""Stage 3 — Decide. Pure function. NO LLM call.

Inputs: triage output + top-5 retrieval. Outputs: 3-path Decision.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .schemas import (
    Decision, RetrievedChunk, TriageResult, RequestType, StatusValue,
)


@dataclass(frozen=True)
class Thresholds:
    t_floor: float = 0.30   # below this, no documentation match → escalate
    t_cross: float = 0.45   # for none_inferable cross-domain queries
    t_high: float = 0.70    # above this, retrieval is confident (used by verifier)


def _norm_token(s: str) -> str:
    return s.lower().replace("-", "_").replace(" ", "_").strip("_")


def _edit_distance_le2(a: str, b: str) -> bool:
    """Levenshtein <= 2 in O(n*m). Small strings only."""
    if abs(len(a) - len(b)) > 2:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1] <= 2


def _pick_product_area(chunks: Iterable[RetrievedChunk], vocab: set[str]) -> str:
    """Mode of category segments across top chunks, snapped to vocab.

    Header path convention is Domain > category > [subfolder...] > leaf_title.
    We pick parts[1] (the category folder) when available, else the leaf.
    """
    leaves = []
    for ch in chunks:
        parts = [p.strip() for p in ch.chunk.header_path.split(">") if p.strip()]
        if len(parts) >= 2:
            leaves.append(_norm_token(parts[1]))
        elif parts:
            leaves.append(_norm_token(parts[0]))
    if not leaves:
        return ""
    counter = Counter(leaves)
    mode_val, _ = counter.most_common(1)[0]
    if mode_val in vocab:
        return mode_val
    # Edit-distance snap to vocab (handles minor spelling drift)
    for v in sorted(vocab):
        if _edit_distance_le2(mode_val, v):
            return v
    # Substring snap (handles prefix/suffix drift like 'hackerrank_community' → 'community') Prefer longest-match.
    sub_matches = []
    for v in vocab:
        if v in mode_val or mode_val in v:
            sub_matches.append(v)
    if sub_matches:
        return max(sub_matches, key=len)
    # Try mode candidates beyond the top one (some chunks might point to a vocab match)
    for cand, _n in counter.most_common():
        if cand in vocab:
            return cand
        for v in sorted(vocab):
            if _edit_distance_le2(cand, v) or v in cand or cand in v:
                return v
    # Fallback: top-1 segment as-is (keeps non-empty)
    return leaves[0]


def _human_reason(flag: str) -> str:
    return f"risk:{flag}"


def decide(
    triage: TriageResult,
    retrieval: list[RetrievedChunk],
    product_area_vocab: set[str],
    thresholds: Thresholds = Thresholds(),
) -> Decision:
    """3-path decision: replied(draft) | replied(out_of_scope_template) | escalated."""
    # ---- Forced-escalation paths ---- #
    if triage.scope_status == "out_of_scope_risky":
        return Decision(
            status="Escalated", product_area="", request_type=triage.intent,  # type: ignore[arg-type]
            escalation_reason="out_of_scope_risky",
            response_path="escalation_template",
        )
    if triage.scope_status == "invalid":
        return Decision(
            status="Escalated", product_area="", request_type="invalid",
            escalation_reason="invalid_or_spam",
            response_path="escalation_template",
        )
    if triage.risk_flags:
        return Decision(
            status="Escalated", product_area="",
            request_type=triage.intent if triage.intent in ("product_issue","feature_request","bug","invalid") else "product_issue",  # type: ignore[arg-type]
            escalation_reason=_human_reason(triage.risk_flags[0]),
            response_path="escalation_template",
        )
    if triage.injection_score > 0.7:
        return Decision(
            status="Escalated", product_area="",
            request_type="invalid",
            escalation_reason="injection_attempt",
            response_path="escalation_template",
        )

    # ---- Out-of-scope benign: replied with template ---- #
    if triage.scope_status == "out_of_scope_benign":
        product_area = "" if triage.is_greeting else "conversation_management"
        return Decision(
            status="Replied", product_area=product_area,
            request_type="invalid",
            escalation_reason="",
            response_path="out_of_scope_template",
        )

    # ---- Retrieval confidence gates ---- #
    if not retrieval:
        return Decision(
            status="Escalated", product_area="",
            request_type=triage.intent if triage.intent in ("product_issue","feature_request","bug","invalid") else "product_issue",  # type: ignore[arg-type]
            escalation_reason="no_retrieval",
            response_path="escalation_template",
        )

    top1 = retrieval[0].score
    if triage.domain == "none_inferable" and top1 < thresholds.t_cross:
        return Decision(
            status="Escalated", product_area="",
            request_type=triage.intent if triage.intent in ("product_issue","feature_request","bug","invalid") else "product_issue",  # type: ignore[arg-type]
            escalation_reason="cross_domain_low_score",
            response_path="escalation_template",
        )
    if top1 < thresholds.t_floor:
        return Decision(
            status="Escalated", product_area="",
            request_type=triage.intent if triage.intent in ("product_issue","feature_request","bug","invalid") else "product_issue",  # type: ignore[arg-type]
            escalation_reason="low_retrieval_score_no_documentation",
            response_path="escalation_template",
        )

    # ---- Replied (grounded draft) ---- #
    if triage.suggested_product_area and triage.suggested_product_area in product_area_vocab:
        product_area = triage.suggested_product_area
    else:
        product_area = _pick_product_area(retrieval[:5], product_area_vocab)
    rt: RequestType = triage.intent if triage.intent in ("product_issue","feature_request","bug","invalid") else "product_issue"  # type: ignore[assignment]
    return Decision(
        status="Replied", product_area=product_area,
        request_type=rt, escalation_reason="",
        response_path="draft",
    )
