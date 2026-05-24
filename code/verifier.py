"""Stage 5 — Verify. Cost-tier'd: Jaccard first (free), consensus gate only when needed.

`haiku_call` is injected so tests can mock it. Production wires the real
consensus call; tests pass a fake.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable, Optional

from .schemas import DraftResult, RetrievedChunk, TriageResult, VerifyResult


@dataclass(frozen=True)
class VerifierThresholds:
    jaccard_min: float = 0.15
    t_high: float = 0.70  # retrieval-confidence threshold above which Haiku can be skipped
    haiku_strict: float = 0.7
    haiku_lenient: float = 0.5


_TOK = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    return set(_TOK.findall(s.lower()))


def _jaccard(a: str, b: str) -> float:
    A, B = _tokens(a), _tokens(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


HaikuCall = Callable[[str, list[RetrievedChunk]], float]


def verify(
    draft: DraftResult,
    retrieval: list[RetrievedChunk],
    triage: TriageResult,
    thresholds: VerifierThresholds = VerifierThresholds(),
    haiku_call: Optional[HaikuCall] = None,
) -> VerifyResult:
    """Returns pass/fail verdict and whether Haiku was used (for cost trace)."""
    # 1. Citations must exist
    if not draft.citations:
        return VerifyResult(passed=False, faithfulness=0.0,
                            reason="missing_citations", used_haiku_gate=False)

    # 2. Jaccard sanity per citation
    overlaps = [_jaccard(draft.response_text, c.cited_text) for c in draft.citations]
    avg_jaccard = sum(overlaps) / len(overlaps) if overlaps else 0.0
    jaccard_ok = avg_jaccard >= thresholds.jaccard_min

    # 3. Decide whether to run LLM consensus gate
    is_risk = bool(triage.risk_flags) or triage.injection_score > 0.7
    top1_score = retrieval[0].score if retrieval else 0.0
    is_safe = jaccard_ok and not is_risk and top1_score >= thresholds.t_high

    if is_safe:
        return VerifyResult(passed=True, faithfulness=avg_jaccard,
                            reason="safe_path_skipped_haiku", used_haiku_gate=False)

    # 4. LLM consensus gate runs
    if haiku_call is None:
        # No consensus call available — fall back to Jaccard verdict alone
        passed = jaccard_ok
        return VerifyResult(passed=passed, faithfulness=avg_jaccard,
                            reason="no_haiku_available_jaccard_only",
                            used_haiku_gate=False)

    score = haiku_call(draft.response_text, retrieval)
    threshold = thresholds.haiku_strict if is_risk else thresholds.haiku_lenient
    passed = score >= threshold
    return VerifyResult(
        passed=passed, faithfulness=score,
        reason=f"haiku_score={score:.2f}_threshold={threshold:.2f}",
        used_haiku_gate=True,
    )
