"""Stage-boundary contracts. One dataclass per stage output."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

Domain = Literal["hackerrank", "claude", "visa", "none_inferable"]
ScopeStatus = Literal["in_scope", "out_of_scope_benign", "out_of_scope_risky", "invalid"]
Intent = Literal["product_issue", "feature_request", "bug", "invalid", "faq"]
StatusValue = Literal["Replied", "Escalated"]
RequestType = Literal["product_issue", "feature_request", "bug", "invalid"]

@dataclass(frozen=True)
class Ticket:
    issue: str
    subject: str
    company: str  # "HackerRank" | "Claude" | "Visa" | "None"
    row_id: int = -1

@dataclass(frozen=True)
class TriageResult:
    domain: Domain
    intent: Intent
    risk_flags: tuple[str, ...]
    injection_score: float
    sub_requests: tuple[str, ...]
    scope_status: ScopeStatus
    is_greeting: bool = False
    suggested_product_area: str = ""

    @property
    def is_risky(self) -> bool:
        return bool(self.risk_flags) or self.injection_score > 0.7

@dataclass(frozen=True)
class Chunk:
    text: str
    source_path: str
    header_path: str  # e.g. "HackerRank > Tests > Proctoring"
    chunk_id: str

@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int

@dataclass(frozen=True)
class Decision:
    status: StatusValue
    product_area: str  # empty on Escalated
    request_type: RequestType
    escalation_reason: str  # empty if Replied
    response_path: Literal["draft", "out_of_scope_template", "escalation_template"]

@dataclass(frozen=True)
class Citation:
    cited_text: str
    source_path: str

@dataclass(frozen=True)
class DraftResult:
    response_text: str
    citations: tuple[Citation, ...]
    raw_api_response: dict | None = None  # for trace logging

@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    faithfulness: float  # 0..1
    reason: str
    used_haiku_gate: bool

@dataclass
class TraceRecord:
    row_id: int
    ticket: dict
    triage: dict | None = None
    retrieval: list[dict] = field(default_factory=list)
    decision: dict | None = None
    draft: dict | None = None
    verify: dict | None = None
    cost_usd: float = 0.0
    elapsed_ms: int = 0

CSV_HEADER = ("Issue", "Subject", "Company", "Response", "Product Area", "Status", "Request Type")
ESCALATION_RESPONSE = "Escalate to a human"
