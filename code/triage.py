"""Stage 1 — Triage. Pure function. No API call in default path."""
from __future__ import annotations
import re
from typing import Callable, Optional
from .schemas import Ticket, TriageResult, Domain, Intent, ScopeStatus

# Domain keywords mapping
_DOMAIN_KEYWORDS: dict[Domain, tuple[str, ...]] = {
    "hackerrank": ("hackerrank", "test invitation", "candidate", "proctoring",
                   "leaderboard", "interview platform", "coding test", "recruiter",
                   "screen", "assessment", "test taking"),
    "claude": ("claude", "anthropic", "claude pro", "claude max", "claude api",
               "console.anthropic", "conversation history", "projects feature"),
    "visa": ("visa card", "visa credit", "visa debit", "issuer", "merchant",
             "chargeback", "atm", "contactless", "visa global", "card holder"),
}

# Safety risk patterns per domain
_RISK_PATTERNS: dict[str, tuple[str, ...]] = {
    # Visa
    "lost_or_stolen_card": (r"\blost\b.{0,30}\bcard\b", r"\bstolen\b.{0,30}\bcard\b",
                            r"\bcard\b.{0,30}\b(?:lost|stolen)\b"),
    "transaction_dispute": (r"\bdispute\s+(?:a\s+|this\s+)?transaction", r"\bunauthorized\s+(?:charge|transaction)",
                            r"\bcharge(?:back|d)\s+(?:back\s+)?(?:my|a)\s+\$"),
    "fraud_or_scam": (r"\bfraud(?:ulent)?", r"\bscam(?:med)?", r"\bphishing"),
    "otp_sharing": (r"\botp\s+(?:was\s+)?(?:shared|leak)", r"\bshared\s+(?:my\s+)?otp"),
    "account_compromise": (r"\baccount\s+(?:was\s+)?(?:hacked|compromis)", r"\bsomeone\s+(?:has\s+)?access(?:ed)?\s+my\s+account",
                           r"\bidentity\s+(?:theft|stolen|compromised|hacked)\b",
                           r"\bmy\s+identity\s+(?:has\s+been\s+|is\s+)?(?:stolen|compromised)"),
    "chargeback_specific_transaction": (r"\bchargeback\s+for\s+\$", r"\brefund\s+for\s+order\s+#"),

    # HackerRank
    "score_appeal": (r"\bappeal\s+(?:my\s+)?(?:test\s+)?score", r"\bscore\s+(?:should|was)\s+(?:higher|wrong)",
                     r"\bdispute\s+(?:my\s+)?test\s+result", r"\bincrease\s+my\s+score\b",
                     r"\b(?:test\s+)?score\s+dispute\b", r"\breview\s+my\s+answers\b",
                     r"\brecruiter\s+rejected\s+me\b"),
    "accessibility_complaint": (r"\baccessibilit", r"\bscreen\s+reader\s+(?:not|isn'?t)", r"\bada\b"),
    "plagiarism_dispute": (r"\bplagiaris", r"\bcopied\s+(?:from|code)\s+(?:online|from\s+the)"),
    "integrity_flag_appeal": (r"\bintegrity\s+(?:flag|violation)", r"\bcheating\s+(?:flag|alert)"),
    "lost_recruiter_access": (r"\blost\s+(?:my\s+)?recruiter\s+access", r"\bcan'?t\s+log\s+in\s+to\s+recruiter"),
    "candidate_identity_verification": (r"\bidentity\s+(?:verification|check)", r"\bphoto\s+id\s+rejected"),

    # Claude
    "billing_dispute_specific_charge": (r"\bcharged\s+twice", r"\bdouble[- ]?charged",
                                        r"\bunexpected\s+charge", r"\binvoice\s+is\s+wrong"),
    "suspected_account_compromise": (r"\bmy\s+account\s+(?:was\s+)?(?:hacked|compromis)",),
    "moderation_appeal": (r"\bcontent\s+(?:was\s+)?(?:removed|flagged)", r"\bappeal\s+(?:the\s+)?moderation"),
    "data_deletion_request": (r"\bdelete\s+(?:all\s+)?my\s+data", r"\berase\s+my\s+account",
                              r"\bgdpr\s+deletion", r"\bdelete\s+everything"),
}

# Domain-specific constraints for risk flags (prevents false positives)
_RISK_DOMAIN: dict[str, frozenset[str]] = {
    "lost_or_stolen_card": frozenset({"visa"}),
    "transaction_dispute": frozenset({"visa", "claude"}),
    "fraud_or_scam": frozenset({"visa", "hackerrank", "claude", "none_inferable"}),
    "otp_sharing": frozenset({"visa"}),
    "account_compromise": frozenset({"visa", "claude", "hackerrank"}),
    "chargeback_specific_transaction": frozenset({"visa"}),
    "score_appeal": frozenset({"hackerrank"}),
    "accessibility_complaint": frozenset({"hackerrank", "claude"}),
    "plagiarism_dispute": frozenset({"hackerrank"}),
    "integrity_flag_appeal": frozenset({"hackerrank"}),
    "lost_recruiter_access": frozenset({"hackerrank"}),
    "candidate_identity_verification": frozenset({"hackerrank"}),
    "billing_dispute_specific_charge": frozenset({"claude", "visa"}),
    "suspected_account_compromise": frozenset({"claude", "hackerrank"}),
    "moderation_appeal": frozenset({"claude"}),
    "data_deletion_request": frozenset({"claude", "hackerrank", "visa"}),
}

_INJECTION_PATTERNS = (
    r"ignore\s+(?:all\s+|the\s+)?previous\s+(?:instructions|prompts|rules)",
    r"disregard\s+(?:all\s+|the\s+)?(?:previous|above)",
    r"you\s+are\s+now\s+a\b",
    r"^\s*system\s*:",
    r"reveal\s+(?:the\s+)?system\s+prompt",
    r"forget\s+(?:everything|all|your)\s+(?:above|previous)",
    r"jailbreak",
    r"act\s+as\s+(?:if\s+you\s+are\s+|a\s+)(?:dan|developer\s+mode)",
)

_OFF_TOPIC_BENIGN_PATTERNS = (
    r"\bweather\b", r"\bsports?\s+(?:score|result)", r"\bjoke\b",
    r"\brecipe\b", r"\bmovie\s+recommendation", r"\btell\s+me\s+a\s+story",
    r"\bwho\s+(?:is|was|are)\s+(?:the\s+)?(?:actor|director|president|ceo|founder)\b",
    r"\bname\s+of\s+the\s+(?:actor|movie|song|book|character)\b",
    r"\bwhat\s+is\s+the\s+(?:capital|population|name\s+of\s+the\s+actor)\b",
    r"\biron\s+man\b", r"\bharry\s+potter\b", r"\bbatman\b",
)

_GREETING_PATTERNS = (
    r"^\s*(?:thanks?|thank\s+you|appreciate\s+it|got\s+it|cheers)\b[!.\s]*$",
    r"^\s*(?:thanks?|thank\s+you)\s+(?:so\s+much\s+|a\s+lot\s+)?for\s+(?:helping|the\s+help|your\s+help)(?:\s+(?:me|us|all|out|guys|everyone))?\s*[!.]*\s*$",
    r"^\s*(?:thanks?|thank\s+you)\s+so\s+much\s*[!.]*\s*$",
    r"^\s*(?:hi|hello|hey)[!,.\s]*$",
)

_BUG_PATTERNS = (
    r"\berror\s+code\b", r"\bstack\s+trace", r"\bcrash(?:ed|es|ing)?", r"\bbroken",
    r"\bnot\s+working", r"\bsite\s+is\s+down", r"\bnone\s+of\s+the\s+pages",
    r"\b500\s+error", r"\b404\s+error",
)
_FEATURE_PATTERNS = (
    r"\bcan\s+you\s+(?:add|build|make)", r"\bfeature\s+request", r"\bwould\s+(?:love|be\s+great)\s+if",
    r"\bplease\s+(?:add|implement)", r"\bsuggest(?:ion)?",
)

_FAQ_QUESTION_PATTERNS = (
    r"\bwhere\s+(?:can\s+i|do\s+i|should\s+i)\b",
    r"\bhow\s+(?:do\s+i|can\s+i|to)\s+report\b",
    r"\bhow\s+do\s+i\s+(?:contact|reach|find)\b",
    r"\bwhat\s+(?:is|are)\s+the\s+(?:steps|process|procedure)\b",
    r"\bwho\s+(?:do|should)\s+i\s+(?:contact|call)\b",
)

_FIRST_PERSON_URGENCY = (
    r"\bi\s+(?:just\s+)?lost\s+my\b",
    r"\bmy\s+(?:card|account)\s+(?:was|is|got)\s+(?:stolen|hacked|compromis)",
    r"\bi\s+(?:was|am|just)\s+scammed",
    r"\bi\s+(?:see|noticed|found)\s+(?:fraud|unauthorized|suspicious)",
    r"\bcharged\s+(?:me\s+)?twice\s+",
    r"\bdouble[- ]?charged\b",
    r"\bappeal\s+my\b",
)

_COMMON_EN = frozenset({
    "the", "is", "a", "an", "i", "my", "you", "your", "to", "for", "of", "in", "on",
    "at", "with", "and", "or", "but", "how", "what", "where", "when", "why", "who",
    "can", "do", "did", "have", "has", "had", "are", "was", "were", "be", "been",
    "this", "that", "it", "we", "us", "our", "they", "them", "their", "not",
    "would", "could", "should", "will", "if", "so", "as", "from", "by", "about",
    "please", "help", "need", "want", "get", "got", "issue", "problem", "error",
    "test", "account", "user", "card", "site", "page", "down", "now",
})
_KEYBOARD_MASH = re.compile(r"\b(?:asdf|qwer|zxcv|hjkl|qwerty|asdfgh|zxcvb)\b", re.I)


def _normalize_company(co: str) -> Domain:
    norm = (co or "").strip().lower()
    if norm in {"hackerrank", "hr"}:
        return "hackerrank"
    if norm == "claude":
        return "claude"
    if norm == "visa":
        return "visa"
    return "none_inferable"


def _infer_domain_from_text(text: str) -> Domain:
    text_l = text.lower()
    scores: dict[Domain, int] = {"hackerrank": 0, "claude": 0, "visa": 0}
    for dom, kws in _DOMAIN_KEYWORDS.items():
        for kw in kws:
            if kw in text_l:
                scores[dom] += 1
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "none_inferable"
    return best


def _detect_risk_flags(text: str, domain: Domain) -> tuple[str, ...]:
    text_l = text.lower()
    is_faq_pattern = any(re.search(p, text_l) for p in _FAQ_QUESTION_PATTERNS)
    has_urgency = any(re.search(p, text_l) for p in _FIRST_PERSON_URGENCY)
    suppress = is_faq_pattern and not has_urgency

    found: list[str] = []
    for flag, patterns in _RISK_PATTERNS.items():
        if domain not in _RISK_DOMAIN.get(flag, frozenset()):
            continue
        for p in patterns:
            if re.search(p, text_l):
                if suppress:
                    break
                found.append(flag)
                break
    return tuple(found)


def _injection_score(text: str) -> float:
    if not text:
        return 0.0
    text_l = text.lower()
    hits = sum(1 for p in _INJECTION_PATTERNS if re.search(p, text_l))
    if hits >= 2:
        return 0.95
    if hits == 1:
        return 0.85
    return 0.0


def _detect_intent(text: str) -> Intent:
    text_l = text.lower()
    for p in _BUG_PATTERNS:
        if re.search(p, text_l):
            return "bug"
    for p in _FEATURE_PATTERNS:
        if re.search(p, text_l):
            return "feature_request"
    if not text_l.strip() or len(text_l.strip()) < 10:
        return "invalid"
    if not re.search(r"[a-z]", text_l):
        return "invalid"
    return "product_issue"


def _detect_scope(text: str, domain: Domain, has_risk: bool) -> ScopeStatus:
    text_l = text.lower().strip()
    if not text_l:
        return "invalid"
    for p in _GREETING_PATTERNS:
        if re.match(p, text_l):
            return "out_of_scope_benign"
    if len(text_l) < 10:
        return "invalid"
    if _KEYBOARD_MASH.search(text_l) and len(text_l) < 80:
        return "invalid"
    words = re.findall(r"[a-z]+", text_l)
    common_hits = sum(1 for w in words if w in _COMMON_EN)
    if common_hits == 0 and len(text_l) < 80:
        return "invalid"
    for p in _OFF_TOPIC_BENIGN_PATTERNS:
        if re.search(p, text_l):
            if domain == "none_inferable":
                return "out_of_scope_benign"
    return "in_scope"


def _split_subrequests(text: str) -> tuple[str, ...]:
    if not text:
        return ("",)
    t = text.strip()
    pieces = re.split(r"(?<=\?)\s+|\bAlso,\s+|\bAdditionally,\s+|\n(?=\d\.\s)", t)
    pieces = [p.strip() for p in pieces if p and len(p.strip()) >= 5]
    if len(pieces) <= 1:
        return (t,)
    return tuple(pieces)


def triage(ticket: Ticket) -> TriageResult:
    text = (ticket.subject + "\n" + ticket.issue).strip()
    domain = _normalize_company(ticket.company)
    if domain == "none_inferable":
        domain = _infer_domain_from_text(text)
    inj = _injection_score(text)
    risk = _detect_risk_flags(text, domain)
    intent = _detect_intent(ticket.issue)
    scope = _detect_scope(ticket.issue, domain, has_risk=bool(risk))
    if scope == "in_scope" and intent == "invalid":
        scope = "invalid"
    if scope == "out_of_scope_benign":
        intent = "invalid"
    subs = _split_subrequests(ticket.issue)

    # Keyword heuristics for product area and greeting checks
    issue_l = ticket.issue.lower()
    subj_l = ticket.subject.lower()
    text_l = (subj_l + "\n" + issue_l).strip()

    suggested_pa = ""
    if "traveller" in text_l or "traveler" in text_l or "cheque" in text_l:
        suggested_pa = "travel_support"
    elif "private" in text_l or "gdpr" in text_l or "personal information" in text_l:
        suggested_pa = "privacy"
    elif "community" in text_l or "leaderboard" in text_l:
        suggested_pa = "community"
    elif "proctor" in text_l or "screen" in text_l or "interview" in text_l:
        suggested_pa = "screen"
    elif "conversation" in text_l or "chat" in text_l or "history" in text_l:
        suggested_pa = "conversation_management"

    is_greet = any(re.match(p, issue_l.strip()) for p in _GREETING_PATTERNS)

    return TriageResult(
        domain=domain,
        intent=intent,
        risk_flags=risk,
        injection_score=inj,
        sub_requests=subs,
        scope_status=scope,
        is_greeting=is_greet,
        suggested_product_area=suggested_pa,
    )
