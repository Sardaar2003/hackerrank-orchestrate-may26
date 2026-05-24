"""Multi-model consensus verifier (passmark-style).

Pattern: two independent judges score faithfulness; a heavyweight arbiter
breaks ties only on disagreement.
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import Callable, Optional, NamedTuple
from .schemas import RetrievedChunk
from . import cache

HaikuCall = Callable[[str, list[RetrievedChunk]], float]


class ConsensusResult(NamedTuple):
    score: float
    primary: float
    secondary: float
    arbiter: Optional[float]
    agreed: bool


@dataclass(frozen=True)
class ConsensusConfig:
    agree_delta: float = 0.25


GEMINI_PRIMARY_MODEL = "gemini-2.5-flash"
OPENAI_SECONDARY_MODEL = "gpt-4o-mini"
GEMINI_ARBITER_MODEL = "gemini-2.5-pro"

_GEMINI_CLIENT = None
_OPENAI_CLIENT = None


def _gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        from google import genai
        _GEMINI_CLIENT = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _GEMINI_CLIENT


def _openai_client():
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is None:
        from openai import OpenAI
        _OPENAI_CLIENT = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _OPENAI_CLIENT


def _gemini_call_raw(model: str, prompt: str, max_tokens: int) -> str:
    payload = {
        "_provider": "gemini",
        "model": model,
        "max_output_tokens": max_tokens,
        "temperature": 0,
        "prompt": prompt,
    }
    hit = cache.get(payload)
    if hit:
        return hit.get("text", "")
    cli = _gemini_client()
    resp = cli.models.generate_content(
        model=model, contents=prompt,
        config={"temperature": 0, "max_output_tokens": max_tokens},
    )
    text = (resp.text or "").strip()
    cache.put(payload, {"text": text})
    return text


def _openai_call_raw(model: str, prompt: str, max_tokens: int) -> str:
    payload = {
        "_provider": "openai",
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "prompt": prompt,
    }
    hit = cache.get(payload)
    if hit:
        return hit.get("text", "")
    cli = _openai_client()
    resp = cli.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    cache.put(payload, {"text": text})
    return text


def _build_sources_block(chunks: list[RetrievedChunk]) -> str:
    return "\n\n---\n\n".join(
        f"[Source {i+1}]: {c.chunk.text[:1200]}" for i, c in enumerate(chunks[:3])
    )


def _primary_score_framing(draft_text: str, chunks: list[RetrievedChunk]) -> float:
    prompt = (
        "You are a faithfulness grader. Score 0.0 to 1.0 how well the candidate response "
        "is supported by the provided sources. 1.0 = every claim is directly supported. "
        "0.0 = response invents facts. Reply with ONLY the number.\n\n"
        f"SOURCES:\n{_build_sources_block(chunks)}\n\n"
        f"CANDIDATE_RESPONSE:\n{draft_text}\n\n"
        "Score:"
    )
    if os.environ.get("GEMINI_API_KEY"):
        raw = _gemini_call_raw(GEMINI_PRIMARY_MODEL, prompt, max_tokens=8)
    else:
        raw = _openai_call_raw(OPENAI_SECONDARY_MODEL, prompt, max_tokens=8)
    try:
        return max(0.0, min(1.0, float(raw.strip())))
    except ValueError:
        for tok in raw.strip().split():
            try:
                return max(0.0, min(1.0, float(tok)))
            except ValueError:
                continue
        return 0.0


def _secondary_hallucination_count_framing(draft_text: str, chunks: list[RetrievedChunk]) -> float:
    prompt = (
        "You are a hallucination detector. Read the candidate response and count:\n"
        "  TOTAL_CLAIMS = number of distinct factual claims (specific facts, steps, prices, URLs).\n"
        "  HALLUCINATED = number of those claims NOT directly supported by the sources.\n"
        "Reply with ONLY two integers separated by a slash: TOTAL_CLAIMS/HALLUCINATED. "
        "Example: 4/0 or 5/2. Nothing else.\n\n"
        f"SOURCES:\n{_build_sources_block(chunks)}\n\n"
        f"CANDIDATE_RESPONSE:\n{draft_text}\n"
    )
    if os.environ.get("OPENAI_API_KEY"):
        raw = _openai_call_raw(OPENAI_SECONDARY_MODEL, prompt, max_tokens=12)
    else:
        raw = _gemini_call_raw(GEMINI_PRIMARY_MODEL, prompt, max_tokens=12)
    return _parse_hallucination_ratio(raw)


def _arbiter_framing(draft_text: str, chunks: list[RetrievedChunk]) -> float:
    prompt = (
        "You are an arbiter resolving disagreement between two faithfulness graders. "
        "Reason carefully: list each factual claim in the candidate response, mark each as "
        "SUPPORTED or UNSUPPORTED by the sources, then output a final faithfulness score 0.0-1.0. "
        "Format your final answer EXACTLY as: 'FINAL_SCORE: X.X' on the last line.\n\n"
        f"SOURCES:\n{_build_sources_block(chunks)}\n\n"
        f"CANDIDATE_RESPONSE:\n{draft_text}\n"
    )
    if os.environ.get("GEMINI_API_KEY"):
        raw = _gemini_call_raw(GEMINI_ARBITER_MODEL, prompt, max_tokens=400)
    else:
        raw = _openai_call_raw("gpt-4o", prompt, max_tokens=400)
    return _parse_final_score(raw)


def _parse_hallucination_ratio(raw: str) -> float:
    raw = raw.strip()
    if "/" not in raw:
        return 0.0
    try:
        total_str, halluc_str = raw.split("/", 1)
        total = max(1, int(total_str.strip().split()[0]))
        halluc = int(halluc_str.strip().split()[0])
        return max(0.0, 1.0 - (halluc / max(total, 1)))
    except (ValueError, IndexError):
        return 0.0


def _parse_final_score(raw: str) -> float:
    m = re.search(r"FINAL_SCORE:\s*([0-9.]+)", raw)
    if m:
        try:
            return max(0.0, min(1.0, float(m.group(1))))
        except ValueError:
            return 0.0
    nums = re.findall(r"\b[01]\.\d+|\b0\b|\b1\b", raw)
    if nums:
        try:
            return max(0.0, min(1.0, float(nums[-1])))
        except ValueError:
            return 0.0
    return 0.0


def _resolve_judges() -> tuple[Callable, Callable, Callable, str]:
    """Pick judges based on env. Resolution order:
      1. GEMINI_API_KEY and OPENAI_API_KEY  → gemini_and_openai
      2. GEMINI_API_KEY                     → gemini_only
      3. OPENAI_API_KEY                     → openai_only
    """
    if os.environ.get("GEMINI_API_KEY") and os.environ.get("OPENAI_API_KEY"):
        return (_primary_score_framing, _secondary_hallucination_count_framing,
                _arbiter_framing, "gemini_and_openai")
    if os.environ.get("GEMINI_API_KEY"):
        return (_primary_score_framing, _secondary_hallucination_count_framing,
                _arbiter_framing, "gemini_only")
    return (_primary_score_framing, _secondary_hallucination_count_framing,
            _arbiter_framing, "openai_only")


def consensus_faithfulness(
    draft_text: str,
    chunks: list[RetrievedChunk],
    config: ConsensusConfig = ConsensusConfig(),
    primary_call: Optional[HaikuCall] = None,
    secondary_call: Optional[HaikuCall] = None,
    arbiter_call: Optional[HaikuCall] = None,
) -> ConsensusResult:
    """Three-model consensus voting on faithfulness."""
    default_p, default_s, default_a, _flavor = _resolve_judges()
    p = (primary_call or default_p)(draft_text, chunks)
    s = (secondary_call or default_s)(draft_text, chunks)
    if abs(p - s) <= config.agree_delta:
        return ConsensusResult(score=(p + s) / 2.0, primary=p, secondary=s,
                               arbiter=None, agreed=True)
    a = (arbiter_call or default_a)(draft_text, chunks)
    return ConsensusResult(score=a, primary=p, secondary=s, arbiter=a, agreed=False)


def active_flavor() -> str:
    if os.environ.get("GEMINI_API_KEY") and os.environ.get("OPENAI_API_KEY"):
        return "gemini_and_openai"
    elif os.environ.get("GEMINI_API_KEY"):
        return "gemini_only"
    return "openai_only"
