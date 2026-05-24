"""Pull few-shot examples from sample_support_tickets.csv. Sample is labeled
data — use it for tone/format priming in the drafter system prompt.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "support_tickets" / "sample_support_tickets.csv"


def load_few_shot(max_per_company: int = 2) -> list[tuple[str, str, str]]:
    """Returns (company, issue, response) triples from sample, balanced per company."""
    df = pd.read_csv(SAMPLE_CSV).fillna("")
    df = df[df["Status"] == "Replied"]
    out: list[tuple[str, str, str]] = []
    seen: dict[str, int] = {}
    for _, r in df.iterrows():
        co = (r.get("Company") or "").strip()
        if not co or co in {"None", ""}:
            continue
        if seen.get(co, 0) >= max_per_company:
            continue
        seen[co] = seen.get(co, 0) + 1
        out.append((co, str(r["Issue"])[:600], str(r["Response"])[:600]))
    return out
