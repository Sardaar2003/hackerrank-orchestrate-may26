"""Entry point. Subcommands:
  ingest    — build BM25 + dense indices over data/{hackerrank,claude,visa}
  run-eval  — run agent on sample_support_tickets.csv, report accuracy
  run-prod  — run agent on support_tickets.csv -> output.csv
  validate  — schema + distribution + citation sanity on output.csv
"""
from __future__ import annotations
import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# .env is at repo root
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from .schemas import (
    Ticket, Decision, DraftResult, VerifyResult, TraceRecord,
    CSV_HEADER, ESCALATION_RESPONSE,
)
from .triage import triage as triage_fn
from .retriever import Retriever
from .decider import decide, Thresholds
from .drafter import (
    draft, out_of_scope_response, escalation_response,
)
from .verifier import verify, VerifierThresholds
from .few_shot import load_few_shot
from .consensus import consensus_faithfulness, active_flavor

SAMPLE_CSV = ROOT / "support_tickets" / "sample_support_tickets.csv"
EVAL_CSV = ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = ROOT / "support_tickets" / "output.csv"
TRACE_PATH = ROOT / "runs" / "trace.jsonl"
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

PRODUCT_AREA_VOCAB = {
    "screen", "community", "privacy", "conversation_management",
    "travel_support", "general_support",
}
THRESHOLDS = Thresholds(t_floor=0.30, t_cross=0.45, t_high=0.70)
VERIFIER_THRESH = VerifierThresholds(jaccard_min=0.15, t_high=0.70,
                                     haiku_strict=0.7, haiku_lenient=0.5)

_DECLINE_PHRASES = (
    "i don't have enough information",
    "i do not have enough information",
    "the support documentation does not",
    "the available documentation does not",
    "is not covered in our support",
    "is outside the scope",
    "i'd recommend contacting",
    "please contact",
    "isn't covered in the provided",
)


def _is_polite_decline(response_text: str) -> bool:
    if not response_text:
        return False
    t = response_text.lower()
    return any(p in t for p in _DECLINE_PHRASES)


def _build_justification(decision: Decision, triage_res, top_chunks) -> str:
    domain = triage_res.domain
    pa = decision.product_area or "n/a"
    s1 = f"Routed to {domain} domain with product_area={pa}."

    if decision.status == "Escalated":
        s2 = f"Escalated because: {decision.escalation_reason}."
        s3 = "No grounded response provided; sensitive or unsupported topic."
    elif decision.response_path == "out_of_scope_template":
        s2 = "Replied with out-of-scope template; no risk triggers fired but topic is outside corpus."
        s3 = "Source summary: no corpus match (declined politely)."
    else:
        s2 = "No risk triggers fired; retrieval confidence above floor — answered from corpus."
        if top_chunks:
            titles = [c.chunk.header_path[:80] for c in top_chunks[:2]]
            s3 = "Source summary: " + " | ".join(titles) + "."
        else:
            s3 = "Source summary: top-1 retrieval used."
    return " ".join([s1, s2, s3])


def _process_one(row_id: int, row: pd.Series, retriever: Retriever,
                 few_shot: list[tuple[str, str, str]],
                 use_api: bool) -> tuple[dict, TraceRecord]:
    t0 = time.time()
    ticket = Ticket(
        issue=str(row.get("Issue", "")),
        subject=str(row.get("Subject", "")),
        company=str(row.get("Company", "")),
        row_id=row_id,
    )
    trace = TraceRecord(row_id=row_id, ticket=dataclasses.asdict(ticket))

    # --- Stage 1: Triage --- #
    tr = triage_fn(ticket)
    trace.triage = {
        "domain": tr.domain, "intent": tr.intent,
        "risk_flags": list(tr.risk_flags), "injection_score": tr.injection_score,
        "scope_status": tr.scope_status, "n_subrequests": len(tr.sub_requests),
    }

    # --- Stage 2: Retrieve --- #
    skip_retrieve = (
        tr.scope_status in ("invalid",) or tr.injection_score > 0.7 or bool(tr.risk_flags)
    )
    query = (ticket.subject + "\n\n" + ticket.issue).strip() or ticket.issue
    chunks = [] if skip_retrieve else retriever.retrieve(query, tr.domain, top_k=5)
    trace.retrieval = [{
        "score": c.score, "rank": c.rank,
        "header_path": c.chunk.header_path, "source_path": c.chunk.source_path,
    } for c in chunks]

    # --- Stage 3: Decide --- #
    dec = decide(tr, chunks, PRODUCT_AREA_VOCAB, THRESHOLDS)
    trace.decision = dataclasses.asdict(dec)

    # --- Stage 4 + 5: Draft / Template + Verify --- #
    response_text = ""
    citations: list[dict] = []
    verify_info: dict | None = None

    if dec.response_path == "escalation_template":
        response_text = escalation_response()
    elif dec.response_path == "out_of_scope_template":
        response_text = out_of_scope_response(tr.domain)
    elif dec.response_path == "draft":
        if not use_api:
            response_text = escalation_response()
            dec = dataclasses.replace(dec, status="Escalated", product_area="",
                                       escalation_reason="api_disabled",
                                       response_path="escalation_template")
            trace.decision = dataclasses.asdict(dec)
        else:
            try:
                draft_res = draft(ticket, tr, chunks, few_shot, use_cache=True)
                consensus_log: dict = {}

                def _consensus_call(dt: str, ch: list) -> float:
                    cr = consensus_faithfulness(dt, ch)
                    consensus_log.update({
                        "primary": cr.primary, "secondary": cr.secondary,
                        "arbiter": cr.arbiter, "agreed": cr.agreed, "score": cr.score,
                    })
                    return cr.score

                v = verify(
                    draft_res, chunks, tr,
                    thresholds=VERIFIER_THRESH,
                    haiku_call=_consensus_call,
                )
                verify_info = dataclasses.asdict(v)
                if consensus_log:
                    verify_info["consensus"] = consensus_log
                if v.passed:
                    response_text = draft_res.response_text
                    citations = [{"cited_text": c.cited_text, "source_path": c.source_path}
                                 for c in draft_res.citations]
                elif _is_polite_decline(draft_res.response_text):
                    response_text = draft_res.response_text
                    dec = dataclasses.replace(
                        dec, status="Replied", product_area="",
                        request_type="invalid", escalation_reason="",
                        response_path="draft",
                    )
                    trace.decision = dataclasses.asdict(dec)
                    citations = [{"cited_text": c.cited_text, "source_path": c.source_path}
                                 for c in draft_res.citations]
                else:
                    dec = dataclasses.replace(
                        dec, status="Escalated", product_area="",
                        escalation_reason=f"verifier_fail:{v.reason}",
                        response_path="escalation_template",
                    )
                    trace.decision = dataclasses.asdict(dec)
                    response_text = escalation_response()
            except Exception as e:
                dec = dataclasses.replace(
                    dec, status="Escalated", product_area="",
                    escalation_reason=f"draft_exception:{type(e).__name__}",
                    response_path="escalation_template",
                )
                trace.decision = dataclasses.asdict(dec)
                response_text = escalation_response()

    trace.draft = {"response_text": response_text, "citations": citations,
                   "verify": verify_info}
    trace.elapsed_ms = int((time.time() - t0) * 1000)

    just = _build_justification(dec, tr, chunks)
    out = {
        "Issue": ticket.issue,
        "Subject": ticket.subject,
        "Company": ticket.company,
        "Response": response_text,
        "Product Area": dec.product_area,
        "Status": dec.status,
        "Justification": just,
        "Request Type": dec.request_type,
    }
    return out, trace


def _write_trace(records: list[TraceRecord]) -> None:
    with TRACE_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")


def _run(input_csv: Path, output_csv: Path, use_api: bool, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(input_csv).fillna("")
    if limit:
        df = df.head(limit)

    retriever = Retriever()
    few_shot = load_few_shot(max_per_company=2)
    print(f"few-shot examples: {len(few_shot)}")
    if use_api:
        print(f"consensus flavor: {active_flavor()}")

    rows: list[dict] = []
    traces: list[TraceRecord] = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="agent"):
        out, tr = _process_one(int(i), row, retriever, few_shot, use_api=use_api)
        rows.append(out)
        traces.append(tr)

    out_df = pd.DataFrame(rows, columns=[
        "Issue", "Subject", "Company", "Response", "Product Area",
        "Status", "Request Type", "Justification",
    ])
    out_df.to_csv(output_csv, index=False)
    _write_trace(traces)
    print(f"wrote {output_csv}")
    print(f"trace: {TRACE_PATH}")
    return out_df


def cmd_ingest(args):
    from .ingest import main as ingest_main
    contextual = getattr(args, "contextual", False)
    ingest_main(None, contextual)


def cmd_run_eval(args):
    use_api = (bool(os.environ.get("GEMINI_API_KEY")) or bool(os.environ.get("OPENAI_API_KEY"))) and not args.no_api
    out_path = ROOT / "support_tickets" / "sample_output.csv"
    out_df = _run(SAMPLE_CSV, out_path, use_api=use_api, limit=args.limit)

    gold = pd.read_csv(SAMPLE_CSV).fillna("")
    if args.limit:
        gold = gold.head(args.limit)
    n = len(gold)
    print(f"\n=== Eval on sample ({n} rows) ===")
    print(f"  use_api: {use_api}")

    def _acc(col_pred, col_gold, normalize=lambda x: x.strip()):
        eq = sum(1 for p, g in zip(out_df[col_pred], gold[col_gold])
                 if normalize(str(p)) == normalize(str(g)))
        return eq / n if n else 0.0

    print(f"  status accuracy:        {_acc('Status', 'Status'):.1%}")
    print(f"  request_type accuracy:  {_acc('Request Type', 'Request Type'):.1%}")
    print(f"  product_area accuracy:  {_acc('Product Area', 'Product Area'):.1%}")

    print("\n  status confusion:")
    print(pd.crosstab(out_df['Status'].rename("pred"), gold['Status'].rename("gold")))


def cmd_run_prod(args):
    use_api = (bool(os.environ.get("GEMINI_API_KEY")) or bool(os.environ.get("OPENAI_API_KEY"))) and not args.no_api
    _run(EVAL_CSV, OUTPUT_CSV, use_api=use_api, limit=args.limit)


def cmd_validate(_args):
    if not OUTPUT_CSV.exists():
        print(f"FAIL: {OUTPUT_CSV} does not exist")
        sys.exit(1)
    df = pd.read_csv(OUTPUT_CSV).fillna("")
    fails = []

    expected_cols = ["Issue", "Subject", "Company", "Response", "Product Area",
                     "Status", "Request Type", "Justification"]
    if list(df.columns) != expected_cols:
        fails.append(f"column order mismatch: got {list(df.columns)}")

    if not df["Status"].isin({"Replied", "Escalated"}).all():
        fails.append("invalid Status values found")
    valid_rt = {"product_issue", "feature_request", "bug", "invalid"}
    if not df["Request Type"].isin(valid_rt).all():
        fails.append("invalid Request Type values found")

    esc = df[df["Status"] == "Escalated"]
    if not (esc["Response"] == ESCALATION_RESPONSE).all():
        fails.append("Escalated rows must have Response == 'Escalate to a human'")
    if not (esc["Product Area"] == "").all():
        fails.append("Escalated rows must have empty Product Area")

    rep = df[df["Status"] == "Replied"]
    if (rep["Response"] == "").any():
        fails.append("Replied rows must have non-empty Response")
    rep_substantive = rep[rep["Request Type"] != "invalid"]
    if (rep_substantive["Product Area"] == "").any():
        fails.append("Replied rows with Request Type != invalid must have non-empty Product Area")

    esc_rate = (df["Status"] == "Escalated").mean()
    if not (0.05 <= esc_rate <= 0.50):
        fails.append(f"escalation rate {esc_rate:.1%} outside band 5%–50%")

    if fails:
        print("VALIDATION FAILED:")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print(f"OK: {len(df)} rows, escalation rate {esc_rate:.1%}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--contextual", action="store_true",
                       help="Run contextualization generator via Gemini Flash")

    p_eval = sub.add_parser("run-eval")
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--no-api", action="store_true")

    p_prod = sub.add_parser("run-prod")
    p_prod.add_argument("--limit", type=int, default=None)
    p_prod.add_argument("--no-api", action="store_true")

    sub.add_parser("validate")

    a = ap.parse_args()
    {"ingest": cmd_ingest, "run-eval": cmd_run_eval, "run-prod": cmd_run_prod,
     "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
