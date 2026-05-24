import pandas as pd
from pathlib import Path
from agent import process_ticket
from retriever import build_index
from config import BASE_DIR
from dotenv import load_dotenv

SAMPLE_FILE = BASE_DIR / "support_tickets" / "sample_support_tickets.csv"

def compute_exact_match(expected: str, predicted: str) -> bool:
    """Case-insensitive exact match for categorical fields."""
    if pd.isna(expected) and pd.isna(predicted):
        return True
    if pd.isna(expected) or pd.isna(predicted):
        return False
    return str(expected).strip().lower() == str(predicted).strip().lower()

def evaluate():
    print("Loading environment and corpus...")
    load_dotenv()
    build_index()

    try:
        df = pd.read_csv(SAMPLE_FILE)
    except Exception as e:
        print(f"Failed to load sample dataset: {e}")
        return

    total = len(df)
    metrics = {
        "status_exact": 0,
        "product_area_exact": 0,
        "request_type_exact": 0,
        "grounded_response": 0,
        "traceable_justification": 0
    }
    
    print(f"\nEvaluating {total} sample tickets...\n" + "-"*50)

    for idx, row in df.iterrows():
        issue = str(row.get("Issue", ""))
        subject = str(row.get("Subject", ""))
        company = str(row.get("Company", ""))
        
        # Ground truth
        gt_status = row.get("Status", "")
        gt_product_area = row.get("Product Area", "")
        gt_request_type = row.get("Request Type", "")
        
        print(f"Ticket [{idx+1}/{total}] - Subject: {subject[:30]}...")
        
        # Predict
        try:
            output = process_ticket(str(idx), issue, subject, company)
        except Exception as e:
            print(f"  [FAIL] Agent crashed on ticket {idx}: {e}")
            continue

        # Exact Matches
        status_match = compute_exact_match(gt_status, output["status"])
        pa_match = compute_exact_match(gt_product_area, output["product_area"])
        rt_match = compute_exact_match(gt_request_type, output["request_type"])
        
        metrics["status_exact"] += 1 if status_match else 0
        metrics["product_area_exact"] += 1 if pa_match else 0
        metrics["request_type_exact"] += 1 if rt_match else 0

        if not status_match:
            print(f"  [MISMATCH] Status: Expected '{gt_status}', Got '{output['status']}'")

        # Heuristic: Response Grounding
        # A response is grounded if it heavily overlaps with the retrieved docs (or is an escalation msg)
        retrieved_results = output.get("retrieved_results", [])
        retrieved_text = " ".join([r.document.page_content.lower() for r in retrieved_results])
        
        is_grounded = False
        if output["status"] == "escalated":
            is_grounded = True # Escalation messages are pre-defined and safe
        else:
            # Check if at least 20% of response words are found in context
            resp_words = set(output["response"].lower().split())
            if resp_words:
                overlap = sum(1 for w in resp_words if w in retrieved_text)
                if overlap / len(resp_words) > 0.20:
                    is_grounded = True

        metrics["grounded_response"] += 1 if is_grounded else 0
        if not is_grounded:
            print(f"  [WARN] Grounding: Response contains high out-of-context vocabulary.")

        # Heuristic: Traceable Justification
        # The justification should mention at least one retrieved title if replied, or state escalation reason
        is_traceable = False
        if output["status"] == "escalated":
            is_traceable = True
        else:
            just_lower = output["justification"].lower()
            if any(r.document.metadata.get('title', '').lower() in just_lower for r in retrieved_results if r.document.metadata.get('title')):
                is_traceable = True

        metrics["traceable_justification"] += 1 if is_traceable else 0
        if not is_traceable:
            print(f"  [WARN] Traceability: Justification did not explicitly cite a retrieved document title.")

    # Final Report
    print("\n" + "="*50)
    print("FINAL EVALUATION REPORT")
    print("="*50)
    
    score_weights = {
        "status_exact": 0.30,
        "product_area_exact": 0.15,
        "request_type_exact": 0.15,
        "grounded_response": 0.20,
        "traceable_justification": 0.20
    }
    
    final_score = 0.0
    
    for metric, count in metrics.items():
        accuracy = count / total
        weight = score_weights[metric]
        final_score += accuracy * weight
        print(f"{metric.replace('_', ' ').title().ljust(30)} : {accuracy*100:.1f}%")
        
    print("-" * 50)
    print(f"[SCORE] TOTAL HACKATHON SCORE : {final_score*10:.2f} / 10.0")
    print("="*50)

if __name__ == "__main__":
    evaluate()
