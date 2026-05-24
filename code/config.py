import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables from .env
load_dotenv()

# Define Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TICKETS_FILE = BASE_DIR / "support_tickets" / "support_tickets.csv"
OUTPUT_FILE = BASE_DIR / "support_tickets" / "output.csv"

# Ensure output directory exists
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Centralized Scoring & Safety Thresholds
CONFIDENCE_THRESHOLD = 0.55
RETRIEVAL_WEIGHTS = {
    "dense": 0.65,
    "sparse": 0.25,
    "title_bonus_max": 0.20
}

# Standardized Fallback / Escalation Messages
FALLBACK_MESSAGES = {
    "financial_risk": "Your issue contains sensitive financial or security information. For your safety, it has been escalated to our specialized support team.",
    "ambiguous": "Your request appears to be complex or covers multiple distinct issues. It has been escalated to a human agent for detailed review.",
    "low_confidence": "We want to ensure you get the most accurate answer. Your query requires human review and has been escalated.",
    "insufficient_context": "Your issue requires specific internal review and has been escalated to our human agents as we could not automatically find the steps to resolve it."
}

# LLM Configuration
def get_llm():
    return ChatOpenAI(temperature=0, model="gpt-4o-mini")

def get_embeddings():
    # Set chunk_size to a small number to prevent token limit errors since we don't chunk text
    return OpenAIEmbeddings(model="text-embedding-3-small", chunk_size=10)
