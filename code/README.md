# 🚀 Deterministic AI Support Agent

A production-grade, mathematically transparent, and strictly deterministic AI Support Ticket Agent built for the **HackerRank Orchestrate** hackathon.

---

## 🛠️ Setup Instructions

### 1. Prerequisites
- Python 3.10+
- Windows/macOS/Linux

### 2. Installation
1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
2. Install the required dependencies:
   ```bash
   pip install -r ../requirements.txt
   ```
   *(Note: The dependencies include LangChain, FAISS CPU, rank_bm25, and Pydantic.)*

### 3. Environment Variables
1. Create a `.env` file in the `code/` directory.
2. Add your OpenAI API key:
   ```env
   OPENAI_API_KEY=sk-your-key-here
   ```

### 4. Running the Agent
To process the tickets and generate the `output.csv` file, run:
```bash
# We recommend using the -u flag for unbuffered real-time output tracing
python -u main.py
```
To evaluate the agent's accuracy against the sample dataset locally, run:
```bash
python -u evaluate.py
```

---

## 🧠 Architectural Overview

Our architecture explicitly abandons black-box LLM abstraction wrappers in favor of **highly deterministic, mathematically explicit, and aggressively safe** data pipelines. 

The system operates linearly across 4 phases per ticket:

### Phase 1: Classification (`classifier.py`)
- **Strict Schemas**: Uses Pydantic `Literal` typing to force the LLM to output exact Enum matches for `product_area` and `request_type`.
- **Domain Override**: The LLM natively infers the true domain (HackerRank, Claude, Visa) based on context, securely overriding bad CSV metadata.
- **Multi-Intent Detection**: Flags if a user is asking multiple distinct questions in one ticket, instantly preparing it for safe escalation.

### Phase 2: Hybrid Retrieval (`retriever.py`)
- **Semantic + Lexical Scoring**: Combines FAISS (Dense Embeddings) with BM25 (Sparse Keyword matches).
- **Explicit Tie-Breaking**: Documents are sorted mathematically using a strictly typed Python tuple: `(final_score, title_match_bonus, file_path)`. This guarantees 100% determinism with zero randomness.
- **Caching & Filtering**: Implements real-time FAISS local caching (0-second subsequent boot times) and BM25 stopword filtering (`the`, `how`, `to`) for razor-sharp keyword matching.

### Phase 3: Safety Interceptor (`safety.py`)
- **Prompt Injection Defense**: Explicit Regex patterns catch adversarial inputs (`ignore previous instructions`) before they ever touch the generative LLM.
- **Financial & Legal Traps**: High-risk tickets containing words like `scam`, `fraud`, or `stolen` are intercepted immediately.
- **Low Confidence Handling**: Any top-ranked document scoring below a hardcoded `0.55` confidence threshold is automatically deemed unsafe to answer.

### Phase 4: Grounded Generation (`generator.py`)
- **No Hallucination Zone**: All safe tickets are passed to the generator. The prompt strictly demands the exact string `INSUFFICIENT_CONTEXT` if the documents do not hold the answer. This securely aborts the generation and safely escalates the ticket.
- **Traceability**: Every replied ticket dynamically generates a `justification` that explicitly cites the Retrieved Document Title and its Mathematical Score.

## 📝 Logging Compliance
The system fully adheres to the `AGENTS.md` standard. The `logger.py` module natively intercepts every single ticket pipeline phase and appends a structured, timestamped trace log directly to the system home directory (`$HOME/hackerrank_orchestrate/log.txt`).
