# Reliable AI Decision System

An evidence-grounded retrieval-augmented generation (RAG) system for answering policy questions and making document-based decisions without guessing. The system retrieves relevant text, requires source citations, verifies evidence provenance, and abstains when the documents do not support an answer.

The included example answers policy questions such as: *“Is a customer eligible for a refund?”* The same architecture can be adapted to HR policies, compliance rules, university regulations, customer support, or internal knowledge bases.

## Why this project matters

Most document chatbots can produce fluent but unsupported answers. This project focuses on a reliability question:

> How can document-based AI systems provide evidence-grounded answers while recognizing when they should not answer?

It demonstrates retrieval, embeddings, vector search, evaluation, abstention, source citation, verification, and regression testing in one small, reproducible codebase.

## Key capabilities

- Loads local UTF-8 `.txt` policy documents.
- Splits documents into overlapping chunks and embeds them with Gemini.
- Performs cosine-similarity vector search over the top retrieved chunks.
- Generates answers only from retrieved excerpts.
- Requires answer citations using actual retrieved filenames.
- Selects an exact supporting quote internally, then validates that it occurs in a cited retrieved chunk.
- Returns `Not enough information in the documents.` when evidence is missing or the draft cannot be verified.
- Uses a second, independent evidence-sufficiency check only after an initial abstention, reducing unnecessary abstentions caused by reasonable paraphrases.
- Includes a fixed 26-case evaluation set and saved baseline-versus-improved results.

## Architecture

```text
Policy documents
  -> chunking with overlap
  -> Gemini embeddings
  -> local cosine vector search (top-k)
  -> evidence-grounded answer draft
  -> evidence / citation provenance verification
  -> answer with source OR safe abstention
```

## Measured results

The same fixed 26-case evaluation dataset was used before and after the answer-reliability improvement. The evaluator uses deterministic checks for retrieval, required facts, citations, and abstention; it does not use an LLM judge.

| Metric | Baseline | Improved system |
|---|---:|---:|
| Top-1 retrieval accuracy | 100% | 100% |
| Top-k retrieval accuracy | 100% | 100% |
| Source accuracy | 95% | 100% |
| Answer accuracy | 95% | 100% |
| Abstention accuracy | 100% | 100% |
| Passed tests | 25 / 26 | 26 / 26 |

The original failure, `refund_10`, retrieved the right policy but abstained on the paraphrase “gift voucher.” The improved system correctly answered that digital gift cards/gift vouchers cannot be refunded and cited `refund_policy.txt`.

**Reproducibility note:** the saved post-change run is a real completed run, but provider quota interruptions required resume sessions using available Gemini Flash variants. The metric comparison is valid for the fixed dataset and saved outputs; a future controlled experiment should rerun every case under one pinned model version before making model-specific research claims.

Detailed evidence is available in:

- `evaluation_results.json` — final per-case results.
- `evaluation_summary.json` — final metrics.
- `evaluation_results_baseline_step_2_3.json` — baseline per-case results.
- `evaluation_summary_baseline_step_2_3.json` — baseline metrics.

## Quick start

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Gemini

Copy `.env.example` to `.env`, then provide your own key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Never commit or share `.env`.

### 3. Run the application

```powershell
python main.py
```

Example questions:

```text
Can I get a full refund 20 days after buying something?
Is a gift voucher refundable?
What is the price of express shipping?
```

The last question should safely abstain because the documents contain no shipping-price information.

## Evaluation and tests

Run the no-cost unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the full evaluation (uses Gemini API calls and may take several minutes):

```powershell
python evaluate.py
```

The evaluator checkpoints incomplete runs in `evaluation_progress.json`, allowing a later command to resume after an API quota interruption.

## Project structure

```text
documents/                    Sample refund and shipping policies
document_loader.py            Document loading and overlapping chunking
rag.py                        Gemini embeddings and local cosine vector store
main.py                       Interactive RAG application and answer pipeline
answer_reliability.py         Evidence/citation provenance verification
evaluation_dataset.json       Fixed evaluation cases
evaluate.py                   Reproducible evaluation runner
tests/                        Offline unit tests
APPLICATION_MATERIALS.md      Resume, application, and interview-ready project copy
```

## Limitations and next research step

This is a deliberately focused prototype. Its verifier validates evidence provenance, but does not yet detect cross-document contradictions, score calibrated confidence, assess policy freshness, or defend against prompt injection in untrusted documents. The strongest next step is a measured confidence/conflict layer with adversarial evaluation cases.

## Tech stack

Python · Gemini API · Gemini embeddings · NumPy · cosine similarity · `unittest` · `python-dotenv`
