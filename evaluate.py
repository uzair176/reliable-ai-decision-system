"""Step 2.3: run a reproducible evaluation of the existing RAG pipeline.

This script deliberately uses simple deterministic checks rather than an LLM judge:
retrieval is correct when the expected source plus expected text appears in results;
answers are correct when each required fact group has a matching phrase.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from main import build_rag_pipeline, query_documents

DATASET_PATH = Path("evaluation_dataset.json")
RESULTS_PATH = Path("evaluation_results.json")
SUMMARY_PATH = Path("evaluation_summary.json")
PROGRESS_PATH = Path("evaluation_progress.json")
# Gemini's free tier may allow only five generation requests per minute.
# 13 seconds keeps the normal run below that limit.
MIN_SECONDS_BETWEEN_ANSWERS = 13


def normalize(text: str) -> str:
    """Small normalization makes word case and punctuation irrelevant."""
    return " ".join(text.lower().replace("-", " ").replace("–", " ").split())


def contains_any(text: str, options: list[str]) -> bool:
    normalized_text = normalize(text)
    return any(normalize(option) in normalized_text for option in options)


def is_abstention(answer: str) -> bool:
    answer = normalize(answer)
    return "not enough information" in answer and "document" in answer


def extracted_citations(answer: str) -> list[str]:
    """Read filenames from the `Sources:` line required by main.answer_question."""
    citations = []
    for line in answer.splitlines():
        if line.lower().strip().startswith("sources:"):
            citations.extend(part.strip() for part in line.split(":", 1)[1].split(",") if part.strip())
    return citations


def chunk_is_relevant(chunk: dict, case: dict) -> bool:
    if chunk["source"] not in case["expected_sources"]:
        return False
    keywords = case.get("expected_retrieval_keywords", [])
    return not keywords or all(contains_any(chunk["text"], [keyword]) for keyword in keywords)


def score_case(case: dict, answer: str, retrieved_chunks: list[dict]) -> dict:
    """Score one model response using only dataset rules and returned evidence."""
    retrieved_sources = [chunk["source"] for chunk in retrieved_chunks]
    citations = extracted_citations(answer)
    abstained = is_abstention(answer)

    if case["should_abstain"]:
        return {
            "top_1_retrieval_pass": None,
            "top_k_retrieval_pass": None,
            "source_pass": None,
            "answer_pass": None,
            "abstention_pass": abstained,
            "overall_pass": abstained,
            "citations": citations,
            "retrieved_sources": retrieved_sources,
            "failure_reasons": [] if abstained else ["Expected abstention, but the answer did not say information was insufficient."],
        }

    top_1_pass = bool(retrieved_chunks) and chunk_is_relevant(retrieved_chunks[0], case)
    top_k_pass = any(chunk_is_relevant(chunk, case) for chunk in retrieved_chunks)
    source_pass = bool(citations) and all(source in citations for source in case["expected_sources"])
    answer_pass = all(contains_any(answer, group) for group in case["expected_fact_groups"])
    reasons = []
    if not top_1_pass:
        reasons.append("Expected source/relevant text was not the first retrieved result.")
    if not top_k_pass:
        reasons.append("Expected source/relevant text was absent from the retrieved top-k results.")
    if not source_pass:
        reasons.append("Answer did not cite every expected source filename.")
    if not answer_pass:
        reasons.append("Answer did not include every required expected fact group.")
    return {
        "top_1_retrieval_pass": top_1_pass,
        "top_k_retrieval_pass": top_k_pass,
        "source_pass": source_pass,
        "answer_pass": answer_pass,
        "abstention_pass": None,
        "overall_pass": top_k_pass and source_pass and answer_pass,
        "citations": citations,
        "retrieved_sources": retrieved_sources,
        "failure_reasons": reasons,
    }


def percentage(numerator: int, denominator: int) -> float:
    return round(100 * numerator / denominator, 2) if denominator else 0.0


def make_summary(results: list[dict]) -> dict:
    answerable = [result for result in results if not result["should_abstain"]]
    abstention_cases = [result for result in results if result["should_abstain"]]
    return {
        "total_tests": len(results),
        "answerable_tests": len(answerable),
        "abstention_tests": len(abstention_cases),
        "passed_tests": sum(result["overall_pass"] for result in results),
        "failed_tests": sum(not result["overall_pass"] for result in results),
        "top_1_retrieval_accuracy": percentage(sum(result["top_1_retrieval_pass"] for result in answerable), len(answerable)),
        "top_k_retrieval_accuracy": percentage(sum(result["top_k_retrieval_pass"] for result in answerable), len(answerable)),
        "source_accuracy": percentage(sum(result["source_pass"] for result in answerable), len(answerable)),
        "answer_accuracy": percentage(sum(result["answer_pass"] for result in answerable), len(answerable)),
        "abstention_accuracy": percentage(sum(result["abstention_pass"] for result in abstention_cases), len(abstention_cases)),
    }


def print_report(summary: dict, results: list[dict]) -> None:
    print("\nStep 2.3 evaluation report")
    print(f"Total Tests: {summary['total_tests']}")
    print(f"Top-1 Retrieval Accuracy: {summary['top_1_retrieval_accuracy']}%")
    print(f"Top-K Retrieval Accuracy: {summary['top_k_retrieval_accuracy']}%")
    print(f"Source Accuracy: {summary['source_accuracy']}%")
    print(f"Answer Accuracy: {summary['answer_accuracy']}%")
    print(f"Abstention Accuracy: {summary['abstention_accuracy']}%")
    print(f"Passed Tests: {summary['passed_tests']}")
    print(f"Failed Tests: {summary['failed_tests']}")
    for result in results:
        if result["overall_pass"]:
            continue
        print("\n--- Failed test ---")
        print(f"ID: {result['id']}")
        print(f"Question: {result['question']}")
        print(f"Expected source: {result['expected_sources'] or 'No source; should abstain'}")
        print(f"Retrieved sources: {result['retrieved_sources']}")
        print(f"Expected facts: {result['expected_fact_groups'] or 'Not enough information'}")
        print(f"Answer: {result['answer']}")
        print("Reason: " + " ".join(result["failure_reasons"]))


def save_progress(results: list[dict]) -> None:
    """Save completed cases immediately so a quota interruption can resume later."""
    temporary_path = PROGRESS_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    temporary_path.replace(PROGRESS_PATH)


def load_progress() -> list[dict]:
    if not PROGRESS_PATH.exists():
        return []
    payload = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    return payload.get("results", [])


def is_rate_limit_error(error: Exception) -> bool:
    return getattr(error, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(error)


def is_daily_quota_error(error: Exception) -> bool:
    return "GenerateRequestsPerDay" in str(error)


def is_temporary_server_error(error: Exception) -> bool:
    return getattr(error, "code", None) in {500, 502, 503, 504} or "UNAVAILABLE" in str(error)


def main() -> None:
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key before evaluating.")

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    embedder, store, _, _ = build_rag_pipeline()
    results = load_progress()
    completed_ids = {result["id"] for result in results}
    if results:
        print(f"Resuming: {len(results)} completed test(s) loaded from {PROGRESS_PATH}.")

    last_answer_time = 0.0
    for number, case in enumerate(cases, start=1):
        if case["id"] in completed_ids:
            continue
        print(f"Running {number}/{len(cases)}: {case['id']}")
        wait_seconds = MIN_SECONDS_BETWEEN_ANSWERS - (time.monotonic() - last_answer_time)
        if wait_seconds > 0:
            print(f"Waiting {wait_seconds:.0f}s to stay within the free-tier request limit...")
            time.sleep(wait_seconds)
        for attempt in range(5):
            try:
                answer, retrieved_chunks = query_documents(case["question"], embedder, store)
                last_answer_time = time.monotonic()
                break
            except Exception as error:
                if is_daily_quota_error(error):
                    print("Daily free-tier generation limit reached. Progress is saved; run this command again after your Gemini quota resets.")
                    return
                if is_temporary_server_error(error):
                    if attempt == 4:
                        raise
                    delay = 20 * (attempt + 1)
                    print(f"Gemini is temporarily busy. Waiting {delay}s, then retrying this test...")
                    time.sleep(delay)
                    continue
                if not is_rate_limit_error(error) or attempt == 4:
                    raise
                print("Free-tier quota reached. Waiting 35 seconds, then retrying this test...")
                time.sleep(35)
        score = score_case(case, answer, retrieved_chunks)
        results.append({
            **case,
            **score,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
        })
        save_progress(results)

    summary = make_summary(results)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET_PATH),
        "top_k": 3,
        "scoring_method": "Deterministic source, text-keyword, citation, and fact-group checks; no LLM judge.",
        "summary": summary,
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_report(summary, results)
    print(f"\nSaved detailed results to {RESULTS_PATH} and summary to {SUMMARY_PATH}.")
    if PROGRESS_PATH.exists():
        PROGRESS_PATH.unlink()


if __name__ == "__main__":
    main()
