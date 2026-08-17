"""Step 2.2: ask questions about .txt documents using small, local RAG."""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from answer_reliability import INSUFFICIENT_INFORMATION, verify_and_finalize
from document_loader import load_text_documents, make_chunks
from rag import GeminiEmbeddings, build_vector_store

DOCUMENTS_DIR = Path("documents")
TOP_K = 3


def answer_question(question: str, retrieved_chunks: list[dict], client=None) -> str:
    """Answer from retrieved evidence, then apply a provenance verification guard."""
    context = "\n\n".join(
        f"[Source: {chunk['source']} | chunk {chunk['chunk_number']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    )
    instructions = f"""You are an evidence-grounded policy decision assistant. Answer using only the supplied document excerpts; never use outside knowledge.

First decide whether one or more excerpts directly answer the question. Interpret ordinary paraphrases and semantically equivalent terms when the policy meaning is clear. Do not require the question to repeat the policy's exact wording. However, do not infer facts that the excerpts do not support.

Return exactly two tagged sections and nothing else:
<evidence>
An exact, contiguous quotation from a single excerpt that supports the answer, including no source label.
</evidence>
<answer>
A concise answer grounded in that quotation. End with a separate line exactly formatted as: Sources: filename.txt
</answer>

If the excerpts genuinely do not answer the question, return exactly:
<evidence></evidence>
<answer>{INSUFFICIENT_INFORMATION}</answer>

Only cite filenames shown in the excerpts. Do not abstain merely because the question uses reasonable synonymous wording; abstain when the needed fact is absent or ambiguous."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
    # Keep the Gemini client in a named variable for the whole request.
    # A temporary client can be garbage-collected and closed before the SDK sends it.
    gemini_client = client or genai.Client(api_key=api_key)
    request = f"Document excerpts:\n{context}\n\nQuestion: {question}"
    response = gemini_client.models.generate_content(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash"),
        contents=request,
        config=types.GenerateContentConfig(system_instruction=instructions),
    )
    answer = verify_and_finalize(response.text.strip(), retrieved_chunks)
    if answer != INSUFFICIENT_INFORMATION:
        return answer

    # A second, deliberately independent pass is only used when the first pass
    # abstains. It catches unnecessary abstentions caused by wording differences
    # while retaining a strict abstention option for genuinely missing facts.
    verification_instructions = f"""You verify whether document evidence is sufficient to answer a question. A prior cautious answer abstained. Independently inspect the supplied excerpts.

Treat ordinary paraphrases and semantically equivalent user wording as relevant when a policy statement clearly resolves the same decision. Do not use outside knowledge and do not answer if the policy leaves the needed fact ambiguous.

Return exactly these tagged sections:
<evidence>an exact contiguous quote from one excerpt, with no source label</evidence>
<answer>a concise grounded answer followed by a separate line: Sources: filename.txt</answer>

When the documents do not resolve the question, return exactly:
<evidence></evidence><answer>{INSUFFICIENT_INFORMATION}</answer>"""
    verification_response = gemini_client.models.generate_content(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash"),
        contents=request,
        config=types.GenerateContentConfig(system_instruction=verification_instructions),
    )
    return verify_and_finalize(verification_response.text.strip(), retrieved_chunks)


def build_rag_pipeline(documents_dir: Path = DOCUMENTS_DIR):
    """Build the shared Step 2.2 retrieval pipeline once for app or evaluation use."""
    documents = load_text_documents(documents_dir)
    chunks = make_chunks(documents)
    embedder = GeminiEmbeddings()
    store = build_vector_store(chunks, embedder)
    return embedder, store, len(documents), len(chunks)


def query_documents(question: str, embedder, store, top_k: int = TOP_K) -> tuple[str, list[dict]]:
    """Run the normal retrieval and answer flow used by the command-line app."""
    retrieved = store.search(embedder.embed([question])[0], top_k=top_k)
    return answer_question(question, retrieved), retrieved


def main() -> None:
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")

    embedder, store, document_count, chunk_count = build_rag_pipeline()
    print(f"Ready: indexed {chunk_count} chunks from {document_count} .txt file(s).")
    print("Type 'quit' to stop.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        answer, retrieved = query_documents(question, embedder, store)
        print(f"\nAnswer: {answer}")
        print("Sources:")
        for chunk in retrieved:
            print(f"- {chunk['source']} (chunk {chunk['chunk_number']}, relevance {chunk['score']:.2f})")
        print()


if __name__ == "__main__":
    main()
