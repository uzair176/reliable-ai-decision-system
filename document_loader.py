"""Load plain-text documents and split them into small overlapping chunks."""

from pathlib import Path


def load_text_documents(documents_dir: str | Path) -> list[dict]:
    """Return every .txt document as {source, text}."""
    directory = Path(documents_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Documents folder not found: {directory}")

    documents = []
    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append({"source": path.name, "text": text})
    return documents


def split_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    """Split text by characters, preferring a word boundary near each end."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def make_chunks(documents: list[dict], chunk_size: int = 700, overlap: int = 120) -> list[dict]:
    """Attach source filename and zero-based chunk number to each text chunk."""
    chunks = []
    for document in documents:
        for chunk_number, text in enumerate(split_text(document["text"], chunk_size, overlap)):
            chunks.append({"source": document["source"], "chunk_number": chunk_number, "text": text})
    return chunks
