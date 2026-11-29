"""Read PDF, DOCX, TXT and MD files into plain text, then cut the text into chunks."""
from pathlib import Path

ALLOWED_TYPES = (".pdf", ".docx", ".txt", ".md")


def load_text(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    if ext == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(path).paragraphs)
    if ext in (".txt", ".md"):
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {ext}")


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Cut text into overlapping chunks, preferring to break at paragraph or sentence ends."""
    text = text.strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > size // 2:
                end = start + cut + 1
        chunk = text[start:end].strip()
        if len(chunk) >= 30:  # drop tiny noise chunks
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
