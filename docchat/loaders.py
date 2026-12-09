"""Read PDF, DOCX, TXT and MD files with LangChain loaders, then cut them into chunks."""
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ALLOWED_TYPES = (".pdf", ".docx", ".txt", ".md")

# One LangChain loader per file type. TextLoader gets an explicit encoding so a
# UTF-8 file with Arabic text reads the same on Windows, Linux and macOS.
_LOADERS = {
    ".pdf": (PyPDFLoader, {}),
    ".docx": (Docx2txtLoader, {}),
    ".txt": (TextLoader, {"encoding": "utf-8"}),
    ".md": (TextLoader, {"encoding": "utf-8"}),
}


def load_documents(paths: list[str]) -> list[Document]:
    """Turn each file into LangChain Documents (one per PDF page, one per other file)."""
    documents = []
    for path in paths:
        suffix = Path(path).suffix.lower()
        if suffix not in _LOADERS:
            raise ValueError(f"Unsupported file type: {suffix}")
        loader_class, options = _LOADERS[suffix]
        documents.extend(loader_class(path, **options).load())
    return documents


def split_documents(documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 100) -> list[Document]:
    """Cut the documents into overlapping chunks, then drop blanks and duplicates."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks, seen = [], set()
    for chunk in splitter.split_documents(documents):
        text = chunk.page_content.strip()
        if text and text not in seen:  # the same paragraph can appear in two files
            seen.add(text)
            chunks.append(chunk)
    return chunks

