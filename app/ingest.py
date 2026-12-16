"""PDF ingestion: parse pages, split into chunks, and upsert into a Chroma vector store."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_pdf(source: str | Path | bytes, name: str | None = None) -> list[Document]:
    """Return one Document per non-empty page, tagged with file name and page number."""
    if isinstance(source, (bytes, bytearray)):
        reader = PdfReader(io.BytesIO(source))
        name = name or "upload.pdf"
    else:
        path = Path(source)
        reader = PdfReader(str(path))
        name = name or path.name

    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Document(page_content=text, metadata={"source": name, "page": number}))
    return pages


def split_documents(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split pages into overlapping chunks; each chunk keeps its page metadata plus a chunk index."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(pages)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = index
    return chunks


def chunk_id(chunk: Document) -> str:
    """Stable id, so re-uploading the same file updates chunks instead of duplicating them."""
    key = f"{chunk.metadata.get('source')}|{chunk.metadata.get('page')}|{chunk.page_content}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def build_vectorstore(embeddings: Embeddings, collection: str, persist_dir: str | None = None):
    """Create (or reopen) a Chroma collection. persist_dir=None keeps it in memory."""
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )


def ingest_pdf(
    vectorstore, source: str | Path | bytes, chunk_size: int, chunk_overlap: int, name: str | None = None
) -> int:
    """Parse, chunk and upsert one PDF. Returns the number of chunks stored."""
    pages = load_pdf(source, name=name)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    if chunks:
        vectorstore.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return len(chunks)
