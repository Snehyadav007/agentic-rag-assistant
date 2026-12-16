"""PDF parsing, chunking and de-duplicated upserts into an in-memory Chroma collection."""

import uuid

from langchain_core.embeddings import DeterministicFakeEmbedding

from app.ingest import build_vectorstore, ingest_pdf, load_pdf, split_documents
from tests.conftest import make_pdf


def test_load_pdf_keeps_page_numbers():
    pages = load_pdf(make_pdf(["Attention heads: 8", "Dropout: 0.1"]), name="paper.pdf")
    assert [p.metadata for p in pages] == [{"source": "paper.pdf", "page": 1}, {"source": "paper.pdf", "page": 2}]
    assert "Attention heads" in pages[0].page_content


def test_split_adds_chunk_index():
    pages = load_pdf(make_pdf(["word " * 200]), name="long.pdf")
    chunks = split_documents(pages, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))


def test_reingesting_same_file_does_not_duplicate_chunks():
    store = build_vectorstore(DeterministicFakeEmbedding(size=32), collection=f"test-{uuid.uuid4().hex}")
    pdf = make_pdf(["Attention heads: 8", "Dropout: 0.1"])
    first = ingest_pdf(store, pdf, chunk_size=500, chunk_overlap=50, name="paper.pdf")
    ingest_pdf(store, pdf, chunk_size=500, chunk_overlap=50, name="paper.pdf")
    assert first == 2
    assert len(store.get()["ids"]) == 2
