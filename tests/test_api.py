"""API behaviour with a stub agent: answers, caching, SSE streaming and upload validation."""

from fastapi.testclient import TestClient

from app.api import create_app
from app.cache import MemoryCache
from app.graph import build_graph
from app.service import RagService
from tests.conftest import make_pdf


def client_for(stub_components, ingested: list | None = None):
    graph = build_graph(stub_components())
    cache = MemoryCache()

    def ingest_fn(data, filename):
        ingested.append(filename) if ingested is not None else None
        return 3

    app = create_app(service_factory=lambda: RagService(graph, cache, ingest_fn))
    return TestClient(app), cache


def test_health(stub_components):
    client, _ = client_for(stub_components)
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_with_sources_then_serves_from_cache(stub_components):
    client, _ = client_for(stub_components)
    first = client.post("/ask", json={"question": "How many attention heads?"}).json()
    assert first["answer"].startswith("Eight heads")
    assert first["sources"] == [{"source": "paper.pdf", "page": 5}]
    assert first["cached"] is False
    second = client.post("/ask", json={"question": "how many   ATTENTION heads?"}).json()
    assert second["cached"] is True


def test_stream_emits_steps_then_answer(stub_components):
    client, _ = client_for(stub_components)
    body = client.post("/ask/stream", json={"question": "How many attention heads?"}).text
    events = [line.split(": ", 1)[1] for line in body.splitlines() if line.startswith("event: ")]
    assert events[0] == "step" and events[-1] == "answer"
    assert events.count("step") == 4  # route, retrieve, grade, generate


def test_ingest_rejects_non_pdf(stub_components):
    client, _ = client_for(stub_components)
    response = client.post("/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_ingest_pdf_clears_cache(stub_components):
    names: list = []
    client, cache = client_for(stub_components, names)
    client.post("/ask", json={"question": "How many attention heads?"})
    assert cache.get("How many attention heads?") is not None
    response = client.post("/ingest", files={"file": ("paper.pdf", make_pdf(["hello"]), "application/pdf")})
    assert response.json() == {"file": "paper.pdf", "chunks": 3}
    assert names == ["paper.pdf"]
    assert cache.get("How many attention heads?") is None


def test_question_validation(stub_components):
    client, _ = client_for(stub_components)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_sync_and_async_paths_give_the_same_answer(stub_components):
    import asyncio

    service = RagService(build_graph(stub_components()), MemoryCache())
    sync_result = service.ask("How many attention heads?")
    service.cache.clear()
    async_result = asyncio.run(service.aask("How many attention heads?"))
    assert sync_result == async_result
