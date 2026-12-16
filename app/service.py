"""Builds the real agent from settings and runs questions through it (with caching)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator

from app.cache import make_cache
from app.config import Settings
from app.graph import build_graph, initial_state, sources_of


class RagService:
    def __init__(self, graph, cache, ingest_fn=None):
        self.graph = graph
        self.cache = cache
        self._ingest_fn = ingest_fn

    # -- questions ---------------------------------------------------------------------------
    def ask(self, question: str) -> dict:
        cached = self.cache.get(question)
        if cached:
            return {**cached, "cached": True}
        state = self.graph.invoke(initial_state(question), config={"recursion_limit": 30})
        result = to_response(state)
        if result["grounded"]:  # only cache answers that passed the hallucination check
            self.cache.set(question, result)
        return {**result, "cached": False}

    def stream(self, question: str) -> Iterator[tuple[str, dict]]:
        """Yield ("step", {...}) for every node the agent runs, then ("answer", {...})."""
        cached = self.cache.get(question)
        if cached:
            yield "answer", {**cached, "cached": True}
            return
        state = initial_state(question)
        for update in self.graph.stream(state, stream_mode="updates", config={"recursion_limit": 30}):
            for node, values in update.items():
                state.update(values or {})
                yield "step", {"node": node, "trace": (values or {}).get("steps", [])[-1:]}
        result = to_response(state)
        if result["grounded"]:
            self.cache.set(question, result)
        yield "answer", {**result, "cached": False}

    # -- async versions used by the API, so one slow LLM call doesn't block other requests ------
    async def aask(self, question: str) -> dict:
        cached = self.cache.get(question)
        if cached:
            return {**cached, "cached": True}
        state = await self.graph.ainvoke(initial_state(question), config={"recursion_limit": 30})
        result = to_response(state)
        if result["grounded"]:
            self.cache.set(question, result)
        return {**result, "cached": False}

    async def astream(self, question: str) -> AsyncIterator[tuple[str, dict]]:
        cached = self.cache.get(question)
        if cached:
            yield "answer", {**cached, "cached": True}
            return
        state = initial_state(question)
        async for update in self.graph.astream(state, stream_mode="updates", config={"recursion_limit": 30}):
            for node, values in update.items():
                state.update(values or {})
                yield "step", {"node": node, "trace": (values or {}).get("steps", [])[-1:]}
        result = to_response(state)
        if result["grounded"]:
            self.cache.set(question, result)
        yield "answer", {**result, "cached": False}

    # -- documents ---------------------------------------------------------------------------
    def ingest(self, data: bytes, filename: str) -> int:
        if self._ingest_fn is None:
            raise RuntimeError("Ingestion is not configured")
        chunks = self._ingest_fn(data, filename)
        self.cache.clear()  # new documents can change answers
        return chunks


def to_response(state: dict) -> dict:
    return {
        "answer": state.get("generation", ""),
        "sources": sources_of(state.get("documents", [])),
        "route": state.get("route"),
        "grounded": bool(state.get("grounded")),
        "useful": bool(state.get("useful")),
        "steps": state.get("steps", []),
    }


def build_service(settings: Settings) -> RagService:
    """Production wiring: OpenAI models, persistent Chroma, optional Tavily and Redis."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    from app.components import make_llm_components
    from app.ingest import build_vectorstore, ingest_pdf

    if settings.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
    llm = ChatOpenAI(model=settings.llm_model, temperature=0)
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    vectorstore = build_vectorstore(embeddings, settings.collection, settings.chroma_dir)
    retriever = vectorstore.as_retriever(search_kwargs={"k": settings.top_k})

    web_tool = None
    if settings.tavily_api_key:
        from langchain_tavily import TavilySearch

        os.environ.setdefault("TAVILY_API_KEY", settings.tavily_api_key)
        web_tool = TavilySearch(max_results=settings.web_results)

    components = make_llm_components(llm, retriever, web_tool)
    graph = build_graph(components, settings.max_rewrites, settings.max_generations)

    def ingest_fn(data: bytes, filename: str) -> int:
        return ingest_pdf(vectorstore, data, settings.chunk_size, settings.chunk_overlap, name=filename)

    return RagService(graph, make_cache(settings.redis_url, settings.cache_ttl_seconds), ingest_fn)
