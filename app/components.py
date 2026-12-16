"""LLM-backed components for the agent graph.

Each decision (routing, grading) asks the model for a tiny JSON object, parsed with JsonOutputParser.
Any parse failure falls back to a safe default, so one bad model reply can't crash a request.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.graph import Components

log = logging.getLogger(__name__)

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You route a user question to a datasource. The vectorstore holds the user's uploaded documents "
            "({topics}). Use 'vectorstore' for anything those documents could answer. Use 'web_search' only for "
            "recent events or general facts clearly outside them. "
            'Reply with JSON only: {{"datasource": "vectorstore"}} or {{"datasource": "web_search"}}.',
        ),
        ("human", "{question}"),
    ]
)

DOC_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade whether a retrieved document chunk is relevant to a question. It is relevant if it contains "
            "keywords or meaning related to the question; it does not need to answer it fully. "
            'Reply with JSON only: {{"score": "yes"}} or {{"score": "no"}}.',
        ),
        ("human", "Chunk:\n{document}\n\nQuestion: {question}"),
    ]
)

REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the question into a better standalone search query for a vector database: keep its meaning, "
            "add likely keywords, remove filler. Reply with the rewritten query only.",
        ),
        ("human", "{question}"),
    ]
)

GENERATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only the context. Cite sources inline like [file.pdf p.3] or [web]. "
            "If the context does not contain the answer, say you don't have enough information. Be concise.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

HALLUCINATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check whether an answer is fully supported by the given facts. Every claim must be grounded in them. "
            'Reply with JSON only: {{"score": "yes"}} if grounded, {{"score": "no"}} if not.',
        ),
        ("human", "Facts:\n{context}\n\nAnswer:\n{generation}"),
    ]
)

ANSWER_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check whether an answer resolves the question. "
            'Reply with JSON only: {{"score": "yes"}} or {{"score": "no"}}.',
        ),
        ("human", "Question: {question}\n\nAnswer:\n{generation}"),
    ]
)


def format_context(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page")
        label = f"[{src} p.{page}]" if page else f"[{src}]"
        parts.append(f"{label}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def _json_field(chain, inputs: dict, field: str, default: str) -> str:
    try:
        value = chain.invoke(inputs)
        return str(value.get(field, default)).strip().lower()
    except Exception as exc:  # malformed JSON, API hiccup, etc.
        log.warning("Falling back to %r for %s: %s", default, field, exc)
        return default


def make_llm_components(
    llm: BaseChatModel, retriever, web_search_tool=None, topics: str = "documents the user uploaded"
) -> Components:
    """Wire the prompts above into the callables the graph expects."""
    router_chain = ROUTER_PROMPT | llm | JsonOutputParser()
    grader_chain = DOC_GRADER_PROMPT | llm | JsonOutputParser()
    rewriter_chain = REWRITER_PROMPT | llm | StrOutputParser()
    generator_chain = GENERATOR_PROMPT | llm | StrOutputParser()
    hallucination_chain = HALLUCINATION_PROMPT | llm | JsonOutputParser()
    answer_chain = ANSWER_GRADER_PROMPT | llm | JsonOutputParser()

    def router(question: str) -> str:
        return _json_field(router_chain, {"question": question, "topics": topics}, "datasource", "vectorstore")

    def doc_grader(question: str, doc: Document) -> bool:
        # Default "yes": a grading failure should not throw away possibly useful context.
        return _json_field(grader_chain, {"question": question, "document": doc.page_content}, "score", "yes") == "yes"

    def rewriter(question: str) -> str:
        try:
            return rewriter_chain.invoke({"question": question}).strip() or question
        except Exception:
            return question

    def generator(question: str, docs: list[Document]) -> str:
        return generator_chain.invoke({"question": question, "context": format_context(docs)}).strip()

    def hallucination_grader(docs: list[Document], generation: str) -> bool:
        return (
            _json_field(hallucination_chain, {"context": format_context(docs), "generation": generation}, "score", "no")
            == "yes"
        )

    def answer_grader(question: str, generation: str) -> bool:
        return _json_field(answer_chain, {"question": question, "generation": generation}, "score", "no") == "yes"

    def web_search(question: str) -> list[Document]:
        if web_search_tool is None:
            return []
        try:
            response = web_search_tool.invoke({"query": question})
            results = response.get("results", []) if isinstance(response, dict) else []
            return [
                Document(page_content=r.get("content", ""), metadata={"source": r.get("url", "web"), "page": None})
                for r in results
                if r.get("content")
            ]
        except Exception as exc:
            log.warning("Web search failed: %s", exc)
            return []

    return Components(
        router=router,
        retriever=lambda q: retriever.invoke(q),
        doc_grader=doc_grader,
        rewriter=rewriter,
        web_search=web_search,
        generator=generator,
        hallucination_grader=hallucination_grader,
        answer_grader=answer_grader,
    )
