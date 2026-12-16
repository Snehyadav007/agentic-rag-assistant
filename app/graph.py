"""The agent: a LangGraph state machine implementing adaptive + corrective RAG.

Flow
----
route_question -> (vectorstore) retrieve -> grade_documents
               -> (web_search)  web_search -> generate

grade_documents -> generate          if any chunk is relevant
                -> transform_query   if none are relevant and rewrites remain (then retrieve again)
                -> web_search        if none are relevant and no rewrites remain

generate -> END                      if the answer is grounded in the sources AND answers the question
         -> generate                 if not grounded and generation retries remain
         -> transform_query          if grounded but not useful and rewrites remain
         -> END                      when limits are reached (answer returned with its grades)

Every decision is made by a small component (router, graders, rewriter, generator), passed in through
`Components`. Production uses LLM-backed components (app/components.py); tests pass simple stubs, so the
routing and fallback logic can be tested without any API calls.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph


@dataclass
class Components:
    router: Callable[[str], str]  # question -> "vectorstore" | "web_search"
    retriever: Callable[[str], list[Document]]  # question -> chunks
    doc_grader: Callable[[str, Document], bool]  # is this chunk relevant to the question?
    rewriter: Callable[[str], str]  # question -> better search query
    web_search: Callable[[str], list[Document]]  # question -> web results ([] if disabled)
    generator: Callable[[str, list[Document]], str]  # question + context -> answer
    hallucination_grader: Callable[[list[Document], str], bool]  # is the answer supported by the context?
    answer_grader: Callable[[str, str], bool]  # does the answer resolve the question?


class AgentState(TypedDict, total=False):
    question: str  # current query (may be rewritten)
    original_question: str  # what the user asked
    route: str
    documents: list[Document]
    generation: str
    grounded: bool
    useful: bool
    rewrites: int
    generations: int
    steps: list[str]


def build_graph(c: Components, max_rewrites: int = 2, max_generations: int = 2):
    """Compile the agent graph. Limits guarantee the loop always terminates."""

    def route_question(state: AgentState) -> AgentState:
        route = c.router(state["question"])
        route = route if route in ("vectorstore", "web_search") else "vectorstore"
        return {"route": route, "steps": state.get("steps", []) + [f"route:{route}"]}

    def retrieve(state: AgentState) -> AgentState:
        docs = c.retriever(state["question"])
        return {"documents": docs, "steps": state["steps"] + [f"retrieve:{len(docs)}"]}

    def grade_documents(state: AgentState) -> AgentState:
        relevant = [d for d in state.get("documents", []) if c.doc_grader(state["question"], d)]
        return {"documents": relevant, "steps": state["steps"] + [f"grade:{len(relevant)}_relevant"]}

    def transform_query(state: AgentState) -> AgentState:
        new_question = c.rewriter(state["question"])
        return {
            "question": new_question,
            "rewrites": state.get("rewrites", 0) + 1,
            "steps": state["steps"] + ["rewrite"],
        }

    def web_search(state: AgentState) -> AgentState:
        results = c.web_search(state["question"])
        return {
            "documents": state.get("documents", []) + results,
            "steps": state["steps"] + [f"web_search:{len(results)}"],
        }

    def generate(state: AgentState) -> AgentState:
        docs = state.get("documents", [])
        answer = c.generator(state["original_question"], docs)
        grounded = c.hallucination_grader(docs, answer) if docs else False
        useful = c.answer_grader(state["original_question"], answer) if grounded else False
        return {
            "generation": answer,
            "grounded": grounded,
            "useful": useful,
            "generations": state.get("generations", 0) + 1,
            "steps": state["steps"] + [f"generate:grounded={grounded},useful={useful}"],
        }

    # ---- conditional edges -------------------------------------------------------------------
    def after_route(state: AgentState) -> str:
        return "web_search" if state["route"] == "web_search" else "retrieve"

    def after_grading(state: AgentState) -> str:
        if state.get("documents"):
            return "generate"
        if state.get("rewrites", 0) < max_rewrites:
            return "transform_query"
        return "web_search"

    def after_generate(state: AgentState) -> str:
        if state.get("grounded") and state.get("useful"):
            return END
        if not state.get("documents"):
            return END  # nothing to ground on: return the "not enough information" answer
        if not state.get("grounded") and state.get("generations", 0) < max_generations:
            return "generate"
        if state.get("grounded") and not state.get("useful") and state.get("rewrites", 0) < max_rewrites:
            return "transform_query"
        return END

    graph = StateGraph(AgentState)
    for name, fn in [
        ("route_question", route_question),
        ("retrieve", retrieve),
        ("grade_documents", grade_documents),
        ("transform_query", transform_query),
        ("web_search", web_search),
        ("generate", generate),
    ]:
        graph.add_node(name, fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges("route_question", after_route, ["retrieve", "web_search"])
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges("grade_documents", after_grading, ["generate", "transform_query", "web_search"])
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("web_search", "generate")
    graph.add_conditional_edges("generate", after_generate, ["generate", "transform_query", END])
    return graph.compile()


def initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "original_question": question,
        "documents": [],
        "rewrites": 0,
        "generations": 0,
        "steps": [],
    }


def sources_of(docs: list[Document]) -> list[dict]:
    """De-duplicated source list for the API response."""
    seen, out = set(), []
    for d in docs:
        key = (d.metadata.get("source"), d.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            out.append({"source": key[0], "page": key[1]})
    return out
