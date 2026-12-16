"""Routing and fallback paths of the agent graph, using stub components (no API calls)."""

from app.graph import build_graph, initial_state, sources_of
from tests.conftest import RELEVANT, WEB


def run(components, question="How many attention heads?", **limits):
    return build_graph(components, **limits).invoke(initial_state(question), config={"recursion_limit": 40})


def test_happy_path_filters_irrelevant_chunks(stub_components):
    state = run(stub_components())
    assert state["route"] == "vectorstore"
    assert state["documents"] == [RELEVANT]
    assert state["grounded"] and state["useful"]
    assert state["steps"] == [
        "route:vectorstore",
        "retrieve:2",
        "grade:1_relevant",
        "generate:grounded=True,useful=True",
    ]


def test_router_can_send_question_to_web_search(stub_components):
    state = run(stub_components(router=lambda q: "web_search"))
    assert state["route"] == "web_search"
    assert state["documents"] == [WEB]
    assert "retrieve:2" not in state["steps"]


def test_unknown_route_defaults_to_vectorstore(stub_components):
    state = run(stub_components(router=lambda q: "something else"))
    assert state["route"] == "vectorstore"


def test_no_relevant_chunks_rewrites_then_falls_back_to_web(stub_components):
    state = run(stub_components(doc_grader=lambda q, d: False), max_rewrites=2)
    assert state["rewrites"] == 2
    assert state["steps"].count("rewrite") == 2
    assert "web_search:1" in state["steps"]
    assert state["question"].endswith("(rewritten) (rewritten)")
    assert state["original_question"] == "How many attention heads?"


def test_ungrounded_answer_is_regenerated(stub_components):
    verdicts = iter([False, True])
    state = run(stub_components(hallucination_grader=lambda docs, a: next(verdicts)), max_generations=2)
    assert state["generations"] == 2
    assert state["grounded"] and state["useful"]


def test_grounded_but_unhelpful_answer_triggers_rewrite(stub_components):
    verdicts = iter([False, True])
    state = run(stub_components(answer_grader=lambda q, a: next(verdicts)))
    assert state["rewrites"] == 1
    assert state["useful"]


def test_graph_always_terminates_when_every_check_fails(stub_components):
    state = run(
        stub_components(
            hallucination_grader=lambda d, a: False, answer_grader=lambda q, a: False, doc_grader=lambda q, d: False
        ),
        max_rewrites=2,
        max_generations=2,
    )
    assert state["rewrites"] <= 2 and state["generations"] <= 2
    assert state["grounded"] is False


def test_no_documents_anywhere_returns_not_enough_information(stub_components):
    state = run(stub_components(doc_grader=lambda q, d: False, web_search=lambda q: []))
    assert state["generation"] == "I don't have enough information."
    assert state["grounded"] is False


def test_sources_are_deduplicated():
    assert sources_of([RELEVANT, RELEVANT, WEB]) == [
        {"source": "paper.pdf", "page": 5},
        {"source": "https://example.com", "page": None},
    ]
