"""LLM-backed components with a fake chat model: JSON parsing, safe defaults, full graph run."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.components import format_context, make_llm_components
from app.graph import build_graph, initial_state

DOC = Document(page_content="d_model is 512 in the base model.", metadata={"source": "paper.pdf", "page": 3})


class StubRetriever:
    def invoke(self, query):
        return [DOC]


def components_with(responses, web_tool=None):
    return make_llm_components(FakeListChatModel(responses=responses), StubRetriever(), web_tool)


def test_router_parses_json_inside_code_fences():
    c = components_with(['```json\n{"datasource": "web_search"}\n```'])
    assert c.router("latest news?") == "web_search"


def test_malformed_grader_output_falls_back_to_safe_defaults():
    c = components_with(["not json", "not json", "not json"])
    assert c.doc_grader("q", DOC) is True  # keep context rather than drop it
    assert c.hallucination_grader([DOC], "a") is False  # never trust an unverifiable answer
    assert c.answer_grader("q", "a") is False


def test_web_search_disabled_returns_no_documents():
    assert components_with([]).web_search("anything") == []


def test_web_search_results_become_documents():
    class FakeTavily:
        def invoke(self, args):
            return {"results": [{"url": "https://a.com", "content": "fact"}, {"url": "https://b.com", "content": ""}]}

    docs = components_with([], FakeTavily()).web_search("q")
    assert [d.metadata["source"] for d in docs] == ["https://a.com"]


def test_context_labels_sources_and_pages():
    assert format_context([DOC]).startswith("[paper.pdf p.3]")


def test_full_graph_with_mocked_llm_responses():
    responses = [
        '{"datasource": "vectorstore"}',  # router
        '{"score": "yes"}',  # chunk is relevant
        "d_model is 512 [paper.pdf p.3]",  # generator
        '{"score": "yes"}',  # grounded
        '{"score": "yes"}',  # answers the question
    ]
    graph = build_graph(components_with(responses))
    state = graph.invoke(initial_state("What is d_model?"))
    assert state["generation"] == "d_model is 512 [paper.pdf p.3]"
    assert state["grounded"] and state["useful"]
