"""Compare chunking/retrieval settings with RAGAS.

For each config (chunk_size:chunk_overlap:top_k) this script builds a fresh in-memory index from the PDFs
in --pdf-dir, runs every question in --questions through the full agent, and scores the answers with:
  - faithfulness:      is the answer supported by the retrieved context?
  - answer_relevancy:  does the answer address the question?
  - context_precision: are the retrieved chunks the right ones (vs. the reference answer)?

Usage:
  python eval/run_ragas.py --pdf-dir data --questions eval/questions.jsonl \
      --configs 500:50:3 1000:150:4 1500:200:6
  python eval/run_ragas.py --dry-run      # checks the plumbing with fake models, no API calls
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.components import make_llm_components  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.graph import build_graph, initial_state  # noqa: E402
from app.ingest import build_vectorstore, ingest_pdf  # noqa: E402


def parse_config(text: str) -> tuple[int, int, int]:
    size, overlap, k = (int(x) for x in text.split(":"))
    return size, overlap, k


def run_config(pdfs, questions, size, overlap, k, llm, embeddings):
    store = build_vectorstore(embeddings, collection=f"eval-{uuid.uuid4().hex[:8]}")
    for pdf in pdfs:
        ingest_pdf(store, pdf, size, overlap)
    graph = build_graph(make_llm_components(llm, store.as_retriever(search_kwargs={"k": k})))
    rows = []
    for item in questions:
        state = graph.invoke(initial_state(item["question"]), config={"recursion_limit": 30})
        rows.append(
            {
                "user_input": item["question"],
                "response": state.get("generation", ""),
                "retrieved_contexts": [d.page_content for d in state.get("documents", [])] or [""],
                "reference": item["reference"],
            }
        )
    return rows


def score(rows, llm, embeddings) -> dict:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy

    dataset = EvaluationDataset(samples=[SingleTurnSample(**r) for r in rows])
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference()],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )
    frame = result.to_pandas()
    numeric = frame.select_dtypes("number")
    return {col: round(float(numeric[col].mean()), 3) for col in numeric.columns}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", default="data")
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--configs", nargs="+", default=["500:50:3", "1000:150:4", "1500:200:6"])
    parser.add_argument("--out", default="eval/results.md")
    parser.add_argument("--dry-run", action="store_true", help="fake models and a generated PDF; no API calls")
    args = parser.parse_args()

    if args.dry_run:
        from langchain_core.embeddings import DeterministicFakeEmbedding
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from conftest import make_pdf

        pdfs = [make_pdf(["The base Transformer uses 8 attention heads.", "Dropout is 0.1."])]
        questions = [{"question": "How many attention heads?", "reference": "8"}]
        llm = FakeListChatModel(
            responses=[
                '{"datasource": "vectorstore"}',
                '{"score": "yes"}',
                '{"score": "yes"}',
                "8 heads [upload.pdf p.1]",
                '{"score": "yes"}',
                '{"score": "yes"}',
            ]
            * 10
        )
        embeddings = DeterministicFakeEmbedding(size=64)
        for cfg in args.configs:
            rows = run_config(pdfs, questions, *parse_config(cfg), llm, embeddings)
            from ragas import EvaluationDataset, SingleTurnSample

            EvaluationDataset(samples=[SingleTurnSample(**r) for r in rows])  # same objects RAGAS will score
            print(f"{cfg}: answer={rows[0]['response']!r}, contexts={len(rows[0]['retrieved_contexts'])}")
        print("Dry run OK: ingestion, agent and dataset building work. Run without --dry-run to score with RAGAS.")
        return

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    settings = get_settings()
    llm = ChatOpenAI(model=settings.llm_model, temperature=0)
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {args.pdf_dir}/")
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]

    table = [
        "| chunk size | overlap | top-k | faithfulness | answer relevancy | context precision |",
        "|---|---|---|---|---|---|",
    ]
    for cfg in args.configs:
        size, overlap, k = parse_config(cfg)
        print(f"Evaluating chunk_size={size}, overlap={overlap}, k={k} on {len(questions)} questions...")
        scores = score(run_config(pdfs, questions, size, overlap, k, llm, embeddings), llm, embeddings)
        vals = list(scores.values()) + [None] * 3
        table.append(f"| {size} | {overlap} | {k} | " + " | ".join(f"{v}" for v in vals[:3]) + " |")
        print(scores)

    Path(args.out).write_text("\n".join(table) + "\n")
    print("\n".join(table))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
