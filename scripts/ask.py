"""Command-line demo: index PDFs, then ask questions and watch the agent's steps.

python scripts/ask.py --ingest data/attention.pdf
python scripts/ask.py "How many attention heads does the base model use?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.service import build_service  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="question to ask")
    parser.add_argument("--ingest", nargs="*", default=[], help="PDF files to index first")
    args = parser.parse_args()

    service = build_service(get_settings())
    for path in args.ingest:
        chunks = service.ingest(Path(path).read_bytes(), Path(path).name)
        print(f"Indexed {path}: {chunks} chunks")

    if args.question:
        for event, payload in service.stream(args.question):
            if event == "step":
                print(f"  -> {payload['node']:<16} {' '.join(payload['trace'])}")
            else:
                print(f"\n{payload['answer']}\n")
                for s in payload["sources"]:
                    print(f"  source: {s['source']}" + (f" p.{s['page']}" if s["page"] else ""))
                print(f"  grounded={payload['grounded']} useful={payload['useful']} cached={payload['cached']}")


if __name__ == "__main__":
    main()
