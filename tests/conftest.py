import pytest
from langchain_core.documents import Document

from app.graph import Components


def make_pdf(pages: list[str]) -> bytes:
    """Build a tiny valid PDF (one text line per page) without extra dependencies."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_id = len(objects)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out.encode("latin-1")))
        out += f"{i} 0 obj\n{obj}\nendobj\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


RELEVANT = Document(
    page_content="The base Transformer uses 8 attention heads.", metadata={"source": "paper.pdf", "page": 5}
)
OFF_TOPIC = Document(page_content="Bananas are rich in potassium.", metadata={"source": "paper.pdf", "page": 9})
WEB = Document(page_content="Result from the web.", metadata={"source": "https://example.com", "page": None})


@pytest.fixture
def stub_components():
    """Deterministic components; individual tests override single fields to steer the graph."""

    def build(**overrides) -> Components:
        base = dict(
            router=lambda q: "vectorstore",
            retriever=lambda q: [RELEVANT, OFF_TOPIC],
            doc_grader=lambda q, d: d is RELEVANT,
            rewriter=lambda q: q + " (rewritten)",
            web_search=lambda q: [WEB],
            generator=lambda q, docs: "Eight heads [paper.pdf p.5]" if docs else "I don't have enough information.",
            hallucination_grader=lambda docs, a: True,
            answer_grader=lambda q, a: True,
        )
        base.update(overrides)
        return Components(**base)

    return build
