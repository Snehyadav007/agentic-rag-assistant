"""FastAPI service: upload PDFs, ask questions, or stream the agent's steps over Server-Sent Events."""

from __future__ import annotations

import json
from collections.abc import Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from app.service import RagService, build_service

MAX_UPLOAD_MB = 25


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Source(BaseModel):
    source: str | None
    page: int | None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    route: str | None
    grounded: bool
    useful: bool
    steps: list[str]
    cached: bool


class IngestResponse(BaseModel):
    file: str
    chunks: int


def create_app(service_factory: Callable[[], RagService] | None = None) -> FastAPI:
    app = FastAPI(title="Agentic RAG Assistant", version="1.0.0")
    factory = service_factory or (lambda: build_service(get_settings()))
    holder: dict[str, RagService] = {}

    def service() -> RagService:
        # Built on first use, so the app starts (and /health works) even before keys are configured.
        if "svc" not in holder:
            holder["svc"] = factory()
        return holder["svc"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(file: UploadFile = File(...)) -> IngestResponse:
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB} MB")
        chunks = service().ingest(data, file.filename)
        if chunks == 0:
            raise HTTPException(status_code=422, detail="No extractable text found (is it a scanned PDF?)")
        return IngestResponse(file=file.filename, chunks=chunks)

    @app.post("/ask", response_model=AskResponse)
    async def ask(request: AskRequest) -> AskResponse:
        return AskResponse(**(await service().aask(request.question)))

    @app.post("/ask/stream")
    async def ask_stream(request: AskRequest) -> StreamingResponse:
        """Server-Sent Events: one `step` event per agent node, then a final `answer` event."""

        async def events():
            async for event, payload in service().astream(request.question):
                yield f"event: {event}\ndata: {json.dumps(payload)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()
