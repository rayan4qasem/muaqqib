r"""The REST API (README Phase 5). Interactive docs are served at ``/docs``.

::

    uv run uvicorn muaqqib.api:app --reload
    curl -s localhost:8000/process -H 'content-type: application/json' \\
         -d '{"text": "الرقم: ١٢٣/٤٥\\nالتاريخ: ١٤٤٧/٠٦/١٥هـ ..."}'

Documents are sent as JSON: ``text`` for a letter as text, or ``content_base64``
with a ``filename`` for a PDF or image. Every endpoint only reads or drafts.

Stored runs hold the letters themselves, identity numbers included, so when
``MUAQQIB_API_TOKEN`` is set every endpoint except ``/health`` requires
``Authorization: Bearer <token>``. ``muaqqib api`` refuses to listen beyond
localhost without one.
"""

import base64
import binascii
import secrets
from datetime import date
from functools import cache
from typing import Annotated, Any, Self

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from muaqqib import __version__
from muaqqib.agent.graph import MissingApiKeyError, make_deps, run_agent
from muaqqib.agent.nodes import AgentDeps
from muaqqib.agent.state import AgentReport
from muaqqib.config import Settings, get_settings
from muaqqib.extraction.base import ExtractionError
from muaqqib.extraction.pipeline import extract_loaded
from muaqqib.ingest.loader import LoadedDocument, UnsupportedDocumentError, load_bytes
from muaqqib.ingest.ocr import OcrError
from muaqqib.llm import LLMClient, LLMError
from muaqqib.schemas.decision import ToolName
from muaqqib.schemas.document import ExtractedDocument
from muaqqib.storage.db import RunSummary, Store
from muaqqib.tools.create_deadline import DeadlineEntry
from muaqqib.tools.registry import REGISTRY, call_tool


class DocumentIn(BaseModel):
    """A document to process: text, or base64 bytes of a PDF or image."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, description="The letter as plain text")
    content_base64: str | None = Field(default=None, description="PDF or image bytes, base64")
    filename: str = Field(default="document", max_length=200)
    use_model: bool | None = Field(
        default=None, description="Force Claude (true) or the rule-based extractor (false)"
    )
    signatory: str | None = Field(default=None, description="Signs the drafted reply")

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if (self.text is None) == (self.content_base64 is None):
            msg = "give exactly one of text or content_base64"
            raise ValueError(msg)
        return self

    def load(self) -> LoadedDocument:
        """Decode into a loaded document.

        Raises:
            HTTPException: 400 if the bytes are not valid base64 or not a supported document.
        """
        try:
            data = (
                self.text.encode("utf-8")
                if self.text is not None
                else base64.b64decode(self.content_base64 or "", validate=True)
            )
            return load_bytes(data, self.filename)
        except binascii.Error as exc:
            raise HTTPException(400, "content_base64 is not valid base64") from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(400, str(exc)) from exc


class Health(BaseModel):
    """Service status."""

    status: str
    version: str
    model: str
    model_available: bool


def create_app(
    settings: Settings | None = None,
    store: Store | None = None,
    client: LLMClient | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own settings, store and fake client."""

    def get_config() -> Settings:
        return settings or get_settings()

    def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
        token = get_config().api_token
        if token is None:
            return
        scheme, _, given = (authorization or "").partition(" ")
        expected = token.get_secret_value()
        if scheme.lower() != "bearer" or not secrets.compare_digest(given, expected):
            raise HTTPException(401, "missing or wrong bearer token")

    protected = [Depends(require_token)]
    app = FastAPI(
        title="Mu'aqqib",
        version=__version__,
        description="Reads Arabic administrative documents, decides what they require, "
        "and files, schedules, lists, drafts or escalates. Nothing is sent anywhere.",
    )

    @cache
    def _store_for(path: str) -> Store:
        return Store(get_config().db_path)

    def get_store() -> Store:
        return store or _store_for(str(get_config().db_path))

    def deps_for(body: DocumentIn) -> AgentDeps:
        try:
            return make_deps(
                get_config(), use_model=body.use_model, client=client, signatory=body.signatory
            )
        except MissingApiKeyError as exc:
            raise HTTPException(400, str(exc)) from exc

    RunStore = Annotated[Store, Depends(get_store)]  # noqa: N806 - a type alias

    @app.get("/health")
    def health() -> Health:
        """Liveness, and whether a model is configured."""
        config = get_config()
        return Health(
            status="ok",
            version=__version__,
            model=config.model,
            model_available=client is not None or config.anthropic_api_key is not None,
        )

    @app.post("/process", dependencies=protected)
    def process(body: DocumentIn, run_store: RunStore) -> AgentReport:
        """Run the full agent and store the run."""
        return run_agent(body.load(), deps_for(body), run_store)

    @app.post("/extract", dependencies=protected)
    def extract(body: DocumentIn) -> ExtractedDocument:
        """Extract and validate fields only."""
        deps = deps_for(body)
        try:
            return extract_loaded(
                body.load(), deps.extractor, deps.ocr, deps.gate.threshold
            ).document
        except (ExtractionError, OcrError, LLMError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/tools", dependencies=protected)
    def list_tools() -> list[dict[str, Any]]:
        """The five tools with their argument JSON schemas."""
        return [
            {
                "name": str(spec.name),
                "description": spec.description,
                "args_schema": spec.args_model.model_json_schema(),
            }
            for spec in REGISTRY.values()
        ]

    @app.post("/tools/{name}", dependencies=protected)
    def run_tool(name: ToolName, args: dict[str, Any]) -> dict[str, Any]:
        """Call one tool with JSON arguments (see ``GET /tools`` for each schema)."""
        outcome = call_tool(name, args)
        if outcome.result is None:
            status = 422 if (outcome.error or "").startswith("invalid arguments") else 400
            raise HTTPException(status, outcome.error)
        result: dict[str, Any] = outcome.result.model_dump(mode="json")
        return result

    @app.get("/deadlines", dependencies=protected)
    def deadlines(
        run_store: RunStore, upcoming_from: Annotated[date | None, Query()] = None
    ) -> list[DeadlineEntry]:
        """Stored deadlines, soonest first."""
        return run_store.deadlines(
            upcoming_from=upcoming_from.isoformat() if upcoming_from else None
        )

    @app.get("/runs", dependencies=protected)
    def runs(
        run_store: RunStore, limit: Annotated[int, Query(ge=1, le=500)] = 20
    ) -> list[dict[str, str | None]]:
        """Recent runs, newest first."""
        summaries: list[RunSummary] = run_store.recent_runs(limit)
        return [
            {
                "run_id": s.run_id,
                "source_name": s.source_name,
                "outcome": s.outcome,
                "created_at": s.created_at,
            }
            for s in summaries
        ]

    @app.get("/runs/{run_id}", dependencies=protected)
    def get_run(run_id: str, run_store: RunStore) -> dict[str, Any]:
        """A stored run report."""
        report = run_store.get_report(run_id)
        if report is None:
            raise HTTPException(404, f"no run {run_id!r}")
        return report

    return app


app = create_app()
