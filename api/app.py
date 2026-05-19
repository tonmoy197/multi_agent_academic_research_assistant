"""
researchpilot/api/app.py
─────────────────────────
FastAPI application — REST API for ResearchPilot.

Endpoints:
    POST  /research          Run full pipeline (async job)
    GET   /research/{job_id} Fetch job result
    POST  /research/sync     Blocking run (for quick tests)
    GET   /health            Liveness probe
    GET   /docs              Swagger UI (FastAPI built-in)
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.config import settings
from core.logger import log
from core.models import Language, PipelineResult, PipelineStatus
from services.pipeline import ResearchPipeline

# ── In-memory job store (replace with Redis/DB in production) ─────────────────

_jobs: dict[str, PipelineResult] = {}
_pipeline = ResearchPipeline()


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("ResearchPilot API starting up…")
    settings.ensure_dirs()
    yield
    log.info("ResearchPilot API shutting down…")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="ResearchPilot",
    description=(
        "Multi-agent academic research assistant. "
        "Queries arXiv + Semantic Scholar, extracts PDF content via LlamaIndex RAG, "
        "synthesises literature reviews, identifies research gaps via live web search, "
        "and self-corrects via an AutoGen reflection loop."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response Schemas ────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        example="transformer architectures for low-resource NLP",
    )
    language: Language = Field(
        default=Language.ENGLISH,
        description="Output language: 'en' (English) or 'bn' (Bengali)",
        example="en",
    )
    max_papers_to_extract: int = Field(
        default=10,
        ge=1,
        le=30,
        description="Maximum number of PDFs to extract from (more = slower but richer)",
    )


class JobResponse(BaseModel):
    job_id: str
    status: PipelineStatus
    message: str = ""
    result: PipelineResult | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    llm_provider: str
    supported_languages: list[str]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Background Task Runner ────────────────────────────────────────────────────

async def _run_pipeline_bg(job_id: str, query: str, language: str, max_extract: int) -> None:
    """Run the pipeline in the background and persist result to job store."""
    log.info(f"[API] Background job {job_id} started")
    pipeline = ResearchPipeline(max_papers_to_extract=max_extract)
    try:
        result = await pipeline.run_async(query, language)
        _jobs[job_id] = result
        log.info(f"[API] Background job {job_id} completed — status={result.status}")
    except Exception as exc:
        log.exception(f"[API] Background job {job_id} crashed: {exc}")
        # Create a failed result record
        failed = PipelineResult(query=query, language=Language(language))
        failed.mark_failed(str(exc))
        _jobs[job_id] = failed


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Liveness probe — always returns 200 if the server is running."""
    return HealthResponse(
        llm_provider=settings.llm_provider,
        supported_languages=settings.languages,
    )


@app.post(
    "/research",
    response_model=JobResponse,
    status_code=202,
    tags=["Research"],
    summary="Start an asynchronous research pipeline job",
)
async def start_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
) -> JobResponse:
    """
    Submit a research query. Returns immediately with a `job_id`.
    Poll `GET /research/{job_id}` to check status and retrieve results.
    """
    job_id = str(uuid.uuid4())

    # Create a placeholder so the GET endpoint can immediately return PENDING
    placeholder = PipelineResult(
        query=request.query,
        language=request.language,
        status=PipelineStatus.PENDING,
    )
    _jobs[job_id] = placeholder

    background_tasks.add_task(
        _run_pipeline_bg,
        job_id=job_id,
        query=request.query,
        language=request.language.value,
        max_extract=request.max_papers_to_extract,
    )

    log.info(f"[API] Job queued — job_id={job_id}, query='{request.query}'")
    return JobResponse(
        job_id=job_id,
        status=PipelineStatus.PENDING,
        message="Job accepted. Poll GET /research/{job_id} for results.",
    )


@app.get(
    "/research/{job_id}",
    response_model=JobResponse,
    tags=["Research"],
    summary="Get the status and result of a research job",
)
async def get_research(job_id: str) -> JobResponse:
    """Retrieve the current state of a pipeline job by its ID."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    result = _jobs[job_id]
    return JobResponse(
        job_id=job_id,
        status=result.status,
        message=f"Papers: {len(result.papers)} | Gaps: {len(result.gap_analysis.gaps) if result.gap_analysis else 0}",
        result=result if result.status in (PipelineStatus.COMPLETED, PipelineStatus.FAILED) else None,
    )


@app.post(
    "/research/sync",
    response_model=PipelineResult,
    tags=["Research"],
    summary="Run the full pipeline synchronously (blocks until complete)",
)
async def run_research_sync(request: ResearchRequest) -> PipelineResult:
    """
    Blocking endpoint — runs the full pipeline and returns the complete result.
    Intended for testing and low-traffic use cases.
    Note: May timeout for long queries (configures via PIPELINE_TIMEOUT_SECONDS env).
    """
    log.info(f"[API] Sync run — query='{request.query}', lang={request.language.value}")
    pipeline = ResearchPipeline(max_papers_to_extract=request.max_papers_to_extract)

    try:
        result = await asyncio.wait_for(
            pipeline.run_async(request.query, request.language.value),
            timeout=settings.pipeline_timeout_seconds,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Pipeline timed out after {settings.pipeline_timeout_seconds}s. Use async endpoint.",
        )

    return result


@app.get(
    "/research",
    response_model=list[JobResponse],
    tags=["Research"],
    summary="List all research jobs",
)
async def list_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    status: PipelineStatus | None = Query(default=None),
) -> list[JobResponse]:
    """Return all stored job statuses (most recent first)."""
    jobs = [
        JobResponse(
            job_id=str(r.job_id),
            status=r.status,
            message=r.query[:80],
        )
        for r in _jobs.values()
        if status is None or r.status == status
    ]
    return jobs[-limit:]


@app.delete(
    "/research/{job_id}",
    status_code=204,
    tags=["Research"],
    summary="Delete a research job",
)
async def delete_job(job_id: str) -> None:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    del _jobs[job_id]


# ── Exception Handlers ────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Any, exc: Exception) -> JSONResponse:
    log.exception(f"[API] Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check logs for details."},
    )
