"""
researchpilot/core/models.py
─────────────────────────────
Pydantic data-models shared by agents, services, and API layer.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, HttpUrl


# ── Enumerations ──────────────────────────────────────────────────────────────

class Language(str, Enum):
    ENGLISH = "en"
    BENGALI = "bn"


class PipelineStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentRole(str, Enum):
    RETRIEVER = "retriever"
    EXTRACTOR = "extractor"
    SYNTHESIZER = "synthesizer"
    GAP_ANALYST = "gap_analyst"
    REFLECTOR = "reflector"


# ── Paper ─────────────────────────────────────────────────────────────────────

class Author(BaseModel):
    name: str
    affiliation: str | None = None


class Paper(BaseModel):
    """Represents a single academic paper retrieved from any source."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    authors: list[Author] = Field(default_factory=list)
    abstract: str = ""
    year: int | None = None
    venue: str | None = None                # journal / conference
    doi: str | None = None
    arxiv_id: str | None = None
    semantic_scholar_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    citation_count: int = 0
    source: str = "unknown"                 # "arxiv" | "semantic_scholar"
    language: Language = Language.ENGLISH

    class Config:
        use_enum_values = True


# ── Extracted Content ─────────────────────────────────────────────────────────

class PaperExtract(BaseModel):
    """Structured extraction from a paper's PDF (Agent 2 output)."""

    paper_id: str
    title: str
    methodology: str = ""
    results: str = ""
    limitations: str = ""
    key_contributions: list[str] = Field(default_factory=list)
    datasets_used: list[str] = Field(default_factory=list)
    future_work: str = ""
    raw_chunks: list[str] = Field(default_factory=list)   # RAG source chunks
    extraction_confidence: float = Field(ge=0.0, le=1.0, default=0.8)


# ── Literature Review ─────────────────────────────────────────────────────────

class LiteratureSection(BaseModel):
    heading: str
    content: str
    cited_paper_ids: list[str] = Field(default_factory=list)


class LiteratureReview(BaseModel):
    """Structured literature review produced by Agent 3."""

    query: str
    language: Language = Language.ENGLISH
    abstract: str = ""
    sections: list[LiteratureSection] = Field(default_factory=list)
    conclusion: str = ""
    references: list[Paper] = Field(default_factory=list)
    word_count: int = 0
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        use_enum_values = True


# ── Research Gap ──────────────────────────────────────────────────────────────

class ResearchGap(BaseModel):
    """A single identified open research gap (Agent 4 output)."""

    title: str
    description: str
    evidence: list[str] = Field(default_factory=list)  # supporting citations/snippets
    priority: int = Field(ge=1, le=5, default=3)       # 1=low … 5=critical
    suggested_approaches: list[str] = Field(default_factory=list)


class GapAnalysis(BaseModel):
    query: str
    gaps: list[ResearchGap] = Field(default_factory=list)
    trending_directions: list[str] = Field(default_factory=list)
    web_sources: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)


# ── Reflection ────────────────────────────────────────────────────────────────

class ReflectionRound(BaseModel):
    round_number: int
    critique: str
    revised_summary: str
    consensus_score: float = Field(ge=0.0, le=1.0)
    agreed: bool = False


class ReflectionResult(BaseModel):
    """AutoGen reflection loop result wrapping all debate rounds."""

    initial_summary: str
    rounds: list[ReflectionRound] = Field(default_factory=list)
    final_summary: str
    total_rounds: int = 0
    converged: bool = False


# ── Pipeline ──────────────────────────────────────────────────────────────────

class AgentLog(BaseModel):
    agent: AgentRole
    started_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: datetime | None = None
    status: str = "running"
    message: str = ""

    @property
    def duration_seconds(self) -> float | None:
        if self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class PipelineResult(BaseModel):
    """Top-level result returned by the full ResearchPilot pipeline."""

    job_id: UUID = Field(default_factory=uuid4)
    query: str
    language: Language = Language.ENGLISH
    status: PipelineStatus = PipelineStatus.PENDING

    # Per-agent outputs
    papers: list[Paper] = Field(default_factory=list)
    extracts: list[PaperExtract] = Field(default_factory=list)
    literature_review: LiteratureReview | None = None
    gap_analysis: GapAnalysis | None = None
    reflection: ReflectionResult | None = None

    # Metadata
    agent_logs: list[AgentLog] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None

    class Config:
        use_enum_values = True

    def mark_complete(self) -> None:
        self.status = PipelineStatus.COMPLETED
        self.completed_at = datetime.utcnow()

    def mark_failed(self, reason: str) -> None:
        self.status = PipelineStatus.FAILED
        self.error = reason
        self.completed_at = datetime.utcnow()
