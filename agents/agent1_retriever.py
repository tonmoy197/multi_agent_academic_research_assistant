"""
researchpilot/agents/agent1_retriever.py
─────────────────────────────────────────
Agent 1 — Paper Retriever
  • Queries arXiv and Semantic Scholar APIs in parallel
  • Deduplicates results by title similarity
  • Returns a ranked list of Paper objects

Framework: CrewAI (agent + task pattern)
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

import arxiv
import httpx
from crewai import Agent, Task, Crew
from crewai_tools import BaseTool
from pydantic import BaseModel

from core.config import settings
from core.logger import log
from core.models import Author, Language, Paper


# ── arXiv Tool ────────────────────────────────────────────────────────────────

class ArxivSearchInput(BaseModel):
    query: str
    max_results: int = settings.max_arxiv_results
    language: str = "en"


class ArxivSearchTool(BaseTool):
    """Search arXiv and return structured Paper objects."""

    name: str = "arxiv_search"
    description: str = (
        "Search arXiv for academic papers. "
        "Input: {query, max_results, language}. "
        "Returns a JSON list of paper metadata."
    )

    def _run(self, query: str, max_results: int = 20, language: str = "en") -> list[dict]:
        log.info(f"[ArxivTool] Searching arXiv: '{query}' (max={max_results})")

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        papers: list[dict] = []
        for result in search.results():
            paper = Paper(
                title=result.title,
                authors=[Author(name=str(a)) for a in result.authors],
                abstract=result.summary,
                year=result.published.year if result.published else None,
                venue=result.journal_ref or "arXiv",
                arxiv_id=result.get_short_id(),
                url=result.entry_id,
                pdf_url=result.pdf_url,
                source="arxiv",
                language=Language(language) if language in ("en", "bn") else Language.ENGLISH,
            )
            papers.append(paper.model_dump())
            time.sleep(0.1)  # polite rate-limiting

        log.info(f"[ArxivTool] Retrieved {len(papers)} papers from arXiv")
        return papers


# ── Semantic Scholar Tool ─────────────────────────────────────────────────────

class SemanticScholarTool(BaseTool):
    """Search Semantic Scholar Academic Graph API."""

    name: str = "semantic_scholar_search"
    description: str = (
        "Search Semantic Scholar for academic papers. "
        "Input: {query, max_results}. "
        "Returns a JSON list of paper metadata."
    )

    _BASE_URL = "https://api.semanticscholar.org/graph/v1"
    _FIELDS = ",".join([
        "paperId", "externalIds", "title", "abstract",
        "authors", "year", "venue", "citationCount",
        "openAccessPdf", "url",
    ])

    def _run(self, query: str, max_results: int = settings.max_semantic_results) -> list[dict]:
        log.info(f"[S2Tool] Searching Semantic Scholar: '{query}' (max={max_results})")

        headers: dict[str, str] = {}
        if settings.semantic_scholar_api_key:
            headers["x-api-key"] = settings.semantic_scholar_api_key

        params = {
            "query": query,
            "limit": min(max_results, 100),
            "fields": self._FIELDS,
        }

        try:
            with httpx.Client(timeout=30) as client:
                resp = client.get(
                    f"{self._BASE_URL}/paper/search",
                    params=params,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            log.error(f"[S2Tool] HTTP error: {exc}")
            return []

        papers: list[dict] = []
        for item in data.get("data", []):
            pdf_url: str | None = None
            if oa := item.get("openAccessPdf"):
                pdf_url = oa.get("url")

            paper = Paper(
                title=item.get("title", ""),
                authors=[
                    Author(name=a.get("name", ""))
                    for a in item.get("authors", [])
                ],
                abstract=item.get("abstract") or "",
                year=item.get("year"),
                venue=item.get("venue") or "",
                doi=item.get("externalIds", {}).get("DOI"),
                semantic_scholar_id=item.get("paperId"),
                url=item.get("url") or "",
                pdf_url=pdf_url,
                citation_count=item.get("citationCount", 0),
                source="semantic_scholar",
            )
            papers.append(paper.model_dump())

        log.info(f"[S2Tool] Retrieved {len(papers)} papers from Semantic Scholar")
        return papers


# ── Deduplication Helper ──────────────────────────────────────────────────────

def _title_hash(title: str) -> str:
    normalised = " ".join(title.lower().split())
    return hashlib.md5(normalised.encode()).hexdigest()


def deduplicate_papers(papers: list[Paper]) -> list[Paper]:
    """Remove duplicate papers by normalised title hash."""
    seen: set[str] = set()
    unique: list[Paper] = []
    for p in papers:
        h = _title_hash(p.title)
        if h not in seen:
            seen.add(h)
            unique.append(p)
    log.debug(f"[Dedup] {len(papers)} → {len(unique)} unique papers")
    return unique


# ── CrewAI Agent & Task Definitions ──────────────────────────────────────────

def build_retriever_agent() -> Agent:
    arxiv_tool = ArxivSearchTool()
    s2_tool = SemanticScholarTool()

    return Agent(
        role="Academic Paper Retriever",
        goal=(
            "Retrieve the most relevant academic papers for a given research query "
            "from arXiv and Semantic Scholar. Maximise coverage and relevance."
        ),
        backstory=(
            "You are an expert academic librarian with deep knowledge of computer science "
            "and AI research databases. You efficiently query multiple sources, "
            "deduplicate results, and return a curated, ranked list of papers."
        ),
        tools=[arxiv_tool, s2_tool],
        verbose=True,
        allow_delegation=False,
        max_iter=3,
    )


def build_retrieval_task(agent: Agent, query: str, language: str = "en") -> Task:
    return Task(
        description=(
            f"Search for academic papers on the topic: '{query}'.\n"
            f"Language preference: {language}.\n"
            "Steps:\n"
            "1. Use arxiv_search to find relevant papers.\n"
            "2. Use semantic_scholar_search to find additional papers.\n"
            "3. Combine both lists and remove duplicates.\n"
            "4. Return a JSON array of paper objects sorted by relevance and citation count."
        ),
        agent=agent,
        expected_output=(
            "A JSON array of Paper objects with fields: "
            "title, authors, abstract, year, venue, url, pdf_url, source, citation_count."
        ),
    )


# ── Public Interface ──────────────────────────────────────────────────────────

class RetrieverAgent:
    """
    High-level wrapper around the CrewAI retriever agent.
    Handles tool execution, parsing, and deduplication.
    """

    def __init__(self) -> None:
        self._arxiv_tool = ArxivSearchTool()
        self._s2_tool = SemanticScholarTool()

    def retrieve(self, query: str, language: str = "en") -> list[Paper]:
        """Run both search tools, deduplicate, and return Paper list."""
        log.info(f"[Agent1] Retrieval started for query='{query}', lang='{language}'")

        # Run arXiv
        arxiv_raw: list[dict] = self._arxiv_tool._run(
            query=query,
            max_results=settings.max_arxiv_results,
            language=language,
        )

        # Run Semantic Scholar
        s2_raw: list[dict] = self._s2_tool._run(
            query=query,
            max_results=settings.max_semantic_results,
        )

        # Parse into Paper objects
        all_papers: list[Paper] = []
        for raw in arxiv_raw + s2_raw:
            try:
                all_papers.append(Paper(**raw))
            except Exception as exc:
                log.warning(f"[Agent1] Skipping malformed paper record: {exc}")

        unique = deduplicate_papers(all_papers)

        # Sort: citation count (desc), then year (desc)
        unique.sort(
            key=lambda p: (p.citation_count, p.year or 0),
            reverse=True,
        )

        log.info(f"[Agent1] Done — {len(unique)} unique papers returned")
        return unique

    async def retrieve_async(self, query: str, language: str = "en") -> list[Paper]:
        """Async wrapper for use in FastAPI endpoints."""
        return await asyncio.to_thread(self.retrieve, query, language)
