"""
researchpilot/agents/agent4_gap_analyst.py
───────────────────────────────────────────
Agent 4 — Research Gap Analyst
  • Reads the synthesised literature review
  • Performs live web search for recent work and preprints
  • Identifies open problems, underexplored areas, and future directions
  • Returns a structured GapAnalysis with prioritised gaps

Framework: CrewAI + DuckDuckGo live web search tool
"""

from __future__ import annotations

import asyncio
import json
from textwrap import dedent

from crewai import Agent, Task
from crewai_tools import BaseTool
from duckduckgo_search import DDGS

from core.config import settings
from core.logger import log
from core.models import GapAnalysis, Language, LiteratureReview, ResearchGap
from utils.llm_client import chat_completion


# ── Web Search Tool ───────────────────────────────────────────────────────────

class WebSearchTool(BaseTool):
    """DuckDuckGo-backed web search for live academic content."""

    name: str = "web_search"
    description: str = (
        "Search the web for recent papers, blog posts, and discussions on a topic. "
        "Input: {query, max_results}. Returns a list of {title, url, snippet}."
    )

    def _run(
        self,
        query: str,
        max_results: int = settings.max_web_search_results,
    ) -> list[dict]:
        log.info(f"[WebSearch] Searching: '{query}'")
        results: list[dict] = []

        try:
            with DDGS() as ddgs:
                for r in ddgs.text(
                    f"{query} research paper site:arxiv.org OR site:semanticscholar.org",
                    max_results=max_results,
                ):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    })
        except Exception as exc:
            log.error(f"[WebSearch] DuckDuckGo search failed: {exc}")

        log.debug(f"[WebSearch] {len(results)} results returned")
        return results


# ── Gap Analysis Prompt ───────────────────────────────────────────────────────

def _build_gap_prompt(
    query: str,
    review_text: str,
    web_snippets: list[dict],
    language: Language,
) -> str:
    snippets_block = "\n".join(
        f"[{i+1}] {s['title']} — {s['snippet'][:150]}"
        for i, s in enumerate(web_snippets[:15])
    )

    if language == Language.BENGALI:
        return dedent(f"""
            গবেষণার বিষয়: {query}

            সাহিত্য পর্যালোচনার সারসংক্ষেপ:
            {review_text[:3000]}

            সাম্প্রতিক ওয়েব অনুসন্ধানের ফলাফল:
            {snippets_block}

            উপরের তথ্যের ভিত্তিতে গবেষণার ফাঁকগুলি চিহ্নিত করুন এবং JSON ফরম্যাটে ফেরত দিন:
            {{
              "gaps": [
                {{
                  "title": "গ্যাপের নাম",
                  "description": "বিস্তারিত বিবরণ",
                  "evidence": ["প্রমাণ ১", "প্রমাণ ২"],
                  "priority": 1-5,
                  "suggested_approaches": ["পদ্ধতি ১", "পদ্ধতি ২"]
                }}
              ],
              "trending_directions": ["প্রবণতা ১", "প্রবণতা ২"],
              "web_sources": ["url1", "url2"]
            }}
        """).strip()

    return dedent(f"""
        Research Query: {query}

        Literature Review Summary:
        {review_text[:3000]}

        Recent Web Search Results:
        {snippets_block}

        Based on the literature review and recent web findings, identify concrete research
        gaps and open problems. Return valid JSON:
        {{
          "gaps": [
            {{
              "title": "Short gap name",
              "description": "Detailed explanation of why this is a gap and its significance",
              "evidence": ["Evidence from paper X", "Web snippet Y says..."],
              "priority": <1-5 integer, 5=most critical>,
              "suggested_approaches": ["Possible method 1", "Possible method 2"]
            }}
          ],
          "trending_directions": ["Emerging direction 1", "Emerging direction 2"],
          "web_sources": ["url1", "url2"]
        }}

        Rules:
        - Identify 4-8 distinct gaps.
        - Prioritise gaps that are (a) underexplored, (b) high-impact, (c) tractable.
        - Base all claims on the provided review + web snippets.
        - Output ONLY the JSON, no markdown fences.
    """).strip()


# ── Gap Analyst Core ──────────────────────────────────────────────────────────

class GapAnalystAgent:
    """
    Uses live web search + LLM reasoning to identify open research gaps.
    """

    def __init__(self) -> None:
        self._search_tool = WebSearchTool()

    def analyse(
        self,
        query: str,
        review: LiteratureReview,
        language: Language = Language.ENGLISH,
    ) -> GapAnalysis:
        log.info(f"[Agent4] Gap analysis started for '{query}'")

        # Build a text summary of the literature review for the prompt
        review_text = review.abstract + "\n\n"
        for section in review.sections:
            review_text += f"## {section.heading}\n{section.content[:600]}\n\n"

        # Live web searches
        search_queries = [
            f"open problems {query}",
            f"{query} future work challenges 2024 2025",
            f"{query} limitations gaps survey",
        ]

        web_snippets: list[dict] = []
        for sq in search_queries:
            results = self._search_tool._run(
                query=sq,
                max_results=settings.max_web_search_results // 2,
            )
            web_snippets.extend(results)

        log.debug(f"[Agent4] Collected {len(web_snippets)} web snippets")

        # LLM call
        prompt = _build_gap_prompt(query, review_text, web_snippets, language)
        raw = chat_completion(
            system="You are an expert research strategist who identifies high-impact open problems.",
            user=prompt,
            model=settings.primary_model,
            max_tokens=2048,
        )

        return self._parse_response(query, raw, web_snippets)

    def _parse_response(
        self,
        query: str,
        raw: str,
        web_snippets: list[dict],
    ) -> GapAnalysis:
        clean = raw.strip().removeprefix("```json").removesuffix("```").strip()

        try:
            data = json.loads(clean)
        except json.JSONDecodeError as exc:
            log.warning(f"[Agent4] JSON parse failed ({exc}) — returning empty analysis")
            return GapAnalysis(query=query)

        gaps = [
            ResearchGap(
                title=g.get("title", ""),
                description=g.get("description", ""),
                evidence=g.get("evidence", []),
                priority=int(g.get("priority", 3)),
                suggested_approaches=g.get("suggested_approaches", []),
            )
            for g in data.get("gaps", [])
        ]

        web_sources = data.get("web_sources", [])
        # Also collect URLs from raw web snippets as fallback
        if not web_sources:
            web_sources = [s["url"] for s in web_snippets[:5] if s.get("url")]

        return GapAnalysis(
            query=query,
            gaps=sorted(gaps, key=lambda g: g.priority, reverse=True),
            trending_directions=data.get("trending_directions", []),
            web_sources=web_sources,
        )

    async def analyse_async(
        self,
        query: str,
        review: LiteratureReview,
        language: Language = Language.ENGLISH,
    ) -> GapAnalysis:
        return await asyncio.to_thread(self.analyse, query, review, language)


# ── CrewAI wrappers ───────────────────────────────────────────────────────────

def build_gap_analyst_agent() -> Agent:
    return Agent(
        role="Research Gap Analyst",
        goal=(
            "Identify concrete, high-impact open research problems by combining "
            "literature review findings with live web search results."
        ),
        backstory=(
            "You are a seasoned research strategist with a talent for spotting "
            "what is missing from a field. You cross-reference survey papers, "
            "recent preprints, and community discussions to pinpoint the most "
            "promising unsolved problems."
        ),
        tools=[WebSearchTool()],
        verbose=True,
        allow_delegation=False,
        max_iter=4,
    )


def build_gap_task(
    agent: Agent,
    query: str,
    review: LiteratureReview,
    language: Language = Language.ENGLISH,
) -> Task:
    review_abstract = review.abstract[:500]
    return Task(
        description=(
            f"Identify research gaps for topic: '{query}'\n"
            f"Language: {language.value}\n"
            f"Review abstract: {review_abstract}\n\n"
            "Steps:\n"
            "1. Use web_search to find recent open problems and unsolved challenges.\n"
            "2. Cross-reference with the literature review.\n"
            "3. Return a JSON GapAnalysis with prioritised gaps and trending directions."
        ),
        agent=agent,
        expected_output=(
            "A JSON object with: gaps (list of ResearchGap), "
            "trending_directions (list of strings), web_sources (list of URLs)."
        ),
    )
