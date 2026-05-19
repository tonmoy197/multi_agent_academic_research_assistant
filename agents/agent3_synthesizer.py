"""
researchpilot/agents/agent3_synthesizer.py
───────────────────────────────────────────
Agent 3 — Literature Review Synthesizer
  • Takes all PaperExtract objects from Agent 2
  • Uses GPT-4o to synthesise a structured literature review
  • Supports English and Bengali output
  • Organises content into: Introduction, Methodology, Results,
    Limitations, Trends, Conclusion

Framework: CrewAI (LLM-backed agent with custom synthesis prompt)
"""

from __future__ import annotations

import asyncio
import json
from textwrap import dedent

from crewai import Agent, Task

from core.config import settings
from core.logger import log
from core.models import (
    Language,
    LiteratureReview,
    LiteratureSection,
    Paper,
    PaperExtract,
)
from utils.llm_client import chat_completion


# ── Prompt Templates ──────────────────────────────────────────────────────────

_SYSTEM_PROMPT_EN = dedent("""
    You are a world-class academic writer specialising in survey papers and
    systematic literature reviews. Your reviews are:
    - Technically precise and well-structured
    - Richly cross-referenced with paper IDs
    - Written in clear, formal academic English
    - Free of hallucinations (only cite information from the provided extracts)
""").strip()

_SYSTEM_PROMPT_BN = dedent("""
    আপনি একজন বিশ্বমানের একাডেমিক লেখক যিনি সার্ভে পেপার এবং সিস্টেমেটিক
    লিটারেচার রিভিউ বিশেষজ্ঞ। আপনার রিভিউ:
    - প্রযুক্তিগতভাবে নির্ভুল এবং সুসংগঠিত
    - পেপার আইডি সহ ক্রস-রেফারেন্সযুক্ত
    - স্পষ্ট, আনুষ্ঠানিক একাডেমিক বাংলায় লেখা
    - শুধুমাত্র প্রদত্ত এক্সট্র্যাক্টের তথ্য ব্যবহার করে
""").strip()


def _build_synthesis_prompt(
    query: str,
    extracts: list[PaperExtract],
    language: Language,
) -> str:
    # Serialise extracts compactly (avoid token bloat)
    extract_summaries = []
    for i, ex in enumerate(extracts[:20], 1):  # cap at 20 papers
        extract_summaries.append(
            f"[Paper {i} | ID: {ex.paper_id[:8]}]\n"
            f"Title: {ex.title}\n"
            f"Methodology: {ex.methodology[:400]}\n"
            f"Results: {ex.results[:300]}\n"
            f"Limitations: {ex.limitations[:200]}\n"
            f"Key Contributions: {'; '.join(ex.key_contributions[:3])}\n"
        )

    extracts_block = "\n\n".join(extract_summaries)

    if language == Language.BENGALI:
        return dedent(f"""
            গবেষণার বিষয়: {query}

            নিচে {len(extracts)} টি পেপারের এক্সট্র্যাক্ট দেওয়া হয়েছে:

            {extracts_block}

            এই তথ্যের উপর ভিত্তি করে একটি বিস্তারিত সাহিত্য পর্যালোচনা লিখুন যা JSON ফরম্যাটে থাকবে।
            JSON স্ট্রাকচার:
            {{
              "abstract": "200-300 শব্দের সংক্ষিপ্তসার",
              "sections": [
                {{"heading": "ভূমিকা", "content": "...", "cited_paper_ids": [...]}},
                {{"heading": "পদ্ধতিসমূহ", "content": "...", "cited_paper_ids": [...]}},
                {{"heading": "ফলাফল ও আলোচনা", "content": "...", "cited_paper_ids": [...]}},
                {{"heading": "সীমাবদ্ধতা", "content": "...", "cited_paper_ids": [...]}},
                {{"heading": "গবেষণার প্রবণতা", "content": "...", "cited_paper_ids": [...]}}
              ],
              "conclusion": "উপসংহার পাঠ্য"
            }}
        """).strip()

    return dedent(f"""
        Research Query: {query}

        Below are structured extracts from {len(extracts)} academic papers:

        {extracts_block}

        Based solely on the above extracts, write a comprehensive literature review
        in valid JSON with the following structure:
        {{
          "abstract": "200-300 word overview",
          "sections": [
            {{"heading": "Introduction & Background", "content": "...", "cited_paper_ids": ["id1", "id2"]}},
            {{"heading": "Methodologies & Approaches", "content": "...", "cited_paper_ids": [...]}},
            {{"heading": "Results & Discussion", "content": "...", "cited_paper_ids": [...]}},
            {{"heading": "Limitations & Challenges", "content": "...", "cited_paper_ids": [...]}},
            {{"heading": "Emerging Trends", "content": "...", "cited_paper_ids": [...]}}
          ],
          "conclusion": "conclusion text"
        }}

        Rules:
        - Only reference paper IDs that are in the provided extracts.
        - Be specific: include metric names, numbers, dataset names where available.
        - Each section should be 3-6 paragraphs.
        - Output ONLY the JSON, no markdown fences.
    """).strip()


# ── Synthesizer Core ──────────────────────────────────────────────────────────

class SynthesizerAgent:
    """
    Calls the LLM to produce a structured JSON literature review,
    then deserialises it into a LiteratureReview object.
    """

    def synthesise(
        self,
        query: str,
        papers: list[Paper],
        extracts: list[PaperExtract],
        language: Language = Language.ENGLISH,
    ) -> LiteratureReview:
        log.info(
            f"[Agent3] Synthesising review for '{query}' "
            f"({len(extracts)} extracts, lang={language.value})"
        )

        system = (
            _SYSTEM_PROMPT_BN if language == Language.BENGALI else _SYSTEM_PROMPT_EN
        )
        user = _build_synthesis_prompt(query, extracts, language)

        raw = chat_completion(
            system=system,
            user=user,
            model=settings.primary_model,
            max_tokens=4096,
        )

        review = self._parse_response(raw, query, papers, language)
        log.info(f"[Agent3] Review synthesised — {review.word_count} words")
        return review

    def _parse_response(
        self,
        raw: str,
        query: str,
        papers: list[Paper],
        language: Language,
    ) -> LiteratureReview:
        # Strip potential markdown fences
        clean = raw.strip().removeprefix("```json").removesuffix("```").strip()

        try:
            data = json.loads(clean)
        except json.JSONDecodeError as exc:
            log.warning(f"[Agent3] JSON parse failed ({exc}), using raw text")
            data = {
                "abstract": clean[:500],
                "sections": [{"heading": "Full Review", "content": clean, "cited_paper_ids": []}],
                "conclusion": "",
            }

        sections = [
            LiteratureSection(
                heading=s.get("heading", "Section"),
                content=s.get("content", ""),
                cited_paper_ids=s.get("cited_paper_ids", []),
            )
            for s in data.get("sections", [])
        ]

        word_count = sum(len(s.content.split()) for s in sections) + len(
            data.get("abstract", "").split()
        )

        return LiteratureReview(
            query=query,
            language=language,
            abstract=data.get("abstract", ""),
            sections=sections,
            conclusion=data.get("conclusion", ""),
            references=papers,
            word_count=word_count,
        )

    async def synthesise_async(
        self,
        query: str,
        papers: list[Paper],
        extracts: list[PaperExtract],
        language: Language = Language.ENGLISH,
    ) -> LiteratureReview:
        return await asyncio.to_thread(
            self.synthesise, query, papers, extracts, language
        )


# ── CrewAI wrapper (for full Crew orchestration) ──────────────────────────────

def build_synthesizer_agent() -> Agent:
    return Agent(
        role="Literature Review Synthesizer",
        goal=(
            "Synthesise structured PaperExtract data into a coherent, well-cited "
            "literature review covering methodology, results, and limitations."
        ),
        backstory=(
            "You are a prolific academic author who has written dozens of survey papers. "
            "You excel at weaving together disparate research findings into a cohesive narrative "
            "that reveals patterns, contradictions, and progress across the field."
        ),
        verbose=True,
        allow_delegation=False,
    )


def build_synthesis_task(
    agent: Agent,
    query: str,
    extracts: list[PaperExtract],
    language: Language = Language.ENGLISH,
) -> Task:
    extract_text = json.dumps([e.model_dump() for e in extracts[:10]], indent=2)
    return Task(
        description=(
            f"Synthesise a literature review for query: '{query}'\n"
            f"Language: {language.value}\n"
            f"Paper extracts:\n{extract_text[:4000]}\n\n"  # truncate for task description
            "Produce a structured review with: abstract, sections (Introduction, Methodology, "
            "Results, Limitations, Trends), and conclusion."
        ),
        agent=agent,
        expected_output=(
            "A JSON object with keys: abstract, sections (list of {heading, content, "
            "cited_paper_ids}), conclusion."
        ),
    )
