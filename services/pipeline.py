"""
researchpilot/services/pipeline.py
────────────────────────────────────
ResearchPilot Pipeline Orchestrator
  Wires Agent 1 → Agent 2 → Agent 3 → Agent 4 → Reflection Loop
  in a single, observable, fault-tolerant execution chain.

Usage:
    pipeline = ResearchPipeline()
    result = await pipeline.run_async("transformer architectures", language="en")
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Callable

from core.logger import log
from core.models import (
    AgentLog,
    AgentRole,
    Language,
    PipelineResult,
    PipelineStatus,
)
from agents.agent1_retriever import RetrieverAgent
from agents.agent2_extractor import ExtractorAgent
from agents.agent3_synthesizer import SynthesizerAgent
from agents.agent4_gap_analyst import GapAnalystAgent
from agents.reflection_loop import ReflectionLoop


class ResearchPipeline:
    """
    Full 4-agent pipeline with AutoGen reflection.

    Execution order:
        Agent1 (retrieve) → Agent2 (extract) → Agent3 (synthesise) →
        Agent4 (gap analysis) → Reflection (debate & self-correct)
    """

    def __init__(
        self,
        max_papers_to_extract: int = 10,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> None:
        self._retriever = RetrieverAgent()
        self._extractor = ExtractorAgent()
        self._synthesizer = SynthesizerAgent()
        self._gap_analyst = GapAnalystAgent()
        self._reflector = ReflectionLoop()
        self._max_extract = max_papers_to_extract
        self._progress_cb = on_progress  # optional progress hook

    # ── Sync entry point ──────────────────────────────────────────────────────

    def run(self, query: str, language: str = "en") -> PipelineResult:
        """Synchronous pipeline execution. Blocks until complete."""
        lang = Language(language) if language in ("en", "bn") else Language.ENGLISH
        result = PipelineResult(query=query, language=lang, status=PipelineStatus.RUNNING)
        log.info(f"[Pipeline] Starting — query='{query}', lang={language}")

        try:
            result = self._run_agent1(query, lang, result)
            result = self._run_agent2(result)
            result = self._run_agent3(query, lang, result)
            result = self._run_agent4(query, lang, result)
            result = self._run_reflection(result)
            result.mark_complete()
            log.info(f"[Pipeline] Completed — job_id={result.job_id}")
        except Exception as exc:
            log.exception(f"[Pipeline] FAILED — {exc}")
            result.mark_failed(str(exc))

        return result

    # ── Async entry point ─────────────────────────────────────────────────────

    async def run_async(self, query: str, language: str = "en") -> PipelineResult:
        """Non-blocking async execution — use in FastAPI handlers."""
        return await asyncio.to_thread(self.run, query, language)

    # ── Agent Runners ─────────────────────────────────────────────────────────

    def _run_agent1(
        self, query: str, lang: Language, result: PipelineResult
    ) -> PipelineResult:
        agent_log = AgentLog(agent=AgentRole.RETRIEVER)
        self._notify_progress("agent1_retriever", 0.0)
        try:
            papers = self._retriever.retrieve(query, lang.value)
            result.papers = papers
            agent_log.status = "success"
            agent_log.message = f"{len(papers)} papers retrieved"
        except Exception as exc:
            agent_log.status = "failed"
            agent_log.message = str(exc)
            log.error(f"[Pipeline] Agent1 error: {exc}")
        finally:
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            self._notify_progress("agent1_retriever", 1.0)
        return result

    def _run_agent2(self, result: PipelineResult) -> PipelineResult:
        agent_log = AgentLog(agent=AgentRole.EXTRACTOR)
        self._notify_progress("agent2_extractor", 0.0)
        try:
            extracts = self._extractor.extract_papers(
                result.papers, max_papers=self._max_extract
            )
            result.extracts = extracts
            agent_log.status = "success"
            agent_log.message = f"{len(extracts)} papers extracted"
        except Exception as exc:
            agent_log.status = "failed"
            agent_log.message = str(exc)
            log.error(f"[Pipeline] Agent2 error: {exc}")
        finally:
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            self._notify_progress("agent2_extractor", 1.0)
        return result

    def _run_agent3(
        self, query: str, lang: Language, result: PipelineResult
    ) -> PipelineResult:
        agent_log = AgentLog(agent=AgentRole.SYNTHESIZER)
        self._notify_progress("agent3_synthesizer", 0.0)

        if not result.extracts:
            log.warning("[Pipeline] No extracts — skipping Agent3")
            agent_log.status = "skipped"
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            return result

        try:
            review = self._synthesizer.synthesise(
                query, result.papers, result.extracts, lang
            )
            result.literature_review = review
            agent_log.status = "success"
            agent_log.message = f"Review: {review.word_count} words"
        except Exception as exc:
            agent_log.status = "failed"
            agent_log.message = str(exc)
            log.error(f"[Pipeline] Agent3 error: {exc}")
        finally:
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            self._notify_progress("agent3_synthesizer", 1.0)
        return result

    def _run_agent4(
        self, query: str, lang: Language, result: PipelineResult
    ) -> PipelineResult:
        agent_log = AgentLog(agent=AgentRole.GAP_ANALYST)
        self._notify_progress("agent4_gap_analyst", 0.0)

        if result.literature_review is None:
            log.warning("[Pipeline] No review — skipping Agent4")
            agent_log.status = "skipped"
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            return result

        try:
            gap_analysis = self._gap_analyst.analyse(
                query, result.literature_review, lang
            )
            result.gap_analysis = gap_analysis
            agent_log.status = "success"
            agent_log.message = f"{len(gap_analysis.gaps)} gaps identified"
        except Exception as exc:
            agent_log.status = "failed"
            agent_log.message = str(exc)
            log.error(f"[Pipeline] Agent4 error: {exc}")
        finally:
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            self._notify_progress("agent4_gap_analyst", 1.0)
        return result

    def _run_reflection(self, result: PipelineResult) -> PipelineResult:
        agent_log = AgentLog(agent=AgentRole.REFLECTOR)
        self._notify_progress("reflection_loop", 0.0)

        if result.literature_review is None:
            log.warning("[Pipeline] No review — skipping reflection")
            agent_log.status = "skipped"
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            return result

        try:
            reflection = self._reflector.run(result.literature_review)
            result.reflection = reflection
            agent_log.status = "success"
            agent_log.message = (
                f"{reflection.total_rounds} rounds, "
                f"converged={reflection.converged}"
            )
        except Exception as exc:
            agent_log.status = "failed"
            agent_log.message = str(exc)
            log.error(f"[Pipeline] Reflection error: {exc}")
        finally:
            agent_log.finished_at = datetime.utcnow()
            result.agent_logs.append(agent_log)
            self._notify_progress("reflection_loop", 1.0)
        return result

    def _notify_progress(self, stage: str, fraction: float) -> None:
        if self._progress_cb:
            try:
                self._progress_cb(stage, fraction)
            except Exception:
                pass
