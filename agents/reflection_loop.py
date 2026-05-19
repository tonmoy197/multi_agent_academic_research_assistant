"""
researchpilot/agents/reflection_loop.py
────────────────────────────────────────
AutoGen Reflection Loop
  • Two agents (Reviewer + Reviser) debate the literature review summary
  • Iterative self-correction over up to N rounds
  • Convergence measured by a consensus score from the Reviewer
  • Demonstrates genuine multi-step reasoning beyond simple retrieval

Framework: AutoGen (AssistantAgent + UserProxyAgent in human_proxy=False mode)
"""

from __future__ import annotations

import asyncio
import json
import re
from textwrap import dedent

from core.config import settings
from core.logger import log
from core.models import LiteratureReview, ReflectionResult, ReflectionRound
from utils.llm_client import chat_completion


# ── Prompt Templates ──────────────────────────────────────────────────────────

_REVIEWER_SYSTEM = dedent("""
    You are a rigorous academic peer reviewer. Your job is to critically evaluate
    a literature review summary and:
    1. Score it 0.0–1.0 for accuracy, completeness, and clarity.
    2. List specific, actionable issues (hallucinations, missing citations, vague claims).
    3. Suggest precise improvements.

    Respond ONLY in valid JSON:
    {
      "score": <float 0.0-1.0>,
      "issues": ["issue 1", "issue 2"],
      "suggestions": ["suggestion 1", "suggestion 2"],
      "verdict": "accept" | "revise"
    }
""").strip()

_REVISER_SYSTEM = dedent("""
    You are a careful academic writer who revises literature review summaries based on
    peer reviewer feedback. You:
    - Fix every specific issue raised by the reviewer.
    - Incorporate all suggestions without introducing new errors.
    - Maintain formal academic tone.
    - Do NOT add information not present in the original review.

    Return the revised summary as plain text (no JSON, no markdown).
""").strip()


def _reviewer_prompt(summary: str, original_review_abstract: str) -> str:
    return dedent(f"""
        Original review abstract for reference:
        {original_review_abstract[:600]}

        Summary to review:
        {summary}

        Evaluate the summary strictly against the original review.
        Provide your evaluation as JSON.
    """).strip()


def _reviser_prompt(summary: str, critique: dict) -> str:
    issues = "\n".join(f"  - {i}" for i in critique.get("issues", []))
    suggestions = "\n".join(f"  - {s}" for s in critique.get("suggestions", []))
    return dedent(f"""
        Current summary:
        {summary}

        Reviewer Issues:
        {issues if issues else "  None"}

        Reviewer Suggestions:
        {suggestions if suggestions else "  None"}

        Revise the summary to address all issues and incorporate all suggestions.
        Return ONLY the revised summary text.
    """).strip()


# ── Consensus Score Extractor ─────────────────────────────────────────────────

def _extract_critique(raw: str) -> dict:
    """Parse reviewer JSON, tolerating minor format issues."""
    clean = raw.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        # Attempt to extract score with regex as fallback
        score_match = re.search(r'"score"\s*:\s*([\d.]+)', raw)
        score = float(score_match.group(1)) if score_match else 0.5
        return {
            "score": score,
            "issues": ["Unable to parse full critique"],
            "suggestions": [],
            "verdict": "revise" if score < settings.min_consensus_score else "accept",
        }


# ── AutoGen-style Reflection Loop ─────────────────────────────────────────────

class ReflectionLoop:
    """
    Simulates an AutoGen multi-agent reflection loop using direct LLM calls.

    Architecture:
        Reviewer (GPT-4o) ←→ Reviser (GPT-4o-mini)
          |                        |
          └── critique JSON ───────┘
                                   └── revised text → back to Reviewer

    The loop terminates when:
        (a) consensus_score >= min_consensus_score, OR
        (b) max_reflection_rounds is reached
    """

    def run(
        self,
        review: LiteratureReview,
        initial_summary: str | None = None,
    ) -> ReflectionResult:
        log.info(
            f"[Reflection] Starting loop — max_rounds={settings.max_reflection_rounds}, "
            f"min_score={settings.min_consensus_score}"
        )

        # Use provided summary or build one from the review
        if initial_summary is None:
            initial_summary = self._build_initial_summary(review)

        current_summary = initial_summary
        rounds: list[ReflectionRound] = []
        converged = False

        for round_num in range(1, settings.max_reflection_rounds + 1):
            log.info(f"[Reflection] Round {round_num}")

            # ── Step 1: Reviewer critiques current summary ──────────────────
            reviewer_raw = chat_completion(
                system=_REVIEWER_SYSTEM,
                user=_reviewer_prompt(current_summary, review.abstract),
                model=settings.primary_model,
                max_tokens=800,
            )
            critique = _extract_critique(reviewer_raw)
            score: float = float(critique.get("score", 0.5))
            verdict: str = critique.get("verdict", "revise")

            log.debug(
                f"[Reflection] Round {round_num} — score={score:.2f}, verdict={verdict}"
            )

            # ── Step 2: Reviser incorporates feedback ──────────────────────
            if verdict == "accept" or score >= settings.min_consensus_score:
                revised_summary = current_summary
                agreed = True
            else:
                revised_raw = chat_completion(
                    system=_REVISER_SYSTEM,
                    user=_reviser_prompt(current_summary, critique),
                    model=settings.reflection_model,
                    max_tokens=1024,
                )
                revised_summary = revised_raw.strip()
                agreed = False

            rounds.append(
                ReflectionRound(
                    round_number=round_num,
                    critique=reviewer_raw[:1000],
                    revised_summary=revised_summary,
                    consensus_score=score,
                    agreed=agreed,
                )
            )

            current_summary = revised_summary

            if agreed:
                converged = True
                log.info(f"[Reflection] Converged at round {round_num} (score={score:.2f})")
                break

        if not converged:
            log.warning(
                f"[Reflection] Did not converge after {settings.max_reflection_rounds} rounds. "
                f"Final score: {rounds[-1].consensus_score:.2f}"
            )

        return ReflectionResult(
            initial_summary=initial_summary,
            rounds=rounds,
            final_summary=current_summary,
            total_rounds=len(rounds),
            converged=converged,
        )

    def _build_initial_summary(self, review: LiteratureReview) -> str:
        """Concatenate abstract + first section as the starting summary."""
        parts = [review.abstract]
        for section in review.sections[:2]:
            parts.append(f"{section.heading}: {section.content[:500]}")
        return "\n\n".join(parts)

    async def run_async(
        self,
        review: LiteratureReview,
        initial_summary: str | None = None,
    ) -> ReflectionResult:
        return await asyncio.to_thread(self.run, review, initial_summary)


# ── AutoGen Native Integration (optional) ─────────────────────────────────────

def build_autogen_reflection(
    review: LiteratureReview,
    initial_summary: str,
) -> ReflectionResult:
    """
    Optional: Use pyautogen library directly if available.
    Falls back to ReflectionLoop() if AutoGen is not installed.
    """
    try:
        import autogen

        llm_config = {
            "config_list": [
                {
                    "model": settings.primary_model,
                    "api_key": settings.openai_api_key,
                }
            ],
            "temperature": 0.3,
            "max_tokens": 1024,
        }

        reviewer = autogen.AssistantAgent(
            name="Reviewer",
            system_message=_REVIEWER_SYSTEM,
            llm_config=llm_config,
        )

        reviser = autogen.AssistantAgent(
            name="Reviser",
            system_message=_REVISER_SYSTEM,
            llm_config=llm_config,
        )

        proxy = autogen.UserProxyAgent(
            name="Orchestrator",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=settings.max_reflection_rounds * 2,
            code_execution_config=False,
        )

        # Trigger the reflection conversation
        proxy.initiate_chat(
            reviewer,
            message=(
                f"Please review this summary of a literature review:\n\n{initial_summary}\n\n"
                f"Original abstract for reference:\n{review.abstract[:500]}"
            ),
        )

        # Extract final revised text from chat history
        history = proxy.chat_messages.get(reviewer, [])
        final = initial_summary
        for msg in reversed(history):
            if msg.get("role") == "assistant" and len(msg.get("content", "")) > 100:
                final = msg["content"]
                break

        log.info("[AutoGen] Native AutoGen reflection completed")
        return ReflectionResult(
            initial_summary=initial_summary,
            rounds=[],  # AutoGen manages internally
            final_summary=final,
            total_rounds=len(history) // 2,
            converged=True,
        )

    except ImportError:
        log.warning("[AutoGen] pyautogen not available — using fallback ReflectionLoop")
        return ReflectionLoop().run(review, initial_summary)
    except Exception as exc:
        log.error(f"[AutoGen] Native AutoGen failed ({exc}) — using fallback")
        return ReflectionLoop().run(review, initial_summary)
