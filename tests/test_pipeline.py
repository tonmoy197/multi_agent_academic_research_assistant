"""
researchpilot/tests/test_pipeline.py
──────────────────────────────────────
Unit + integration tests for all pipeline components.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime
from uuid import uuid4

from core.models import (
    Author,
    GapAnalysis,
    Language,
    LiteratureReview,
    LiteratureSection,
    Paper,
    PaperExtract,
    PipelineResult,
    PipelineStatus,
    ReflectionResult,
    ReflectionRound,
    ResearchGap,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_paper() -> Paper:
    return Paper(
        id="paper-001",
        title="Attention Is All You Need",
        authors=[Author(name="Vaswani, A."), Author(name="Shazeer, N.")],
        abstract="We propose the Transformer, a model architecture solely based on attention mechanisms.",
        year=2017,
        venue="NeurIPS",
        arxiv_id="1706.03762",
        url="https://arxiv.org/abs/1706.03762",
        pdf_url="https://arxiv.org/pdf/1706.03762",
        citation_count=80000,
        source="arxiv",
    )


@pytest.fixture
def sample_extract(sample_paper: Paper) -> PaperExtract:
    return PaperExtract(
        paper_id=sample_paper.id,
        title=sample_paper.title,
        methodology="Multi-head self-attention with positional encoding.",
        results="State-of-the-art BLEU on WMT 2014 En-De: 28.4",
        limitations="Quadratic memory complexity with sequence length.",
        key_contributions=["Multi-head attention", "Positional encoding", "No recurrence"],
        datasets_used=["WMT 2014 English-German", "WMT 2014 English-French"],
        future_work="Extend to other modalities.",
        extraction_confidence=0.9,
    )


@pytest.fixture
def sample_review(sample_paper: Paper) -> LiteratureReview:
    return LiteratureReview(
        query="transformer architectures",
        language=Language.ENGLISH,
        abstract="This review covers transformer architectures introduced since 2017.",
        sections=[
            LiteratureSection(
                heading="Introduction",
                content="Transformers have revolutionised NLP.",
                cited_paper_ids=["paper-001"],
            ),
            LiteratureSection(
                heading="Methodology",
                content="Multi-head attention enables parallel computation.",
                cited_paper_ids=["paper-001"],
            ),
        ],
        conclusion="Transformers are the dominant paradigm in modern NLP.",
        references=[sample_paper],
        word_count=50,
    )


@pytest.fixture
def sample_gap_analysis() -> GapAnalysis:
    return GapAnalysis(
        query="transformer architectures",
        gaps=[
            ResearchGap(
                title="Efficient attention for long sequences",
                description="Standard attention is O(n²) — impractical for genomics, audio.",
                evidence=["Vaswani et al. noted quadratic complexity."],
                priority=5,
                suggested_approaches=["Sparse attention", "Linear attention approximations"],
            )
        ],
        trending_directions=["Mamba SSM", "Flash Attention"],
        web_sources=["https://arxiv.org/abs/2205.14135"],
    )


@pytest.fixture
def sample_reflection(sample_review: LiteratureReview) -> ReflectionResult:
    return ReflectionResult(
        initial_summary=sample_review.abstract,
        rounds=[
            ReflectionRound(
                round_number=1,
                critique='{"score": 0.9, "issues": [], "verdict": "accept"}',
                revised_summary=sample_review.abstract,
                consensus_score=0.9,
                agreed=True,
            )
        ],
        final_summary=sample_review.abstract,
        total_rounds=1,
        converged=True,
    )


# ── Model Tests ───────────────────────────────────────────────────────────────

class TestModels:
    def test_paper_creation(self, sample_paper: Paper):
        assert sample_paper.title == "Attention Is All You Need"
        assert sample_paper.citation_count == 80000
        assert sample_paper.source == "arxiv"

    def test_paper_extract_confidence(self, sample_extract: PaperExtract):
        assert 0.0 <= sample_extract.extraction_confidence <= 1.0

    def test_literature_review_word_count(self, sample_review: LiteratureReview):
        assert sample_review.word_count > 0

    def test_pipeline_result_lifecycle(self):
        result = PipelineResult(query="test", language=Language.ENGLISH)
        assert result.status == PipelineStatus.PENDING
        result.mark_complete()
        assert result.status == PipelineStatus.COMPLETED
        assert result.completed_at is not None

    def test_pipeline_result_failure(self):
        result = PipelineResult(query="test", language=Language.ENGLISH)
        result.mark_failed("something went wrong")
        assert result.status == PipelineStatus.FAILED
        assert result.error == "something went wrong"

    def test_gap_priority_range(self, sample_gap_analysis: GapAnalysis):
        for gap in sample_gap_analysis.gaps:
            assert 1 <= gap.priority <= 5

    def test_reflection_convergence(self, sample_reflection: ReflectionResult):
        assert sample_reflection.converged is True
        assert sample_reflection.total_rounds == 1
        assert sample_reflection.rounds[0].consensus_score == 0.9


# ── Agent 1 Tests ─────────────────────────────────────────────────────────────

class TestRetrieverAgent:
    def test_arxiv_tool_returns_papers(self):
        from agents.agent1_retriever import ArxivSearchTool
        tool = ArxivSearchTool()

        with patch("arxiv.Search") as mock_search:
            mock_result = MagicMock()
            mock_result.title = "Test Paper"
            mock_result.authors = [MagicMock(__str__=lambda self: "Author A")]
            mock_result.summary = "Abstract text."
            mock_result.published = MagicMock(year=2023)
            mock_result.journal_ref = None
            mock_result.get_short_id.return_value = "2301.00001"
            mock_result.entry_id = "https://arxiv.org/abs/2301.00001"
            mock_result.pdf_url = "https://arxiv.org/pdf/2301.00001"
            mock_search.return_value.results.return_value = [mock_result]

            papers = tool._run("test query", max_results=1)

        assert len(papers) == 1
        assert papers[0]["title"] == "Test Paper"
        assert papers[0]["source"] == "arxiv"

    def test_deduplication(self):
        from agents.agent1_retriever import deduplicate_papers
        p1 = Paper(title="  Attention Is All You Need  ", source="arxiv")
        p2 = Paper(title="attention is all you need", source="semantic_scholar")
        p3 = Paper(title="BERT: Pre-training", source="arxiv")
        result = deduplicate_papers([p1, p2, p3])
        assert len(result) == 2

    def test_retriever_returns_list(self):
        from agents.agent1_retriever import RetrieverAgent
        agent = RetrieverAgent()

        with patch.object(agent._arxiv_tool, "_run", return_value=[]):
            with patch.object(agent._s2_tool, "_run", return_value=[]):
                papers = agent.retrieve("empty query")
        assert isinstance(papers, list)


# ── Agent 2 Tests ─────────────────────────────────────────────────────────────

class TestExtractorAgent:
    def test_abstract_fallback(self, sample_paper: Paper):
        from agents.agent2_extractor import extract_from_abstract
        extract = extract_from_abstract(sample_paper)
        assert extract.paper_id == sample_paper.id
        assert extract.extraction_confidence == pytest.approx(0.3)
        assert "abstract" in extract.methodology.lower()

    def test_extractor_uses_fallback_for_no_pdf(self, sample_paper: Paper):
        from agents.agent2_extractor import ExtractorAgent
        paper_no_pdf = sample_paper.model_copy(update={"pdf_url": None})
        agent = ExtractorAgent()

        with patch("agents.agent2_extractor.extract_from_abstract") as mock_fallback:
            mock_fallback.return_value = PaperExtract(
                paper_id=paper_no_pdf.id, title=paper_no_pdf.title
            )
            extracts = agent.extract_papers([paper_no_pdf], max_papers=1)

        mock_fallback.assert_called_once()
        assert len(extracts) == 1


# ── Agent 3 Tests ─────────────────────────────────────────────────────────────

class TestSynthesizerAgent:
    def test_synthesiser_calls_llm(self, sample_paper: Paper, sample_extract: PaperExtract):
        from agents.agent3_synthesizer import SynthesizerAgent
        agent = SynthesizerAgent()

        mock_json = """{
            "abstract": "A review of transformer architectures.",
            "sections": [
                {"heading": "Introduction", "content": "Transformers changed NLP.", "cited_paper_ids": ["paper-001"]}
            ],
            "conclusion": "Transformers are dominant."
        }"""

        with patch("agents.agent3_synthesizer.chat_completion", return_value=mock_json):
            review = agent.synthesise(
                "transformers",
                [sample_paper],
                [sample_extract],
                Language.ENGLISH,
            )

        assert review.query == "transformers"
        assert len(review.sections) == 1
        assert review.sections[0].heading == "Introduction"

    def test_synthesiser_handles_json_error(self, sample_paper: Paper, sample_extract: PaperExtract):
        from agents.agent3_synthesizer import SynthesizerAgent
        agent = SynthesizerAgent()

        with patch("agents.agent3_synthesizer.chat_completion", return_value="NOT JSON AT ALL"):
            review = agent.synthesise("test", [sample_paper], [sample_extract])

        # Should not raise; falls back gracefully
        assert review.query == "test"
        assert len(review.sections) > 0


# ── Agent 4 Tests ─────────────────────────────────────────────────────────────

class TestGapAnalystAgent:
    def test_gap_analyst_returns_analysis(self, sample_review: LiteratureReview):
        from agents.agent4_gap_analyst import GapAnalystAgent
        agent = GapAnalystAgent()

        mock_snippets = [
            {"title": "Recent Work", "url": "https://example.com", "snippet": "Open problems in X."}
        ]
        mock_json = """{
            "gaps": [
                {
                    "title": "Long-context efficiency",
                    "description": "Transformers struggle with very long inputs.",
                    "evidence": ["Quadratic complexity noted in Vaswani et al."],
                    "priority": 5,
                    "suggested_approaches": ["Sparse attention"]
                }
            ],
            "trending_directions": ["Mamba", "RWKV"],
            "web_sources": ["https://arxiv.org/abs/2205.14135"]
        }"""

        with patch.object(agent._search_tool, "_run", return_value=mock_snippets):
            with patch("agents.agent4_gap_analyst.chat_completion", return_value=mock_json):
                analysis = agent.analyse("transformers", sample_review)

        assert len(analysis.gaps) == 1
        assert analysis.gaps[0].priority == 5
        assert "Mamba" in analysis.trending_directions


# ── Reflection Loop Tests ─────────────────────────────────────────────────────

class TestReflectionLoop:
    def test_converges_when_score_high(self, sample_review: LiteratureReview):
        from agents.reflection_loop import ReflectionLoop

        high_score_response = '{"score": 0.95, "issues": [], "suggestions": [], "verdict": "accept"}'

        with patch("agents.reflection_loop.chat_completion", return_value=high_score_response):
            loop = ReflectionLoop()
            result = loop.run(sample_review)

        assert result.converged is True
        assert result.total_rounds == 1

    def test_runs_multiple_rounds_when_low_score(self, sample_review: LiteratureReview):
        from agents.reflection_loop import ReflectionLoop

        low_score = '{"score": 0.4, "issues": ["Vague"], "suggestions": ["Add citations"], "verdict": "revise"}'
        revised_text = "A revised, more detailed summary with proper citations."

        call_count = 0

        def mock_chat(system, user, **kwargs):
            nonlocal call_count
            call_count += 1
            # Alternate between reviewer (returns JSON) and reviser (returns text)
            if "score" in system or "peer reviewer" in system.lower():
                return low_score
            return revised_text

        with patch("agents.reflection_loop.chat_completion", side_effect=mock_chat):
            loop = ReflectionLoop()
            result = loop.run(sample_review)

        assert result.total_rounds > 0
        assert not result.converged  # Score always low in this mock


# ── Pipeline Integration Tests ────────────────────────────────────────────────

class TestResearchPipeline:
    def test_pipeline_full_run_mocked(self):
        from services.pipeline import ResearchPipeline
        from core.models import Paper, PaperExtract, LiteratureReview, LiteratureSection, GapAnalysis

        pipeline = ResearchPipeline(max_papers_to_extract=2)

        mock_papers = [
            Paper(title=f"Paper {i}", source="arxiv", abstract="Test abstract.")
            for i in range(3)
        ]
        mock_extracts = [
            PaperExtract(paper_id=p.id, title=p.title, methodology="Test method.")
            for p in mock_papers
        ]
        mock_review = LiteratureReview(
            query="test",
            abstract="Test review.",
            sections=[LiteratureSection(heading="Intro", content="Intro text.")],
            conclusion="Test conclusion.",
        )
        mock_gaps = GapAnalysis(query="test", gaps=[])
        mock_reflection = ReflectionResult(
            initial_summary="Test.", final_summary="Test revised.", converged=True, total_rounds=1
        )

        with patch.object(pipeline._retriever, "retrieve", return_value=mock_papers):
            with patch.object(pipeline._extractor, "extract_papers", return_value=mock_extracts):
                with patch.object(pipeline._synthesizer, "synthesise", return_value=mock_review):
                    with patch.object(pipeline._gap_analyst, "analyse", return_value=mock_gaps):
                        with patch.object(pipeline._reflector, "run", return_value=mock_reflection):
                            result = pipeline.run("test query")

        assert result.status == PipelineStatus.COMPLETED
        assert len(result.papers) == 3
        assert len(result.extracts) == 3
        assert result.literature_review is not None
        assert result.gap_analysis is not None
        assert result.reflection is not None
        assert result.completed_at is not None

    def test_pipeline_handles_agent1_failure(self):
        from services.pipeline import ResearchPipeline

        pipeline = ResearchPipeline()
        with patch.object(pipeline._retriever, "retrieve", side_effect=RuntimeError("API down")):
            result = pipeline.run("test query")

        # Pipeline should not crash; subsequent agents are skipped
        assert result.status in (PipelineStatus.COMPLETED, PipelineStatus.FAILED)


# ── API Tests ─────────────────────────────────────────────────────────────────

class TestAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.app import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "llm_provider" in data

    def test_start_research_returns_job_id(self, client):
        with patch("api.app._run_pipeline_bg"):
            response = client.post(
                "/research",
                json={"query": "transformer architectures", "language": "en"},
            )
        assert response.status_code == 202
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "pending"

    def test_get_research_job_not_found(self, client):
        response = client.get(f"/research/{uuid4()}")
        assert response.status_code == 404

    def test_get_research_job_exists(self, client):
        # Start a job first
        with patch("api.app._run_pipeline_bg"):
            start_resp = client.post(
                "/research",
                json={"query": "BERT language models", "language": "en"},
            )
        job_id = start_resp.json()["job_id"]

        # Fetch it
        get_resp = client.get(f"/research/{job_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["job_id"] == job_id

    def test_list_jobs(self, client):
        response = client.get("/research")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_delete_job(self, client):
        with patch("api.app._run_pipeline_bg"):
            start_resp = client.post(
                "/research",
                json={"query": "to be deleted", "language": "en"},
            )
        job_id = start_resp.json()["job_id"]

        del_resp = client.delete(f"/research/{job_id}")
        assert del_resp.status_code == 204

        get_resp = client.get(f"/research/{job_id}")
        assert get_resp.status_code == 404
