"""
researchpilot/agents/agent2_extractor.py
─────────────────────────────────────────
Agent 2 — PDF Methodology/Results/Limitations Extractor
  • Downloads PDFs from paper URLs
  • Indexes them in a local ChromaDB via LlamaIndex
  • Uses RAG queries to extract methodology, results, limitations
  • Returns structured PaperExtract objects

Framework: LlamaIndex (VectorStoreIndex + RAG)
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import httpx
from crewai import Agent, Task
from crewai_tools import BaseTool

from core.config import settings
from core.logger import log
from core.models import Paper, PaperExtract

# LlamaIndex imports (guarded for environments without GPU)
try:
    from llama_index.core import (
        Document,
        Settings as LlamaSettings,
        StorageContext,
        VectorStoreIndex,
        load_index_from_storage,
    )
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI as LlamaOpenAI
    from llama_index.vector_stores.chroma import ChromaVectorStore
    import chromadb

    LLAMAINDEX_AVAILABLE = True
except ImportError:
    LLAMAINDEX_AVAILABLE = False
    log.warning("[Agent2] LlamaIndex not available — falling back to abstract extraction")


# ── PDF Downloader ────────────────────────────────────────────────────────────

def download_pdf(url: str, dest: Path, timeout: int = 60) -> bool:
    """Download a PDF to `dest`. Returns True on success."""
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            if "pdf" not in resp.headers.get("content-type", "").lower():
                log.warning(f"[PDF] Response at {url} may not be a PDF")
            dest.write_bytes(resp.content)
            log.debug(f"[PDF] Downloaded {len(resp.content)//1024} KB → {dest}")
            return True
    except Exception as exc:
        log.error(f"[PDF] Failed to download {url}: {exc}")
        return False


# ── LlamaIndex RAG Core ───────────────────────────────────────────────────────

class RAGExtractor:
    """
    Wraps LlamaIndex VectorStoreIndex backed by ChromaDB.
    Each paper is stored in its own sub-collection keyed by paper_id.
    """

    def __init__(self) -> None:
        if not LLAMAINDEX_AVAILABLE:
            return

        # Configure LlamaIndex global settings
        LlamaSettings.llm = LlamaOpenAI(
            model=settings.primary_model,
            api_key=settings.openai_api_key,
        )
        LlamaSettings.embed_model = OpenAIEmbedding(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        LlamaSettings.node_parser = SentenceSplitter(
            chunk_size=512, chunk_overlap=64
        )

        # Persistent ChromaDB client
        self._chroma_client = chromadb.PersistentClient(
            path=str(settings.chroma_persist_dir)
        )

    def _get_or_create_index(self, paper_id: str, pdf_path: Path) -> Any:
        """Load existing index for a paper or build a new one from the PDF."""
        collection_name = f"{settings.chroma_collection_name}_{paper_id[:16]}"

        try:
            collection = self._chroma_client.get_collection(collection_name)
            log.debug(f"[RAG] Loaded existing ChromaDB collection: {collection_name}")
        except Exception:
            collection = self._chroma_client.create_collection(collection_name)
            log.debug(f"[RAG] Created new ChromaDB collection: {collection_name}")

        vector_store = ChromaVectorStore(chroma_collection=collection)

        # Check if already indexed
        if collection.count() > 0:
            storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
            return VectorStoreIndex.from_vector_store(vector_store)

        # Load PDF and index it
        from llama_index.core import SimpleDirectoryReader
        docs = SimpleDirectoryReader(input_files=[str(pdf_path)]).load_data()
        storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(docs, storage_context=storage_ctx)
        log.info(f"[RAG] Indexed {len(docs)} document chunks for paper {paper_id}")
        return index

    def extract_section(self, paper_id: str, pdf_path: Path, section_query: str) -> str:
        """Run a RAG query to extract a specific section from the paper."""
        if not LLAMAINDEX_AVAILABLE:
            return "[LlamaIndex not available]"

        try:
            index = self._get_or_create_index(paper_id, pdf_path)
            engine = index.as_query_engine(similarity_top_k=5)
            response = engine.query(section_query)
            return str(response)
        except Exception as exc:
            log.error(f"[RAG] Extraction failed for {paper_id}: {exc}")
            return ""

    def extract_all(self, paper: Paper, pdf_path: Path) -> PaperExtract:
        """Extract all structured fields from a paper's PDF."""
        log.info(f"[Agent2] Extracting structured content from: {paper.title[:60]}…")

        queries = {
            "methodology": (
                "What is the methodology, approach, or method proposed in this paper? "
                "Describe algorithms, architectures, datasets, and experimental setup."
            ),
            "results": (
                "What are the main results, performance metrics, and quantitative findings? "
                "Include tables, benchmarks, and comparisons with baselines."
            ),
            "limitations": (
                "What are the limitations, failure cases, or weaknesses acknowledged by the authors?"
            ),
            "key_contributions": (
                "List the key contributions and novel ideas introduced in this paper."
            ),
            "datasets_used": (
                "Which datasets were used for training, evaluation, or experiments?"
            ),
            "future_work": (
                "What future work or open problems do the authors suggest?"
            ),
        }

        raw_chunks = []
        results: dict[str, Any] = {}

        for field, query in queries.items():
            result = self.extract_section(paper.id, pdf_path, query)
            results[field] = result
            if result:
                raw_chunks.append(f"[{field}] {result[:200]}")

        # Parse key_contributions and datasets_used as lists
        def _split_list(text: str) -> list[str]:
            lines = [l.strip("•- ").strip() for l in text.split("\n") if l.strip()]
            return [l for l in lines if len(l) > 10][:10]

        return PaperExtract(
            paper_id=paper.id,
            title=paper.title,
            methodology=results.get("methodology", ""),
            results=results.get("results", ""),
            limitations=results.get("limitations", ""),
            key_contributions=_split_list(results.get("key_contributions", "")),
            datasets_used=_split_list(results.get("datasets_used", "")),
            future_work=results.get("future_work", ""),
            raw_chunks=raw_chunks,
        )


# ── Fallback: abstract-only extraction ───────────────────────────────────────

def extract_from_abstract(paper: Paper) -> PaperExtract:
    """
    When no PDF is available, extract what we can from the abstract.
    Uses simple heuristics; no LLM call needed.
    """
    abstract = paper.abstract or ""
    return PaperExtract(
        paper_id=paper.id,
        title=paper.title,
        methodology=f"[From abstract] {abstract[:500]}",
        results="See abstract for summary of results.",
        limitations="Limited information available without full PDF.",
        extraction_confidence=0.3,
    )


# ── CrewAI Tool wrapping RAG ──────────────────────────────────────────────────

class PDFExtractionTool(BaseTool):
    """CrewAI-compatible tool that downloads a PDF and extracts structured content."""

    name: str = "pdf_extraction"
    description: str = (
        "Download and extract methodology, results, and limitations from a PDF. "
        "Input: {pdf_url, paper_id, title}. Returns structured JSON."
    )

    def _run(self, pdf_url: str, paper_id: str, title: str) -> dict:
        tmp_dir = Path(tempfile.mkdtemp())
        pdf_path = tmp_dir / f"{paper_id}.pdf"

        if not download_pdf(pdf_url, pdf_path):
            return {"error": "PDF download failed", "paper_id": paper_id}

        extractor = RAGExtractor()
        paper = Paper(id=paper_id, title=title, pdf_url=pdf_url)
        extract = extractor.extract_all(paper, pdf_path)
        return extract.model_dump()


def build_extractor_agent() -> Agent:
    return Agent(
        role="PDF Content Extractor",
        goal=(
            "Download academic paper PDFs and extract structured information: "
            "methodology, results, limitations, contributions, and datasets."
        ),
        backstory=(
            "You are a meticulous research analyst who reads academic papers in full "
            "and precisely extracts structured information. You understand scientific "
            "writing conventions and can identify key sections regardless of formatting."
        ),
        tools=[PDFExtractionTool()],
        verbose=True,
        allow_delegation=False,
        max_iter=5,
    )


def build_extraction_task(agent: Agent, papers: list[Paper]) -> Task:
    paper_summaries = "\n".join(
        f"- {p.title} (pdf: {p.pdf_url or 'N/A'})" for p in papers[:10]
    )
    return Task(
        description=(
            f"Extract structured content from the following {len(papers)} papers:\n"
            f"{paper_summaries}\n\n"
            "For each paper with a PDF URL:\n"
            "1. Use pdf_extraction to download and extract content.\n"
            "2. Return a JSON array of PaperExtract objects."
        ),
        agent=agent,
        expected_output=(
            "A JSON array of PaperExtract objects with fields: "
            "paper_id, title, methodology, results, limitations, key_contributions."
        ),
    )


# ── Public Interface ──────────────────────────────────────────────────────────

class ExtractorAgent:
    """Orchestrates PDF download → RAG extraction for a list of papers."""

    def __init__(self) -> None:
        self._rag = RAGExtractor()

    def extract_papers(
        self,
        papers: list[Paper],
        max_papers: int = 10,
    ) -> list[PaperExtract]:
        log.info(f"[Agent2] Extracting content from {min(len(papers), max_papers)} papers")
        extracts: list[PaperExtract] = []

        for paper in papers[:max_papers]:
            if not paper.pdf_url:
                log.debug(f"[Agent2] No PDF URL for '{paper.title[:50]}' — using abstract")
                extracts.append(extract_from_abstract(paper))
                continue

            tmp_dir = Path(tempfile.mkdtemp())
            pdf_path = tmp_dir / f"{paper.id}.pdf"

            if download_pdf(paper.pdf_url, pdf_path):
                extract = self._rag.extract_all(paper, pdf_path)
            else:
                extract = extract_from_abstract(paper)

            extracts.append(extract)

        log.info(f"[Agent2] Extraction complete — {len(extracts)} extracts produced")
        return extracts

    async def extract_papers_async(
        self, papers: list[Paper], max_papers: int = 10
    ) -> list[PaperExtract]:
        return await asyncio.to_thread(self.extract_papers, papers, max_papers)
