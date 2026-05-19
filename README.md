# ResearchPilot 🔬

**Multi-Agent Academic Research Assistant**

A production-grade, 4-agent CrewAI system that retrieves papers from arXiv and Semantic Scholar, extracts structured content from PDFs via LlamaIndex RAG, synthesises literature reviews, identifies research gaps via live web search, and self-corrects through an AutoGen reflection loop — all exposed as a FastAPI REST service with Docker support.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                        ResearchPilot Pipeline                        │
│                                                                      │
│  User Query                                                          │
│      │                                                               │
│      ▼                                                               │
│  ┌──────────┐    arXiv API          ┌─────────────────────────────┐  │
│  │ Agent 1  │───────────────────►  │                             │  │
│  │Retriever │                       │   Deduplicated, ranked      │  │
│  │(CrewAI)  │───────────────────►  │   list of Paper objects     │  │
│  └──────────┘    Semantic Scholar   │                             │  │
│                  API               └───────────────┬─────────────┘  │
│                                                    │                 │
│                                                    ▼                 │
│  ┌──────────┐    PDF Download       ┌─────────────────────────────┐  │
│  │ Agent 2  │◄──────────────────── │                             │  │
│  │Extractor │                       │   PaperExtract objects:     │  │
│  │(LlamaIndex│──────────────────►  │   methodology, results,     │  │
│  │   RAG)   │   ChromaDB Vector     │   limitations, datasets     │  │
│  └──────────┘   Store Index         │                             │  │
│                                    └───────────────┬─────────────┘  │
│                                                    │                 │
│                                                    ▼                 │
│  ┌──────────┐    GPT-4o             ┌─────────────────────────────┐  │
│  │ Agent 3  │───────────────────►  │                             │  │
│  │Synthesizer│                      │   Structured Literature     │  │
│  │(CrewAI + │◄─────────────────── │   Review (JSON → Pydantic)  │  │
│  │  LLM)    │   en / bn output      │                             │  │
│  └──────────┘                      └───────────────┬─────────────┘  │
│                                                    │                 │
│                                                    ▼                 │
│  ┌──────────┐    DuckDuckGo         ┌─────────────────────────────┐  │
│  │ Agent 4  │◄──────────────────── │                             │  │
│  │Gap Analyst│   Live Web Search    │   GapAnalysis: prioritised  │  │
│  │(CrewAI)  │──────────────────►  │   ResearchGap objects       │  │
│  └──────────┘                      │                             │  │
│                                    └───────────────┬─────────────┘  │
│                                                    │                 │
│                                                    ▼                 │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │              AutoGen Reflection Loop                         │   │
│  │                                                              │   │
│  │   Reviewer (GPT-4o) ◄──────────────────► Reviser (GPT-4o-mini) │  │
│  │         │                                       │            │   │
│  │    critique JSON                          revised text       │   │
│  │         │                                       │            │   │
│  │         └────── consensus_score >= 0.75 ────────┘            │   │
│  │                    → converged!                               │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
│                          PipelineResult                              │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
researchpilot/
├── agents/
│   ├── agent1_retriever.py      # CrewAI: arXiv + Semantic Scholar search
│   ├── agent2_extractor.py      # LlamaIndex RAG: PDF extraction
│   ├── agent3_synthesizer.py    # CrewAI + LLM: literature review synthesis
│   ├── agent4_gap_analyst.py    # CrewAI + web search: gap identification
│   └── reflection_loop.py       # AutoGen: iterative self-correction
├── api/
│   └── app.py                   # FastAPI REST service (async jobs + sync endpoint)
├── core/
│   ├── config.py                # Pydantic Settings (env-based)
│   ├── logger.py                # Loguru structured logger
│   └── models.py                # Shared Pydantic data models
├── services/
│   └── pipeline.py              # Pipeline orchestrator (all 4 agents + reflection)
├── utils/
│   └── llm_client.py            # LLM abstraction (OpenAI / Anthropic)
├── tests/
│   └── test_pipeline.py         # 20+ unit + integration tests
├── main.py                      # Entrypoint (server + CLI)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/yourname/researchpilot
cd researchpilot
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Run with Docker (recommended)

```bash
docker compose up --build
# API available at http://localhost:8000
# Swagger UI at http://localhost:8000/docs
```

### 3. Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py --server
```

### 4. CLI usage

```bash
# English
python main.py --query "vision transformers for medical imaging" --language en

# Bengali
python main.py --query "বাংলা ভাষা প্রক্রিয়াকরণ" --language bn
```

---

## API Reference

### `POST /research` — Start async job

```json
{
  "query": "transformer architectures for low-resource NLP",
  "language": "en",
  "max_papers_to_extract": 10
}
```

Returns `202 Accepted`:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending",
  "message": "Job accepted. Poll GET /research/{job_id} for results."
}
```

### `GET /research/{job_id}` — Poll for results

When complete, returns the full `PipelineResult` including:
- `papers[]` — retrieved paper metadata
- `extracts[]` — structured PDF extractions
- `literature_review` — synthesised review with sections
- `gap_analysis` — prioritised research gaps
- `reflection` — AutoGen debate rounds + final summary

### `POST /research/sync` — Blocking run (for testing)

Same body as async endpoint. Blocks until pipeline completes.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Configuration

All config lives in `.env` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | — | Required for OpenAI |
| `PRIMARY_MODEL` | `gpt-4o` | Main synthesis model |
| `REFLECTION_MODEL` | `gpt-4o-mini` | Reviser in reflection loop |
| `MAX_ARXIV_RESULTS` | `20` | Papers fetched from arXiv |
| `MAX_SEMANTIC_RESULTS` | `15` | Papers from Semantic Scholar |
| `MAX_REFLECTION_ROUNDS` | `3` | Reflection loop max iterations |
| `MIN_CONSENSUS_SCORE` | `0.75` | Score threshold for convergence |
| `SUPPORTED_LANGUAGES` | `en,bn` | Comma-separated language codes |
| `PIPELINE_TIMEOUT_SECONDS` | `300` | Sync endpoint timeout |

---

## Language Support

ResearchPilot supports **English** (`en`) and **Bengali** (`bn`) for:
- Literature review synthesis (Agent 3)
- Research gap analysis (Agent 4)

Retrieval (Agents 1-2) always queries in English but can be extended to multilingual embeddings.

---

## Tech Stack

| Component | Framework |
|---|---|
| Agent orchestration | CrewAI 0.28 |
| PDF RAG | LlamaIndex 0.10 |
| Reflection loop | AutoGen 0.2 |
| Vector store | ChromaDB |
| Embeddings | OpenAI text-embedding-3-small |
| Web search | DuckDuckGo Search |
| REST API | FastAPI 0.111 |
| Containerisation | Docker + Compose |
| Config | Pydantic Settings |
| Logging | Loguru |
| Testing | pytest + pytest-asyncio |

---

## License

MIT
