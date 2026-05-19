"""
researchpilot/core/config.py
─────────────────────────────
Centralised settings loaded from environment / .env file.
All other modules import from here — never read os.environ directly.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ───────────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic"] = "openai"
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    primary_model: str = "gpt-4o"
    reflection_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # ── External APIs ──────────────────────────────────────────────────────
    semantic_scholar_api_key: str = ""
    max_arxiv_results: int = 20
    max_semantic_results: int = 15
    max_web_search_results: int = 10

    # ── RAG / Vector Store ─────────────────────────────────────────────────
    chroma_persist_dir: Path = Path("./data/chroma")
    chroma_collection_name: str = "research_papers"

    # ── Pipeline ───────────────────────────────────────────────────────────
    max_reflection_rounds: int = 3
    min_consensus_score: float = 0.75
    pipeline_timeout_seconds: int = 300

    # ── Server ─────────────────────────────────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_reload: bool = False
    log_level: str = "INFO"

    # ── Language ───────────────────────────────────────────────────────────
    supported_languages: str = "en,bn"

    # ── Storage ────────────────────────────────────────────────────────────
    upload_dir: Path = Path("./data/uploads")
    output_dir: Path = Path("./data/outputs")
    cache_dir: Path = Path("./data/cache")

    @field_validator("supported_languages", mode="before")
    @classmethod
    def parse_languages(cls, v: str) -> str:
        return v  # kept as comma-string; use .languages property

    @property
    def languages(self) -> list[str]:
        return [lang.strip() for lang in self.supported_languages.split(",")]

    def ensure_dirs(self) -> None:
        """Create all required directories if they don't exist."""
        for d in (
            self.chroma_persist_dir,
            self.upload_dir,
            self.output_dir,
            self.cache_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def anthropic_configured(self) -> bool:
        return bool(self.anthropic_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    s = Settings()
    s.ensure_dirs()

    # Propagate API keys to environment so downstream SDKs pick them up
    if s.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", s.openai_api_key)
    if s.anthropic_api_key:
        os.environ.setdefault("ANTHROPIC_API_KEY", s.anthropic_api_key)

    return s


# Convenience alias used across the codebase
settings = get_settings()
