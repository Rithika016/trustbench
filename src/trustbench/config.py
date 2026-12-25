"""Application configuration via Pydantic Settings (TRUSTBENCH_* env vars)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime settings with safe defaults for local development."""

    model_config = SettingsConfigDict(
        env_prefix="TRUSTBENCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["local", "test", "staging", "production"] = "local"
    database_url: str = Field(default=f"sqlite:///{(PROJECT_ROOT / 'data' / 'trustbench.db').as_posix()}")
    api_key: str = Field(default="dev-trustbench-key")
    require_auth: bool = Field(default=False)
    rate_limit_per_min: int = Field(default=120, ge=1, le=10_000)

    # Model provider settings
    model_provider: Literal["deterministic_sim", "openai", "gemini", "anthropic"] = "deterministic_sim"
    default_model: str = Field(default="sim-investigator-v1")
    openai_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")
    llm_timeout_s: float = Field(default=15.0, ge=0.5, le=120.0)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    # PayGuard integration
    payguard_url: str = Field(default="")
    payguard_timeout_s: float = Field(default=2.0, ge=0.1, le=30.0)

    # Agent safety bounds
    max_tool_retries: int = Field(default=2, ge=0, le=5)
    tool_timeout_s: float = Field(default=3.0, ge=0.1, le=30.0)
    max_agent_steps: int = Field(default=12, ge=1, le=30)

    # Versioning
    benchmark_version: str = Field(default="v1.0.0")
    agent_version: str = Field(default="trustbench-agent-v1.0.0")
    prompt_version: str = Field(default="prompt-v1.0.0")

    # Paths
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    reports_dir: Path = Field(default=PROJECT_ROOT / "reports")
    benchmark_dir: Path = Field(default=PROJECT_ROOT / "data" / "benchmark")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
