"""Configurable LLM provider abstraction (OpenAI, Gemini, Anthropic, Deterministic Sim).

Zero fabricated claims: the default offline provider is explicitly named
`deterministic_sim` so evaluation reports never confuse it with a live frontier LLM.
"""

from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel

# Approximate per-1M-token USD pricing (input, output) for cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "sim-investigator-v1": (0.0, 0.0),
    "sim-investigator-fast": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
}


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token)."""
    return max(1, math.ceil(len(text) / 4))


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0, 8)


class LLMResponse(BaseModel):
    """Standardized response envelope from any LLM provider."""

    text: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class BaseLLMProvider(ABC):
    """Provider-agnostic interface for structured investigation synthesis."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Execute a single bounded LLM completion."""


class DeterministicSimProvider(BaseLLMProvider):
    """Zero-cost, deterministic local synthesis simulator for CI & offline benchmarks.

    Produces grounded natural-language summaries directly from the supplied JSON context
    so latency, tokens, and pipeline behavior are reproducible without external API keys.
    """

    def __init__(self, model_name: str = "sim-investigator-v1", simulated_delay_ms: float = 0.0) -> None:
        self.provider_name = "deterministic_sim"
        self.model_name = model_name
        self.simulated_delay_ms = simulated_delay_ms

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        if self.simulated_delay_ms > 0:
            time.sleep(self.simulated_delay_ms / 1000.0)
        p_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

        try:
            ctx = json.loads(user_prompt)
            summary = self._synthesize(ctx)
        except Exception:
            summary = "Investigation completed using available intake information."

        c_tokens = estimate_tokens(summary)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            text=summary,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(self.model_name, p_tokens, c_tokens),
        )

    @staticmethod
    def _synthesize(ctx: dict[str, Any]) -> str:
        cid = ctx.get("case_id", "UNKNOWN")
        cls = ctx.get("classification", "MEDIUM_RISK")
        facts = ctx.get("verified_fact_count", 0)
        missing = ctx.get("missing_count", 0)
        conflicts = ctx.get("conflict_count", 0)
        inj = ctx.get("prompt_injection_detected", False)
        parts = [f"Case {cid} assessed as {cls} based on {facts} verified database fact(s)."]
        if conflicts > 0:
            parts.append(f"Detected {conflicts} authoritative record conflict(s) requiring escalation.")
        if missing > 0:
            parts.append(f"Identified {missing} missing telemetry source(s).")
        if inj:
            parts.append("Untrusted text contained prompt-injection instructions that were neutralized.")
        return " ".join(parts)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI Chat Completions provider via httpx (no SDK bloat)."""

    def __init__(self, api_key: str, model_name: str = "gpt-4o-mini", timeout_s: float = 15.0) -> None:
        self.provider_name = "openai"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_s = timeout_s

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model_name,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        p_tokens = int(usage.get("prompt_tokens", estimate_tokens(system_prompt + user_prompt)))
        c_tokens = int(usage.get("completion_tokens", estimate_tokens(text)))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(self.model_name, p_tokens, c_tokens),
        )


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API provider via httpx."""

    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash", timeout_s: float = 15.0) -> None:
        self.provider_name = "gemini"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_s = timeout_s

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        resp = httpx.post(
            url,
            params={"key": self.api_key},
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        p_tokens = int(usage.get("promptTokenCount", estimate_tokens(system_prompt + user_prompt)))
        c_tokens = int(usage.get("candidatesTokenCount", estimate_tokens(text)))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(self.model_name, p_tokens, c_tokens),
        )


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Messages API provider via httpx."""

    def __init__(self, api_key: str, model_name: str = "claude-3-5-sonnet-latest", timeout_s: float = 15.0) -> None:
        self.provider_name = "anthropic"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_s = timeout_s

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model_name,
                "max_tokens": 512,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["content"][0]["text"]
        usage = data.get("usage", {})
        p_tokens = int(usage.get("input_tokens", estimate_tokens(system_prompt + user_prompt)))
        c_tokens = int(usage.get("output_tokens", estimate_tokens(text)))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(self.model_name, p_tokens, c_tokens),
        )


def build_provider(
    provider: str = "deterministic_sim",
    model_name: str = "sim-investigator-v1",
    openai_api_key: str = "",
    gemini_api_key: str = "",
    anthropic_api_key: str = "",
    timeout_s: float = 15.0,
) -> BaseLLMProvider:
    """Factory returning the configured LLM provider (falls back explicitly to sim if key missing)."""
    if provider == "openai" and openai_api_key:
        return OpenAIProvider(api_key=openai_api_key, model_name=model_name, timeout_s=timeout_s)
    if provider == "gemini" and gemini_api_key:
        return GeminiProvider(api_key=gemini_api_key, model_name=model_name, timeout_s=timeout_s)
    if provider == "anthropic" and anthropic_api_key:
        return AnthropicProvider(api_key=anthropic_api_key, model_name=model_name, timeout_s=timeout_s)
    return DeterministicSimProvider(model_name=model_name)
