"""
Telemetría honesta del agente (invariante #4 de AGENTS.md).

Todos los nodos del flujo (Analista, Investigador, Auditor) acumulan sus tokens
en un único ``UsageTracker`` por caso, de modo que al construir el ``CaseOutput``
final se cumpla siempre:

    usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    usage.llm_calls >= 1   (siempre que hubo al menos una llamada real)
"""

from __future__ import annotations

from typing import Any

try:
    from .schemas import TokenUsage
except ImportError:  # pragma: no cover - ejecución como script suelto
    from schemas import TokenUsage

__all__ = ["UsageTracker"]


class UsageTracker:
    """Acumulador de tokens y llamadas LLM para un caso."""

    __slots__ = ("_prompt", "_completion", "_calls")

    def __init__(self) -> None:
        self._prompt = 0
        self._completion = 0
        self._calls = 0

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        llm_calls: int = 1,
    ) -> None:
        self._prompt += max(0, int(prompt_tokens))
        self._completion += max(0, int(completion_tokens))
        self._calls += max(0, int(llm_calls))

    def add_response(self, response: Any) -> None:
        """Acumula los contadores reportados por una ``LLMResponse``."""
        self.add(
            getattr(response, "prompt_tokens", 0),
            getattr(response, "completion_tokens", 0),
            getattr(response, "llm_calls", 1),
        )

    @property
    def llm_calls(self) -> int:
        return self._calls

    @property
    def total_tokens(self) -> int:
        return self._prompt + self._completion

    def to_usage(self) -> TokenUsage:
        """Construye el bloque ``usage`` validado por Pydantic."""
        return TokenUsage(
            prompt_tokens=self._prompt,
            completion_tokens=self._completion,
            total_tokens=self._prompt + self._completion,
            llm_calls=self._calls,
        )
