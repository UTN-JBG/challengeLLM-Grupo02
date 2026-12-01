"""
Microservicio Caja Negra (src/server.py).
Expone el contrato estándar exigido por el Evaluador Remoto Cloud:
  - GET  /health -> Verificación de disponibilidad de pre-vuelo (sin descontar cuota).
  - POST /solve  -> Recibe `CaseInput` y retorna `CaseOutput` validado con Pydantic.

Este archivo es sólo la capa de entrada HTTP: la orquestación agéntica vive en
`src/agent.py` (Nivel 3: Analista + Investigador + Auditor sobre herramientas
deterministas de `src/tools.py`).

Garantías del endpoint:
  * Los endpoints y sus rutas no cambian (invariante #1 de AGENTS.md).
  * SIEMPRE responde un `CaseOutput` validado (nunca HTTP 5xx por una excepción
    interna del agente: eso costaría -1.5 puntos).
  * Serializa las corridas con un lock para que en Colab (un solo proceso GPU)
    sólo haya un caso en vuelo a la vez.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from fastapi import FastAPI

try:
    from .agent import solve_case
    from .schemas import CaseInput, CaseOutput, TokenUsage, Verdict
except ImportError:  # pragma: no cover - ejecución como paquete plano
    from agent import solve_case
    from schemas import CaseInput, CaseOutput, TokenUsage, Verdict

logger = logging.getLogger("blackbox.solve")

RUNTIME_ENV = os.getenv("RUNTIME_ENV", "local")

app = FastAPI(
    title="UTN FRSR - Agentic Financial RAG Black-Box Endpoint",
    version="3.0.0",
    description="Contrato estándar POST /solve para el Benchmark Challenge sobre formularios 10-K.",
)

# Un caso a la vez: evita llamadas concurrentes al LLM en el mismo proceso
# (crítico en el runtime de Colab, donde el modelo GGUF vive en el mismo kernel).
_SOLVE_LOCK = threading.Lock()


@app.get("/health")
def healthcheck() -> dict[str, Any]:
    """Verificación de pre-vuelo invocada por el Evaluador Remoto antes de cada corrida."""
    return {
        "status": "ok",
        "service": "starter-kit-blackbox-endpoint",
        "runtime": RUNTIME_ENV,
    }


def _safe_abstain(case_input: CaseInput, reason: str) -> CaseOutput:
    """Última red de seguridad: salida válida aunque falle todo lo demás."""
    return CaseOutput(
        case_id=case_input.case_id,
        verdict=Verdict.ABSTAIN,
        primary_value=None,
        scale=None,
        derivation=f"ABSTAIN: {reason}"[:500],
        execution_trace=[],
        usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0, llm_calls=0),
    )


@app.post("/solve", response_model=CaseOutput)
def solve_endpoint(case_input: CaseInput) -> CaseOutput:
    """Punto de entrada principal del desafío: CaseInput -> CaseOutput validado."""
    try:
        with _SOLVE_LOCK:
            output = solve_case(case_input)
    except Exception as exc:  # nunca propagar 5xx al evaluador
        logger.exception("Fallo irrecuperable resolviendo %s", case_input.case_id)
        output = _safe_abstain(case_input, f"error interno ({type(exc).__name__}: {exc})")

    try:
        # Doble validación de contrato (invariante #3 de AGENTS.md)
        return CaseOutput.model_validate(output.model_dump(mode="json"))
    except Exception as exc:  # pragma: no cover - red de seguridad
        logger.exception("CaseOutput inválido para %s", case_input.case_id)
        return _safe_abstain(case_input, f"contrato inválido ({type(exc).__name__}: {exc})")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
