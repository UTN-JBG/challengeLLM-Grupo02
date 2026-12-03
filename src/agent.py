"""
Pipeline agéntico (Fase 3 del plan de resolución).

Orquesta los tres nodos del Nivel 3 sobre las herramientas deterministas de
``src/tools.py``:

    [Contexto] -> Analista -> (guardrail de grounding) -> Investigador (tools)
                -> Arbitraje -> Auditor -> Guardrails finales -> CaseOutput

Niveles configurables con ``AGENT_LEVEL``:
    1  Analista 1-shot + guardrails deterministas           (más barato)
    2  + Investigador independiente y arbitraje             (segunda opinión)
    3  + Auditor de grounding / orden temporal / escala    (por defecto)

Invariantes que este módulo garantiza:
  * ``CaseOutput.model_validate`` siempre pasa (el servidor valida además por duplicado).
  * ``usage`` se acumula de TODAS las llamadas LLM reales del caso.
  * Toda aritmética pasa por ``safe_calculate`` (AST), jamás por el LLM.
  * Presupuesto de tiempo por caso (``CASE_TIME_BUDGET_S``) que degrada el flujo
    en lugar de arriesgar TIMEOUT (>90s) del evaluador remoto.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    from . import prompts as prompts_mod
    from .llm import BaseLLM, LLMError, build_llm, extract_json
    from .schemas import CaseInput, CaseOutput, ExecutionStep, Verdict
    from .telemetry import UsageTracker
    from .tools import (
        align_expression_with_question,
        detect_missing_years,
        detect_scale_hint,
        enforce_temporal_order,
        evidence_unit_families,
        focus_table_on_asked_years,
        inspect_table,
        normalize_expression,
        operands_are_percent_cells,
        operands_from_unrelated_rows,
        operands_only_in_table,
        operands_outside_asked_years,
        strip_times_100,
        RATIO_QUESTION_RE,
        _DIMENSIONLESS_RE,
        rescale_operands_to_evidence,
        safe_calculate,
        search_notes,
        verify_operands_grounded_in_evidence,
        years_missing_everywhere,
    )
except ImportError:  # pragma: no cover - ejecución como paquete plano
    import prompts as prompts_mod
    from llm import BaseLLM, LLMError, build_llm, extract_json
    from schemas import CaseInput, CaseOutput, ExecutionStep, Verdict
    from telemetry import UsageTracker
    from tools import (
        align_expression_with_question,
        detect_missing_years,
        detect_scale_hint,
        enforce_temporal_order,
        evidence_unit_families,
        focus_table_on_asked_years,
        inspect_table,
        normalize_expression,
        operands_are_percent_cells,
        operands_from_unrelated_rows,
        operands_only_in_table,
        operands_outside_asked_years,
        strip_times_100,
        RATIO_QUESTION_RE,
        _DIMENSIONLESS_RE,
        rescale_operands_to_evidence,
        safe_calculate,
        search_notes,
        verify_operands_grounded_in_evidence,
        years_missing_everywhere,
    )

__all__ = ["AgentConfig", "solve_case", "Proposal"]

_VALID_SCALES = {"percent", "thousand", "million", "billion"}
_MAGNITUDES = _VALID_SCALES - {"percent"}
_SCALE_RE = re.compile(r"in (billions|millions|thousands)|'000|\(000s\)|000s", re.I)
_FOOTNOTE_RE = re.compile(r"\((\d{1,2})\)")
_MIN_STAGE_SECONDS = 12.0


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def _env_flag(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(float(raw)) if raw is not None else default
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #


@dataclass
class AgentConfig:
    level: int = 3
    case_time_budget_s: float = 70.0
    # El Runner acota este valor al tiempo restante del caso, así que el techo
    # real por caso sigue siendo CASE_TIME_BUDGET_S (< 90s del evaluador remoto).
    call_timeout_s: float = 60.0
    max_tokens: int = 220
    temperature: float = 0.0
    use_investigator: bool = True
    # "on_conflict": el Auditor solo arbitra cuando Analista e Investigador no
    # coinciden. Con "always" un 7B reescribía respuestas ya consensuadas y
    # correctas (wrong_extraction / abstain_cautious en la calibración ciega).
    auditor_mode: str = "on_conflict"  # "always" | "on_conflict"
    max_tool_rounds: int = 1
    # Las notas completas entran siempre que no superen este tamaño: en dev_set
    # el máximo es ~8.4k caracteres (~2.5k tokens), muy por debajo de n_ctx.
    # Antes se recortaba a top_k=3 en el 27% de los casos y se perdía el
    # párrafo clave de preguntas table-text.
    notes_full_max_chars: int = 20000
    notes_top_k: int = 6
    trace_output_limit: int = 700
    # Guardrails deterministas finales
    enforce_temporal: bool = True
    abstain_on_missing_year: bool = True
    # Abstenerse si un operando sale de una fila sin relación con la pregunta
    # (error de extracción: -1 -> 0).
    row_guardrail: bool = True

    @classmethod
    def from_env(cls) -> "AgentConfig":
        level = max(1, min(3, _env_int("AGENT_LEVEL", 3)))
        use_investigator = (_env("USE_INVESTIGATOR", "1") or "1").lower() not in {
            "0",
            "false",
            "no",
        }
        if level == 1:
            use_investigator = False
        return cls(
            level=level,
            case_time_budget_s=_env_float("CASE_TIME_BUDGET_S", 70.0),
            call_timeout_s=_env_float("LLM_CALL_TIMEOUT_S", 60.0),
            max_tokens=_env_int("LLM_MAX_TOKENS", 220),
            temperature=_env_float("AGENT_TEMPERATURE", 0.0),
            use_investigator=use_investigator,
            auditor_mode=(_env("AUDITOR_MODE", "on_conflict") or "on_conflict").lower(),
            max_tool_rounds=_env_int("AGENT_MAX_TOOL_ROUNDS", 1),
            notes_full_max_chars=_env_int("NOTES_FULL_MAX_CHARS", 20000),
            enforce_temporal=_env_flag("ENFORCE_TEMPORAL_ORDER", True),
            abstain_on_missing_year=_env_flag("ABSTAIN_ON_MISSING_YEAR", True),
            row_guardrail=_env_flag("ROW_GUARDRAIL", True),
        )


# --------------------------------------------------------------------------- #
# Utilidades internas
# --------------------------------------------------------------------------- #


class _Trace:
    """Registro secuencial de pasos para ``execution_trace``."""

    def __init__(self, limit: int = 700) -> None:
        self._steps: list[ExecutionStep] = []
        self._limit = limit

    def add(self, tool_name: str, tool_input: Any, tool_output: Any) -> None:
        if isinstance(tool_input, str):
            tool_input = tool_input[: self._limit]
        text = tool_output if isinstance(tool_output, str) else str(tool_output)
        self._steps.append(
            ExecutionStep(
                step_index=len(self._steps) + 1,
                tool_name=tool_name,
                tool_input=tool_input if isinstance(tool_input, dict) else str(tool_input),
                tool_output=text[: self._limit],
            )
        )

    @property
    def steps(self) -> list[ExecutionStep]:
        return self._steps


@dataclass
class Proposal:
    """Propuesta normalizada de un nodo del agente."""

    source: str
    verdict: Verdict = Verdict.ABSTAIN
    expression: str = ""
    scale: str | None = None
    reason: str = ""
    value: float | None = None
    grounded: bool = False
    missing: list[str] = field(default_factory=list)
    year_errors: list[str] = field(default_factory=list)
    row_errors: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def solved(self) -> bool:
        return self.verdict == Verdict.SOLVED and self.value is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "verdict": self.verdict.value,
            "expression": self.expression,
            "scale": self.scale,
            "value": self.value,
            "reason": self.reason,
        }


def _coerce_scale(value: Any, hint: str | None = None) -> str | None:
    if value is None:
        return hint if isinstance(hint, str) and hint in _VALID_SCALES else None
    text = str(value).strip().lower()
    if text in _VALID_SCALES:
        return text
    if text in {"", "none", "null", "n/a", "na", "unitless", "ratio"}:
        return None
    for scale in _VALID_SCALES:
        if scale in text:
            return scale
    return hint if isinstance(hint, str) and hint in _VALID_SCALES else None


def _coerce_verdict(value: Any) -> Verdict:
    text = str(value or "").strip().upper()
    return Verdict.SOLVED if "SOLVED" in text else Verdict.ABSTAIN


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, 1e-6 * max(abs(a), abs(b)))


# --------------------------------------------------------------------------- #
# Contexto: retrieval adaptativo
# --------------------------------------------------------------------------- #


def _paragraph_dicts(case: CaseInput) -> list[dict[str, Any]]:
    return [{"index": p.index, "text": p.text} for p in case.paragraphs]


def _is_scale_note(text: str) -> bool:
    return bool(_SCALE_RE.search(text or ""))


def _footnote_markers(table: Sequence[Sequence[str]]) -> set[str]:
    markers: set[str] = set()
    for row in table:
        for cell in row:
            markers.update(_FOOTNOTE_RE.findall(str(cell)))
    return {m for m in markers if m.isdigit()}


def _build_notes_view(case: CaseInput, cfg: AgentConfig) -> tuple[str, str]:
    """Devuelve (vista de notas, modalidad de recuperación)."""
    paragraphs = _paragraph_dicts(case)
    if not paragraphs:
        return "NO_PARAGRAPHS_AVAILABLE", "none"

    if sum(len(p["text"]) for p in paragraphs) <= cfg.notes_full_max_chars:
        view = "\n".join(
            f"[Paragraph {p['index']}] {p['text']}" for p in paragraphs
        )
        return view, "full"

    # Casos largos: focalización léxica + preservación de notas de escala y footnotes
    selected: dict[int, dict[str, Any]] = {}
    for line in search_notes(paragraphs, case.question, top_k=cfg.notes_top_k).splitlines():
        match = re.match(r"\[Paragraph (\d+)\] (.*)", line, re.DOTALL)
        if match:
            idx = int(match.group(1))
            selected[idx] = {"index": idx, "text": match.group(2)}

    for p in paragraphs:
        if _is_scale_note(p["text"]):
            selected.setdefault(p["index"], p)

    markers = _footnote_markers(case.table)
    if markers:
        for p in paragraphs:
            text = p["text"].strip()
            if any(text.startswith(f"({m})") or text.startswith(f"{m}.") for m in markers):
                selected.setdefault(p["index"], p)

    ordered = sorted(selected.values(), key=lambda p: p["index"])
    view = "\n".join(f"[Paragraph {p['index']}] {p['text']}" for p in ordered)
    return view, "focused"


@dataclass
class CaseContext:
    table_view: str
    notes_view: str
    scale_hint: str | None
    missing_years: list[str]
    retrieval: str
    missing_everywhere: list[str] = field(default_factory=list)
    # Vista de la tabla solo con las columnas de los años pedidos (para el LLM).
    focus_table: list[list[str]] = field(default_factory=list)


def _build_context(case: CaseInput, cfg: AgentConfig, trace: _Trace) -> CaseContext:
    focus_table, dropped_years = focus_table_on_asked_years(case.table, case.question)
    table_view = inspect_table(focus_table, row_query=None, max_rows=60)
    if dropped_years:
        table_view += (
            f"\n(Columns for years {dropped_years} hidden: the question does not ask about them.)"
        )
    trace.add(
        "inspect_table",
        {"row_query": None, "hidden_years": dropped_years},
        table_view,
    )
    notes_view, retrieval = _build_notes_view(case, cfg)
    trace.add(
        "search_notes",
        {"query": case.question, "retrieval": retrieval},
        notes_view,
    )
    missing_years = detect_missing_years(case.question, case.table)
    return CaseContext(
        table_view=table_view,
        notes_view=notes_view,
        scale_hint=detect_scale_hint(case.table, case.paragraphs, case.question),
        missing_years=missing_years,
        retrieval=retrieval,
        missing_everywhere=years_missing_everywhere(missing_years, case.paragraphs),
        focus_table=focus_table,
    )


# --------------------------------------------------------------------------- #
# Nodos LLM
# --------------------------------------------------------------------------- #


class _Runner:
    """Ejecuta llamadas LLM respetando presupuesto de tiempo y telemetría."""

    def __init__(self, llm: BaseLLM, tracker: UsageTracker, cfg: AgentConfig) -> None:
        self.llm = llm
        self.tracker = tracker
        self.cfg = cfg
        self.deadline = time.monotonic() + cfg.case_time_budget_s
        self.latencies: list[float] = []

    @property
    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def has_time(self, minimum: float = _MIN_STAGE_SECONDS) -> bool:
        """¿Alcanza el tiempo para otra llamada real?

        Tras la primera llamada estima el costo de una nueva a partir de la
        latencia media observada (con 25% de margen). Así, en un backend lento
        (CPU local) el agente **degrada hacia el Analista en lugar de agotar el
        presupuesto en timeouts** que no reportan telemetría (`llm_calls == 0`
        -> `telemetry_anomaly`). En GPU (T4) las latencias son pequeñas y todos
        los nodos llegan a ejecutarse.
        """
        need = minimum
        if self.latencies:
            need = max(minimum, 1.25 * (sum(self.latencies) / len(self.latencies)))
        return self.remaining >= need

    def ask(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str,
        trace: _Trace,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        """Una llamada LLM -> JSON. Devuelve None si falla o no hay tiempo."""
        if not self.has_time():
            trace.add(f"{stage}_llm", {"skipped": "presupuesto agotado"}, "SKIPPED")
            return None
        timeout = max(5.0, min(self.cfg.call_timeout_s, self.remaining))
        started = time.monotonic()
        try:
            response = self.llm.chat(
                messages,
                temperature=self.cfg.temperature,
                max_tokens=max_tokens or self.cfg.max_tokens,
                timeout=timeout,
            )
        except Exception as exc:  # LLMError / red / parsing
            # El tiempo consumido sí cuenta para el presupuesto restante.
            self.latencies.append(time.monotonic() - started)
            trace.add(f"{stage}_llm", {"error": str(exc)[:200]}, "LLM_ERROR")
            return None
        self.latencies.append(max(response.latency_s, time.monotonic() - started))
        self.tracker.add_response(response)
        try:
            parsed = extract_json(response.text)
        except LLMError as exc:
            trace.add(
                f"{stage}_llm",
                {"latency_s": round(response.latency_s, 2)},
                f"JSON_ERROR: {exc}",
            )
            return None
        trace.add(
            f"{stage}_llm",
            {"latency_s": round(response.latency_s, 2), "tokens": response.total_tokens},
            _brief(parsed),
        )
        return parsed


def _brief(data: dict[str, Any]) -> str:
    import json

    try:
        return json.dumps(data, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(data)[:400]


def _resolve_scale(
    expression: str,
    scale: str | None,
    case: CaseInput,
    ctx: CaseContext,
    trace: _Trace,
) -> tuple[str, str | None]:
    """Escala final determinista; la del LLM solo decide cuando no hay pista.

    En la corrida de dev_set el 7B declaraba "million" sobre tablas en miles y
    "percent" en preguntas de *proportion* (13 casos, -26 pts). La pista de
    ``detect_scale_hint`` acierta 130/135 en dev_set, así que manda ella.
    """
    original = scale
    if expression and "/" not in expression and operands_are_percent_cells(
        expression, case.table
    ):
        # Suma/resta de celdas que ya están en % ("2.0% - 1.2%"): el resultado
        # va en puntos porcentuales, sin "* 100" (dev: 6/6 GT así; el 7B
        # escribía "(4.7-5.3)*100").
        stripped = strip_times_100(expression)
        if stripped != expression:
            trace.add("percent_points_guardrail", {"expression": expression}, stripped)
            expression = stripped
    if ctx.scale_hint != "percent" and RATIO_QUESTION_RE.search(case.question or ""):
        # "proportion of X over Y" / "ratio of A to B": cociente crudo, sin %.
        stripped = strip_times_100(expression)
        if stripped != expression:
            trace.add("ratio_guardrail", {"expression": expression}, stripped)
        return stripped, None
    if ctx.scale_hint == "percent":
        scale = "percent"
    elif expression and operands_are_percent_cells(expression, case.table):
        scale = "percent"
    elif ctx.scale_hint in _MAGNITUDES:
        scale = ctx.scale_hint
    elif ctx.scale_hint is None and _DIMENSIONLESS_RE.search(case.question or ""):
        scale = None
    if scale != original:
        trace.add("scale_resolution", {"llm_scale": original, "hint": ctx.scale_hint}, str(scale))
    return expression, scale


def _proposal_from(
    data: dict[str, Any],
    source: str,
    case: CaseInput,
    ctx: CaseContext,
    trace: _Trace,
) -> Proposal:
    """Normaliza un JSON de nodo en una ``Proposal`` (sin ejecutar aritmética)."""
    verdict = _coerce_verdict(data.get("verdict"))
    expression = str(data.get("expression") or "").strip()
    if expression and _env_flag("SHAPE_GUARDRAIL", True):
        aligned, rule = align_expression_with_question(expression, case.question, case.table)
        if rule:
            trace.add(rule, {"expression": expression}, aligned)
            expression = aligned
            if rule == "average_shape" and "scale" in data:
                # La escala que declaró el modelo era la de su fórmula anterior
                # (p. ej. "percent" de una variación): manda la pista del caso.
                data = {k: v for k, v in data.items() if k != "scale"}
    if "scale" in data:
        # Escala explícita del modelo: un null explícito se respeta (casos "per share")
        scale = _coerce_scale(data.get("scale"))
    else:
        scale = _coerce_scale(ctx.scale_hint)
    if ctx.scale_hint == "percent" and scale != "percent":
        # La pista "percent" sólo aparece si la pregunta pide % / margin / rate,
        # así que se impone como guardrail anti scale_mismatch.
        scale = "percent"
    if scale in _MAGNITUDES and not evidence_unit_families(
        case.table, case.paragraphs, case.question
    ):
        # Guardrail anti magnitude_10x (patrón dev_010): sin NINGUNA etiqueta
        # de unidad en la evidencia no hay respaldo para "thousand"/"million"/
        # "billion" (p. ej. precios $11.44/$9.47 declarados "thousand").
        trace.add(
            "scale_unit_guardrail",
            {"scale": scale},
            "None (sin etiqueta de unidad en la evidencia)",
        )
        scale = None
    expression, scale = _resolve_scale(expression, scale, case, ctx, trace)
    reason = str(data.get("reason") or "").strip()

    proposal = Proposal(
        source=source,
        verdict=verdict,
        expression=expression,
        scale=scale,
        reason=reason,
        raw=data,
    )
    if verdict != Verdict.SOLVED or not expression:
        proposal.verdict = Verdict.ABSTAIN
        return proposal

    grounded, missing = verify_operands_grounded_in_evidence(
        expression, case.table, case.paragraphs
    )
    wrong_years = operands_outside_asked_years(expression, case.table, case.question)
    if grounded and wrong_years:
        grounded = False
        proposal.year_errors = wrong_years
    wrong_rows: list[str] = []
    if grounded and _env_flag("ROW_GUARDRAIL", True):
        wrong_rows = operands_from_unrelated_rows(expression, case.table, case.question)
        if wrong_rows:
            grounded = False
            proposal.row_errors = wrong_rows
    proposal.grounded = grounded
    proposal.missing = missing or wrong_years or wrong_rows
    # Valor tentativo (mismas normalizaciones que _finalize) para que el
    # arbitraje pueda comparar propuestas. Antes nunca se asignaba: `solved`
    # era siempre False y el Investigador quedaba ignorado.
    candidate_expr = _percent_fix(expression, scale)
    candidate_expr, _ = enforce_temporal_order(
        candidate_expr, case.table, case.paragraphs, case.question
    )
    try:
        proposal.value = safe_calculate(normalize_expression(candidate_expr))
    except ValueError:
        proposal.value = None
    trace.add(
        "verify_operands_grounded_in_evidence",
        {"expression": expression},
        f"grounded={grounded} missing={missing} value={proposal.value}",
    )
    return proposal


def _retry_on_grounding_error(
    runner: _Runner,
    messages: list[dict[str, str]],
    proposal: Proposal,
    case: CaseInput,
    ctx: CaseContext,
    stage: str,
    trace: _Trace,
) -> dict[str, Any] | None:
    """Un reintento con feedback concreto cuando el modelo alucinó un operando."""
    if proposal.grounded or not runner.has_time():
        return None
    if proposal.year_errors:
        feedback = (
            f"[WRONG COLUMN] These operands come from a year the question does NOT ask about: "
            f"{proposal.year_errors}. Question: {case.question!r}. Use the COLUMN YEARS line: "
            "take each value from the column of the year the question names, then rebuild "
            "the expression. Return the corrected JSON object."
        )
    elif proposal.row_errors:
        feedback = (
            f"[WRONG ROW] These operands come from table rows the question does NOT ask about: "
            f"{proposal.row_errors}. Question: {case.question!r}. Find the row whose label "
            "matches what the question asks for and take the values from that row, then "
            "rebuild the expression. Return the corrected JSON object."
        )
    else:
        feedback = (
            f"[GROUNDING ERROR] These operands are NOT in the evidence: {proposal.missing}. "
            "Rebuild the expression using ONLY numbers present in the TABLE or NOTES above, "
            "or answer {\"verdict\":\"ABSTAIN\"} if the required evidence is missing."
        )
    return runner.ask(
        [*messages, {"role": "assistant", "content": _brief(proposal.raw)},
         {"role": "user", "content": feedback}],
        stage=f"{stage}_retry",
        trace=trace,
    )


def _run_investigator(
    runner: _Runner,
    case: CaseInput,
    ctx: CaseContext,
    trace: _Trace,
) -> Proposal | None:
    messages = prompts_mod.build_investigator_messages(
        case.question, ctx.table_view, ctx.notes_view, ctx.scale_hint, ctx.missing_years
    )
    data = runner.ask(messages, stage="investigator", trace=trace)

    rounds = 0
    while (
        data is not None
        and str(data.get("action", "")).lower() == "tool"
        and rounds < runner.cfg.max_tool_rounds
        and runner.has_time()
    ):
        rounds += 1
        messages = _apply_tool(data, messages, case, trace, ctx.focus_table)
        data = runner.ask(messages, stage=f"investigator_r{rounds}", trace=trace)

    if data is None:
        return None
    return _proposal_from(data, "investigator", case, ctx, trace)


def _apply_tool(
    data: dict[str, Any],
    messages: list[dict[str, str]],
    case: CaseInput,
    trace: _Trace,
    focus_table: list[list[str]] | None = None,
) -> list[dict[str, str]]:
    """Ejecuta la tool pedida por el investigador y devuelve los mensajes nuevos."""
    tool = str(data.get("tool") or "").lower()
    args = data.get("args") if isinstance(data.get("args"), dict) else {}
    if tool == "inspect_table":
        output = inspect_table(
            focus_table or case.table, row_query=str(args.get("row_query") or "")
        )
    elif tool == "search_notes":
        output = search_notes(_paragraph_dicts(case), str(args.get("query") or case.question))
    else:
        output = f"UNKNOWN_TOOL: {tool}. Usa inspect_table o search_notes."
    trace.add(tool or "unknown_tool", args, output)
    return prompts_mod.build_tool_result_messages(messages, tool or "unknown_tool", args, output)


# --------------------------------------------------------------------------- #
# Arbitraje y guardrails finales
# --------------------------------------------------------------------------- #


def _arbitrate(cands: list[Proposal]) -> tuple[Proposal | None, bool]:
    """Devuelve (propuesta elegida, hay_conflicto)."""
    solved = [c for c in cands if c.solved]
    if not solved:
        abstains = [c for c in cands if c.verdict == Verdict.ABSTAIN]
        chosen = abstains[0] if abstains else None
        return chosen, False
    if len(cands) == 1:
        return solved[0], False
    if len(solved) == len(cands) and all(
        _close(float(solved[0].value), float(s.value)) and s.scale == solved[0].scale
        for s in solved[1:]
    ):
        agreed = [s for s in solved if s.grounded]
        return (agreed[0] if agreed else solved[0]), False
    # Conflicto: alguna se abstuvo o los valores/escala no coinciden
    grounded = [c for c in solved if c.grounded]
    if not grounded and len(solved) == 1:
        return solved[0], True
    if len(grounded) == 1:
        return grounded[0], True
    return None, True  # requiere arbitraje (auditor)


def _percent_fix(expr: str, scale: str | None) -> str:
    """Si el resultado va en escala percent y la fórmula es un cociente sin *100."""
    if scale != "percent" or "/" not in expr:
        return expr
    if re.search(r"\*\s*100(?:\.0+)?\b", expr) or re.search(r"\b100(?:\.0+)?\s*\*", expr):
        return expr
    # Promedios de valores ya porcentuales ("(55 + 50)/2"): dividir por un
    # conteo no produce un cociente 0-1, así que no lleva "* 100".
    divisors = re.findall(r"/\s*(\(?[\d.]+\)?)", expr)
    if divisors and all(
        re.fullmatch(r"\(?\d{1,2}\)?", d) and 1 < int(d.strip("()")) <= 12
        for d in divisors
    ):
        return expr
    return f"({expr}) * 100"


@dataclass
class FinalAnswer:
    verdict: Verdict
    value: float | None
    scale: str | None
    derivation: str


def _finalize(
    proposal: Proposal | None,
    case: CaseInput,
    ctx: CaseContext,
    trace: _Trace,
    cfg: AgentConfig | None = None,
) -> FinalAnswer:
    cfg = cfg or AgentConfig()
    if proposal is None:
        return FinalAnswer(Verdict.ABSTAIN, None, None, "ABSTAIN: sin propuesta válida del agente.")

    if proposal.verdict != Verdict.SOLVED or not proposal.expression:
        reason = proposal.reason or "evidencia insuficiente"
        return FinalAnswer(
            Verdict.ABSTAIN, None, None, f"ABSTAIN: {reason}"
        )

    expression = _percent_fix(proposal.expression, proposal.scale)
    if cfg.enforce_temporal:
        reordered, changed = enforce_temporal_order(
            expression, case.table, case.paragraphs, case.question
        )
        if changed:
            trace.add(
                "enforce_temporal_order",
                {"expression": expression},
                f"{reordered}  # reciente - base",
            )
            expression = reordered
    grounded, missing = verify_operands_grounded_in_evidence(
        expression, case.table, case.paragraphs
    )
    trace.add(
        "verify_operands_grounded_in_evidence",
        {"expression": expression},
        f"grounded={grounded} missing={missing}",
    )
    scale = proposal.scale
    if not grounded:
        # El modelo a veces "normaliza" la escala de la tabla por su cuenta
        # (escribe 1791790000 en vez de 1791790). Si TODOS los operandos
        # comparten el mismo factor 10^k, se reescriben con los valores reales
        # de la evidencia en vez de abandonar el caso. Solo si el factor no
        # altera la interpretación: escala percent (se cancela en el cociente)
        # o con hint de escala del propio caso para re-declarar la unidad.
        rescaled = rescale_operands_to_evidence(
            expression, case.table, case.paragraphs
        )
        if rescaled is not None and (
            scale == "percent" or ctx.scale_hint is not None
        ):
            expression, factor = rescaled
            if scale != "percent":
                # La expresión original estaba en otra magnitud: la nueva está
                # en las unidades de la tabla, que es lo que dice el hint.
                scale = ctx.scale_hint
            trace.add(
                "rescale_operands_to_evidence",
                {"factor": factor, "scale": scale},
                expression,
            )
            grounded, missing = verify_operands_grounded_in_evidence(
                expression, case.table, case.paragraphs
            )
            trace.add(
                "verify_operands_grounded_in_evidence",
                {"expression": expression},
                f"grounded={grounded} missing={missing}",
            )
    if not grounded:
        return FinalAnswer(
            Verdict.ABSTAIN,
            None,
            None,
            f"ABSTAIN: operandos sin respaldo en la evidencia {missing}",
        )

    wrong_years = operands_outside_asked_years(expression, case.table, case.question)
    if wrong_years:
        # Valor tomado de una columna de un año que la pregunta no pide:
        # casi seguro -1.0; abstenerse vale 0.
        trace.add("year_column_guardrail", {"expression": expression}, f"ABSTAIN {wrong_years}")
        return FinalAnswer(
            Verdict.ABSTAIN,
            None,
            None,
            f"ABSTAIN: operandos de años no pedidos {wrong_years}",
        )

    if cfg.row_guardrail:
        wrong_rows = operands_from_unrelated_rows(expression, case.table, case.question)
        if wrong_rows:
            # Operando de una fila sin ninguna palabra en común con la pregunta:
            # error de extracción casi seguro (-1.0); abstenerse vale 0.
            trace.add("row_guardrail", {"expression": expression}, f"ABSTAIN {wrong_rows}")
            return FinalAnswer(
                Verdict.ABSTAIN,
                None,
                None,
                f"ABSTAIN: operandos de filas no relacionadas con la pregunta {wrong_rows}",
            )

    if cfg.abstain_on_missing_year and ctx.missing_years:
        # Columna amputada: la pregunta pide un año que la tabla no tiene.
        # Solo se acepta si el modelo tomó algún operando de las notas.
        if ctx.missing_everywhere or operands_only_in_table(expression, case.table):
            trace.add(
                "missing_year_guardrail",
                {
                    "missing_in_table": ctx.missing_years,
                    "missing_everywhere": ctx.missing_everywhere,
                },
                "ABSTAIN",
            )
            return FinalAnswer(
                Verdict.ABSTAIN,
                None,
                None,
                f"ABSTAIN: la evidencia no contiene el/los año(s) {ctx.missing_years}",
            )

    cleaned = normalize_expression(expression)
    try:
        value = safe_calculate(cleaned)
    except ValueError as exc:
        trace.add("safe_calculate", {"expression": cleaned}, f"ERROR: {exc}")
        return FinalAnswer(
            Verdict.ABSTAIN, None, None, f"ABSTAIN: cálculo inválido ({exc})"
        )
    trace.add("safe_calculate", {"expression": cleaned}, repr(value))

    derivation = cleaned
    if expression != proposal.expression:
        derivation = f"{cleaned}  # ajustado a la evidencia"
    return FinalAnswer(Verdict.SOLVED, float(value), scale, derivation)


# --------------------------------------------------------------------------- #
# Punto de entrada
# --------------------------------------------------------------------------- #


def solve_case(
    case_input: CaseInput,
    *,
    llm: BaseLLM | None = None,
    config: AgentConfig | None = None,
) -> CaseOutput:
    cfg = config or AgentConfig.from_env()
    client = llm or build_llm()
    tracker = UsageTracker()
    trace = _Trace(cfg.trace_output_limit)
    ctx = _build_context(case_input, cfg, trace)
    runner = _Runner(client, tracker, cfg)

    # --- Etapa 1: Analista (extracción 1-shot) ------------------------------
    analyst_messages = prompts_mod.build_analyst_messages(
        case_input.question, ctx.table_view, ctx.notes_view, ctx.scale_hint, ctx.missing_years
    )
    data = runner.ask(analyst_messages, stage="analyst", trace=trace)
    analyst: Proposal | None = None
    if data is not None:
        analyst = _proposal_from(data, "analyst", case_input, ctx, trace)
        if analyst.verdict == Verdict.SOLVED and not analyst.grounded:
            retry = _retry_on_grounding_error(
                runner, analyst_messages, analyst, case_input, ctx, "analyst", trace
            )
            if retry is not None:
                analyst = _proposal_from(retry, "analyst_retry", case_input, ctx, trace)

    # --- Etapa 2: Investigador independiente (nivel >= 2) --------------------
    investigator: Proposal | None = None
    if cfg.use_investigator and cfg.level >= 2:
        investigator = _run_investigator(runner, case_input, ctx, trace)

    candidates = [c for c in (analyst, investigator) if c is not None]

    # --- Etapa 3: Auditor (nivel >= 3) --------------------------------------
    final_cand: Proposal | None
    if not candidates:
        final_cand = None
    else:
        chosen, conflict = _arbitrate(candidates)
        fallback = chosen or candidates[0]
        needs_auditor = cfg.level >= 3 and (
            cfg.auditor_mode == "always" or conflict or chosen is None
        )
        final_cand = fallback
        if needs_auditor and runner.has_time():
            audit_data = runner.ask(
                prompts_mod.build_auditor_messages(
                    case_input.question,
                    ctx.table_view,
                    ctx.notes_view,
                    [c.as_dict() for c in candidates],
                    ctx.scale_hint,
                    ctx.missing_years,
                ),
                stage="auditor",
                trace=trace,
                max_tokens=max(cfg.max_tokens, 240),
            )
            if audit_data is not None:
                audited = _proposal_from(
                    audit_data, "auditor", case_input, ctx, trace
                )
                if (
                    audited.verdict == Verdict.SOLVED
                    and not audited.grounded
                    and fallback.verdict == Verdict.SOLVED
                    and fallback.grounded
                ):
                    # El auditor "corrigió" con un número inexistente: se
                    # conserva la propuesta respaldada en evidencia.
                    trace.add(
                        "auditor_rejected",
                        {"missing": audited.missing},
                        f"se mantiene {fallback.source}",
                    )
                else:
                    final_cand = audited

    answer = _finalize(final_cand, case_input, ctx, trace, cfg)
    return CaseOutput(
        case_id=case_input.case_id,
        verdict=answer.verdict,
        primary_value=answer.value,
        scale=answer.scale if answer.verdict == Verdict.SOLVED else None,
        derivation=answer.derivation,
        execution_trace=trace.steps,
        usage=tracker.to_usage(),
    )
