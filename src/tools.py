"""
Herramientas deterministas del agente (Fase 1 del plan de resolución).

Ninguna función de este módulo invoca un LLM: todas son puro cómputo local y
reutilizables por el pipeline agéntico y por los tests unitarios.

Catálogo (especificado en docs/GUIA_DIDACTICA.md §3):
  - inspect_table                       -> vista alineada de la matriz 2D
  - search_notes                        -> recuperación léxica de párrafos
  - safe_calculate                      -> aritmética segura vía AST (sin eval())
  - detect_scale_hint                   -> inferencia de escala dimensional
  - verify_operands_grounded_in_evidence-> guardrail anti-alucinación numérica
  - detect_missing_years                -> señal de columnas amputadas (ABSTAIN)
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Sequence

__all__ = [
    "parse_number",
    "cell_has_percent",
    "detect_header_rows",
    "inspect_table",
    "search_notes",
    "safe_calculate",
    "normalize_expression",
    "detect_scale_hint",
    "extract_operands",
    "evidence_numbers",
    "evidence_unit_families",
    "verify_operands_grounded_in_evidence",
    "rescale_operands_to_evidence",
    "detect_missing_years",
]

# --------------------------------------------------------------------------- #
# Tokenización / utilidades comunes
# --------------------------------------------------------------------------- #

YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "and", "or", "to", "at", "by",
    "was", "were", "is", "are", "be", "been", "what", "which", "how", "many",
    "much", "did", "do", "does", "from", "with", "between", "during", "per",
    "its", "it", "their", "this", "that", "there", "total", "was", "than",
    "then", "over", "under", "about", "into", "as", "we", "our", "us",
}

_CURRENCY_RE = re.compile(r"[\$€£¥]")
_PLACEHOLDER_VALUES = {"—", "-", "--", "__", "n/a", "na", "nm", "none", "."}


def parse_number(raw: Any) -> float | None:
    """Convierte una celda financiera en float.

    Maneja: ``$1,597.6`` -> 1597.6 · ``(58,658)`` -> -58658.0 · ``8 %`` -> 8.0 ·
    ``(3) %`` -> 3.0 · ``—`` / ``__`` / ``""`` -> None.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = _CURRENCY_RE.sub("", s).strip()
    if s.lower() in _PLACEHOLDER_VALUES:
        return None
    s = s.rstrip("%").strip()
    if s.lower() in _PLACEHOLDER_VALUES:
        return None
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    # Separadores de miles: coma entre dígitos (1,452.4 -> 1452.4)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"\s+", "", s)
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return None
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def cell_has_percent(raw: Any) -> bool:
    return "%" in str(raw)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'./-]*", text or "")]


# --------------------------------------------------------------------------- #
# 3.1 inspect_table
# --------------------------------------------------------------------------- #


def detect_header_rows(table: Sequence[Sequence[str]]) -> int:
    """Detecta si la tabla tiene 1 o 2 filas de encabezado.

    Regla: si ``table[1]`` contiene >= 2 valores numéricos (excluyendo años 19xx/20xx)
    entonces esa fila ya es datos -> 1 fila de encabezado; en otro caso son 2.
    """
    if len(table) < 2:
        return 0
    numeric = 0
    for cell in table[1]:
        text = str(cell).strip()
        if YEAR_RE.fullmatch(text):
            continue
        if parse_number(text) is not None:
            numeric += 1
    return 1 if numeric >= 2 else (2 if len(table) >= 2 else 1)


def _column_names(header_rows: Sequence[Sequence[str]], n_cols: int) -> list[str]:
    names: list[str] = []
    for col in range(n_cols):
        parts: list[str] = []
        for row in header_rows:
            if col < len(row):
                text = str(row[col]).strip()
                if text:
                    parts.append(text)
        names.append(" ".join(parts) if parts else f"Columna_{col + 1}")
    return names


def _row_label(row: Sequence[str]) -> str:
    for cell in row:
        text = str(cell).strip()
        if text:
            return text
    return ""


def inspect_table(
    table: Sequence[Sequence[str]],
    row_query: str | None = None,
    max_rows: int = 45,
) -> str:
    """Devuelve la tabla como Markdown + mapa de columnas + alineación fila->valor."""
    if not table:
        return "EMPTY_TABLE"

    header_count = detect_header_rows(table)
    header_rows = [list(r) for r in table[:header_count]]
    body_rows = [list(r) for r in table[header_count:]]
    n_cols = max((len(r) for r in table), default=0)

    used_filter = False
    tokens = [
        t for t in _tokenize(row_query or "")
        if t not in STOPWORDS and len(t) > 1
    ]
    if tokens:
        filtered = [
            r for r in body_rows
            if any(tok in " ".join(str(c).lower() for c in r) for tok in tokens)
        ]
        if filtered:
            body_rows, used_filter = filtered, True

    shown = body_rows[:max_rows]
    col_names = _column_names(header_rows, n_cols)

    lines: list[str] = ["TABLE:"]
    for row in header_rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    lines.append("|" + "---|" * max(n_cols, 1))
    for row in shown:
        padded = [str(c) for c in row] + [""] * (n_cols - len(row))
        lines.append("| " + " | ".join(padded) + " |")
    if len(body_rows) > len(shown):
        lines.append(f"... ({len(body_rows) - len(shown)} filas adicionales omitidas)")

    lines.append("")
    label_name = "Fila (etiqueta)" if col_names[0].startswith("Columna_") else col_names[0]
    map_parts = [f"C1='{label_name}' [etiqueta de fila]"]
    map_parts += [f"C{i}='{name}'" for i, name in enumerate(col_names[1:], start=2)]
    lines.append("COLUMN MAP: " + " | ".join(map_parts))
    lines.append("ROW -> COLUMN ALIGNMENT:")
    for row in shown:
        label = _row_label(row)[:80]
        pairs = []
        for col in range(1, n_cols):
            value = str(row[col]).strip() if col < len(row) else ""
            if value:
                pairs.append(f"{col_names[col]}: {value}")
        lines.append(f"- {label} -> " + (" | ".join(pairs) if pairs else "(sin valores)"))
    if used_filter:
        lines.append(f"(filtro row_query aplicado con: {row_query!r})")
    elif row_query:
        lines.append(f"(filtro row_query sin coincidencias: tabla completa mostrada)")

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 3.2 search_notes
# --------------------------------------------------------------------------- #


def search_notes(
    paragraphs: Sequence[Any],
    query: str,
    top_k: int = 5,
) -> str:
    """Recupera los top_k párrafos más relevantes y los reordena por índice."""
    if not paragraphs:
        return "NO_PARAGRAPHS_AVAILABLE"

    tokens = [t for t in _tokenize(query) if t not in STOPWORDS and len(t) > 1]
    scored: list[tuple[float, Any]] = []
    for p in paragraphs:
        text = _paragraph_text(p)
        low = text.lower()
        score = 0.0
        for qt in tokens:
            if qt in low.split() or f" {qt}" in f" {low}":
                if YEAR_RE.fullmatch(qt):
                    score += 2.5
                elif len(qt) >= 6:
                    score += 1.5
                else:
                    score += 1.0
            elif qt in low:
                score += 0.5
        scored.append((score, p))

    if not tokens or max(s for s, _ in scored) <= 0:
        selected = [p for _, p in scored]
    else:
        selected = [p for s, p in sorted(scored, key=lambda t: -t[0])[:top_k]]
    selected.sort(key=lambda p: _paragraph_index(p))

    return "\n".join(f"[Paragraph {_paragraph_index(p)}] {_paragraph_text(p)}" for p in selected)


def _paragraph_text(p: Any) -> str:
    return p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")


def _paragraph_index(p: Any) -> int:
    return p.get("index", 0) if isinstance(p, dict) else getattr(p, "index", 0)


# --------------------------------------------------------------------------- #
# 3.3 safe_calculate (AST determinista)
# --------------------------------------------------------------------------- #

_ALLOWED_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}


def normalize_expression(expression: str) -> str:
    """Limpia la expresión: ``[]``->``()``, quita símbolos y comas de miles."""
    s = (expression or "").strip()
    s = s.replace("[", "(").replace("]", ")")
    s = s.replace("\u2212", "-").replace("\u2013", "-")
    s = _CURRENCY_RE.sub("", s)
    s = s.replace("%", "")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"\s+", "", s)
    return s


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"constante no numérica no permitida: {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if abs(right) < 1e-12:
                raise ValueError("división por cero")
            return left / right
        if isinstance(node.op, ast.Pow):
            return float(left**right)
        raise ValueError(f"operador no permitido: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("solo se permiten abs(), round(), min() y max()")
        if node.keywords:
            raise ValueError("argumentos con nombre no permitidos")
        args = [_eval_node(a) for a in node.args]
        fn = _ALLOWED_FUNCS[node.func.id]
        if fn is round and len(args) == 1:
            args = [args[0], 6]
        if fn is round and len(args) == 2:
            args = [args[0], int(args[1])]
        result = fn(*args)
        return float(result)
    raise ValueError(f"operación no permitida: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """Evalúa una expresión aritmética de forma segura y determinista (AST)."""
    cleaned = normalize_expression(expression)
    if not cleaned:
        raise ValueError("expresión vacía")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"expresión inválida: {exc.msg}") from exc
    result = _eval_node(tree)
    if not math.isfinite(result):
        raise ValueError("el resultado no es finito (NaN/Inf)")
    return round(float(result), 6)


# --------------------------------------------------------------------------- #
# 3.4 detect_scale_hint
# --------------------------------------------------------------------------- #

_UNIT_PATTERNS: list[tuple[str, str]] = [
    # En minúsculas: _families() normaliza el texto a minúsculas antes de buscar
    # (los patrones con mayúsculas, p. ej. antes "$M", nunca matcheaban).
    ("billion", r"\bbillion|\bbn\b|\$b\b|£b\b|€b\b"),
    ("million", r"\bmillion|\bmm\b|\$m\b|£m\b|€m\b"),
    ("thousand", r"\bthousand|\bin thousands\b|['’]000|\(000s\)|000['’]?s"),
]

_PERCENT_QUESTION_RE = re.compile(
    r"\bpercent(?:age)?\b|%|\bmargin\b|\bgrowth rate\b|\brate of\b|\bpercent change\b",
    re.IGNORECASE,
)
_PERCENT_POINT_RE = re.compile(r"percentage point|basis point", re.IGNORECASE)
_DIMENSIONLESS_RE = re.compile(
    r"\bper share\b|\bshare price\b|\bexercise price\b|\bproportion of\b|\bratio of\b",
    re.IGNORECASE,
)


def _families(text: str) -> set[str]:
    """Familias de unidad presentes en el texto (puede haber más de una)."""
    low = (text or "").lower()
    return {
        name
        for name, pattern in _UNIT_PATTERNS
        if re.search(pattern, low, re.IGNORECASE)
    }


def detect_scale_hint(
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
    question: str,
) -> str | None:
    """Infiere la escala esperada siguiendo el orden de prioridad de la guía.

    Es una **pista advisory** para el LLM: cuando la evidencia es ambigua
    (la cabecera menciona más de una unidad) devuelve ``None`` en lugar de
    arriesgar un ``SCALE_MISMATCH``, porque la unidad de la fila concreta que
    use el agente es la autoritativa.
    """
    q = question or ""

    if not _PERCENT_POINT_RE.search(q) and _PERCENT_QUESTION_RE.search(q):
        return "percent"
    if _DIMENSIONLESS_RE.search(q):
        return None

    header_text = " ".join(" ".join(str(c) for c in row) for row in table[:3])
    header_families = _families(header_text)
    if len(header_families) == 1:
        return header_families.pop()

    notes_text = " ".join(_paragraph_text(p) for p in paragraphs)
    notes_families = _families(notes_text)
    if len(notes_families) == 1:
        return notes_families.pop()

    if len(header_families) > 1 or len(notes_families) > 1:
        return None  # unidades encontradas en conflicto -> sin pista fiable

    question_families = _families(q + " " + header_text)
    if len(question_families) == 1:
        return question_families.pop()
    return None


def evidence_unit_families(
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
    question: str = "",
) -> set[str]:
    """Familias de unidad (billion/million/thousand) presentes en **toda** la
    evidencia + la pregunta.

    Guardrail determinista de escala: si un nodo declara una escala magnética
    pero **no existe ninguna etiqueta de unidad** en el caso, la escala no
    tiene respaldo y debe forzarse a ``None``. Patrón de ``dev_010``: precios
    ``$11.44``/``$9.47`` sin etiqueta que el modelo declaró ``"thousand"``
    (GT: ``None``).

    Seguro sobre ``dev_set``: los 61 casos GT con escala magnética tienen al
    menos una etiqueta detectable (``$M``, ``£m``, ``(in 000's)``, ...), así
    que el guardrail nunca los toca.
    """
    text = " ".join(" ".join(str(c) for c in row) for row in table)
    text += " " + " ".join(_paragraph_text(p) for p in paragraphs)
    text += " " + (question or "")
    return _families(text)


# --------------------------------------------------------------------------- #
# 3.5 verify_operands_grounded_in_evidence
# --------------------------------------------------------------------------- #

_STRUCTURAL_CONSTANTS = {
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    24.0, 30.0, 31.0, 40.0, 50.0, 60.0, 100.0, 180.0, 360.0, 365.0, 366.0,
    1000.0, 10000.0, 100000.0, 1000000.0,
}


def _is_structural(value: float) -> bool:
    if value in _STRUCTURAL_CONSTANTS:
        return True
    # Años (1900-2100) usados como denominadores tipo (2019 - 2017 + 1)
    return float(value).is_integer() and 1900 <= value <= 2100


def extract_operands(expression: str) -> list[float]:
    """Operandos numéricos de una expresión, **sin signo**.

    El guion de la resta (`a - b`) no forma parte del operando: si se capturara,
    el reporte de `missing` mostraría números negativos espurios como
    `-1562474000`. El grounding compara valores absolutos de todos modos.
    """
    cleaned = normalize_expression(expression)
    values: list[float] = []
    for token in re.findall(r"\d+(?:\.\d+)?", cleaned):
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def evidence_numbers(
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
) -> list[float]:
    values: list[float] = []
    for row in table:
        for cell in row:
            parsed = parse_number(cell)
            if parsed is not None:
                values.append(abs(parsed))
    for p in paragraphs:
        for token in NUM_RE.findall(_paragraph_text(p)):
            try:
                values.append(abs(float(token.replace(",", ""))))
            except ValueError:
                continue
    return values


def verify_operands_grounded_in_evidence(
    expression: str,
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
    tol: float = 1e-4,
) -> tuple[bool, list[str]]:
    """Verifica que cada operando numérico exista en la evidencia del caso."""
    evidence = evidence_numbers(table, paragraphs)
    missing: list[str] = []
    for value in extract_operands(expression):
        if _is_structural(abs(value)):
            continue
        target = abs(value)
        if not any(abs(e - target) <= max(tol, 1e-9 * target) for e in evidence):
            missing.append(_trim_number(value))
    return (not missing, missing)


def rescale_operands_to_evidence(
    expression: str,
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
    max_power: int = 6,
) -> tuple[str, float] | None:
    """Si **todos** los operandos fallan el grounding pero coinciden con la
    evidencia tras un factor ``10^k`` común, devuelve ``(expresión_reescrita,
    factor)``.

    Cubre el caso frecuente en el que el modelo \"normaliza\" la escala de la
    tabla por su cuenta (p. ej. escribe ``1791790000`` en vez de ``1791790``
    porque la cabecera dice *in thousands*). En un *percentage change* ese
    factor se cancela en el cociente, así que rechazarlo costaba un punto de
    más (``ABSTAIN_CAUTIOUS``).

    Reglas de seguridad:

    * solo se reescriben operandos **no estructurales** (``100``, años, ...
    se conservan tal cual);
    * el factor debe ser el **mismo para todos** los operandos;
    * si el grounding ya pasa, o no hay factor común, devuelve ``None`` y el
      llamador mantiene el ``ABSTAIN`` original.

    El llamador debe volver a verificar el grounding después de usarla.
    """
    cleaned = normalize_expression(expression)
    evidence = evidence_numbers(table, paragraphs)
    if not cleaned or not evidence:
        return None

    operands: list[tuple[re.Match[str], float]] = []
    for match in re.finditer(r"\d+(?:\.\d+)?", cleaned):
        try:
            value = float(match.group(0))
        except ValueError:
            continue
        if _is_structural(abs(value)):
            continue
        operands.append((match, value))
    if not operands:
        return None

    values = [v for _, v in operands]

    def grounded_at(factor: float) -> bool:
        for value in values:
            target = abs(value) / factor
            if not any(
                abs(e - target) <= max(1e-4, 1e-9 * target) for e in evidence
            ):
                return False
        return True

    if grounded_at(1.0):
        return None  # ya grounded: no hay nada que corregir
    for power in range(1, max_power + 1):
        for factor in (10.0**power, 10.0 ** (-power)):
            if grounded_at(factor):
                return _rewrite_with_factor(cleaned, operands, factor), factor
    return None


def _rewrite_with_factor(
    cleaned: str,
    operands: Sequence[tuple[re.Match[str], float]],
    factor: float,
) -> str:
    parts: list[str] = []
    last = 0
    for match, value in operands:
        parts.append(cleaned[last:match.start()])
        parts.append(_format_rescaled(value / factor))
        last = match.end()
    parts.append(cleaned[last:])
    return "".join(parts)


def _format_rescaled(value: float) -> str:
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _trim_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


# --------------------------------------------------------------------------- #
# Señal auxiliar: columnas amputadas (años citados sin respaldo tabular)
# --------------------------------------------------------------------------- #


def detect_missing_years(
    question: str,
    table: Sequence[Sequence[str]],
) -> list[str]:
    """Años citados en la pregunta que **no aparecen en ninguna celda de la tabla**.

    Se usa como *señal* (nunca como veto) para detectar columnas amputadas, el
    patrón dominante de los casos ``ABSTAIN``. La decisión final la toma el
    guardrail de grounding + el auditor, porque hay casos resolubles donde el año
    se infiere de un encabezado relativo (ej. "Balance at Beginning of Period (1/1/19)").
    """
    asked = set(YEAR_RE.findall(question or ""))
    if not asked:
        return []
    haystack = " ".join(str(c) for row in table for c in row).lower()
    return [y for y in sorted(asked) if not re.search(rf"\b{y}\b", haystack)]
