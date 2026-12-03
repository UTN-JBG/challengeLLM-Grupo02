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
import collections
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
    "years_missing_everywhere",
    "operands_only_in_table",
    "column_years",
    "describe_column_years",
    "enforce_temporal_order",
    "operands_outside_asked_years",
    "operands_are_percent_cells",
    "strip_times_100",
    "infer_table_unit_from_narrative",
    "RATIO_QUESTION_RE",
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
    years_line = describe_column_years(table)
    if years_line:
        lines.append(years_line)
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
    ("thousand", r"\bthousand|\bin thousands\b|['’‘`]000|\(000s\)|000['’]?s"),
]

# Declaraciones explícitas de unidad en notas: "(in thousands)", "in millions,
# except per share data", "as follows (in thousands):". Pesan más que menciones
# narrativas sueltas ("$41.9 million has been recorded").
_EXPLICIT_UNIT_RE = re.compile(
    r"\(\s*(?:[a-z$€£ ,]*\s)?in\s+(thousands|millions|billions)\b[^)]*\)"
    r"|\bin\s+(thousands|millions|billions)\s*(?:,|\)|:|of\b|except\b)"
    r"|\b(?:amounts|figures|dollars)\s+(?:are\s+)?(?:presented\s+|expressed\s+|stated\s+)?in\s+(thousands|millions|billions)\b",
    re.IGNORECASE,
)
_UNIT_WORD = {"thousands": "thousand", "millions": "million", "billions": "billion"}
_NARRATIVE_AMOUNT_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand)\b", re.IGNORECASE
)

_PERCENT_QUESTION_RE = re.compile(
    r"\bpercent(?:age)?\b|%|\bmargin\b|\bgrowth rate\b|\brate of\b|\bpercent change\b",
    re.IGNORECASE,
)
_PERCENT_POINT_RE = re.compile(r"percentage point|basis point", re.IGNORECASE)
_DIMENSIONLESS_RE = re.compile(
    r"\bper\s+(?:basic\s+|diluted\s+|common\s+|ordinary\s+)*share\b|\bshare price\b"
    r"|\bexercise price\b|\bprice\b|\bproportion\b|\bratio\b",
    re.IGNORECASE,
)
# Cocientes adimensionales: "proportion of X over Y", "ratio of A to B". En
# dev_set el GT es el cociente crudo (0.8731) con scale None, no un %.
RATIO_QUESTION_RE = re.compile(r"\bproportion\b|\bratio\b", re.IGNORECASE)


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
    if not header_families:
        explicit = {
            _UNIT_WORD[next(g for g in m.groups() if g).lower()]
            for m in _EXPLICIT_UNIT_RE.finditer(notes_text)
        }
        if len(explicit) == 1:
            return explicit.pop()
        inferred = infer_table_unit_from_narrative(table, paragraphs)
        if inferred is not None:
            return inferred

    notes_families = _families(notes_text)
    if len(notes_families) == 1:
        return notes_families.pop()

    if len(header_families) > 1 or len(notes_families) > 1:
        return None  # unidades encontradas en conflicto -> sin pista fiable

    question_families = _families(q + " " + header_text)
    if len(question_families) == 1:
        return question_families.pop()
    return None


def infer_table_unit_from_narrative(
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
) -> str | None:
    """Unidad de una tabla sin etiqueta, cruzándola con montos narrativos.

    Si la tabla dice ``24,193`` y una nota dice ``$24.2 million``, la tabla está
    en miles (``dev_066``). Vota cada coincidencia ``celda / 10^k ≈ monto``.
    """
    amounts: list[tuple[float, str]] = []
    for p in paragraphs:
        for m in _NARRATIVE_AMOUNT_RE.finditer(_paragraph_text(p)):
            try:
                amounts.append((float(m.group(1).replace(",", "")), m.group(2).lower()))
            except ValueError:
                continue
    if not amounts:
        return None
    unit_exp = {"thousand": 3, "million": 6, "billion": 9}
    names = {0: None, 3: "thousand", 6: "million", 9: "billion"}
    votes: collections.Counter[str] = collections.Counter()
    for row in table:
        for cell in row[1:]:
            text = str(cell)
            if "%" in text or YEAR_RE.fullmatch(text.strip()):
                continue
            v = parse_number(text)
            if v is None or abs(v) < 100:
                continue
            for amount, unit in amounts:
                if amount <= 0:
                    continue
                for table_exp in (0, 3, 6):
                    shift = unit_exp[unit] - table_exp
                    if shift <= 0:
                        continue
                    scaled = abs(v) / (10 ** shift)
                    decimals = len(str(amount).split(".")[1]) if "." in str(amount) else 0
                    if abs(scaled - amount) <= 0.5 * 10 ** (-decimals) + 1e-9 and scaled >= 1:
                        votes[names[table_exp] or "none"] += 1
    if not votes:
        return None
    (best, n), *rest = votes.most_common()
    if n < 2 or (rest and rest[0][1] == n) or best == "none":
        return None
    return best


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


def years_missing_everywhere(
    missing_in_table: Sequence[str],
    paragraphs: Sequence[Any],
) -> list[str]:
    """De los años ausentes en la tabla, los que tampoco aparecen en las notas.

    Señal dura de evidencia amputada: en ``dev_set`` 6/15 casos ``ABSTAIN`` la
    disparan y **ningún** caso ``SOLVED`` lo hace.
    """
    text = " ".join(_paragraph_text(p) for p in paragraphs)
    return [y for y in missing_in_table if not re.search(rf"\b{y}\b", text)]


def table_numbers(table: Sequence[Sequence[str]]) -> list[float]:
    values: list[float] = []
    for row in table:
        for cell in row:
            parsed = parse_number(cell)
            if parsed is not None:
                values.append(abs(parsed))
    return values


def operands_only_in_table(
    expression: str,
    table: Sequence[Sequence[str]],
    tol: float = 1e-4,
) -> bool:
    """True si todos los operandos no estructurales están en celdas de la tabla."""
    cells = table_numbers(table)
    for value in extract_operands(expression):
        if _is_structural(abs(value)):
            continue
        if not any(abs(c - abs(value)) <= tol for c in cells):
            return False
    return True


# --------------------------------------------------------------------------- #
# Guardrail determinista de orden temporal (anti sign_error)
# --------------------------------------------------------------------------- #

_YEAR_CAPTURE_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_SUB_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)(?![\d.])")
_TEXT_YEAR_AFTER_RE = re.compile(
    r"^[^.;\d]{0,40}?\b(?:in|for|during|of|as of|at|on|end of)\s+(?:the\s+)?"
    r"(?:fiscal\s+)?(?:year\s+)?(?:[A-Za-z]+\s+\d{1,2},\s+)?((?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def column_years(table: Sequence[Sequence[str]], max_header_rows: int = 4) -> dict[int, int]:
    """Columna -> año, leyendo la zona de encabezado de cada columna.

    Para cada columna recorre las primeras filas hasta encontrar un valor
    numérico que no sea un año; los años vistos antes son su encabezado. Solo se
    asigna el año si es **único** para esa columna.
    """
    n_cols = max((len(r) for r in table), default=0)
    years: dict[int, int] = {}
    for col in range(1, n_cols):
        seen: set[str] = set()
        for row in table[:max_header_rows]:
            if col >= len(row):
                continue
            text = str(row[col]).strip()
            if not text:
                continue
            found = _YEAR_CAPTURE_RE.findall(text)
            if not found and parse_number(text) is not None:
                break  # comienzan los datos
            seen.update(found)
        if len(seen) == 1:
            years[col] = int(seen.pop())
    return years


def _row_year(row: Sequence[str]) -> int | None:
    label = _row_label(row)
    found = set(_YEAR_CAPTURE_RE.findall(label))
    return int(found.pop()) if len(found) == 1 else None


def _table_positions(value: float, table: Sequence[Sequence[str]]) -> list[tuple[int, int]]:
    hits = []
    for i, row in enumerate(table):
        for j, cell in enumerate(row):
            if j == 0:
                continue
            parsed = parse_number(cell)
            if parsed is not None and abs(abs(parsed) - abs(value)) <= 1e-6:
                hits.append((i, j))
    return hits


def _text_years(value: float, paragraphs: Sequence[Any]) -> set[int]:
    """Años que acompañan a ``value`` en las notas (``$5.2 million in 2018``)."""
    years: set[int] = set()
    for p in paragraphs:
        text = _paragraph_text(p)
        for match in NUM_RE.finditer(text):
            try:
                num = abs(float(match.group(0).replace(",", "")))
            except ValueError:
                continue
            if abs(num - abs(value)) > 1e-6:
                continue
            after = _TEXT_YEAR_AFTER_RE.match(text[match.end():])
            if after:
                years.add(int(after.group(1)))
    return years


_FY_SHORT_RE = re.compile(r"\bFY\s?'?(\d{2})\b", re.IGNORECASE)
# "$4.3 million in total (2018 $19.6 million)": año comparativo ANTES del número.
_TEXT_YEAR_BEFORE_RE = re.compile(r"\(\s*((?:19|20)\d{2})\s*:?\s*[\$€£]?\s*$")


def _order_column_years(
    table: Sequence[Sequence[str]], max_header_rows: int = 4
) -> dict[int, int]:
    """``column_years`` ampliado, solo para decidir el orden de una resta.

    Suma dos formatos de encabezado que ``column_years`` no reconoce:
      * ``FY19`` / ``FY'18`` (años de dos dígitos).
      * Encabezados combinados: ``Fiscal Year 2018 | (vacío)`` sobre
        ``Net Sales | % of Total``; la columna vacía hereda el año de la de la
        izquierda.
    """
    years = dict(column_years(table, max_header_rows))
    n_cols = max((len(r) for r in table), default=0)
    for col in range(1, n_cols):
        if col in years:
            continue
        seen: set[str] = set()
        for row in table[:max_header_rows]:
            if col >= len(row):
                continue
            text = str(row[col]).strip()
            if not text:
                continue
            found = _FY_SHORT_RE.findall(text)
            if not found and parse_number(text) is not None:
                break
            seen.update(found)
        if len(seen) == 1:
            years[col] = 2000 + int(seen.pop())
    if table:
        top = table[0]
        for col in range(2, n_cols):
            if col in years or (col - 1) not in years:
                continue
            left = str(top[col - 1]).strip() if col - 1 < len(top) else ""
            here = str(top[col]).strip() if col < len(top) else ""
            if not here and _YEAR_CAPTURE_RE.search(left):
                years[col] = years[col - 1]
    return years


_QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_QUARTER_RE = re.compile(r"\b(first|second|third|fourth)\b|\bQ([1-4])\b", re.IGNORECASE)
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_MONTH_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b", re.IGNORECASE
)
_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})\b")


def _column_period_keys(
    table: Sequence[Sequence[str]], max_header_rows: int = 4
) -> dict[int, tuple[int | None, int]]:
    """Columna -> (año, sub-período) para columnas de trimestres o fechas.

    ``First Quarter | Second Quarter`` -> sub 1, 2; ``April 27, 2019 |
    January 26, 2019`` -> sub 4, 1 (mes). También ``2021-2022 | 2023-2024``
    (año inicial del rango). Solo para ordenar dos columnas de la misma fila.
    """
    years = _order_column_years(table, max_header_rows)
    n_cols = max((len(r) for r in table), default=0)
    keys: dict[int, tuple[int | None, int]] = {}
    for col in range(1, n_cols):
        texts: list[str] = []
        for row in table[:max_header_rows]:
            if col >= len(row):
                continue
            text = str(row[col]).strip()
            if not text:
                continue
            if parse_number(text) is not None and not _YEAR_CAPTURE_RE.fullmatch(text):
                break
            texts.append(text)
        header = " ".join(texts)
        year = years.get(col)
        subs = {
            _QUARTER_WORDS[m.group(1).lower()] if m.group(1) else int(m.group(2))
            for m in _QUARTER_RE.finditer(header)
        }
        if not subs and year is not None:
            # Meses solo con año explícito: sin año, "March 31" puede ser
            # posterior a "December 31" en un ejercicio fiscal.
            subs = {_MONTHS[m.group(1).lower()[:3]] for m in _MONTH_RE.finditer(header)}
        rng = _YEAR_RANGE_RE.findall(header)
        if year is None and len(rng) == 1:
            year = int(rng[0][0])
            subs = subs or {0}
        if len(subs) == 1:
            keys[col] = (year, subs.pop())
    return keys


def _section_year(table: Sequence[Sequence[str]], i: int) -> int | None:
    """Año de la fila ``i``: su etiqueta o la fila-sección más cercana arriba.

    Tablas apiladas por fecha (``December 31, 2019`` con celdas vacías, luego
    las filas de ese año, luego ``December 31, 2018`` ...).
    """
    own = _row_year(table[i])
    if own is not None:
        return own
    for k in range(i - 1, -1, -1):
        row = table[k]
        if any(str(c).strip() for c in row[1:]):
            continue  # fila de datos o encabezado con valores
        found = set(_YEAR_CAPTURE_RE.findall(_row_label(row)))
        if len(found) == 1:
            return int(found.pop())
    return None


def _text_years_before(value: float, paragraphs: Sequence[Any]) -> set[int]:
    """Años que preceden a ``value`` entre paréntesis: ``(2018 $19.6 million)``."""
    years: set[int] = set()
    for p in paragraphs:
        text = _paragraph_text(p)
        for match in NUM_RE.finditer(text):
            try:
                num = abs(float(match.group(0).replace(",", "")))
            except ValueError:
                continue
            if abs(num - abs(value)) > 1e-6:
                continue
            before = _TEXT_YEAR_BEFORE_RE.search(text[max(0, match.start() - 12):match.start()])
            if before:
                years.add(int(before.group(1)))
    return years


def _operand_order(
    a: float,
    b: float,
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
    question: str = "",
) -> str | None:
    """'ok' si a es más reciente que b, 'swap' si es más antiguo, None si no se sabe."""
    col_years = _order_column_years(table)
    period_keys = _column_period_keys(table)
    verdicts: set[str] = set()
    pos_a = _table_positions(a, table)
    pos_b = _table_positions(b, table)
    for ia, ja in pos_a:
        for ib, jb in pos_b:
            if ia == ib and ja in col_years and jb in col_years and col_years[ja] != col_years[jb]:
                ya, yb = col_years[ja], col_years[jb]
            elif ia == ib and ja in period_keys and jb in period_keys:
                (yra, sa), (yrb, sb) = period_keys[ja], period_keys[jb]
                if yra != yrb and (yra is None or yrb is None):
                    continue
                # Mismo año (o sin año): ordena por trimestre/mes.
                ya, yb = (yra or 0, sa), (yrb or 0, sb)
            elif ja == jb and ia != ib:
                ya, yb = _section_year(table, ia), _section_year(table, ib)
                if ya is None or yb is None:
                    continue
            else:
                continue
            if ya == yb:
                continue
            na, nb = parse_number(table[ia][ja]), parse_number(table[ib][jb])
            if (na is not None and na < 0) or (nb is not None and nb < 0):
                # Celdas negativas "(618)": el modelo resta valores absolutos y
                # el orden correcto depende del signo -> no se toca. Solo cuenta
                # el par que decide (antes bastaba con que el número apareciera
                # negativo en cualquier otra fila).
                return None
            verdicts.add("ok" if ya > yb else "swap")
    if not pos_a and not pos_b and paragraphs:
        ya_set = _text_years(a, paragraphs) | _text_years_before(a, paragraphs)
        yb_set = _text_years(b, paragraphs) | _text_years_before(b, paragraphs)
        asked = {int(y) for y in YEAR_RE.findall(question or "")}
        if len(asked) == 2:
            # "$4.3 million (2018 $19.6 million)": solo un operando lleva año;
            # si es uno de los dos años pedidos, el otro es el restante.
            if len(ya_set) == 1 and not yb_set and ya_set <= asked:
                yb_set = asked - ya_set
            elif len(yb_set) == 1 and not ya_set and yb_set <= asked:
                ya_set = asked - yb_set
        if len(ya_set) == 1 and len(yb_set) == 1:
            ya, yb = next(iter(ya_set)), next(iter(yb_set))
            if ya != yb:
                verdicts.add("ok" if ya > yb else "swap")
    return verdicts.pop() if len(verdicts) == 1 else None


_TEMPORAL_Q_RE = re.compile(
    r"\bchange\b|\bdifference\b|\bincrease\b|\bdecrease\b|\bgrowth\b|\bgrew\b|"
    r"\bdecline\b|\bvariance\b|\bvariation\b|\bmovement\b|"
    r"\bincreased\b|\bdecreased\b|\brise\b|\brose\b|\bfell\b|\bfall\b|\bdrop(?:ped)?\b|"
    r"\bcompared (?:to|with)\b|\bfrom\s+(?:FY\s?)?(?:19|20)?\d{2}\s+to\b",
    re.IGNORECASE,
)


def enforce_temporal_order(
    expression: str,
    table: Sequence[Sequence[str]],
    paragraphs: Sequence[Any],
    question: str,
) -> tuple[str, bool]:
    """Fuerza ``valor_reciente - valor_base`` en variaciones temporales.

    Solo actúa cuando la expresión contiene **exactamente una** resta entre dos
    literales, la pregunta habla de cambio/diferencia/variación, y los dos
    operandos se ubican sin ambigüedad en la misma fila (columnas con año) o en
    la misma columna (filas con año), o en las notas junto a un año. En ese caso
    intercambia ambos literales en **toda** la expresión, de modo que
    ``((A-B)/B)*100`` pasa a ``((B-A)/A)*100``.

    En ``dev_set`` 33/34 restas temporales de una misma fila siguen
    ``reciente - antiguo`` (la restante es una pregunta de *cash used*).
    """
    if not _TEMPORAL_Q_RE.search(question or ""):
        return expression, False
    cleaned = normalize_expression(expression)
    subs = _SUB_RE.findall(cleaned)
    if len(subs) != 1:
        return expression, False
    a_txt, b_txt = subs[0]
    if a_txt == b_txt:
        return expression, False
    if _operand_order(float(a_txt), float(b_txt), table, paragraphs, question) != "swap":
        return expression, False
    token_re = re.compile(r"(?<![\d.])(" + re.escape(a_txt) + "|" + re.escape(b_txt) + r")(?![\d.])")
    swapped = token_re.sub(lambda m: b_txt if m.group(1) == a_txt else a_txt, cleaned)
    return swapped, True


def operands_outside_asked_years(
    expression: str,
    table: Sequence[Sequence[str]],
    question: str,
) -> list[str]:
    """Operandos tomados **solo** de columnas de años que la pregunta no pide.

    Patrón ``dev_004``: pregunta 2017→2018 y el modelo usa la columna 2019. Los
    años permitidos son el rango [min, max] de los años citados, así que
    "average from 2017-2019" admite 2018. Si el operando aparece también en
    una columna permitida o fuera de columnas con año, no se reporta.
    """
    asked = [int(y) for y in YEAR_RE.findall(question or "")]
    if not asked:
        return []
    allowed = set(range(min(asked), max(asked) + 1))
    col_years = column_years(table)
    if not col_years or not allowed & set(col_years.values()):
        return []
    bad: list[str] = []
    for value in extract_operands(expression):
        if _is_structural(abs(value)):
            continue
        positions = _table_positions(value, table)
        if not positions:
            continue
        if all(j in col_years and col_years[j] not in allowed for _, j in positions):
            years = sorted({col_years[j] for _, j in positions})
            bad.append(f"{_trim_number(value)} (column {years[0]})")
    return bad


def focus_table_on_asked_years(
    table: Sequence[Sequence[str]],
    question: str,
) -> tuple[list[list[str]], list[int]]:
    """Tabla sin las columnas de años fuera del rango que pide la pregunta.

    Patrón dominante de ``abstain_cautious`` con el 7B: la pregunta pide
    "2017 to 2018", la tabla trae 2019 | 2018 | 2017 y el modelo toma las dos
    primeras columnas. El guardrail de años lo frena (0 en vez de -1), pero el
    caso queda sin resolver. Mostrando solo las columnas pedidas el modelo no
    puede elegir mal.

    Solo actúa con **dos o más años** en la pregunta (con uno solo, "change in
    2019" necesita también el año anterior) y conserva el rango [min, max]
    ("average 2017-2019" mantiene 2018). Las columnas sin año se conservan. Es
    solo una vista para el LLM: el grounding sigue verificándose contra la
    tabla completa. Devuelve (tabla, años descartados).
    """
    asked = sorted({int(y) for y in YEAR_RE.findall(question or "")})
    if len(asked) < 2 or not table:
        return [list(r) for r in table], []
    col_years = column_years(table)
    allowed = set(range(asked[0], asked[-1] + 1))
    if not col_years or not allowed & set(col_years.values()):
        return [list(r) for r in table], []
    drop = {j for j, y in col_years.items() if y not in allowed}
    if not drop:
        return [list(r) for r in table], []
    focused = [[c for j, c in enumerate(row) if j not in drop] for row in table]
    return focused, sorted({col_years[j] for j in drop})


def operands_are_percent_cells(expression: str, table: Sequence[Sequence[str]]) -> bool:
    """True si todos los operandos no estructurales salen de celdas con ``%``."""
    found = False
    for value in extract_operands(expression):
        if _is_structural(abs(value)):
            continue
        positions = _table_positions(value, table)
        if not positions:
            return False
        if not all("%" in str(table[i][j]) for i, j in positions):
            return False
        found = True
    return found


_TIMES_100_RE = re.compile(r"^\((.*)\)\*100(?:\.0+)?$|^(.*)\*100(?:\.0+)?$|^100(?:\.0+)?\*(.*)$")


def strip_times_100(expression: str) -> str:
    """Quita un ``* 100`` final (o ``100 *`` inicial) de la expresión."""
    cleaned = normalize_expression(expression)
    m = _TIMES_100_RE.match(cleaned)
    if not m:
        return expression
    return next(g for g in m.groups() if g is not None)


def describe_column_years(table: Sequence[Sequence[str]]) -> str:
    """Línea de ayuda para el prompt: qué columna es el año más reciente."""
    years = column_years(table)
    distinct = sorted(set(years.values()), reverse=True)
    if len(distinct) < 2:
        return ""
    parts = [f"C{col + 1}={year}" for col, year in sorted(years.items())]
    return (
        "COLUMN YEARS: " + ", ".join(parts)
        + f" -> MOST RECENT = {distinct[0]}, OLDEST = {distinct[-1]}. "
        + "A change is value(MOST RECENT) - value(OLDER)."
    )


# --------------------------------------------------------------------------- #
# Guardrail de fila (anti wrong_extraction)
# --------------------------------------------------------------------------- #

_ROW_STOPWORDS = frozenset(
    "the a an of in on for to and or what was were is are by from between at as "
    "with change percentage percent average difference value how much did does do "
    "year years fiscal ended ending end during this that its their which amount net".split()
)


def _content_stems(text: str) -> set[str]:
    """Raíces de 5 letras de las palabras de contenido; siglas (UK, APAC) enteras."""
    stems: set[str] = set()
    for word in re.findall(r"[A-Za-z]+", text or ""):
        if word.isupper() and len(word) >= 2:
            stems.add(word.lower())
            continue
        lowered = word.lower()
        if len(lowered) < 3 or lowered in _ROW_STOPWORDS:
            continue
        stems.add(lowered[:5])
    return stems


def operands_from_unrelated_rows(
    expression: str,
    table: Sequence[Sequence[str]],
    question: str,
) -> list[str]:
    """Operandos que solo aparecen en filas que nada tienen que ver con la pregunta.

    Para cada operando de tabla junta el contexto de cada celda donde aparece:
    etiqueta de fila, encabezado de columna (3 primeras filas) y filas-sección
    de arriba. Si ninguna ubicación comparte una palabra de contenido con la
    pregunta, el operando casi seguro salió de la fila vecina (error típico del
    7B: "Total" vs "Subtotal", fila de arriba/abajo). Operandos que solo están
    en las notas no se evalúan.

    En ``dev_set`` no marca ninguna derivación correcta (0/135) y detecta ~38%
    de los errores simulados de fila vecina.
    """
    q_stems = _content_stems(question)
    if not q_stems:
        return []
    bad: list[str] = []
    for value in extract_operands(expression):
        if _is_structural(abs(value)):
            continue
        positions = _table_positions(value, table)
        if not positions:
            continue
        related = False
        labels: list[str] = []
        for i, j in positions:
            label = _row_label(table[i])
            if parse_number(label) is not None:
                related = True  # tabla sin etiquetas de fila: no se puede juzgar
                break
            header = " ".join(str(r[j]) for r in table[:3] if j < len(r))
            sections = " ".join(
                _row_label(table[k])
                for k in range(i)
                if not any(str(c).strip() for c in table[k][1:])
            )
            if _content_stems(f"{label} {header} {sections}") & q_stems:
                related = True
                break
            labels.append(label)
        if not related:
            bad.append(f"{_trim_number(value)} (row {labels[0]!r})")
    return bad


# --------------------------------------------------------------------------- #
# Coherencia pregunta <-> forma de la fórmula
# --------------------------------------------------------------------------- #

_PCT_CHANGE_Q_RE = re.compile(
    r"\bpercent(?:age)?\s+(?:change|difference|increase|decrease|growth|decline)\b|%\s*change",
    re.IGNORECASE,
)
# "What is/was the average X ...": promedio de X. Excluye "weighted-average
# number of shares" o "percentage change in the Average invested capital".
_AVERAGE_Q_RE = re.compile(r"^\s*what\s+(?:is|was|were)\s+the\s+average\b", re.IGNORECASE)
_PLAIN_AVG_RE = re.compile(r"^\(?([^()/]+)\)?/(\d+)$")


def align_expression_with_question(
    expression: str,
    question: str,
    table: Sequence[Sequence[str]],
) -> tuple[str, str | None]:
    """Corrige la forma de la fórmula cuando contradice lo que pide la pregunta.

    * "percentage change" y la fórmula es solo ``a - b`` (sin cociente): pasa a
      ``((a - b) / b) * 100``. Patrón dev_103 con el 7B. No actúa si los
      operandos ya son celdas en % (eso es una diferencia en puntos).
    * "What is the average X" y la fórmula no es un promedio (p. ej. una
      variación porcentual, dev_077): pasa a ``(a + b + ...) / n`` con los
      operandos distintos de la fórmula. Si todos los operandos son celdas
      negativas ``(141,770)`` (gastos), promedia los valores absolutos (dev_043).

    Devuelve (expresión, nombre de la regla aplicada o None).
    """
    cleaned = normalize_expression(expression)
    q = question or ""
    if _PCT_CHANGE_Q_RE.search(q) and "/" not in cleaned:
        subs = _SUB_RE.findall(cleaned)
        bare = re.fullmatch(r"\(?(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\)?", cleaned)
        if bare and len(subs) == 1 and not operands_are_percent_cells(cleaned, table):
            a, b = bare.groups()
            if float(b) != 0:
                return f"(({a}-{b})/{b})*100", "percent_change_shape"
    if _AVERAGE_Q_RE.search(q):
        values: list[float] = []
        for v in extract_operands(cleaned):
            if _is_structural(abs(v)):
                continue
            if not any(_close_num(abs(v), abs(w)) for w in values):
                values.append(v)
        if len(values) >= 2:
            plain = _PLAIN_AVG_RE.match(cleaned)
            is_avg = bool(
                plain
                and "-" not in plain.group(1).lstrip("-")
                and int(plain.group(2)) == len(values)
            )
            all_negative_cells = all(
                any(
                    (parse_number(table[i][j]) or 0) < 0
                    for i, j in _table_positions(v, table)
                )
                for v in values
            )
            if not is_avg or all_negative_cells:
                terms = []
                for v in values:
                    cells = {parse_number(table[i][j]) for i, j in _table_positions(v, table)}
                    cells.discard(None)
                    if all_negative_cells:
                        terms.append(abs(v))
                    elif len(cells) == 1:
                        terms.append(cells.pop())  # signo tal como figura en la tabla
                    else:
                        terms.append(v)
                body = "+".join(_trim_number(t) for t in terms)
                rewritten = f"({body})/{len(terms)}"
                if normalize_expression(rewritten) != cleaned:
                    return rewritten, "average_shape"
    return expression, None


def _close_num(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
