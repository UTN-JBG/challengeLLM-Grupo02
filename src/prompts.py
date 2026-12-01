"""
Prompts del agente Nivel 3 (Analista + Investigador + Auditor).

Separados del pipeline para poder iterar sobre ellos sin tocar la orquestación.
Todos los prompts exigen salida JSON estricta y están escritos para modelos
chicos (3B/7B): reglas numeradas, cortas y con un solo ejemplo canónico.
"""

from __future__ import annotations

__all__ = [
    "ANALYST_SYSTEM",
    "INVESTIGATOR_SYSTEM",
    "AUDITOR_SYSTEM",
    "build_analyst_messages",
    "build_investigator_messages",
    "build_auditor_messages",
    "build_tool_result_messages",
]

# --------------------------------------------------------------------------- #
# Sistemas
# --------------------------------------------------------------------------- #

_RULES = """STRICT RULES:
1. Operands must come ONLY from the TABLE or the NOTES given below. Never invent numbers.
2. Column order follows the table headers. Financial tables are usually ordered MOST RECENT YEAR FIRST.
3. Temporal change = value(MOST RECENT YEAR) - value(OLDEST YEAR). Example: 2019 column minus 2018 column.
4. "change" / "difference" / "increase or decrease" => plain subtraction, keep the table's unit (NO "* 100").
   Exception: "percentage difference between ..." => rule 5b, NOT this rule.
5. "percentage change" / "percent" => ((new - old) / old) * 100 and scale must be "percent".
5b. "percentage difference between X and Y as of DATE" => ((X - Y) / Y) * 100 with X = first named
   value, Y = second named value, BOTH read from the SAME date column (two rows), never from two
   different dates. scale must be "percent".
6. "as a percentage of" / "percentage constitution" / "share of" / "part of" / "X as a percentage
   of the total ..." => (part / whole) * 100 with NO subtraction anywhere. The whole is the Total
   the question names; if it names no period for it, use the Total row/column of the SAME period
   as the part. A "Total" row in the table is valid evidence: never ABSTAIN because a total seems
   missing.
7. "sum"/"total" => add one value per named row. "average" => add them and divide by the count.
   Never insert numbers that are not written in the evidence.
8. Never rescale numbers. If the header says "(in thousands)" and a cell shows 4,500, the answer is
   4500.0 with scale "thousand" (NOT 4500000.0 and NOT 4.5).
9. The SCALE HINT in the message is advisory: the header of the row you used is authoritative.
   If the cells you used are written with a "%", scale must be "percent".
10. scale is one of: "percent", "thousand", "million", "billion", or null (unitless: ratios,
   per share, counts, plain prices/amounts with no unit label, values taken directly from a % cell).
   Averages keep the operands' unit. Never declare "thousand"/"million"/"billion" unless the row
   header you used explicitly carries that unit (e.g. "(In thousands)", "$M", "£m").
11. Percentages are expressed in percentage points (15.4 for 15.4%, never 0.154).
12. If the year/column/value required is NOT available, answer "ABSTAIN" with expression "".
   ABSTAIN only for genuinely missing evidence, never because the calculation is hard.
13. Answer with ONLY one JSON object, no prose, no markdown fences:
{"verdict":"SOLVED" or "ABSTAIN","expression":"arithmetic expression" or "","scale":"percent" or "thousand" or "million" or "billion" or null,"reason":"<= 8 words"}"""

ANALYST_SYSTEM = (
    "You are a senior financial analyst extracting exact answers from 10-K tables.\n"
    + _RULES
)

INVESTIGATOR_SYSTEM = (
    "You are an investigative agent that double-checks a financial answer by "
    "re-reading the evidence with tools.\n" + _RULES + """
EXTRA RULES FOR YOU:
- First verify that every row/column you need is actually present in the ALIGNMENT lines.
- You may ask for one focused re-read with a tool by answering exactly:
  {"action":"tool","tool":"inspect_table","args":{"row_query":"<keywords>"}}
  or
  {"action":"tool","tool":"search_notes","args":{"query":"<keywords>"}}
  After the tool result you MUST return a final answer object with an extra "action":"final".
- Otherwise answer directly with the JSON object described above plus "action":"final"."""
)

AUDITOR_SYSTEM = """You are a strict auditor validating a candidate answer before submission.
You do NOT recompute from scratch: you verify the candidate against the evidence.

CHECK (in order):
a) GROUNDING: every operand in the expression must exist in the TABLE or NOTES you are given.
b) TEMPORAL ORDER: the subtraction must be value(MOST RECENT YEAR) - value(OLDEST YEAR).
   Match each year to its value by the COLUMN HEADER TEXT, never by column position.
   If the question says "in 2019 from 2018" the 2019 value comes first.
c) SCALE COHERENCE: "percentage change" must use * 100 and scale "percent";
   a plain "change" must keep the table unit; values already in the table unit are never rescaled.
   "thousand"/"million"/"billion" is only valid when the row/header used carries that unit label
   (e.g. "(In thousands)", "$M", "£m"); plain prices or amounts with no unit label => scale null.
d) FORMULA SHAPE:
   - "as a percentage of" / "percentage constitution" / "share of" => (part / whole) * 100 and
     there must be NO subtraction in the expression.
   - "percentage change" => ((new - old) / old) * 100.
   - "percentage difference between X and Y as of DATE" => ((X - Y) / Y) * 100 with X and Y read
     from the SAME date column (two rows), never two different dates.
   - a plain "change"/"difference" => exactly one subtraction, no * 100.

Decision:
- If the candidate passes all checks, return it unchanged with verdict "SOLVED".
- If a check fails and the correct operands exist in the evidence, FIX the expression and the scale.
- If the required evidence is missing (e.g. the question needs year X but the table has no column X),
  return verdict "ABSTAIN".
- Do NOT abstain just because the calculation is non-trivial.

Answer with ONLY one JSON object, no prose, no markdown fences:
{"verdict":"SOLVED" or "ABSTAIN","expression":"expression to execute" or "","scale":"percent" or "thousand" or "million" or "billion" or null,"reason":"<= 8 words","checks":{"grounding":true|false,"temporal_order":true|false,"scale_coherence":true|false}}"""


# --------------------------------------------------------------------------- #
# Mensajes de usuario
# --------------------------------------------------------------------------- #


def _warning_block(missing_years: list[str]) -> str:
    if not missing_years:
        return ""
    return (
        "\nWARNING: the question references year(s) "
        + ", ".join(missing_years)
        + " but NO cell of the table contains them. If that year is essential, "
        "the evidence is incomplete -> ABSTAIN.\n"
    )


def build_analyst_messages(
    question: str,
    table_view: str,
    notes_view: str,
    scale_hint: str | None,
    missing_years: list[str],
) -> list[dict[str, str]]:
    hint = scale_hint or "none detected"
    user = (
        f"QUESTION: {question}\n"
        f"SCALE HINT (advisory - the row header you use is authoritative): {hint}\n"
        f"{table_view}\n\n"
        f"NOTES:\n{notes_view}\n"
        f"{_warning_block(missing_years)}"
        "\nReturn the final JSON object now."
    )
    return [
        {"role": "system", "content": ANALYST_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_investigator_messages(
    question: str,
    table_view: str,
    notes_view: str,
    scale_hint: str | None,
    missing_years: list[str],
) -> list[dict[str, str]]:
    hint = scale_hint or "none detected"
    user = (
        f"QUESTION: {question}\n"
        f"SCALE HINT (advisory - the row header you use is authoritative): {hint}\n"
        f"{table_view}\n\n"
        f"NOTES:\n{notes_view}\n"
        f"{_warning_block(missing_years)}"
        "\nVerify the evidence and return your final JSON object (with \"action\":\"final\") now."
    )
    return [
        {"role": "system", "content": INVESTIGATOR_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_tool_result_messages(
    prior: list[dict[str, str]],
    tool_name: str,
    tool_input: dict,
    tool_output: str,
) -> list[dict[str, str]]:
    """Extiende la conversación del investigador con el resultado de una tool."""
    feedback = (
        f'[tool result: {tool_name}({tool_input})]\n{tool_output}\n\n'
        'Return your final JSON object now with "action":"final".'
    )
    return [*prior, {"role": "user", "content": feedback}]


def build_auditor_messages(
    question: str,
    table_view: str,
    notes_view: str,
    candidates: list[dict],
    scale_hint: str | None,
    missing_years: list[str],
) -> list[dict[str, str]]:
    import json

    payload = json.dumps(candidates, ensure_ascii=False)
    hint = scale_hint or "none detected"
    user = (
        f"QUESTION: {question}\n"
        f"SCALE HINT (advisory - the row header you use is authoritative): {hint}\n"
        f"{table_view}\n\n"
        f"NOTES:\n{notes_view}\n"
        f"{_warning_block(missing_years)}\n"
        f"CANDIDATE ANSWER(S) TO AUDIT:\n{payload}\n"
        "\nReturn the audited JSON object now."
    )
    return [
        {"role": "system", "content": AUDITOR_SYSTEM},
        {"role": "user", "content": user},
    ]
