"""Tests unitarios de las herramientas deterministas (src/tools.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools import (  # noqa: E402
    detect_header_rows,
    detect_missing_years,
    detect_scale_hint,
    evidence_unit_families,
    extract_operands,
    inspect_table,
    normalize_expression,
    parse_number,
    rescale_operands_to_evidence,
    safe_calculate,
    search_notes,
    verify_operands_grounded_in_evidence,
)


class TestParseNumber(unittest.TestCase):
    def test_monetary_with_thousands(self) -> None:
        self.assertEqual(parse_number("$1,597.6"), 1597.6)

    def test_parentheses_negative(self) -> None:
        self.assertEqual(parse_number("(58,658)"), -58658.0)

    def test_percent_cell(self) -> None:
        self.assertEqual(parse_number("8 %"), 8.0)
        self.assertEqual(parse_number("3.8%"), 3.8)

    def test_percent_with_parentheses(self) -> None:
        # Notación contable: paréntesis = negativo ((3) % => -3%)
        self.assertEqual(parse_number("(3) %"), -3.0)

    def test_placeholders(self) -> None:
        for raw in ("", "—", "__", "-", "1/1/19", None):
            self.assertIsNone(parse_number(raw), raw)

    def test_plain_float(self) -> None:
        self.assertEqual(parse_number("4,785.7"), 4785.7)


class TestHeaderDetection(unittest.TestCase):
    def test_two_header_rows_when_second_is_units(self) -> None:
        table = [
            ["", "2019", "2018"],
            ["", "Tonnes of CO2e", "Tonnes of CO2e"],
            ["Total emissions", "4,785.7", "5,087.6"],
        ]
        self.assertEqual(detect_header_rows(table), 2)

    def test_single_header_row_when_second_is_data(self) -> None:
        table = [
            ["Concepto", "2019", "2018"],
            ["Ingresos", "17,663", "18,125"],
            ["EBITA", "679", "722"],
        ]
        self.assertEqual(detect_header_rows(table), 1)

    def test_year_only_second_row_is_header(self) -> None:
        table = [
            ["", ""],
            ["", "2018"],
            ["Other assets(1)", "9,521"],
        ]
        self.assertEqual(detect_header_rows(table), 2)


class TestInspectTable(unittest.TestCase):
    TABLE = [
        ["", "2019", "2018"],
        ["", "Tonnes of CO2e", "Tonnes of CO2e"],
        ["Emissions from:", "", ""],
        ["Combustion of fuel (Scope 1)", "144.7", "137.2"],
        ["Total emissions", "4,785.7", "5,087.6"],
    ]

    def test_contains_column_map_and_alignment(self) -> None:
        out = inspect_table(self.TABLE)
        self.assertIn("COLUMN MAP:", out)
        self.assertIn("ROW -> COLUMN ALIGNMENT:", out)
        self.assertIn(
            "Total emissions -> 2019 Tonnes of CO2e: 4,785.7 | 2018 Tonnes of CO2e: 5,087.6",
            out,
        )

    def test_row_query_filter(self) -> None:
        out = inspect_table(self.TABLE, row_query="total emissions")
        self.assertIn("Total emissions ->", out)
        self.assertNotIn("Combustion of fuel", out)

    def test_row_query_fallback_when_no_match(self) -> None:
        out = inspect_table(self.TABLE, row_query="zzzzz")
        self.assertIn("sin coincidencias", out)
        self.assertIn("Total emissions ->", out)

    def test_empty_table(self) -> None:
        self.assertEqual(inspect_table([]), "EMPTY_TABLE")


class TestSearchNotes(unittest.TestCase):
    def test_prefers_relevant_and_reorders_by_index(self) -> None:
        paragraphs = [
            {"index": 5, "text": "Unrelated filler text about governance."},
            {"index": 1, "text": "Greenhouse gas emissions 2019 versus 2018."},
            {"index": 3, "text": "Secondary note without the queried terms."},
        ]
        out = search_notes(paragraphs, "emissions in 2019", top_k=5)
        lines = out.splitlines()
        self.assertTrue(lines[0].startswith("[Paragraph 1]"))
        self.assertEqual(len(lines), 3)

    def test_empty_paragraphs(self) -> None:
        self.assertEqual(search_notes([], "anything"), "NO_PARAGRAPHS_AVAILABLE")


class TestSafeCalculate(unittest.TestCase):
    def test_percentage_change(self) -> None:
        self.assertEqual(
            safe_calculate("(4785.7 - 5087.6) / 5087.6 * 100"), -5.934036
        )

    def test_cleans_currency_commas_brackets_and_percent(self) -> None:
        self.assertEqual(safe_calculate("[$1,597.6] - (405.6)"), 1192.0)
        self.assertEqual(safe_calculate("8 % + 2"), 10.0)

    def test_safe_functions(self) -> None:
        self.assertEqual(safe_calculate("max(3, 4) + abs(-2)"), 6.0)
        self.assertEqual(safe_calculate("round(10 / 3, 4)"), 3.3333)

    def test_division_by_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            safe_calculate("1 / 0")

    def test_import_and_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('id')")
        with self.assertRaises(ValueError):
            safe_calculate("open('/etc/passwd')")

    def test_non_finite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            safe_calculate("1e308 * 1000")

    def test_normalize_keeps_digits(self) -> None:
        self.assertEqual(normalize_expression("1,452.4 + [3]"), "1452.4+(3)")


class TestScaleHint(unittest.TestCase):
    TABLE_HEADER = [["", "2019", "2018"], ["", "(in millions)", "(in millions)"]]

    def test_percentage_question_wins(self) -> None:
        self.assertEqual(
            detect_scale_hint(self.TABLE_HEADER, [], "What was the percentage change?"),
            "percent",
        )

    def test_percentage_point_not_percent(self) -> None:
        hint = detect_scale_hint(
            [["", "2019"], ["", "(in millions)"]],
            [],
            "What was the change in percentage points?",
        )
        self.assertNotEqual(hint, "percent")

    def test_per_share_is_dimensionless(self) -> None:
        self.assertIsNone(
            detect_scale_hint(
                self.TABLE_HEADER, [], "What was earnings per share in 2019?"
            )
        )

    def test_header_unit(self) -> None:
        self.assertEqual(
            detect_scale_hint(
                self.TABLE_HEADER,
                [],
                "What was the change in revenue between 2018 and 2019?",
            ),
            "million",
        )

    def test_paragraph_unit(self) -> None:
        table = [["", "2019", "2018"], ["Assets", "9,521", "8,111"]]
        paragraphs = [{"index": 1, "text": "Other assets consist of the following (in thousands):"}]
        self.assertEqual(
            detect_scale_hint(table, paragraphs, "What was the change in assets?"),
            "thousand",
        )


class TestGrounding(unittest.TestCase):
    TABLE = [
        ["", "2019", "2018"],
        ["Total emissions", "4,785.7", "5,087.6"],
    ]

    def test_grounded_expression(self) -> None:
        ok, missing = verify_operands_grounded_in_evidence(
            "(4785.7 - 5087.6) / 5087.6 * 100", self.TABLE, []
        )
        self.assertTrue(ok, missing)
        self.assertEqual(missing, [])

    def test_structural_constants_ignored(self) -> None:
        ok, missing = verify_operands_grounded_in_evidence(
            "(8217 + 7527) / (2019 - 2017 + 1) * 100",
            [["", "2019", "2018"], ["UTB", "8,217", "7,527"]],
            [],
        )
        self.assertTrue(ok, missing)

    def test_fabricated_operand_detected(self) -> None:
        ok, missing = verify_operands_grounded_in_evidence(
            "18111 - 9521", [["", "2018"], ["Other assets(1)", "9,521"]], []
        )
        self.assertFalse(ok)
        self.assertIn("18111", missing)

    def test_rest_minus_is_not_an_operand(self) -> None:
        # El guion de la resta no debe reportarse como operando negativo.
        self.assertEqual(extract_operands("(18111-9521)"), [18111.0, 9521.0])


class TestRescale(unittest.TestCase):
    """Normalización de operandos escritos en otra magnitud (x1000 / /1000)."""

    TABLE = [
        ["", "2019", "2018"],
        ["Total net sales", "1,791,790", "1,562,474"],
    ]

    def test_common_factor_rewrite(self) -> None:
        result = rescale_operands_to_evidence(
            "((1791790000-1562474000)/1562474000)*100", self.TABLE, []
        )
        self.assertIsNotNone(result)
        expression, factor = result  # type: ignore[misc]
        self.assertEqual(factor, 1000.0)
        ok, missing = verify_operands_grounded_in_evidence(
            expression, self.TABLE, []
        )
        self.assertTrue(ok, missing)
        self.assertIn("1791790", expression)
        # la constante estructural *100 queda intacta
        self.assertTrue(expression.rstrip().endswith("*100"))
        self.assertAlmostEqual(
            safe_calculate(expression), (1791790 - 1562474) / 1562474 * 100, places=6
        )

    def test_already_grounded_returns_none(self) -> None:
        self.assertIsNone(
            rescale_operands_to_evidence(
                "(1791790-1562474)/1562474*100", self.TABLE, []
            )
        )

    def test_partial_rescale_returns_none(self) -> None:
        # Un solo operando reescalado: sin factor común no se toca nada.
        self.assertIsNone(
            rescale_operands_to_evidence(
                "(1791790000-1562474)/1562474*100", self.TABLE, []
            )
        )

    def test_divided_operands_rescaled_up(self) -> None:
        # El modelo dividió en vez de multiplicar (escribió la unidad en vez
        # de miles): factor 0.001 debe llevarlos de vuelta a la evidencia.
        result = rescale_operands_to_evidence(
            "(1791.79-1562.474)/1562.474", self.TABLE, []
        )
        self.assertIsNotNone(result)
        expression, factor = result  # type: ignore[misc]
        self.assertAlmostEqual(factor, 0.001)
        ok, missing = verify_operands_grounded_in_evidence(
            expression, self.TABLE, []
        )
        self.assertTrue(ok, missing)

    def test_no_evidence_returns_none(self) -> None:
        self.assertIsNone(
            rescale_operands_to_evidence("(1791790000-1562474000)", [], [])
        )


class TestMissingYears(unittest.TestCase):
    def test_amputated_column_flagged(self) -> None:
        table = [["", ""], ["", "2018"], ["Other assets(1)", "9,521"]]
        self.assertEqual(
            detect_missing_years("What was the change in 2019 from 2018?", table),
            ["2019"],
        )

    def test_present_year_not_flagged(self) -> None:
        table = [["", "2019", "2018"], ["Total", "4,785.7", "5,087.6"]]
        self.assertEqual(
            detect_missing_years("What was the change in 2019 from 2018?", table), []
        )


class TestUnitFamilies(unittest.TestCase):
    """Familias de unidad en TODA la evidencia (guardrail anti magnitude_10x)."""

    def test_curly_apostrophe_thousands_detected(self) -> None:
        # dev_068 usa "(in 000’s)" con apóstrofo curvo (U+2019).
        self.assertEqual(
            evidence_unit_families([], [], "results (in 000’s) for the year"),
            {"thousand"},
        )

    def test_capital_dollar_m_detected(self) -> None:
        # dev_022 usa "$M" en la cabecera: el texto se normaliza a minúsculas.
        table = [["", "$M", "$M"], ["UK", "83.2", "73.5"]]
        self.assertIn("million", evidence_unit_families(table, [], ""))

    def test_sterling_m_detected(self) -> None:
        # dev_113 / dev_140 usan "£m".
        table = [["", "£m"], ["Net assets", "2,680"]]
        self.assertIn("million", evidence_unit_families(table, [], ""))

    def test_no_labels_anywhere_returns_empty(self) -> None:
        # dev_010: precios sin etiqueta de unidad -> el guardrail debe poder
        # forzar scale=None porque no hay respaldo para "thousand".
        table = [["", "High", "Low"], ["Fourth Quarter", "$11.44", "$9.47"]]
        self.assertEqual(
            evidence_unit_families(
                table,
                ["Common stock price ranges by quarter."],
                "What is the difference in the high and low prices?",
            ),
            set(),
        )


if __name__ == "__main__":
    unittest.main()
