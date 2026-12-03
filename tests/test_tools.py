"""Tests unitarios de las herramientas deterministas (src/tools.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools import (  # noqa: E402
    align_expression_with_question,
    focus_table_on_asked_years,
    column_years,
    enforce_temporal_order,
    operands_from_unrelated_rows,
    operands_outside_asked_years,
    strip_times_100,
    years_missing_everywhere,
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


class TestTemporalOrder(unittest.TestCase):
    TABLE = [
        ["", "2019", "2018"],
        ["", "$M", "$M"],
        ["Revenue", "1,200", "1,000"],
        ["Cash used", "(618)", "(3,908)"],
    ]

    def test_column_years(self) -> None:
        self.assertEqual(column_years(self.TABLE), {1: 2019, 2: 2018})

    def test_reversed_change_is_swapped(self) -> None:
        expr, changed = enforce_temporal_order(
            "1000 - 1200", self.TABLE, [], "What was the change in revenue?"
        )
        self.assertTrue(changed)
        self.assertEqual(safe_calculate(expr), 200.0)

    def test_percentage_change_swaps_denominator(self) -> None:
        expr, changed = enforce_temporal_order(
            "(1000-1200)/1200*100", self.TABLE, [], "What was the percentage change in revenue?"
        )
        self.assertTrue(changed)
        self.assertAlmostEqual(safe_calculate(expr), 20.0)

    def test_correct_order_untouched(self) -> None:
        expr, changed = enforce_temporal_order(
            "1200 - 1000", self.TABLE, [], "What was the change in revenue?"
        )
        self.assertFalse(changed)

    def test_negative_cells_untouched(self) -> None:
        _, changed = enforce_temporal_order(
            "3908 - 618", self.TABLE, [], "What is the difference in cash used?"
        )
        self.assertFalse(changed)

    def test_non_temporal_question_untouched(self) -> None:
        _, changed = enforce_temporal_order(
            "1000 - 1200", self.TABLE, [], "What is the sum of revenue?"
        )
        self.assertFalse(changed)

    def test_paragraph_years(self) -> None:
        paragraphs = [{"index": 1, "text": "Sales rose to $6.1 million in 2019 from $5.2 million in 2018."}]
        expr, changed = enforce_temporal_order(
            "5.2 - 6.1", [["", "x"]], paragraphs, "What was the change in sales?"
        )
        self.assertTrue(changed)
        self.assertAlmostEqual(safe_calculate(expr), 0.9)


class TestTemporalOrderLayouts(unittest.TestCase):
    """Formatos de tabla que el guardrail de signo no leía antes."""

    def _fixed(self, expr, table, question, paragraphs=()):
        out, changed = enforce_temporal_order(expr, table, list(paragraphs), question)
        return changed, safe_calculate(out)

    def test_stacked_sections_by_date(self) -> None:
        table = [
            ["", "Gross", "Net"],
            ["December 31, 2019", "", ""],
            ["Total", "$19,731", "$19,493"],
            ["December 31, 2018", "", ""],
            ["Total", "$15,568", "$15,330"],
        ]
        changed, value = self._fixed("15568 - 19731", table, "What was the change in gross total?")
        self.assertTrue(changed)
        self.assertEqual(value, 4163.0)

    def test_fy_short_headers(self) -> None:
        table = [["Emissions from:", "FY19", "FY18"], ["Scope 1", "59,495", "66,336"]]
        changed, value = self._fixed(
            "66336 - 59495", table, "What is the change in Scope 1 from FY18 to FY19?"
        )
        self.assertTrue(changed)
        self.assertEqual(value, -6841.0)

    def test_merged_year_header(self) -> None:
        table = [
            ["", "Fiscal Year 2018", "", "Fiscal Year 2017", ""],
            ["", "Net Sales", "% of Total", "Net Sales", "% of Total"],
            ["APAC", "$479,987", "40.0%", "$288,764", "38.1%"],
        ]
        changed, value = self._fixed("38.1 - 40.0", table, "What was the change in % of APAC?")
        self.assertTrue(changed)
        self.assertAlmostEqual(value, 1.9)

    def test_quarter_columns(self) -> None:
        table = [
            ["", "First", "Second", "Third"],
            ["", "Quarter", "Quarter", "Quarter"],
            ["Revenues", "$ 94,888", "$ 96,037", "$ 88,495"],
        ]
        changed, value = self._fixed(
            "94888 - 96037", table, "What is the change in revenues between the second and first quarter?"
        )
        self.assertTrue(changed)
        self.assertEqual(value, 1149.0)

    def test_negative_elsewhere_does_not_block(self) -> None:
        table = [
            ["", "2019", "2018"],
            ["Gross deferred tax assets", "38,771", "38,721"],
            ["Valuation allowance", "(38,771)", "(37,103)"],
        ]
        changed, _ = self._fixed(
            "(38721-38771)/38771*100", table, "What is the percentage change in gross deferred tax assets?"
        )
        self.assertTrue(changed)

    def test_parenthetical_prior_year_in_notes(self) -> None:
        paragraphs = [{"index": 1, "text": "Costs amounting to $4.3 million in total (2018 $19.6 million)."}]
        changed, value = self._fixed(
            "19.6 - 4.3", [["", "x"]], "What was the change in costs between 2018 and 2019?", paragraphs
        )
        self.assertTrue(changed)
        self.assertAlmostEqual(value, -15.3)


class TestUnrelatedRows(unittest.TestCase):
    TABLE = [
        ["", "2019", "2018"],
        ["Revenue", "1,200", "1,000"],
        ["Cost of sales", "700", "650"],
        ["Total operating income", "302", "148"],
    ]

    def test_operand_from_neighbor_row_flagged(self) -> None:
        bad = operands_from_unrelated_rows("700 - 1000", self.TABLE, "What was the change in revenue?")
        self.assertEqual(bad, ["700 (row 'Cost of sales')"])

    def test_matching_rows_pass(self) -> None:
        self.assertEqual(
            operands_from_unrelated_rows("(302-148)/148*100", self.TABLE,
                                         "Percentage change in total operating income?"),
            [],
        )

    def test_operand_only_in_notes_ignored(self) -> None:
        self.assertEqual(
            operands_from_unrelated_rows("55 - 1000", self.TABLE, "What was the change in revenue?"),
            [],
        )


class TestQuestionShape(unittest.TestCase):
    TABLE = [
        ["", "2019", "2018"],
        ["Total operating income", "302", "148"],
        ["Voyage expenses", "(141,770)", "(165,012)"],
        ["Margin", "2.0%", "1.2%"],
    ]

    def _run(self, expr, question):
        out, rule = align_expression_with_question(expr, question, self.TABLE)
        return rule, safe_calculate(normalize_expression(out))

    def test_percentage_change_without_ratio(self) -> None:
        rule, value = self._run("302 - 148", "What was the percentage change in Total operating income?")
        self.assertEqual(rule, "percent_change_shape")
        self.assertAlmostEqual(value, 104.054054, places=5)

    def test_percent_cells_left_as_points(self) -> None:
        rule, _ = self._run("2.0 - 1.2", "What was the percentage change in margin?")
        self.assertIsNone(rule)

    def test_average_question_with_change_formula(self) -> None:
        rule, value = self._run("(302 - 148)/148 * 100", "What was the average operating income?")
        self.assertEqual(rule, "average_shape")
        self.assertEqual(value, 225.0)

    def test_average_of_negative_expense_cells(self) -> None:
        rule, value = self._run("(-141770 + -165012)/2", "What is the average voyage expenses in 2018 and 2019?")
        self.assertEqual(rule, "average_shape")
        self.assertEqual(value, 153391.0)

    def test_correct_average_untouched(self) -> None:
        rule, _ = self._run("(302 + 148) / 2", "What is the average operating income?")
        self.assertIsNone(rule)

    def test_weighted_average_wording_untouched(self) -> None:
        rule, _ = self._run("302 - 148", "What was the change in the diluted weighted-average shares?")
        self.assertIsNone(rule)


class TestYearColumnsAndScale(unittest.TestCase):
    TABLE = [["", "2019", "2018", "2017"], ["Revenue", "1,614", "1,761", "1,429"]]

    def test_operand_from_unasked_year(self) -> None:
        bad = operands_outside_asked_years(
            "(1614-1761)/1761*100", self.TABLE, "Percentage change from 2017 to 2018?"
        )
        self.assertEqual(bad, ["1614 (column 2019)"])

    def test_range_allows_middle_year(self) -> None:
        self.assertEqual(
            operands_outside_asked_years(
                "(1614+1761+1429)/3", self.TABLE, "Average revenue from 2017 to 2019?"
            ),
            [],
        )

    def test_strip_times_100(self) -> None:
        self.assertEqual(strip_times_100("(2641/3025)*100"), "2641/3025")
        self.assertEqual(strip_times_100("2641/3025"), "2641/3025")

    def test_unit_inferred_from_narrative(self) -> None:
        table = [["", "2019", "2018"], ["Net income", "$24,193", "$20,402"]]
        paragraphs = [{"index": 1, "text": "Net income was $24.2 million in 2019 and $20.4 million in 2018."}]
        self.assertEqual(detect_scale_hint(table, paragraphs, "Average net income?"), "thousand")

    def test_left_quote_thousands(self) -> None:
        table = [["All figures in USD ‘000", "2019"], ["Revenue", "317,220"]]
        self.assertEqual(detect_scale_hint(table, [], "Average revenue?"), "thousand")

    def test_per_common_share_is_unitless(self) -> None:
        table = [["", "2019"], ["Basic", "2.29"]]
        paragraphs = [{"index": 1, "text": "(in millions except per share data)"}]
        self.assertIsNone(
            detect_scale_hint(table, paragraphs, "Change in basic net income per common share?")
        )


class TestMissingEverywhere(unittest.TestCase):
    def test_year_in_notes_is_not_missing_everywhere(self) -> None:
        paragraphs = [{"index": 1, "text": "In 2017 the balance was 10."}]
        self.assertEqual(years_missing_everywhere(["2017", "2016"], paragraphs), ["2016"])


class TestFocusTableOnAskedYears(unittest.TestCase):
    TABLE = [
        ["", "2019", "2018", "2017"],
        ["Revenue", "$1,614", "1,761", "1,429"],
    ]

    def test_hides_years_outside_question(self) -> None:
        table, hidden = focus_table_on_asked_years(
            self.TABLE, "What is the percentage change from 2017 to 2018?"
        )
        self.assertEqual(hidden, [2019])
        self.assertEqual(table, [["", "2018", "2017"], ["Revenue", "1,761", "1,429"]])

    def test_single_year_keeps_full_table(self) -> None:
        # "change in 2019" necesita también 2018.
        table, hidden = focus_table_on_asked_years(self.TABLE, "What was the change in 2019?")
        self.assertEqual(hidden, [])
        self.assertEqual(table, [list(r) for r in self.TABLE])

    def test_range_keeps_intermediate_years(self) -> None:
        table, hidden = focus_table_on_asked_years(
            self.TABLE, "What was the average revenue from 2017 to 2019?"
        )
        self.assertEqual(hidden, [])

    def test_years_not_in_table_keeps_full_table(self) -> None:
        # Columna amputada: el guardrail de año faltante necesita la tabla real.
        table, hidden = focus_table_on_asked_years(
            self.TABLE, "What was the change between 2015 and 2016?"
        )
        self.assertEqual(hidden, [])


if __name__ == "__main__":
    unittest.main()
