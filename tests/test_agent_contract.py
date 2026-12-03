"""Tests de contrato del pipeline agéntico, sin inferencia real (ScriptedLLM).

Verifican los invariantes duros de AGENTS.md:
  * CaseOutput válido (y aceptado por src/evaluator.py) en todos los caminos.
  * usage honesto: total == prompt + completion y llm_calls refleja llamadas reales.
  * Toda aritmética pasa por safe_calculate (AST) y queda en execution_trace.
  * scale="percent" expresado en puntos porcentuales 0-100.
  * ABSTAIN => primary_value None.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import AgentConfig, solve_case  # noqa: E402
from src.evaluator import evaluate_single_case, load_dataset  # noqa: E402
from src.llm import LLMError, ScriptedLLM  # noqa: E402
from src.schemas import CaseInput, CaseOutput, Paragraph, Verdict  # noqa: E402

TABLE = [
    ["", "2019", "2018"],
    ["", "Tonnes of CO2e", "Tonnes of CO2e"],
    ["Total emissions", "4,785.7", "5,087.6"],
]
PARAGRAPHS = [Paragraph(index=1, text="Greenhouse gas emissions (Tonnes of CO2e).")]


def make_case(case_id: str = "test_001") -> CaseInput:
    return CaseInput(
        case_id=case_id,
        question="What was the percentage change in total emissions?",
        table=TABLE,
        paragraphs=PARAGRAPHS,
    )


def analyst_response(**overrides) -> str:
    payload = {
        "verdict": "SOLVED",
        "expression": "(4785.7-5087.6)/5087.6*100",
        "scale": "percent",
        "row_labels": ["Total emissions"],
        "column_headers": ["2019", "2018"],
        "reason": "percentage change between years",
    }
    payload.update(overrides)
    return json.dumps(payload)


class FailingLLM(ScriptedLLM):
    def chat(self, messages, *, temperature=0.0, max_tokens=400, timeout=None):
        raise LLMError("backend indisponible")


class TestSolvedPath(unittest.TestCase):
    def test_solved_with_percent_multiplier_injected(self) -> None:
        # Sin "* 100" en la expresión: el guardrail determinista debe agregarlo.
        llm = ScriptedLLM([analyst_response(expression="(4785.7-5087.6)/5087.6")])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=1))

        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, -5.934036, places=6)
        # sin el guardrail el valor habría quedado en fracción (-0.05934...)
        self.assertNotAlmostEqual(out.primary_value or 0.0, -0.05934036, places=5)
        self.assertEqual(out.scale, "percent")
        self.assertGreaterEqual(len(out.execution_trace), 1)
        self.assertEqual(out.usage.total_tokens,
                         out.usage.prompt_tokens + out.usage.completion_tokens)
        self.assertGreaterEqual(out.usage.llm_calls, 1)

    def test_percent_multiplier_not_duplicated(self) -> None:
        llm = ScriptedLLM([analyst_response(expression="(4785.7-5087.6)/5087.6*100")])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=1))
        self.assertAlmostEqual(out.primary_value or 0.0, -5.934036, places=6)

    def test_trace_contains_safe_calculate(self) -> None:
        llm = ScriptedLLM([analyst_response()])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=1))
        tools = [s.tool_name for s in out.execution_trace]
        self.assertIn("safe_calculate", tools)
        self.assertIn("inspect_table", tools)
        self.assertIn("verify_operands_grounded_in_evidence", tools)


class TestAbstainPaths(unittest.TestCase):
    def test_ungrounded_operand_forces_abstain(self) -> None:
        llm = ScriptedLLM([analyst_response(expression="18111-9521")])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=1))
        self.assertEqual(out.verdict, Verdict.ABSTAIN)
        self.assertIsNone(out.primary_value)
        self.assertTrue(out.derivation.startswith("ABSTAIN:"))
        # hubo reintento con feedback de grounding -> al menos 2 llamadas
        self.assertGreaterEqual(out.usage.llm_calls, 2)

    def test_llm_failure_returns_valid_abstain(self) -> None:
        out = solve_case(make_case(), llm=FailingLLM(), config=AgentConfig(level=1))
        self.assertEqual(out.verdict, Verdict.ABSTAIN)
        self.assertIsNone(out.primary_value)
        # telemetría honesta: no se inventan tokens cuando no hubo llamadas
        self.assertEqual(out.usage.llm_calls, 0)
        self.assertEqual(out.usage.total_tokens, 0)

    def test_missing_year_signal_reaches_the_prompt(self) -> None:
        case = CaseInput(
            case_id="test_year",
            question="What was the change in Other assets in 2019 from 2018?",
            table=[["", ""], ["", "2018"], ["Other assets(1)", "9,521"]],
            paragraphs=[Paragraph(index=1, text="Other assets (in thousands)")],
        )
        llm = ScriptedLLM([analyst_response(expression="9521-8111", scale="thousand")])
        solve_case(case, llm=llm, config=AgentConfig(level=1))
        user_prompt = " ".join(m["content"] for m in llm.prompts[0])
        self.assertIn("WARNING", user_prompt)
        self.assertIn("2019", user_prompt)


class TestRescaledOperands(unittest.TestCase):
    """El modelo a veces escribe los operandos en otra magnitud (x1000).

    El guardrail debe normalizarlos a los valores de la evidencia en vez de
    abstenerse (patrón de dev_008) o devolver un valor en la unidad equivocada.
    """

    def test_percent_change_rescaled_operands_normalized(self) -> None:
        case = CaseInput(
            case_id="rescale_pct",
            question=(
                "What is the percentage change in total net sales "
                "between 2018 and 2019?"
            ),
            table=[
                ["", "2019", "2018"],
                ["Total net sales", "1,791,790", "1,562,474"],
            ],
            paragraphs=[
                Paragraph(index=1, text="Net sales are reported in thousands.")
            ],
        )
        llm = ScriptedLLM(
            [analyst_response(expression="(1791790000-1562474000)/1562474000")]
        )
        out = solve_case(case, llm=llm, config=AgentConfig(level=1))

        self.assertEqual(out.verdict, Verdict.SOLVED)
        expected = (1791790 - 1562474) / 1562474 * 100
        self.assertAlmostEqual(out.primary_value or 0.0, expected, places=6)
        self.assertEqual(out.scale, "percent")
        self.assertIn(
            "rescale_operands_to_evidence",
            [s.tool_name for s in out.execution_trace],
        )
        self.assertEqual(
            out.usage.total_tokens,
            out.usage.prompt_tokens + out.usage.completion_tokens,
        )
        self.assertGreaterEqual(out.usage.llm_calls, 1)

    def test_magnitude_operands_rescaled_and_scale_from_hint(self) -> None:
        case = CaseInput(
            case_id="rescale_mag",
            question="What was the change in total revenue between 2018 and 2019?",
            table=[
                ["", "2019", "2018"],
                ["", "(in thousands)", "(in thousands)"],
                ["Total revenue", "4,500.5", "4,100.2"],
            ],
            paragraphs=[
                Paragraph(index=1, text="Revenue is reported in thousands.")
            ],
        )
        # Escala null explícita del modelo: tras normalizar, la unidad declarada
        # debe ser la de la tabla (hint), no la del modelo.
        llm = ScriptedLLM(
            [analyst_response(expression="4500500-4100200", scale=None)]
        )
        out = solve_case(case, llm=llm, config=AgentConfig(level=1))

        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, 400.3, places=6)
        self.assertEqual(out.scale, "thousand")
        self.assertIn(
            "rescale_operands_to_evidence",
            [s.tool_name for s in out.execution_trace],
        )
        # CaseOutput sigue siendo válido para el evaluador
        CaseOutput.model_validate(out.model_dump())
        self.assertEqual(
            out.usage.total_tokens,
            out.usage.prompt_tokens + out.usage.completion_tokens,
        )


class TestScaleUnitGuardrail(unittest.TestCase):
    """Guardrail anti magnitude_10x (patrón dev_010).

    Si un nodo declara escala magnética pero NO existe ninguna etiqueta de
    unidad en toda la evidencia, la escala no tiene respaldo y se fuerza a
    None (precios $11.44/$9.47 declarados "thousand" cuando el GT es None).
    """

    def test_unlabeled_magnitude_forced_to_none(self) -> None:
        case = CaseInput(
            case_id="scale_guard_none",
            question=(
                "What is the difference in the high and low prices of the "
                "common stock in the fourth quarter of 2019?"
            ),
            table=[
                ["", "High", "Low"],
                ["2019:", "", ""],
                ["Fourth Quarter", "$11.44", "$9.47"],
            ],
            paragraphs=[Paragraph(index=1, text="Common stock price ranges.")],
        )
        llm = ScriptedLLM([analyst_response(expression="11.44-9.47", scale="thousand")])
        out = solve_case(case, llm=llm, config=AgentConfig(level=1))

        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, 1.97, places=6)
        self.assertIsNone(out.scale)
        self.assertIn(
            "scale_unit_guardrail",
            [s.tool_name for s in out.execution_trace],
        )
        CaseOutput.model_validate(out.model_dump())

    def test_labeled_magnitude_kept(self) -> None:
        case = CaseInput(
            case_id="scale_guard_keep",
            question="What was the change in total revenue between 2018 and 2019?",
            table=[
                ["", "2019", "2018"],
                ["", "(in thousands)", "(in thousands)"],
                ["Total revenue", "4,500.5", "4,100.2"],
            ],
            paragraphs=[
                Paragraph(index=1, text="Revenue is reported in thousands.")
            ],
        )
        llm = ScriptedLLM(
            [analyst_response(expression="4500.5-4100.2", scale="thousand")]
        )
        out = solve_case(case, llm=llm, config=AgentConfig(level=1))

        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, 400.3, places=6)
        self.assertEqual(out.scale, "thousand")
        self.assertNotIn(
            "scale_unit_guardrail",
            [s.tool_name for s in out.execution_trace],
        )


class TestLevel3Flow(unittest.TestCase):
    def test_three_nodes_and_telemetry(self) -> None:
        responses = [
            analyst_response(),
            json.dumps(
                {
                    "action": "final",
                    "verdict": "SOLVED",
                    "expression": "(4785.7-5087.6)/5087.6*100",
                    "scale": "percent",
                    "reason": "confirmed from alignment",
                }
            ),
            json.dumps(
                {
                    "verdict": "SOLVED",
                    "expression": "(4785.7-5087.6)/5087.6*100",
                    "scale": "percent",
                    "reason": "all checks pass",
                    "checks": {
                        "grounding": True,
                        "temporal_order": True,
                        "scale_coherence": True,
                    },
                }
            ),
        ]
        llm = ScriptedLLM(responses, prompt_tokens=300, completion_tokens=80)
        out = solve_case(
            make_case(), llm=llm, config=AgentConfig(level=3, auditor_mode="always")
        )

        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, -5.934036, places=6)
        self.assertEqual(out.usage.llm_calls, 3)
        self.assertEqual(out.usage.prompt_tokens, 900)
        self.assertEqual(out.usage.completion_tokens, 240)
        self.assertEqual(out.usage.total_tokens, 1140)

    def test_auditor_can_force_abstain(self) -> None:
        responses = [
            analyst_response(),
            analyst_response(),
            json.dumps(
                {
                    "verdict": "ABSTAIN",
                    "expression": "",
                    "scale": None,
                    "reason": "evidence missing for 2018 column",
                }
            ),
        ]
        llm = ScriptedLLM(responses)
        out = solve_case(
            make_case(), llm=llm, config=AgentConfig(level=3, auditor_mode="always")
        )
        self.assertEqual(out.verdict, Verdict.ABSTAIN)
        self.assertIsNone(out.primary_value)

    def test_agreement_skips_auditor_on_conflict_mode(self) -> None:
        llm = ScriptedLLM([analyst_response(), analyst_response()])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=3))
        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertEqual(out.usage.llm_calls, 2)
        self.assertAlmostEqual(out.primary_value or 0.0, -5.934036, places=6)

    def test_conflict_calls_auditor(self) -> None:
        wrong = json.dumps(
            {
                "action": "final",
                "verdict": "SOLVED",
                "expression": "(144.7-137.2)/137.2*100",
                "scale": "percent",
                "reason": "x",
            }
        )
        llm = ScriptedLLM([analyst_response(), wrong, analyst_response()])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=3))
        self.assertEqual(out.usage.llm_calls, 3)
        self.assertAlmostEqual(out.primary_value or 0.0, -5.934036, places=6)

    def test_reversed_subtraction_is_fixed(self) -> None:
        reversed_resp = json.dumps(
            {
                "verdict": "SOLVED",
                "expression": "(5087.6-4785.7)/4785.7*100",
                "scale": "percent",
                "reason": "x",
            }
        )
        llm = ScriptedLLM([reversed_resp])
        out = solve_case(make_case(), llm=llm, config=AgentConfig(level=1))
        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, -5.934036, places=6)
        self.assertIn(
            "enforce_temporal_order", [s.tool_name for s in out.execution_trace]
        )

    def test_difference_of_percent_cells_has_no_times_100(self) -> None:
        case = CaseInput(
            case_id="test_pp",
            question="What was the change in the risk-free interest rate between 2018 and 2019?",
            table=[["", "2019", "2018"], ["Risk-free interest rate", "2.0%", "1.2%"]],
            paragraphs=[],
        )
        resp = analyst_response(expression="(2.0-1.2)*100", scale="percent")
        out = solve_case(case, llm=ScriptedLLM([resp]), config=AgentConfig(level=1))
        self.assertEqual(out.verdict, Verdict.SOLVED)
        self.assertAlmostEqual(out.primary_value or 0.0, 0.8, places=6)
        self.assertIn(
            "percent_points_guardrail", [s.tool_name for s in out.execution_trace]
        )

    def test_missing_year_forces_abstain(self) -> None:
        case = make_case()
        case = case.model_copy(
            update={"question": "What was the percentage change in total emissions between 2017 and 2019?"}
        )
        llm = ScriptedLLM([analyst_response()])
        out = solve_case(case, llm=llm, config=AgentConfig(level=1))
        self.assertEqual(out.verdict, Verdict.ABSTAIN)
        self.assertGreaterEqual(out.usage.llm_calls, 1)


class TestEvaluatorAcceptance(unittest.TestCase):
    def test_real_dev_case_is_correct_and_not_anomalous(self) -> None:
        cases = {c.case_id: c for c in load_dataset(ROOT / "data" / "dev_set.json")}
        dev_001 = cases["dev_001"]

        llm = ScriptedLLM([analyst_response()])
        out = solve_case(dev_001.to_case_input(), llm=llm, config=AgentConfig(level=1))

        result = evaluate_single_case(dev_001, out)
        self.assertEqual(result.status, "CORRECT", result.reason)
        self.assertEqual(result.score, 1.0)
        self.assertFalse(result.telemetry_anomaly)

    def test_case_id_is_always_echoed(self) -> None:
        for cid in ("dev_001", "otro_id"):
            llm = ScriptedLLM([analyst_response()])
            out = solve_case(make_case(cid), llm=llm, config=AgentConfig(level=1))
            CaseOutput.model_validate(out.model_dump(mode="json"))
            self.assertEqual(out.case_id, cid)


if __name__ == "__main__":
    unittest.main()
