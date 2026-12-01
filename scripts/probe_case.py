"""
Sondeo rápido de un caso (o N primeros casos) SIN levantar el servidor.

Útil para medir latencia real, tamaño de prompts y calidad del agente antes de
consumir una corrida completa con `scripts/run_local_eval.py`.

Uso:
    python scripts/probe_case.py --case dev_001 --level 1
    python scripts/probe_case.py --limit 3 --level 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent import AgentConfig, solve_case  # noqa: E402
from src.evaluator import evaluate_single_case, load_dataset  # noqa: E402
from src.llm import build_llm  # noqa: E402
from src.schemas import CaseOutput  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=str, default=None, help="case_id a sondear")
    parser.add_argument("--limit", type=int, default=1, help="cantidad de casos")
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--show-trace", action="store_true")
    args = parser.parse_args()

    cases = load_dataset(ROOT_DIR / "data" / "dev_set.json")
    if args.case:
        cases = [c for c in cases if c.case_id == args.case]
        if not cases:
            print(f"[ERROR] no existe el caso {args.case}")
            return 1
    else:
        cases = cases[: args.limit]

    llm = build_llm()
    cfg = AgentConfig.from_env()
    cfg.level = args.level
    if args.level < 3:
        cfg.use_investigator = args.level >= 2

    print(f"backend={llm.name} level={cfg.level} budget={cfg.case_time_budget_s}s\n")

    scores = 0.0
    for case in cases:
        started = time.perf_counter()
        output = solve_case(case.to_case_input(), llm=llm, config=cfg)
        elapsed = time.perf_counter() - started
        CaseOutput.model_validate(output.model_dump(mode="json"))
        result = evaluate_single_case(case, output)

        print(
            f"{case.case_id}  {result.status:24s}  score={result.score:+.1f}  "
            f"{elapsed:6.1f}s  tokens={output.usage.total_tokens:5d}  "
            f"calls={output.usage.llm_calls}"
        )
        print(f"    expected : {case.ground_truth.verdict.value} "
              f"{case.ground_truth.primary_value} {case.ground_truth.scale}")
        print(f"    predicted: {output.verdict.value} {output.primary_value} "
              f"{output.scale}")
        print(f"    derivation: {output.derivation}")
        scores += result.score
        if args.show_trace:
            for step in output.execution_trace:
                print(f"      [{step.step_index}] {step.tool_name}: "
                      f"{str(step.tool_output)[:160]}")
        print()

    print(f"TOTAL: {scores:+.1f} pts sobre {len(cases)} casos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
