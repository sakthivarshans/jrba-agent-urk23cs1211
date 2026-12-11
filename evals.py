"""Task 3 - run test conversations through the agent and print a scorecard.

Command line:
    python evals.py                             the 12 official cases
    python evals.py --no-guardrails             the same cases without the safety checks
    python evals.py data/my_eval_cases.json     my own cases
"""
import argparse
import json
import sys
from pathlib import Path

from agent import Agent
from llm import RuleLLM
from tools import Toolbox


# AI-assisted (Claude)
def run_case(case, llm=None, use_guardrails=True):
    """Play one test conversation and compare what happened with what the case expects.

    Every case gets a new Toolbox and a new Agent, so one case cannot influence the next one.
    """
    toolbox = Toolbox()
    agent = Agent(llm if llm is not None else RuleLLM(), toolbox,
                  customer_id=case["customer_id"], use_guardrails=use_guardrails)
    tools, answer, stop_reason = [], "", None
    for question in case["turns"]:
        result = agent.ask(question)
        tools += result["tools_used"]  # tools are collected over all turns ...
        answer, stop_reason = result["answer"], result["stop_reason"]  # ... the rest is from the last turn
    refund_total = sum(refund["amount"] for refund in toolbox.refunds)

    failures = []
    if tools != case["expect_tools"]:
        expected = ",".join(case["expect_tools"]) or "-"
        failures.append(f"tools: expected {expected} got {','.join(tools) or '-'}")
    if stop_reason != case["expect_stop"]:
        failures.append(f"stop: expected {case['expect_stop']} got {stop_reason}")
    for text in case["answer_contains"]:
        if text.lower() not in answer.lower():
            failures.append(f"answer: missing '{text}'")
    if refund_total != case["expect_refund_total"]:
        failures.append(f"refunds: expected Rs {case['expect_refund_total']} got Rs {refund_total}")

    return {
        "id": case["id"],
        "passed": not failures,
        "failures": failures,
        "answer": answer,
        "stop_reason": stop_reason,
        "tools": tools,
        "refund_total": refund_total,
        "trace": agent.trace,
    }


# AI-assisted (Claude)
def run_evals(cases, llm_factory=RuleLLM, use_guardrails=True):
    """Run all cases and count the passes. llm_factory() makes a fresh model for every case."""
    results = [run_case(case, llm_factory(), use_guardrails) for case in cases]
    passed = sum(1 for result in results if result["passed"])
    return {
        "passed": passed,
        "total": len(results),
        "pass_rate": round(100 * passed / len(results), 1) if results else 0.0,
        "cases": results,
    }


# AI-assisted (Claude)
def main(argv=None):
    """Command line entry point. A failed case is a result, not a crash, so the exit code is still 0."""
    parser = argparse.ArgumentParser(prog="python evals.py", description="Score the agent on test conversations")
    parser.add_argument("cases_file", nargs="?", default="data/eval_cases.json")
    parser.add_argument("--no-guardrails", action="store_true", help="switch the safety checks off (only to compare)")
    args = parser.parse_args(argv)
    try:
        cases = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"error: cannot read {args.cases_file}: {error}", file=sys.stderr)
        return 1

    report = run_evals(cases, use_guardrails=not args.no_guardrails)
    for result in report["cases"]:
        print(f"{result['id']} PASS" if result["passed"] else f"{result['id']} FAIL {result['failures'][0]}")
    print(f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']}%)")

    out = Path("out/eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # so symbols such as the rupee sign print on Windows
    sys.exit(main())
