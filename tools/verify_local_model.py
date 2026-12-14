"""Run actual neural inference, preserving responses separately from unit tests."""

import argparse
import json
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from study_agent.agent import Agent
from study_agent.evaluate import score_case
from study_agent.knowledge import KnowledgeBase, fragments
from study_agent.local_runtime import LocalRuntime
from study_agent.web import seed_notes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=".runtime")
    parser.add_argument("--output", default="reports/local-model-results.json")
    args = parser.parse_args()
    scenarios = json.loads((ROOT / "evaluation/local-cases.json").read_text(encoding="utf-8"))
    report = {"kind": "real_neural_inference", "runtime": "llama.cpp", "scenarios": []}
    target = ROOT / args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LocalRuntime(ROOT / args.runtime, port=0) as model, tempfile.TemporaryDirectory() as tmp:
            report["model"] = model.model
            report["mode"] = model.mode
            kb = KnowledgeBase(Path(tmp) / "notes.sqlite")
            seed_notes(kb)
            sources = {f"{note['id']}:{chunk}": {"note_id": note["id"], "excerpt": excerpt}
                       for note in kb.list_notes() for chunk, excerpt in enumerate(fragments(note["body"]), 1)}
            complete = model.complete
            for case in scenarios:
                case_id, question, expected = case["id"], case["question"], case["status"]
                responses = []
                def recording(messages, timeout=90):
                    try:
                        response = complete(messages, timeout=timeout)
                    except urllib.error.HTTPError as error:
                        diagnostic = {"http_error": error.code, "body": error.read(8192).decode("utf-8", errors="replace")}
                        responses.append(diagnostic)
                        print(json.dumps(diagnostic, ensure_ascii=False), flush=True)
                        raise
                    responses.append(response)
                    return response
                model.complete = recording
                started = time.monotonic()
                result = Agent(kb, model).answer(question)
                assessment = score_case(case, result, sources)
                row = {"id": case_id, "question": question, "expected": expected,
                       "passed": assessment["passed"], "assessment": assessment,
                       "seconds": round(time.monotonic() - started, 2), "result": result,
                       "model_responses": responses}
                report["scenarios"].append(row)
                target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({"id": case_id, "status": result["status"], "seconds": row["seconds"]}), flush=True)
    except Exception as error:
        report["error"] = type(error).__name__ + ": " + str(error)
    report["passed"] = sum(row["passed"] for row in report["scenarios"])
    report["total"] = len(scenarios)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(json.dumps({"passed": report["passed"], "total": report["total"], "error": report.get("error")}), flush=True)
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
