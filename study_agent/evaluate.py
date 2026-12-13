"""Reproducible evaluation on a fixed, synthetic study corpus."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .agent import Agent
from .knowledge import KnowledgeBase, fragments
from .models import DemoModel, HTTPModel
from .web import SEED

CASES_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "cases.json"


def score_case(case, result, sources):
    result = result if isinstance(result, dict) else {}
    raw_citations = result.get("citations")
    citations = raw_citations if isinstance(raw_citations, list) else []
    correct = 0
    cited_ids = set()
    for citation in citations:
        if not isinstance(citation, dict) or not isinstance(citation.get("source_id"), str):
            continue
        source = sources.get(citation["source_id"])
        quote = citation.get("quote")
        if source and isinstance(quote, str) and quote.strip() and quote in source["excerpt"]:
            correct += 1
            cited_ids.add(source["note_id"])
    grounded = bool(citations) and correct == len(citations)
    expected_answer = case["status"] == "answered"
    status_ok = result.get("status") == case["status"]
    answer = result.get("answer", "")
    schema_ok = isinstance(raw_citations, list) and isinstance(answer, str) and bool(answer.strip())
    keywords_ok = schema_ok and all(word.casefold() in answer.casefold() for word in case["keywords"])
    source_ok = set(case["note_ids"]).issubset(cited_ids)
    passed = status_ok and keywords_ok and (grounded and source_ok if expected_answer else not citations)
    return {"id": case["id"], "passed": bool(passed), "status": result.get("status"),
            "expected_status": case["status"], "valid_citations": correct, "citations": len(citations)}


def run_evaluation(model=None, cases=None):
    model = model or DemoModel()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8")) if cases is None else cases
    if not cases:
        raise ValueError("Нужен непустой набор сценариев")
    with tempfile.TemporaryDirectory() as tmp:
        kb = KnowledgeBase(Path(tmp) / "evaluation.sqlite")
        for title, body in SEED:
            kb.add(title, body)
        sources = {f"{note['id']}:{chunk}": {"note_id": note["id"], "excerpt": excerpt}
                   for note in kb.list_notes() for chunk, excerpt in enumerate(fragments(note["body"]), 1)}
        results = [score_case(case, Agent(kb, model).answer(case["question"]), sources) for case in cases]
    citation_total = sum(r["citations"] for r in results)
    valid_total = sum(r["valid_citations"] for r in results)
    refusals = [r for r in results if r["expected_status"] == "insufficient_evidence"]
    passed = sum(r["passed"] for r in results)
    return {"mode": model.mode, "total": len(results), "passed": passed,
            "success_rate": passed / len(results),
            "citation_precision": valid_total / citation_total if citation_total else None,
            "refusal_accuracy": sum(r["passed"] for r in refusals) / len(refusals) if refusals else None,
            "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Оценка StudyAgent на фиксированных учебных примерах")
    parser.add_argument("--live", action="store_true", help="Платные запросы к настроенной LLM вместо demo")
    args = parser.parse_args(argv)
    try:
        model = HTTPModel(os.environ.get("STUDY_AGENT_API_KEY", ""),
            os.environ.get("STUDY_AGENT_MODEL", "gpt-4.1-mini"),
            os.environ.get("STUDY_AGENT_BASE_URL", "https://api.openai.com/v1")) if args.live else DemoModel()
        report = run_evaluation(model)
    except (ValueError, OSError):
        print("Не удалось запустить оценку: проверьте настройки модели и набор сценариев.", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
