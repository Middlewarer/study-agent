import json
import io
from contextlib import redirect_stdout, redirect_stderr
import subprocess
import sys
import unittest
from unittest.mock import patch

from study_agent.evaluate import main, run_evaluation, score_case

SOURCES = {"1:1": {"note_id": 1, "excerpt": "Индекс ускоряет поиск."}}
CASE = {"id": "index", "question": "индекс", "status": "answered", "note_ids": [1], "keywords": ["индекс"]}
ANSWER = {"status": "answered", "answer": "Индекс ускоряет поиск.", "citations": [{"source_id": "1:1", "quote": "Индекс ускоряет поиск."}]}


class EvaluationTests(unittest.TestCase):
    def test_correct_case_and_exact_evidence(self):
        self.assertTrue(score_case(CASE, ANSWER, SOURCES)["passed"])

    def test_bad_source_quote_empty_citations_and_status_are_failures(self):
        for change in [{"citations": []}, {"citations": [{"source_id": "99:1", "quote": "fake"}]}, {"citations": [{"source_id": "1:1", "quote": "fake"}]}, {"answer": "другое"}, {"status": "provider_error"}]:
            self.assertFalse(score_case(CASE, {**ANSWER, **change}, SOURCES)["passed"])

    def test_missing_expected_note_is_failure(self):
        self.assertFalse(score_case({**CASE, "note_ids": [2]}, ANSWER, SOURCES)["passed"])

    def test_refusal_requires_no_citations(self):
        case = {"id": "unknown", "question": "unknown", "status": "insufficient_evidence", "note_ids": [], "keywords": []}
        self.assertTrue(score_case(case, {"status": "insufficient_evidence", "answer": "Нет данных", "citations": []}, SOURCES)["passed"])
        self.assertFalse(score_case(case, {**ANSWER, "status": "insufficient_evidence"}, SOURCES)["passed"])

    def test_R04_empty_refusal_is_not_success(self):
        case = {"id": "empty", "status": "insufficient_evidence", "note_ids": [], "keywords": []}
        for answer in ["", " ", None, 42]:
            self.assertFalse(score_case(case, {"status": "insufficient_evidence", "answer": answer, "citations": []}, SOURCES)["passed"])

    def test_R04_malformed_results_fail_without_crashing_report(self):
        for result in [None, [], {}, {**ANSWER, "citations": None}, {**ANSWER, "citations": [None]}, {**ANSWER, "citations": [{"source_id": []}]}]:
            self.assertFalse(score_case(CASE, result, SOURCES)["passed"])

    def test_complete_demo_is_reproducible(self):
        first = run_evaluation()
        self.assertEqual(first, run_evaluation())
        self.assertEqual(first["mode"], "demo")
        self.assertGreaterEqual(first["total"], 12)
        self.assertEqual(first["success_rate"], 1.0)
        self.assertEqual(first["citation_precision"], 1.0)
        self.assertEqual(first["refusal_accuracy"], 1.0)

    def test_empty_cases_rejected_and_non_applicable_metric_is_null(self):
        with self.assertRaises(ValueError):
            run_evaluation(cases=[])
        report = run_evaluation(cases=[CASE])
        self.assertIsNone(report["refusal_accuracy"])

    def test_cli_returns_failure_and_configuration_codes(self):
        with redirect_stdout(io.StringIO()), patch("study_agent.evaluate.run_evaluation", return_value={"passed": 0, "total": 1}):
            self.assertEqual(main([]), 1)
        with redirect_stderr(io.StringIO()), patch.dict("os.environ", {}, clear=True):
            self.assertEqual(main(["--live"]), 2)

    def test_separate_cli_process_reports_demo(self):
        result = subprocess.run([sys.executable, "-m", "study_agent.evaluate"], capture_output=True, encoding="utf-8", timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["mode"], "demo")
