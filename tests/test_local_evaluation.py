import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from tools import verify_local_model


class LocalEvaluationTests(unittest.TestCase):
    def test_R11_matching_status_without_expected_evidence_is_a_failure(self):
        model = Mock(model="test", mode="local")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "results.json"
            with patch.object(verify_local_model, "LocalRuntime") as runtime, patch.object(
                verify_local_model.Agent, "answer", return_value={"status": "answered", "answer": "unrelated", "citations": []}
            ), patch("sys.argv", ["verify", "--output", str(target)]), redirect_stdout(io.StringIO()):
                runtime.return_value.__enter__.return_value = model
                self.assertEqual(verify_local_model.main(), 1)
            report = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(report["passed"], 0)
            self.assertTrue(all(not row["passed"] for row in report["scenarios"]))
