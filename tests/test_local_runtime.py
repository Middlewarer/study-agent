import hashlib
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stderr
from unittest.mock import Mock, patch

from study_agent.local_runtime import LocalRuntime, load_package
from study_agent.models import HTTPModel, local_decision_request
from study_agent.web import main


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "llama-server").write_bytes(b"test-runtime")
        (self.root / "test.gguf").write_bytes(b"test-weights")
        self.manifest = {"executable": "llama-server", "model_file": "test.gguf", "model": "Qwen-test",
                         "files": {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                                   for name in ["llama-server", "test.gguf"]}}
        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_package_is_verified_and_paths_resolved(self):
        package = load_package(self.root)
        self.assertEqual(package["model_path"], self.root / "test.gguf")
        self.assertEqual(package["executable_path"], self.root / "llama-server")

    def test_R09_busy_port_never_attaches_to_another_server(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            with patch("subprocess.Popen") as spawn:
                with self.assertRaisesRegex(ValueError, "порт"):
                    LocalRuntime(self.root, port=port).__enter__()
            spawn.assert_not_called()

    def test_startup_timeout_closes_owned_process(self):
        process = Mock()
        process.poll.return_value = None
        with patch("subprocess.Popen", return_value=process), patch("time.monotonic", side_effect=[0, 121]):
            with self.assertRaisesRegex(ValueError, "не успела"):
                LocalRuntime(self.root, port=0).__enter__()
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=10)

    def test_R10_missing_local_package_reports_installation_command(self):
        error = io.StringIO()
        with patch("study_agent.local_runtime.LocalRuntime.__enter__", side_effect=ValueError("missing")), redirect_stderr(error):
            with self.assertRaises(SystemExit):
                main(["--local"])
        self.assertIn("prepare_local_runtime.py", error.getvalue())

    def test_absent_corrupt_and_escaping_packages_rejected(self):
        (self.root / "test.gguf").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            load_package(self.root)
        self.manifest["executable"] = "../outside.exe"
        self.write_manifest()
        with self.assertRaises(ValueError):
            load_package(self.root)
        with self.assertRaises(ValueError):
            load_package(self.root / "missing")

    def test_starts_model_and_closes_only_owned_process(self):
        process = Mock()
        process.poll.return_value = None
        response = Mock(status=200)
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=None)
        with patch("subprocess.Popen", return_value=process) as spawn, patch("urllib.request.OpenerDirector.open", return_value=response):
            with LocalRuntime(self.root, port=0) as model:
                self.assertEqual(model.mode, "local")
                self.assertIn("http://127.0.0.1:", model.base_url)
                self.assertIn("--jinja", spawn.call_args.args[0])
        process.terminate.assert_called_once()
        process.wait.assert_called()

    def test_local_adapter_has_cpu_budget_and_remote_local_flag_rejected(self):
        model = HTTPModel("local", "Qwen-test", "http://127.0.0.1:11435/v1", local=True)
        self.assertEqual(model.mode, "local")
        self.assertGreaterEqual(model.request_timeout, 60)
        self.assertGreaterEqual(model.budget_seconds, 120)
        with self.assertRaises(ValueError):
            HTTPModel("key", base_url="https://example.com/v1", local=True)

    def test_R06_local_tool_request_has_no_conflicting_json_grammar(self):
        response = Mock()
        response.read.return_value = b'{"choices":[{"message":{"role":"assistant","content":"{\\"action\\":\\"search_notes\\",\\"query\\":\\"index\\"}"}}]}'
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=None)
        model = HTTPModel("local", "Qwen-test", "http://127.0.0.1:11435/v1", local=True)
        with patch("urllib.request.OpenerDirector.open", return_value=response) as opened:
            reply = model.complete([{"role": "user", "content": "index"}], timeout=90)
        body = json.loads(opened.call_args.args[0].data)
        self.assertFalse("tools" in body and "response_format" in body)
        self.assertEqual(json.loads(reply["tool_calls"][0]["function"]["arguments"]), {"query": "index"})
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])

    def test_R08_exhausted_tool_budget_requires_neural_final_answer(self):
        messages = [{"role": "user", "content": "SSH"}] + [
            {"role": "tool", "content": json.dumps({"results": [], "query": "SSH"})}
            for _ in range(3)]
        request = local_decision_request(messages)
        schema = request["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["action"]["const"], "answer")
        self.assertEqual(schema["properties"]["citations"]["maxItems"], 0)
