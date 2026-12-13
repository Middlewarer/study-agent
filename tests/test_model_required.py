import http.client
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from study_agent.models import HTTPModel
from study_agent.web import create_server, main


class ModelRequiredTests(unittest.TestCase):
    def test_default_without_settings_has_no_ai_and_rejects_chat(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            server = create_server(Path(tmp) / "notes.sqlite", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def fetch(method, path, body=None):
                    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        conn.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        return response.status, json.loads(response.read())
                    finally:
                        conn.close()
                self.assertEqual(fetch("GET", "/api/health")[1]["mode"], "unconfigured")
                status, result = fetch("POST", "/api/chat", {"question": "индекс"})
                self.assertEqual(status, 503)
                self.assertIn("модель", result["error"].casefold())
                self.assertEqual(fetch("GET", "/api/notes")[0], 200)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

    def test_default_with_settings_uses_real_http_model(self):
        server = Mock(server_port=8080)
        server.serve_forever.side_effect = KeyboardInterrupt
        with patch.dict("os.environ", {"STUDY_AGENT_API_KEY": "test-local-placeholder"}, clear=True), patch("study_agent.web.create_server", return_value=server) as factory, redirect_stdout(io.StringIO()):
            main([])
        self.assertIsInstance(factory.call_args.args[1], HTTPModel)
        server.server_close.assert_called_once()

    def test_demo_requires_explicit_flag(self):
        server = Mock(server_port=8080)
        server.serve_forever.side_effect = KeyboardInterrupt
        with patch.dict("os.environ", {}, clear=True), patch("study_agent.web.create_server", return_value=server) as factory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main(["--demo"])
        self.assertEqual(factory.call_args.args[1].mode, "demo")

    def test_demo_and_live_cannot_be_requested_together(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            main(["--demo", "--live"])
        self.assertEqual(result.exception.code, 2)
