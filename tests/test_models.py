import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from study_agent.models import HTTPModel


class ProviderTests(unittest.TestCase):
    def test_real_http_request_and_tool_protocol(self):
        captured = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                captured["path"] = self.path
                captured["authorization"] = self.headers["Authorization"]
                captured["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = HTTPModel("test-key", "test-model", f"http://127.0.0.1:{server.server_port}/v1")
            result = model.complete([{"role": "user", "content": "индекс"}])
            self.assertEqual(result["content"], "ok")
            self.assertEqual(captured["path"], "/v1/chat/completions")
            self.assertEqual(captured["authorization"], "Bearer test-key")
            self.assertEqual(captured["body"]["tools"][0]["function"]["name"], "search_notes")
            self.assertEqual(captured["body"]["model"], "test-model")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_remote_plaintext_endpoint_and_empty_key_rejected(self):
        for key, base in [("", "https://example.com/v1"), ("key", "http://example.com/v1"), ("key", "file:///etc")]:
            with self.assertRaises(ValueError):
                HTTPModel(key, base_url=base)
