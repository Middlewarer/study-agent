import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from study_agent.agent import Agent
from study_agent.knowledge import KnowledgeBase
from study_agent.models import HTTPModel


class ProviderTests(unittest.TestCase):
    def test_full_http_tool_cycle_uses_model_selected_query(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(payload)
                if len(requests) == 1:
                    reply = {"role": "assistant", "content": None, "tool_calls": [{"id": "model-chose-query", "type": "function", "function": {"name": "search_notes", "arguments": json.dumps({"query": "индекс"})}}]}
                else:
                    hits = json.loads(payload["messages"][-1]["content"])["results"]
                    reply = {"role": "assistant", "content": json.dumps({"answer": "Нужная структура — индекс: он помогает находить строки быстрее.", "citations": [{"source_id": hits[0]["source_id"], "quote": "Индекс ускоряет поиск."}]})}
                body = json.dumps({"choices": [{"message": reply}]}).encode()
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
            with tempfile.TemporaryDirectory() as tmp:
                kb = KnowledgeBase(Path(tmp) / "notes.sqlite")
                kb.add("SQL", "Индекс ускоряет поиск.")
                model = HTTPModel("test-only", "test-protocol", f"http://127.0.0.1:{server.server_port}/v1")
                result = Agent(kb, model).answer("Зачем нужны дополнительные структуры хранения?")
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["mode"], "live")
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0]["tool_choice"], "required")
            self.assertEqual(requests[1]["tool_choice"], "auto")
            self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "model-chose-query")
            self.assertIn("индекс", result["answer"].casefold())
            self.assertNotEqual(result["answer"], result["citations"][0]["quote"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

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
