import http.client
import io
from contextlib import redirect_stderr
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from study_agent.knowledge import KnowledgeBase
from study_agent.models import DemoModel
from study_agent.web import create_server, main, seed_notes


class WebTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "notes.sqlite"
        self.server = create_server(self.db_path, DemoModel(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def fetch(self, method, path, data=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        body = json.dumps(data).encode() if data is not None else None
        headers = headers if headers is not None else {"Content-Type": "application/json"}
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read().decode()
            return response.status, json.loads(raw) if response.getheader("Content-Type", "").startswith("application/json") else raw
        finally:
            connection.close()

    def test_create_list_chat_delete(self):
        status, note = self.fetch("POST", "/api/notes", {"title": "SQL", "body": "Индекс ускоряет поиск."})
        self.assertEqual(status, 201)
        self.assertEqual(self.fetch("GET", "/api/notes")[1], [note])
        status, reply = self.fetch("POST", "/api/chat", {"question": "индекс"})
        self.assertEqual(status, 200)
        self.assertEqual(reply["status"], "answered")
        self.assertEqual(reply["citations"][0]["source_id"], f"{note['id']}:1")
        self.assertEqual(self.fetch("DELETE", f"/api/notes/{note['id']}")[0], 200)
        self.assertEqual(self.fetch("DELETE", f"/api/notes/{note['id']}")[0], 404)

    def test_health_static_and_unknown_route(self):
        self.assertEqual(self.fetch("GET", "/api/health")[1]["mode"], "demo")
        for path, snippet in [("/", "StudyAgent"), ("/app.js", "textContent"), ("/style.css", "@media")]:
            status, body = self.fetch("GET", path)
            self.assertEqual(status, 200)
            self.assertIn(snippet, body)
        self.assertEqual(self.fetch("GET", "/../AGENTS.md")[0], 404)
        self.assertEqual(self.fetch("POST", "/unknown", {})[0], 404)

    def test_wrong_json_shapes_and_missing_fields(self):
        for data in [[], None, {"title": ""}, {"title": "x", "body": 2}, {"title": "x", "body": "y", "extra": True}]:
            with self.subTest(data=data):
                self.assertEqual(self.fetch("POST", "/api/notes", data)[0], 400)
        for data in [{}, {"question": " "}, {"question": "x", "extra": True}]:
            self.assertEqual(self.fetch("POST", "/api/chat", data)[0], 400)

    def test_rejects_bad_json_content_type_and_size(self):
        self.assertEqual(self.fetch("POST", "/api/chat", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.fetch("POST", "/api/chat", {"question": "x" * 66000})[0], 413)
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request("POST", "/api/chat", b"{invalid", {"Content-Type": "application/json"})
            self.assertEqual(conn.getresponse().status, 400)
        finally:
            conn.close()

    def test_cross_origin_and_rebinding_blocked(self):
        self.assertEqual(self.fetch("POST", "/api/chat", {"question": "index"}, {"Content-Type": "application/json", "Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.fetch("GET", "/api/notes", headers={"Host": "evil.example"})[0], 403)

    def test_same_origin_and_empty_database(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        status, result = self.fetch("POST", "/api/chat", {"question": "индекс"}, {"Content-Type": "application/json", "Origin": origin})
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_html_is_kept_as_data_and_ui_has_no_html_sink(self):
        text = '<img src=x onerror="alert(1)"> индекс'
        self.fetch("POST", "/api/notes", {"title": "test", "body": text})
        self.assertEqual(self.fetch("GET", "/api/notes")[1][0]["body"], text)
        script = self.fetch("GET", "/app.js")[1]
        self.assertNotIn("innerHTML", script)
        self.assertNotIn("insertAdjacentHTML", script)

    def test_storage_error_is_sanitized(self):
        import sqlite3
        with patch.object(KnowledgeBase, "list_notes", side_effect=sqlite3.OperationalError("secret path")):
            status, result = self.fetch("GET", "/api/notes")
        self.assertEqual(status, 503)
        self.assertNotIn("secret", json.dumps(result))

    def test_seed_is_idempotent(self):
        kb = KnowledgeBase(self.db_path)
        self.assertEqual(seed_notes(kb), 3)
        self.assertEqual(seed_notes(kb), 0)
        self.assertEqual(len(kb.list_notes()), 3)


class LaunchTests(unittest.TestCase):
    def test_live_without_key_exits_with_useful_message(self):
        with redirect_stderr(io.StringIO()), patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as error:
                main(["--live"])
        self.assertEqual(error.exception.code, 2)

    def test_separate_process_serves_local_application(self):
        with tempfile.TemporaryDirectory() as tmp:
            process = subprocess.Popen([sys.executable, "-u", "-m", "study_agent", "--demo", "--db", str(Path(tmp) / "demo.sqlite"), "--port", "0", "--seed"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
            try:
                lines = queue.Queue()
                threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
                line = lines.get(timeout=8)
                self.assertIn("http://127.0.0.1:", line)
                port = int(line.split("http://127.0.0.1:")[1].split()[0].strip("/"))
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/api/notes")
                    self.assertEqual(len(json.loads(conn.getresponse().read())), 3)
                finally:
                    conn.close()
            finally:
                process.terminate()
                process.communicate(timeout=5)
