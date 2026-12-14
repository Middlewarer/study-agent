"""Local HTTP adapter."""

import argparse
import json
import sqlite3
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .agent import Agent
from .knowledge import KnowledgeBase
from .models import configured_model

STATIC = Path(__file__).with_name("static")
SEED = [
    ("Базы данных · Индексы", "Индекс ускоряет поиск строк по значениям столбцов. Индекс требует места на диске и замедляет INSERT, UPDATE и DELETE. Составной индекс содержит несколько столбцов; порядок столбцов влияет на поиск."),
    ("Linux · SSH", "SSH обеспечивает защищённое удалённое подключение. Команда ssh user@host подключает пользователя к серверу. Ключи SSH позволяют входить без передачи пароля. Закрытый ключ нельзя передавать другим людям."),
    ("Разработка · TDD", "TDD — разработка через тестирование. RED: написать тест нового поведения и увидеть его падение. GREEN: реализовать поведение и получить зелёный тест. REFACTOR: упростить код, сохраняя тесты зелёными. SDD фиксирует поведение в спецификации до реализации."),
]


class RequestError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def create_server(db_path, model=None, port=8080):
    knowledge = KnowledgeBase(db_path)
    model = model if model is not None else configured_model()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(8)

        def log_message(self, *args):
            pass  # Do not log questions, notes, provider responses, or secrets.

        def send_data(self, status, data, content_type="application/json; charset=utf-8"):
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8") if content_type.startswith("application/json") else data
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(raw)

        def check_origin(self):
            host = self.headers.get("Host", "")
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if host not in allowed or (self.headers.get("Origin") and self.headers["Origin"] != "http://" + host):
                raise RequestError(403, "Разрешены только локальные запросы из этого приложения")

        def read_object(self, expected):
            if self.headers.get_content_type() != "application/json":
                raise RequestError(415, "Нужен Content-Type application/json")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise RequestError(400, "Неверная длина запроса") from None
            if length > 65536:
                raise RequestError(413, "Запрос превышает 64 КиБ")
            if length <= 0 or self.headers.get("Transfer-Encoding"):
                raise RequestError(400, "Нужен JSON-объект с известной длиной")
            try:
                data = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeError):
                raise RequestError(400, "Неверный JSON") from None
            if not isinstance(data, dict) or set(data) != set(expected):
                raise RequestError(400, "Ожидаются поля: " + ", ".join(expected))
            return data

        def dispatch(self):
            try:
                self.check_origin()
                self.route()
            except RequestError as error:
                self.send_data(error.status, {"error": error.message})
            except ValueError as error:
                self.send_data(400, {"error": str(error)})
            except (sqlite3.Error, OSError):
                self.send_data(503, {"error": "Хранилище или локальный ресурс недоступны. Повторите попытку."})

        def route(self):
            path = urlsplit(self.path).path
            if self.command == "GET":
                if path == "/api/health":
                    return self.send_data(200, {"mode": model.mode, "version": "1.0"})
                if path == "/api/notes":
                    return self.send_data(200, knowledge.list_notes())
                assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
                if path in assets:
                    filename, mime = assets[path]
                    return self.send_data(200, (STATIC / filename).read_bytes(), mime + "; charset=utf-8")
            if self.command == "POST":
                if path == "/api/notes":
                    data = self.read_object(["title", "body"])
                    return self.send_data(201, knowledge.add(**data))
                if path == "/api/chat":
                    data = self.read_object(["question"])
                    if model.mode == "unconfigured":
                        raise RequestError(503, "Языковая модель не подключена. Настройте подключение и перезапустите приложение.")
                    return self.send_data(200, Agent(knowledge, model).answer(data["question"]))
            if self.command == "DELETE" and path.startswith("/api/notes/"):
                note_id = path.removeprefix("/api/notes/")
                if not note_id.isascii() or not note_id.isdigit() or len(note_id) > 10:
                    raise RequestError(400, "Неверный ID заметки")
                if not knowledge.delete(int(note_id)):
                    raise RequestError(404, "Заметка не найдена")
                return self.send_data(200, {"deleted": True})
            raise RequestError(404, "Маршрут не найден")

        do_GET = dispatch
        do_POST = dispatch
        do_DELETE = dispatch

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def seed_notes(knowledge):
    existing = {(n["title"], n["body"]) for n in knowledge.list_notes()}
    added = 0
    for title, body in SEED:
        if (title, body) not in existing:
            knowledge.add(title, body)
            added += 1
    return added


def main(argv=None):
    parser = argparse.ArgumentParser(description="StudyAgent — локальный помощник по конспектам")
    parser.add_argument("--db", default="study-agent.sqlite", help="Путь к SQLite")
    parser.add_argument("--port", type=int, default=8080, help="Локальный порт (0 — свободный)")
    parser.add_argument("--seed", action="store_true", help="Добавить учебные заметки")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Требовать подключение языковой модели")
    modes.add_argument("--demo", action="store_true", help="Явно включить тестовый поиск без нейросети")
    modes.add_argument("--local", action="store_true", help="Запустить локальную нейросеть из .runtime без API-ключа")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Порт должен быть от 0 до 65535")
    resources = ExitStack()
    try:
        if args.local:
            from .local_runtime import LocalRuntime
            model = resources.enter_context(LocalRuntime())
        else:
            model = configured_model(demo=args.demo, require_live=args.live)
        if args.seed:
            seed_notes(KnowledgeBase(args.db))
        server = create_server(args.db, model, args.port)
    except (ValueError, OSError, sqlite3.Error) as error:
        resources.close()
        if args.local:
            parser.error("Не удалось запустить локальный режим: " + str(error) +
                         ". Проверьте БД и порт. Пакет .runtime устанавливается командой "
                         "python tools/prepare_local_runtime.py (нужен интернет) или из артефакта local-model в GitHub Actions.")
        parser.error("Не удалось запустить: проверьте путь БД, порт и настройки модели. Для --live нужен STUDY_AGENT_API_KEY.")
    print(f"StudyAgent http://127.0.0.1:{server.server_port} mode={model.mode}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        resources.close()
