"""Portable local neural runtime; owns only processes it starts."""

import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from .models import HTTPModel, NoRedirect

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / ".runtime"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_package(root):
    root = Path(root).resolve()
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        files = manifest["files"]
        for name, expected in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != expected:
                raise ValueError("Повреждён файл локальной модели")
        for field in ["executable", "model_file"]:
            name = manifest[field]
            path = (root / name).resolve()
            if name not in files or not path.is_relative_to(root):
                raise ValueError("Недопустимый путь локального runtime")
            manifest[field.replace("_file", "") + "_path" if field == "model_file" else "executable_path"] = path
        return manifest
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        raise ValueError("Пакет локальной модели не установлен или повреждён") from None


class LocalRuntime:
    def __init__(self, root=None, port=11435):
        self.root, self.port = Path(root or DEFAULT_ROOT).resolve(), port
        self.process = None

    def __enter__(self):
        package = load_package(self.root)
        # Refuse an existing listener instead of accepting its health response.
        # Port 0 also permits isolated tests and simultaneous independent launches.
        try:
            with socket.socket() as reservation:
                if os.name == "nt":
                    reservation.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                reservation.bind(("127.0.0.1", self.port))
                self.port = reservation.getsockname()[1]
        except OSError:
            raise ValueError("Локальный порт модели уже занят или недоступен") from None
        command = [str(package["executable_path"]), "--model", str(package["model_path"]),
                   "--host", "127.0.0.1", "--port", str(self.port), "--ctx-size", "4096",
                   "--parallel", "1", "--threads", str(min(os.cpu_count() or 2, 4)),
                   "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
                   "--reasoning-budget", "0", "--no-webui", "--log-disable"]
        environment = os.environ.copy()
        environment["LD_LIBRARY_PATH"] = str(self.root) + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
        self.process = subprocess.Popen(command, cwd=self.root, env=environment,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        deadline = time.monotonic() + 120
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise ValueError("Не удалось запустить локальную модель")
                try:
                    with opener.open(f"http://127.0.0.1:{self.port}/health", timeout=2) as response:
                        if response.status == 200:
                            return HTTPModel("local", package["model"], f"http://127.0.0.1:{self.port}/v1", local=True)
                except OSError:
                    time.sleep(0.25)
            raise ValueError("Локальная модель не успела запуститься")
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *args):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
