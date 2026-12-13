"""Persistent local notes and deterministic lexical retrieval."""

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

STOP_WORDS = frozenset("что как это для или при такое такая the and what how does are with from".split())


def terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))
            if len(word) >= 3 and word not in STOP_WORDS}


def clean_text(value: str, maximum: int, label: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum:
        raise ValueError(f"{label}: нужно от 1 до {maximum} символов")
    return value.strip()


def fragments(body: str):
    start = 0
    while start < len(body):
        end = min(start + 600, len(body))
        if end < len(body) and body[end - 1].isalnum() and body[end].isalnum():
            boundaries = [m.end() for m in re.finditer(r"\s+", body[start:end])]
            if boundaries:
                end = start + boundaries[-1]
        yield body[start:end]
        start = end


class KnowledgeBase:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL, body TEXT NOT NULL,
                UNIQUE(title, body))""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, title: str, body: str) -> dict:
        title = clean_text(title, 100, "Заголовок")
        body = clean_text(body, 12000, "Текст")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT count(*) FROM notes").fetchone()[0] >= 200:
                raise ValueError("Лимит: 200 заметок")
            try:
                cursor = db.execute("INSERT INTO notes(title, body) VALUES (?, ?)", (title, body))
            except sqlite3.IntegrityError:
                raise ValueError("Такая заметка уже существует") from None
            return {"id": cursor.lastrowid, "title": title, "body": body}

    def list_notes(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT id, title, body FROM notes ORDER BY id")]

    def delete(self, note_id: int) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM notes WHERE id = ?", (note_id,)).rowcount > 0

    def search(self, query: str, limit: int = 3) -> list[dict]:
        if not isinstance(query, str) or type(limit) is not int or not 1 <= limit <= 3:
            raise ValueError("Поиск: строковый запрос и лимит 1–3")
        wanted = terms(query)
        if not wanted:
            return []
        matches = []
        for note in self.list_notes():
            for chunk, excerpt in enumerate(fragments(note["body"]), 1):
                score = len(wanted & terms(note["title"] + " " + excerpt))
                if score:
                    matches.append((score, note["id"], chunk, {
                        "source_id": f"{note['id']}:{chunk}", "note_id": note["id"],
                        "title": note["title"], "excerpt": excerpt,
                    }))
        matches.sort(key=lambda hit: (-hit[0], hit[1], hit[2]))
        return [hit[3] for hit in matches[:limit]]
