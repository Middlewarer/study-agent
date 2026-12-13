"""Persistent local notes and deterministic lexical retrieval."""


class KnowledgeBase:
    def __init__(self, path):
        self.path = path

    def add(self, title, body):
        raise NotImplementedError

    def list_notes(self):
        raise NotImplementedError

    def delete(self, note_id):
        raise NotImplementedError

    def search(self, query, limit=3):
        raise NotImplementedError
