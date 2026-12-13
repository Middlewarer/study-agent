import tempfile
import unittest
from pathlib import Path

from study_agent.knowledge import KnowledgeBase


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "notes.sqlite"
        self.kb = KnowledgeBase(self.path)

    def test_persists_after_reopen_and_initialization(self):
        note = self.kb.add(" SQL ", " Индекс ускоряет поиск. ")
        self.assertEqual(note["title"], "SQL")
        self.assertEqual(KnowledgeBase(self.path).list_notes(), [note])

    def test_duplicate_is_atomic(self):
        self.kb.add("SQL", "Индекс")
        with self.assertRaises(ValueError):
            self.kb.add("SQL", "Индекс")
        self.assertEqual(len(self.kb.list_notes()), 1)

    def test_validates_input_without_partial_write(self):
        for title, body in [(" ", "x"), ("x", ""), ("x" * 101, "x"), ("x", "x" * 12001), (None, "x"), ("x", 4)]:
            with self.subTest(title=repr(title)[:20], body=repr(body)[:20]):
                with self.assertRaises(ValueError):
                    self.kb.add(title, body)
        self.assertEqual(self.kb.list_notes(), [])

    def test_casefold_yo_and_search_source(self):
        self.kb.add("Лекция", "Ёмкость памяти. Индекс ускоряет поиск.")
        result = self.kb.search("Что такое ИНДЕКС и емкость?")
        self.assertEqual(result[0]["source_id"], "1:1")
        self.assertIn("Индекс", result[0]["excerpt"])

    def test_search_empty_unknown_and_stop_words(self):
        self.kb.add("SQL", "Индекс ускоряет поиск")
        for query in ["", " ", "что и как", "динозавр", "' OR 1=1 --"]:
            self.assertEqual(self.kb.search(query), [])
        self.assertEqual(len(self.kb.list_notes()), 1)

    def test_finds_later_fragment(self):
        self.kb.add("SQL", "а" * 600 + "Индекс ускоряет поиск")
        result = self.kb.search("индекс")
        self.assertEqual(result[0]["source_id"], "1:2")
        self.assertLessEqual(len(result[0]["excerpt"]), 600)

    def test_R01_word_crossing_fragment_boundary_is_found(self):
        self.kb.add("SQL", "x " * 298 + "индекс ускоряет поиск")
        result = self.kb.search("индекс")
        self.assertEqual(len(result), 1)
        self.assertIn("индекс", result[0]["excerpt"])

    def test_ranking_ties_limits_and_english(self):
        for title, text in [("A", "Python syntax"), ("B", "Python tests syntax"), ("C", "Python"), ("D", "Python")]:
            self.kb.add(title, text)
        result = self.kb.search("PYTHON tests")
        self.assertEqual([x["note_id"] for x in result], [2, 1, 3])
        self.assertEqual(len(self.kb.search("python", limit=1)), 1)

    def test_delete_is_idempotent_and_does_not_reuse_ids(self):
        first = self.kb.add("SQL", "Индекс")
        self.assertTrue(self.kb.delete(first["id"]))
        self.assertFalse(self.kb.delete(first["id"]))
        second = self.kb.add("SQL", "Индекс")
        self.assertGreater(second["id"], first["id"])

    def test_capacity(self):
        for i in range(200):
            self.kb.add(str(i), "текст")
        with self.assertRaises(ValueError):
            self.kb.add("overflow", "text")
        self.assertEqual(len(self.kb.list_notes()), 200)


if __name__ == "__main__":
    unittest.main()
