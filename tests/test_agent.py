import json
import tempfile
import unittest
from pathlib import Path

from study_agent.agent import Agent
from study_agent.knowledge import KnowledgeBase
from study_agent.models import DemoModel


def call(name="search_notes", arguments=None, call_id="call-1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments if arguments is not None else {"query": "индекс"})}}


def request(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def final(answer="По конспекту индекс ускоряет поиск.", source="1:1", quote="Индекс ускоряет поиск."):
    return {"role": "assistant", "content": json.dumps({"answer": answer, "citations": [{"source_id": source, "quote": quote}]}, ensure_ascii=False)}


class ScriptedModel:
    mode = "test"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.histories = []

    def complete(self, messages, timeout=8):
        self.histories.append(json.loads(json.dumps(messages)))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kb = KnowledgeBase(Path(self.tmp.name) / "notes.sqlite")
        self.kb.add("SQL", "Индекс ускоряет поиск.")

    def test_tool_loop_returns_verified_evidence(self):
        model = ScriptedModel(request(call()), final())
        result = Agent(self.kb, model).answer("Что такое индекс?")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"][0]["quote"], "Индекс ускоряет поиск.")
        self.assertEqual(result["citations"][0]["title"], "SQL")
        self.assertEqual(len(result["trace"]), 1)
        self.assertEqual(model.histories[1][-1]["role"], "tool")

    def test_demo_is_explicit_and_handles_no_matches(self):
        agent = Agent(self.kb, DemoModel())
        self.assertEqual(agent.answer("индекс")["mode"], "demo")
        empty = agent.answer("динозавры")
        self.assertEqual(empty["status"], "insufficient_evidence")
        self.assertEqual(empty["citations"], [])

    def test_hallucinated_source_quote_or_unretrieved_evidence_is_rejected(self):
        for reply in [final(source="999:1"), final(quote="Это придумано"), final(quote=""), final()]:
            model = ScriptedModel(request(call()), reply) if reply != final() else ScriptedModel(reply)
            result = Agent(self.kb, model).answer("индекс")
            self.assertEqual(result["status"], "insufficient_evidence")
            self.assertNotIn("По конспекту", result["answer"])

    def test_unknown_tool_and_bad_arguments_can_recover(self):
        for bad in [call("shell"), call(arguments={"query": 42}), call(arguments={"query": "индекс", "extra": True}), call(arguments=[]), call(arguments={"query": ""})]:
            model = ScriptedModel(request(bad), request(call(call_id="call-2")), final())
            result = Agent(self.kb, model).answer("индекс")
            self.assertEqual(result["status"], "answered")
            self.assertIn("error", json.loads(model.histories[1][-1]["content"]))
        self.assertEqual(len(self.kb.list_notes()), 1)

    def test_invalid_tool_json_is_recoverable(self):
        bad = call()
        bad["function"]["arguments"] = "{invalid"
        model = ScriptedModel(request(bad), request(call()), final())
        self.assertEqual(Agent(self.kb, model).answer("индекс")["status"], "answered")

    def test_tool_and_model_budgets_stop_loop(self):
        model = ScriptedModel(*[request(call()) for _ in range(10)])
        result = Agent(self.kb, model).answer("индекс")
        self.assertEqual(result["status"], "limit_reached")
        self.assertLessEqual(len(model.histories), 4)
        self.assertEqual(len(result["trace"]), 3)

    def test_counts_every_call_in_batch(self):
        model = ScriptedModel(request(*[call(call_id=str(i)) for i in range(4)]))
        result = Agent(self.kb, model).answer("индекс")
        self.assertEqual(result["status"], "limit_reached")
        self.assertLessEqual(len(result["trace"]), 3)

    def test_provider_error_does_not_leak_secrets(self):
        model = ScriptedModel(RuntimeError("secret-KEY provider-body"))
        result = Agent(self.kb, model).answer("индекс")
        self.assertEqual(result["status"], "provider_error")
        self.assertNotIn("secret", json.dumps(result))

    def test_bad_final_schema_is_rejected(self):
        for content in ["not-json", "[]", '{"answer":12}', '{"answer":"ok","citations":[null]}', '{"answer":"ok","citations":[]}']:
            model = ScriptedModel(request(call()), {"role": "assistant", "content": content})
            self.assertEqual(Agent(self.kb, model).answer("индекс")["status"], "insufficient_evidence")

    def test_empty_or_wrong_question(self):
        for question in [None, " ", 3, "x" * 2001]:
            with self.assertRaises(ValueError):
                Agent(self.kb, DemoModel()).answer(question)

    def test_queries_do_not_share_context(self):
        model = ScriptedModel(request(call()), final(), request(call()), final())
        agent = Agent(self.kb, model)
        agent.answer("первый индекс")
        agent.answer("второй индекс")
        self.assertEqual(len(model.histories[2]), 2)
        self.assertNotIn("первый", json.dumps(model.histories[2], ensure_ascii=False))

    def test_deadline_before_model_call(self):
        ticks = iter([0, 30])
        model = ScriptedModel()
        result = Agent(self.kb, model, clock=lambda: next(ticks)).answer("индекс")
        self.assertEqual(result["status"], "limit_reached")
        self.assertEqual(model.histories, [])

    def test_R02_late_provider_answer_is_discarded(self):
        ticks = iter([0, 0, 26])
        model = ScriptedModel(final())
        result = Agent(self.kb, model, clock=lambda: next(ticks)).answer("индекс")
        self.assertEqual(result["status"], "limit_reached")
        self.assertEqual(result["citations"], [])
        self.assertNotIn("По конспекту", result["answer"])


if __name__ == "__main__":
    unittest.main()
