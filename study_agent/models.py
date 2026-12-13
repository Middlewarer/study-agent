"""Demo and Chat Completions model adapters."""

import json
import os
import urllib.request
from urllib.parse import urlsplit

SEARCH_TOOL = {"type": "function", "function": {
    "name": "search_notes", "description": "Search the student's local notes. Read-only.",
    "strict": True, "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Keywords in Russian or English"}},
        "required": ["query"], "additionalProperties": False},
}}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UnconfiguredModel:
    mode = "unconfigured"

    def complete(self, messages, timeout=8):
        raise RuntimeError("Языковая модель не подключена")


def configured_model(*, demo=False, require_live=False):
    if demo:
        return DemoModel()
    key = os.environ.get("STUDY_AGENT_API_KEY", "")
    if not key and not require_live:
        return UnconfiguredModel()
    return HTTPModel(key, os.environ.get("STUDY_AGENT_MODEL", "gpt-4.1-mini"),
                     os.environ.get("STUDY_AGENT_BASE_URL", "https://api.openai.com/v1"))


class DemoModel:
    mode = "demo"

    def complete(self, messages, timeout=8):
        if messages[-1]["role"] != "tool":
            question = messages[-1]["content"]
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "demo-search", "type": "function", "function": {
                    "name": "search_notes", "arguments": json.dumps({"query": question})}}]}
        results = json.loads(messages[-1]["content"]).get("results", [])
        if results:
            hit = results[0]
            answer = "В конспекте найден фрагмент: " + hit["excerpt"]
            citations = [{"source_id": hit["source_id"], "quote": hit["excerpt"]}]
        else:
            answer, citations = "В конспектах нет подходящих сведений.", []
        return {"role": "assistant", "content": json.dumps({"answer": answer, "citations": citations}, ensure_ascii=False)}


class HTTPModel:
    mode = "live"

    def __init__(self, api_key, model="gpt-4.1-mini", base_url="https://api.openai.com/v1", *, local=False):
        url = urlsplit(base_url)
        local_http = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        if not api_key or not model or (url.scheme != "https" and not local_http) or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Нужны ключ, модель и HTTPS base URL (HTTP только для localhost)")
        if local and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Локальная модель должна работать на loopback")
        self.mode = "local" if local else "live"
        self.request_timeout = 90 if local else 8
        self.budget_seconds = 180 if local else 25
        self.local = local
        self.api_key = api_key
        self.model = model
        self.base_url = base_url

    def complete(self, messages, timeout=8):
        payload = {"model": self.model, "messages": messages, "tools": [SEARCH_TOOL],
                   "tool_choice": "auto" if any(m["role"] == "tool" for m in messages) else "required",
                   "max_completion_tokens": 768 if self.local else 2048, "response_format": {"type": "json_object"}}
        if self.local:
            payload.pop("response_format")
            payload.update({"temperature": 0.1, "seed": 42, "parallel_tool_calls": False,
                            "chat_template_kwargs": {"enable_thinking": False}})
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"})
        handlers = [urllib.request.ProxyHandler({}), NoRedirect] if self.local else [NoRedirect]
        with urllib.request.build_opener(*handlers).open(req, timeout=timeout) as response:
            data = response.read(262145)
        if len(data) > 262144:
            raise ValueError("Ответ поставщика превысил лимит")
        message = json.loads(data)["choices"][0]["message"]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError("Неверный формат поставщика")
        return message
