"""Demo and Chat Completions model adapters."""


class DemoModel:
    mode = "demo"

    def complete(self, messages, timeout=8):
        raise NotImplementedError


class HTTPModel:
    mode = "live"

    def __init__(self, api_key, model="gpt-4.1-mini", base_url="https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url

    def complete(self, messages, timeout=8):
        raise NotImplementedError
