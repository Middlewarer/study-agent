"""Bounded read-only agent and evidence checks."""


class Agent:
    def __init__(self, knowledge, model, *, max_steps=4, max_tools=3, budget_seconds=25, clock=None):
        self.knowledge = knowledge
        self.model = model

    def answer(self, question):
        raise NotImplementedError
