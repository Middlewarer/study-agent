"""Portable local neural runtime; owns only processes it starts."""


def load_package(root):
    raise NotImplementedError


class LocalRuntime:
    def __init__(self, root=None, port=11435):
        self.root, self.port = root, port

    def __enter__(self):
        raise NotImplementedError

    def __exit__(self, *args):
        raise NotImplementedError
