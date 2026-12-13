"""Reproducible evaluation on a fixed, synthetic study corpus."""


def score_case(case, result, sources):
    raise NotImplementedError


def run_evaluation(model=None, cases=None):
    raise NotImplementedError


def main(argv=None):
    raise NotImplementedError
