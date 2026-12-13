"""Standard-library line coverage for application modules, including HTTP threads.

This is a line-event metric, not branch or browser JavaScript coverage.
Subprocess execution is not merged into this report.
"""

import dis
import json
import os
import sys
import threading
import trace
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def executable_lines(code):
    lines = {line for _, line in dis.findlinestarts(code) if isinstance(line, int) and line > 0}
    for child in code.co_consts:
        if isinstance(child, types.CodeType):
            lines |= executable_lines(child)
    return lines


def main():
    sys.path.insert(0, str(ROOT))
    tracer = trace.Trace(count=True, trace=False, ignoredirs=[sys.prefix, sys.exec_prefix])
    threading.settrace(tracer.globaltrace)

    def run():
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
        return unittest.TextTestRunner(verbosity=0).run(suite)

    try:
        result = tracer.runfunc(run)
    finally:
        threading.settrace(None)
    counts = tracer.results().counts
    rows = []
    for path in sorted((ROOT / "study_agent").glob("*.py")):
        executable = executable_lines(compile(path.read_text(encoding="utf-8"), str(path), "exec"))
        visited = {line for (filename, line), count in counts.items()
                   if count and os.path.normcase(os.path.abspath(filename)) == os.path.normcase(str(path))}
        hit = executable & visited
        rows.append({"file": str(path.relative_to(ROOT)).replace("\\", "/"), "covered": len(hit),
                     "total": len(executable), "missing": sorted(executable - visited)})
    total = sum(row["total"] for row in rows)
    covered = sum(row["covered"] for row in rows)
    percentage = 100 * covered / total if total else 0
    report = {"metric": "stdlib trace Python line events", "covered": covered,
              "total": total, "percent": round(percentage, 2), "tests": result.testsRun,
              "test_failures": len(result.failures), "test_errors": len(result.errors), "files": rows,
              "limitations": "No branch coverage, JavaScript, or subprocess coverage. trace counts HTTP threads."}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() and percentage >= 85 else 1


if __name__ == "__main__":
    raise SystemExit(main())
