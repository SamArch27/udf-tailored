# ---------------------------------------------------------------------
# A second, quicker differential check, without DuckDB: many small Python expressions and
# function bodies (expressions.txt), each turned into a UDF
#
#     def f(doc: str) -> str:
#         data = json.loads(doc); s = data[0]; t = data[1]
#         return str(<expression>)
#
# compiled with hipy.speculative.compile_typed(f, "list[str]") and called on a grid of string
# pairs. Each call is observed the way the DuckDB wrapper observes it -- was the CPython fallback
# requested, else was the result None, else the value, or did it raise -- and compared with what
# CPython gives for the same input. A requested fallback always passes: the wrapper would run
# CPython for that row. The count of fallbacks per case is printed, so a case that stopped being
# answered by compiled code is visible too.
#
#     python test/differential/expressions.py                  # every case in expressions.txt
#     python test/differential/expressions.py my_cases.txt 6   # other cases, 6 per C++ program
#
# Where run.py (the DuckDB harness) fuzzes documents against a few UDFs, this one sweeps
# language semantics: it is how the and/or, slice, repr, replace, integer-overflow and
# dict-order differences were found.
# ---------------------------------------------------------------------
import json
import os
import sys
import textwrap

import hipy
import hipy.compiler
import hipy.lib.builtins
import hipy.lib.json
import hipy.cppbackend as cppbackend
import hipy.intrinsics as intrinsics
from hipy.function import HLCFunction
from hipy.speculative import compile_typed, _exec_generated
from hipy.test_utils import not_constant

FALLBACK = "<fallback>"
STRINGS = ["", "a", "abc", "Hello World", "  pad  ", "a,b,,c", "aaa", "123", "-12", "12a", "it's", 'say "hi"',
           "back\\slash", "tab\there", "new\nline", "x\x7fy", "\x01", "é", "日本", "ß", "a b", "٣", "0", "+5", " 7 ",
           "1_000", "aXbXc", "ABC", "MiXed 9"]
SECOND = ["", "a", ",", "X", "abc", "b"]


def load_cases(path):
    text = "\n".join(l for l in open(path).read().split("\n") if not l.startswith("#"))
    return [c.strip("\n") for c in text.split("\n\n") if c.strip()]


def make_udf(i, case):
    """The Python function for a case (see expressions.txt for the two forms)."""
    prelude = f"def f{i}(doc: str) -> str:\n    data = json.loads(doc)\n    s = data[0]\n    t = data[1]\n"
    if "\n" in case or case.startswith("return "):
        src = prelude + textwrap.indent(case, "    ") + "\n"
    else:
        parts = case.split("; ")
        src = prelude + "".join(f"    {st}\n" for st in parts[:-1]) + f"    return str({parts[-1]})\n"
    g = {"json": json}
    _exec_generated(src, f"<expression-case:{i}>", g)
    return g[f"f{i}"]


def label(case):
    return " / ".join(l.strip() for l in case.split("\n"))[:100]


def run(cases, per_program=12, out=sys.stdout):
    """Returns [(case, [(doc, python, compiled)])] for the cases that differ from CPython."""
    # Each UDF is called in a loop over the inputs. compile_typed normally refuses a json.loads
    # inside a loop (a handle must not outlive the next parse); here no handle outlives its call.
    once = cppbackend.CPPBackend._runs_at_most_once
    cppbackend.CPPBackend._runs_at_most_once = lambda self, op: True
    try:
        return _run(cases, per_program, out)
    finally:
        cppbackend.CPPBackend._runs_at_most_once = once


def _run(cases, per_program, out):
    str_type = hipy.lib.builtins.str.__hipy_create_type__()
    docs = [json.dumps([a, b]) for a in STRINGS for b in SECOND]
    compiling = []
    for i, case in enumerate(cases):
        udf = make_udf(i, case)
        try:
            hipy.compiler.compile(compile_typed(udf, "list[str]"), [str_type], fallback=False, debug=False)
            compiling.append((i, case, udf))
        except Exception as ex:
            print(f"refused    {label(case)}  ({type(ex).__name__}: {str(ex)[:60]})", file=out, flush=True)
    failures = []
    for start in range(0, len(compiling), per_program):
        chunk = compiling[start:start + per_program]
        g = {"take_fallback": intrinsics.take_fallback, "take_null": intrinsics.take_null, "not_constant": not_constant}
        lines = []
        for i, case, udf in chunk:
            g[f"__typed{i}"] = compile_typed(udf, "list[str]")
            lines += [f"def __show{i}(a0):",
                      f"    try:",
                      f"        r = str(__typed{i}(a0))",
                      f"    except:",
                      f"        r = '<raised>'",
                      f"    fallback = take_fallback()",
                      f"    null = take_null()",
                      f"    if fallback:",
                      f"        return {FALLBACK!r}",
                      f"    if null:",
                      f"        return '<null>'",
                      f"    return r",
                      f""]
        lines.append("def __entry():")
        lines.append(f"    docs = not_constant({chr(10).join(docs)!r}).split('\\n')")
        for i, case, udf in chunk:
            lines.append(f"    for d in docs:")
            lines.append(f"        print(__show{i}(d).replace('\\n', '<NL>'))")
        _exec_generated("\n".join(lines) + "\n", f"<expression-program:{start}>", g)
        for i, case, udf in chunk:
            g[f"__show{i}"] = HLCFunction(g[f"__show{i}"])
        entry = HLCFunction(g["__entry"])
        try:
            module = hipy.compiler.compile(entry, fallback=False, debug=False)
            stdout, stderr, rc = cppbackend.run(entry.get_name(), module)
        except Exception as ex:
            # (found when generating C++, e.g. a builtin without a compiled form: one bad case
            # takes its program with it -- rerun those with per_program=1 to tell them apart)
            print(f"refused    {len(chunk)} cases, one of them at code generation ({type(ex).__name__}: {str(ex)[:80]}): "
                  + "; ".join(label(c)[:40] for _, c, _ in chunk), file=out, flush=True)
            continue
        if rc != 0 or stderr:
            failures += [(case, [("<program>", "", f"exit code {rc}: {stderr[:200]}")]) for _, case, _ in chunk]
            print(f"FAILED     program of {len(chunk)} cases, exit code {rc}: {stderr[:200]}", file=out, flush=True)
            continue
        got = stdout.split("\n")
        k = 0
        for i, case, udf in chunk:
            bad = []
            fallbacks = 0
            for d in docs:
                compiled = got[k]
                k += 1
                try:
                    r = udf(d)
                    python = "<null>" if r is None else str(r).replace("\n", "<NL>")
                except Exception:
                    python = "<raised>"
                if compiled == FALLBACK:
                    fallbacks += 1
                elif compiled != python:
                    bad.append((d, python, compiled))
            print(f"{'MISMATCH' if bad else 'ok      '}   {label(case)}  (fallbacks {fallbacks}/{len(docs)}"
                  + (f", {len(bad)} differ)" if bad else ")"), file=out, flush=True)
            for d, python, compiled in bad[:4]:
                print(f"      {d!r}: python={python!r} compiled={compiled!r}", file=out, flush=True)
            if bad:
                failures.append((case, bad))
    return failures


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "expressions.txt")
    failed = run(load_cases(path), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    print(f"{len(failed)} cases differ from CPython")
    sys.exit(1 if failed else 0)
