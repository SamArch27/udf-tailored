import hipy
from hipy.value import ValueHolder


@hipy.raw
def not_constant(value, _context=None):
    if _context is None:
        # Called as plain, untraced Python rather than during HiPy's
        # tracing/compilation. This happens when HiPy's runtime error
        # fallback re-executes an entry point's original, uncompiled
        # source after a compiled call failed with no enclosing
        # try/except: that source may itself call not_constant(...), and
        # there's no tracing context at that point to make anything
        # "abstract" against. Plain Python already treats every value as
        # fully dynamic, so the correct behavior here is just to pass the
        # value through unchanged.
        return value
    return value.as_abstract(_context)


# ---------------------------------------------------------------------
# Testing a UDF compiled with hipy.speculative.compile_typed outside DuckDB: call it from a compiled
# program and observe it the way the DuckDB wrapper does -- was the CPython fallback requested,
# else was the result None, else the value (or did the call raise) -- and compare with what
# CPython computes for the cases that do not fall back.
# ---------------------------------------------------------------------
FALLBACK = "<fallback>"
_typed_test_ids = __import__("itertools").count()


def observe_typed(udf, shape, cases):
    """Compiles `udf` for `shape`, calls it on every argument tuple in `cases` from a compiled
    program, and returns one line per case: "<fallback>", "<null>", "<raised>" or the value."""
    from hipy.speculative import compile_typed, compile_dumps_typed
    if isinstance(shape, dict):         # {"dumps": t}: a UDF that only serializes (compile_dumps_typed)
        return observe_typed_fn(compile_dumps_typed(udf, shape["dumps"]), cases)
    return observe_typed_fn(compile_typed(udf, shape), cases)


def observe_typed_fn(typed, cases):
    """observe_typed for an already built flag-protocol function (compile_typed / compile_shaped)."""
    import hipy.compiler
    import hipy.cppbackend as cppbackend
    import hipy.intrinsics as intrinsics
    from hipy.function import HLCFunction
    from hipy.speculative import _exec_generated
    uid = next(_typed_test_ids)
    n = len(cases[0])
    params = ", ".join(f"a{i}" for i in range(n))
    lines = [
        f"def __show{uid}({params}):",
        f"    try:",
        f"        r = str(__typed({params}))",
        f"    except:",
        f"        r = '<raised>'",
        f"    fallback = take_fallback()",
        f"    null = take_null()",
        f"    if fallback:",
        f"        return {FALLBACK!r}",
        f"    if null:",
        f"        return '<null>'",
        f"    return r",
        f"",
        f"def __entry{uid}():",
    ]
    for args in cases:
        lines.append(f"    print(__show{uid}({', '.join(f'not_constant({a!r})' for a in args)}))")
    g = {"__typed": typed, "take_fallback": intrinsics.take_fallback, "take_null": intrinsics.take_null,
         "not_constant": not_constant}
    _exec_generated("\n".join(lines) + "\n", f"<typed-test:{uid}>", g)
    g[f"__show{uid}"] = HLCFunction(g[f"__show{uid}"])
    entry = HLCFunction(g[f"__entry{uid}"])
    module = hipy.compiler.compile(entry, fallback=False, debug=False)
    out, err, rc = cppbackend.run(entry.get_name(), module)
    assert rc == 0 and not err, (rc, err, out)
    return out.split("\n")[:len(cases)]


def expected_typed(udf, cases, falls_back):
    """What the wrapper must see: the fallback for the cases flagged in `falls_back`, else what
    CPython computes."""
    lines = []
    for args, fb in zip(cases, falls_back):
        if fb:
            lines.append(FALLBACK)
            continue
        try:
            r = udf(*args)
        except Exception:
            lines.append("<raised>")
            continue
        lines.append("<null>" if r is None else str(r))
    return lines


def check_typed(udf, shape, table):
    """table: [(args tuple, falls back?)]. Asserts the compiled UDF answers every case the way
    CPython does, and requests the fallback exactly for the cases marked to."""
    cases = [args for args, _ in table]
    got = observe_typed(udf, shape, cases)
    want = expected_typed(udf, cases, [fb for _, fb in table])
    assert got == want, "\n".join(f"{c!r}: got {g!r}, want {w!r}" for c, g, w in zip(cases, got, want) if g != w)


def same_as_python_annotated(fn, dumps="list[str]"):
    """Runs a no-argument compiled test function (hipy.compiled_function) as plain Python and
    compiled with its json.dumps calls annotated (hipy.speculative.compile_dumps_typed: plain
    json.dumps does not compile), and compares what the two print."""
    import contextlib, io
    import hipy.interpreter
    from hipy.speculative import compile_dumps_typed
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn.pyfunc()
    hipy.interpreter.check_prints(compile_dumps_typed(fn.pyfunc, dumps), out.getvalue(), debug=False)
