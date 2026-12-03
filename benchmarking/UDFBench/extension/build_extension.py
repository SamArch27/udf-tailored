#!/usr/bin/env python3
"""Builds hipy_udfbench.duckdb_extension: every UDFBench scalar UDF, compiled by HiPy in several
variants, as one loadable DuckDB extension.

    python benchmarking/UDFBench/extension/build_extension.py --udfbench <UDFBench repo> \\
        [--out build-ext] [--predictions predictions.json] [--udf jsort --udf clean ...]

For each scalar UDF UDFBench's DuckDB harness registers (engines/duckdb/queries/exec.py), taken
from its own source (engines/duckdb/udfs/scalar/<name>.py, only the unused `self` dropped), and
for QURE's and Zillow's UDFs (suites.py), this compiles the variants below from the UDF's hints.
The hints come from hipy/hints: the AST extractor lists what in the
UDF a hint can be about (json.loads / json.dumps calls, string arguments, constant sets, dicts
and regexes), the hint predictor (--predictions, standing in for the LLM) predicts them, and the
hints that fail validation are dropped; the manifest's notes say which and why.

The variants (--variant-set progressive, the default) are cumulative steps; each adds one
optimization to the one before:

    <name>_hipy         every added optimization off, no prediction; a UDF that cannot be compiled
                        without its JSON type hands every row to CPython (the fallback flag)
    <name>_t_guard      + type specialization: the predicted JSON types, guarded       type
                        (compile_typed_multi)                                          specialization
    <name>_t_unbox      + object unboxing
    <name>_t_copy       + copy elision
    <name>_t_pipe       + operator pipelining
    <name>_s_guard      + shape guards: the predicted shapes' guards, the fast path    shape
                        on the plain string                                            specialization
    <name>_s_fold       + constant folding of the shape's layout (compile_shaped)
    <name>_x_phf        + perfect hash specialization of every hinted table            structure
    <name>_x_bloom      + a Bloom filter in front of a large set                       specialization
    <name>_x_simd       + SIMD/vectorization: lookups probed in batches
    <name>_x_hotcold    + hot-cold key separation: the predicted hot keys in a tier
                        of their own, where the cost model says so
    <name>_x_regex      + regex compilation
    <name>_x_tries      + suffix tries
    <name>_tailored     everything (the same code as the UDF's last step)

The hash-table passes (perfect hashing, Bloom filters, hot-cold tiers, batched probing) apply
only to a UDF with a structure hint (predicted hot keys); one without keeps its constant sets
and dicts as ordinary hash tables, in every variant.

A UDF has one kind of hint (or none), so a step of another kind leaves its code unchanged: its
progression is the steps that change it (the unboxing, copy elision and pipelining steps then
being one "general passes" step for a UDF without a type).

With --variant-set sweep, only _hipy and _tailored (and, for a UDF with a shape or hot-key hint,
_nohint: _tailored without that hint), for the hint-correctness sweep (paper_experiments.py).

Every variant is built for every UDF (a step a UDF has no hint for is the same code as the step
before), so that rewriting a query to one variant never leaves a UDF on CPython.

UDFBench's own name (<name>, e.g. jsort) stays CPython: run_queries.py registers the original
Python UDFs exactly as UDFBench does, so a query runs on CPython as written and on a compiled
variant once its function names are rewritten. Every compiled variant follows the flag protocol:
a row it cannot answer exactly (see builtin_commons.h's "fallback requested" flag) is answered by
the original Python UDF, in-process; hipy_fallbacks() counts them.

A UDF HiPy cannot compile, or whose types the DuckDB wrapper cannot carry, is skipped (listed at
the end) and stays CPython-only.

The extension is built against the vendored DuckDB (cppbackend/duckdb.hpp, v1.5.5), or with
--duckdb-src / --duckdb-version against a DuckDB source tree (v2.0.0), and must be loaded into
exactly that version: Python's duckdb==1.5.5 (or that version's), imported with its symbols global (see
run_queries.py), with allow_unsigned_extensions.
"""
import argparse
import inspect
import ast
import json
import linecache
import os
import re
import subprocess
import sys
import sysconfig
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import hipy                                   # noqa: E402
import hipy.compiler                          # noqa: E402
import hipy.cppbackend as cppbackend          # noqa: E402
import hipy.lib.builtins as hb                # noqa: E402
import hipy.opt as hipy_opt
from hipy.opt import structure_specialization                     # noqa: E402
from hipy.opt import arg_views                                    # noqa: E402
import hipy.opt.list_views as hipy_list_views   # noqa: E402
# (the DuckDB wrapper writes a UDF's result before the next row overwrites its arguments)
hipy_list_views.ENTRY_ARGS_OUTLIVE_RESULT = True
import hipy.speculative as speculative        # noqa: E402
import hipy.hints as hints                    # noqa: E402
from hipy.function import HLCFunction         # noqa: E402
# HiPy's own versions of the standard modules the UDFs import (json, re, math, ...): registered
# when imported, so import them all before compiling anything
import pkgutil                                # noqa: E402
import importlib                              # noqa: E402
import hipy.lib                               # noqa: E402
for _m in pkgutil.iter_modules(hipy.lib.__path__):
    if _m.name not in ("numpy", "pandas", "sklearn"):
        importlib.import_module(f"hipy.lib.{_m.name}")

import hipy.lib.datetime as hdt               # noqa: E402
SQL_TYPES = {"VARCHAR": hb.str, "BIGINT": hb.int, "DOUBLE": hb.float, "DATE": hdt.date}


def sql_type(a):
    """HiPy type of a SQL argument type ("DOUBLE[]": a list)."""
    if a.endswith("[]"):
        return hb.list.ListType(SQL_TYPES[a[:-2]].__hipy_create_type__())
    return SQL_TYPES[a].__hipy_create_type__()
EXTENSION = "hipy_udfbench"
DUCKDB_VERSION = "v1.5.5"
FORCEABLE_GUARDS = False
# (shape fast paths run on a whole chunk's matching rows first: generate_duckdb_wrapper's shape_fast)
SHAPE_BATCHING = os.environ.get("HIPY_NO_SHAPE_BATCHING") is None
DUCKDB_SRC = None     # --duckdb-src: build against this DuckDB source tree instead of the vendored header
PLATFORM = "linux_amd64"


def scalar_udfs(udfbench):
    """[(sql name, python function name, [arg SQL types], return SQL type)] from exec.py."""
    src = open(os.path.join(udfbench, "engines", "duckdb", "queries", "exec.py")).read()
    out = []
    for m in re.finditer(r"con\.create_function\('(\w+)',\s*UDFs\.(\w+),\s*\[([^\]]*)\],\s*(\w+)\s*\)", src):
        args = [a.strip() for a in m.group(3).split(",") if a.strip()]
        out.append((m.group(1).lower(), m.group(2), args, m.group(4)))
    # (registered without SQL types, e.g. `con.create_function('addnoise', UDFs.addnoise)`:
    # DuckDB takes them from the function's annotations, and so does this)
    sql_of = {"int": "BIGINT", "float": "DOUBLE", "str": "VARCHAR", "bool": "BOOLEAN"}
    for m in re.finditer(r"con\.create_function\('(\w+)',\s*UDFs\.(\w+)\s*\)", src):
        fn = load_udf(udfbench, m.group(2))
        ann = fn.__annotations__
        params = [p for p in inspect.signature(fn).parameters]
        try:
            args = [sql_of[ann[p].__name__] for p in params]
            ret = sql_of[ann["return"].__name__]
        except (KeyError, AttributeError):
            continue
        out.append((m.group(1).lower(), m.group(2), args, ret))
    return out


def load_udf(udfbench, fn_name):
    """The UDF as a plain function (its `self` parameter dropped), defined in a module of its own
    whose source is registered with linecache, so HiPy's staging can read it back."""
    path = udf_path(udfbench, fn_name)
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name and node.args.args \
                and node.args.args[0].arg == "self":
            node.args.args = node.args.args[1:]
    src = ast.unparse(tree)
    filename = f"<udfbench:{fn_name}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    mod = types.ModuleType(f"udfbench_{fn_name}")
    mod.__file__ = filename
    sys.modules[mod.__name__] = mod
    exec(compile(src, filename, "exec"), mod.__dict__)
    return getattr(mod, fn_name)


def udf_path(udfbench, fn_name):
    return os.path.join(udfbench, "engines", "duckdb", "udfs", "scalar", fn_name + ".py")


def udf_hints(pyfunc, sql_name, arg_types, predictor, path=None):
    """Hints for one UDF (hipy/hints): (its features, its validated hints, the rejected ones).
    `path`: the file to read it from, comments included (load_udf's copy has none)."""
    params = list(inspect.signature(pyfunc).parameters)
    string_args = [p for p, t in zip(params, arg_types) if t == "VARCHAR"]
    source = open(path, encoding="utf-8").read() if path else None
    features = hints.extract(pyfunc, name=sql_name, string_args=string_args, source=source)
    validated, rejected = hints.validate(features, predictor.predict(features))
    return features, validated, rejected


_DEFAULT = {"VARCHAR": '""', "BIGINT": "0", "DOUBLE": "0.0", "VARCHAR[]": '[""]', "BIGINT[]": "[0]", "DOUBLE[]": "[0.0]"}


def fallback_stub(name, arg_types, ret, struct_fields=None):
    """HiPy's baseline for a UDF it cannot compile (JSON without a type): a compiled function of
    the same signature that hands every row to CPython -- the original UDF answers it, in-process,
    through the same flag protocol as any other fallback."""
    if ret == "STRUCT":
        value = "(" + ", ".join(_DEFAULT[t] for _, t in struct_fields) + ("," if len(struct_fields) == 1 else "") + ")"
    else:
        value = _DEFAULT[ret]
    params = ", ".join(f"a{i}" for i in range(len(arg_types)))
    src = f"from hipy import intrinsics\n\n\ndef {name}({params}):\n    intrinsics.request_fallback()\n    return {value}\n"
    filename = f"<hipy-fallback:{name}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    mod = types.ModuleType(f"hipy_fallback_{name}")
    mod.__file__ = filename
    sys.modules[mod.__name__] = mod
    exec(compile(src, filename, "exec"), mod.__dict__)
    return getattr(mod, name)


def _compile(pyfunc, arg_types, json_types, shapes, disabled, fallback_fn, emit, dumps_type=None, hot_keys=None):
    # (json.loads / json.dumps compile only with a type annotation, see hipy/lib/json.py: the
    # predicted json.loads types, or for a UDF that only serializes, json.dumps's argument type)
    if json_types:
        fn = speculative.compile_typed_multi(pyfunc, json_types)
    elif dumps_type:
        fn = speculative.compile_dumps_typed(pyfunc, dumps_type)
        fn.python_fallback = pyfunc
    else:
        fn = HLCFunction(pyfunc)
        fn.python_fallback = pyfunc
    if shapes:
        # ("shape_folding" off, the progressive measurement: the guards without the folded layout)
        fn = speculative.compile_shaped(pyfunc, shapes, inner=fn, fold="shape_folding" not in disabled)
    if fallback_fn is not None:
        fn.python_fallback = fallback_fn        # (what answers a row compiled code hands over)
    saved = set(hipy_opt.DISABLED)
    hipy_opt.DISABLED.clear()
    hipy_opt.DISABLED.update(disabled)
    # (the predicted hot keys of the UDF's constant sets/dicts with their predicted shares of the
    # lookups: two-tier tables where the cost model says so, see structure_specialization.choose_hot;
    # a plain list -- no shares -- puts every listed key that fits in the hot tier)
    enc = lambda k: k.encode("utf-8", "surrogatepass")
    structure_specialization.HOT_KEYS = {enc(k): float(p) for k, p in hot_keys.items()} if isinstance(hot_keys, dict) \
        else frozenset(enc(k) for k in hot_keys or ())
    structure_specialization.DECISIONS.clear()
    try:
        module = hipy.compiler.compile(fn, [sql_type(a) for a in arg_types],
                                       fallback=False, debug=False)
        # Each shape fast path compiled on its own as well, with the same passes: the extension's
        # wrapper runs it directly on the rows of a chunk that have its shapes (see
        # generate_duckdb_wrapper's shape_fast). One that does not compile is left out: its rows
        # go through `module`'s guards as before.
        fast = []
        for positions, fast_fn in getattr(fn, "shape_fast", []):
            fast_fn.python_fallback = fn.python_fallback
            try:
                fm = hipy.compiler.compile(fast_fn, [sql_type(a) for a in arg_types], fallback=False, debug=False)
            except Exception:
                continue
            entry = fast_fn.get_name()
            fast.append({"module": fm, "entry": entry, "shapes": positions,
                         "views": arg_views.mark_arg_views(fm, entry, sorted(positions)),
                         "pure": arg_views.fast_path_is_pure(fm, entry),
                         "layout": arg_views.output_layout(fm, entry, positions)})
        # The generic path on its own, without the guards: what the wrapper runs on the other rows.
        # Only if every fast path compiled -- a row of a shape left out above still needs its guard.
        generic, generic_fn = None, getattr(fn, "shape_generic", None)
        if generic_fn is not None and len(fast) == len(fn.shape_fast):
            generic_fn.python_fallback = fn.python_fallback
            try:
                gm = hipy.compiler.compile(generic_fn, [sql_type(a) for a in arg_types], fallback=False, debug=False)
                generic = {"module": gm, "entry": generic_fn.get_name()}
            except Exception:
                pass        # (pass 2 then goes through `module`'s guards)
    finally:
        hipy_opt.DISABLED.clear()
        hipy_opt.DISABLED.update(saved)
        structure_specialization.HOT_KEYS = frozenset()
    # (C++ generation refuses code that would call into Python: a type the UDF's code cannot
    # be compiled for natively)
    return emit(module, fn.get_name(), fast, generic)


def compile_variant(pyfunc, arg_types, json_types, shapes, disabled, fallback_fn, emit, dumps_type=None,
                    hot_keys=None):
    """(emit(module, entry)'s result, the JSON types compiled in) for one variant, or raises.
    `json_types`: the predicted types, most likely first (each its own typed body, see
    compile_typed_multi); a type the UDF's code cannot be compiled for is left out.
    `shapes`: {argument name: fixed-length regex, or a list of them}."""
    if isinstance(json_types, str):
        json_types = [json_types]
    try:
        return _compile(pyfunc, arg_types, json_types, shapes, disabled, fallback_fn, emit, dumps_type, hot_keys), \
            list(json_types or [])
    except Exception:
        if not json_types or len(json_types) == 1:
            raise
    usable = []
    for t in json_types:
        try:
            _compile(pyfunc, arg_types, [t], shapes, disabled, fallback_fn, emit, hot_keys=hot_keys)
            usable.append(t)
        except Exception:
            pass
    if not usable:
        raise ValueError(f"none of the predicted types {json_types} compiles for {pyfunc.__name__}")
    return _compile(pyfunc, arg_types, usable, shapes, disabled, fallback_fn, emit, hot_keys=hot_keys), usable


def logical_type(sql):
    """C++ duckdb::LogicalType expression for "VARCHAR", "BIGINT", "DOUBLE", "<T>[]"."""
    if sql.endswith("[]"):
        return f"duckdb::LogicalType::LIST({logical_type(sql[:-2])})"
    return f"duckdb::LogicalType(duckdb::LogicalTypeId::{sql})"


def struct_type(fields):
    return ("duckdb::LogicalType::STRUCT(duckdb::child_list_t<duckdb::LogicalType>{"
            + ", ".join(f'{{"{n}", {logical_type(t)}}}' for n, t in fields) + "})")


def variant_source(ns, module, entry, sql_name, ret_logical=None, fast=(), generic=None):
    """C++ for one variant inside `namespace ns`, and its registration call. `fast`: its shape
    fast paths, `generic`: its generic path without the guards (_compile), each in a namespace of
    its own inside `ns`."""
    fast_code, shape_fast = "", []
    for k, fp in enumerate(fast):
        fb = cppbackend.CPPBackend(fp["entry"], fp["module"], True)
        fparams = fb.run()
        if fb.enable_python:
            continue        # (a fast path that would call into Python: its rows take the guards' way)
        fast_code += (f"namespace fast{k} {{\n{fparams['global_constants']}\n{fparams['global_py_decl']}\n"
                      f"{fparams['method_definitions']}\n}} // namespace fast{k}\n")
        shape_fast.append({"ns": f"fast{k}", "entry": fp["entry"], "shapes": fp["shapes"],
                           "views": fp["views"], "pure": fp["pure"], "layout": fp["layout"]})
    shape_generic = None
    if generic is not None and len(shape_fast) == len(fast):     # (no fast path left out just above)
        gb = cppbackend.CPPBackend(generic["entry"], generic["module"], True)
        gparams = gb.run()
        if not gb.enable_python:
            fast_code += (f"namespace generic {{\n{gparams['global_constants']}\n{gparams['global_py_decl']}\n"
                          f"{gparams['method_definitions']}\n}} // namespace generic\n")
            gfunc = generic["module"].func(generic["entry"])
            shape_generic = {"ns": "generic", "entry": generic["entry"],
                             "param_types": [gb._generate_fn_param_type(gfunc, i) for i in range(len(gfunc.args))]}
    backend = cppbackend.CPPBackend(entry, module, True)
    params = backend.run()
    wrapper = backend.generate_duckdb_wrapper(sql_name=sql_name, extension=True, ret_logical=ret_logical,
                                              shape_fast=shape_fast if SHAPE_BATCHING else None,
                                              shape_generic=shape_generic if SHAPE_BATCHING else None)
    code = (f"namespace {ns} {{\n{params['global_constants']}\n{params['global_py_decl']}\n"
            f"{params['method_definitions']}\n{fast_code if SHAPE_BATCHING else ''}{wrapper}\n}} // namespace {ns}\n")
    return code, f"{ns}::register_{entry}(loader);"


PRELUDE = """// Generated by benchmarking/UDFBench/extension/build_extension.py -- do not edit.
#define PY_ENABLED 1
#define ARROW_ENABLED 0
#define NUMPY_ENABLED 0
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
#include "builtin.h"
#include "duckdb.hpp"
#include "hipy_duckdb_values.h"
#include "hipy_json_py.h"
#include <optional>
"""


def footer():
    """DuckDB's extension metadata (scripts/append_metadata.cmake, v1.5.5): an unsigned C++-ABI
    extension for this platform and DuckDB version."""
    f = b"\x00" + bytes([147, 4, 16]) + b"duckdb_signature" + bytes([128, 4])
    for field in reversed([b"4", PLATFORM.encode(), DUCKDB_VERSION.encode(), b"v0.1", b"CPP", b"", b"", b""]):
        f += field.ljust(32, b"\0")[:32]
    return f + b"\0" * 256


def build(sources, out_dir, jobs):
    """Compiles every translation unit (in parallel) and links the extension."""
    cpp = os.path.join(REPO, "cppbackend")
    import pybind11
    import pyarrow      # builtin_date.h uses Arrow's vendored (header-only) date library
    inc = [f"-I{cpp}", f"-I{pybind11.get_include()}", f"-I{sysconfig.get_paths()['include']}",
           f"-I{pyarrow.get_include()}"]
    if DUCKDB_SRC:
        # a DuckDB source tree (from 2.0 on there is no single-header amalgamation): its headers,
        # first, so that "duckdb.hpp" is that version's and not the vendored v1.5.5 one
        sys.path.insert(0, os.path.join(DUCKDB_SRC, "scripts"))
        import package_build
        inc = [f"-I{os.path.join(DUCKDB_SRC, 'src', 'include')}"] + \
              [f"-I{os.path.join(DUCKDB_SRC, d)}" for d in package_build.third_party_includes()] + inc
    # (-ffp-contract=off: no fused multiply-add -- GCC would otherwise contract a*b + c into one
    # rounding where Python rounds twice, and a float result could differ in its last digit)
    # (-fno-builtin-sin: GCC would otherwise merge the cos+sin pair in PyRandom::gauss into one
    # glibc sincos() call, which rounds differently from CPython's separate cos()/sin())
    flags = ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-fno-builtin-sin", "-fPIC", "-fvisibility=hidden", "-DNDEBUG", "-w"]
    if FORCEABLE_GUARDS:
        flags.append("-DHIPY_FORCEABLE_GUARDS")     # (the hint-correctness sweep: see builtin_commons.h)
    objs, procs = [], []
    units = sources + [os.path.join(cpp, "simdjson.cpp")]
    for src in units:
        obj = os.path.join(out_dir, os.path.basename(src) + ".o")
        objs.append(obj)
        if os.path.exists(obj) and os.path.getmtime(obj) > os.path.getmtime(src) \
                and all(os.path.getmtime(obj) > os.path.getmtime(os.path.join(cpp, h))
                        for h in ("builtin.h", "builtin_commons.h", "hipy_duckdb_values.h", "builtin_pyformat.h", "builtin_datetime.h")):
            continue
        while len([p for p in procs if p[0].poll() is None]) >= jobs:
            time.sleep(0.5)
        print(f"  compiling {os.path.basename(src)}", flush=True)
        # (the compiler's messages go to a file: a pipe nobody reads until the end fills up and
        # stops a compiler with many errors -- the build then never finishes)
        log = open(obj + ".log", "w")
        procs.append((subprocess.Popen(["g++", *flags, *inc, "-c", src, "-o", obj],
                                       stderr=log, text=True), src, log))
    failed = False
    for p, src, log in procs:
        p.wait()
        log.close()
        if p.returncode != 0:
            failed = True
            err = open(log.name).read()
            print(f"FAILED {src}:\n{err[-4000:]}", file=sys.stderr)
    if failed:
        raise SystemExit(1)
    ext = os.path.join(out_dir, f"{EXTENSION}.duckdb_extension")
    # builtin.h defines a few non-inline functions (it is written for one translation unit per
    # binary); every unit here includes the same header, so the duplicates are identical and the
    # linker may keep any one of them.
    subprocess.run(["g++", "-shared", "-Wl,--allow-multiple-definition", "-o", ext, *objs, "-lpcre2-8"], check=True)
    with open(ext, "ab") as f:
        f.write(footer())
    return ext


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--udfbench", required=True, help="UDFBench repository")
    ap.add_argument("--out", default=os.path.join(REPO, "cppbackend", "build-ext"))
    ap.add_argument("--predictions", default=os.path.join(HERE, "predictions.json"))
    ap.add_argument("--udf", action="append", help="only these UDFs (SQL names); default: all")
    ap.add_argument("--suites", default="udfbench,qure,zillow",
                    help="whose UDFs: udfbench, qure (TPC-H + the QURE paper's UDFs), zillow (QFusor's Zillow "
                         "queries); suites.py")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--duckdb-src", help="a DuckDB source checkout (e.g. v2.0.0) to build against; "
                                         "the extension then loads into that version")
    ap.add_argument("--duckdb-version", help="its version tag, e.g. v2.0.0 (with --duckdb-src)")
    ap.add_argument("--variant-set", choices=("progressive", "sweep"), default="progressive",
                    help="progressive: the cumulative steps; "
                         "sweep: hipy, tailored and (shape and hot-key UDFs) nohint, for the hint-correctness sweep")
    ap.add_argument("--sweep-hot-keys", help="JSON {udf: {pct: {key: share}}}: with --variant-set sweep, a variant "
                                             "hk<pct> per entry, its hot tier built from those keys (paper_experiments.py)")
    ap.add_argument("--forceable-guards", action="store_true",
                    help="compile in the forced guard misses (HIPY_GUARD_FAIL_RATE at run time): the sweep only")
    args = ap.parse_args()
    global DUCKDB_SRC, DUCKDB_VERSION, FORCEABLE_GUARDS
    FORCEABLE_GUARDS = args.forceable_guards
    if args.duckdb_src:
        DUCKDB_SRC = os.path.abspath(args.duckdb_src)
        DUCKDB_VERSION = args.duckdb_version or DUCKDB_VERSION
    os.makedirs(args.out, exist_ok=True)
    predictor = hints.FilePredictor(args.predictions)      # (standing in for the LLM)

    # (name, use the predicted types?, use the predicted shapes?, passes off, use the predicted hot keys?)
    ALL = set(hipy_opt.PASSES) | set(hipy_opt.SUB_PASSES)
    GENERAL = {"unboxing", "copy_elision", "pipelining"}
    X = {"bloom", "batching", "regex", "tries"}         # (off at the first structure step)
    variants = [("hipy", False, False, ALL, False),
                ("t_guard", True, False, ALL, False),
                ("t_unbox", True, False, ALL - {"unboxing"}, False),
                ("t_copy", True, False, ALL - {"unboxing", "copy_elision"}, False),
                ("t_pipe", True, False, ALL - GENERAL, False),
                ("s_guard", True, True, ALL - GENERAL | {"shape_folding"}, False),
                ("s_fold", True, True, ALL - GENERAL, False),
                ("x_phf", True, True, X, False),
                ("x_bloom", True, True, X - {"bloom"}, False),
                ("x_simd", True, True, {"regex", "tries"}, False),
                ("x_hotcold", True, True, {"regex", "tries"}, True),
                ("x_regex", True, True, {"tries"}, True),
                ("x_tries", True, True, set(), True),
                ("tailored", True, True, set(), True)]
    if args.variant_set == "sweep":
        variants = [v for v in variants if v[0] in ("hipy", "tailored")]

    sources, registrations, skipped, manifest, notes = [], [], {}, {}, {}
    import row_udfs
    import suites
    wanted = args.suites.split(",")
    # (sql name, function, [arg SQL types], return SQL type, struct fields, CPython function or None,
    # the suite whose UDF it is)
    entries = []
    if "udfbench" in wanted:
        entries += [(n, f, a, r, None, None, "udfbench") for n, f, a, r in scalar_udfs(args.udfbench)]
        entries += [(n, f, a, r, fields, getattr(row_udfs, f + "_py"), "udfbench") for n, f, a, r, fields in row_udfs.ROW_UDFS]
    if "qure" in wanted:
        entries += [(n, f, a, r, None, None, "qure") for n, f, a, r in suites.qure_udfs()]
    if "zillow" in wanted:
        entries += [(n, f, a, r, None, None, "zillow") for n, f, a, r in suites.zillow_udfs()]
    for sql_name, fn_name, arg_types, ret, struct_fields, fallback_fn, suite in entries:
        if args.udf and sql_name not in args.udf:
            continue
        try:
            pyfunc = getattr(row_udfs, fn_name) if fallback_fn is not None else load_udf(args.udfbench, fn_name) \
                if suite == "udfbench" else suites.load(suite, fn_name)
        except Exception as e:
            skipped[sql_name] = f"cannot load: {e}"
            continue
        # Hints: the AST extractor, the hint predictor and validation (hipy/hints)
        features, pred, rejected = udf_hints(pyfunc, sql_name, arg_types, predictor,
                                             udf_path(args.udfbench, fn_name) if suite == "udfbench"
                                             and fallback_fn is None else None)
        if rejected:
            notes.setdefault(sql_name, {})["rejected_hints"] = rejected
        ret_logical = None if fallback_fn is None else \
            (struct_type(struct_fields) if struct_fields else logical_type(ret))
        code, regs, built = [], [], []
        predicted = pred.get("types", [])
        sweep_hk = json.load(open(args.sweep_hot_keys)).get(sql_name, {}) if args.sweep_hot_keys else {}
        sweep_extra = []
        if args.variant_set == "sweep":
            # (the sweep's baseline: Tailored's own code without the hint -- every pass on, the
            # predicted shapes or hot keys not used; a type-hinted UDF's is HiPy, which without
            # its type hands every row to CPython)
            if pred.get("shapes"):
                sweep_extra = [("nohint", True, False, set(), True, None)]
            elif pred.get("hot_keys"):
                sweep_extra = [("nohint", True, True, set(), False, None)]
        udf_variants = [v + (None,) for v in variants] + sweep_extra + \
            [(f"hk{p}", True, True, set(), True, hk) for p, hk in sorted(sweep_hk.items(), key=lambda kv: int(kv[0]))]
        for vname, use_types, use_shape, disabled, use_hot, hot_override in udf_variants:
            if not pred.get("hot_keys"):
                # (the hash-table passes act on hinted tables only: without a structure hint a
                # UDF's constant sets and dicts stay ordinary hash tables)
                disabled = set(disabled) | {"structure", "perfect_hash", "bloom", "batching"}
            json_types = predicted if use_types else None
            shapes = pred.get("shapes") if use_shape else None
            try:
                emit = lambda module, entry, fast=(), generic=None, ns=f"hipy_{sql_name}_{vname}", sn=f"{sql_name}_{vname}": \
                    variant_source(ns, module, entry, sn, ret_logical, fast, generic)
                dumps_type = pred.get("dumps") if use_types else None
                (c, r), compiled_types = compile_variant(pyfunc, arg_types, json_types, shapes, disabled,
                                                         fallback_fn, emit, dumps_type,
                                                         (hot_override or pred.get("hot_keys")) if use_hot else None)
                if vname == "tailored" and structure_specialization.DECISIONS:
                    # (the hot-tier cost model's decision per table: in the manifest's notes)
                    notes.setdefault(sql_name, {})["hot_tier"] = [{k: v for k, v in d.items() if k != "trace"}
                                                                  for d in structure_specialization.DECISIONS]
                if json_types and compiled_types != list(json_types):
                    notes.setdefault(sql_name, {})[vname] = f"types compiled: {compiled_types} of {list(json_types)}"
            except Exception as e:
                if vname == "hipy":
                    # (the baseline every UDF has: HiPy with its fallback flag -- CPython answers
                    # each row a UDF HiPy cannot compile)
                    try:
                        stub = fallback_stub(fn_name, arg_types, ret, struct_fields)
                        (c, r), _ = compile_variant(stub, arg_types, None, None, disabled,
                                                    fallback_fn or pyfunc, emit)
                        notes.setdefault(sql_name, {})["hipy"] = "CPython fallback for every row: " + \
                            f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
                        code.append(c)
                        regs.append(r)
                        built.append(vname)
                        continue
                    except Exception as e2:
                        e = e2
                skipped[f"{sql_name}_{vname}"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
                if os.environ.get("HIPY_EXT_DEBUG"):
                    traceback.print_exc()
                continue
            code.append(c)
            regs.append(r)
            built.append(vname)
        if not code:
            continue
        src = os.path.join(args.out, f"udf_{sql_name}.cpp")
        body = PRELUDE + "\n".join(code) + f"\nvoid hipy_register_{sql_name}(duckdb::ExtensionLoader &loader) {{\n    " \
            + "\n    ".join(regs) + "\n}\n"
        if not os.path.exists(src) or open(src).read() != body:
            with open(src, "w") as f:
                f.write(body)
        sources.append(src)
        registrations.append(sql_name)
        manifest[sql_name] = {"function": fn_name if fallback_fn is None else fallback_fn.__name__,
                              "module": "row_udfs" if fallback_fn is not None else None if suite == "udfbench" else suite,
                              "suite": suite, "args": arg_types, "returns": ret,
                              "types": predicted, "shapes": pred.get("shapes"), "variants": built,
                              "features": features.to_dict(max_keys=10),
                              "notes": notes.get(sql_name, {})}
        print(f"{sql_name}: {', '.join(built)}", flush=True)

    entry_src = os.path.join(args.out, "extension_entry.cpp")
    body = PRELUDE + "".join(f"void hipy_register_{n}(duckdb::ExtensionLoader &loader);\n" for n in registrations) + f"""
// Rows the compiled code handed to CPython since the extension was loaded (all variants).
static void hipy_fallbacks(duckdb::DataChunk &args, duckdb::ExpressionState &, duckdb::Vector &result) {{
    result.SetVectorType(duckdb::VectorType::CONSTANT_VECTOR);
    duckdb::ConstantVector::GetData<int64_t>(result)[0] = static_cast<int64_t>(builtin::hipy_fallback_count.load());
}}

// Rows a typed body handed to the next predicted type (compile_typed_multi), all variants.
static void hipy_retries(duckdb::DataChunk &args, duckdb::ExpressionState &, duckdb::Vector &result) {{
    result.SetVectorType(duckdb::VectorType::CONSTANT_VECTOR);
    duckdb::ConstantVector::GetData<int64_t>(result)[0] = static_cast<int64_t>(builtin::hipy_retry_count.load());
}}

// hipy_random_seed(n): random.seed(n) for the compiled code's random module (builtin.h's
// PyRandom, Python's own generator): a run seeds it and Python's together, so that a UDF drawing
// random numbers (addnoise) gives the same numbers compiled as in CPython.
static void hipy_random_seed(duckdb::DataChunk &args, duckdb::ExpressionState &, duckdb::Vector &result) {{
    duckdb::UnifiedVectorFormat in;
    args.data[0].ToUnifiedFormat(args.size(), in);
    builtin::random_seed(duckdb::UnifiedVectorFormat::GetData<int64_t>(in)[in.sel->get_index(0)]);
    result.SetVectorType(duckdb::VectorType::CONSTANT_VECTOR);
    duckdb::ConstantVector::GetData<int64_t>(result)[0] = 0;
}}

extern "C" {{
DUCKDB_CPP_EXTENSION_ENTRY({EXTENSION}, loader) {{
    {chr(10).join(f'    hipy_register_{n}(loader);' for n in registrations).strip()}
    duckdb::ScalarFunction fb("hipy_fallbacks", {{}}, duckdb::LogicalType::BIGINT, hipy_fallbacks);
    fb.SetStability(duckdb::FunctionStability::VOLATILE);
    loader.RegisterFunction(fb);
    duckdb::ScalarFunction rt("hipy_retries", {{}}, duckdb::LogicalType::BIGINT, hipy_retries);
    rt.SetStability(duckdb::FunctionStability::VOLATILE);
    loader.RegisterFunction(rt);
    duckdb::ScalarFunction rs("hipy_random_seed", {{duckdb::LogicalType::BIGINT}}, duckdb::LogicalType::BIGINT, hipy_random_seed);
    rs.SetStability(duckdb::FunctionStability::VOLATILE);
    loader.RegisterFunction(rs);
}}
}}
"""
    if not os.path.exists(entry_src) or open(entry_src).read() != body:
        with open(entry_src, "w") as f:
            f.write(body)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"udfs": manifest, "skipped": skipped, "passes": list(hipy_opt.PASSES), "duckdb_version": DUCKDB_VERSION,
                   "variants": [v[0] for v in variants]}, f, indent=2)
    ext = build(sources + [entry_src], args.out, args.jobs)
    print(f"\nbuilt {ext}")
    if skipped:
        print("not compiled (these stay CPython-only):")
        for k, v in skipped.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
