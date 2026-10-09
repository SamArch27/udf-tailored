# ---------------------------------------------------------------------
# Differential test of compiled UDFs against CPython, through DuckDB.
#
#   reference   the original Python UDF (udfs.py), registered as a native DuckDB Python UDF
#               with the signature UDFBench uses, evaluated one row at a time;
#   candidate   the same UDF compiled by HiPy (hipy.speculative.compile_typed) into a DuckDB
#               vectorized C++ function (cppbackend.write_duckdb_bench), run over the same rows
#               in one query by the generated bench binary.
#
# A row "matches" when both produce the same SQL value (NULL included), or both fail.
#
# NULL arguments: UDFBench registers its UDFs with DuckDB's default NULL handling, where a NULL
# argument gives NULL without the function being called; the compiled wrapper does the same,
# so the reference is NULL for those rows. For every other row the reference is registered with
# null_handling='special', which is what lets a Python `None` result become SQL NULL (current
# DuckDB otherwise rejects it).
#
# Usage (from the repo root):
#     PYTHONPATH=$PWD python test/differential/run.py [udf ...] [--n N] [--seed S]
# Environment:
#     HIPY_DUCKDB_BUILD        cmake build directory for the benches (default cppbackend/build-duckdb)
#     HIPY_DUCKDB_CMAKE_ARGS   extra arguments for the cmake configure step
# ---------------------------------------------------------------------
import argparse
import collections
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile

import duckdb
import pyarrow as pa

import hipy
import hipy.compiler
import hipy.lib.builtins
import hipy.cppbackend as cppbackend
import hipy.json_shapes as json_shapes
import hipy.speculative as speculative

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus    # noqa: E402  (siblings; `test` itself is shadowed by the stdlib package of that name)
import udfs      # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.environ.get("HIPY_DUCKDB_BUILD", os.path.join(REPO, "cppbackend", "build-duckdb"))
MAX_ERROR_ROWS = 150        # reference-fails rows are checked one process each; cap them


def reference(cfg, rows):
    """[("ok", value) | ("error", message)] per row, from DuckDB running the original Python UDF."""
    con = duckdb.connect()
    con.create_function("ref", cfg.fn, cfg.args, cfg.ret, null_handling="special")
    q = "select ref(" + ",".join("?" * len(cfg.args)) + ")"
    out = []
    for _, args in rows:
        if any(a is None for a in args):
            out.append(("ok", None))
            continue
        try:
            out.append(("ok", con.execute(q, list(args)).fetchone()[0]))
        except Exception as e:
            out.append(("error", f"{type(e).__name__}: {str(e)[:160]}"))
    return out


def compile_bench(cfg, tag):
    """Compile cfg's UDF and build its DuckDB bench; returns (binary path, SQL function name)."""
    spec = speculative.compile_typed(cfg.fn, cfg.shape)
    arg_types = [hipy.lib.builtins.str.__hipy_create_type__() for _ in cfg.args]
    module = hipy.compiler.compile(spec, arg_types, fallback=False, debug=False)
    fn_name = spec.pyfunc.__name__
    target = f"diff_{tag}_bench"
    src = os.path.join(REPO, "benchmarking", "UDFBench", target + ".cpp")
    cppbackend.write_duckdb_bench(fn_name, module, src, release=True)
    if not os.path.exists(os.path.join(BUILD, "Makefile")) or \
            subprocess.run(["cmake", "--build", BUILD, "--target", "help"], capture_output=True, text=True).stdout.find(target) < 0:
        subprocess.run(["cmake", "-S", os.path.join(REPO, "cppbackend"), "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release",
                        f"-DPYTHON_EXECUTABLE={sys.executable}"] + shlex.split(os.environ.get("HIPY_DUCKDB_CMAKE_ARGS", "")),
                       check=True, capture_output=True)
    r = subprocess.run(["cmake", "--build", BUILD, "--target", target], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"building {target} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return os.path.join(BUILD, target), fn_name, src


def candidate(cfg, binary, fn_name, rows, ref, workdir):
    """[("ok", value) | ("error", message) | ("skipped", None)] per row from the compiled bench."""
    n_args = len(cfg.args)
    corpus_db, out_db = os.path.join(workdir, "corpus.duckdb"), os.path.join(workdir, "out.duckdb")
    for p in (corpus_db, out_db):
        if os.path.exists(p):
            os.remove(p)
    cols = {"id": pa.array(range(len(rows)), pa.int64()),
            "ref_error": pa.array([r[0] == "error" for r in ref], pa.bool_())}
    for i in range(n_args):
        cols[f"a{i}"] = pa.array([args[i] for _, args in rows], pa.string())
    tbl = pa.table(cols)
    con = duckdb.connect(corpus_db)
    con.execute("create table t as select * from tbl")
    con.close()
    call = f"{fn_name}({', '.join(f'a{i}' for i in range(n_args))})"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    sql = (f"ATTACH '{corpus_db}' AS c (READ_ONLY); ATTACH '{out_db}' AS o; "
           f"CREATE TABLE o.res AS SELECT id, {call} AS r FROM c.t WHERE NOT ref_error;")
    r = subprocess.run([binary, ":memory:", sql], capture_output=True, text=True, env=env)
    out = [("skipped", None)] * len(rows)
    stats = next((ln.split("ns_per_row=")[0].split(":")[-1].strip() + " " + ln[ln.find("fallbacks="):]
                  for ln in r.stdout.splitlines() if "fallbacks=" in ln), "")
    if r.returncode != 0:
        # One bad row fails the whole query; find out which by running the rows one query each.
        print(f"  batch query failed ({(r.stdout + r.stderr).strip()[-200:]}); bisecting ...", flush=True)
        todo = [i for i in range(len(rows)) if ref[i][0] == "ok"]
        out_rows = _bisect(binary, env, corpus_db, out_db, call, todo)
        for i, v in out_rows.items():
            out[i] = v
    else:
        con = duckdb.connect(out_db, read_only=True)
        for i, v in con.execute("select id, r from res").fetchall():
            out[i] = ("ok", v)
        con.close()
    errs = [i for i in range(len(rows)) if ref[i][0] == "error"][:MAX_ERROR_ROWS]
    for i in errs:
        r = subprocess.run([binary, corpus_db, f"SELECT {call} FROM t WHERE id = {i}"], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            out[i] = ("error", (r.stderr.strip() or r.stdout.strip())[-160:])
        else:
            v = [ln for ln in r.stdout.splitlines() if ln.startswith("value0=")]
            out[i] = ("ok", v[0][len("value0="):] if v else None)
    return out, stats


def _bisect(binary, env, corpus_db, out_db, call, ids):
    """Results for `ids`, splitting the id set until the failing rows are isolated."""
    res = {}

    def run(chunk):
        if os.path.exists(out_db):
            os.remove(out_db)
        sql = (f"ATTACH '{corpus_db}' AS c (READ_ONLY); ATTACH '{out_db}' AS o; CREATE TABLE o.res AS "
               f"SELECT id, {call} AS r FROM c.t WHERE id IN ({','.join(map(str, chunk))});")
        r = subprocess.run([binary, ":memory:", sql], capture_output=True, text=True, env=env)
        if r.returncode == 0:
            con = duckdb.connect(out_db, read_only=True)
            for i, v in con.execute("select id, r from res").fetchall():
                res[i] = ("ok", v)
            con.close()
        elif len(chunk) == 1:
            res[chunk[0]] = ("error", (r.stderr.strip() or r.stdout.strip())[-160:])
        else:
            run(chunk[:len(chunk) // 2])
            run(chunk[len(chunk) // 2:])

    run(ids)
    return res


def _short(v, n=90):
    r = ascii(v)
    return r if len(r) <= n else r[:n // 2] + f"...({len(r)} chars)..." + r[-n // 3:]


def same(a, b):
    if a[0] != b[0]:
        return False
    if a[0] == "error":
        return True
    x, y = a[1], b[1]
    if isinstance(x, float) and isinstance(y, float):
        return x == y or (math.isnan(x) and math.isnan(y))
    return type(x) is type(y) and x == y


def run(name, n, seed, keep=False, verbose=True):
    cfg = udfs.CONFIGS[name]
    rows = corpus.generate(json_shapes.parse_shape(cfg.shape), cfg.arg_kinds, n, seed)
    ref = reference(cfg, rows)
    src = os.path.join(REPO, "benchmarking", "UDFBench", f"diff_{name}_bench.cpp")
    try:
        binary, fn_name, src = compile_bench(cfg, name)
        with tempfile.TemporaryDirectory(prefix="hipy_diff_") as workdir:
            got, stats = candidate(cfg, binary, fn_name, rows, ref, workdir)
    finally:
        if not keep and os.path.exists(src):
            os.remove(src)
    by_kind = collections.Counter()
    mismatches = []
    for i, ((kind, args), r, g) in enumerate(zip(rows, ref, got)):
        if g[0] == "skipped":
            continue
        if not same(r, g):
            by_kind[kind.split(":")[0] + (":" + kind.split(":")[1] if kind.startswith("corner") else "")] += 1
            mismatches.append({"id": i, "kind": kind, "args": list(args), "reference": list(r), "compiled": list(g)})
    checked = sum(1 for g in got if g[0] != "skipped")
    ref_errors = sum(1 for r in ref if r[0] == "error")
    if verbose:
        print(f"{name}: {len(rows)} rows, {checked} checked ({ref_errors} reference errors), "
              f"{len(mismatches)} mismatches; bench: {stats}")
        for k, c in by_kind.most_common():
            print(f"    {c:6d}  {k}")
        for m in mismatches[:25]:
            print(f"    #{m['id']} {m['kind'][:40]}: args={[_short(a) for a in m['args']]} "
                  f"reference={_short(m['reference'])} compiled={_short(m['compiled'])}")
    return {"name": name, "rows": len(rows), "checked": checked, "reference_errors": ref_errors,
            "mismatches": mismatches, "stats": stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("udfs", nargs="*", default=list(udfs.CONFIGS))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", action="store_true", help="keep the generated bench sources")
    ap.add_argument("--report", help="write all mismatches to this JSON file")
    a = ap.parse_args()
    results = [run(name, a.n, a.seed, a.keep) for name in a.udfs]
    if a.report:
        with open(a.report, "w") as f:
            json.dump(results, f, ensure_ascii=True, indent=1)
    sys.exit(1 if any(r["mismatches"] for r in results) else 0)


if __name__ == "__main__":
    main()
