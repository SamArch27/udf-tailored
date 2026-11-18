#!/usr/bin/env python3
"""Times UDFBench's DuckDB queries under every variant of the HiPy extension.

    python benchmarking/UDFBench/extension/run_queries.py --udfbench <UDFBench repo> \\
        --db udfbench_large.duckdb [--csvs <dataset>/csvs/large] --external <dataset>/externalfiles/large \\
        [--extension cppbackend/build-ext/hipy_udfbench.duckdb_extension] \\
        [--queries q7,q8,q16] [--variants cpython,generic,tailored,no_type,no_shape,no_structure] [--repeat 3] \\
        [--threads 1] [--out results.csv]

One process, one DuckDB (Python's duckdb==1.5.5), per query and variant a fresh connection with:
  * UDFBench's own functions, registered exactly as its harness does (engines/duckdb/queries/
    exec.py's createfunctions): the Python scalar UDFs under their own names, and the aggregate
    and table functions the queries also use;
  * the HiPy extension (build_extension.py), adding <udf>_<variant> for each compiled UDF.
Variant "cpython" runs a query as written. Any other variant rewrites each compiled UDF's name
in the query (also inside the SQL strings the aggregate UDFs run) to <udf>_<variant>; a UDF with
no such variant stays CPython. Statements that write (q21's INSERT) run inside a transaction
that is rolled back.

Reported per run: wall-clock seconds of the query (DuckDB executing it, not Python reading the
result), rows, rows the compiled code handed to CPython
(hipy_fallbacks()), rows a typed body passed on to the next predicted type (hipy_retries()), and
whether the result equals the cpython variant's.

--csvs creates --db from UDFBench's schema and CSVs first if it does not exist.
"""
import argparse
import csv
import json
import math
import os
import pickle
import re
import sys
import time

sys.setdlopenflags(os.RTLD_GLOBAL | os.RTLD_NOW)   # the extension resolves DuckDB's symbols against
import duckdb                                      # this module's: export them  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def create_db(udfbench, db, csvs):
    scripts = os.path.join(udfbench, "engines", "duckdb", "scripts")
    con = duckdb.connect(db)
    con.execute(open(os.path.join(scripts, "duckdb_schema.sql")).read())
    load = open(os.path.join(scripts, "duckdb_load.sql")).read()
    load = re.sub(r"FROM '([^']+\.csv)'", lambda m: f"FROM '{os.path.join(csvs, m.group(1))}'", load)
    con.execute(load)
    con.close()


def udfbench_harness(udfbench):
    """UDFBench's exec.py as a module, with its UDF packages importable."""
    udfs = os.path.join(udfbench, "engines", "duckdb", "udfs")
    for p in ("aggregate", "scalar", "table"):
        sys.path.append(os.path.join(udfs, p))
    sys.path.append(os.path.join(udfbench, "engines", "duckdb"))
    import importlib.util
    if "duckdb.typing" not in sys.modules:          # exec.py imports duckdb.typing, which DuckDB 1.5
        import duckdb.sqltypes                      # renamed duckdb.sqltypes
        sys.modules["duckdb.typing"] = duckdb.sqltypes
    spec = importlib.util.spec_from_file_location("udfbench_exec", os.path.join(udfbench, "engines", "duckdb", "queries", "exec.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from udfs.scalar import Scalar
    from udfs.aggregate import Aggregate
    from udfs.table import Table
    return mod, Scalar, Aggregate, Table


def install_fallbacks(udfbench, manifest):
    """What the compiled code calls for a row it hands to CPython: each original UDF and
    hipy.compiler's _hipy_make_fallback, in __main__ (see cppbackend's generate_duckdb_wrapper)."""
    import __main__
    import hipy.compiler
    from build_extension import load_udf
    exec(hipy.compiler._FALLBACK_HELPER, __main__.__dict__)
    import row_udfs
    import suites
    for info in manifest["udfs"].values():
        fn = getattr(row_udfs, info["function"]) if info.get("module") == "row_udfs" \
            else suites.load(info["module"], info["function"]) if info.get("module") in ("qure", "zillow") \
            else load_udf(udfbench, info["function"])
        setattr(__main__, info["function"], fn)
        # (the compiled variants' fallback: a copy whose json.loads can take the row's document
        # the typed code already parsed; HiPy's own fallback keeps calling the UDF as it is)
        setattr(__main__, info["function"] + "__hipy_reuse", __main__._hipy_reuse_copy(fn))


def query_sql(query):
    """A query's SQL: a UDFBench query is its file's path, another suite's (name, SQL)."""
    return query[1] if isinstance(query, tuple) else open(query).read()


def query_name(query):
    return query[0] if isinstance(query, tuple) else os.path.basename(query)[:-4]


def suite_queries(suite, names=None):
    """[(name, SQL)] of a suite other than UDFBench (suites.py), all or these."""
    import suites
    if suite == "qure":
        qs = [(f"q{n}", suites.qure_query(n)) for n in suites.qure_numbers()]
    else:
        qs = [(q, suites.zillow_query(q)) for q in suites.ZILLOW_QUERIES]
    return [q for q in qs if names is None or q[0] in names]


def run_one_suite(args, manifest, query, variant):
    """One run of a TPC-H/QURE or Zillow query (suites.py), end to end: the query's whole result
    consumed by count(*) and sum(hash(row)) -- timed, the UDF run on every row of it, and what the
    variants' results are compared by (a result of millions of rows -- every lineitem row, in
    most QURE queries -- is never brought into Python)."""
    import suites
    # (not read-only: the inlined variant's macros live in an attached in-memory database, which a
    # read-only connection cannot attach; the queries only read)
    con = duckdb.connect(args.db, read_only=False, config={"allow_unsigned_extensions": "true",
                                                          "autoinstall_known_extensions": "false",
                                                          "autoload_known_extensions": "false"})
    if args.threads:
        con.execute(f"SET threads = {args.threads}")
    if getattr(args, "memory_limit", None):
        con.execute(f"SET memory_limit='{args.memory_limit}'")
    suites.register_cpython(con, args.suite)
    con.execute(f"LOAD '{args.extension}'")
    if variant == "sql":
        import sql_udfs
        sql_udfs.install(con, args.udfbench, suite=args.suite)
    sql = rewrite(query_sql(query), manifest, variant, args.suite).strip().rstrip(";")
    fb0, rt0 = con.execute("select hipy_fallbacks(), hipy_retries()").fetchone()
    t0 = time.perf_counter()
    n, h = con.execute(f"SELECT count(*), sum(hash(__hipy_r)) FROM ({sql}) __hipy_r").fetchone()
    secs = time.perf_counter() - t0
    fb, rt = con.execute("select hipy_fallbacks(), hipy_retries()").fetchone()
    con.close()
    return secs, [(n, int(h) if h is not None else None)], fb - fb0, rt - rt0


def statements(sql):
    sql = "\n".join(l for l in sql.splitlines() if not l.lstrip().startswith("--"))   # (whole-line comments)
    return [s for s in (p.strip() for p in re.split(r"(?<=;)", sql)) if s]


def rewrite(sql, manifest, variant, suite="udfbench"):
    # (only the suite's own UDFs: a name of another suite's UDF in the SQL is something else)
    manifest = dict(manifest, udfs={n: i for n, i in manifest["udfs"].items() if i.get("suite", "udfbench") == suite})
    if variant == "cpython":
        return sql
    if variant == "sql":
        # (the inlined variant: every compiled UDF the query calls replaced by its SQL translation,
        # sql_udfs.py's macro <name>_sql; a query calling one without a translation has none)
        import sql_udfs
        for name in manifest["udfs"]:
            if re.search(rf"\b{re.escape(name)}\s*\(", sql, flags=re.IGNORECASE):
                if name not in sql_udfs.MACROS:
                    raise ValueError(f"{name} has no SQL translation (sql_udfs.py): no inlined variant")
                sql = re.sub(rf"\b{re.escape(name)}\s*\(", f"{sql_udfs.QUALIFIED}{name}_sql(", sql, flags=re.IGNORECASE)
        return sql
    for name, info in manifest["udfs"].items():
        if variant in info["variants"]:
            sql = re.sub(rf"\b{re.escape(name)}\s*\(", f"{name}_{variant}(", sql, flags=re.IGNORECASE)
    return sql


def comparable(query, variant, manifest):
    """False for the inlined variant of a query calling a UDF whose SQL draws random numbers
    (sql_udfs.RANDOM: addnoise), which cannot give CPython's numbers: its result is not compared."""
    if variant != "sql":
        return True
    import sql_udfs
    sql = query_sql(query)
    return not any(re.search(rf"\b{re.escape(n)}\s*\(", sql, re.IGNORECASE) for n in sql_udfs.RANDOM)


def same(a, b):
    def norm(rows):
        out = []
        for r in rows:
            out.append(tuple(round(x, 9) if isinstance(x, float) and math.isfinite(x) else x for x in r))
        return sorted(out, key=repr)
    return norm(a) == norm(b)


class _SpecialNulls:
    """The connection createfunctions registers UDFBench's Python UDFs on, registering each with
    null_handling="special" -- as the compiled variants are (cppbackend's SPECIAL_HANDLING).
    With DuckDB's default, a Python UDF that returns None (jsoncount's except branch, for one)
    makes the whole query fail ("The returned result contained NULL values"), which on the
    large dataset is what q9 and q17 do under CPython as UDFBench registers them. With "special"
    a NULL argument reaches the UDF as None, which every UDFBench UDF answers with None (their
    `if arg:` / `is not None` guards, or a try/except), so results are otherwise unchanged."""
    def __init__(self, con):
        self._con = con

    volatile = False      # (run_queries.py --volatile)
    # UDFBench's file readers (file, file_q6, ..., file_q18b: a scalar function returning a whole
    # file as one list) read a file, so they are volatile in fact. Registered as they are, a
    # reader with constant arguments is constant-folded by DuckDB's optimizer -- q7 then spends
    # 2.6 s in the expression rewriter turning its 25k-row result into a Value, in every variant
    # alike, with --no-dictionary; volatile, it runs once in the UNNEST as under --volatile.
    volatile_readers = False      # (run_queries.py --no-dictionary)

    def create_function(self, name, *a, **kw):
        kw.setdefault("null_handling", "special")
        if self.volatile or (self.volatile_readers and re.fullmatch(r"file(_q\w+)?", name, re.I)):
            kw["side_effects"] = True
        return self._con.create_function(name, *a, **kw)

    def __getattr__(self, name):
        return getattr(self._con, name)


def register_python_row_udfs(con):
    """The CPython side of what queries_sql/ uses beyond UDFBench's own functions: the k-means
    of q10/q11 per group (row_udfs.py)."""
    import row_udfs
    from duckdb.sqltypes import DOUBLE, BIGINT
    for name in ("kmeans_iterative_labels", "kmeans_recursive_labels"):
        con.create_function(name, getattr(row_udfs, name + "_py"), [duckdb.list_type(DOUBLE), BIGINT],
                            duckdb.list_type(BIGINT))


def run_one(args, harness, manifest, query, variant):
    mod, Scalar, Aggregate, Table = harness
    # (no auto-loading of DuckDB's own extensions: UDFBench's `stem` would otherwise pull in fts,
    # whose stem() has the same name)
    con = duckdb.connect(args.db, read_only=False, config={"allow_unsigned_extensions": "true",
                                                          "autoinstall_known_extensions": "false",
                                                          "autoload_known_extensions": "false"})
    if args.threads:
        con.execute(f"SET threads = {args.threads}")
    if getattr(args, "memory_limit", None):
        con.execute(f"SET memory_limit='{args.memory_limit}'")
    if not mod.createfunctions(_SpecialNulls(con), Scalar(), Aggregate(con), Table(con, args.external)):
        raise RuntimeError("UDFBench's createfunctions failed")
    register_python_row_udfs(_SpecialNulls(con))
    con.execute(f"LOAD '{args.extension}'")
    sql = rewrite(query_sql(query), manifest, variant)
    if variant == "sql":
        import sql_udfs
        sql_udfs.install(con, args.udfbench)
    fb0, rt0 = con.execute("select hipy_fallbacks(), hipy_retries()").fetchone()
    import numpy                # q10/q11's KMeans has no random_state: seed it, so that runs
    numpy.random.seed(0)        # and variants can be compared
    import random               # (q12's addnoise: Python's random and the compiled code's, alike)
    random.seed(0)
    con.execute("select hipy_random_seed(0)").fetchall()
    con.execute("BEGIN TRANSACTION")
    # Timed: DuckDB running the statements to completion. Not timed: converting the final
    # result to Python objects for the comparison -- millions of rows of it (q1) would otherwise
    # dominate every variant's time alike. (A Python result is computed lazily, as it is
    # fetched, so a final SELECT runs into a temporary table instead.)
    sts = statements(sql)
    last = sts[-1].rstrip().rstrip(";")
    is_query = re.match(r"\s*(select|with|\()", last, re.I) is not None
    if getattr(args, "profile_dir", None):
        # DuckDB's per-operator profile of the final statement (profile_queries.py reads them)
        os.makedirs(args.profile_dir, exist_ok=True)
        con.execute("PRAGMA enable_profiling='json'")
        con.execute(f"PRAGMA profiling_output='{os.path.join(args.profile_dir, query_name(query) + '_' + variant + '.json')}'")
    t0 = time.perf_counter()
    for st in sts[:-1]:
        con.execute(st).fetchall()
    if is_query:
        con.execute(f"CREATE TEMP TABLE __hipy_result AS {last}")
    else:
        rows = con.execute(last).fetchall()
    secs = time.perf_counter() - t0
    if getattr(args, "profile_dir", None):
        con.execute("PRAGMA disable_profiling")
    if is_query:
        rows = con.execute("SELECT * FROM __hipy_result").fetchall()
    con.execute("ROLLBACK")
    fb, rt = con.execute("select hipy_fallbacks(), hipy_retries()").fetchone()
    fb, rt = fb - fb0, rt - rt0
    con.close()
    return secs, rows, fb, rt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--udfbench", required=True)
    ap.add_argument("--suite", choices=("udfbench", "qure", "zillow"), default="udfbench",
                    help="whose queries: UDFBench's (the default), qure (TPC-H with the QURE paper's UDFs; --db: a TPC-H "
                         "database, suites.create_tpch_db) or zillow (QFusor's Zillow queries; --db: suites.create_zillow_db)")
    ap.add_argument("--db", required=True)
    ap.add_argument("--csvs")
    ap.add_argument("--external", help="UDFBench's external files (UDFBench's queries only)")
    ap.add_argument("--extension", default=os.path.join(REPO, "cppbackend", "build-ext", "hipy_udfbench.duckdb_extension"))
    ap.add_argument("--queries", help="comma-separated, e.g. q7,q8 (default: every query that calls a compiled UDF)")
    ap.add_argument("--variants", help="comma-separated (default: cpython and every variant the extension has)")
    ap.add_argument("--sql-aggregates", action="store_true",
                    help="run queries_sql/<q>.sql (Python aggregates replaced by SQL) where it exists")
    ap.add_argument("--no-dictionary", action="store_true",
                    help="every UDF runs on every row, never once per distinct value of a dictionary vector, "
                         "with the query plan unchanged: the compiled UDFs are registered as able to throw "
                         "(DuckDB already calls Python UDFs on every row)")
    ap.add_argument("--volatile", action="store_true",
                    help="register every UDF as volatile (Python: side_effects=True; the extension: "
                         "HIPY_UDF_VOLATILE), so DuckDB calls it on every row instead of once per "
                         "distinct value of a dictionary-compressed column")
    ap.add_argument("--profile-dir", help="save DuckDB's JSON profile of each query's final statement here")
    ap.add_argument("--memory-limit", help="DuckDB's memory_limit, e.g. 3GB (it spills beyond it)")
    ap.add_argument("--repeat", type=int, default=1, help="runs per query and variant, one after the other")
    ap.add_argument("--cold", type=int, default=2, help="how many of a variant's first runs are labelled cold")
    ap.add_argument("--threads", type=int, help="SET threads = this (default: DuckDB's own, every core)")
    ap.add_argument("--reference", help="a file keeping CPython's result per query across processes: written by the "
                                        "first CPython run, and what other variants are checked against when CPython "
                                        "is not among this process's variants")
    ap.add_argument("--out", default="udfbench_results.csv")
    args = ap.parse_args()
    args.extension = os.path.abspath(args.extension)
    if args.no_dictionary:
        # (DuckDB already calls a Python UDF on every row, side_effects or not: only the compiled
        # functions need it, see cppbackend's HIPY_UDF_NO_DICTIONARY)
        os.environ["HIPY_UDF_NO_DICTIONARY"] = "1"
        _SpecialNulls.volatile_readers = True
    if args.volatile:
        _SpecialNulls.volatile = True
        os.environ["HIPY_UDF_VOLATILE"] = "1"
    want = json.load(open(os.path.join(os.path.dirname(args.extension), "manifest.json"))).get("duckdb_version", "v1.5.5")
    assert "v" + duckdb.__version__ == want, f"the extension needs duckdb=={want[1:]}, not {duckdb.__version__}"
    if not os.path.exists(args.db):
        if not args.csvs:
            raise SystemExit(f"{args.db} does not exist: give --csvs to create it")
        print(f"creating {args.db} from {args.csvs} ...", flush=True)
        create_db(args.udfbench, args.db, args.csvs)

    manifest = json.load(open(os.path.join(os.path.dirname(args.extension), "manifest.json")))
    install_fallbacks(args.udfbench, manifest)
    harness = udfbench_harness(args.udfbench) if args.suite == "udfbench" else None
    qdir = os.path.join(args.udfbench, "engines", "duckdb", "queries")
    if args.suite != "udfbench":
        queries = suite_queries(args.suite, args.queries.split(",") if args.queries else None)
    elif args.queries:
        queries = [os.path.join(qdir, q + ".sql") for q in args.queries.split(",")]
    else:
        names = list(manifest["udfs"])
        queries = sorted((os.path.join(qdir, f) for f in os.listdir(qdir) if f.endswith(".sql")
                          and any(re.search(rf"\b{n}\s*\(", open(os.path.join(qdir, f)).read(), re.I) for n in names)),
                         key=lambda p: int(re.search(r"q(\d+)", p).group(1)))
    if args.sql_aggregates and args.suite == "udfbench":
        # UDFBench's Python aggregates (aggregate_avg/count/max/median, and the table functions
        # aggregate_top and JGROUPORDERED, which also only run a SQL string and group its result
        # in pandas) replaced by the equivalent SQL: queries_sql/<q>.sql where one exists
        sqld = os.path.join(HERE, "queries_sql")
        queries = [os.path.join(sqld, os.path.basename(q)) if os.path.exists(os.path.join(sqld, os.path.basename(q)))
                   else q for q in queries]
    variants = args.variants.split(",") if args.variants else \
        ["cpython"] + manifest.get("variants", ["generic", "tailored"] + [f"no_{p}" for p in manifest["passes"]])

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "variant", "run", "run_kind", "seconds", "rows", "fallbacks", "type_retries", "matches_cpython"])
        for q in queries:
            qname = query_name(q)
            saved = {}
            if args.reference and os.path.exists(args.reference):
                with open(args.reference, "rb") as rf:
                    saved = pickle.load(rf)
            reference = saved.get(qname)
            for v in variants:
                for run in range(args.repeat):
                    try:
                        secs, rows, fb, rt = run_one(args, harness, manifest, q, v) if args.suite == "udfbench" \
                            else run_one_suite(args, manifest, q, v)
                    except Exception as e:
                        print(f"{qname:4s} {v:18s} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
                        w.writerow([qname, v, run, "cold" if run < args.cold else "hot", "", "", "", "",
                                    f"error: {type(e).__name__}"])
                        break
                    if v == "cpython" and reference is None:
                        reference = rows
                        if args.reference:
                            saved[qname] = rows
                            with open(args.reference + ".tmp", "wb") as rf:
                                pickle.dump(saved, rf)
                            os.replace(args.reference + ".tmp", args.reference)
                    ok = "" if reference is None or not comparable(q, v, manifest) else same(rows, reference)
                    print(f"{qname:4s} {v:18s} run {run}: {secs:9.3f} s  rows={len(rows) if rows is not None else 0:8d}  "
                          f"fallbacks={fb:8d}  retries={rt:8d}  matches_cpython={ok}", flush=True)
                    w.writerow([qname, v, run, "cold" if run < args.cold else "hot", f"{secs:.6f}",
                                len(rows) if rows is not None else 0, fb, rt, ok])
                    f.flush()


if __name__ == "__main__":
    main()
