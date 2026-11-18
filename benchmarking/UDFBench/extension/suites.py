"""The benchmarks besides UDFBench whose queries run end to end, with the same variants:

  qure    TPC-H with the 27 GitHub-sourced Python UDFs of the QURE paper (benchmarking/QURE/python,
          as the authors give them: PySpark files, one UDF `udf_0` and one query each). Data:
          DuckDB's own TPC-H generator (`CALL dbgen(sf=...)`), --sf (default 10).
  zillow  the Zillow queries of QFusor (EDBT 2026), Q11-Q14, and the UDFs they call
          (benchmarking/Zillow: queries.sql and udfs.py, from its artifacts), over the zillow table
          of its Zenodo dataset
          (https://zenodo.org/records/15608271, artifacts.tar.gz).

Each UDF is the authors' code; what is changed to run it, and why, is listed in FIXES below and
in the README. A suite gives build_extension.py its UDFs (SQL name, Python function, argument and
result SQL types) and run_queries.py its queries and its CPython registration.
"""
import ast
import builtins
import linecache
import math
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(os.path.dirname(HERE))
QURE_DIR = os.path.join(BENCH, "QURE", "python")
ZILLOW_DIR = os.path.join(BENCH, "Zillow")
SUITES = ("udfbench", "qure", "zillow")

# what is changed in the authors' code to run it (also in the README)
FIXES = {
    "qure_q2": "calls exp() and sqrt() unqualified with only `import math` (a NameError on every row, in "
               "Spark as here): `from math import exp, sqrt` added",
    "qure_q14": "calls sqrt(), acos(), atan2(), cos(), sin() unqualified with only `import math`: "
                "`from math import ...` added for them",
    "zillow": "QFusor's udfs.py has no imports: `import math` added (extract_ba calls math.ceil)",
}


def _module(name, src, filename):
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    mod = types.ModuleType(name)
    mod.__file__ = filename
    sys.modules[name] = mod
    exec(compile(src, filename, "exec"), mod.__dict__)
    return mod


# ---- QURE: TPC-H + GitHub-sourced UDFs -------------------------------------------------------

# Spark's result type (the @udf decorator) as SQL; the undecorated UDFs return what Spark's
# default (StringType) would not hold: their own result, a float (round) or a str
SPARK_TYPES = {"StringType": "VARCHAR", "IntegerType": "BIGINT", "DoubleType": "DOUBLE", "LongType": "BIGINT"}
UNDECORATED_RETURNS = {2: "DOUBLE", 10: "VARCHAR", 14: "DOUBLE", 18: "DOUBLE", 21: "DOUBLE", 23: "VARCHAR",
                       27: "VARCHAR"}
# the TPC-H columns as the database holds them (create_tpch_db: decimals as DOUBLE, as Spark's
# DoubleType columns the UDFs were written for -- `l_extendedprice * (1.0 - l_discount)` fails on
# a Decimal -- and integers as BIGINT)
TPCH_COLUMNS = {
    "lineitem": {"l_orderkey": "BIGINT", "l_partkey": "BIGINT", "l_suppkey": "BIGINT", "l_linenumber": "BIGINT",
                 "l_quantity": "DOUBLE", "l_extendedprice": "DOUBLE", "l_discount": "DOUBLE", "l_tax": "DOUBLE",
                 "l_returnflag": "VARCHAR", "l_linestatus": "VARCHAR", "l_shipdate": "DATE", "l_commitdate": "DATE",
                 "l_receiptdate": "DATE", "l_shipinstruct": "VARCHAR", "l_shipmode": "VARCHAR", "l_comment": "VARCHAR"},
    "orders": {"o_orderkey": "BIGINT", "o_custkey": "BIGINT", "o_orderstatus": "VARCHAR", "o_totalprice": "DOUBLE",
               "o_orderdate": "DATE", "o_orderpriority": "VARCHAR", "o_clerk": "VARCHAR", "o_shippriority": "BIGINT",
               "o_comment": "VARCHAR"},
}
_COLUMN_TYPE = {c: t for cols in TPCH_COLUMNS.values() for c, t in cols.items()}


def _qure_source(n):
    return open(os.path.join(QURE_DIR, f"q{n}.py"), encoding="utf-8").read()


def qure_numbers():
    return sorted(int(m.group(1)) for f in os.listdir(QURE_DIR) if (m := re.fullmatch(r"q(\d+)\.py", f)))


def qure_query(n):
    """The query as the authors wrote it, its UDF under its SQL name qure_q<n>."""
    m = re.search(r'query\s*=\s*"""(.*?)"""', _qure_source(n), re.S)
    sql = " ".join(m.group(1).split()).rstrip(";")
    return re.sub(r"\budf_0\s*\(", f"qure_q{n}(", sql) + ";"


def load_qure(n):
    """udf_0 of q<n>.py as a plain function named qure_q<n>: the file without PySpark (its imports,
    the @udf decorator, the query string and the compose_* functions), so that it runs on CPython
    and HiPy can read its source. FIXES: math functions called unqualified get imported."""
    tree = ast.parse(_qure_source(n))
    body = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if (mod or "").startswith("pyspark"):
                continue
            node.names = [a for a in node.names if not a.name.startswith("pyspark")]
            if node.names:
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "udf_0":
            node.decorator_list = []
            node.name = f"qure_q{n}"
            body.append(node)
    fn = next(b for b in body if isinstance(b, ast.FunctionDef))
    # (q2, q14: math's functions called by their bare names)
    bound = {a.arg for a in fn.args.args} | {t.id for t in ast.walk(fn) if isinstance(t, ast.Name)
                                               and isinstance(t.ctx, ast.Store)}
    free = sorted({t.id for t in ast.walk(fn) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load)
                   and t.id not in bound and not hasattr(builtins, t.id) and t.id not in ("math",) and hasattr(math, t.id)})
    if free:
        body.insert(0, ast.ImportFrom(module="math", names=[ast.alias(name=x) for x in free], level=0))
    src = ast.unparse(ast.Module(body=body, type_ignores=[]))
    return getattr(_module(f"qure_q{n}", src, f"<qure:q{n}>"), f"qure_q{n}")


def qure_signature(n):
    """([argument SQL types], result SQL type) of q<n>'s UDF: the columns its query passes it."""
    src = _qure_source(n)
    dec = re.search(r"@udf\((\w+)\(\)\)", src)
    ret = SPARK_TYPES[dec.group(1)] if dec else UNDECORATED_RETURNS[n]
    call = re.search(r"udf_0\s*\(([^)]*)\)", qure_query(n).replace(f"qure_q{n}(", "udf_0("))
    args = [_COLUMN_TYPE[c.strip().split(".")[-1]] for c in call.group(1).split(",")]
    return args, ret


def qure_udfs():
    """[(sql name, function name, [arg SQL types], result SQL type)]"""
    return [(f"qure_q{n}", f"qure_q{n}", *qure_signature(n)) for n in qure_numbers()]


def create_tpch_db(path, sf):
    """TPC-H at scale factor `sf` by DuckDB's tpch extension, lineitem and orders as the UDFs take
    them (TPCH_COLUMNS: decimals as DOUBLE, integers as BIGINT)."""
    import duckdb
    tmp = path + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
    con = duckdb.connect(tmp, config={"allow_unsigned_extensions": "true"})
    if os.environ.get("HIPY_TPCH_EXTENSION"):
        # (a tpch extension built from DuckDB's source, where extensions.duckdb.org is not reachable)
        con.execute(f"LOAD '{os.environ['HIPY_TPCH_EXTENSION']}'")
    else:
        con.execute("INSTALL tpch")
        con.execute("LOAD tpch")
    con.execute(f"CALL dbgen(sf = {sf})")
    for table, cols in TPCH_COLUMNS.items():
        sel = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in cols.items())
        con.execute(f"CREATE TABLE {table}_t AS SELECT {sel} FROM {table}")
        con.execute(f"DROP TABLE {table}")
        con.execute(f"ALTER TABLE {table}_t RENAME TO {table}")
    for t in ("customer", "nation", "part", "partsupp", "region", "supplier"):
        con.execute(f"DROP TABLE IF EXISTS {t}")
    con.execute("CHECKPOINT")
    con.close()
    os.replace(tmp, path)


# ---- Zillow (QFusor) ------------------------------------------------------------------------

# QFusor's Zillow queries Q11-Q13. Q14 is left out: it calls fix_url, which QFusor's udfs.py does
# not define, and its to_int(strip_commas(strip_dollar_sign(price))) raises in CPython on the Zenodo
# data ('$699,900+': int() rejects the '+'), so it cannot run as written
ZILLOW_QUERIES = ("q11", "q12", "q13")


def _zillow_module():
    if "zillow_udfs" in sys.modules:
        return sys.modules["zillow_udfs"]
    src = open(os.path.join(ZILLOW_DIR, "udfs.py"), encoding="utf-8").read()
    return _module("zillow_udfs", src, "<zillow:udfs>")


ZILLOW_RECORD = "https://zenodo.org/records/15608271"
ZILLOW_ARCHIVE = "https://zenodo.org/api/records/15608271/files/artifacts.tar.gz/content"
ZILLOW_SIZES = ("small", "medium", "large")


def fetch_zillow(size, dest):
    """artifacts/zillow/zillow_<size>.csv out of QFusor's Zenodo archive (3.7 GB, read as a
    stream: nothing else of it is written to disk) into `dest`."""
    import shutil
    import tarfile
    import urllib.request
    want = f"artifacts/zillow/zillow_{size}.csv"
    tmp = dest + ".part"
    with urllib.request.urlopen(ZILLOW_ARCHIVE) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for member in tar:
            if member.name == want:
                with tar.extractfile(member) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 24)
                os.replace(tmp, dest)
                return dest
    raise FileNotFoundError(f"{want} is not in {ZILLOW_ARCHIVE}")


def create_zillow_db(path, csv):
    """The zillow table of QFusor's queries from one of its CSV files: every column text, as in
    the file, the names with underscores for spaces (facts_and_features, real_estate_provider)."""
    import duckdb
    tmp = path + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
    con = duckdb.connect(tmp)
    cols = con.execute(f"DESCRIBE SELECT * FROM read_csv('{csv}', header = true, all_varchar = true)").fetchall()
    sel = ", ".join(f'"{c[0]}" AS {c[0].replace(" ", "_")}' for c in cols)
    con.execute(f"CREATE TABLE zillow AS SELECT {sel} FROM read_csv('{csv}', header = true, all_varchar = true)")
    con.execute("CHECKPOINT")
    con.close()
    os.replace(tmp, path)


def load_zillow(name):
    return getattr(_zillow_module(), name)


def zillow_query(q):
    """Q<n> of QFusor's Zillow queries (Q11-Q14), as written."""
    sql = open(os.path.join(ZILLOW_DIR, "queries.sql"), encoding="utf-8").read()
    n = int(q[1:])
    m = re.search(rf"--\s*\n--\s*Q{n} \([^\n]*\n--\s*\n(.*?)(?=\n-+\s*\n-+\s*Q\d+ |\Z)", sql, re.S)
    return m.group(1).strip()


# the Zillow UDFs the queries call, with the types they are called with (the zillow table's
# columns are text, as the CSV has them; bedrooms, the result of extract_bd, is an int)
ZILLOW_UDFS = {
    "extract_bd": (["VARCHAR"], "BIGINT"), "extract_ba": (["VARCHAR"], "BIGINT"), "extract_sqft": (["VARCHAR"], "BIGINT"),
    "extract_price": (["VARCHAR"], "BIGINT"), "extract_pcode": (["VARCHAR"], "VARCHAR"),
    "extract_offer": (["VARCHAR"], "VARCHAR"), "strip": (["VARCHAR"], "VARCHAR"), "to_lower": (["VARCHAR"], "VARCHAR"),
    "replace_o_a": (["VARCHAR"], "VARCHAR"), "strip_dollar_sign": (["VARCHAR"], "VARCHAR"),
    "strip_commas": (["VARCHAR"], "VARCHAR"), "to_int": (["VARCHAR"], "BIGINT"), "add_one": (["BIGINT"], "BIGINT"),
    "sub_one": (["BIGINT"], "BIGINT"),
}


def zillow_udfs():
    return [(n, n, a, r) for n, (a, r) in ZILLOW_UDFS.items()]


def load(module, fn_name, udfbench=None):
    """A suite's UDF by its manifest entry's module and function name."""
    if module == "qure":
        return load_qure(int(fn_name[len("qure_q"):]))
    if module == "zillow":
        return load_zillow(fn_name)
    raise KeyError(module)


def register_cpython(con, suite, null_handling="default"):
    """The suite's UDFs as CPython functions under their SQL names, as the queries call them --
    with DuckDB's default NULL handling (a NULL argument gives NULL without calling the UDF), as
    the compiled variants handle a NULL (Zillow's CSV has empty fields; TPC-H has no NULLs)."""
    entries = qure_udfs() if suite == "qure" else zillow_udfs()
    for sql_name, fn_name, args, ret in entries:
        fn = load(suite, fn_name)
        con.create_function(sql_name, fn, args, ret, null_handling=null_handling)
