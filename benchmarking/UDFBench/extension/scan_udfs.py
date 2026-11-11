#!/usr/bin/env python3
"""One scan query per UDF: the UDF alone, on the column it gets in UDFBench's queries.

    python benchmarking/UDFBench/extension/scan_udfs.py --udfbench <UDFBench repo> \\
        --db udfbench_large.duckdb --external <dataset>/externalfiles/large \\
        [--inputs scan_inputs] [--udfs clean,stem] [--variants cpython,generic,tailored] \\
        [--repeat 3] [--out scan_results.csv]

Inputs. For each UDF, its argument columns exactly as a query hands them over (e.g. stem gets
filterstopwords(keywords(lowerize(abstract))), as in q17/q18), at most --rows rows (fewer for the
slow text UDFs, see ROWS), computed once from the database and saved as Parquet in --inputs.
Inputs that are themselves UDF results are computed with the compiled tailored variants (checked
equal to CPython's elsewhere: test/, run_queries.py).

Measurement. Per UDF and variant, a fresh in-memory DuckDB holding the inputs as an ordinary
table, and the timed query

    SELECT sum(hash(<udf>(a0, a1, ...))) FROM t

-- one call per row: an in-memory table is not dictionary-compressed, so DuckDB cannot evaluate
the function once per distinct value (ExecuteFunctionState::TryExecuteDictionaryExpression), and
the sum of hashes both forces every result and checks it against CPython's. --threads n runs
SET threads = n; without it DuckDB uses its default (every core).
Reported: every run of --repeat (one row each, numbered from 0, the first --cold of them
labelled cold and the rest hot: the methodology is 2 cold runs, then the mean of 5 hot ones),
its seconds and ns per row, rows handed to CPython, type retries, and whether the checksum
equals CPython's.
"""
import argparse
import csv
import json
import os
import re
import sys
import random
import time

sys.setdlopenflags(os.RTLD_GLOBAL | os.RTLD_NOW)
import duckdb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_queries as rq  # noqa: E402

T = "_tailored"
TEXT = f"filterstopwords{T}(keywords{T}(lowerize{T}(abstract)))"
TERMS = f"frequentterms{T}(stem{T}({TEXT}), 10)"
# udf -> SQL selecting its argument columns a0, a1, ... (as the queries pass them)
INPUTS = {
    "addnoise": "select count(*) as a0 from views_stats group by artifactid",   # (q12's argument)
    "clean": "select authorlist as a0 from artifact_authorlists",
    "jsoncount": "select authorlist as a0 from artifact_authorlists",
    "lowerize": "select authorlist as a0 from artifact_authorlists",
    "removeshortterms": f"select lowerize{T}(authorlist) as a0 from artifact_authorlists",
    "jsortvalues": f"select removeshortterms{T}(lowerize{T}(authorlist)) as a0 from artifact_authorlists",
    "jsort": f"select jsortvalues{T}(removeshortterms{T}(lowerize{T}(authorlist))) as a0 from artifact_authorlists",
    "combinations": f"select clean{T}(authorlist) as a0, 2::BIGINT as a1 from artifact_authorlists "
                    f"where jsoncount{T}(authorlist) <= 50",
    "cleandate": "select date as a0 from artifacts",                  # (YYYY-MM-DD: q14, q16, q20)
    "cleandate_q12": "select date as a0 from views_stats",            # (YYYY/MM: q12's 89.9M rows, cleandate's second shape)
    "extractday": "select date as a0 from artifacts",
    "extractmonth": "select date as a0 from artifacts",
    "extractyear": "select date as a0 from artifacts",
    "extractfromdate": "select date as a0 from artifacts",
    "converttoeuro": "select fundedamount as a0, currency as a1 from projects",
    "extractclass": "select fundingstring as a0 from projects",
    "extractfunder": "select fundingstring as a0 from projects",
    "extractid": "select fundingstring as a0 from projects",
    "extractcode": "select fundingstring as a0 from projects",
    "jsonparse_q14": "select authorid as a0, 'value' as a1 from artifact_authors "
                     "where affiliation is not null and affiliation <> '[]' and authorid is not null and authorid <> '[]'",
    "jsonparse": "select x.line as a0, 'publicationdoi' as a1, 'fundinginfo' as a2 "
                 "from (select unnest(file_q13('crossref.txt','text')) as x)",
    "extractprojectid": "select (jsonparse(x.line,'publicationdoi','fundinginfo')).fundinginfo as a0 "
                        "from (select unnest(file_q13('crossref.txt','text')) as x)",
    "extractkeys": "select rec as a0, 'publicationdoi' as a1, 'fundinginfo' as a2 from (select unnest(xmlparser(x.line,'publication')) "
                   "as rec from (select unnest(file_q15('crossref.xml','text')) as x))",
    "keywords": f"select lowerize{T}(abstract) as a0 from artifact_abstracts",
    "filterstopwords": f"select keywords{T}(lowerize{T}(abstract)) as a0 from artifact_abstracts",
    "stem": f"select {TEXT} as a0 from artifact_abstracts",
    "strsplitv": f"select stem{T}({TEXT}) as a0 from artifact_abstracts",
    "frequentterms": f"select stem{T}({TEXT}) as a0, 10::BIGINT as a1 from artifact_abstracts",
    "jpack": f"select {TERMS} as a0 from artifact_abstracts",
    "jaccard_udf": f"select jpack{T}({TERMS}) as a0, lead(jpack{T}({TERMS})) over () as a1 from artifact_abstracts",
    "log_10": "select fundedamount::DOUBLE as a0 from projects",
}
# (an input named <udf>_q<N>: <udf> on the arguments query N gives it, where they differ from the
# other queries' -- the scan reports it under that name)


def udf_of(name, manifest=None):
    """(an input that is a UDF of its own -- the extension's jsonparse_q14 -- keeps its name)"""
    if manifest is not None and name in manifest["udfs"]:
        return name
    return re.sub(r"_q\d+$", "", name)


# fewer rows for the UDFs CPython takes ~1 ms per row on
ROWS = {"keywords": 50000, "filterstopwords": 50000, "stem": 20000, "strsplitv": 50000,
        "frequentterms": 50000, "jpack": 50000, "jaccard_udf": 50000}


def seed_random(con):
    """Python's random module and the compiled code's (the extension's hipy_random_seed) seeded
    alike before every run: a UDF drawing random numbers (addnoise) then gives the same results
    in every run and in every variant, CPython's included."""
    random.seed(0)
    try:
        con.execute("select hipy_random_seed(0)").fetchall()
    except duckdb.CatalogException:
        pass            # (an extension built before hipy_random_seed: nothing of its draws)


def connect(args, manifest, harness, db=":memory:", read_only=False):
    mod, Scalar, Aggregate, Table = harness
    con = duckdb.connect(db, read_only=read_only, config={"allow_unsigned_extensions": "true",
                                                         "autoinstall_known_extensions": "false",
                                                         "autoload_known_extensions": "false"})
    if getattr(args, "threads", None):
        con.execute(f"SET threads = {args.threads}")
    if not mod.createfunctions(rq._SpecialNulls(con), Scalar(), Aggregate(con), Table(con, args.external)):
        raise RuntimeError("UDFBench's createfunctions failed")
    con.execute(f"LOAD '{args.extension}'")
    return con


def build_inputs(args, manifest, harness, udfs):
    os.makedirs(args.inputs, exist_ok=True)
    con = None
    for u in udfs:
        path = os.path.join(args.inputs, f"{u}.parquet")
        if os.path.exists(path):
            continue
        if con is None:
            con = connect(args, manifest, harness, args.db, read_only=True)
        n = None if args.full_inputs else ROWS.get(u, args.rows)
        t0 = time.perf_counter()
        limit = "" if n is None else f" limit {n}"
        con.execute(f"COPY (select * from ({INPUTS[u]}){limit}) TO '{path}' (FORMAT parquet)")
        print(f"  inputs {u}: {con.execute(f'select count(*) from read_parquet(?)', [path]).fetchone()[0]} rows "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)
    if con is not None:
        con.close()


def measure(args, manifest, harness, u, variant):
    con = connect(args, manifest, harness)
    path = os.path.join(args.inputs, f"{u}.parquet")
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{path}')")
    rows = con.execute("select count(*) from t").fetchone()[0]
    cols = [c[0] for c in con.execute("describe t").fetchall()]
    fn = udf_of(u, manifest) if variant == "cpython" else f"{udf_of(u, manifest)}_{variant}"
    q = f"SELECT sum(hash({fn}({', '.join(cols)}))) FROM t"
    if variant == "sql":
        # (the UDF's SQL translation, sql_udfs.py: a macro, or for filterstopwords a whole query)
        import sql_udfs
        sql_udfs.install(con, args.udfbench)
        q = f"SELECT sum(hash({sql_udfs.QUALIFIED}{udf_of(u, manifest)}_sql({', '.join(cols)}))) FROM t"
    runs = []        # [(seconds, checksum, fallbacks, retries)] per run
    for _ in range(args.repeat):
        seed_random(con)
        fb0, rt0 = con.execute("select hipy_fallbacks(), hipy_retries()").fetchone()
        t0 = time.perf_counter()
        check = con.execute(q).fetchone()[0]
        secs = time.perf_counter() - t0
        fb, rt = con.execute("select hipy_fallbacks(), hipy_retries()").fetchone()
        runs.append((secs, check, fb - fb0, rt - rt0))
    con.close()
    return rows, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--udfbench", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--external", required=True)
    ap.add_argument("--extension", default=os.path.join(rq.REPO, "cppbackend", "build-ext", "hipy_udfbench.duckdb_extension"))
    ap.add_argument("--inputs", default="scan_inputs")
    ap.add_argument("--rows", type=int, default=200000, help="rows per input (fewer for the slowest UDFs, see ROWS)")
    ap.add_argument("--full-inputs", action="store_true",
                    help="each UDF's whole input on the dataset (use its own --inputs directory)")
    ap.add_argument("--udfs")
    ap.add_argument("--variants")
    ap.add_argument("--repeat", type=int, default=7, help="runs per UDF and variant, in one connection")
    ap.add_argument("--cold", type=int, default=2, help="how many of the first runs are labelled cold")
    ap.add_argument("--threads", type=int, help="SET threads = this (default: DuckDB's own, every core)")
    ap.add_argument("--out", default="scan_results.csv")
    args = ap.parse_args()
    args.extension = os.path.abspath(args.extension)
    args.external = os.path.abspath(args.external)
    manifest = json.load(open(os.path.join(os.path.dirname(args.extension), "manifest.json")))
    rq.install_fallbacks(args.udfbench, manifest)
    harness = rq.udfbench_harness(args.udfbench)
    udfs = args.udfs.split(",") if args.udfs else [u for u in INPUTS if udf_of(u, manifest) in manifest["udfs"]]
    build_inputs(args, manifest, harness, udfs)
    variants = args.variants.split(",") if args.variants else ["cpython"] + manifest["variants"]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["udf", "variant", "run", "run_kind", "rows", "seconds", "ns_per_row", "fallbacks", "type_retries",
                    "matches_cpython", "result_hash"])
        for u in udfs:
            ref = None
            for v in variants:
                if v == "sql":
                    import sql_udfs
                    if not sql_udfs.translatable(udf_of(u, manifest)):
                        continue
                elif v != "cpython" and v not in manifest["udfs"][udf_of(u, manifest)]["variants"]:
                    continue
                try:
                    rows, runs = measure(args, manifest, harness, u, v)
                except Exception as e:
                    print(f"{u:17s} {v:16s} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    continue
                if v == "cpython" and ref is None:
                    ref = runs[0][1]
                import sql_udfs
                comparable = not (v == "sql" and udf_of(u, manifest) in sql_udfs.RANDOM)
                for i, (secs, check, fb, rt) in enumerate(runs):
                    # (an inlined UDF drawing random numbers cannot give CPython's: not compared)
                    ok = "" if ref is None or not comparable else check == ref
                    kind = "cold" if i < args.cold else "hot"
                    print(f"{u:17s} {v:16s} run {i} ({kind}) {rows:8d} rows {secs:9.3f} s "
                          f"{1e9 * secs / max(rows, 1):10.0f} ns/row  fallbacks={fb} retries={rt} matches_cpython={ok}",
                          flush=True)
                    w.writerow([u, v, i, kind, rows, f"{secs:.6f}", f"{1e9 * secs / max(rows, 1):.1f}", fb, rt, ok, check])
                f.flush()


if __name__ == "__main__":
    main()
