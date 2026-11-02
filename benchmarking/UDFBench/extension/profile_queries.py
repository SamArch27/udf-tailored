#!/usr/bin/env python3
"""Where a query's time goes, from the DuckDB profiles run_queries.py --profile-dir saves.

    python benchmarking/UDFBench/extension/profile_queries.py <profile dir> [--manifest m.json]

Every operator's own time (DuckDB's operator_timing: the operator and the expressions it
evaluates, not its children) is put in one bucket by what its expressions call:

    udf      a UDFBench UDF (scalar or per-row table function; CPython or compiled)
    python   one of UDFBench's other Python functions: file readers, xmlparser, k-means, ...
    duckdb   everything else (scans, joins, aggregates, casts, unnest, ...)

An operator calling both a UDF and another Python function counts as python. Prints, per query
and variant, the query's latency and the share of each bucket.
"""
import argparse
import json
import os
import re

PYTHON_LIB = ["file", "file_q6", "file_q7", "file_q13", "file_q15", "file_q18", "file_q18b", "xmlparser",
              "kmeans_iterative", "kmeans_recursive", "pivot_udf", "getstats", "output", "aggregate_avg",
              "aggregate_count", "aggregate_max", "aggregate_median", "aggregate_top", "jgroupordered", "addnoise"]


def operators(node):
    yield node
    for c in node.get("children", []):
        yield from operators(c)


def classify(op, udf_re, lib_re):
    text = " ".join(str(v) for v in op.get("extra_info", {}).values())
    if lib_re.search(text):
        return "python"
    if udf_re.search(text):
        return "udf"
    return "duckdb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile_dir")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                                       "cppbackend", "build-ext", "manifest.json"))
    ap.add_argument("--top", type=int, default=0, help="also list each profile's N most expensive operators")
    args = ap.parse_args()
    manifest = json.load(open(args.manifest))
    names = list(manifest["udfs"]) + ["stem", "jsonparse_q14", "jsonparse", "combinations", "strsplitv", "extractkeys",
                                      "extractfromdate"]
    udf_re = re.compile(r"\b(" + "|".join(sorted(set(names), key=len, reverse=True)) + r")(_\w+)?\(", re.I)
    lib_re = re.compile(r"\b(" + "|".join(PYTHON_LIB) + r")\(", re.I)
    rows = []
    for f in sorted(os.listdir(args.profile_dir)):
        if not f.endswith(".json"):
            continue
        q, variant = f[:-5].split("_", 1)
        prof = json.load(open(os.path.join(args.profile_dir, f)))
        buckets = {"udf": 0.0, "python": 0.0, "duckdb": 0.0}
        for child in prof.get("children", []):
            for op in operators(child):
                buckets[classify(op, udf_re, lib_re)] += op.get("operator_timing", 0.0)
        total = sum(buckets.values()) or 1e-9
        ops = []
        for child in prof.get("children", []):
            for op in operators(child):
                info = op.get("extra_info", {})
                what = info.get("Projections") or info.get("Expression") or info.get("Function") or \
                    info.get("Aggregates") or info.get("Join Type") or info.get("Conditions") or ""
                ops.append((op.get("operator_timing", 0.0), op.get("operator_type") or op.get("operator_name"),
                            " ".join(str(what).split())[:110], op.get("operator_cardinality")))
        ops.sort(reverse=True)
        rows.append((int(q[1:]), q, variant, prof.get("latency", 0.0), buckets, total, ops[:args.top]))
    print(f"{'query':5} {'variant':16} {'latency s':>10}   {'udf':>14} {'python lib':>14} {'duckdb':>14}")
    for _, q, v, lat, b, total, top in sorted(rows, key=lambda r: (r[0], r[2] != "cpython", r[2])):
        cells = "".join(f"{b[k]:7.2f}s {100 * b[k] / total:4.0f}% " for k in ("udf", "python", "duckdb"))
        print(f"{q:5} {v:16} {lat:10.2f}   {cells}")
        for t, typ, what, card in top:
            print(f"        {t:8.2f}s {100 * t / total:4.0f}%  {typ:18} rows={card}  {what}")


if __name__ == "__main__":
    main()
