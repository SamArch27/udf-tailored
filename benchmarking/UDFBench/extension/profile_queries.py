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


def normalize(prof):
    """(latency, top-level operators) of a profile in DuckDB 1.x's format (`latency`, `children`,
    `operator_timing`, `operator_type`, `operator_cardinality`) or 2.0's (`query.total_time`,
    `operator`, `timing`, `type`, `intermediate_rows`); 2.0's operators are rewritten into 1.x's
    keys in place."""
    if "operator" in prof and isinstance(prof["operator"], list):
        for top in prof["operator"]:
            for op in operators(top):
                op.setdefault("operator_timing", op.get("timing", 0.0))
                op.setdefault("operator_type", op.get("type"))
                op.setdefault("operator_cardinality", op.get("intermediate_rows"))
        return prof.get("query", {}).get("total_time", 0.0), prof["operator"]
    return prof.get("latency", 0.0), prof.get("children", [])


def aliases_of_calls(sql, call_re):
    """The output names the query gives to calls matching `call_re`: `f(...) AS name` (or
    `f(...) name`). DuckDB 2.0's profile lists a projection's output names, not its expressions,
    so these stand for the calls there."""
    out = set()
    for m in call_re.finditer(sql or ""):
        depth, i = 1, m.end()
        while i < len(sql) and depth:
            depth += {"(": 1, ")": -1}.get(sql[i], 0)
            i += 1
        a = re.match(r"\s*(?:as\s+)?([A-Za-z_]\w*)", sql[i:], re.I)
        if a and a.group(1).lower() not in ("from", "where", "group", "order", "limit", "and", "or", "as",
                                            "then", "else", "end", "on", "when", "having", "union"):
            out.add(a.group(1).lower())
    return out


def classify(op, udf_re, lib_re, udf_names=(), lib_names=()):
    info = op.get("extra_info", {})
    text = " ".join(str(v) for v in info.values())
    names = set()
    for key in ("Projections", "Expression", "Aggregates"):
        v = info.get(key)
        for item in (v if isinstance(v, list) else [v] if v else []):
            names.add(str(item).strip().lower())
    if lib_re.search(text) or names & set(lib_names):
        return "python"
    if udf_re.search(text) or names & set(udf_names):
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
        latency, children = normalize(prof)
        sql = prof.get("query", {}).get("sql") if isinstance(prof.get("query"), dict) else None
        udf_names, lib_names = aliases_of_calls(sql, udf_re), aliases_of_calls(sql, lib_re)
        buckets = {"udf": 0.0, "python": 0.0, "duckdb": 0.0}
        for child in children:
            for op in operators(child):
                buckets[classify(op, udf_re, lib_re, udf_names, lib_names)] += op.get("operator_timing", 0.0)
        total = sum(buckets.values()) or 1e-9
        ops = []
        for child in children:
            for op in operators(child):
                info = op.get("extra_info", {})
                what = info.get("Projections") or info.get("Expression") or info.get("Function") or \
                    info.get("Aggregates") or info.get("Join Type") or info.get("Conditions") or ""
                ops.append((op.get("operator_timing", 0.0), op.get("operator_type") or op.get("operator_name"),
                            " ".join(str(what).split())[:110], op.get("operator_cardinality")))
        ops.sort(reverse=True)
        rows.append((int(q[1:]), q, variant, latency, buckets, total, ops[:args.top]))
    print(f"{'query':5} {'variant':16} {'latency s':>10}   {'udf':>14} {'python lib':>14} {'duckdb':>14}")
    for _, q, v, lat, b, total, top in sorted(rows, key=lambda r: (r[0], r[2] != "cpython", r[2])):
        cells = "".join(f"{b[k]:7.2f}s {100 * b[k] / total:4.0f}% " for k in ("udf", "python", "duckdb"))
        print(f"{q:5} {v:16} {lat:10.2f}   {cells}")
        for t, typ, what, card in top:
            print(f"        {t:8.2f}s {100 * t / total:4.0f}%  {typ:18} rows={card}  {what}")


if __name__ == "__main__":
    main()
