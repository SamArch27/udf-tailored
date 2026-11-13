#!/usr/bin/env python3
"""The paper's progressive measurement: CPython, HiPy, each optimization added in the architecture
figure's order, and Tailored, per UDF (scan queries) and per UDFBench query.

    python benchmarking/UDFBench/extension/progressive.py steps --extension <ext>/hipy_udfbench.duckdb_extension
    python benchmarking/UDFBench/extension/progressive.py scans --extension ... --udfbench ... --db ... \\
        --external ... --inputs scan_inputs --rounds 3 --out progressive_scans.csv
    python benchmarking/UDFBench/extension/progressive.py queries --extension ... --rounds 2 --out progressive_queries.csv

The extension is built with build_extension.py --variant-set progressive: one cumulative chain of
variants (hipy, t_guard, t_unbox, t_copy, t_pipe, s_guard, s_fold, x_hotcold, x_phf, x_bloom,
tailored). A UDF has one kind of hint, so most steps leave its code as it was: its progression
is the steps whose generated code differs from the step before (compared after renaming the
compiler's numbered identifiers), each measured once. Its lane is the kind of specialization its
steps belong to; a UDF without a type gets the unboxing, copy elision and pipelining steps as one
"general passes" step. A query's progression is the steps that change any of its UDFs. HiPy compiles
every UDF: one it cannot compile (JSON without a type) hands every row to CPython (the fallback
flag). A step's time is a scan's total seconds over its input and the same per row. --threads n:
SET threads = n for scans and queries (without it, DuckDB's default: every core).

queries --suite qure / zillow: the TPC-H queries with the QURE paper's UDFs, or QFusor's Zillow
queries (suites.py), --db their database. --end-to-end: only CPython, HiPy, Tailored and the
inlined SQL, not the steps between (the multi-threaded runs).
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

CHAIN = ["hipy", "t_guard", "t_unbox", "t_copy", "t_pipe", "s_guard", "s_fold", "x_phf", "x_bloom", "x_simd", "x_hotcold",
         "x_regex", "x_tries", "tailored"]
LABEL = {"cpython": "CPython", "hipy": "HiPy", "t_guard": "+ type specialization", "t_unbox": "+ object unboxing",
         "t_copy": "+ copy elision", "t_pipe": "+ operator pipelining", "general": "+ general passes",
         "s_guard": "+ shape guard", "s_fold": "+ constant folding",
         "x_phf": "+ perfect hash specialization", "x_bloom": "+ Bloom filter", "x_simd": "+ SIMD/vectorization",
         "x_hotcold": "+ hot/cold key separation", "x_regex": "+ regex compilation", "x_tries": "+ suffix trie",
         "tailored": "Tailored", "sql": "Inlined SQL"}
LANE_OF_STEP = {"t_guard": "type", "t_unbox": "type", "t_copy": "type", "t_pipe": "type", "s_guard": "shape",
                "s_fold": "shape", "x_phf": "structure", "x_bloom": "structure", "x_simd": "structure",
                "x_hotcold": "structure", "x_regex": "structure", "x_tries": "structure"}
# (UDFBench queries: their UDFs, by the names in the manifest)
QDIR = None
# UDFBench queries left out: q17 (it runs out of memory at the large scale with CPython's UDFs,
# and on the small scale returns no rows)
EXCLUDED_QUERIES = {"q17"}
END_TO_END = ("cpython", "hipy", "tailored", "sql")


def default_queries(udfbench, suite="udfbench"):
    """Every query of a suite: UDFBench's (but EXCLUDED_QUERIES; one without a compiled UDF runs as
    CPython in every variant), or another suite's (suites.py)."""
    if suite != "udfbench":
        import run_queries
        return [q for q, _ in run_queries.suite_queries(suite)]
    qdir = os.path.join(udfbench, "engines", "duckdb", "queries")
    return sorted((f[:-4] for f in os.listdir(qdir) if re.fullmatch(r"q\d+\.sql", f) and f[:-4] not in EXCLUDED_QUERIES),
                  key=lambda q: int(q[1:]))


def _variant_code(src, udf, variant):
    """The normalized code of one variant's namespace in udf_<udf>.cpp, or None if not built."""
    m = re.search(rf"(?m)^namespace hipy_{re.escape(udf)}_{re.escape(variant)} \{{\n", src)
    if m is None:
        return None
    nxt = re.search(rf"(?m)^namespace hipy_{re.escape(udf)}_\w+ \{{\n", src[m.end():])
    body = src[m.end(): m.end() + nxt.start()] if nxt else src[m.end():]
    if nxt is None and "\nvoid hipy_register_" in body:
        body = body[:body.index("\nvoid hipy_register_")]       # (the extension's registration code)
    body = body.replace(f"{udf}_{variant}", f"{udf}_V")
    body = re.sub(r"([A-Za-z_])\d+", r"\1N", body)
    # (as a multiset of lines: the compiler's order of declarations and helper functions varies
    # from one compilation to the next)
    # (the last namespace is followed by the extension's registration code: not the variant's)
    return tuple(sorted(l.strip() for l in body.splitlines() if l.strip() and not re.match(r"\s*hipy_\w+::register_", l)))


def udf_steps(ext_dir, manifest, udf):
    """(lane, [(step, variant whose code it is)]) for one UDF: HiPy first, Tailored last."""
    path = os.path.join(ext_dir, f"udf_{udf}.cpp")
    src = open(path).read()
    code = {v: _variant_code(src, udf, v) for v in CHAIN}
    kept, prev = [], None
    for v in CHAIN:
        c = code[v]
        if v == "hipy":
            kept.append(("hipy", "hipy" if c is not None else "cpython"))
            prev = c
            continue
        if c is None or c == prev:
            continue
        kept.append((v, v))
        prev = c
    lanes = {LANE_OF_STEP[s] for s, _ in kept if s in LANE_OF_STEP and s not in ("t_unbox", "t_copy", "t_pipe")}
    lane = "type" if "type" in lanes or "t_guard" in [s for s, _ in kept] else \
        "shape" if "shape" in lanes else "structure" if "structure" in lanes else None
    if lane != "type":
        # (no type: unboxing, copy elision and pipelining are one step, the general passes)
        gen = [s for s, _ in kept if s in ("t_unbox", "t_copy", "t_pipe")]
        if gen:
            kept = [(s, v) for s, v in kept if s not in ("t_unbox", "t_copy", "t_pipe")]
            kept.insert(1, ("general", "t_pipe"))
    if lane is None and code["tailored"] != code["t_pipe"]:
        lane = "structure"          # (regex compilation or suffix tries only)
    if kept[-1][0] != "tailored":
        # (Tailored's code is the last step's: measured once, shown under both names)
        kept.append(("tailored", kept[-1][1]))
    return lane or "none", kept


def all_steps(ext_dir):
    manifest = json.load(open(os.path.join(ext_dir, "manifest.json")))
    return {u: udf_steps(ext_dir, manifest, u) for u in manifest["udfs"] if os.path.exists(os.path.join(ext_dir, f"udf_{u}.cpp"))}


def query_udfs(udfbench, manifest, q, suite="udfbench"):
    if suite == "udfbench":
        sql = open(os.path.join(udfbench, "engines", "duckdb", "queries", q + ".sql")).read()
    else:
        import run_queries
        sql = dict(run_queries.suite_queries(suite))[q]
    return [n for n, i in manifest["udfs"].items() if i.get("suite", "udfbench") == suite
            and re.search(rf"\b{re.escape(n)}\s*\(", sql, re.I)]


def query_steps(steps, udfs):
    """The chain steps that change any of the query's UDFs, each with the variant that is that step."""
    changed = {v for u in udfs for _, v in steps[u][1]}
    kept = [("hipy", "hipy")] + [(v, v) for v in CHAIN[1:] if v in changed]
    if kept[-1][0] != "tailored":
        kept.append(("tailored", "tailored"))
    return kept


def _scan(args, udf, variants, out):
    cmd = [sys.executable, os.path.join(HERE, "scan_udfs.py"), "--udfbench", args.udfbench, "--db", args.db,
           "--external", args.external, "--inputs", args.inputs, "--extension", args.extension,
           "--udfs", udf, "--variants", ",".join(variants), "--repeat", str(args.repeat), "--cold", str(args.cold),
           "--out", out] + (["--threads", str(args.threads)] if args.threads else []) + \
        (["--full-inputs"] if args.full_inputs else [])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return list(csv.DictReader(open(out)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("steps", "scans", "queries"))
    ap.add_argument("--extension", required=True)
    ap.add_argument("--udfbench")
    ap.add_argument("--db")
    ap.add_argument("--external")
    ap.add_argument("--inputs", default="scan_inputs")
    ap.add_argument("--full-inputs", action="store_true", help="scans: each UDF's whole input (scan_udfs.py)")
    ap.add_argument("--udfs", help="scan inputs (default: every one scan_udfs.py has for a built UDF)")
    ap.add_argument("--queries", help="default: every query of the suite (UDFBench's but q17)")
    ap.add_argument("--suite", choices=("udfbench", "qure", "zillow"), default="udfbench")
    ap.add_argument("--end-to-end", action="store_true",
                    help="queries: CPython, HiPy, Tailored and the inlined SQL only (no steps between)")
    ap.add_argument("--rounds", type=int, default=3, help="rounds, variant order reversed every other round")
    ap.add_argument("--only", help="queries: run only these variants (e.g. cpython: more CPython runs)")
    ap.add_argument("--first-round", type=int, default=0, help="number the rounds from here (to resume, or to run one round at a time)")
    ap.add_argument("--repeat", type=int, default=7, help="runs per variant per round, one after the other")
    ap.add_argument("--cold", type=int, default=2, help="how many of a variant's first runs are labelled cold")
    ap.add_argument("--threads", type=int, help="SET threads = this (default: DuckDB's own, every core)")
    ap.add_argument("--out", default="progressive.csv")
    args = ap.parse_args()
    args.extension = os.path.abspath(args.extension)
    ext_dir = os.path.dirname(args.extension)
    steps = all_steps(ext_dir)
    manifest = json.load(open(os.path.join(ext_dir, "manifest.json")))
    if args.what == "steps":
        for u, (lane, kept) in sorted(steps.items(), key=lambda kv: (kv[1][0], kv[0])):
            print(f"{u:24s} {lane:9s} " + " -> ".join(s if s == v else f"{s}={v}" for s, v in kept))
        return
    sys.path.insert(0, HERE)
    import scan_udfs
    import sql_udfs
    out_f = open(args.out, "w", newline="")
    w = csv.writer(out_f)
    if args.what == "scans":
        w.writerow(["udf", "lane", "step", "step_label", "variant", "round", "run", "run_kind", "rows", "seconds",
                    "ns_per_row", "fallbacks", "type_retries", "matches_cpython"])
        inputs = args.udfs.split(",") if args.udfs else \
            [u for u in scan_udfs.INPUTS if scan_udfs.udf_of(u, manifest) in steps]
        tmp = args.out + ".tmp.csv"
        for r in range(args.first_round, args.first_round + args.rounds):
            for inp in inputs:
                lane, kept = steps[scan_udfs.udf_of(inp, manifest)]
                variants = ["cpython"] + sorted({v for _, v in kept if v != "cpython"}, key=CHAIN.index)
                # (and the UDF translated into SQL, where it has a translation: sql_udfs.py)
                if sql_udfs.translatable(scan_udfs.udf_of(inp, manifest)):
                    variants.append("sql")
                    kept = kept + [("sql", "sql")]
                if r % 2:
                    variants = variants[::-1]
                res = {}
                for row in _scan(args, inp, variants, tmp):
                    res.setdefault(row["variant"], []).append(row)
                for s, v in [("cpython", "cpython")] + kept:
                    for row in res.get(v, []):
                        w.writerow([inp, lane, s, LABEL[s], v, r, row["run"], row["run_kind"], row["rows"], row["seconds"],
                                    row["ns_per_row"], row["fallbacks"], row["type_retries"], row["matches_cpython"]])
                out_f.flush()
                print(f"round {r} {inp}: " + ", ".join(
                    f"{v}={sum(float(x['ns_per_row']) for x in res[v] if x['run_kind'] == 'hot') / max(1, sum(x['run_kind'] == 'hot' for x in res[v])):.0f}"
                    for v in variants if v in res) + " ns/row (hot mean)", flush=True)
        os.remove(tmp)
    else:
        w.writerow(["query", "udfs", "step", "step_label", "variant", "round", "run", "run_kind", "seconds", "rows",
                    "fallbacks", "type_retries", "matches_cpython"])
        queries = args.queries.split(",") if args.queries else default_queries(args.udfbench, args.suite)
        tmp = args.out + ".tmp.csv"
        for r in range(args.first_round, args.first_round + args.rounds):
            for q in queries:
                udfs = query_udfs(args.udfbench, manifest, q, args.suite)
                kept = query_steps(steps, udfs)
                # (the inlined variant: where every compiled UDF the query calls has a SQL translation)
                if udfs and all(sql_udfs.translatable(u) for u in udfs):
                    kept = kept + [("sql", "sql")]
                if args.end_to_end:
                    kept = [(s, v) for s, v in kept if s in END_TO_END]
                # (CPython -- minutes per query -- in the first round only, which also checks every
                # variant's result against it: run_queries.py compares to the first CPython run)
                variants = (["cpython"] if r == 0 else []) + [v for _, v in kept]
                variants = list(dict.fromkeys(variants))
                if args.only:
                    variants = [v for v in variants + args.only.split(",") if v in args.only.split(",")]
                    variants = list(dict.fromkeys(variants))
                if r % 2:
                    variants = variants[::-1]
                # one run_queries.py per variant (each run is a fresh connection anyway), its runs
                # saved in a file of their own as soon as they are done: a query's steps can take
                # hours, and a run started again on the same machine resumes at the first variant
                # not done (CPython's result, which every variant is checked against, is kept in
                # <out>.r<round>.<query>.ref.pkl)
                part = f"{args.out}.r{r}.{q}"
                rows = []
                for v in variants:
                    done = f"{part}.{v}.csv"
                    if not os.path.exists(done):
                        cmd = [sys.executable, os.path.join(HERE, "run_queries.py"), "--udfbench", args.udfbench,
                               "--suite", args.suite, "--db", args.db,
                               *(["--external", args.external] if args.external else []), "--extension", args.extension,
                               "--queries", q, "--variants", v, "--repeat", str(args.repeat), "--cold", str(args.cold),
                               *(["--threads", str(args.threads)] if args.threads else []),
                               "--reference", f"{part}.ref.pkl", "--no-dictionary", "--out", tmp]
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                        os.replace(tmp, done)
                    rows += list(csv.DictReader(open(done)))
                for s, v in [("cpython", "cpython")] + kept:
                    for row in rows:
                        if row["variant"] == v:
                            w.writerow([q, "+".join(udfs), s, LABEL[s], v, r, row["run"], row["run_kind"], row["seconds"],
                                        row["rows"], row["fallbacks"], row["type_retries"], row["matches_cpython"]])
                out_f.flush()
                best = {}
                for row in rows:
                    best[row["variant"]] = min(best.get(row["variant"], 1e18), float(row["seconds"]))
                print(f"round {r} {q}: " + ", ".join(f"{v}={best[v]:.2f}s" for v in variants if v in best), flush=True)
        for r in range(args.first_round, args.first_round + args.rounds):
            for q in queries:
                for p in glob.glob(glob.escape(f"{args.out}.r{r}.{q}.") + "*"):
                    os.remove(p)


if __name__ == "__main__":
    main()
