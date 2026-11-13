#!/usr/bin/env python3
"""Every measurement of the paper, end to end, into one directory:

    python benchmarking/UDFBench/extension/paper_experiments.py --udfbench <UDFBench> --db <large.duckdb> \\
        --external <externalfiles/large> --duckdb-src <duckdb v2.0.0 source> --out <dir> [--full-inputs]

  1. build     the progressive extension (build_extension.py --variant-set progressive): the UDFs
               of UDFBench, of TPC-H/QURE and of Zillow (suites.py)
     data      the TPC-H database (DuckDB's dbgen, --sf, default 10) and the Zillow one (QFusor's
               Zenodo archive, zillow_<--zillow-size>.csv, default small), unless they exist
  2. steps     each UDF's progression (progressive.py steps); --expected-steps stops on a difference
  3. scans     each UDF alone over its input: CPython and every step of its progression
  4. queries   end to end, the queries of UDFBench (all but q17), TPC-H/QURE (27) and Zillow (QFusor's
               Q11-Q14), at each --threads count: with one thread CPython, every step of the
               query's progression and the inlined SQL; with more, CPython, HiPy, Tailored and the
               inlined SQL
  5. sweep     the hint-correctness sweep: the same scan inputs, with a share of the rows made to
               fail their type and shape guards (HIPY_GUARD_FAIL_RATE, an extension built with
               --forceable-guards), and for hot keys a hot tier whose keys are, in that share, the
               coldest keys of the data instead of the predicted ones; 0 to 100% correct in 10% steps,
               against CPython and the same code without the hint
  6. tables    CSV files into <dir>/results: every run of every experiment (raw_scans.csv,
               raw_queries.csv, raw_sweep.csv) and the means (scans.csv, queries.csv, sweep.csv,
               sweep_break_even.csv)

Every measurement is --runs runs (7) one after the other in one process: the first --cold-runs (2)
are labelled cold, the rest hot, and a mean is of the hot runs. Scans and the sweep run with SET
threads = 1, into <dir>/threads_1/; the queries once per --threads count (default 1,2,4,8,16,32:
SET threads = N), into <dir>/threads_<N>/queries/<benchmark>_<query>.csv; the tables have a
threads column, and the queries' a benchmark column (udfbench, qure, zillow).

Every measurement is a file of its own, written when complete: run the same command again to
continue after an interruption (--only runs some stages). Scans use a sample of each UDF's input
(scan_udfs.py's --rows) unless --full-inputs: then each UDF's whole input on the dataset.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
STAGES = ("build", "data", "steps", "scans", "queries", "sweep", "tables")
BENCHMARKS = ("udfbench", "qure", "zillow")
RATES = [i / 10 for i in range(11)]


def run(cmd, env=None, log=None):
    print("  $", " ".join(os.path.basename(c) if i < 2 else c for i, c in enumerate(cmd))[:300], flush=True)
    out = open(log, "a") if log else subprocess.DEVNULL
    subprocess.run(cmd, check=True, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT if log else None)


def once(path, make):
    """make(tmp) unless `path` exists; `path` appears only once make has finished."""
    if os.path.exists(path):
        return False
    tmp = path + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
    make(tmp)
    os.replace(tmp, path)
    return True


def rows_of(paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += list(csv.DictReader(open(p)))
    return out


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _calibration_workload():
    """A fixed single-thread workload, CPython and native code both (seconds, median of 5)."""
    import statistics
    import time
    import duckdb
    con = duckdb.connect()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        acc = 0
        for i in range(2_000_000):
            acc = (acc * 31 + i) % 1_000_003
        con.execute("select sum(hash(i::varchar)) from range(3000000) t(i)").fetchone()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def calibrate(out, allow_change):
    """All of a run's measurements must come from one machine. A container restart may land on
    another one, and that changes the boot id: a start on another boot than the first stops the
    run (--allow-machine-change to go on). Each start also times a fixed workload and logs it --
    a shared machine's speed drifts by several percent over a day even without a restart, so
    the time alone does not tell machines apart; it is there to compare when the boot changed."""
    import platform
    path = os.path.join(out, "calibration.json")
    seen = json.load(open(path)) if os.path.exists(path) else []
    t = _calibration_workload()
    boot = open("/proc/sys/kernel/random/boot_id").read().strip()
    seen.append({"seconds": round(t, 4), "boot_id": boot, "cpu": platform.processor() or "", "kernel": platform.release()})
    json.dump(seen, open(path, "w"), indent=1)
    first = seen[0]
    print(f"calibration: {t:.3f} s (first start: {first['seconds']:.3f} s); "
          f"{'same boot' if boot == first['boot_id'] else 'ANOTHER BOOT'} as the first start", flush=True)
    if boot != first["boot_id"] and not allow_change:
        sys.exit("this start is on another boot than the run's first (a restart, maybe onto another machine): "
                 "stopping, so that one run's measurements stay on one machine (--allow-machine-change to go on: "
                 "each UDF's scans, each query and each UDF's sweep still stay on one machine)")


def unit_on_one_machine(out, key, paths):
    """Speedups compare variants measured in the same unit (one UDF's scans, one query's rounds,
    one UDF's sweep), so with --allow-machine-change a run may span machines, but no unit may:
    a unit left unfinished on another boot is measured again from the start on this one.
    units.json records the boot each unit ran on."""
    path = os.path.join(out, "units.json")
    units = json.load(open(path)) if os.path.exists(path) else {}
    boot = open("/proc/sys/kernel/random/boot_id").read().strip()
    first = json.load(open(os.path.join(out, "calibration.json")))[0]["boot_id"]
    was = units.get(key, first if any(os.path.exists(p) for p in paths) else boot)
    if was != boot and not all(os.path.exists(p) for p in paths):
        for p in paths:
            if os.path.exists(p):
                os.rename(p, p + ".other_machine")
            # (and the variants a query had finished there: progressive.py resumes from them)
            for left in glob.glob(glob.escape(p + ".part.") + "*"):
                os.remove(left)
        print(f"{key}: unfinished on another boot, measuring it again on this one", flush=True)
        was = boot
    units[key] = was
    json.dump(units, open(path, "w"), indent=1, sort_keys=True)


def build(a, out_dir, extra):
    marker = os.path.join(out_dir, ".complete")
    if os.path.exists(marker):
        return
    cmd = [a.python, os.path.join(HERE, "build_extension.py"), "--udfbench", a.udfbench, "--out", out_dir] + extra
    if a.duckdb_src:
        cmd += ["--duckdb-src", a.duckdb_src, "--duckdb-version", a.duckdb_version]
    run(cmd, log=out_dir + ".log")
    open(marker, "w").close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--udfbench", required=True)
    ap.add_argument("--db", required=True, help="the UDFBench database (the large dataset)")
    ap.add_argument("--external", required=True, help="UDFBench's external files for that dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--duckdb-src", help="DuckDB source tree to build against (v2.0.0)")
    ap.add_argument("--duckdb-version", default="v2.0.0")
    ap.add_argument("--python", default=sys.executable, help="the Python with the matching duckdb module")
    ap.add_argument("--full-inputs", action="store_true", help="scans and sweep over each UDF's whole input")
    ap.add_argument("--udfs", help="scan inputs (default: all)")
    ap.add_argument("--queries", help="default: every UDFBench query that calls a compiled UDF and returns rows")
    ap.add_argument("--runs", type=int, default=7, help="runs per measurement, one after the other (default 7)")
    ap.add_argument("--cold-runs", type=int, default=2, help="how many of them are cold; the rest are averaged (default 2)")
    ap.add_argument("--expected-steps", help="stop unless progressive.py steps gives exactly these lines")
    ap.add_argument("--threads", default="1,2,4,8,16,32",
                    help="the end-to-end queries' thread counts (SET threads = N), default 1,2,4,8,16,32; scans, sweep "
                         "and the queries' progressions run with one thread")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS),
                    help="whose queries: udfbench, qure (TPC-H with the QURE paper's UDFs), zillow (QFusor's Zillow "
                         "queries); default all three")
    ap.add_argument("--sf", default="10", help="TPC-H scale factor (default 10)")
    ap.add_argument("--tpch-db", help="the TPC-H database (default <out>/tpch_sf<sf>.duckdb, generated by DuckDB's dbgen "
                                      "if missing)")
    ap.add_argument("--zillow-size", choices=("small", "medium", "large"), default="small",
                    help="which of QFusor's Zillow files (default small: 1.3 GB of CSV)")
    ap.add_argument("--zillow-csv", help="that file, if already downloaded (default: fetched from Zenodo into <out>)")
    ap.add_argument("--zillow-db", help="the Zillow database (default <out>/zillow_<size>.duckdb, made from the CSV)")
    ap.add_argument("--only", help="comma-separated stages: " + ",".join(STAGES))
    ap.add_argument("--allow-machine-change", action="store_true",
                    help="continue although this machine's calibration differs from the first run's by over 5%%")
    a = ap.parse_args()
    for k in ("udfbench", "db", "external", "out", "duckdb_src", "expected_steps", "tpch_db", "zillow_csv", "zillow_db"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    stages = a.only.split(",") if a.only else STAGES
    a.threads = a.threads.split(",")
    if any(not t.isdigit() for t in a.threads):
        sys.exit("--threads: thread counts (SET threads = N), e.g. 1,2,4,8,16,32")
    benchmarks = a.benchmarks.split(",")
    O = a.out
    a.tpch_db = a.tpch_db or os.path.join(O, f"tpch_sf{a.sf}.duckdb")
    a.zillow_db = a.zillow_db or os.path.join(O, f"zillow_{a.zillow_size}.duckdb")
    os.makedirs(O, exist_ok=True)
    prog, sweep_ext = os.path.join(O, "ext_progressive"), os.path.join(O, "ext_sweep")
    ext = os.path.join(prog, "hipy_udfbench.duckdb_extension")
    inputs = os.path.join(O, "inputs_full" if a.full_inputs else "inputs")
    data = ["--udfbench", a.udfbench, "--db", a.db, "--external", a.external]
    progressive = [a.python, os.path.join(HERE, "progressive.py")]
    full = ["--full-inputs"] if a.full_inputs else []
    import scan_udfs
    calibrate(O, a.allow_machine_change)

    # 1, 2
    if "build" in stages:
        print("build", flush=True)
        build(a, prog, ["--variant-set", "progressive", "--suites", ",".join(benchmarks)])
    if "data" in stages:
        import suites
        if "qure" in benchmarks and not os.path.exists(a.tpch_db):
            print(f"data: TPC-H SF {a.sf} into {a.tpch_db}", flush=True)
            suites.create_tpch_db(a.tpch_db, a.sf)
        if "zillow" in benchmarks and not os.path.exists(a.zillow_db):
            csv_path = a.zillow_csv or os.path.join(O, f"zillow_{a.zillow_size}.csv")
            if not os.path.exists(csv_path):
                print(f"data: zillow_{a.zillow_size}.csv from {suites.ZILLOW_RECORD}", flush=True)
                suites.fetch_zillow(a.zillow_size, csv_path)
            print(f"data: {a.zillow_db}", flush=True)
            suites.create_zillow_db(a.zillow_db, csv_path)
    steps_txt = os.path.join(O, "steps.txt")
    if "steps" in stages:
        with open(steps_txt, "w") as f:
            subprocess.run(progressive + ["steps", "--extension", ext], check=True, cwd=REPO, stdout=f,
                           stderr=subprocess.DEVNULL)
        print(open(steps_txt).read(), flush=True)
        if a.expected_steps and sorted(open(a.expected_steps)) != sorted(open(steps_txt)):
            sys.exit("steps differ from --expected-steps: stopping")
    manifest = json.load(open(os.path.join(prog, "manifest.json")))
    udfs = a.udfs.split(",") if a.udfs else \
        [u for u in scan_udfs.INPUTS if scan_udfs.udf_of(u, manifest) in manifest["udfs"]]
    lanes_by_udf = {l.split()[0]: l.split()[1] for l in open(steps_txt) if l.strip()}
    lanes = {u: lanes_by_udf.get(scan_udfs.udf_of(u, manifest)) for u in scan_udfs.INPUTS}

    import progressive as prog_mod
    # (every query of each benchmark: one of UDFBench's that calls no compiled UDF -- q4, q5, q6,
    # q19 -- runs as CPython in every variant; q17 is left out, progressive.EXCLUDED_QUERIES)
    queries = {b: (a.queries.split(",") if a.queries else prog_mod.default_queries(a.udfbench, b)) for b in benchmarks}
    query_data = {"udfbench": data, "qure": ["--udfbench", a.udfbench, "--db", a.tpch_db],
                  "zillow": ["--udfbench", a.udfbench, "--db", a.zillow_db]}
    guarded = [u for u in udfs if lanes.get(u) in ("type", "shape")]
    hot = [u for u in udfs if manifest["udfs"].get(scan_udfs.udf_of(u, manifest), {}).get("notes", {}).get("hot_tier")]
    hot = [u for u in hot if any(d.get("chosen") for d in manifest["udfs"][scan_udfs.udf_of(u, manifest)]["notes"]["hot_tier"])]
    sx = os.path.join(sweep_ext, "hipy_udfbench.duckdb_extension")

    # 3-5, once per thread count: <out>/threads_<n>/{scans,queries,sweep}; 6: <out>/results
    reps = ["--repeat", str(a.runs), "--cold", str(a.cold_runs)]
    threads = sorted(set(a.threads) | {"1"}, key=int) if ("scans" in stages or "sweep" in stages) else a.threads
    for T in threads:
        TD = os.path.join(O, f"threads_{T}")
        th = ["--threads", T]
        print(f"== threads: {T}", flush=True)

        # 3: each UDF's input, every variant of its progression and CPython, in one process
        # (one thread only)
        S = os.path.join(TD, "scans")
        if T == "1":
            os.makedirs(S, exist_ok=True)
        if "scans" in stages and T == "1":
            for u in udfs:
                unit_on_one_machine(O, f"threads_{T}/scans/{u}", [os.path.join(S, f"{u}.csv")])
                if once(os.path.join(S, f"{u}.csv"), lambda tmp: run(progressive + [
                        "scans", "--extension", ext, *data, "--inputs", inputs, *full, *th, "--udfs", u, "--rounds", "1",
                        *reps, "--out", tmp])):
                    print(f"threads {T}: scans {u}", flush=True)

        # 4: each query end to end: with one thread CPython and every step of its progression,
        # with more CPython, HiPy, Tailored and the inlined SQL (progressive.py --end-to-end)
        Q = os.path.join(TD, "queries")
        os.makedirs(Q, exist_ok=True)
        if "queries" in stages and T in a.threads:
            for b in benchmarks:
                for q in queries[b]:
                    f = os.path.join(Q, f"{b}_{q}.csv")
                    unit_on_one_machine(O, f"threads_{T}/queries/{b}_{q}", [f])
                    if once(f, lambda tmp: run(progressive + [
                            "queries", "--suite", b, "--extension", ext, *query_data[b], *th, "--queries", q,
                            "--rounds", "1", *reps, *([] if T == "1" else ["--end-to-end"]), "--out", tmp])):
                        print(f"threads {T}: {b} {q}", flush=True)

        # 5: per UDF, its baselines in one process, and Tailored at each share of correct hints in
        # a process of its own (the share is set when the process starts)
        W = os.path.join(TD, "sweep")
        if T == "1":
            os.makedirs(W, exist_ok=True)
        if "sweep" in stages and T == "1":
            # (the sweep's extension, once: its hot-key sets come from the scan inputs)
            hk_file = os.path.join(O, "sweep_hot_keys.json")
            if not os.path.exists(hk_file):
                json.dump({scan_udfs.udf_of(u, manifest): sweep_hot_keys(a, u, inputs) for u in hot}, open(hk_file, "w"), indent=1)
            build(a, sweep_ext, ["--variant-set", "sweep", "--forceable-guards", "--sweep-hot-keys", hk_file]
                  + sum((["--udf", scan_udfs.udf_of(u, manifest)] for u in guarded + hot), []))
            scan = [a.python, os.path.join(HERE, "scan_udfs.py"), *data, "--inputs", inputs, *full, *th, "--extension", sx,
                    *reps]
            for u in guarded + hot:
                files = [os.path.join(W, f"{u}_base.csv")]
                files += [os.path.join(W, f"{u}_rate{rate:.1f}.csv") for rate in RATES] if u in guarded else \
                    [os.path.join(W, f"{u}_hot{p}.csv") for p in range(0, 101, 10)]
                unit_on_one_machine(O, f"threads_{T}/sweep/{u}", files)
                # (the baseline the hint is measured against: the same code without the hint -- a type
                # hint's is HiPy itself, which without its type hands every row to CPython)
                base_variants = ["cpython", "hipy"] + ([] if lanes.get(u) == "type" else ["nohint"])
                once(os.path.join(W, f"{u}_base.csv"),
                     lambda tmp: run(scan + ["--udfs", u, "--variants", ",".join(base_variants), "--out", tmp]))
                if u in guarded:
                    for rate in RATES:
                        env = dict(os.environ, HIPY_GUARD_FAIL_RATE=str(rate))
                        once(os.path.join(W, f"{u}_rate{rate:.1f}.csv"),
                             lambda tmp: run(scan + ["--udfs", u, "--variants", "tailored", "--out", tmp], env=env))
                else:
                    for p in range(0, 101, 10):
                        once(os.path.join(W, f"{u}_hot{p}.csv"),
                             lambda tmp: run(scan + ["--udfs", u, "--variants", f"hk{p}", "--out", tmp]))
                print(f"threads {T}: sweep {u}", flush=True)

    # 6
    if "tables" in stages:
        write_tables(O, threads, lanes, manifest)


HOT = "hot"


def _mean_hot(rows, col):
    xs = [float(r[col]) for r in rows if r["run_kind"] == HOT and r[col] not in ("", None)]
    return sum(xs) / len(xs) if xs else None


def _f(x, nd=6):
    return "" if x is None else f"{x:.{nd}f}"


def write_tables(O, threads, lanes, manifest):
    """<out>/results: for each experiment, every run (raw_*.csv, each run labelled cold or hot) and
    the mean of its hot runs (the rest)."""
    R = os.path.join(O, "results")
    os.makedirs(R, exist_ok=True)
    raw = {"scans": [], "queries": [], "sweep": []}
    for T in threads:
        TD = os.path.join(O, f"threads_{T}")
        for what in ("scans", "queries"):
            d = os.path.join(TD, what)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.endswith(".csv"):
                    bench = f.split("_", 1)[0] if what == "queries" and f.split("_", 1)[0] in BENCHMARKS else "udfbench"
                    for r in csv.DictReader(open(os.path.join(d, f))):
                        r.pop("round", None)
                        raw[what].append({"threads": T, **({"benchmark": bench} if what == "queries" else {}), **r})
        raw["sweep"] += [{"threads": T, **r} for r in sweep_rows(os.path.join(TD, "sweep"), lanes, manifest)]
    problems = []
    for what, rows in raw.items():
        if rows:
            write_rows(os.path.join(R, f"raw_{what}.csv"), rows)
            bad = [r for r in rows if r.get("matches_cpython") in ("False",) or str(r.get("matches_cpython", "")).startswith("error")]
            problems += [f"{what}: {len(bad)} runs differ from CPython or failed"] if bad else []

    # scans / queries: per item and step, the mean of the hot runs, and speedups
    for what, key, tcol in (("scans", "udf", "seconds"), ("queries", "query", "seconds")):
        rows = raw[what]
        if not rows:
            continue
        groups = collections.OrderedDict()
        for r in rows:
            groups.setdefault((r["threads"], r.get("benchmark", ""), r[key], r["step"]), []).append(r)
        out = []
        for (T, bench, it, step), rs in groups.items():
            out.append({"threads": T, **({"benchmark": bench} if what == "queries" else {}), key: it,
                        **({"lane": rs[0]["lane"]} if what == "scans" else {"udfs": rs[0]["udfs"]}),
                        "step": step, "step_label": rs[0]["step_label"], "variant": rs[0]["variant"],
                        **({"rows": rs[0]["rows"]} if what == "scans" else {}),
                        "hot_runs": sum(r["run_kind"] == HOT for r in rs),
                        "mean_hot_seconds": _f(_mean_hot(rs, tcol)),
                        **({"mean_hot_ns_per_row": _f(_mean_hot(rs, "ns_per_row"), 1)} if what == "scans" else {})})
        by = collections.defaultdict(dict)
        for o in out:
            by[(o["threads"], o.get("benchmark", ""), o[key])][o["step"]] = o
        for (T, _, it), steps in by.items():
            order = list(steps)
            ref = lambda s: float(steps[s]["mean_hot_seconds"]) if s in steps and steps[s]["mean_hot_seconds"] else None
            prev = None
            for s in order:
                t = ref(s)
                o = steps[s]
                o["speedup_over_cpython"] = _f(ref("cpython") / t, 3) if t and ref("cpython") else ""
                o["speedup_over_hipy"] = _f(ref("hipy") / t, 3) if t and ref("hipy") else ""
                # (the inlined SQL is not a step of the chain: no previous step, and every step's
                # speedup over it in a column of its own)
                o["speedup_over_previous_step"] = _f(ref(prev) / t, 3) \
                    if t and s != "sql" and prev not in (None, "cpython") and ref(prev) else ""
                o["speedup_over_inlined_sql"] = _f(ref("sql") / t, 3) if t and ref("sql") else ""
                if s != "sql":
                    prev = s
        write_rows(os.path.join(R, f"{what}.csv"), out)

    # sweep: per UDF and share of correct hints, the mean of the hot runs; overhead and break-even
    rows = raw["sweep"]
    if rows:
        groups = collections.OrderedDict()
        for r in rows:
            groups.setdefault((r["threads"], r["udf"], r["variant"], r["hint_correct_pct"]), []).append(r)
        mean = {k: _mean_hot(rs, "ns_per_row") for k, rs in groups.items()}
        missed = collections.Counter()
        for r in rows:
            if r["variant"] == "tailored" and r["lane"] == "type":
                missed[(r["threads"], r["udf"])] += int(r["fallbacks"] or 0) + int(r["type_retries"] or 0)
        out, even_rows = [], []
        for T in threads:
            us = list(dict.fromkeys(r["udf"] for r in rows if r["threads"] == T))
            for u in us:
                lane = next(r["lane"] for r in rows if r["udf"] == u)
                if lane == "type" and missed[(T, u)] == 0:
                    problems.append(f"sweep: {u} has no guard to fail (no row ever missed): left out of sweep.csv")
                    continue
                base_v = "nohint" if (T, u, "nohint", "100") in mean else "hipy"
                base = mean.get((T, u, base_v, "100"))
                cpy = mean.get((T, u, "cpython", "100"))
                pcts = sorted({int(k[3]) for k in mean if k[:3] == (T, u, "tailored")})
                for pc in pcts:
                    t = mean[(T, u, "tailored", str(pc))]
                    out.append({"threads": T, "udf": u, "lane": lane, "hint_correct_pct": pc,
                                "tailored_mean_hot_ns_per_row": _f(t, 1), "baseline": base_v,
                                "baseline_mean_hot_ns_per_row": _f(base, 1), "cpython_mean_hot_ns_per_row": _f(cpy, 1),
                                "tailored_over_baseline": _f(t / base - 1 if t and base else None, 4)})
                even = next((pc for pc in pcts if base and mean[(T, u, "tailored", str(pc))] <= base), None)
                t0 = mean.get((T, u, "tailored", "0"))
                even_rows.append({"threads": T, "udf": u, "lane": lane, "baseline": base_v,
                                  "overhead_all_hints_wrong": _f(t0 / base - 1 if t0 and base else None, 4),
                                  "break_even_hint_correct_pct": "" if even is None else even})
        write_rows(os.path.join(R, "sweep.csv"), out)
        write_rows(os.path.join(R, "sweep_break_even.csv"), even_rows)
    for p in problems:
        print(p, flush=True)
    print("results in", R, flush=True)


def sweep_hot_keys(a, u, inputs):
    """{pct: {key: share}} for one UDF with a hot tier: the predicted hot keys with their predicted
    shares, where in each entry only the pct% hottest keep their place and the rest give theirs
    to the coldest keys of the input (the table's keys least looked up, of lengths the tier holds)."""
    import duckdb
    from build_extension import load_udf
    import scan_udfs
    pred = json.load(open(os.path.join(HERE, "predictions.json")))[scan_udfs.udf_of(u)]["hot_keys"]
    fn = load_udf(a.udfbench, scan_udfs.udf_of(u))
    table = max((v for v in fn.__globals__.values() if isinstance(v, (set, frozenset)) and all(isinstance(k, str) for k in v)),
                key=len)
    con = duckdb.connect()
    col = con.execute(f"select * from read_parquet('{os.path.join(inputs, u + '.parquet')}') limit 0").description[0][0]
    counts = collections.Counter()
    for (text,) in con.execute(f"select \"{col}\" from read_parquet('{os.path.join(inputs, u + '.parquet')}')").fetchall():
        for w in (text or "").split(" "):
            k = w[:1].lower() + w[1:]           # (the key filterstopwords looks up)
            if k in table:
                counts[k] += 1
    ranked = sorted(pred, key=lambda k: -pred[k])
    maxlen = max(len(k.encode()) for k in ranked)
    cold = sorted((k for k in table if k not in pred and 0 < len(k.encode()) <= maxlen), key=lambda k: (counts[k], k))
    out = {}
    for p in range(0, 101, 10):
        n = round(len(ranked) * p / 100)
        keys = ranked[:n] + cold[:len(ranked) - n]
        out[str(p)] = {k: pred[ranked[i]] for i, k in enumerate(keys)}
    return out


def sweep_rows(W, lanes, manifest):
    """One sweep's runs as one table: udf, lane, hint_correct_pct, variant, run, run_kind, rows,
    seconds, ns_per_row, fallbacks, type_retries, matches_cpython (against CPython's result in the
    UDF's baseline file). The baselines (CPython, HiPy, no hint) do not depend on the hint: they
    are listed at 100%."""
    out, ref = [], {}
    if not os.path.isdir(W):
        return out
    files = sorted(f for f in os.listdir(W) if f.endswith(".csv"))
    for f in files:
        if f.endswith("_base.csv"):
            for row in csv.DictReader(open(os.path.join(W, f))):
                if row["variant"] == "cpython" and row["udf"] not in ref:
                    ref[row["udf"]] = row["result_hash"]
    for f in files:
        for row in csv.DictReader(open(os.path.join(W, f))):
            u, v = row["udf"], row["variant"]
            if f.endswith("_base.csv"):
                pct = 100
            elif v.startswith("hk"):
                pct, v = int(v[2:]), "tailored"
            else:
                pct = round(100 * (1 - float(f.rsplit("_rate", 1)[1][:-4])))
            out.append({"udf": u, "lane": lanes.get(u) or "structure", "hint_correct_pct": str(pct), "variant": v,
                        "run": row["run"], "run_kind": row["run_kind"], "rows": row["rows"], "seconds": row["seconds"],
                        "ns_per_row": row["ns_per_row"], "fallbacks": row["fallbacks"],
                        "type_retries": row["type_retries"], "matches_cpython": str(row["result_hash"] == ref.get(u))})
    return out


if __name__ == "__main__":
    main()
