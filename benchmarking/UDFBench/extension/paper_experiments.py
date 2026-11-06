#!/usr/bin/env python3
"""Every measurement of the paper, end to end, into one directory:

    python benchmarking/UDFBench/extension/paper_experiments.py --udfbench <UDFBench> --db <large.duckdb> \\
        --external <externalfiles/large> --duckdb-src <duckdb v2.0.0 source> --out <dir> [--full-inputs]

  1. build     the progressive extension (build_extension.py --variant-set progressive)
  2. steps     each UDF's progression (progressive.py steps); --expected-steps stops on a difference
  3. scans     each UDF alone over its input, --scan-rounds rounds of --scan-repeat runs
  4. queries   the UDFBench queries, --query-rounds rounds of --query-repeat runs, then an extra
               CPython round (CPython runs only in a round's first invocation)
  5. sweep     the hint-correctness sweep: the same scan inputs, with a share of the rows made to
               fail their type and shape guards (HIPY_GUARD_FAIL_RATE, an extension built with
               --forceable-guards), and for hot keys a hot tier whose keys are, in that share, the
               coldest keys of the data instead of the predicted ones; 0 to 100% correct in 10% steps
  6. figures   the tables and figures (paper_figures.py) into <dir>/results

Every measurement is a file of its own, written when complete: run the same command again to
continue after an interruption (--only runs some stages). Scans use a sample of each UDF's input
(scan_udfs.py's --rows) unless --full-inputs: then each UDF's whole input on the dataset.
"""
import argparse
import collections
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
STAGES = ("build", "steps", "scans", "queries", "sweep", "figures")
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
    ap.add_argument("--python", default=sys.executable,
                    help="the Python with the matching duckdb module (and matplotlib, for the figures)")
    ap.add_argument("--full-inputs", action="store_true", help="scans and sweep over each UDF's whole input")
    ap.add_argument("--udfs", help="scan inputs (default: all)")
    ap.add_argument("--queries", help="default: every UDFBench query that calls a compiled UDF and returns rows")
    ap.add_argument("--scan-rounds", type=int, default=3)
    ap.add_argument("--scan-repeat", type=int, default=3)
    ap.add_argument("--query-rounds", type=int, default=2)
    ap.add_argument("--query-repeat", type=int, default=2)
    ap.add_argument("--cpython-repeat", type=int, default=3, help="the extra CPython round's runs (first is a warm-up)")
    ap.add_argument("--sweep-rounds", type=int, default=3)
    ap.add_argument("--sweep-repeat", type=int, default=3)
    ap.add_argument("--expected-steps", help="stop unless progressive.py steps gives exactly these lines")
    ap.add_argument("--only", help="comma-separated stages: " + ",".join(STAGES))
    ap.add_argument("--allow-machine-change", action="store_true",
                    help="continue although this machine's calibration differs from the first run's by over 5%%")
    a = ap.parse_args()
    for k in ("udfbench", "db", "external", "out", "duckdb_src", "expected_steps"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    stages = a.only.split(",") if a.only else STAGES
    O = a.out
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
        build(a, prog, ["--variant-set", "progressive"])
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

    # 3
    S = os.path.join(O, "scans")
    os.makedirs(S, exist_ok=True)
    if "scans" in stages:
        for u in udfs:
            unit_on_one_machine(O, f"scans/{u}", [os.path.join(S, f"r{r}_{u}.csv") for r in range(a.scan_rounds)])
            for r in range(a.scan_rounds):
                if once(os.path.join(S, f"r{r}_{u}.csv"), lambda tmp: run(progressive + [
                        "scans", "--extension", ext, *data, "--inputs", inputs, *full, "--udfs", u, "--rounds", "1",
                        "--first-round", str(r), "--repeat", str(a.scan_repeat), "--out", tmp])):
                    print(f"scan round {r} {u}", flush=True)

    # 4
    Q = os.path.join(O, "queries")
    os.makedirs(Q, exist_ok=True)
    qdir = os.path.join(a.udfbench, "engines", "duckdb", "queries")
    import progressive as prog_mod
    queries = a.queries.split(",") if a.queries else sorted(
        (f[:-4] for f in os.listdir(qdir) if f.endswith(".sql") and prog_mod.query_udfs(a.udfbench, manifest, f[:-4])
         and f[:-4] != "q17"),          # (q17 returns no rows on UDFBench's data)
        key=lambda q: int(q[1:]))
    if "queries" in stages:
        for q in queries:
            unit_on_one_machine(O, f"queries/{q}", [os.path.join(Q, f"r{r}_{q}.csv") for r in range(a.query_rounds)]
                                + [os.path.join(Q, f"cpython_{q}.csv")])
            for r in range(a.query_rounds):
                if once(os.path.join(Q, f"r{r}_{q}.csv"), lambda tmp: run(progressive + [
                        "queries", "--extension", ext, *data, "--queries", q, "--rounds", "1", "--first-round", str(r),
                        "--repeat", str(a.query_repeat), "--out", tmp])):
                    print(f"query round {r} {q}", flush=True)
            once(os.path.join(Q, f"cpython_{q}.csv"), lambda tmp: run(progressive + [
                "queries", "--extension", ext, *data, "--queries", q, "--only", "cpython", "--rounds", "1",
                "--first-round", str(a.query_rounds), "--repeat", str(a.cpython_repeat), "--out", tmp]))

    # 5
    W = os.path.join(O, "sweep")
    os.makedirs(W, exist_ok=True)
    guarded = [u for u in udfs if lanes.get(u) in ("type", "shape")]
    hot = [u for u in udfs if manifest["udfs"].get(scan_udfs.udf_of(u, manifest), {}).get("notes", {}).get("hot_tier")]
    hot = [u for u in hot if any(d.get("chosen") for d in manifest["udfs"][scan_udfs.udf_of(u, manifest)]["notes"]["hot_tier"])]
    if "sweep" in stages:
        hk_file = os.path.join(O, "sweep_hot_keys.json")
        if not os.path.exists(hk_file):
            json.dump({scan_udfs.udf_of(u, manifest): sweep_hot_keys(a, u, inputs) for u in hot}, open(hk_file, "w"), indent=1)
        build(a, sweep_ext, ["--variant-set", "sweep", "--forceable-guards", "--sweep-hot-keys", hk_file]
              + sum((["--udf", scan_udfs.udf_of(u, manifest)] for u in guarded + hot), []))
        sx = os.path.join(sweep_ext, "hipy_udfbench.duckdb_extension")
        scan = [a.python, os.path.join(HERE, "scan_udfs.py"), *data, "--inputs", inputs, *full, "--extension", sx,
                "--repeat", str(a.sweep_repeat)]
        for u in guarded + hot:
            files = [os.path.join(W, f"r{r}_{u}_base.csv") for r in range(a.sweep_rounds)]
            files += [os.path.join(W, f"r{r}_{u}_rate{rate:.1f}.csv") for r in range(a.sweep_rounds) for rate in RATES] \
                if u in guarded else [os.path.join(W, f"r{r}_{u}_hot{p}.csv") for r in range(a.sweep_rounds)
                                      for p in range(0, 101, 10)]
            unit_on_one_machine(O, f"sweep/{u}", files)
            # (the baseline the hint is measured against: the same code without the hint -- a type
            # hint's is HiPy itself, which without its type hands every row to CPython)
            base_variants = ["cpython", "hipy"] + ([] if lanes.get(u) == "type" else ["nohint"])
            for r in range(a.sweep_rounds):
                once(os.path.join(W, f"r{r}_{u}_base.csv"),
                     lambda tmp: run(scan + ["--udfs", u, "--variants", ",".join(base_variants if r % 2 == 0 else
                                                                               base_variants[::-1]), "--out", tmp]))
                if u in guarded:
                    for rate in (RATES if r % 2 == 0 else RATES[::-1]):
                        env = dict(os.environ, HIPY_GUARD_FAIL_RATE=str(rate))
                        once(os.path.join(W, f"r{r}_{u}_rate{rate:.1f}.csv"),
                             lambda tmp: run(scan + ["--udfs", u, "--variants", "tailored", "--out", tmp], env=env))
                else:
                    # (each hot-key set in a process of its own, as each guard rate)
                    for p in (range(0, 101, 10) if r % 2 == 0 else range(100, -1, -10)):
                        once(os.path.join(W, f"r{r}_{u}_hot{p}.csv"),
                             lambda tmp: run(scan + ["--udfs", u, "--variants", f"hk{p}", "--out", tmp]))
                print(f"sweep round {r} {u}", flush=True)

    # 6
    if "figures" in stages:
        R = os.path.join(O, "results")
        os.makedirs(R, exist_ok=True)
        srows = rows_of(os.path.join(S, f) for f in sorted(os.listdir(S)) if f.endswith(".csv"))
        qrows = rows_of(os.path.join(Q, f) for f in sorted(os.listdir(Q)) if f.endswith(".csv"))
        cmd = [a.python, os.path.join(HERE, "paper_figures.py"), "--out", R, "--extension-dir", prog]
        if srows:
            write_rows(os.path.join(R, "raw_scans.csv"), srows)
            cmd += ["--scans", os.path.join(R, "raw_scans.csv")]
        if qrows:
            write_rows(os.path.join(R, "raw_queries.csv"), qrows)
            cmd += ["--queries", os.path.join(R, "raw_queries.csv")]
        wrows = sweep_rows(W, lanes, manifest)
        if wrows:
            write_rows(os.path.join(R, "raw_sweep.csv"), wrows)
            cmd += ["--sweep", os.path.join(R, "raw_sweep.csv")]
        subprocess.run(cmd, check=True, cwd=REPO)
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
    """The sweep's measurements as one table: udf, lane, fail_rate, variant, round, rows, seconds,
    ns_per_row, fallbacks, matches_cpython (against CPython's result in the same round)."""
    import scan_udfs
    out, ref = [], {}
    files = sorted(f for f in os.listdir(W) if f.endswith(".csv"))
    for f in files:
        if f.endswith("_base.csv"):
            for row in csv.DictReader(open(os.path.join(W, f))):
                if row["variant"] == "cpython":
                    ref[(row["udf"], f.split("_")[0])] = row["result_hash"]
    for f in files:
        rnd = f.split("_")[0]
        for row in csv.DictReader(open(os.path.join(W, f))):
            u, v = row["udf"], row["variant"]
            if f.endswith("_base.csv"):
                rate = 0.0
            elif v.startswith("hk"):
                rate, v = 1 - int(v[2:]) / 100, "tailored"
            else:
                rate = float(f.rsplit("_rate", 1)[1][:-4])
            out.append({"udf": u, "lane": lanes.get(u, "structure"), "fail_rate": f"{rate:.1f}", "variant": v,
                        "round": rnd[1:], "rows": row["rows"], "seconds": row["seconds"], "ns_per_row": row["ns_per_row"],
                        "fallbacks": row["fallbacks"], "type_retries": row["type_retries"],
                        "matches_cpython": str(row["result_hash"] == ref.get((u, rnd)))})
    return out


if __name__ == "__main__":
    main()
