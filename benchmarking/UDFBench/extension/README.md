# UDFBench in DuckDB, with every HiPy variant

One loadable DuckDB extension holds every UDFBench scalar UDF compiled by HiPy in several
variants; the queries are timed in one Python process where UDFBench's own Python UDFs (the
CPython baseline, and the aggregate/table functions the queries also use) are registered next
to them.

```sh
pip install duckdb==1.5.5 nltk scikit-learn pybind11          # the extension matches the vendored DuckDB
python benchmarking/UDFBench/extension/build_extension.py --udfbench ../UDFBench
python benchmarking/UDFBench/extension/run_queries.py --udfbench ../UDFBench \
    --db udfbench_large.duckdb --csvs <dataset>/csvs/large --external <dataset>/externalfiles/large \
    --repeat 3 --out results_large.csv
```

For DuckDB 2.0 (the main target), build against its source and load into `duckdb==2.0.0`:
`build_extension.py --udfbench ../UDFBench --duckdb-src <duckdb v2.0.0 checkout> --duckdb-version v2.0.0`.

| Name in SQL | What runs |
|---|---|
| `jsort` (UDFBench's own name) | the original Python UDF (DuckDB's Python UDF path) |
| `jsort_hipy` | HiPy as it was: signature-based compilation, no hints and none of the added optimizations; a UDF using `json.loads` / `json.dumps` does not compile there (no type) and hands every row to CPython |
| `jsort_t_guard` ... `jsort_x_tries` | cumulative steps, each adding one optimization to the step before (type specialization: `t_guard`, `t_unbox`, `t_copy`, `t_pipe`; shape: `s_guard`, `s_fold`; structure: `x_phf`, `x_bloom`, `x_simd`, `x_hotcold`, `x_regex`, `x_tries`; see `build_extension.py`) |
| `jsort_tailored` | everything: every hint, every pass |
| `hipy_fallbacks()`, `hipy_retries()` | rows the compiled code handed to CPython / to the next predicted type since loading |

`--variant-set sweep` builds only `_hipy` and `_tailored` (and `_nohint`, `_hk<pct>` for the
hint-correctness sweep; `paper_experiments.py` does this).

* Hints (`hipy/hints`): for each UDF the AST extractor lists what a hint can
  be about -- its `json.loads` / `json.dumps` calls, its string arguments and what is done to them,
  the constant sets, dicts and regexes it reads -- the hint predictor predicts them, and
  validation drops the hints that do not fit the UDF (a malformed type, a shape that is not a
  fixed-width regex or is for an argument the UDF does not have, a hot key that is not a key of
  one of its constant sets/dicts). The manifest records each UDF's `features`, and in its notes
  the `rejected_hints` and why.
* `predictions.json` is the hint predictor for now, standing in for the LLM
  (`hipy.hints.FilePredictor`; `--predictions`): per UDF the three most likely JSON types, the
  argument shapes (a fixed-length regex, or a list of them tried in order, e.g. cleandate's
  `YYYY-MM-DD` and q12's `YYYY/MM`), for a UDF that only serializes JSON (jpack) the type of
  `json.dumps`'s argument, and `hot_keys`: the keys a constant set/dict will mostly be asked for,
  each with its predicted share of all lookups (`{"the": 0.06, "of": 0.04, ...}`). `json.loads` /
  `json.dumps` compile only with these annotations. An LLM-backed predictor implements
  `hipy.hints.HintPredictor` and gets `hipy.hints.prompt_input(features)`.
* Hot keys: `hipy/opt/structure_specialization.py`'s `choose_hot` puts the top k keys by share
  in a small perfect hash table probed first, for the k with the largest `(sum of shares) * m - h` per
  lookup (`h`: the hot tier's probe, `m`: the main table's), and no hot tier if none gains. `h`
  and `m` are measured once per machine on the real tables (`hipy/opt/lookup_costs_bench.cpp`,
  ~12 s on first use) and cached in `~/.cache/hipy/lookup_costs-<cpu>.json`
  (`HIPY_LOOKUP_COSTS` overrides the path; built-in defaults if it cannot be compiled). The
  decision per table is in the manifest's `notes.hot_tier`. A plain list (no shares) puts every
  listed key in the hot tier (only keys of at most 7 bytes for batched lookups, which probe it by SIMD).
* `run_queries.py` rewrites a query's UDF names per variant (also inside the SQL strings the
  aggregate UDFs run), runs writes in a rolled-back transaction, seeds NumPy and checks each
  variant's result against CPython's. `--sql-aggregates` uses `queries_sql/` (SQL in place of
  UDFBench's Python aggregates and table functions), `--volatile` registers every UDF volatile
  (no once-per-dictionary-entry evaluation).
* `scan_udfs.py`: one scan query per UDF over its real input (one call per row; an input
  `<udf>_q<N>` is that UDF on query N's arguments where they differ, e.g. `cleandate_q12`);
  `profile_queries.py`: where each query's time goes, per operator.
* Not compiled, so CPython in every variant: `addnoise` (registered without a signature); in the
  `_hipy` variant also every UDF using `json.loads` / `json.dumps`.
* q17 is left out of the measurements: it runs out of memory at the large scale with CPython's UDFs.
* Loading needs Python's `duckdb` imported with `RTLD_GLOBAL` (done by `run_queries.py`): the
  extension resolves DuckDB's symbols against that module's.

## Two more benchmarks: TPC-H with the QURE UDFs, and Zillow

`suites.py` adds the queries of two more benchmarks, run end to end with the same variants:

* **qure**: TPC-H, generated by DuckDB's tpch extension (`CALL dbgen(sf = 10)`, `--sf`), with the
  27 GitHub-sourced Python UDFs of the QURE paper (`benchmarking/QURE/python`, the authors' PySpark
  files: one UDF `udf_0` and one query each; in SQL each UDF is `qure_q<N>`). `lineitem` and
  `orders` hold their decimals as DOUBLE (Spark's DoubleType, which the UDFs were written for:
  `l_extendedprice * (1.0 - l_discount)` fails on a Decimal) and their integers as BIGINT.
* **zillow**: QFusor's Zillow queries Q11-Q13 (EDBT 2026; `benchmarking/Zillow`, from its artifacts'
  `queries.sql` and `udfs.py`, GPL-3.0) over the `zillow` table of its Zenodo dataset
  (https://zenodo.org/records/15608271, `artifacts.tar.gz`: `zillow_small.csv` by default,
  `--zillow-size`); every column text, as in the CSV. Q14 is left out: it calls `fix_url`, which
  QFusor's `udfs.py` does not define, and its `to_int(strip_commas(strip_dollar_sign(price)))`
  raises in CPython on the Zenodo data (`'$699,900+'`).

What is changed in the authors' code to run it (`suites.FIXES`): QURE's q2 and q14 call `exp()`,
`sqrt()`, `acos()` etc. by their bare names with only `import math` -- a NameError on every row, in
Spark as here -- so the loader adds `from math import ...` for them; QFusor's `udfs.py` has no
imports, so `import math` is added (`extract_ba` calls `math.ceil`). PySpark's scaffolding (the
`@udf` decorators, `compose_query`) is dropped. The CPython UDFs are registered with DuckDB's
default NULL handling (NULL in, NULL out), as the compiled ones handle NULL.

A query of these two runs end to end and its whole result is consumed by `SELECT count(*),
sum(hash(row))` -- timed, and what each variant's result is compared to CPython's by (the QURE
queries return every lineitem row). Tailored's hints (`predictions.json`) for them are what can be
guessed from each UDF's own code, without knowing the data: QURE q4's key is one of the six string
literals it compares against (`AIR`, `MAIL`, `RAIL`, `SHIP`, `TRUCK`, `REG AIR`); `extract_pcode`'s
argument has the shape of a ZIP code (`\d{5}`); `extract_price`'s and `strip_dollar_sign`'s, of a
dollar amount (`\$\d{3},\d{3}`, then `\$\d,\d{3},\d{3}`). The other UDFs have nothing a hint helps
(no JSON, no large constant set or dict, text of varying length), so Tailored is HiPy with the
general passes.
The inlined SQL (`sql_suites.py`) translates every one of them with Python's semantics.

```
python benchmarking/UDFBench/extension/run_queries.py --suite qure --udfbench ../UDFBench \
    --db tpch_sf10.duckdb --extension <ext> --variants cpython,hipy,tailored,sql --threads 8
```

## The paper's results, end to end

`paper_experiments.py` runs every measurement of the paper and writes CSV files of the timings
into `<out>/results`:

```
python benchmarking/UDFBench/extension/paper_experiments.py --udfbench ../UDFBench \
    --db udfbench_large.duckdb --external ../dataset/externalfiles/large \
    --duckdb-src <duckdb v2.0.0 checkout> --out paper_results
```

The Python running it needs `duckdb==2.0.0`, and pyarrow and pandas (UDFBench's; numpy 1.x with
pandas 2.2). Stages, in order (`--only` runs some of them):

| Stage | What it does |
|---|---|
| build | the progressive extension (`build_extension.py --variant-set progressive`): UDFBench's, QURE's and Zillow's UDFs |
| data | the TPC-H database (`<out>/tpch_sf10.duckdb`, DuckDB's dbgen) and the Zillow one (`<out>/zillow_small.duckdb`, from the CSV fetched out of the Zenodo archive), unless they exist (`--tpch-db`, `--zillow-csv`, `--zillow-db`) |
| steps | each UDF's progression into `steps.txt` (`--expected-steps` stops on a difference) |
| scans | each UDF alone over its input: CPython and every step of its progression |
| queries | end to end, no-dictionary mode: UDFBench's queries (all but q17), the 27 TPC-H/QURE queries and Zillow's Q11-Q13; with one thread CPython, every step of the query's progression and the inlined SQL, with 2-32 threads CPython, HiPy, Tailored and the inlined SQL |
| sweep | the hint-correctness sweep: the same scan inputs with 0-100% of the rows (in 10% steps) failing their type and shape guards (an extension built with `--forceable-guards`, `HIPY_GUARD_FAIL_RATE`), and for hot keys a hot tier holding that share of the coldest keys; against CPython and the same code without the hint (every pass on, the shapes or hot keys unused; HiPy for a type hint, which then hands every row to CPython -- and with the hint wrong, so does Tailored) |
| tables | the CSV files below |

Method: every measurement (a variant on a scan input or a query, or a sweep point) is `--runs` (7)
runs one after the other in one process; the first `--cold-runs` (2) are cold, the other 5 hot,
and a time is the mean of the hot runs. Every result is checked against CPython's.

Threads: the end-to-end queries run at every `--threads` count (default `1,2,4,8,16,32`, each
`SET threads = N`), into `<out>/threads_<N>/queries/<benchmark>_<query>.csv`; the scans, the
sweep and the queries' step-by-step progressions run with one thread only (`<out>/threads_1/`).
CPython's UDFs hold the GIL, so they do not
scale with threads; a compiled UDF takes the GIL only for a row it hands to CPython (and lets it
go again for the rows after it), and each thread hands its rows' parsed JSON over through a slot
of its own.

Outputs in `<out>/results`, each with a `threads` column (the queries' also a `benchmark` column:
udfbench, qure, zillow):

| File | One row per |
|---|---|
| `raw_scans.csv` | run of a UDF's scan: udf, lane, step, step_label, variant, run, run_kind (cold/hot), rows, seconds, ns_per_row, fallbacks, type_retries, matches_cpython |
| `raw_queries.csv` | run of a query: query, udfs, step, step_label, variant, run, run_kind, seconds, rows, fallbacks, type_retries, matches_cpython |
| `raw_sweep.csv` | run of a sweep point: udf, lane, hint_correct_pct, variant (tailored, or a baseline: cpython, hipy, nohint), run, run_kind, rows, seconds, ns_per_row, ... |
| `scans.csv`, `queries.csv` | step of a UDF's or query's progression: mean of the hot runs, speedup over CPython, over HiPy, over the step before and over the inlined SQL |
| `sweep.csv` | UDF and share of correct hints: Tailored's mean ns/row, the baseline's and CPython's, and Tailored's overhead over the baseline |
| `sweep_break_even.csv` | UDF: the overhead with every hint wrong, and the smallest share of correct hints at which Tailored is no slower than the baseline |

A step whose code is the step before's is not measured again; Tailored, when its code is the last
step's, is listed with that step's runs (its `variant` names the step). A type-hinted UDF that
never misses (jpack only builds JSON: no guard to fail) is left out of the sweep tables.

Each measurement is its own file, written when complete: run the same command again to continue
after an interruption. A start on another boot than the run's first stops (one run's numbers come
from one machine). With `--allow-machine-change` it goes on, but each unit -- one UDF's scans, one
query, one UDF's sweep -- stays on one machine: a unit left unfinished on another boot is
measured again from the start, and `units.json` records each unit's boot. Each start also logs the
time of a fixed workload to `calibration.json`. Scans use a sample of each UDF's input
(`scan_udfs.py`'s `--rows`, 200,000 rows; fewer for the slowest UDFs); `--full-inputs` runs each
UDF over its whole input instead (hours longer).
