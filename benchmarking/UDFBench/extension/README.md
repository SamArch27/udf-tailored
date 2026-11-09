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
| `jsort_generic` | HiPy without predictions, structure specialization or regex compilation; a UDF using `json.loads` / `json.dumps` does not compile there (no type annotation) and is CPython |
| `jsort_tailored` | the predicted JSON types, shapes, structure specialization and regex compilation, every pass |
| `jsort_no_<pass>` | `_tailored` without one pass: `pipelining`, `unboxing`, `copy_elision`, `structure`, `regex`, `batching` (a filter's set lookups 8 at a time), `bloom` (a Bloom filter in front of a large set probed that way) |
| `jsort_no_type`, `_top1_type`, `_no_shape` | `_tailored` without the predicted types / with only the most likely one / without shapes |
| `jsort_no_hot_keys`, `_no_hot_keys_bloom` | `_tailored` without the predicted hot keys (one table per constant set/dict) / without hot keys and without the Bloom filter |
| `hipy_fallbacks()`, `hipy_retries()` | rows the compiled code handed to CPython / to the next predicted type since loading |

* `predictions.json` stands in for the LLM: per UDF the three most likely JSON types, the
  argument shapes (a fixed-length regex, or a list of them tried in order, e.g. cleandate's
  `YYYY-MM-DD` and q12's `YYYY/MM`), for a UDF that only serializes JSON (jpack) the type of
  `json.dumps`'s argument, and `hot_keys`: the keys a constant set/dict will mostly be asked for,
  each with its predicted share of all lookups (`{"the": 0.06, "of": 0.04, ...}`). `json.loads` /
  `json.dumps` compile only with these annotations.
* Hot keys: `hipy/opt/structure_specialization.py`'s `choose_hot` puts the top k keys by share
  in a small PackedTable probed first, for the k with the largest `(sum of shares) * m - h` per
  lookup (`h`: the hot tier's probe, `m`: the main table's), and no hot tier if none gains. `h`
  and `m` are measured once per machine on the real tables (`hipy/opt/lookup_costs_bench.cpp`,
  ~12 s on first use) and cached in `~/.cache/hipy/lookup_costs-<cpu>.json`
  (`HIPY_LOOKUP_COSTS` overrides the path; built-in defaults if it cannot be compiled). The
  decision per table is in the manifest's `notes.hot_tier`. A plain list (no shares) puts every
  listed key of at most 7 bytes in the hot tier.
* `run_queries.py` rewrites a query's UDF names per variant (also inside the SQL strings the
  aggregate UDFs run), runs writes in a rolled-back transaction, seeds NumPy and checks each
  variant's result against CPython's. `--sql-aggregates` uses `queries_sql/` (SQL in place of
  UDFBench's Python aggregates and table functions), `--volatile` registers every UDF volatile
  (no once-per-dictionary-entry evaluation).
* `scan_udfs.py`: one scan query per UDF over its real input (one call per row; an input
  `<udf>_q<N>` is that UDF on query N's arguments where they differ, e.g. `cleandate_q12`);
  `profile_queries.py`: where each query's time goes, per operator.
* Not compiled, so CPython in every variant: `addnoise` (registered without a signature); in the
  generic and no_type variants also every UDF using `json.loads` / `json.dumps`.
* q17 runs out of memory at the large scale with CPython's UDFs.
* Loading needs Python's `duckdb` imported with `RTLD_GLOBAL` (done by `run_queries.py`): the
  extension resolves DuckDB's symbols against that module's.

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
| build | the progressive extension (`build_extension.py --variant-set progressive`) |
| steps | each UDF's progression into `steps.txt` (`--expected-steps` stops on a difference) |
| scans | each UDF alone over its input: CPython and every step of its progression |
| queries | the 15 UDFBench queries that call a compiled UDF (q17 returns no rows and is left out), no-dictionary mode: CPython and every step of the query's progression |
| sweep | the hint-correctness sweep: the same scan inputs with 0-100% of the rows (in 10% steps) failing their type and shape guards (an extension built with `--forceable-guards`, `HIPY_GUARD_FAIL_RATE`), and for hot keys a hot tier holding that share of the coldest keys; against CPython and the same code without the hint (every pass on, the shapes or hot keys unused; HiPy for a type hint, which then hands every row to CPython -- and with the hint wrong, so does Tailored) |
| tables | the CSV files below |

Method: every measurement (a variant on a scan input or a query, or a sweep point) is `--runs` (7)
runs one after the other in one process; the first `--cold-runs` (2) are cold, the other 5 hot,
and a time is the mean of the hot runs. Every result is checked against CPython's.

Threads: scans, queries and sweep run twice (`--threads`, default `1,default`): once with
`SET threads = 1`, and once without setting it (DuckDB's default: every core), each into
`<out>/threads_1/` and `<out>/threads_default/`. CPython's UDFs hold the GIL, so they do not
scale with threads; a compiled UDF takes the GIL only for a row it hands to CPython (and lets it
go again for the rows after it), and each thread hands its rows' parsed JSON over through a slot
of its own.

Outputs in `<out>/results`, each with a `threads` column:

| File | One row per |
|---|---|
| `raw_scans.csv` | run of a UDF's scan: udf, lane, step, step_label, variant, run, run_kind (cold/hot), rows, seconds, ns_per_row, fallbacks, type_retries, matches_cpython |
| `raw_queries.csv` | run of a query: query, udfs, step, step_label, variant, run, run_kind, seconds, rows, fallbacks, type_retries, matches_cpython |
| `raw_sweep.csv` | run of a sweep point: udf, lane, hint_correct_pct, variant (tailored, or a baseline: cpython, hipy, nohint), run, run_kind, rows, seconds, ns_per_row, ... |
| `scans.csv`, `queries.csv` | step of a UDF's or query's progression: mean of the hot runs, speedup over CPython, over HiPy and over the step before |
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
