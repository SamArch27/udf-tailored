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
