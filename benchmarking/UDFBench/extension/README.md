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

| Name in SQL | What runs |
|---|---|
| `jsort` (UDFBench's own name) | the original Python UDF (DuckDB's Python UDF path) |
| `jsort_generic` | HiPy without predictions, structure specialization or regex compilation; a UDF using `json.loads` / `json.dumps` does not compile there (no type annotation) and is CPython |
| `jsort_tailored` | the predicted JSON types, shapes, structure specialization and regex compilation, every pass |
| `jsort_no_<pass>` | `_tailored` without one pass: `pipelining`, `unboxing`, `copy_elision`, `structure`, `regex` |
| `jsort_no_type`, `_top1_type`, `_no_shape` | `_tailored` without the predicted types / with only the most likely one / without shapes |
| `hipy_fallbacks()`, `hipy_retries()` | rows the compiled code handed to CPython / to the next predicted type since loading |

* `predictions.json` stands in for the LLM: per UDF the three most likely JSON types, the
  argument shapes, and for a UDF that only serializes JSON (jpack) the type of `json.dumps`'s
  argument. `json.loads` / `json.dumps` compile only with these annotations.
* `run_queries.py` rewrites a query's UDF names per variant (also inside the SQL strings the
  aggregate UDFs run), runs writes in a rolled-back transaction, seeds NumPy and checks each
  variant's result against CPython's. `--sql-aggregates` uses `queries_sql/` (SQL in place of
  UDFBench's Python aggregates and table functions), `--volatile` registers every UDF volatile
  (no once-per-dictionary-entry evaluation).
* `scan_udfs.py`: one scan query per UDF over its real input (one call per row);
  `profile_queries.py`: where each query's time goes, per operator.
* Not compiled, so CPython in every variant: `addnoise` (registered without a signature); in the
  generic and no_type variants also every UDF using `json.loads` / `json.dumps`.
* q17 runs out of memory at the large scale with CPython's UDFs.
* Loading needs Python's `duckdb` imported with `RTLD_GLOBAL` (done by `run_queries.py`): the
  extension resolves DuckDB's symbols against that module's.
