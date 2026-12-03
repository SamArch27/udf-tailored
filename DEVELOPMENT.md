# Development

Build instructions are in the [README](README.md#1-build-haberdasher).

## Running the tests

`pytest test` runs everything except the differential tests in `test/differential`, which show up
as a row of `s` (skipped). Those compare compiled UDFs with CPython inside DuckDB and need a DuckDB
build directory, so they only run when `HIPY_DUCKDB_BUILD` is set (see "Checking against CPython"
below for what they do):

```sh
pip install duckdb==1.5.5 pyarrow                            # the reference side; skipped without them
export HIPY_DUCKDB_BUILD=$(pwd)/cppbackend/build-duckdb      # any directory; configured on first use
pytest test                                                  # now including test/differential
```

The benches link the vendored `cppbackend/libduckdb.so` (DuckDB 1.5.5), which cannot open a database
written by a newer DuckDB, so run them in an environment with `duckdb==1.5.5` (the experiments in
the README use 2.0.0).

Each differential test builds its own DuckDB bench binary (about 30-60 s each, 66 of them), so
expect roughly an hour on top of the rest of the suite. A complete run has nothing skipped.

* `HIPY_DIFF_ROWS` (default 3000) and `HIPY_DIFF_SEED` (default 1) set how many fuzzed rows each
  test checks and which ones.
* To run a few: `pytest test/differential -k "jsonparse or clean or probe_none"`.
* If a bench crashes with an illegal instruction (SIGILL) inside simdjson, build without its
  AVX-512 kernel:
  `export HIPY_DUCKDB_CMAKE_ARGS="-DCMAKE_CXX_FLAGS=-DSIMDJSON_IMPLEMENTATION_ICELAKE=0"`
  (then delete the `HIPY_DUCKDB_BUILD` directory so it is configured again).

Two more checks are scripts rather than tests:

```sh
python test/differential/run.py                    # the same fuzz, larger: all UDFs, 20000 rows each
python test/differential/expressions.py            # ~220 small Python snippets vs CPython; no DuckDB, ~5 min
```

## Hints

`hipy/hints` decides which hints a UDF is compiled with. `build_extension.py` runs it for every UDF:

```python
import hipy.hints as hints

features = hints.extract(udf, name="jsort")                  # the AST extractor
raw = hints.FilePredictor("predictions.json").predict(features)
validated, rejected = hints.validate(features, raw)
```

* `extract.py` reads the UDF's source and lists what a hint can be about: its `json.loads` /
  `json.dumps` calls, its string arguments and the operations applied to them, and the constant
  sets, dicts and regex patterns it reads (with whether the UDF ever modifies them).
* `predict.py`: a predictor turns those features into hints (JSON types, argument shapes, hot
  keys). `FilePredictor` reads them from `benchmarking/UDFBench/extension/predictions.json`. Another
  predictor, such as one that asks an LLM, subclasses `HintPredictor`; `prompt_input(features)` gives
  the UDF's source and features as JSON.
* `validate.py` drops hints that cannot apply to the UDF's code: a JSON type for a UDF without
  `json.loads`, a malformed type or more than three, a shape that is not fixed-width or names an
  argument the UDF does not have, a hot key that is not a key of a read-only set or dict. The
  extension's manifest records each UDF's `features` and any `rejected_hints` with the reason.

`test/test_hints.py` tests the extractor and validation; it compiles nothing and runs in a second.

## Speculating on JSON types

`json.loads` can return anything, and a compiled UDF needs static types. `hipy.speculative.compile_typed`
compiles a UDF *as if* every `json.loads(...)` in it returned a given type, and falls back to CPython
for the rows where that turns out to be wrong:

```python
from hipy.speculative import compile_typed

typed = compile_typed(jsonparse, "list[dict[str,str]]")      # str, list[T], dict[str,T], nested
module = hipy.compiler.compile(typed, [str_type, str_type], fallback=False, debug=False)
cppbackend.write_duckdb_bench(typed.pyfunc.__name__, module, "jsonparse_bench.cpp")
```

* `json.loads` parses the text and returns a typed *handle* into the parsed document. Nothing is
  converted or checked up front, and nothing is boxed.
* Every read through a handle checks only the value it touches. A value of another type sets a
  thread-local "fallback requested" flag and yields an empty stand-in; the compiled code runs on.
* The DuckDB wrapper checks the flag after each row and, if it is set, throws the compiled result
  away and calls the original Python function for that row.

So the type describes what the UDF *reads*: a UDF that only looks at the first element of a list
only has its first element checked, and the rest of the document can be anything. Handles are
read-only (iteration, `len`, indexing, slicing, `in`, `.get`, `.keys()/.values()/.items()`,
`isinstance`); mutating one, or calling `json.loads` inside a loop, is a compile error -- copy it
first (`list(h)`, `sorted(h)`, `[x for x in h]`).

The same flag covers everything else the compiled code cannot answer the way CPython does. Inside
a `compile_typed` UDF these hand the row to CPython instead of answering wrongly:

* string operations whose compiled form is only right for ASCII (`lower`, `upper`, `strip`,
  `split()`, `find`, indexing, slicing, iterating characters, `isdigit`, `repr`) on non-ASCII text;
* `+`, `-`, `*` on ints whose result does not fit 64 bits, `int()` of such a float or text;
* iterating a `dict` built by the UDF that has more than one key (it is a hash table, without
  Python's insertion order);
* a `None` that is used: HiPy has no Optional type, so where a function returns `None` on one path
  and a value on another (`d.get(k)`), the `None` only stays on the compiled path if it is
  returned as it is (`return d.get(k)`, through any number of calls -- it becomes SQL NULL) or
  only tested for truth (`if d.get(k):`, `d.get(k) or ""`). Assigned to a variable, compared,
  or passed on, it is a row for CPython.

`and` / `or` are exactly Python's in such a UDF: the right operand is evaluated only when Python
evaluates it, and the result is the operand that decided (operands of two different types are
only accepted where the result is just tested, as in an `if`).

### Checking against CPython

`test/differential` compares compiled UDFs with CPython through DuckDB: the reference is the
original Python function registered as a native DuckDB Python UDF, the candidate is the bench built
from `compile_typed`, and both run over a fuzz corpus (well-typed documents, documents that leave
the type in read and unread places, the corners where simdjson and Python's `json` differ,
random mutations, non-ASCII text, SQL NULLs). A row passes if both give the same SQL value, or
both fail.

```sh
export HIPY_DUCKDB_BUILD=$(pwd)/cppbackend/build-duckdb        # any directory; configured on first use
python test/differential/run.py                                # all UDFs, 20000 rows each
python test/differential/run.py jsonparse clean --n 100000 --seed 7 --report mismatches.json
pytest test/differential                                       # the same, smaller, as tests
```

`test/differential/expressions.py` is a quicker sweep of the language itself rather than of JSON
documents: each snippet in `expressions.txt` (an expression or a short function body over two
strings) is compiled with `compile_typed` and run on a grid of inputs, and the result -- value,
None, exception or fallback -- is compared with CPython's. Add a snippet there to have it checked.

`test/differential/udfs.py` lists what is covered: the UDFBench JSON UDFs (`jsonparse`,
`jsoncount`, `jsort`, `jsortvalues`, `removeshortterms`, `clean`, `jaccard`) and a set of small
probes, one per handle operation, string operation and Python rule the compiled code has to get
right (None, `and`/`or`, slices, integer overflow, dict order, ...). Add a UDF there to have it
fuzzed.
