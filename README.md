# UDF Adaptivity

Instead of compiling a single static version of a UDF which may be sub-optimal for its input data, we 
instead choose to compiler multiple specializations for a given UDF and adapt between them at run-time.
By tailoring the UDF code to the data at run-time, our approach can yield improved performance over static compilation approaches.

## Building HiPy 

Using Python 3.12, CMake, and a C++20 compiler, run the following commands:

```sh
# 1. Python side: install the compiler and its deps
python3 -m venv venv && source venv/bin/activate
pip install -e .            # runs setup.py; installs the `hipy` package
pip install -r requirements.txt   # pins exact numpy/pandas versions used by the codegen

# 2. Let pyarrow expose its C++ libs/headers for linking
python -c "import pyarrow; pyarrow.create_library_symlinks()"

# 3. Configure the C++ "standalone" project HiPy compiles generated code into
cd cppbackend
touch standalone.cpp                     # placeholder, HiPy overwrites it each run
cmake -B build-release -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release .
cd ..

# 4. Point HiPy at that build dir (compiler.py/interpreter.py read these env vars)
export HIPY_STANDALONE_SOURCE=$(pwd)/cppbackend
export HIPY_STANDALONE_BUILD=$(pwd)/cppbackend/build-release
export PYTHONPATH=".:$PYTHONPATH"

# 5. Run the test suite (each test end-to-end compiles a HiPy fn to C++ and runs it);
#    see "Running the tests" below for the DuckDB tests this skips by default
pytest test

# 6. To run the standalone binary by itself you can run
cmake --build ./cppbackend/build-release/ --target standalone
```

## Running the tests

`pytest test` runs everything except the differential tests in `test/differential`, which show up
as a row of `s` (skipped). Those compare compiled UDFs with CPython inside DuckDB and need a DuckDB
build directory, so they only run when `HIPY_DUCKDB_BUILD` is set (see "Checking against CPython"
below for what they do):

```sh
pip install duckdb pyarrow                                   # the reference side; skipped without them
export HIPY_DUCKDB_BUILD=$(pwd)/cppbackend/build-duckdb      # any directory; configured on first use
pytest test                                                  # now including test/differential
```

Each differential test builds its own DuckDB bench binary (about 30-60 s each, 66 of them), so
expect roughly an hour on top of the rest of the suite. A complete run has nothing skipped.

* `HIPY_DIFF_ROWS` (default 3000) and `HIPY_DIFF_SEED` (default 1) set how many fuzzed rows each
  test checks and which ones.
* To run a few: `pytest test/differential -k "jsonparse_list or clean or probe_none"`.
* If a bench crashes with an illegal instruction (SIGILL) inside simdjson, build without its
  AVX-512 kernel:
  `export HIPY_DUCKDB_CMAKE_ARGS="-DCMAKE_CXX_FLAGS=-DSIMDJSON_IMPLEMENTATION_ICELAKE=0"`
  (then delete the `HIPY_DUCKDB_BUILD` directory so it is configured again).

Two more checks are scripts rather than tests:

```sh
python test/differential/run.py                    # the same fuzz, larger: all UDFs, 20000 rows each
python test/differential/expressions.py            # ~220 small Python snippets vs CPython; no DuckDB, ~5 min
```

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

`benchmarking/UDFBench/dump_duckdb_benches.py` generates the bench for UDFBench's q14 this way.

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
python test/differential/run.py jsonparse_list clean --n 100000 --seed 7 --report mismatches.json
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

## Profiling with `perf`

The `CMakeLists.txt` has a `PROFILE_BUILD` option that adds `-fno-omit-frame-pointer -g`
and forces `RelWithDebInfo`, so `perf` can produce usable call graphs and
line-level annotation without touching your normal `build-release` build.

### 1. Configure and build `build-profile`

```sh
cd cppbackend
cmake -B build-profile -DPYTHON_EXECUTABLE=$(which python) -DPROFILE_BUILD=ON .
cmake --build build-profile --target clean_bench
cd ..
```

### 2. One-time machine setup

Install `perf` matching your running kernel (Ubuntu package names are
version-pinned to `uname -r`; if the exact `linux-tools-$(uname -r)` package
is broken/empty for your kernel, symlink an existing `perf` binary instead —
see `/usr/lib/linux-tools-*/perf`):

```sh
sudo apt update
sudo apt install linux-tools-common linux-tools-generic linux-tools-$(uname -r)
```

Allow perf event access and kernel symbol resolution (only needs to be done
once per machine; add to `/etc/sysctl.d/` to persist across reboots):

```sh
sudo sysctl kernel.perf_event_paranoid=-1
sudo sysctl kernel.kptr_restrict=0
```

### 3. Record a profile

`clean_bench` takes a mode argument (`unfused`, `fused`, or `both`) so a
single recording attributes samples to one implementation only. On hybrid
Intel CPUs (P-cores + E-cores), pin to the P-core cycles event so `perf
report` doesn't split output across `cpu_atom`/`cpu_core` groups:

```sh
perf record -F 999 -g --call-graph dwarf -e cpu_core/cycles/ -- \
  ./cppbackend/build-profile/clean_bench ../../large.db unfused
```

### 4. Inspect the profile

Text report, sorted by self-time:

```sh
perf report --stdio --sort=overhead,symbol | head -50
```

Line-level annotation of a specific hot function (needs the debug info from
`PROFILE_BUILD=ON`):

```sh
perf annotate clean
```

Interactive TUI:

```sh
perf report
```

### 5. Generate a flame graph

```sh
git clone https://github.com/brendangregg/FlameGraph

perf script > out.perf
./FlameGraph/stackcollapse-perf.pl out.perf > out.folded
./FlameGraph/flamegraph.pl out.folded > unfused.svg
```

Open `unfused.svg` in a browser (not an image viewer — it's an interactive
SVG with click-to-zoom and Ctrl+F search):

```sh
xdg-open unfused.svg
```

To compare against the hand-fused implementation, repeat steps 3–5 with
`fused` as the mode argument (`fused.svg`), then generate a differential
flame graph — red frames grew, blue frames shrank, relative to `unfused`:

```sh
./FlameGraph/difffolded.pl out.folded out_fused.folded > diff.folded
./FlameGraph/flamegraph.pl diff.folded > diff.svg
```
