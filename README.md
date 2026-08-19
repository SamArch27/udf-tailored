# UDF Pipelining

SQL queries often invoke Python UDFs, which compose functionality through library calls. However, composition involves costly materialization, and data copies,
as database systems cannot optimize across abstraction boundaries. We aim to explore how database systems can leverage pipelining to optimize across
abstraction boundaries and pipeline data processing within UDFs to substantially improve the performance of UDF-centric analytical query processing.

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

# 5. Run the test suite (each test end-to-end compiles a HiPy fn to C++ and runs it)
pytest test

# 6. To run the standalone binary by itself you can run
cmake --build ./cppbackend/build-release/ --target standalone
```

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

perf script -e cpu_core/cycles/ > out.perf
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