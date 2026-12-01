# Tailored Compilation for Python UDFs

This repository is the artifact for the PVLDB paper *Tailored Compilation: Harnessing Code Style to
Generate Fast Paths for Python UDFs*. It contains Haberdasher, which compiles Python UDFs for DuckDB
into code specialized to hints an LLM predicts from each UDF's code, comments and constants (likely
types, input shapes and data-structure access patterns), with guards that fall back to generic code
when a hint is wrong. Haberdasher is built on a fork of HiPy.

This README explains how to reproduce the paper's experiments. Developer documentation (the test
suite, speculative JSON typing, profiling) is in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md).

## Contents

| Path | What it is |
|---|---|
| `hipy/` | the compiler: HiPy plus the type, shape and structure specialization pipelines |
| `cppbackend/` | the C++ runtime and the build of the generated code |
| `benchmarking/UDFBench/extension/` | the DuckDB extension holding every compiled UDF variant, and the experiment drivers |
| `benchmarking/UDFBench/extension/predictions.json` | the LLM's hints for every UDF (types, shapes, hot keys) |
| `benchmarking/QURE/python/` | the 27 QURE UDFs and queries (TPC-H) |
| `benchmarking/Zillow/` | QFusor's Zillow UDFs and queries |
| `test/` | unit tests and differential tests against CPython |

## Hardware and software

The paper's numbers were measured on a dual-socket Intel Xeon Gold 5218R (20 cores per socket, 2×
hyper-threading, AVX-512), with 192 GB of DRAM and a 960 GB NVMe SSD.

* **AVX-512 is needed** for the vectorized shape guards and batched lookups. On a CPU without it,
  the speedups for shape and structure specialization will differ from the paper.
* Python 3.12, CMake, and a C++20 compiler.
* DuckDB v2.0.0: the Python package (`duckdb==2.0.0`) and a source checkout of the same version
  (the extension is built against it).
* About 100 GB of free disk space for the datasets and builds. <!-- TODO: check -->
* Running everything takes about <!-- TODO: hours --> hours, most of it the multi-threaded queries
  and the hint-correctness sweep.

## 1. Build Haberdasher

```sh
python3 -m venv venv && source venv/bin/activate
pip install -e .                        # installs the `hipy` package
pip install -r requirements.txt         # exact numpy/pandas versions used by the code generator
pip install duckdb==2.0.0 pyarrow pandas nltk scikit-learn pybind11

# Let pyarrow expose its C++ libraries and headers for linking
python -c "import pyarrow; pyarrow.create_library_symlinks()"

# Configure the C++ project that generated code is compiled into
cd cppbackend
touch standalone.cpp                    # placeholder; overwritten on each compile
cmake -B build-release -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release .
cd ..

export HIPY_STANDALONE_SOURCE=$(pwd)/cppbackend
export HIPY_STANDALONE_BUILD=$(pwd)/cppbackend/build-release
export PYTHONPATH=".:$PYTHONPATH"
```

Optionally, check the build with `pytest test` (a few minutes; see `docs/DEVELOPMENT.md`).

Get the DuckDB source the extension is built against:

```sh
git clone --branch v2.0.0 --depth 1 https://github.com/duckdb/duckdb.git ../duckdb
```

## 2. Get the datasets

**UDFBench** (the large dataset). Clone [UDFBench](https://github.com/athenarc/UDFBench) next to
this repository and use its scripts to download the dataset from Zenodo and load it into DuckDB:

```sh
git clone https://github.com/athenarc/UDFBench.git ../UDFBench
cd ../UDFBench
./automations/deploy_udfbench.sh ssd yes yes yes duckdb    # download, install, deploy; see its instructions.md
cd -
```

This produces the large DuckDB database (below, `udfbench_large.duckdb`) and the external files
the queries read (`<dataset>/externalfiles/large`). <!-- TODO: exact paths the script produces -->

**TPC-H (QURE)** and **Zillow** need no manual steps: the experiment driver generates TPC-H at scale
factor 10 with DuckDB's `dbgen`, and downloads the Zillow data from
[QFusor's Zenodo archive](https://zenodo.org/records/15608271).

## 3. Run the experiments

One command runs every measurement in the paper and writes the results as CSV files to
`paper_results/results`:

```sh
python benchmarking/UDFBench/extension/paper_experiments.py \
    --udfbench ../UDFBench \
    --db udfbench_large.duckdb \
    --external <dataset>/externalfiles/large \
    --duckdb-src ../duckdb \
    --out paper_results
```

It runs these stages in order (`--only build,data,...` runs a subset):

| Stage | What it does |
|---|---|
| `build` | builds the DuckDB extension with every compiled variant of the UDFBench, QURE and Zillow UDFs |
| `data` | creates the TPC-H and Zillow databases, unless they already exist |
| `steps` | records each UDF's sequence of optimizations, one per progressive step |
| `scans` | runs each UDF alone over its input: CPython, and each progressive step |
| `queries` | runs every query end to end: with 1 thread, CPython, HiPy, inlined SQL, and each progressive step; with 2–32 threads, CPython, HiPy, Haberdasher and inlined SQL |
| `sweep` | the robustness sweep: makes 0–100% of each UDF's hints wrong, and compares against the same code without hints |
| `tables` | writes the CSV files of results |

**Method.** Each measurement is 7 consecutive runs in one process. The first 2 are warm-up runs
and the reported time is the mean of the other 5. Every result is checked against CPython's.

**Interruptions.** Each measurement is saved as soon as it completes, so rerunning the same command
continues where it stopped. All measurements must come from one machine: a run started after a
reboot or on another machine stops, unless you pass `--allow-machine-change`.

**Shorter runs.** Scans use a 200,000-row sample of each UDF's input by default (`--full-inputs`
uses the whole input, which takes hours longer). To run fewer thread counts, pass
`--threads 1,8,32`; to run one benchmark, `--benchmarks udfbench`.

## 4. Make the figures

The figures are drawn by `plot_scripts/make_figures.py` from four CSV files in
`plot_scripts/data/`. <!-- TODO: check where make_figures.py lives in this repo -->

```sh
cp paper_results/results/{queries,scans,sweep}.csv plot_scripts/data/
# break_even_final.csv: see the note on Figure 10b below
pip install matplotlib seaborn          # and the Linux Biolinum font
python plot_scripts/make_figures.py     # writes plots/*.pdf
```

## Where each result comes from

| In the paper | Data | Figure function |
|---|---|---|
| Figure 5: UDFBench queries, single-threaded | `queries.csv` (`threads = 1`, `benchmark = udfbench`) | `fig_udfbench_queries` |
| Figure 6: QURE and Zillow queries, single-threaded | `queries.csv` (`threads = 1`, `benchmark = qure, zillow`) | `fig_qure_zillow_queries` |
| Table 1: average and maximum speedups | `queries.csv` | — |
| Figure 7: scaling with threads | `queries.csv` (all thread counts) | `fig_udfbench_threads` |
| Figures 8 and 9: progressive optimizations (waterfalls) | `scans.csv` | `fig_progressive` |
| Figure 10a: worst-case overhead | `sweep.csv` (`hint_correct_pct = 0`) | `fig_robustness` |
| Figure 10b: break-even hit rate | `break_even_final.csv` | `fig_robustness` |
| Table 2: hint prediction under obfuscation | <!-- TODO --> | — |

**Figure 10b.** The `sweep` stage changes the share of correct hints in steps of 10%. The figure
uses a finer rerun in steps of 1% for the UDFs whose break-even point is above 0%
(`break_even_final.csv`). <!-- TODO: the command for the 1% rerun -->

**Table 2 and `predictions.json`.** The experiments use the hints stored in
`predictions.json`, so reproducing the performance results needs no LLM access. Table 2 measures
how well two LLMs (Claude Fable 5.2 and GPT-6.2 Astra) predict those hints from the original UDFs
and from obfuscated versions, with 5 samples per model.
