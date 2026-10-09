# ---------------------------------------------------------------------
# pytest entry for the differential harness (run.py): every UDF in udfs.py, compiled with
# hipy.speculative.compile_typed and run through DuckDB over a fuzz corpus, must give exactly
# what the original Python function gives as a native DuckDB Python UDF.
#
# It needs the DuckDB bench build (cppbackend's CMake project, one target per UDF, ~1 minute
# each to build), so it only runs when asked to:
#
#     HIPY_DUCKDB_BUILD=<cmake build dir> pytest test/differential
#
# HIPY_DIFF_ROWS (default 3000) and HIPY_DIFF_SEED (default 1) size and seed the corpus;
# `python test/differential/run.py --n 40000 ...` is the same thing for longer runs.
# ---------------------------------------------------------------------
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import udfs    # noqa: E402

pytestmark = pytest.mark.skipif(
    not os.environ.get("HIPY_DUCKDB_BUILD"),
    reason="set HIPY_DUCKDB_BUILD to a cmake build directory for the DuckDB benches to run the differential fuzz")


@pytest.mark.parametrize("name", list(udfs.CONFIGS))
def test_matches_cpython(name):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import run
    result = run.run(name, int(os.environ.get("HIPY_DIFF_ROWS", "3000")), int(os.environ.get("HIPY_DIFF_SEED", "1")),
                     verbose=False)
    assert result["checked"] > 0
    assert not result["mismatches"], (
        f"{len(result['mismatches'])} of {result['checked']} rows differ from CPython, e.g. "
        + "; ".join(f"args={m['args']!r} reference={m['reference']!r} compiled={m['compiled']!r}"[:400]
                    for m in result["mismatches"][:3]))
