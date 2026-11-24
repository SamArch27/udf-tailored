"""Per-lookup costs of the constant tables structure_specialization builds, measured once per machine.

The hot-tier cost model (structure_specialization.choose_hot) weighs what a hot tier costs every
lookup (h: its probe) against what it saves the lookups it answers (m: the main table's probe). Both
are properties of the machine and the table code, not of a UDF, so they are measured once, by
lookup_costs_bench.cpp on the real builtin::phf tables, compiled with the flags generated code gets,
and cached:

    $HIPY_LOOKUP_COSTS, or ~/.cache/hipy/lookup_costs-<cpu>.json

    hot_simd[bits]    ns/key, the batched lookups' hot-tier test (8 keys at a time), 2^bits slots
    hot_scalar[bits]  ns/key, PackedTable::index (one key at a time), 2^bits slots
    hashed_scalar[bits] ns/key, HashedTable::index (keys longer than 7 bytes), 2^bits slots
    hashset[n]        ns/key, HashSetTable::count of an n-key table (a hit): the table behind a hot tier

If the benchmark cannot be built (no compiler, no headers), DEFAULTS below -- measured on the Xeon
the UDFBench numbers come from (hashed_scalar: on another AVX-512 machine) -- stand in, so
compilation never fails for want of a measurement.
"""
import json
import math
import os
import platform
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "cppbackend")

DEFAULTS = {
    "hot_simd": {3: 0.496, 4: 0.496, 5: 0.436, 6: 0.411, 7: 0.463, 8: 0.489, 9: 0.607, 10: 0.578, 11: 0.454,
                 12: 0.468, 13: 0.509, 14: 0.693, 15: 0.607},
    "hot_scalar": {3: 1.799, 4: 1.864, 5: 1.865, 6: 1.892, 7: 2.398, 8: 3.891, 9: 4.497, 10: 4.264, 11: 4.4,
                   12: 5.426, 13: 6.856, 14: 7.64, 15: 6.768},
    "hashed_scalar": {3: 5.482, 4: 5.479, 5: 5.481, 6: 5.686, 7: 5.497, 8: 5.722, 9: 5.656, 10: 5.92, 11: 6.096,
                      12: 6.712, 13: 8.128, 14: 9.545, 15: 11.137},
    "hashset": {16: 18.951, 64: 18.195, 256: 19.072, 1024: 21.832, 4096: 21.645, 16384: 22.29, 65536: 26.312},
}
_costs = None


def _cpu():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return "".join(c if c.isalnum() else "_" for c in line.split(":", 1)[1].strip())[:60]
    except OSError:
        pass
    return platform.machine() or "cpu"


def cache_path():
    return os.environ.get("HIPY_LOOKUP_COSTS") or os.path.join(
        os.path.expanduser("~"), ".cache", "hipy", f"lookup_costs-{_cpu()}.json")


def measure():
    """Build and run lookup_costs_bench.cpp; its JSON, or None."""
    inc = [f"-I{CPP}"]
    try:
        import pyarrow
        inc.append(f"-I{pyarrow.get_include()}")
    except ImportError:
        pass
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "lookup_costs_bench")
        cmd = ["g++", "-std=c++20", "-O3", "-march=native", "-DNDEBUG", "-w", *inc,
               os.path.join(HERE, "lookup_costs_bench.cpp"), os.path.join(CPP, "simdjson.cpp"), "-o", exe, "-lpcre2-8"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            out = subprocess.run([exe], check=True, capture_output=True, text=True, timeout=600).stdout
            raw = json.loads(out)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            print(f"hipy: lookup cost benchmark failed ({e}); using default costs", file=sys.stderr)
            return None
    return {name: {int(k): float(v) for k, v in tbl.items()} for name, tbl in raw.items()}


def get():
    """The costs: cached, else measured now (a few seconds, once per machine), else DEFAULTS."""
    global _costs
    if _costs is None:
        path = cache_path()
        try:
            with open(path) as f:
                raw = json.load(f)
            if not set(DEFAULTS) <= set(raw):
                raise ValueError("measured by an older lookup_costs_bench.cpp")     # (measure again)
            _costs = {name: {int(k): float(v) for k, v in tbl.items()} for name, tbl in raw.items()}
        except (OSError, ValueError):
            _costs = measure()
            if _costs is not None:
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w") as f:
                        json.dump(_costs, f, indent=1)
                except OSError:
                    pass
            else:
                _costs = DEFAULTS
        _costs = _monotone(_costs)
    return _costs


def _monotone(costs):
    """A bigger table never costs less to probe: timing noise is smoothed out (running maximum)."""
    out = {}
    for name, tbl in costs.items():
        run, sm = 0.0, {}
        for k in sorted(tbl):
            run = max(run, tbl[k])
            sm[k] = run
        out[name] = sm
    return out


def at(tbl, x):
    """tbl's value at x, interpolated in log2(x) between the measured sizes (clamped at the ends)."""
    ks = sorted(tbl)
    if x <= ks[0]:
        return tbl[ks[0]]
    if x >= ks[-1]:
        return tbl[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= x <= b:
            t = (math.log2(x) - math.log2(a)) / (math.log2(b) - math.log2(a))
            return tbl[a] + t * (tbl[b] - tbl[a])


def by_bits(tbl, bits):
    """A PackedTable or HashedTable cost (keyed by slot bits) at `bits`, clamped to the measured range."""
    ks = sorted(tbl)
    return tbl[min(max(bits, ks[0]), ks[-1])]
