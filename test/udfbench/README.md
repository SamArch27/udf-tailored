# UDF Bench scalar UDF tests

One test file per UDF (`test_<name>.py`), covering all 24 UDFBench scalar
UDFs, each compiled as faithfully as possible to its original source in
`scalar.zip` (function-name changes aside). Each file compiles the UDF's
own, unmodified `try`/`except` version (`fn_with_except`) and, where
compilable, a second copy with the `except:` removed (`fn_without_except`)
to exercise the no-try/except / unrecovered-error path.

Run with `pytest test/udfbench` from the repo root (`udf-pipelining` on
`PYTHONPATH`), once the C++ backend is built (`cmake --build
cppbackend/build-debug --target standalone` picks up regenerated
`standalone.cpp` automatically on each test run).

## No-except semantics

HiPy does not have a Python-interpreter fallback: an error that escapes a
compiled UDF with nothing to catch it (no enclosing `try`/`except`) is
thrown as a plain C++ exception (`builtin::HipyError`, or occasionally a
lower-level `std::` one) and propagates out of `main()` uncaught,
terminating the process. `hipy.interpreter.check_raises_like_python`
checks exactly that: the compiled program exits non-zero, after confirming
via a real, in-process Python call that this input genuinely does raise.

## Two real formatting bugs found and fixed

Comparing this suite's expected output against what real Python actually
produces (rather than what HiPy happened to already produce) turned up two
genuine bugs in the C++ backend, both now fixed in `cppbackend/builtin.h`:

- **`float_to_string` truncated to a fixed 6 decimal places** instead of
  matching Python's `repr(float)`/`str(float)` (shortest round-trip
  decimal, fixed notation for exponents roughly in `[-4, 16]` and
  scientific otherwise). `10.0/1.09` printed as `9.174312` instead of
  `9.174311926605505`. Fixed by reimplementing `float_to_string` on top of
  `std::to_chars`'s shortest round-trip digits, reformatted to match
  CPython's `format_float_short` rules exactly (verified against Python's
  own `repr()` across normal, whole-number, very large/small, and
  scientific-notation inputs).
- **`json.dumps` was fully compact** (`["a","b","c"]`, via
  `nlohmann::json::dump()`'s default separators) instead of matching
  Python's default `(", ", ": ")` separators (`["a", "b", "c"]`). Fixed by
  building the `list[str]` JSON array string by hand instead of calling
  `dump()` on the whole array.

An earlier version of this README claimed both of these were intentional
and not bugs, and "fixed" the test suite by changing the expected values
to match HiPy's (wrong) output instead of fixing the generator. That was
itself wrong — verified directly against CPython — so both the generator
and the affected tests (`test_converttoeuro`, `test_jsort`, `test_jpack`)
have been corrected to match real Python behavior.

## Two small pre-existing gaps fixed along the way

- `dict[key]` used `operator[]`, which silently default-inserts a missing
  key instead of raising like Python's `KeyError` — needed for
  `converttoeuro`.
- `list[i]` used raw `operator[]` with no bounds check (UB, not a real
  error) — needed for `extractclass`/`extractcode`/`extractid`.

Also added: `math.log10`, with an explicit domain check so it raises on
`x <= 0` like Python's does — needed for `log_10`.

## Known limitations

- `jaccard`'s nested-list JSON variant (comparing two `list[list[str]]`
  inputs) is not covered; only the flatter shape is tested.
- A couple of UDFs (see individual test files) have no meaningful
  `without_except` case because their `except:` is unreachable for any
  input the original source's type signature allows.
