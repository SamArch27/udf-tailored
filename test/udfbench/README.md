# UDF Bench scalar UDF exception-handling tests

For each UDF that HiPy can currently compile, this gives you a pair of test files:

- `test_<name>_with_except.py` — the UDF **unmodified**, except block intact. On bad
  input, HiPy's `try_except` builtin should handle the failure entirely inside the
  compiled C++ path (the error-code/goto mechanism fires and is caught right there),
  so the Python fallback should never be needed.
- `test_<name>_without_except.py` — the UDF **modified**, except block removed, to
  confirm the error correctly propagates all the way to the top with no enclosing
  try/except, and that HiPy's runtime fallback recovers the right answer by
  re-running the reference implementation in the embedded Python interpreter.

Run with `pytest test_*.py` from inside `udf-pipelining/test/` (or point pytest at
this directory with `udf-pipelining` on `PYTHONPATH`) once you've applied the
error-handling patch and rebuilt the C++ backend.

## How the "without_except" tests are built — please read this

Removing the `except:` from the *only* function being compiled would also remove it
from the Python fallback, since HiPy's fallback replays the exact same, uncompiled
`pyfunc` — so a naive test would crash identically on both paths and prove nothing.

Instead, each `without_except` file defines two functions with the same behavior:
a `<name>` reference implementation (except intact, never compiled) and a
`<name>_no_except` copy (except removed, this is the one HiPy compiles). The
top-level `fn()` entry calls the no-except copy. We then do:

```python
fn.get_compiled_fn()             # force staging while pyfunc.__name__ is still "fn"
fn.pyfunc.__name__ = "fallback_target"
```

HiPy's fallback re-imports and calls `(module, pyfunc.__name__)` at runtime — it
isn't tied to `fn`'s own identity, just to that name lookup — so this points the
fallback at `fallback_target()`, a plain function that calls the *reference*
(has-except) implementation. A passing test therefore proves two things at once:
(1) the compiled path really did hit an unrecovered error and bail out (if it
hadn't, it would have used the no-except body's own result), and (2) the runtime
fallback genuinely reached and ran real interpreted Python, recovering the correct
value.

**Side-effect caveat:** the current fallback design re-runs `fn()`'s entire body
from scratch on failure, with no way to undo `print()`s that already happened
before the failing call within the same compiled entry. To avoid double-printed
output, every `without_except` test's `fn()` makes exactly one UDF call — don't
add more calls before the failing one without accounting for this.

## Two small pre-existing gaps fixed along the way

While building these, two gaps in HiPy's *existing* C++ codegen (unrelated to the
new error-handling feature, but required for these UDFs to actually exercise it)
were also fixed, since several of these tests are meaningless without them:

- `dict[key]` used `operator[]`, which silently default-inserts a missing key
  instead of raising like Python's `KeyError` — needed for `converttoeuro`.
- `list[i]` used raw `operator[]` with no bounds check (UB, not a real error) —
  needed for `extractclass`/`extractcode`/`extractid`.

Also added: `math.log10` (HiPy's `math` module only had `fact()` before), with an
explicit domain check so it raises on `x <= 0` like Python's does — needed for
`log_10`.

## UDFs covered (12 of 24)

`converttoeuro`, `extractclass`, `extractcode`, `extractid`, `extractyear`,
`extractmonth`, `extractday`, `jsoncount`, `jsort`, `jsortvalues`\*,
`removeshortterms`\*, `log_10`

\* `jsortvalues` and `removeshortterms` only have a `with_except` test. Their
`without_except` variant hits an unrelated, pre-existing HiPy compiler limitation
(a `NotImplementedError` from `ir_type()`) when a nested closure function
(`sortname`/`removeshortwords`) is used inside a `for`-comprehension that isn't
itself wrapped in a `try`. The *with_except* version works fine because the outer
`try` happens to route that closure through a different, working code path. Flagging
this as a separate bug rather than working around it silently.

## UDFs NOT included (12 of 24), and why

HiPy's current stdlib coverage is intentionally narrow (`hipy/lib/`: builtins,
json — list[str] only, math, pickle, statistics, plus a bit of numpy/pandas/sklearn).
These UDFs use constructs it doesn't support today, confirmed by actually attempting
to trace each one rather than guessed from reading the source:

| UDF | Blocker |
|---|---|
| `addnoise` | uses `random` — no HiPy module |
| `cleandate` | uses `str.count()` — not implemented on HiPy's `str` |
| `extractprojectid`, `keywords`, `stem` | use `re` — no HiPy module |
| `filterstopwords`, `jaccard` | use a Python `set()` literal — no `set` type in HiPy |
| `frequentterms` | uses `collections.Counter` + `heapq` — unsupported |
| `jpack` | calls `str.split()` with no argument; HiPy's `split` requires an explicit pattern |
| `jsonparse`, `jaccard` | need JSON that isn't `list[str]` (dicts, mixed types, nested lists) — HiPy's `json.loads` is specialized to `list[str]` only |

`extractfunder` and `lowerize` trace and run fine, but their `except:` is
unreachable for any `str`-typed input (the logic guards against the only failure
mode before the risky operation), so there's no input that can meaningfully
exercise the fallback — I left them out rather than ship a test that can't fail
either way.

## Update: a real bug found via your test run, now fixed

Running this suite against a real build caught a genuine bug in the fallback
mechanism itself, plus two test-authoring mistakes on my side. Both are now
fixed — see `hipy_error_handling_incremental2.patch` (apply after the first
incremental patch).

**The real bug:** the `without_except` tests originally pointed HiPy's runtime
fallback at a different function by mutating `fn.pyfunc.__name__`. But
`HLCFunction.get_name()` — which `hipy.interpreter.check_prints` uses to know
*which actual compiled C++ function to invoke* — reads that exact same
attribute. Renaming it for the fallback's benefit broke the test harness's own
lookup, so `main()` tried to call a function (`fallback_target`) that was never
compiled, and every `without_except` test failed at the C++ build step
(`'fallback_target' was not declared in this scope`). Fixed by adding a
dedicated `HLCFunction.fallback_name` attribute, decoupled from `get_name()`;
the tests now set `fn.fallback_name = "fallback_target"` instead of touching
`__name__`.

**The two test-authoring mistakes:** `test_converttoeuro_with_except` and
`test_jsort_with_except` had incorrect expected values — I'd computed them with
Python's own `str(float)`/`json.dumps()`, but HiPy's compiled output formats
differently on purpose: floats print via `builtin::float_to_string` (fixed
6-decimal, not full round-trip precision) and `json.dumps` output is compact
(no space after `,`/`:`, via nlohmann's default `dump()`). Neither is a HiPy
bug — I just computed the wrong expected strings. Fixed by mirroring both
formatting behaviors in the generator instead of using Python's defaults.

