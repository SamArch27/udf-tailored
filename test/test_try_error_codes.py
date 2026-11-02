# Failures of builtins with a non-throwing "try" form (int(), json.loads)
# inside a try body are reported through builtin::hipy_fail_try() instead
# of a C++ exception -- see CPPBackend._in_try_fn. These tests pin the
# observable semantics, which must be identical to the exception path:
# the except body runs, results merge, and failures the status path
# doesn't cover (inside loop/comprehension body functions) still get caught.
import json
import math

import hipy
import hipy.lib.json
import hipy.lib.math
from hipy.interpreter import check_prints
from hipy.test_utils import not_constant


@hipy.compiled_function
def to_int(s: str) -> int:
    try:
        return int(s)
    except:
        return -1


@hipy.compiled_function
def fn_int():
    print(to_int(not_constant("42")))
    print(to_int(not_constant("4x2")))
    print(to_int(not_constant("")))
    print(to_int("7"))
    print(to_int("nope"))


def test_int_failure_in_try():
    check_prints(fn_int, """42
-1
-1
7
-1
""")


def first_or_marker(s: str) -> str:
    try:
        names = json.loads(s)
        return names[0]
    except:
        return "<bad>"


def test_json_failure_in_try():
    # json.loads compiles only for a predicted type (hipy/lib/json.py): list[str] here. Malformed
    # JSON and an index error are the UDF's own except, answered by the compiled code; a document
    # of another type is CPython's (the fallback).
    from hipy.test_utils import check_typed
    check_typed(first_or_marker, "list[str]", [
        (('["ann","bob"]',), False),
        (('Martin Kusch',), False),          # malformed JSON
        (('{"a": "b"}',), True),             # wrong shape: CPython
        (('[1, 2]',), True),                 # wrong element type: CPython
        (('[]',), False),                    # parses, then index error (still caught)
    ])


@hipy.compiled_function
def inner(s: str) -> int:
    try:
        return int(s)
    except:
        return 100            # inner failure handled; the caller's try continues


@hipy.compiled_function
def nested(s: str) -> int:
    try:
        a = inner(s)
        return a + int(s[:1])  # outer failure possible after the inner one
    except:
        return 1000


@hipy.compiled_function
def fn_nested():
    print(nested(not_constant("55")))   # 55 + 5
    print(nested(not_constant("x5")))   # inner fails (100), then int("x") fails -> 1000
    print(nested(not_constant("5x")))   # inner fails (100), outer int("5")=5


def test_nested_try():
    check_prints(fn_nested, """60
1000
105
""")


@hipy.compiled_function
def sum_ints(parts: str) -> int:
    try:
        return sum([int(p) for p in parts.split(",")])   # failure inside a comprehension body
    except:
        return -1


@hipy.compiled_function
def fn_comprehension():
    print(sum_ints(not_constant("1,2,3")))
    print(sum_ints(not_constant("1,x,3")))


def test_failure_inside_loop_body_still_caught():
    check_prints(fn_comprehension, """6
-1
""")


# --- the other failure modes UDFBench wraps in `except`: list index
# (split()[n], findall()[0]), dict key, string index, math domain. ---
@hipy.compiled_function
def second_part(project: str) -> str:
    try:
        return project.split("::")[1]
    except:
        return ""


@hipy.compiled_function
def euro(x: float, cur: str) -> float:
    rates = {'EUR': 1.0, 'USD': 1.09}
    try:
        return x / rates[cur]
    except:
        return 0.0


@hipy.compiled_function
def first_char_upper(word: str) -> str:
    try:
        return word[0].upper()
    except:
        return "?"


@hipy.compiled_function
def log10_or_neg(x: float) -> float:
    try:
        return math.log10(x)
    except:
        return -1.0


@hipy.compiled_function
def fn_other_failures():
    print(second_part(not_constant("a::b::c")))
    print(second_part(not_constant("only")))
    print(euro(not_constant(10.9), not_constant("USD")))
    print(euro(not_constant(10.9), not_constant("XXX")))
    print(first_char_upper(not_constant("hello")))
    print(first_char_upper(not_constant("")))
    print(log10_or_neg(not_constant(100.0)))
    print(log10_or_neg(not_constant(0.0)))
    print(log10_or_neg(not_constant(-5.0)))


def test_other_failure_modes_in_try():
    check_prints(fn_other_failures, """b

10.0
0.0
H
?
2.0
-1.0
-1.0
""")
