# ---------------------------------------------------------------------
# hipy.speculative.compile_typed: a UDF's json.loads results are typed handles into the parsed
# document, every read checks only the value it touches, and a value of another type requests
# the CPython fallback (a flag the caller -- the DuckDB wrapper -- checks after the call).
#
# These tests observe a compiled call the way the wrapper does: was the fallback requested,
# else was the result None, else what is the value (or did the call raise). Every case says
# which of those it expects; for the ones the compiled code answers, the expected value is
# what the original Python function returns.
#
# The exhaustive comparison against CPython is the differential harness (test/differential),
# which fuzzes the same UDFs through DuckDB; see test_differential.py.
# ---------------------------------------------------------------------
import json

import pytest

import hipy
import hipy.compiler
import hipy.interpreter
import hipy.lib.builtins
import hipy.cppbackend as cppbackend
import hipy.intrinsics as intrinsics
from hipy.speculative import compile_typed
from hipy.test_utils import not_constant

from hipy.test_utils import FALLBACK, check_typed as _check, observe_typed as _observe


# ---------------------------------------------------------------------
# UDFBench's jsonparse (q14)
# ---------------------------------------------------------------------
def jsonparse(json_content: str, key1: str) -> str:
    try:
        data = json.loads(json_content)
        if isinstance(data, list):
            for item in data:
                return item.get(key1)
        elif isinstance(data, dict):
            return data.get(key1)
        else:
            return None
    except:
        return None


def test_jsonparse_list():
    _check(jsonparse, "list[dict[str,str]]", [
        (('[{"value":"A"}]', "value"), False),
        (('[{"value":"B","datainfo":null,"qualifier":{"classid":"x"}},{"value":7}]', "value"), False),   # unread siblings
        (('[{"value":"E"},5,null,"x",[1]]', "value"), False),      # later elements are never read
        (('[]', "value"), False),                                  # -> None
        (('[{"x":"y"}]', "value"), False),                         # missing key -> None
        (('[{"value":""}]', "value"), False),                      # a real empty string is not None
        (('[{"value":"G","value":"H"}]', "value"), False),         # repeated key: the last one
        (('[{"value":5,"value":"I"}]', "value"), False),
        (('[{"\\u0076alue":"J \\u00e9\\ud83d\\ude00"}]', "value"), False),   # escapes in key and value
        (('[{"vé":"K"}]', "vé"), False),                 # non-ASCII key (and constant)
        ((' \n[ { "value" : "L" } ]\t', "value"), False),
        (('[{"value":5.5}]', "value"), True),                      # the value read is not a string
        (('[{"value":null}]', "value"), True),
        (('[{"value":{"k":1}}]', "value"), True),
        (('[{"value":["a"]}]', "value"), True),
        (('[{"value":"J","value":5}]', "value"), True),
        (('[7]', "value"), True),                                  # the first element is not an object
        (('[null]', "value"), True),
        (('{"value":"D"}', "value"), True),                        # the root is not a list
        (('"value"', "value"), True),
        (('5', "value"), True),
        (('not json', "value"), False),                            # certainly not JSON: raises, the except answers
        (('[{"value":NaN}]', "value"), True),                      # simdjson refuses what Python accepts: CPython decides
        (('', "value"), False),                                    # no JSON value at all: raises, the except answers
        (('[{"value":"A"}] x', "value"), False),                   # extra data: raises, the except answers
        (('[{"value":"A","x":NaN}]', "value"), True),              # Python's json accepts NaN, simdjson does not
        (('﻿[{"value":"A"}]', "value"), False),               # Python's json refuses a byte-order mark: raises too
        (('[{"value":"M"}]', "value"), False),                     # the flag does not stick
    ])


def test_jsonparse_dict():
    _check(jsonparse, "dict[str,str]", [
        (('{"value":"A"}', "value"), False),
        (('{"value":"A","other":[1,{"x":null}]}', "value"), False),     # unread values of other types
        (('{"other":"x"}', "value"), False),
        (('{}', "value"), False),
        (('{"value":"a","value":"b"}', "value"), False),
        (('{"value":1}', "value"), True),
        (('[{"value":"A"}]', "value"), True),
        (('null', "value"), True),
        (('{"value":"A"', "value"), False),                        # unterminated: raises, the except answers
    ])


# ---------------------------------------------------------------------
# list[str]: whole-list UDFs
# ---------------------------------------------------------------------
def jsort(jval: str) -> str:
    try:
        return json.dumps(sorted(json.loads(jval)))
    except:
        return "[]"


def clean(val: str) -> str:
    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])

    def sortname(name):
        return " ".join(sorted(name.split(' ')))

    def cleanpy(val):
        name_list = json.loads(val)
        name_list = [name.lower() for name in name_list]
        name_list = [removeshortwords(name) for name in name_list]
        name_list = [sortname(name) for name in name_list]
        return json.dumps(sorted(name_list))

    if val:
        try:
            return cleanpy(val)
        except:
            return "[]"
    else:
        return None


def jsoncount(jval: str) -> int:
    try:
        if jval[0] == '[':
            tot_json = json.loads(jval)
            return int(len(tot_json))
        else:
            return 1
    except:
        return None


def jaccard(arg1: str, arg2: str) -> float:
    if arg1 is not None and arg2 is not None:
        try:
            r = json.loads(arg1)
            s = json.loads(arg2)
            rset = set([tuple(x) if type(x) == list else x for x in r])
            sset = set([tuple(x) if type(x) == list else x for x in s])
            return float(len(rset & sset)) / (len(rset | sset))
        except:
            return None
    else:
        return None


def test_jsort():
    _check(jsort, "list[str]", [
        (('["b","a","c"]',), False),
        (('[]',), False),
        (('["b a","B","\\u00e9","e","\\ud83d\\ude00","\\u007f","\\""]',), False),   # json.dumps escapes non-ASCII
        (('["b",1]',), True),                    # an element read is not a string
        (('[3,1,2]',), True),
        (('{"a":"b"}',), True),
        (('nope',), False),                      # certainly not JSON: the except returns "[]"
    ])


def test_clean():
    _check(clean, "list[str]", [
        (('["John Smith", "de la Cruz", "A Bc Def"]',), False),
        (('["  a  bb   ccc  "]',), False),
        (('[]',), False),
        (('["\\u00c9cole de Paris"]',), False),  # lower() maps any text, as CPython does
        (('["ab\\u00e9"]',), False),
        (('["\\u0130stanbul \\u00df"]',), False),    # one character to two: İ -> i̇
        (('["\\u039f\\u0394\\u039f\\u03a3"]',), False),  # a final capital sigma lowercases to ς
        (('["x", 5]',), True),
        (('',), False),                          # `if val:` -> None, json.loads never runs
    ])


def test_jsoncount():
    _check(jsoncount, "list[str]", [
        (('["a","b"]',), False),
        (('[1,{"a":null},[],"x"]',), False),     # len reads no element: their types do not matter
        (('[]',), False),
        (('{"a":1}',), False),                   # not starting with '[' -> 1, json.loads never runs
        (('',), False),                          # jval[0] raises -> None
        (('[1,2',), False),                      # malformed: raises -> None
        (('\u00e9[1]',), False),                 # jval[0] counts characters, as CPython does
        (('\U0001f600[1]',), False),
    ])


def test_jaccard():
    _check(jaccard, "list[str]", [
        (('["a","b","c"]', '["b","c","d"]'), False),
        (('["a","a"]', '["a"]'), False),
        (('[]', '[]'), False),                   # ZeroDivisionError -> None
        (('["a"]', '[]'), False),
        (('[["a"]]', '["a"]'), True),            # an element is a list
        (('["a"]', 'x'), False),                 # certainly not JSON: raises, the except answers
    ])


# ---------------------------------------------------------------------
# Every way of reading a handle
# ---------------------------------------------------------------------
def list_reads(doc: str) -> str:
    data = json.loads(doc)
    out = str(len(data)) + ":"
    if data:
        out = out + data[0] + data[-1]
    out = out + "/" + "|".join(data[1:3]) + "/" + "|".join(data[-2:]) + "/" + "|".join(data[5:2])
    if "b" in data:
        out = out + "/has-b"
    for x in data:
        out = out + "<" + x + ">"
    return out + str(isinstance(data, list)) + str(isinstance(data, dict)) + str(type(data) == list)


def dict_reads(doc: str, key: str) -> str:
    data = json.loads(doc)
    out = str(len(data)) + ":" + ",".join([k for k in data]) + "/" + ",".join(data.keys()) + "/" + ",".join(data.values())
    for k, v in data.items():
        out = out + "<" + k + "=" + v + ">"
    if key in data:
        out = out + data[key]
    out = out + data.get(key, "default")
    if data:
        out = out + "!"
    return out + str(isinstance(data, dict)) + str(isinstance(data, list))


def nested_reads(doc: str, key: str) -> int:
    n = 0
    for item in json.loads(doc):
        if item is not None:
            n = n + 1000000
        if isinstance(item, dict):
            n = n + 10000
        if key in item:
            for s in item[key]:
                n = n + len(s)
    return n


def index_raises(doc: str) -> str:
    return json.loads(doc)[2]


def key_raises(doc: str, key: str) -> str:
    return json.loads(doc)[key]


def test_list_reads():
    _check(list_reads, "list[str]", [
        (('["a","b","c","d"]',), False),
        (('["a"]',), False),
        (('[]',), False),
        (('["\\u00e9","b"]',), False),
        (('["a",1,"c"]',), True),
        (('{"a":"b"}',), True),
    ])


def test_dict_reads():
    _check(dict_reads, "dict[str,str]", [
        (('{"a":"1","b":"2"}', "a"), False),
        (('{"a":"1","b":"2"}', "zz"), False),
        (('{}', "a"), False),
        (('{"a":"1","b":"2","a":"3"}', "a"), False),     # repeated key: first position, last value, counted once
        (('{"a":"1","b":2}', "a"), True),                  # .values()/.items() read every value
        (('["a"]', "a"), True),
    ])


def test_nested_reads():
    _check(nested_reads, "list[dict[str,list[str]]]", [
        (('[{"k":["ab","c"]},{"x":["zzzz"]},{"k":[]}]', "k"), False),
        (('[{"k":["ab"],"other":5}]', "k"), False),        # an unread value of another type
        (('[]', "k"), False),
        (('[{"k":["ab",1]}]', "k"), True),
        (('[{"k":"ab"}]', "k"), True),
        (('[{"k":["ab"]},null]', "k"), True),             # `item is not None` would be false there
        (('[{"k":["ab"]},[]]', "k"), True),               # isinstance(item, dict) would be false there
    ])


def test_errors_stay_errors():
    _check(index_raises, "list[str]", [
        (('["a","b","c"]',), False),
        (('["a"]',), False),                   # IndexError in CPython and in the compiled code
        (('["a","b",3]',), True),
        (('"abc"',), True),                    # CPython returns "c": not an error at all
    ])
    _check(key_raises, "dict[str,str]", [
        (('{"a":"1"}', "a"), False),
        (('{"a":"1"}', "b"), False),           # KeyError
        (('[1]', "a"), True),
    ])


# ---------------------------------------------------------------------
# String operations that are only compiled for ASCII hand other text to CPython -- and only
# those: the rest work on any text.
# ---------------------------------------------------------------------
def any_text(doc: str) -> str:
    out = ""
    for s in json.loads(doc):
        out = out + str(len(s)) + s + "|".join(s.split(" ")) + str(s < "m") + str("b" in s) + s.replace("a", "bb") \
            + str(s.startswith("a")) + str(s.endswith("b")) + str(s.count("a")) + ";"
    return out


def cased_and_indexed_text(doc: str) -> str:
    # case mapping and indexing count characters, as CPython does, for any text
    out = ""
    for s in json.loads(doc):
        out = out + s.upper() + s.lower() + ";"
        if len(s) > 0:
            out = out + s[0] + s[-1] + s[1:3] + s[-2:] + s[:-1] + str(s[0] == "a") + ";"
    return out


def ascii_only_text(doc: str) -> str:
    out = ""
    for s in json.loads(doc):
        out = out + s.strip() + "/".join(s.split()) + str(s.find("b")) + ";"
    return out


def test_any_text():
    _check(any_text, "list[str]", [
        (('["abc a","ba"]',), False),
        (('["\\u00e9a b\\ud83d\\ude00","\\u65e5\\u672c a"]',), False),
        (('[""]',), False),
    ])


def test_cased_and_indexed_text():
    _check(cased_and_indexed_text, "list[str]", [
        (('["abc b","Ba \\u001cb "]',), False),
        (('["\\u00e9a b\\ud83d\\ude00","\\u65e5\\u672c a","a\\u00df\\ufb01"]',), False),   # é, 😀, 日本, ß -> SS, ﬁ -> FI
        (('["\\u00c9","x\\u0130y"]',), False),
        (('[""]',), False),
        (('["\\u03a3","\\u039f\\u03a3 \\u03a3\\u039f","A\\u03a3.","a\\u0301\\u03a3\\u0301","\\u03a3\\u03a3\\u03a3"]',), False),   # final sigma: ς only after a cased letter, before none
    ])


def test_ascii_only_text():
    _check(ascii_only_text, "list[str]", [
        (('["abc b","Ba \\u001cb "]',), False),            # U+001C is whitespace to Python
        (('["ab\\u00e9"]',), True),
        (('["\\u00a0ab"]',), True),                        # non-breaking space is whitespace to Python too
        (('["a"]',), False),
    ])


# ---------------------------------------------------------------------
# None. HiPy has no Optional type: a None that is returned as it is stays on the compiled path
# (the null flag), a None that is only tested for truth too, any other one is a row for CPython.
# ---------------------------------------------------------------------
def none_returned(doc: str, key: str) -> str:
    def lookup(d, k):
        return d.get(k)
    try:
        return lookup(json.loads(doc), key)
    except:
        return "error"


def none_tested(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        v = d.get(key)
        if v is None:
            return "missing"
        return v
    except:
        return "error"


def none_dropped(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        v = d.get(key)
        return "n" + str(len(d))
    except:
        return "error"


def none_or_default(doc: str, key: str) -> str:
    try:
        d = json.loads(doc)
        if not d.get("flag"):
            return d.get(key) or "dflt"
        return "flagged"
    except:
        return "error"


def test_none_returned_as_is():
    _check(none_returned, "dict[str,str]", [
        (('{"k":"v"}', "k"), False),
        (('{"k":"v"}', "x"), False),        # -> None, compiled
        (('{}', "x"), False),
        (('{"k":""}', "k"), False),         # a real empty string is not None
    ])


def test_none_used():
    _check(none_tested, "dict[str,str]", [
        (('{"k":"v"}', "k"), False),
        (('{"k":""}', "k"), False),
        (('{"k":"v"}', "x"), True),         # `v is None` needs the real None
        (('{}', "k"), True),
    ])
    _check(none_dropped, "dict[str,str]", [
        (('{"k":"v"}', "k"), False),
        (('{"k":"v"}', "x"), True),         # (was: NULL, because the dropped None left its flag behind)
    ])


def test_none_only_tested_for_truth():
    _check(none_or_default, "dict[str,str]", [
        (('{"k":"v"}', "k"), False),
        (('{"k":"v"}', "x"), False),        # missing -> the default, compiled
        (('{"k":""}', "k"), False),         # empty -> the default as well
        (('{"k":"v","flag":"1"}', "k"), False),
        (('{"k":"v","flag":""}', "k"), False),
    ])


# ---------------------------------------------------------------------
# and / or evaluate what Python evaluates and give the operand that decided; ints do not
# overflow; a dict is iterated in insertion order.
# ---------------------------------------------------------------------
def and_or(doc: str) -> str:
    try:
        data = json.loads(doc)
        first = len(data) > 0 and data[0]
        n = 0
        if len(data) > 1 and data[1] == "b":
            n = 1
        if len(data) == 0 or data[0] == "a":
            n = n + 10
        return (first or "none") + str(n) + (len(data) > 2 and data[2] or "-")
    except:
        return "error"


def big_product(doc: str) -> int:
    try:
        n = 1
        for s in json.loads(doc):
            n = n * (len(s) + 1000003)
        return n % 1000000007
    except:
        return -1


def word_counts(doc: str) -> str:
    try:
        counts = {}
        for s in json.loads(doc):
            counts[s] = counts.get(s, 0) + 1
        out = ""
        for k in counts:
            out = out + k + ":" + str(counts[k]) + ","
        return out
    except:
        return "error"


def test_and_or():
    # (`len(data) > 0 and data[0]` has operands of two types: a bool or a str)
    with pytest.raises(NotImplementedError):
        hipy.compiler.compile(compile_typed(and_or, "list[str]"), [_str_type()], fallback=False, debug=False)


def and_or_one_type(doc: str) -> str:
    try:
        data = json.loads(doc)
        n = 0
        if len(data) > 1 and data[1] == "b":
            n = 1
        if len(data) == 0 or data[0] == "a":
            n = n + 10
        first = "?"
        if data:
            first = data[0] or "empty"
        return first + str(n) + (first and "+") + ("" or first)
    except:
        return "error"


def test_and_or_one_type():
    _check(and_or_one_type, "list[str]", [
        (('[]',), False),                   # nothing is indexed
        (('["a"]',), False),
        (('["x","b"]',), False),
        (('["","b","c"]',), False),
        (('["a",5]',), True),               # data[1] is read (and is not a str)
        (('["x"]',), False),
    ])


def test_int_overflow_is_a_fallback():
    _check(big_product, "list[str]", [
        (('["a","bb"]',), False),
        (('["a","bb","ccc"]',), False),
        (('["a","bb","ccc","d"]',), True),  # beyond 64 bits: CPython's arbitrary-precision int
        (('[]',), False),
    ])


def test_dict_iteration_order_is_a_fallback():
    _check(word_counts, "list[str]", [
        (('[]',), False),
        (('["a","a","a"]',), False),        # one key: nothing to order
        (('["b","a","b"]',), True),         # insertion order: CPython's
    ])


# ---------------------------------------------------------------------
# What the compiler refuses instead of guessing
# ---------------------------------------------------------------------
def _str_type():
    return hipy.lib.builtins.str.__hipy_create_type__()


def test_handles_are_not_boxed():
    typed = compile_typed(jsonparse, "list[dict[str,str]]")
    module = hipy.compiler.compile(typed, [_str_type(), _str_type()], fallback=False, debug=False)
    assert module.udf_fallback == "jsonparse"
    cpp = cppbackend.generate_duckdb_bench(typed.pyfunc.__name__, module)
    udf_code = cpp.split("namespace hipy_udf")[1].split("static void")[0]
    assert "builtin::json_loads_handle" in udf_code
    for boxed in ("ref_ptr", "make_ref", "stack_ptr", "std::vector", "string_keyed_map"):
        assert boxed not in udf_code, boxed
    assert "hipy_take_fallback(fallback_flag)" in cpp and "_hipy_make_fallback" in cpp


def loads_in_loop(docs: str) -> int:
    n = 0
    for part in docs.split(";"):
        n = n + len(json.loads(part))
    return n


def mutates(doc: str) -> int:
    data = json.loads(doc)
    data.append("x")
    return len(data)


def returns_handle(doc: str):
    return json.loads(doc)


def test_unsupported_uses_do_not_compile():
    # a handle would not survive the next iteration's parse
    typed = compile_typed(loads_in_loop, "list[str]")
    module = hipy.compiler.compile(typed, [_str_type()], fallback=False, debug=False)
    with pytest.raises(NotImplementedError, match="inside a loop"):
        cppbackend.generate_duckdb_bench(typed.pyfunc.__name__, module)
    # handles are read-only
    with pytest.raises((NotImplementedError, AttributeError)):
        hipy.compiler.compile(compile_typed(mutates, "list[str]"), [_str_type()], fallback=False, debug=False)
    # ... and cannot leave the UDF
    typed = compile_typed(returns_handle, "list[str]")
    module = hipy.compiler.compile(typed, [_str_type()], fallback=False, debug=False)
    with pytest.raises(NotImplementedError):
        cppbackend.generate_duckdb_bench(typed.pyfunc.__name__, module)
    with pytest.raises(ValueError):
        compile_typed(no_json_udf, "list[str]")
    # no compile-time text for a handle (repr / str of a runtime value)
    with pytest.raises((NotImplementedError, TypeError)):
        hipy.compiler.compile(compile_typed(reprs_handle, "list[dict[str,str]]"), [_str_type()], fallback=False,
                              debug=False)


def reprs_handle(doc: str) -> str:
    for item in json.loads(doc):
        return repr(item)
    return ""


def no_json_udf(x: str) -> str:
    return x


# --- certainly-invalid JSON inside a try body: the except body runs, no C++ exception -----------
def loads_or_bad(doc: str) -> str:
    try:
        return str(len(json.loads(doc)))
    except:
        return "bad"


INVALID_DOCS = ["abc", "", "   ", "﻿[]", "12x", "truex", "}", "[1]", '["a","b"]']


_loads_or_bad_typed = compile_typed(loads_or_bad, "list[str]")


@hipy.compiled_function
def fn_entry():
    print(_loads_or_bad_typed(not_constant("abc")))


def test_invalid_json_takes_except_without_throwing():
    _check(loads_or_bad, "list[str]", [((d,), False) for d in INVALID_DOCS])
    # the generated try body uses the non-throwing load and flags the failure instead
    module = hipy.compiler.compile(fn_entry, fallback=False, debug=False)
    params = cppbackend.CPPBackend(fn_entry.get_name(), module).run()
    code = cppbackend.env.get_template('standalone.cpp').render(**params)
    assert "builtin::json_loads_handle_try(" in code
    assert "builtin::json_loads_handle(" not in code
    assert "hipy_fail_try()" in code


# --- several candidate types (compile_typed_multi): each row is answered by the first that fits --
def test_jsonparse_two_types():
    from hipy.speculative import compile_typed_multi
    from hipy.test_utils import observe_typed_fn, expected_typed
    cases = [
        ('{"value":"A","other":"x"}', "value"),     # the first type
        ('{"other":"x"}', "value"),                 # first type, missing key -> None
        ('[{"value":"B"}]', "value"),               # the second type
        ('[{"other":"B"}]', "value"),               # second type, missing key -> None
        ('[]', "value"),                            # second type, no element -> None
        ('not json', "value"),                      # certainly invalid -> except -> None
        ('"a string"', "value"),                    # neither type: CPython
        ('[["nested"]]', "value"),                  # neither type: CPython
        ('{"value":["x"]}', "value"),               # dict, value not a str: CPython
    ]
    fn = compile_typed_multi(jsonparse, ["dict[str,str]", "list[dict[str,str]]"])
    got = observe_typed_fn(fn, cases)
    want = expected_typed(jsonparse, cases, [False] * 6 + [True] * 3)
    assert got == want, "\n".join(f"{c!r}: got {g!r}, want {w!r}" for c, g, w in zip(cases, got, want) if g != w)
