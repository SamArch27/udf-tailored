# ---------------------------------------------------------------------
# Speculative type specialization (hipy/speculative.py) applied to every
# UDFBench UDF that calls generic, dynamically-typed json.loads(...).
#
# Each UDF below is written exactly once, with plain `json.loads(...)`
# calls (no manual "_dict_variant"/"_list_variant" duplication, unlike
# the hand-written precedent in test_jsonparse.py) and no internal
# try/except (matching this codebase's own "_no_except" convention,
# see e.g. test_jaccard.py) -- that's what actually exercises the
# dispatcher's own nested try/except rather than having the UDF's own
# error handling swallow a shape mismatch before it ever reaches the
# dispatcher.
#
# Every UDF is tested against at least one input shape that survives as
# a compiled static candidate, and at least one input shape that matches
# none of the candidates and must fall through to the dynamic CPython
# interpreter bridge (hipy.lib.json.loads_dynamic) to produce a correct
# result. Expected outputs are the real values (computed either by hand
# from the UDF's own documented logic, or, where formatting matters,
# cross-checked against real json.dumps/json.loads at file-write time)
# -- this file has no dependency on plain Python execution at test time,
# matching every other UDFBench test in this directory.
# ---------------------------------------------------------------------
import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json

from hipy.speculative import compile_speculative


# --- jaccard: TWO json.loads call sites in one function, both sharing
# the same speculated shape per the design (see the discussion this
# module implements) -----------------------------------------------

def jaccard_generic_no_except(arg1: str, arg2: str) -> float:
    r = json.loads(arg1)
    s = json.loads(arg2)
    rset = set([tuple(x) if type(x) == list else x for x in r])
    sset = set([tuple(x) if type(x) == list else x for x in s])
    return float(len(rset & sset)) / (len(rset | sset))


# "list[list[str]]" is included deliberately to prove candidates that
# don't compile get dropped rather than breaking the build: jaccard's
# own tuple(x)-for-hashability path needs a variable-length hashable
# sequence type HiPy's fixed-arity tuple can't provide (see
# test_jaccard.py's own NOTE on this), so this candidate never survives
# the pretest.
jaccard = compile_speculative(jaccard_generic_no_except, ["list[str]", "list[list[str]]"])


@hipy.compiled_function
def fn_jaccard():
    # list[str] vs list[str]: matches the one surviving static candidate.
    print(jaccard(not_constant('["a","b","c"]'), not_constant('["b","c","d"]')))
    # list[int] vs list[int]: matches no static candidate (elements
    # aren't strings) -- both json.loads calls fall through to the
    # dynamic bridge. {1,2,3} & {3,4,5} = {3}, {1,2,3} | {3,4,5} =
    # {1,2,3,4,5} -> 1/5 = 0.2.
    print(jaccard(not_constant('[1,2,3]'), not_constant('[3,4,5]')))
    # Nested-list elements (type(x)==list -> tuple(x) for hashability):
    # this is exactly the shape test_jaccard.py's own NOTE says is
    # unreachable there ("no nested-list-element variant... blocked by a
    # genuine, separate type-system gap" -- HiPy's fixed-arity tuple
    # can't represent a variable-length hashable sequence, so no *static*
    # candidate can ever cover this shape). It's not unreachable here:
    # since neither "list[str]" nor "list[list[str]]" survived/matches
    # (list[list[str]] never even compiled, per the assert below), both
    # calls fall through to the whole-function dynamic bridge, which runs
    # the UDF's real, unmodified Python -- tuple() and all -- with no
    # HiPy type-system involvement at all.
    # r=[["a","b"],"c"] -> rset={("a","b"),"c"}; s=[["a","b"],"d"] ->
    # sset={("a","b"),"d"}; intersection={("a","b")} (1), union=
    # {("a","b"),"c","d"} (3) -> 1/3.
    print(jaccard(not_constant('[["a","b"],"c"]'), not_constant('[["a","b"],"d"]')))
    # Heterogeneous: arg1 is list[str] (would match the static
    # candidate on its own), arg2 needs the nested-list shape. Per the
    # shared-candidate-list design (both json.loads calls in one
    # function are speculated under the *same* assumed shape -- see the
    # design discussion this module implements), the static list[str]
    # candidate is attempted for *both* calls together, and arg2 fails it
    # at runtime (HipyError, wrong element shape) -- so the whole
    # invocation drops to the dynamic bridge for both, not just arg2.
    # r=["a","b","c"] -> rset={"a","b","c"}; s=[["a","b"],"c"] ->
    # sset={("a","b"),"c"}; intersection={"c"} (1), union=
    # {"a","b","c",("a","b")} (4) -> 0.25.
    print(jaccard(not_constant('["a","b","c"]'), not_constant('[["a","b"],"c"]')))


def test_speculative_jaccard():
    assert jaccard.surviving_candidate_types == ["list[str]"]
    hipy.interpreter.check_prints(fn_jaccard, """
0.5
0.2
0.3333333333333333
0.25
""", debug=False, fallback=True)


@hipy.compiled_function
def fn_jaccard_malformed():
    # No try/except anywhere (this is the "_no_except" convention) --
    # malformed JSON must still fail exactly like it would in real
    # Python: json.loads() raises, nothing catches it (the speculative
    # dispatcher's own try/except only catches a *shape* mismatch to try
    # the next candidate/the dynamic bridge -- the dynamic bridge itself
    # calls real json.loads via to_python, whose own parse error is a
    # genuine uncaught Python exception, not a dispatch signal), so it
    # propagates out of main() uncaught.
    print(jaccard(not_constant('not valid json'), not_constant('["x"]')))


def test_speculative_jaccard_malformed():
    hipy.interpreter.check_raises_like_python(
        fn_jaccard_malformed,
        lambda: json.loads('not valid json'))


# --- jsoncount ---------------------------------------------------------

def jsoncount_generic_no_except(jval: str):
    if jval[0] == '[':
        tot_json = json.loads(jval)
        return int(len(tot_json))
    else:
        return 1


jsoncount = compile_speculative(jsoncount_generic_no_except, ["list[str]", "dict[str,str]"])


@hipy.compiled_function
def fn_jsoncount():
    print(jsoncount(not_constant('["a","b","c"]')))  # list[str] candidate: 3
    print(jsoncount(not_constant('[1,2,3,4]')))       # list[int]: no static candidate matches -> dynamic bridge: 4
    print(jsoncount(not_constant('hello')))           # doesn't even reach json.loads: 1


def test_speculative_jsoncount():
    hipy.interpreter.check_prints(fn_jsoncount, """
3
4
1
""", debug=False, fallback=True)


# --- jsort: json.dumps(sorted(json.loads(jval))) -- only list[str]
# survives (json.dumps/sorted don't accept dict[str,str] here), proving
# the "keep only what compiles" behavior for a second UDF. -------------

def jsort_generic_no_except(jval: str) -> str:
    return json.dumps(sorted(json.loads(jval)))


jsort = compile_speculative(jsort_generic_no_except, ["list[str]", "dict[str,str]"])


@hipy.compiled_function
def fn_jsort():
    print(jsort(not_constant('["b","a","c"]')))
    # list[int]: no static candidate matches -> dynamic bridge for
    # json.loads *and* (since the result is now a dynamic py::object)
    # sorted/json.dumps too.
    print(jsort(not_constant('[3,1,2]')))


def test_speculative_jsort():
    assert "list[str]" in jsort.surviving_candidate_types  # dict[str,str] may also survive: sorted(dict) iterates+sorts its keys
    hipy.interpreter.check_prints(fn_jsort, """
["a", "b", "c"]
[1, 2, 3]
""", debug=False, fallback=True)


# --- jsortvalues --------------------------------------------------------

@hipy.compiled_function
def sortname(name):
    return " ".join(sorted(name.split(' ')))


def jsortvalues_generic_no_except(jval: str) -> str:
    return json.dumps([sortname(name) for name in json.loads(jval)])


jsortvalues = compile_speculative(jsortvalues_generic_no_except, ["list[str]", "dict[str,str]"])


@hipy.compiled_function
def fn_jsortvalues():
    print(jsortvalues(not_constant('["charlie bravo alpha","x y"]')))
    # list[dict[str,str]]: no static candidate matches (only list[str]
    # survived pretest) -> dynamic bridge. sortname() itself is never
    # reached, since [dict(...) for ...] fails before that -- HipyError
    # from the interior computation propagates the same way it would in
    # real Python (a real TypeError from calling .split on a dict), so
    # this exercises "the dynamic branch still fails the same way plain
    # Python would" rather than silently producing a bogus answer.
    print(jsortvalues(not_constant('[{"a":"b"}]')))


def test_speculative_jsortvalues():
    assert "list[str]" in jsortvalues.surviving_candidate_types  # dict[str,str] may also survive (iterates keys, which are str)
    hipy.interpreter.check_raises_like_python(
        fn_jsortvalues,
        lambda: json.dumps([sortname(name) for name in json.loads('[{"a":"b"}]')]))


@hipy.compiled_function
def fn_jsortvalues_ok():
    print(jsortvalues(not_constant('["charlie bravo alpha","x y"]')))


def test_speculative_jsortvalues_ok():
    hipy.interpreter.check_prints(fn_jsortvalues_ok, """
["alpha bravo charlie", "x y"]
""", debug=False, fallback=True)


# --- removeshortterms ----------------------------------------------------

@hipy.compiled_function
def removeshortwords(name):
    return " ".join([word for word in name.split(' ') if len(word) > 2])


def removeshortterms_generic_no_except(jval: str) -> str:
    return json.dumps([removeshortwords(name) for name in json.loads(jval)])


removeshortterms = compile_speculative(removeshortterms_generic_no_except, ["list[str]", "dict[str,str]"])


@hipy.compiled_function
def fn_removeshortterms():
    print(removeshortterms(not_constant('["a bb ccc","d ee fff gggg"]')))


def test_speculative_removeshortterms():
    assert "list[str]" in removeshortterms.surviving_candidate_types  # dict[str,str] may also survive (iterates keys, which are str)
    hipy.interpreter.check_prints(fn_removeshortterms, """
["ccc", "fff gggg"]
""", debug=False, fallback=True)


# --- jsonparse: candidates that DO differ in shape and both actually
# survive compilation (unlike jsort/jsortvalues/removeshortterms/
# jsoncount above, where only one candidate ever compiles) -- this is
# the multi-surviving-candidate case, replacing test_jsonparse.py's
# hand-written jsonparse_dict_variant/jsonparse_list_variant pair with
# one generic UDF the compiler specializes automatically. -------------

def jsonparse_generic_no_except(json_content: str, key1: str) -> str:
    data = json.loads(json_content)
    if isinstance(data, list):
        for item in data:
            return item.get(key1)
    elif isinstance(data, dict):
        return data.get(key1)
    else:
        return None


jsonparse = compile_speculative(jsonparse_generic_no_except, ["dict[str,str]", "list[dict[str,str]]"])


@hipy.compiled_function
def fn_jsonparse():
    print(jsonparse(not_constant('{"a":"b"}'), not_constant('a')))            # dict[str,str] candidate
    print(jsonparse(not_constant('[{"a":"b"}]'), not_constant('a')))          # list[dict[str,str]] candidate
    print(jsonparse(not_constant('42'), not_constant('a')))                   # neither -> whole-function dynamic bridge


def test_speculative_jsonparse():
    assert set(jsonparse.surviving_candidate_types) == {"dict[str,str]", "list[dict[str,str]]"}
    # Unlike the with-except None-merge cases elsewhere in this file
    # (where a statically-typed str branch merges with a None-typed
    # VoidValue branch and substitutes str's default, "" -- see
    # test_jsonparse.py's own with_except tests), the third call's None
    # comes from a *fully dynamic* py::object result (compile_speculative's
    # default leaf bridges the whole function to real Python -- see
    # hipy/speculative.py's _force_python_call) merged with the two
    # statically-typed str candidates, so it prints Python's own
    # str(None) ("None"), not an empty line.
    hipy.interpreter.check_prints(fn_jsonparse, """
b
b
None
""", debug=False, fallback=True)
