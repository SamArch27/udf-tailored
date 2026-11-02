# ---------------------------------------------------------------------
# Speculative type specialization (hipy.speculative.compile_typed) applied to every UDFBench
# UDF that calls generic, dynamically-typed json.loads(...).
#
# Each UDF below is written exactly once, with plain `json.loads(...)` calls and no internal
# try/except (this codebase's "_no_except" convention, see e.g. test_jaccard.py), so nothing
# in the UDF itself hides a document of another shape.
#
# compile_typed compiles the UDF as if every json.loads returned the given type. json.loads
# returns a handle into the parsed document; each read checks only the value it touches, and a
# value of another type requests the CPython fallback -- the DuckDB wrapper then runs the
# original function for that row. So every case below says which of the two answers it: the
# compiled code (whose answer must be exactly CPython's, see hipy.test_utils.check_typed) or
# CPython. Parts of a document the UDF never reads are never checked: jsonparse reads only the
# first element of the list and stops there, whatever follows it.
#
# The exhaustive comparison is test/differential, which fuzzes these UDFs through DuckDB.
# ---------------------------------------------------------------------
import json

import hipy
import hipy.lib.json
from hipy.test_utils import check_typed

CPYTHON = True      # this case is handed to CPython (the fallback is requested)
COMPILED = False    # the compiled code answers this case, exactly as CPython would


# --- jaccard: two json.loads call sites in one function, both typed list[str] ---------------

def jaccard_generic_no_except(arg1: str, arg2: str) -> float:
    r = json.loads(arg1)
    s = json.loads(arg2)
    rset = set([tuple(x) if type(x) == list else x for x in r])
    sset = set([tuple(x) if type(x) == list else x for x in s])
    return float(len(rset & sset)) / (len(rset | sset))


def test_speculative_jaccard():
    check_typed(jaccard_generic_no_except, "list[str]", [
        (('["a","b","c"]', '["b","c","d"]'), COMPILED),      # 0.5
        (('["a","a"]', '["a"]'), COMPILED),                  # 1.0
        (('[1,2,3]', '[3,4,5]'), CPYTHON),                   # ints, not strs: 0.2 from CPython
        (('[["a","b"],"c"]', '[["a","b"],"d"]'), CPYTHON),   # nested lists (tuple(x)): 1/3 from CPython
        (('["a","b","c"]', '[["a","b"],"c"]'), CPYTHON),     # only the second document differs: 0.25
        (('not valid json', '["x"]'), COMPILED),             # certainly not JSON: raises, as CPython does
        (('[]', '[]'), COMPILED),                            # ZeroDivisionError, compiled too
    ])


# --- jsoncount: len() reads the list, not its elements -------------------------------------

def jsoncount_generic_no_except(jval: str):
    if jval[0] == '[':
        tot_json = json.loads(jval)
        return int(len(tot_json))
    else:
        return 1


def test_speculative_jsoncount():
    check_typed(jsoncount_generic_no_except, "list[str]", [
        (('["a","b","c"]',), COMPILED),      # 3
        (('[1,2,3,4]',), COMPILED),          # 4: the elements are never read, so their type does not matter
        (('hello',), COMPILED),              # 1, without json.loads
        (('[1,',), COMPILED),                # malformed: raises, compiled too (certainly not JSON)
        (('',), COMPILED),                   # IndexError, compiled too
    ])


# --- jsort: json.dumps(sorted(json.loads(jval))) --------------------------------------------

def jsort_generic_no_except(jval: str) -> str:
    return json.dumps(sorted(json.loads(jval)))


def test_speculative_jsort():
    check_typed(jsort_generic_no_except, "list[str]", [
        (('["b","a","c"]',), COMPILED),      # ["a", "b", "c"]
        (('["é","a"]',), COMPILED),          # non-ASCII, escaped the way json.dumps does
        (('[3,1,2]',), CPYTHON),             # [1, 2, 3] from CPython
        (('{"b":"x","a":"y"}',), CPYTHON),   # a dict: sorted() of its keys, from CPython
    ])


# --- jsortvalues -----------------------------------------------------------------------------

@hipy.compiled_function
def sortname(name):
    return " ".join(sorted(name.split(' ')))


def jsortvalues_generic_no_except(jval: str) -> str:
    return json.dumps([sortname(name) for name in json.loads(jval)])


def test_speculative_jsortvalues():
    check_typed(jsortvalues_generic_no_except, "list[str]", [
        (('["charlie bravo alpha","x y"]',), COMPILED),   # ["alpha bravo charlie", "x y"]
        (('[]',), COMPILED),
        (('[{"a":"b"}]',), CPYTHON),                      # CPython raises (dict has no .split)
    ])


# --- removeshortterms ------------------------------------------------------------------------

@hipy.compiled_function
def removeshortwords(name):
    return " ".join([word for word in name.split(' ') if len(word) > 2])


def removeshortterms_generic_no_except(jval: str) -> str:
    return json.dumps([removeshortwords(name) for name in json.loads(jval)])


def test_speculative_removeshortterms():
    check_typed(removeshortterms_generic_no_except, "list[str]", [
        (('["a bb ccc","d ee fff gggg"]',), COMPILED),    # ["ccc", "fff gggg"]
        (('["a bb ccc", 3]',), CPYTHON),
    ])


# --- jsonparse (UDFBench q14): only the first element of the list is ever read ---------------

def jsonparse_generic_no_except(json_content: str, key1: str) -> str:
    data = json.loads(json_content)
    if isinstance(data, list):
        for item in data:
            return item.get(key1)
    elif isinstance(data, dict):
        return data.get(key1)
    else:
        return None


def test_speculative_jsonparse():
    check_typed(jsonparse_generic_no_except, "list[dict[str,str]]", [
        (('[{"a":"b"}]', 'a'), COMPILED),                   # b
        (('[{"a":"b"},{"a":5},7,"x",null]', 'a'), COMPILED),  # b: the loop stops after the first element
        (('[{"x":"y"}]', 'a'), COMPILED),                   # None (a missing key)
        (('[]', 'a'), COMPILED),                            # None (no elements)
        (('[{"a":5}]', 'a'), CPYTHON),                      # the value read is not a str
        (('[7,{"a":"b"}]', 'a'), CPYTHON),                  # the element read is not a dict
        (('{"a":"b"}', 'a'), CPYTHON),                      # a dict, not a list: b from CPython
        (('42', 'a'), CPYTHON),                             # None from CPython
        (('not json', 'a'), COMPILED),                      # certainly not JSON: raises, as CPython does
    ])


# --- a loop that returns its first element: later elements are never converted --------------

def first_element(doc: str) -> str:
    for s in json.loads(doc):
        return s
    return "empty"


def test_speculative_loop_stops_at_return():
    check_typed(first_element, "list[str]", [
        (('["a","b"]',), COMPILED),
        (('["a",5,[1],{"k":null}]',), COMPILED),   # 5, [1], ... would not be strs, but are never read
        (('[]',), COMPILED),
        (('[5,"a"]',), CPYTHON),
    ])
