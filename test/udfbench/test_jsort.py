# json.loads / json.dumps compile only with a type annotation (hipy/lib/json.py): the UDF is
# compiled with hipy.speculative.compile_typed (the predicted json.loads type; its json.dumps
# calls follow) and every case is checked against CPython -- or, where the document does not have
# that type, the CPython fallback must be requested (hipy.test_utils.check_typed).
import json

import hipy
import hipy.lib.json  # noqa: F401
from hipy.test_utils import check_typed

CPYTHON = True      # this case is handed to CPython (the fallback is requested)
COMPILED = False    # the compiled code answers this case, exactly as CPython would


def jsort(jval: str):
    try:
        return json.dumps(sorted(json.loads(jval)))
    except:
        return "[]"


def jsort_no_except(jval: str):
    return json.dumps(sorted(json.loads(jval)))


def test_jsort_with_except():
    check_typed(jsort, "list[str]", [
        (('["b","a","c"]',), COMPILED),
        (('not valid json',), COMPILED),     # certainly not JSON: the except answers
        (('[]',), COMPILED),
        (('["é","a"]',), COMPILED),          # escaped as Python does
        (('{"a":"b"}',), CPYTHON),           # not this UDF's type
        (('[1,"a"]',), CPYTHON),
    ])


def test_jsort_without_except():
    # no try/except: CPython raises, so must the compiled code
    check_typed(jsort_no_except, "list[str]", [
        (('not valid json',), COMPILED),
        (('["b","a"]',), COMPILED),
    ])
