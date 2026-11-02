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


def jsortvalues(jval: str):
    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    try:
        return json.dumps([sortname(name) for name in json.loads(jval)])
    except:
        return "[]"


def jsortvalues_no_except(jval: str):
    def sortname(name):
        return " ".join(sorted(name.split(' ')))
    return json.dumps([sortname(name) for name in json.loads(jval)])


def test_jsortvalues_with_except():
    check_typed(jsortvalues, "list[str]", [
        (('["b a"]',), COMPILED),
        (('["c b a", "z  y"]',), COMPILED),
        (('not valid json',), COMPILED),
        (('[]',), COMPILED),
        (('[["b a"]]',), CPYTHON),
    ])


def test_jsortvalues_without_except():
    check_typed(jsortvalues_no_except, "list[str]", [
        (('not valid json',), COMPILED),
        (('["b a"]',), COMPILED),
    ])
