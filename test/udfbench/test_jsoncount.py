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


def jsoncount(jval: str):
    try:
        if jval[0] == '[':
            tot_json = json.loads(jval)
            return int(len(tot_json))
        else:
            return 1
    except:
        return None


def jsoncount_no_except(jval: str):
    if jval[0] == '[':
        tot_json = json.loads(jval)
        return int(len(tot_json))
    else:
        return 1


def test_jsoncount_with_except():
    check_typed(jsoncount, "list[str]", [
        (('["a","b","c"]',), COMPILED),
        (('',), COMPILED),                   # jval[0] raises: the except answers (None)
        (('abc',), COMPILED),
        (('[not json',), COMPILED),
        (('[]',), COMPILED),
    ])


def test_jsoncount_without_except():
    check_typed(jsoncount_no_except, "list[str]", [
        (('',), COMPILED),                   # raises, as in CPython
        (('["a"]',), COMPILED),
    ])
