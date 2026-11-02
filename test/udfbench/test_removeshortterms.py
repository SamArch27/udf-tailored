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


def removeshortterms(jval: str):
    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    try:
        return json.dumps([removeshortwords(name) for name in json.loads(jval)])
    except:
        return "[]"


def removeshortterms_no_except(jval: str):
    def removeshortwords(name):
        return " ".join([word for word in name.split(' ') if len(word) > 2])
    return json.dumps([removeshortwords(name) for name in json.loads(jval)])


def test_removeshortterms_with_except():
    check_typed(removeshortterms, "list[str]", [
        (('["ab cd ef"]',), COMPILED),
        (('["abc de fgh", "x"]',), COMPILED),
        (('not valid json',), COMPILED),
        (('{"a": "b"}',), CPYTHON),
    ])


def test_removeshortterms_without_except():
    check_typed(removeshortterms_no_except, "list[str]", [
        (('not valid json',), COMPILED),
        (('["abc d"]',), COMPILED),
    ])
