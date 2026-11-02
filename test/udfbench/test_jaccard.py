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


def jaccard_scalar_variant(arg1: str, arg2: str) -> float:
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


def jaccard_scalar_variant_no_except(arg1: str, arg2: str):
    if arg1 is not None and arg2 is not None:
        r = json.loads(arg1)
        s = json.loads(arg2)
        rset = set([tuple(x) if type(x) == list else x for x in r])
        sset = set([tuple(x) if type(x) == list else x for x in s])
        return float(len(rset & sset)) / (len(rset | sset))
    else:
        return None


def test_jaccard_scalar_variant_with_except():
    check_typed(jaccard_scalar_variant, "list[str]", [
        (('["a","b","c"]', '["b","c","d"]'), COMPILED),
        (('not valid json', '["x"]'), COMPILED),
        (('[]', '[]'), COMPILED),             # 0/0: ZeroDivisionError, the except answers
        (('["a","a"]', '["a"]'), COMPILED),
    ])


def test_jaccard_scalar_variant_without_except():
    check_typed(jaccard_scalar_variant_no_except, "list[str]", [
        (('not valid json', '["x"]'), COMPILED),
        (('["a"]', '["a","b"]'), COMPILED),
    ])
