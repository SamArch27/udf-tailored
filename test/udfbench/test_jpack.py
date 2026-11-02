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


def jpack(input: str):
    if input:
        try:
            string_split = input.split()
            return json.dumps([word for word in string_split])
        except:
            return ''
    else:
        return None


def test_jpack_with_except():
    # no json.loads: json.dumps's argument type is the annotation (compile_dumps_typed)
    check_typed(jpack, {"dumps": "list[str]"}, [
        (('a  b   c',), COMPILED),
        (('',), COMPILED),
        (('é "q" \\ x',), COMPILED),
    ])


def test_untyped_json_does_not_compile():
    import pytest
    import hipy.compiler
    from hipy.function import HLCFunction
    with pytest.raises(NotImplementedError):
        hipy.compiler.compile(HLCFunction(jpack), [hipy.lib.builtins.str.__hipy_create_type__()],
                              fallback=False, debug=False)
