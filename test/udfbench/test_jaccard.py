import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json
@hipy.compiled_function
def jaccard(arg1:str,arg2:str):

    if arg1 is not None and arg2 is not None:
        try:
            r = json.loads(arg1)
            s = json.loads(arg2)
            rset = set(r)
            sset = set(s)
            return float(len(rset & sset)) / float(len(rset | sset))
        except:
            return None
    else:
        return None


@hipy.compiled_function
def fn_with_except():
    print(jaccard('["a","b","c"]', '["b","c","d"]'))
    print(jaccard('not valid json', '["x"]'))
    print(jaccard(not_constant('["a","b","c"]'), not_constant('["b","c","d"]')))
    print(jaccard(not_constant('not valid json'), not_constant('["x"]')))


def test_jaccard_with_except():
    # The try/except's None branch merges dynamically with the
    # float-returning branch, so HiPy substitutes float's default value
    # (0.0) for it rather than widening to an opaque object -- each
    # invalid-JSON case prints 0.0, not "None".
    hipy.interpreter.check_prints(fn_with_except, """
0.5
0.0
0.5
0.0
""", debug=False)


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def jaccard_no_except(arg1:str,arg2:str):

    if arg1 is not None and arg2 is not None:
        r = json.loads(arg1)
        s = json.loads(arg2)
        rset = set(r)
        sset = set(s)
        return float(len(rset & sset)) / float(len(rset | sset))
    else:
        return None


compiled_jaccard_no_except = hipy.compiled_function(jaccard_no_except)


@hipy.compiled_function
def fn_without_except():
    print(compiled_jaccard_no_except(not_constant('not valid json'), not_constant('["x"]')))


def test_jaccard_without_except():
    # fn_without_except's own fallback identity is left at its default
    # (HiPy replays fn_without_except's own uncompiled body on an
    # unrecovered error) -- it calls this same no-except function, so if
    # that raises in plain Python, the compiled+fallback path must fail
    # the same way. check_raises_like_python derives the expected
    # exception by actually calling the no-except function directly here,
    # rather than guessing/hardcoding one.
    hipy.interpreter.check_raises_like_python(
        fn_without_except,
        lambda: jaccard_no_except('not valid json', '["x"]'))
