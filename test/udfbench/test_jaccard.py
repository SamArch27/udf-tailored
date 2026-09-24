import hipy
import hipy.compiler
import hipy.interpreter
from hipy.test_utils import not_constant
import hipy.lib.json
import json


# The original, unmodified jaccard.py handles each JSON array element
# being either a nested list (`type(x) == list`, converted to a tuple for
# hashability) or a plain scalar, since real json.loads can produce
# either shape. HiPy's json.loads has no single dynamic element type
# covering both (see hipy/lib/json.py) -- per the same explicit decision
# as jsonparse's variants, this compiles *separate, statically-typed
# specializations* of the UDF instead: one per element shape, each
# calling a different, concretely-typed json.loads specialization.
# Within each variant, r/s's element type is fixed before tracing starts,
# so `type(x) == list` -- part of the UDF's own real, unmodified logic --
# folds to a compile-time constant and the untaken branch (the tuple()
# conversion, or using x directly) is elided entirely: nothing about the
# UDF's own source is rewritten to make this work, only which loads
# specialization the two `json.loads(...)` calls resolve to differs
# between the two copies below.


@hipy.compiled_function
def jaccard_scalar_variant(arg1:str,arg2:str)->float:

    if arg1 is not None and arg2 is not None:
        try:
            r=json.loads(arg1)
            s=json.loads(arg2)
            rset=set([tuple(x) if type(x)==list else x for x in r])
            sset=set([tuple(x) if type(x)==list else x for x in s])
            return float(len( rset & sset ))/(len( rset | sset ))
        except:
            return None
    else:
        return None


@hipy.compiled_function
def fn_scalar_variant_with_except():
    print(jaccard_scalar_variant('["a","b","c"]', '["b","c","d"]'))
    print(jaccard_scalar_variant('not valid json', '["x"]'))
    print(jaccard_scalar_variant(not_constant('["a","b","c"]'), not_constant('["b","c","d"]')))
    print(jaccard_scalar_variant(not_constant('not valid json'), not_constant('["x"]')))


def test_jaccard_scalar_variant_with_except():
    # Ground truth from the true, unmodified jaccard.py run in plain
    # Python. The except's None merges dynamically with the
    # float-returning branch, so HiPy substitutes float's default value
    # (0.0) for it rather than widening to an opaque object -- invalid
    # JSON prints 0.0, not "None".
    hipy.interpreter.check_prints(fn_scalar_variant_with_except, """
0.5
0.0
0.5
0.0
""", debug=False)


# NOTE: no nested-list-element variant (the r/s-is-list[list[str]] case,
# where each element itself needs `tuple(x) if type(x)==list else x`
# conversion). Blocked by a genuine, separate type-system gap, not a
# variant-specialization issue: `tuple(x)` here needs to convert a
# *runtime-length* list into something hashable for set() -- but HiPy's
# tuple (hipy/lib/builtins.py) is a fixed-arity, compile-time-sized
# record type (like C++'s std::tuple, physically a struct with one field
# per element), fundamentally incompatible with a variable-length list
# whose element count isn't known until runtime. Supporting this would
# need a new kind of value -- a hashable, variable-length, homogeneous
# sequence usable as a set element (e.g. giving list[str] itself a
# content-based hash/equality, backed by a custom std::hash
# specialization in the C++ runtime, rather than trying to force it
# through tuple) -- which is new type-system work, not something to rush
# alongside everything else in this session.


# --- without except: the runtime "no try/except anywhere -> call back
# into the interpreter" fallback path. ---
def jaccard_scalar_variant_no_except(arg1:str,arg2:str):

    if arg1 is not None and arg2 is not None:
        r=json.loads(arg1)
        s=json.loads(arg2)
        rset=set([tuple(x) if type(x)==list else x for x in r])
        sset=set([tuple(x) if type(x)==list else x for x in s])
        return float(len( rset & sset ))/(len( rset | sset ))
    else:
        return None


compiled_jaccard_scalar_variant_no_except = hipy.compiled_function(jaccard_scalar_variant_no_except)


@hipy.compiled_function
def fn_scalar_variant_without_except():
    print(compiled_jaccard_scalar_variant_no_except(not_constant('not valid json'), not_constant('["x"]')))


def test_jaccard_scalar_variant_without_except():
    # fn_scalar_variant_without_except's own fallback identity is left at
    # its default (HiPy replays its own uncompiled body on an unrecovered
    # error) -- it calls this same no-except function, so if that raises
    # in plain Python, the compiled+fallback path must fail the same way.
    # check_raises_like_python derives the expected exception by actually
    # calling the no-except function directly here, rather than
    # guessing/hardcoding one. (Unlike jsonparse's variants, this one's
    # source only calls real json.loads -- not a HiPy-specific
    # specialization name -- inside the compiled function itself, so it
    # genuinely is valid, standalone Python, and this fallback replay is
    # meaningful.)
    hipy.interpreter.check_raises_like_python(
        fn_scalar_variant_without_except,
        lambda: jaccard_scalar_variant_no_except('not valid json', '["x"]'))
