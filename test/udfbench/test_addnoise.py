import hipy
import hipy.compiler
import hipy.interpreter
import hipy.lib.random
from hipy.test_utils import not_constant
import random

# NOTE: except is unreachable here -- float(val) on an int-typed val, and
# random.gauss(mean, std_dev) on fixed numeric arguments, can't fail. So
# there's no meaningful without_except test (nothing to force a failure
# with). This file only checks the one fully deterministic branch: `if
# val:` is False (val == 0), which always returns None regardless of the
# random noise, without ever calling random.gauss at all. The `else`
# branch (val != 0) genuinely can't be checked with check_prints's exact
# string match, since it prints a different random value every run --
# that path is exercised implicitly (it has to compile and run without
# crashing for the val==0 case's own compilation to succeed, since both
# branches are traced), just not asserted on.
#
# The original nested `import random` (inside addnoise's own body) is
# hoisted to module level here: HiPy's staging doesn't currently handle
# nested import statements, only module-level ones combined with
# `hipy.lib.random` registration.


@hipy.compiled_function
def addnoise(val: int) -> float:
    def add_noise(val, mean=0, std_dev=2):
        if val:
            noise = random.gauss(mean, std_dev)
            result = float(val) + noise
            return result
        else:
            return None
    try:
        return add_noise(val)
    except:
        return None


@hipy.compiled_function
def fn_with_except():
    print(addnoise(0))
    print(addnoise(not_constant(0)))


def test_addnoise_with_except():
    # addnoise(0) takes the `if val:`-constant-folded False branch
    # directly (no dynamic merge involved), so it stays a genuine None.
    # addnoise(not_constant(0)) goes through add_noise's dynamic if/else
    # merge between the float-returning branch and `return None`: HiPy
    # has no Optional type, so the None side is materialized as a real
    # float using its type's default value (0.0) rather than widening
    # the whole merge to an opaque, untyped object -- see
    # VoidValue.__merge__. The substitution is recorded via the sticky
    # null flag (builtin::hipy_is_null()) for anything downstream that
    # wants to check it; it just isn't printed here.
    hipy.interpreter.check_prints(fn_with_except, """
None
0.0
""", debug=False)
