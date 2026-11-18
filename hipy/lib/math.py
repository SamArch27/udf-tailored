__HIPY_MODULE__ = "math"

import hipy
import sys
import hipy.intrinsics as intrinsics

hipy.register(sys.modules[__name__])

@hipy.compiled_function
def fact(l):
    r =1
    for i in range(1, l):
        r *= (i+1)
    return r

@hipy.compiled_function
def log10(x):
    return intrinsics.call_builtin("scalar.float.log10", float, [x])


# (math's functions on floats, each as CPython raises: ValueError outside the domain,
# OverflowError where the result does not fit a double; an int argument is converted first)
pi = 3.141592653589793
e = 2.718281828459045
tau = 6.283185307179586
inf = float("inf")
nan = float("nan")


@hipy.compiled_function
def exp(x):
    return intrinsics.call_builtin("scalar.float.exp", float, [float(x)])


@hipy.compiled_function
def sqrt(x):
    return intrinsics.call_builtin("scalar.float.sqrt", float, [float(x)])


@hipy.compiled_function
def log(x):
    return intrinsics.call_builtin("scalar.float.log", float, [float(x)])


@hipy.compiled_function
def sin(x):
    return intrinsics.call_builtin("scalar.float.sin_checked", float, [float(x)])


@hipy.compiled_function
def cos(x):
    return intrinsics.call_builtin("scalar.float.cos_checked", float, [float(x)])


@hipy.compiled_function
def acos(x):
    return intrinsics.call_builtin("scalar.float.acos", float, [float(x)])


@hipy.compiled_function
def asin(x):
    return intrinsics.call_builtin("scalar.float.asin_checked", float, [float(x)])


@hipy.compiled_function
def atan2(y, x):
    return intrinsics.call_builtin("scalar.float.atan2", float, [float(y), float(x)])


@hipy.compiled_function
def fabs(x):
    return intrinsics.call_builtin("scalar.float.abs", float, [float(x)])


@hipy.compiled_function
def ceil(x):
    if intrinsics.isa(x, int):
        return x
    return intrinsics.call_builtin("scalar.float.ceil_int", int, [float(x)])


@hipy.compiled_function
def floor(x):
    if intrinsics.isa(x, int):
        return x
    return intrinsics.call_builtin("scalar.float.floor_int", int, [float(x)])
