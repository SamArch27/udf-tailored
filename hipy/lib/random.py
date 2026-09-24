__HIPY_MODULE__ = "random"

import hipy
import sys
import hipy.intrinsics as intrinsics

hipy.register(sys.modules[__name__])


@hipy.compiled_function
def gauss(mu, sigma):
    # call_builtin defaults side_effects to True, which is what we want
    # here: this is nondeterministic and must never be treated as
    # reorderable/deduplicable/foldable.
    return intrinsics.call_builtin("random.gauss", float, [mu, sigma])
