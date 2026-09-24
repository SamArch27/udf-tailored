__HIPY_MODULE__ = "heapq"

import hipy
import sys
import hipy.intrinsics as intrinsics

hipy.register(sys.modules[__name__])


@hipy.compiled_function
def nlargest(n, counts):
    """Narrow stand-in for heapq.nlargest(n, counts, key=counts.get):
    takes a dict[str, int] (as produced by collections.Counter above) and
    returns the n keys with the largest values, ties broken arbitrarily
    (not necessarily matching real heapq's tie-breaking order -- fine for
    frequentterms, which doesn't depend on tie order). Hardcoded to
    str-keyed dicts (the only case actually needed) rather than generic
    over the key type; doesn't support an arbitrary `key=` callable or a
    plain iterable input either, unlike real heapq.nlargest.
    """
    return intrinsics.call_builtin("dict.top_n_keys_by_value", intrinsics.create_type(list, str), [counts, n])
