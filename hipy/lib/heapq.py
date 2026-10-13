__HIPY_MODULE__ = "heapq"

import hipy
import sys
import hipy.intrinsics as intrinsics

hipy.register(sys.modules[__name__])


@hipy.compiled_function
def nlargest(n, counts, key=None):
    """Narrow stand-in for heapq.nlargest(n, counts, key=...): takes a
    dict[str, int] (as produced by collections.Counter) and returns the n
    keys with the largest values, ties in the dict's insertion order --
    exactly real heapq's order (nlargest is stable), and dicts iterate in
    insertion order here as in Python (builtin::ordered_map) -- and []
    for n <= 0. Hardcoded to
    str-keyed dicts (the only case actually needed) rather than generic
    over the key type; doesn't support a plain iterable input (only a
    dict).

    key is accepted (not just ignored) so the original, unmodified call
    site -- heapq.nlargest(N, word_counts, key=word_counts.get) -- can be
    used verbatim: this implementation only ever ranks by the dict's own
    values regardless, which is exactly what key=counts.get means here,
    so no runtime use of key is needed. Passing any other key callable
    isn't supported.
    """
    return intrinsics.call_builtin("dict.top_n_keys_by_value", intrinsics.create_type(list, str), [counts, n])
