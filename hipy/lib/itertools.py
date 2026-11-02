__HIPY_MODULE__ = "itertools"

import hipy
import sys
import hipy.ir as ir
import hipy.intrinsics as intrinsics
import hipy.lib.builtins as builtins

hipy.register(sys.modules[__name__])


@hipy.raw
def _native(pool, r, _context):
    """itertools.combinations of a list of strings as one builtin ("itertools.combinations",
    builtin::itertools_combinations), which hipy/opt/stream_producers.py can turn into a loop over
    the combinations as they are generated -- no list of lists -- when a loop body only reads them.
    None (traced in Python below) for other element types."""
    t = pool.value.__hipy_get_type__().ir_type()
    if not (isinstance(t, ir.ListType) and isinstance(t.element_type, ir.StringType)):
        return _context.constant(None)
    lst = builtins.list.ListType(builtins.list.ListType(builtins.str.__hipy_create_type__()))
    return _context.wrap(_context.call_builtin("itertools.combinations", lst, [pool, r]))


@hipy.compiled_function
def combinations(iterable, r):
    pool = [x for x in iterable]
    native = _native(pool, r)
    if native is not None:
        return native
    return _combinations(pool, r)


@hipy.compiled_function
def _combinations(iterable, r):
    """itertools.combinations(iterable, r) as a list of lists (each combination a list where
    Python yields a tuple; the elements, their order and the order of the combinations are
    Python's). Built eagerly: the callers iterate it once, as they would the iterator."""
    # (written without break / return inside a loop, which HiPy's loops do not take)
    pool = [x for x in iterable]
    n = len(pool)
    out = []
    if r <= n:
        indices = [i for i in range(r)]
        out.append([pool[i] for i in indices])
        more = True
        while more:
            i = r - 1
            while i >= 0 and indices[i] == i + n - r:
                i = i - 1
            if i < 0:
                more = False
            else:
                indices[i] = indices[i] + 1
                j = i + 1
                while j < r:
                    indices[j] = indices[j - 1] + 1
                    j = j + 1
                out.append([pool[indices[k]] for k in range(r)])
    return out
