import hipy
from hipy.value import ValueHolder


@hipy.raw
def not_constant(value, _context=None):
    if _context is None:
        # Called as plain, untraced Python rather than during HiPy's
        # tracing/compilation. This happens when HiPy's runtime error
        # fallback re-executes an entry point's original, uncompiled
        # source after a compiled call failed with no enclosing
        # try/except: that source may itself call not_constant(...), and
        # there's no tracing context at that point to make anything
        # "abstract" against. Plain Python already treats every value as
        # fully dynamic, so the correct behavior here is just to pass the
        # value through unchanged.
        return value
    return value.as_abstract(_context)