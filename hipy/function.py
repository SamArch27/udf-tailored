import inspect
import sys


class HLCFunction:
    def __init__(self, pyfunc, compiled_fn=None):
        self.pyfunc = pyfunc
        self.compiled_fn = compiled_fn
        # Optional override for the (module, name) HiPy's C++ runtime
        # fallback re-imports and calls when a compiled entry point hits
        # an error with no enclosing try/except. Defaults to None, in
        # which case pyfunc.__name__ is used (see get_fallback_name()).
        # This is deliberately NOT the same thing get_name() reads: that
        # one identifies the actual generated C++ function to invoke and
        # must never change, while this one is purely about where the
        # runtime fallback should land.
        self.fallback_name = None

    def get_compiled_fn(self):
        from hipy.compiler import stage_and_compile
        if self.compiled_fn is None:
            self.compiled_fn = stage_and_compile(self.pyfunc)
        return self.compiled_fn

    def __call__(self, *args, **kwargs):
        return self.pyfunc(*args, **kwargs)

    def get_name(self):
        return self.pyfunc.__name__

    def get_fallback_name(self):
        return self.fallback_name if self.fallback_name is not None else self.pyfunc.__name__


class HLCMethod:
    def __init__(self, func: HLCFunction, self_value):
        self.func = func
        self.self_value = self_value

    def __call__(self, *args, **kwargs):
        return self.func(self.self_value, *args, **kwargs)


class GeneratorFunction:
    def __init__(self, pyfunc):
        self.pyfunc = pyfunc

    def get_compiled_fn(self):
        from hipy.compiler import stage_and_compile
        if self.compiled_fn is None:
            self.compiled_fn = stage_and_compile(self.pyfunc)
        return self.compiled_fn

    def __call__(self, *args, **kwargs):
        return self.pyfunc(*args, **kwargs)
