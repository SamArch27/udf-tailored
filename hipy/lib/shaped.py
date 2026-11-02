# ---------------------------------------------------------------------
# Shape specialization: a str argument predicted to have a fixed-length shape.
#
# A shape is a fixed-length regex over ASCII -- literals, \d, [...] classes, {n} repeats, e.g.
# r"\d{4}-\d{2}-\d{2}" -- parsed into one set of allowed bytes per position (parse_shape). A UDF
# compiled for a shape (hipy.speculative.compile_shaped) runs behind a guard that checks the
# argument has exactly that shape ("shape.matches"); behind it, the argument is a shaped_str.
#
# shaped_str is HiPy's str with the shape attached to its *type*, so it survives being passed
# into helper functions, loop bodies and try/except closures. Tracing the UDF with it is the
# abstract interpretation: every operation whose result the shape decides is answered at compile
# time, and ordinary constant folding takes it from there --
#
#     bool(s), len(s)                    constants
#     s.find(c), s.rfind(c), s.count(c), c in s   (c one ASCII character) constants, when the
#                                        shape decides them (c is a literal at fixed positions and
#                                        can match no class elsewhere)
#     s[i], s[a:b]                       (constant bounds) a shaped_str of the sub-shape, read at
#                                        a fixed offset
#     s.split(c)                         a fixed-length list of shaped_str pieces, when every
#                                        place c can occur is a literal
#     int(s)                             (all digits, at most 18) digit arithmetic: no parse, no
#                                        error path
#
# -- so extractday's `int(arg[arg.rfind('-')+1:])` folds to `int(arg[8:10])`, two digit reads, and
# its `if arg:` and `except:` branches disappear. Anything the shape does not decide is the
# ordinary str operation on the same runtime string (shaped_str is a str), so nothing is ever
# answered wrongly. Shapes are ASCII-only, so byte and character offsets coincide.
# ---------------------------------------------------------------------
import hipy
import hipy.ir as ir
import hipy.lib.builtins as builtins
from hipy.value import Type, ValueHolder, CValue, VoidValue


class ShapeError(ValueError):
    pass


_DIGITS = frozenset(range(ord("0"), ord("9") + 1))


def parse_shape(regex: str):
    """A tuple with one frozenset of allowed byte values per position. Only fixed-length ASCII
    regexes: literals (escaped or not), \\d, [...] with ranges, {n}; optional ^ and $."""
    out, i, n = [], 0, len(regex)
    if regex.startswith("^"):
        i = 1
    if regex.endswith("$") and not regex.endswith("\\$"):
        n -= 1
    while i < n:
        c = regex[i]
        if c == "\\":
            if i + 1 >= n:
                raise ShapeError(f"{regex!r}: trailing backslash")
            e = regex[i + 1]
            i += 2
            if e == "d":
                cls = _DIGITS
            elif e in "wsWSDbB":
                raise ShapeError(f"{regex!r}: \\{e} is not supported in a shape (only \\d)")
            else:
                cls = frozenset([ord(e)])
        elif c == "[":
            j = regex.find("]", i + 1)
            if j < 0:
                raise ShapeError(f"{regex!r}: unterminated class")
            body, i = regex[i + 1:j], j + 1
            if body.startswith("^"):
                raise ShapeError(f"{regex!r}: negated classes are not supported")
            chars, k = set(), 0
            while k < len(body):
                if k + 2 < len(body) and body[k + 1] == "-":
                    chars.update(range(ord(body[k]), ord(body[k + 2]) + 1))
                    k += 3
                elif body[k] == "\\" and k + 1 < len(body):
                    chars.update(_DIGITS if body[k + 1] == "d" else [ord(body[k + 1])])
                    k += 2
                else:
                    chars.add(ord(body[k]))
                    k += 1
            cls = frozenset(chars)
        elif c in "*+?|().":
            raise ShapeError(f"{regex!r}: {c!r} makes the length variable or is not supported")
        else:
            cls = frozenset([ord(c)])
            i += 1
        count = 1
        if i < n and regex[i] == "{":
            j = regex.find("}", i)
            body = regex[i + 1:j]
            if j < 0 or not body.isdigit():
                raise ShapeError(f"{regex!r}: only {{n}} repeats are supported")
            count, i = int(body), j + 1
        if any(b >= 128 for b in cls):
            raise ShapeError(f"{regex!r}: shapes are ASCII-only")
        out.extend([cls] * count)
    return tuple(out)


def _const(vh):
    """(value, True) when `vh` is known at compile time: a CValue, or a value an ir.Constant
    produces (what constant folding leaves, e.g. arg.rfind('-') + 1)."""
    match vh:
        case ValueHolder(value=CValue(cval=v)):
            return v, True
        case ValueHolder(value=VoidValue()):
            return None, True                       # None (e.g. an omitted slice bound)
        case ValueHolder(value=val) if getattr(val, "__value__", None) is not None:
            producer = val.__value__.producer
            if isinstance(producer, ir.Constant) and isinstance(producer.v, (int, str)) and not isinstance(producer.v, bool):
                return producer.v, True
    return None, False


class ShapedStrType(Type):
    def __init__(self, shape):
        self.shape = shape

    def ir_type(self):
        return ir.StringType()

    def construct(self, value, context):
        return shaped_str(self.shape, value)

    def get_cls(self):
        return shaped_str

    def __eq__(self, other):
        return isinstance(other, ShapedStrType) and self.shape == other.shape

    def default_value(self, context):
        return builtins.str.__hipy_create_type__().default_value(context)


@hipy.classdef
class shaped_str(builtins.str):
    def __init__(self, shape, value):
        super().__init__(value)
        self._shape = shape

    def __hipy_get_type__(self):
        return ShapedStrType(self._shape)

    # -- helpers ------------------------------------------------------------------------------
    @staticmethod
    def _plain(self, _context):
        """The same runtime string as an ordinary str (for what the shape does not decide)."""
        return _context.wrap(builtins.str(self.value.__value__))

    @staticmethod
    def _delegate(self, name, args, _context):
        return _context.perform_call(_context.get_attr(shaped_str._plain(self, _context), name), args)

    @staticmethod
    def _char(vh):
        v, ok = _const(vh)
        if ok and isinstance(v, str) and len(v) == 1 and ord(v) < 128:
            return ord(v)
        return None

    def _positions(self, c):
        """(positions where c is certain, positions where c is possible but not certain)"""
        certain = [i for i, cls in enumerate(self._shape) if cls == frozenset([c])]
        maybe = [i for i, cls in enumerate(self._shape) if c in cls and cls != frozenset([c])]
        return certain, maybe

    # -- what the shape decides ---------------------------------------------------------------
    @hipy.raw
    def __bool__(self, _context):
        return _context.constant(len(self.value._shape) > 0)

    @hipy.raw
    def __len__(self, _context):
        return _context.constant(len(self.value._shape))

    @hipy.raw
    def find(self, sub, start=None, end=None, _context=None):
        c = shaped_str._char(sub)
        if c is not None and start is None and end is None:
            certain, maybe = self.value._positions(c)
            first = min(certain + maybe, default=None)
            if first is None:
                return _context.constant(-1)
            if first in certain:
                return _context.constant(first)
        args = [sub] + ([start] if start is not None else []) + ([end] if end is not None else [])
        return shaped_str._delegate(self, "find", args, _context)

    @hipy.raw
    def rfind(self, sub, start=None, end=None, _context=None):
        c = shaped_str._char(sub)
        if c is not None and start is None and end is None:
            certain, maybe = self.value._positions(c)
            last = max(certain + maybe, default=None)
            if last is None:
                return _context.constant(-1)
            if last in certain:
                return _context.constant(last)
        args = [sub] + ([start] if start is not None else []) + ([end] if end is not None else [])
        return shaped_str._delegate(self, "rfind", args, _context)

    @hipy.raw
    def count(self, sub, _context):
        c = shaped_str._char(sub)
        if c is not None:
            certain, maybe = self.value._positions(c)
            if not maybe:
                return _context.constant(len(certain))
        return shaped_str._delegate(self, "count", [sub], _context)

    @hipy.raw
    def __contains__(self, item, _context):
        c = shaped_str._char(item)
        if c is not None:
            certain, maybe = self.value._positions(c)
            if certain:
                return _context.constant(True)
            if not maybe:
                return _context.constant(False)
        return shaped_str._delegate(self, "__contains__", [item], _context)

    @staticmethod
    def _slice(self, start, stop, _context):
        """s[start:stop] for constants 0 <= start <= stop <= len(s): a shaped_str of the sub-shape."""
        sub = self.value._shape[start:stop]
        return _context.wrap(_context.call_builtin(
            "scalar.string.substr", ShapedStrType(sub), [self, _context.constant(start), _context.constant(stop)]))

    @hipy.raw
    def __getitem__(self, item, _context):
        n = len(self.value._shape)
        i, ok = _const(item)
        if ok and isinstance(i, int) and not isinstance(i, bool):
            j = i + n if i < 0 else i
            if 0 <= j < n:
                return shaped_str._slice(self, j, j + 1, _context)
        elif isinstance(item.value, builtins.slice):
            (a, a_ok), (b, b_ok), (st, st_ok) = (_const(item.value.start), _const(item.value.stop),
                                                  _const(item.value.step))
            if a_ok and b_ok and st_ok and st is None and all(x is None or (isinstance(x, int) and not isinstance(x, bool))
                                                              for x in (a, b)):
                a, b, _ = slice(a, b).indices(n)
                return shaped_str._slice(self, a, max(a, b), _context)
        return shaped_str._delegate(self, "__getitem__", [item], _context)

    @hipy.raw
    def split(self, pattern=None, maxsplit=None, _context=None):
        c = shaped_str._char(pattern) if pattern is not None else None
        mx, mx_ok = _const(maxsplit) if maxsplit is not None else (-1, True)
        if c is not None and mx_ok and mx == -1:
            certain, maybe = self.value._positions(c)
            if not maybe:
                pieces, start = [], 0
                for p in certain + [len(self.value._shape)]:
                    pieces.append(shaped_str._slice(self, start, p, _context))
                    start = p + 1
                return _context.wrap(builtins._concrete_list(pieces))
        args = ([pattern] if pattern is not None else []) + ([maxsplit] if maxsplit is not None else [])
        return shaped_str._delegate(self, "split", args, _context)

    @hipy.raw
    def __shaped_int__(self, _context):
        """int(s) (builtins.int.__create__): digit arithmetic when every position is a digit."""
        shape = self.value._shape
        if 0 < len(shape) <= 18 and all(cls <= _DIGITS for cls in shape):
            return _context.wrap(_context.call_builtin("shape.digits_to_int", builtins.int.__hipy_create_type__(),
                                                       [self], attributes={"n": len(shape)}))
        return _context.wrap(_context.call_builtin("scalar.int.from_string", builtins.int.__hipy_create_type__(),
                                                   [shaped_str._plain(self, _context)]))


def guard(shape):
    """A raw function: is the argument exactly `shape`? ("shape.matches", see cppbackend)."""
    @hipy.raw
    def __shape_matches(s, _context):
        return _context.wrap(_context.call_builtin("shape.matches", builtins.bool.__hipy_create_type__(), [s],
                                                   attributes={"shape": [sorted(cls) for cls in shape]}))
    return __shape_matches


def as_shaped(shape):
    """A raw function: the argument, behind a passed guard, as a shaped_str."""
    @hipy.raw
    def __as_shaped(s, _context):
        return _context.wrap(shaped_str(shape, s.value.__value__))
    return __as_shaped
