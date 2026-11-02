__HIPY_MODULE__ = "re"

import hipy
import sys
import hipy.ir as ir
from hipy.value import Value, CValue, ValueHolder, Type
import hipy.lib.builtins as builtins
import hipy.intrinsics as intrinsics

hipy.register(sys.modules[__name__])

# Flags exist for source compatibility with real `re` (so `re.UNICODE` etc.
# type-check when passed to compile()) but aren't wired into anything --
# PCRE2 (cppbackend/builtin.h) isn't configured to use any of them, so a
# UDF passing one (e.g. re.UNICODE) gets accepted for source fidelity but
# has no actual effect.
UNICODE = 0
IGNORECASE = 1
DOTALL = 2
MULTILINE = 4


@hipy.classdef
class Pattern(Value):
    """A compiled regex pattern. Deliberately narrow: the pattern string
    must be a compile-time constant (it gets embedded as a
    `static const std::regex` in the generated C++, not built at
    runtime), and only findall (single capture group or none), test
    (boolean match-search), match_group1_start (position of group 1 in an
    anchored match, optionally starting at a given offset) and sub_group1
    (substitution using a `\\1`/`\\g<1>`-style backreference) are
    supported -- exactly what keywords/stem need. No arbitrary group
    counts, no compiled-pattern reuse across runtime-varying flags, no
    lookbehind/lookahead (std::regex's ECMAScript grammar doesn't support
    it -- extractprojectid, which needs it, gets a hardcoded finder
    instead of going through this module).
    """
    __HIPY_MATERIALIZED__ = False

    def __init__(self, pattern_str, value=None):
        super().__init__(value)
        self._pattern_str = pattern_str

    def __topython__(self):
        raise NotImplementedError("re.Pattern can't cross into plain Python objects")

    class PatternType(Type):
        # Pattern is never a genuine runtime SSA value in the ordinary
        # sense -- its pattern string is a compile-time constant, consumed
        # directly by findall/test/match_group1_start/sub_group1. But it
        # still has to survive crossing into a closure (e.g. a `try:`
        # block that references it), which needs a real ir_type() and a
        # working construct(). So: ir_type() is a trivial `void`, and the
        # pattern string travels on the *type* itself (types are
        # per-instance, not just per-class) rather than through the dummy
        # runtime value, letting construct() rebuild an equivalent Pattern
        # regardless of what (unused) void value it's handed.
        def __init__(self, pattern_str):
            self.pattern_str = pattern_str

        def ir_type(self):
            return ir.void

        def construct(self, value, context):
            return Pattern(self.pattern_str, value)

        def __eq__(self, other):
            return isinstance(other, Pattern.PatternType) and self.pattern_str == other.pattern_str

    @staticmethod
    def __hipy_create_type__(*args):
        raise NotImplementedError("re.Pattern has no type-only construction path")

    def __hipy_get_type__(self):
        return Pattern.PatternType(self._pattern_str)

    @hipy.raw
    def findall(self, text, _context):
        # Mirrors Python's re.findall with zero or one capture group: with
        # one group, returns the captured text per match; with none,
        # returns the whole match per match.
        return _context.wrap(_context.call_builtin(
            "re.findall_group1", builtins.list.ListType(builtins.str.__hipy_create_type__()),
            [text], attributes={"pattern": self.value._pattern_str}))

    @hipy.raw
    def test(self, text, _context):
        # Not part of real re.Pattern's API (real code uses bool(m.match(..))
        # or similar) -- a narrow boolean-only entry point for the (very
        # common in stem.py) case of just checking whether a pattern
        # matches, with no need for match details.
        return _context.wrap(_context.call_builtin(
            "re.test", builtins.bool.__hipy_create_type__(), [text],
            attributes={"pattern": self.value._pattern_str}))

    # Alias: real code that only checks truthiness of pattern.search(text)
    # (never touching match details/groups/position) behaves identically
    # to test() above -- same underlying std::regex_search call either way.
    search = test

    @hipy.raw
    def match_group1_start(self, text, pos, _context):
        # Mirrors `m = pattern.match(text, pos); m.start(1) if m else -1`:
        # an anchored match starting exactly at `pos` (like Python's
        # Pattern.match(string, pos)), returning the start offset of
        # capture group 1, or -1 if the match failed.
        # With a fallback (intrinsics.fallback_enabled), str indexing counts characters, so `pos`
        # and the result do too, as in Python; otherwise both are byte offsets, like str indexing.
        return _context.wrap(_context.call_builtin(
            "re.match_group1_start", builtins.int.__hipy_create_type__(), [text, pos],
            attributes={"pattern": self.value._pattern_str, "cp": _context.flag_protocol_depth > 0}))

    @hipy.raw
    def sub_group1(self, repl, text, _context):
        # Mirrors pattern.sub(repl, text) where repl is a constant
        # replacement template using a single backreference to group 1
        # (Python spells this r"\g<1>X" or r"\1X"; either is accepted and
        # translated to std::regex_replace's $1 syntax at compile time).
        match repl.value:
            case CValue(cval=repl_str):
                pass
            case _:
                raise NotImplementedError("sub_group1's replacement must be a compile-time constant")
        return _context.wrap(_context.call_builtin(
            "re.sub_group1", builtins.str.__hipy_create_type__(), [text],
            attributes={"pattern": self.value._pattern_str, "repl": repl_str}))

    @hipy.raw
    def match(self, text, pos=None, _context=None):
        # Pattern.match(text[, pos]): a Match (see below) -- anchored at `pos`, counted like str
        # indexing (characters with a fallback, see match_group1_start)
        if pos is None:
            pos = _context.constant(0)
        return _context.wrap(_context.call_builtin(
            "re.match_group1", MatchType(), [text, pos],
            attributes={"pattern": self.value._pattern_str, "cp": _context.flag_protocol_depth > 0}))

    # Alias matching real re.Pattern's actual method name/signature
    # (pattern.sub(repl, text)) -- same narrow single-backreference-group1
    # implementation as sub_group1 above, just under the name real source
    # code (like stem.py, unmodified) actually calls.
    sub = sub_group1


class MatchType(Type):
    def ir_type(self):
        return ir.IntType()

    def construct(self, value, context):
        return Match(value)

    def get_cls(self):
        return Match

    def __eq__(self, other):
        return isinstance(other, MatchType)

    def default_value(self, context):
        return builtins.int.__hipy_create_type__().default_value(context)


@hipy.classdef
class Match(builtins.int):
    """The result of Pattern.match(text, pos), as far as a UDF can use it here: its truthiness
    (is there a match?) and start(1). Python returns None for no match; HiPy has no Optional,
    so the match object always exists and is false then, which is all `if m:` looks at. At run
    time it is one integer (builtin::string::re_match_group1): -2 for no match, else the start of
    group 1 (-1 if the group did not take part)."""

    def __hipy_get_type__(self):
        return MatchType()

    @hipy.compiled_function
    def __bool__(self):
        return self._code() != -2

    @hipy.raw
    def _code(self, _context):
        return _context.wrap(builtins.int(self.value.__value__))

    @hipy.raw
    def start(self, group=None, _context=None):
        g = 0
        if group is not None:
            match group.value:
                case CValue(cval=g):
                    pass
                case _:
                    raise NotImplementedError("Match.start(group): the group must be a constant")
        if g != 1:
            raise NotImplementedError("Match.start: only group 1 is supported")
        return _context.wrap(builtins.int(self.value.__value__))


@hipy.raw
def compile(pattern, flags=None, _context=None):
    match pattern.value:
        case CValue(cval=pat_str):
            pass
        case _:
            raise NotImplementedError("re.compile() requires a compile-time constant pattern string")
    return _context.wrap(Pattern(pat_str))


@hipy.compiled_function
def findall(pattern, text):
    # Module-level shortcut matching real re.findall(pattern, text) --
    # equivalent to re.compile(pattern).findall(text). Requires the
    # pattern to be a compile-time constant, same as compile() above.
    return compile(pattern).findall(text)
