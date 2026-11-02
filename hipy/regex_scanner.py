# ---------------------------------------------------------------------
# Regex compilation: a pattern turned into a dedicated C++ matcher for ASCII subjects.
#
# Every re.* builtin runs on PCRE2 (cppbackend/builtin.h's CompiledPattern), which interprets
# (or JIT-runs) a general matching program and, for a Unicode str pattern, decodes the subject
# as UTF-8 code points. For the patterns UDFs actually use -- character classes, repeats of one
# character class, literals, groups, alternation, anchors, \b, one-character lookarounds -- a
# matcher written for the one pattern is much cheaper: classes become 128-bit bitmaps, a repeat
# a scan, and the backtracking is ordinary nested calls the C++ compiler inlines.
#
# It is used for ASCII subjects only (checked once per call, see builtin.h's
# CompiledPattern::scan), where Python's Unicode classes are the ASCII ones -- \d = [0-9],
# \w = [A-Za-z0-9_], \s = [ \t\n\r\f\v\x1c-\x1f] -- and a character is a byte; any other subject
# goes to PCRE2 as before. Its semantics are Python's own (leftmost match, alternatives tried
# in order, greedy / lazy repeats backtracking), so it answers what CPython would.
#
# compile_scanner(pattern) returns (C++ definitions, entry function name), or None when the
# pattern uses anything outside that subset (flags, backreferences, repeats of anything but one
# character, lookarounds wider than one character, ...): those keep PCRE2 only.
# ---------------------------------------------------------------------
import re._constants as C
import re._parser as P

WORD = set(range(ord("a"), ord("z") + 1)) | set(range(ord("A"), ord("Z") + 1)) | set(range(ord("0"), ord("9") + 1)) | {ord("_")}
DIGIT = set(range(ord("0"), ord("9") + 1))
SPACE = {9, 10, 11, 12, 13, 28, 29, 30, 31, 32}
ALL = set(range(128))
_CATEGORY = {
    C.CATEGORY_DIGIT: DIGIT, C.CATEGORY_NOT_DIGIT: ALL - DIGIT,
    C.CATEGORY_WORD: WORD, C.CATEGORY_NOT_WORD: ALL - WORD,
    C.CATEGORY_SPACE: SPACE, C.CATEGORY_NOT_SPACE: ALL - SPACE,
}


class Unsupported(Exception):
    pass


def _char_set(item):
    """The set of ASCII codes one single-character item matches, or None if it is not one."""
    op, av = item
    if op is C.LITERAL:
        return {av} & ALL
    if op is C.NOT_LITERAL:
        return ALL - {av}
    if op is C.ANY:
        return ALL - {10}
    if op is C.IN:
        out, negate = set(), False
        for o, a in av:
            if o is C.NEGATE:
                negate = True
            elif o is C.LITERAL:
                out |= {a} & ALL
            elif o is C.RANGE:
                out |= set(range(a[0], min(a[1], 127) + 1))
            elif o is C.CATEGORY:
                if a not in _CATEGORY:
                    raise Unsupported(f"category {a}")
                out |= _CATEGORY[a]
            else:
                raise Unsupported(f"class item {o}")
        return ALL - out if negate else out
    return None


class _Gen:
    def __init__(self, prefix):
        self.prefix = prefix
        self.classes = {}       # frozenset -> name
        self.fns = []           # C++ function definitions, in definition order (callees first)
        self.n = 0
        self.groups = 0

    def cls(self, chars):
        key = frozenset(chars)
        if key not in self.classes:
            name = f"{self.prefix}_c{len(self.classes)}"
            lo = sum(1 << c for c in chars if c < 64)
            hi = sum(1 << (c - 64) for c in chars if c >= 64)
            self.classes[key] = (name, lo, hi)
        return self.classes[key][0]

    def test(self, chars, at):
        return f"hipy_rx_in({self.cls(chars)}, s[{at}])"

    def fn(self, body):
        self.n += 1
        name = f"{self.prefix}_n{self.n}"
        self.fns.append(f"static inline bool {name}(const char* s, size_t n, size_t p, size_t* ov) {{\n{body}\n}}\n")
        return name

    # compile(items, next) -> the name of a function matching `items` at p, then calling `next`
    def seq(self, items, nxt):
        for item in reversed(list(items)):
            nxt = self.item(item, nxt)
        return nxt

    def item(self, item, nxt):
        op, av = item
        chars = _char_set(item)
        if chars is not None:
            return self.fn(f"    return p < n && {self.test(chars, 'p')} && {nxt}(s, n, p + 1, ov);")
        if op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, sub = av
            if len(sub) != 1 or _char_set(sub[0]) is None:
                raise Unsupported("repeat of more than one character")
            chars = _char_set(sub[0])
            hi_expr = "n" if hi == C.MAXREPEAT else f"std::min(n, p + {hi})"
            scan = (f"    const size_t lim = {hi_expr};\n"
                    f"    size_t e = p;\n"
                    f"    while (e < lim && {self.test(chars, 'e')}) ++e;\n"
                    f"    if (e - p < {lo}) return false;\n")
            if op is C.MAX_REPEAT:
                body = scan + (f"    for (size_t q = e;; --q) {{\n"
                               f"        if ({nxt}(s, n, q, ov)) return true;\n"
                               f"        if (q == p + {lo}) return false;\n"
                               f"    }}")
            else:
                body = scan + (f"    for (size_t q = p + {lo}; q <= e; ++q)\n"
                               f"        if ({nxt}(s, n, q, ov)) return true;\n"
                               f"    return false;")
            return self.fn(body)
        if op is C.SUBPATTERN:
            group, add_flags, del_flags, sub = av
            if add_flags or del_flags:
                raise Unsupported("inline flags")
            if group is None:
                return self.seq(sub, nxt)
            if group != 1:
                # (only group 1 is ever read: findall with one group, match start(1), sub's \1)
                return self.seq(sub, nxt)
            close = self.fn(f"    const size_t old = ov[3];\n    ov[3] = p;\n"
                            f"    if ({nxt}(s, n, p, ov)) return true;\n    ov[3] = old;\n    return false;")
            inner = self.seq(sub, close)
            return self.fn(f"    const size_t o2 = ov[2], o3 = ov[3];\n    ov[2] = p;\n"
                           f"    if ({inner}(s, n, p, ov)) return true;\n    ov[2] = o2; ov[3] = o3;\n    return false;")
        if op is C.BRANCH:
            _, alts = av
            entries = [self.seq(alt, nxt) for alt in alts]
            return self.fn("\n".join(f"    if ({e}(s, n, p, ov)) return true;" for e in entries) + "\n    return false;")
        if op is C.AT:
            w = lambda at: self.test(WORD, at)
            cond = {
                C.AT_BEGINNING: "p == 0", C.AT_BEGINNING_STRING: "p == 0",
                C.AT_END: "(p == n || (p + 1 == n && s[p] == '\\n'))", C.AT_END_STRING: "p == n",
                C.AT_BOUNDARY: f"((p > 0 && {w('p - 1')}) != (p < n && {w('p')}))",
                C.AT_NON_BOUNDARY: f"((p > 0 && {w('p - 1')}) == (p < n && {w('p')}))",
            }.get(av)
            if cond is None:
                raise Unsupported(f"anchor {av}")
            return self.fn(f"    return {cond} && {nxt}(s, n, p, ov);")
        if op in (C.ASSERT, C.ASSERT_NOT):
            direction, sub = av
            if len(sub) != 1 or _char_set(sub[0]) is None:
                raise Unsupported("lookaround wider than one character")
            chars = _char_set(sub[0])
            hit = f"(p > 0 && {self.test(chars, 'p - 1')})" if direction < 0 else f"(p < n && {self.test(chars, 'p')})"
            if op is C.ASSERT_NOT:
                hit = f"!{hit}"
            return self.fn(f"    return {hit} && {nxt}(s, n, p, ov);")
        raise Unsupported(f"{op}")


def compile_scanner(pattern: str, prefix: str):
    """(C++ source, name of `bool <name>(const char* s, size_t n, size_t start, bool anchored,
    size_t* ov)`) for `pattern`, or None if it is outside the supported subset. The matcher
    finds Python's leftmost match at or after `start` (exactly at it if `anchored`): ov[0], ov[1]
    the match, ov[2], ov[3] group 1 (SIZE_MAX when it did not take part)."""
    try:
        parsed = P.parse(pattern)
        if parsed.state.flags & ~(C.SRE_FLAG_UNICODE):
            raise Unsupported("flags")
        if parsed.state.groups - 1 > 1:
            raise Unsupported("more than one group")
        g = _Gen(prefix)
        done = g.fn("    ov[1] = p;\n    return true;")
        entry = g.seq(list(parsed), done)
    except (Unsupported, RecursionError, OverflowError):
        return None
    items = list(parsed)
    first_chars = _char_set(items[0]) if items else None
    first = g.cls(first_chars) if first_chars else None     # (registered before the bitmaps are emitted)
    src = [f"static constexpr uint64_t {name}[2] = {{{lo}ull, {hi}ull}};\n" for name, lo, hi in g.classes.values()]
    src += g.fns
    # a search skips the start positions whose character the pattern's first item cannot match
    skip = f"        if (!anchored && (q == n || !hipy_rx_in({first}, s[q]))) continue;\n" if first else ""
    src.append(
        f"static bool {prefix}(const char* s, size_t n, size_t start, bool anchored, size_t* ov) {{\n"
        f"    for (size_t q = start; q <= n; ++q) {{\n"
        f"{skip}"
        f"        ov[0] = q; ov[2] = ov[3] = SIZE_MAX;\n"
        f"        if ({entry}(s, n, q, ov)) return true;\n"
        f"        if (anchored) return false;\n"
        f"    }}\n"
        f"    return false;\n"
        f"}}\n")
    return "".join(src), prefix
