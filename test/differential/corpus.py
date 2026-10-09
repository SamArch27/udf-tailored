# ---------------------------------------------------------------------
# Fuzz corpus for the differential harness (run.py): JSON-ish argument texts aimed at the places
# where a compiled UDF could disagree with CPython --
#
#   * documents of the speculated shape, in many encodings (whitespace, escapes, duplicate keys);
#   * documents that leave the shape somewhere: at the root, in the part the UDF reads, or in a
#     part it never looks at;
#   * the corners where simdjson and Python's json disagree or might (NaN, Infinity, byte-order
#     marks, surrogates, huge numbers, deep nesting, control characters, trailing garbage, ...);
#   * random character-level mutations of all of the above (mostly malformed, some still valid);
#   * strings that stress the string operations the UDFs apply afterwards (non-ASCII case
#     mapping, runs of spaces, other whitespace, ...);
#   * plain non-JSON text and SQL NULLs.
#
# Everything is deterministic in (shape, arg kinds, n, seed). Every row carries a `kind` label
# so a mismatch report can be grouped by what the row was probing.
# ---------------------------------------------------------------------
import json
import random

KEYS = ["value", "value", "value", "k", "b", "name", "Value", "", "v\u00e9", "ve\u0301", "a b", "va\"lue", "\u65e5\u672c"]

ASCII_WORDS = ["a", "ab", "abc", "abcd", "value", "the", "of", "Smith", "smith", "SMITH", "John", "de", "la", "van",
               "O'Brien", "x", "Zed", "zed", "10", "9", "A", "b", "_", "-", "a-b", "a.b", "true", "null", "1.5", "[]",
               "0", "-7", "+5", "007", "1_000", "12345678901234567890", "-0", "0x10", "1e3", "42"]
UNICODE_WORDS = ["M\u00fcller", "JOS\u00c9", "jos\u00e9", "\u0130stanbul", "I\u0307", "stra\u00dfe", "STRASSE",
                 "\u03a3\u039f\u03a6\u039f\u03a3", "\u03c3\u03bf\u03c6\u03cc\u03c2", "\u65e5\u672c\u8a9e", "\U0001d4b3",
                 "e\u0301", "\u00e9", "\u01c5", "\ufb01", "\u00c5", "\u212b", "\U0001f600", "\u0416", "\u0436",
                 "\u1e9e", "\u0149", "\u00b5", "\u039c", "\uff21", "\u00e0\u00e7", "\u0531", "\u10a0", "\U00010400"]
SEPARATORS = [" ", " ", " ", " ", "  ", "   ", "\t", "\n", "\r", "\x0b", "\x0c", "\u00a0", "\u2003", "\u3000", "\x1c", "\x85"]
ODD_CHARS = ['"', "\\", "/", "\b", "\f", "\n", "\r", "\t", "\x00", "\x01", "\x1f", "\x7f", "\u0080", "\u2028", "\u2029",
             "\ufeff", "\ud7ff", "\ue000", "\uffff", "\U0001f600", "\U0010ffff", "'", "\u00a0", "{", "[", ","]


class Raw:
    """A token emitted verbatim (not valid Python-json-serializable): NaN, 01, a deep nest, ..."""

    def __init__(self, text):
        self.text = text


class Pairs:
    """A JSON object as a list of (key, value) pairs, so duplicate keys can be emitted."""

    def __init__(self, pairs):
        self.pairs = pairs


ASCII_ODD = ['"', "\\", "/", "\b", "\f", "\n", "\r", "\t", "\x00", "\x01", "\x1c", "\x1d", "\x1e", "\x1f", "\x7f", "'", "{", "[",
             ",", "  ", "   ", "\x0b", "A", "Z", "a", "z", "@", "`", "0", "9"]


def rand_ascii_str(rng):
    """ASCII only: these stay on the compiled path of the string operations."""
    r = rng.random()
    if r < 0.06:
        return ""
    if r < 0.60:
        return " ".join(rng.choice(ASCII_WORDS) for _ in range(rng.randint(1, 5)))
    if r < 0.75:
        return rng.choice(["", " ", "  "]) + rng.choice([" ", "  ", "\t", "\n"]).join(
            rng.choice(ASCII_WORDS) for _ in range(rng.randint(1, 4))) + rng.choice(["", " ", "\n", "\x1c"])
    if r < 0.93:
        return "".join(rng.choice(ASCII_WORDS + ASCII_ODD) for _ in range(rng.randint(1, 6)))
    if r < 0.96 and not getattr(rng, "compact", False):
        return rng.choice(ASCII_WORDS) * rng.randint(100, 2000)
    return "".join(chr(rng.randint(0, 0x7f)) for _ in range(rng.randint(1, 10)))


def rand_str(rng):
    if getattr(rng, "ascii_only", False):
        return rand_ascii_str(rng)
    r = rng.random()
    if r < 0.05:
        return ""
    if r < 0.45:
        return " ".join(rng.choice(ASCII_WORDS) for _ in range(rng.randint(1, 4)))
    if r < 0.60:
        words = [rng.choice(ASCII_WORDS + UNICODE_WORDS) for _ in range(rng.randint(1, 5))]
        return "".join(w + rng.choice(SEPARATORS) for w in words)[:-1] if rng.random() < 0.5 else \
            rng.choice(["", " ", "  "]) + " ".join(words) + rng.choice(["", " ", "  "])
    if r < 0.75:
        return " ".join(rng.choice(UNICODE_WORDS) for _ in range(rng.randint(1, 4)))
    if r < 0.90:
        return "".join(rng.choice(ASCII_WORDS + ODD_CHARS + SEPARATORS) for _ in range(rng.randint(1, 6)))
    if r < 0.93 and not getattr(rng, "compact", False):
        return rng.choice(ASCII_WORDS) * rng.randint(100, 2000)
    if r < 0.97:
        return "".join(chr(rng.choice([rng.randint(0x20, 0x7e), rng.randint(0xa0, 0x24f), rng.randint(0x370, 0x3ff),
                                       rng.randint(0x400, 0x4ff), rng.randint(0x1e00, 0x1fff), rng.randint(0x10400, 0x1044f)]))
                       for _ in range(rng.randint(1, 8)))
    return " ".join(rng.choice(["ab", "abc", "a", "ABC", "\u00e9\u00e9", "\u00e9\u00e9\u00e9", "\U0001f600\U0001f600", "\U0001f600\U0001f600\U0001f600", "e\u0301e", "\u65e5\u672c"])
                    for _ in range(rng.randint(1, 6)))


NUMBERS = [0, 1, -1, 5, 10, 2 ** 31, 2 ** 53, 2 ** 63 - 1, 2 ** 63, 2 ** 64 - 1, 2 ** 64, -2 ** 63, -2 ** 63 - 1, 10 ** 30,
           0.0, -0.0, 1.0, 1.5, -2.25, 0.1, 1e20, 1e21, 1e-7, 1e15, 1e16, 123456.789, 5e-324, 1.7976931348623157e308]
RAW_NUMBERS = ["NaN", "Infinity", "-Infinity", "1e400", "-1e400", "1e-400", "-0", "-0.0", "1E5", "1e+5", "1e05", "0e0",
               "12345678901234567890123456789012345678901234567890", "1.0000000000000000000000000000001", "0.1e1"]


def gen_any(rng, depth=0):
    r = rng.random()
    if depth > 3:
        r = r * 0.6
    if r < 0.12:
        return None
    if r < 0.2:
        return rng.random() < 0.5
    if r < 0.38:
        return rng.choice(NUMBERS)
    if r < 0.44:
        return Raw(rng.choice(RAW_NUMBERS))
    if r < 0.62:
        return rand_str(rng)
    if r < 0.82:
        return [gen_any(rng, depth + 1) for _ in range(rng.choice([0, 1, 1, 2, 3]))]
    return Pairs([(rng.choice(KEYS), gen_any(rng, depth + 1)) for _ in range(rng.choice([0, 1, 1, 2, 3]))])


def gen_typed(rng, shape, depth=0):
    """A value of the given json_shapes shape: ("str",) | ("list", T) | ("dict_str", T)."""
    if shape[0] == "str":
        return rand_str(rng)
    if shape[0] == "list":
        # (an occasional long list, at the top level only -- nested, that would be gigabytes)
        k = rng.choice([0, 1, 1, 1, 2, 2, 3, 3, 4, 5, 8]) if depth > 0 or rng.random() < 0.985 else rng.choice([50, 300, 3000])
        was_compact, rng.compact = getattr(rng, "compact", False), k > 8 or depth > 0   # no long strings in long lists
        out = [gen_typed(rng, shape[1], depth + 1) for _ in range(k)]
        rng.compact = was_compact
        return out
    k = rng.choice([0, 1, 1, 2, 2, 3, 4]) if depth > 0 or rng.random() < 0.99 else rng.choice([40, 200])
    pairs = [(rng.choice(KEYS) if k < 10 else rng.choice(KEYS) + str(rng.randint(0, k)), gen_typed(rng, shape[1], depth + 1))
             for _ in range(k)]
    if rng.random() < 0.6 and not any(key == "value" for key, _ in pairs):
        pairs.insert(rng.randint(0, len(pairs)), ("value", gen_typed(rng, shape[1], depth + 1)))
    return Pairs(pairs)


def _paths(v, here=()):
    yield here
    if isinstance(v, list):
        for i, x in enumerate(v):
            yield from _paths(x, here + (i,))
    elif isinstance(v, Pairs):
        for i, (_, x) in enumerate(v.pairs):
            yield from _paths(x, here + (i,))


def _replace(v, path, new):
    if not path:
        return new
    if isinstance(v, list):
        return [(_replace(x, path[1:], new) if i == path[0] else x) for i, x in enumerate(v)]
    return Pairs([((k, _replace(x, path[1:], new)) if i == path[0] else (k, x)) for i, (k, x) in enumerate(v.pairs)])


def perturb(rng, v, late=False):
    """Replace one node of `v` by an arbitrary JSON value (`late`: not inside the first element)."""
    paths = [p for p in _paths(v) if not late or (p and p[0] > 0)]
    if not paths:
        return v
    return _replace(v, rng.choice(paths), gen_any(rng))


# ----- encoding ------------------------------------------------------------------------------
def _enc_str(rng, s, style):
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch in '"\\':
            out.append("\\" + ch)
        elif o < 0x20:
            short = {"\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(ch)
            out.append(short if short and style != "u" and rng.random() < 0.7 else "\\u%04x" % o)
        elif style == "raw" or (style == "mixed" and rng.random() < 0.6):
            out.append("\\/" if ch == "/" and rng.random() < 0.1 else ch)
        elif o > 0xffff:
            o -= 0x10000
            fmt = "\\u%04X\\u%04X" if rng.random() < 0.3 else "\\u%04x\\u%04x"
            out.append(fmt % (0xd800 + (o >> 10), 0xdc00 + (o & 0x3ff)))
        elif o < 0x7f and style != "u" and not (style == "mixed" and rng.random() < 0.15):
            out.append(ch)
        else:
            out.append(("\\u%04X" if rng.random() < 0.3 else "\\u%04x") % o)
    out.append('"')
    return "".join(out)


def _ws(rng, style):
    if style == 0:
        return ""
    if style == 1:
        return " "
    return "".join(rng.choice(" \t\n\r") for _ in range(rng.choice([0, 0, 1, 1, 2])))


def encode(rng, v, ws=None, sstyle=None):
    ws = rng.choice([0, 0, 1, 1, 2]) if ws is None else ws
    sstyle = rng.choice(["raw", "raw", "ascii", "mixed", "u"]) if sstyle is None else sstyle

    def enc(x):
        if isinstance(x, Raw):
            return x.text
        if x is None:
            return "null"
        if x is True:
            return "true"
        if x is False:
            return "false"
        if isinstance(x, (int, float)):
            return json.dumps(x)
        if isinstance(x, str):
            return _enc_str(rng, x, sstyle)
        if isinstance(x, list):
            return "[" + _ws(rng, ws) + ("," + _ws(rng, ws)).join(enc(e) for e in x) + _ws(rng, ws if x else 0) + "]"
        return "{" + _ws(rng, ws) + ("," + _ws(rng, ws)).join(
            _enc_str(rng, k, sstyle) + _ws(rng, ws if ws == 2 else 0) + ":" + _ws(rng, ws) + enc(e) for k, e in x.pairs) \
            + _ws(rng, ws if x.pairs else 0) + "}"

    return _ws(rng, ws if ws == 2 else 0) + enc(v) + _ws(rng, ws if ws == 2 else 0)


# ----- explicit corners ------------------------------------------------------------------------
VALUE_TOKENS = [
    "NaN", "Infinity", "-Infinity", "nan", "inf", "-NaN", "+1", "01", "-01", "1.", ".5", "1e", "1e+", "0x10", "1_000", "1e400",
    "-1e400", "1e-400", "18446744073709551616", "-9223372036854775809", "1" + "0" * 40, "-0", "-0.0", "1E+2", "1e02",
    "0.0000000000000000000000000000000000000000001", "true", "false", "null", "True", "None", "TRUE", "undefined", "tru", "nul",
    '"\\ud800"', '"\\udc00"', '"\\udc00\\ud800"', '"\\ud83d\\ude00"', '"\\uD83D\\uDE00"', '"\\ud83d"', '"\\ud83dx"', '"\\ud83d\\u0041"',
    '"\\u00"', '"\\u00zz"', '"\\x41"', '"\\a"', "\"\\'\"", '"\\"', '"a\nb"', '"a\tb"', '"a\x00b"', '"a\x1fb"', '"a\x7fb"',
    '"\\u0000"', '"a\\u0000b"', '"\u2028"', '"\ufeff"', "'a'", "a", '""', '"', "[", "]", "{", "}", "[}", "{]", ",", ":", "",
    "[1,]", "[,1]", "[1 2]", '{"a":1,}', '{"a"}', '{"a":}', '{a:1}', "{'a':1}", '{"a":1 "b":2}', '{1:2}', '{"a":1,"a":2}',
    "[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]", "1 2", "/*c*/1", "1//c", "1 /* c */", "\ufeff1", "1\ufeff", "\f1", "\x0b1", "\u00a01",
]
DEPTHS = [10, 100, 500, 994, 1000, 1010, 1022, 1023, 1024, 1025, 1026, 1100, 2000, 5000, 20000, 100000]

WRAPS = [
    ("bom_prefix", lambda b: "\ufeff" + b), ("bom_suffix", lambda b: b + "\ufeff"), ("bom_double", lambda b: "\ufeff\ufeff" + b),
    ("bom_after_ws", lambda b: " \ufeff" + b), ("ws_around", lambda b: " \t\n\r" + b + "\r\n\t "), ("ff_prefix", lambda b: "\f" + b),
    ("vt_prefix", lambda b: "\x0b" + b), ("nbsp_prefix", lambda b: "\u00a0" + b), ("ls_prefix", lambda b: "\u2028" + b),
    ("nul_suffix", lambda b: b + "\x00"), ("nul_prefix", lambda b: "\x00" + b), ("trail_x", lambda b: b + "x"),
    ("trail_ws_x", lambda b: b + " x"), ("twice", lambda b: b + b), ("twice_nl", lambda b: b + "\n" + b),
    ("twice_comma", lambda b: b + "," + b), ("trail_array", lambda b: b + " []"), ("trail_bracket", lambda b: b + "]"),
    ("trail_brace", lambda b: b + "}"), ("trail_comma", lambda b: b + ","), ("line_comment", lambda b: "//c\n" + b),
    ("block_comment", lambda b: "/*c*/" + b), ("trail_comment", lambda b: b + "//c"), ("truncated1", lambda b: b[:-1]),
    ("truncated_half", lambda b: b[:len(b) // 2]), ("lead_bracket", lambda b: "[" + b), ("wrapped", lambda b: "[" + b + "]"),
    ("quoted", lambda b: json.dumps(b)), ("single_quotes", lambda b: b.replace('"', "'")), ("no_quotes", lambda b: b.replace('"', "")),
    ("trailing_comma_inside", lambda b: b.replace("]", ",]", 1).replace("}", ",}", 1)), ("upper", lambda b: b.upper()),
    ("leading_plus", lambda b: "+" + b), ("nl_suffix", lambda b: b + "\n"), ("crlf_suffix", lambda b: b + "\r\n"),
    ("eof_1a", lambda b: b + "\x1a"), ("nul_inside", lambda b: b[:1] + "\x00" + b[1:]),
]


def deep(d, open_="[", close="]", inner=""):
    return open_ * d + inner + close * d


def corners(rng, shape):
    """(kind, text): each explicit corner placed (a) in the part the UDF reads, (b) in a part it
    does not, (c) as the whole document; plus whole-document wrappers of a well-typed base."""
    out = []
    base_read, base_unread = _bases(shape)
    for tok in VALUE_TOKENS:
        name = repr(tok)[:28]
        out.append((f"corner:root:{name}", tok))
        out.append((f"corner:read:{name}", base_read.replace("@", tok)))
        out.append((f"corner:unread:{name}", base_unread.replace("@", tok)))
    for d in DEPTHS:
        for nm, tok in (("arr", deep(d)), ("obj", deep(d, '{"a":', "}", "1")), ("arrstr", deep(d, inner='"x"'))):
            out.append((f"corner:deep_{nm}_root:{d}", tok))
            out.append((f"corner:deep_{nm}_read:{d}", base_read.replace("@", tok)))
            out.append((f"corner:deep_{nm}_unread:{d}", base_unread.replace("@", tok)))
    good = base_read.replace("@", '"A"')
    for nm, f in WRAPS:
        out.append((f"corner:wrap:{nm}", f(good)))
        out.append((f"corner:wrap:{nm}:typed", f(encode(rng, gen_typed(rng, shape)))))
    for t in ["", " ", "\n", "null", "true", "false", "0", "-1", "1.5", '""', '"a"', "[]", "{}", "[[]]", "[{}]", "[null]", '[""]',
              '{"":""}', '[" "]', "[[], []]", "[{}, {}]", '{"value":"a","value":"b"}', '{"value":"a","value":1}',
              '{"value":1,"value":"a"}', '[{"value":"a","value":"b"}]', '[{"value":1,"value":"a"}]', '[{"value":"a","value":1}]',
              '{"\\u0076alue":"x"}', '{"valu\\u0065":"x"}', '{"VALUE":"x"}', '{"value ":"x"}', '{" value":"x"}',
              '{"v\\u00e9":"x"}', '{"ve\\u0301":"x"}', '{"v\u00e9":"x"}', '{"ve\u0301":"x"}', '[{"v\\u00e9":"x"}]',
              '["b","a","c"]', '["B","a","C"]', '["\u00e9","e","f"]', '["a","a"]', '["a b","b a"]', '[["a","b"],["b","a"]]',
              '[["a"],["a"]]', '[[],[]]', '[["a",1]]', '[1,2,3]', '[3,1,2]', '[1,"a"]', '[true,false]', '[null,null]',
              '[1.0,1]', '[0,-0,0.0]', '["1",1]', '[[1],[1]]', '[{"a":1}]', '["a",["a"]]', '[["a"],"a"]', "[1e400]", "[NaN]",
              '["\\ud800"]', '["a\\u0000b"]', '["\\u00e9"]', '["\\u00c9"]', '["\u0130"]', '["I\u0307"]', '["\u03a3"]', '["A\u03a3"]',
              '["\u00df"]', '["\ufb01"]', '["\u01c5"]', '["ab  cd"]', '[" ab cd "]', '["ab\\tcd"]', '["ab\\ncd ef"]',
              '["ab\u00a0cd"]', '["\u00e9\u00e9 \u00e9\u00e9\u00e9"]', '["\U0001f600\U0001f600 \U0001f600\U0001f600\U0001f600"]']:
        out.append(("corner:lit:" + repr(t)[:30], t))
    return out


def _bases(shape):
    if shape == ("list", ("dict_str", ("str",))):
        return '[{"value":@,"k":"v"},{"value":"B"}]', '[{"value":"A","k":@},{"value":@},@]'
    if shape == ("dict_str", ("str",)):
        return '{"value":@,"k":"v"}', '{"value":"A","k":@}'
    if shape == ("list", ("str",)):
        return '[@,"b a"]', '["c d",@]'
    if shape == ("list", ("list", ("str",))):
        return '[[@,"b"],["a"]]', '[["a","b"],@]'
    return "@", "@"


# ----- mutation --------------------------------------------------------------------------------
_INSERT = list('[]{}",:\\ \n\t0123456789eE+-.tfnuNI/\'') + ["\x00", "\u00e9", "\ufeff", "\U0001f600", "\\u", "\\ud800", "NaN", ",,", "]]"]


def mutate(rng, text):
    for _ in range(rng.choice([1, 1, 1, 2, 3])):
        if not text:
            return rng.choice(_INSERT)
        i = rng.randrange(len(text))
        op = rng.randrange(7)
        if op == 0:
            text = text[:i] + text[i + 1:]
        elif op == 1:
            text = text[:i] + rng.choice(_INSERT) + text[i:]
        elif op == 2:
            text = text[:i] + rng.choice(_INSERT) + text[i + 1:]
        elif op == 3:
            text = text[:i]
        elif op == 4:
            j = rng.randrange(i, min(len(text), i + 12) + 1)
            text = text[:j] + text[i:j] + text[j:]
        elif op == 5 and i + 1 < len(text):
            text = text[:i] + text[i + 1] + text[i] + text[i + 2:]
        else:
            text = text[:i] + text[i].swapcase() + text[i + 1:]
    return text


NONJSON = ["", " ", "abc", "john smith", "[abc", "[1,2", "[", "]", "[]x", " [1]", "\n[1]", "[ 1 ]", "x[1]", "{", "}", "12", "-", "'[]'",
           "None", "nan", "[\u00e9]", "\u00e9", "\U0001f600", "[" * 50, "[" + "a" * 5000, "\x00", "[\x00]", "\ufeff[]", "[]\ufeff"]


def gen_doc(rng, shape):
    """(kind, text or None)"""
    rng.ascii_only = rng.random() < 0.5         # half the documents hold ASCII-only strings
    kind, text = _gen_doc(rng, shape)
    return (kind + ("_ascii" if rng.ascii_only and kind not in ("null", "nonjson") else ""), text)


def _gen_doc(rng, shape):
    r = rng.random()
    if r < 0.01:
        return "null", None
    if r < 0.27:
        return "typed", encode(rng, gen_typed(rng, shape))
    if r < 0.42:
        return "perturbed", encode(rng, perturb(rng, gen_typed(rng, shape)))
    if r < 0.50:
        return "perturbed_late", encode(rng, perturb(rng, gen_typed(rng, shape), late=True))
    if r < 0.60:
        return "any", encode(rng, gen_any(rng))
    if r < 0.95:
        v = gen_typed(rng, shape)
        if rng.random() < 0.4:
            v = perturb(rng, v)
        return "mutated", mutate(rng, encode(rng, v))
    return "nonjson", rng.choice(NONJSON) if rng.random() < 0.7 else mutate(rng, rng.choice(NONJSON))


def gen_key(rng, doc):
    r = rng.random()
    if r < 0.01:
        return None
    if r < 0.70:
        return "value"
    return rng.choice(KEYS + ["missing", "VALUE", "value ", "v", "\u00e9"])


def generate(shape, arg_kinds, n, seed):
    """Rows of (kind, args tuple). `shape`: a parsed json_shapes shape."""
    rng = random.Random(seed)
    rows = []
    two_docs = arg_kinds == ["doc", "doc"]

    def related(text):
        """A second document related to `text` (jaccard needs overlapping lists)."""
        try:
            v = json.loads(text)
        except Exception:
            return gen_doc(rng, shape)[1]
        if not isinstance(v, list) or rng.random() < 0.2:
            return gen_doc(rng, shape)[1]
        w = [x for x in v if rng.random() < 0.7] + [x for x in v if rng.random() < 0.2]
        w += json.loads(json.dumps(_plain(gen_typed(rng, shape)))) if rng.random() < 0.5 else []
        rng.shuffle(w)
        text = json.dumps(w, ensure_ascii=rng.random() < 0.5)
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:              # a lone surrogate (from an escape) cannot be stored raw
            text = json.dumps(w)
        return text

    def add(kind, text):
        if two_docs:
            other = text if rng.random() < 0.1 else related(text) if text is not None else gen_doc(rng, shape)[1]
            rows.append((kind, (text, other) if rng.random() < 0.5 else (other, text)))
        elif arg_kinds == ["doc", "key"]:
            # the explicit corners are written around the key "value"
            rows.append((kind, (text, "value" if kind.startswith("corner") and rng.random() < 0.9 else gen_key(rng, text))))
        else:
            rows.append((kind, (text,)))

    for kind, text in corners(rng, shape):
        add(kind, text)
    while len(rows) < n:
        add(*gen_doc(rng, shape))
    return rows


def _plain(v):
    if isinstance(v, Pairs):
        return {k: _plain(x) for k, x in v.pairs}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v
