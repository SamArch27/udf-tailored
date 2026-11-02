# Structure specialization (hipy/opt/structure_specialization.py): read-only constant dicts and
# sets with string keys become perfect hash tables built at compile time. Each test checks both
# that the table was (or was not) built, and that the compiled results equal CPython's.
import hipy
import hipy.compiler
import hipy.interpreter
import hipy.ir as ir
import hipy.opt.structure_specialization as ss
from hipy.test_utils import not_constant


def _tables(fn):
    """The perfect hash tables the compiled module ended up with, by kind."""
    module = hipy.compiler.compile(fn, fallback=False, debug=False)
    kinds = []
    for f in module.block.ops:
        for op in ss._all_ops(f.body):
            if isinstance(op, ir.Constant) and getattr(op.result.type, "phf", None) is not None:
                kinds.append(op.result.type.phf["kind"])
    return kinds


# --- converttoeuro (UDFBench U4): 12 keys of at most 3 bytes -> a packed table ----------------
def converttoeuro(x: float, y: str) -> float:
    euro_equals = {
        'EUR': 1.00, '': 1.00, 'NOK': 11.59, 'AUD': 1.63, 'CAD': 1.44, '$': 1.09,
        'USD': 1.09, 'GBP': 0.85, 'CHF': 0.98, 'ZAR': 20.41, 'SGD': 1.47, 'INR': 89.61,
    }
    if x is not None and y is not None:
        try:
            return float(x) / euro_equals[y]
        except:
            return 0.0
    else:
        return None


CURRENCIES = ["EUR", "", "NOK", "$", "INR", "usd", "EURO", "EU", "XXX", "€", "E\x00R", "NO", "NOKK"]
_converttoeuro = hipy.compiled_function(converttoeuro)


@hipy.compiled_function
def fn_converttoeuro():
    for y in ["EUR", "", "NOK", "$", "INR", "usd", "EURO", "EU", "XXX", "€", "E\x00R", "NO", "NOKK"]:
        print(_converttoeuro(not_constant(100.0), not_constant(y)))


def test_converttoeuro_packed():
    assert set(_tables(fn_converttoeuro)) == {"packed"}
    hipy.interpreter.check_prints(
        fn_converttoeuro, "\n" + "\n".join(str(converttoeuro(100.0, y)) for y in CURRENCIES) + "\n", debug=False)


# --- a larger, longer, non-ASCII key set -> the two-level hashed table ------------------------
WORDS = sorted({f"wörd{i}" for i in range(300)} | {"a", "", "a much longer key than seven bytes", "日本"})
PROBES = ["wörd0", "wörd299", "wörd300", "word0", "", "a", "b", "日本", "日", "a much longer key than seven bytes",
          "a much longer key than seven byte"]


def stop(w: str) -> bool:
    return w in _WORDS


_WORDS = frozenset(WORDS)
_stop = hipy.compiled_function(stop)


@hipy.compiled_function
def fn_stop():
    for w in ["wörd0", "wörd299", "wörd300", "word0", "", "a", "b", "日本", "日", "a much longer key than seven bytes",
              "a much longer key than seven byte"]:
        print(_stop(not_constant(w)))


def test_set_lines():
    # the one-cache-line table, including keys longer than 15 bytes (compared past the entry)
    assert set(_tables(fn_stop)) == {"lines"}
    hipy.interpreter.check_prints(fn_stop, "\n" + "\n".join(str(stop(w)) for w in PROBES) + "\n", debug=False)


def test_set_hashed():
    ss.LINES = False
    try:
        assert set(_tables(fn_stop)) == {"hashed"}
        hipy.interpreter.check_prints(fn_stop, "\n" + "\n".join(str(stop(w)) for w in PROBES) + "\n", debug=False)
    finally:
        ss.LINES = True


# --- not read-only: no table, same results as before ------------------------------------------
def lookup_then_iterate(k: str) -> str:
    d = {"a": "x", "b": "y"}
    out = d.get(k, "?") if k in d else "?"
    for key in d:
        out = out + key
    return out


_lookup_then_iterate = hipy.compiled_function(lookup_then_iterate)


@hipy.compiled_function
def fn_iterated():
    for k in ["a", "b", "c"]:
        print(_lookup_then_iterate(not_constant(k)))


def test_iterated_dict_keeps_hash_map():
    assert _tables(fn_iterated) == []
    hipy.interpreter.check_prints(
        fn_iterated, "\n" + "\n".join(lookup_then_iterate(k) for k in "abc") + "\n", debug=False)


# --- the table builders themselves -------------------------------------------------------------
def test_builders_are_perfect():
    keys = [w.encode() for w in ("EUR", "", "NOK", "AUD", "CAD", "$", "USD", "GBP", "CHF", "ZAR", "SGD", "INR")]
    m, bits = ss.build_packed(keys)
    assert len({((ss.pack7(k) * m) & ss._MASK) >> (64 - bits) for k in keys}) == len(keys)
    many = [f"key{i}".encode() for i in range(5000)]
    bucket_bits, slot_bits, pilots, slot_of = ss.build_hashed(many)
    assert len(set(slot_of)) == len(many) and max(slot_of) < (1 << slot_bits)


def test_lines_builder():
    many = [f"word{i}".encode() for i in range(5000)] + [b"", b"x" * 40, b"x" * 41, b"y" * 15 + b"a", b"y" * 15 + b"b"]
    bucket_bits, nlines, pilots, entry_of = ss.build_lines(many)
    assert len(set(entry_of)) == len(many) and max(entry_of) < 4 * nlines
    for k, e in zip(many, entry_of):     # every key sits in the line its hash and pilot pick
        h = ss.line_hash(ss.probe16(k))
        b = h >> (64 - bucket_bits) if bucket_bits else 0
        assert (ss.line_place(h, pilots[b]) * nlines) >> 64 == e // 4
    assert len(many) / (4 * nlines) > 0.7          # lines mostly full
