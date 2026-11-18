# Two rewrites that change how a constant table is probed, checked against Python. The UDFs are
# compiled as the DuckDB extension compiles them (a CPython fallback, so s[i] / s[a:b] count
# characters -- the form peepholes._fuse_lower_first rewrites):
#   * peepholes._fuse_lower_first: s[0].lower() + s[a:b], only looked up -> a view of s itself
#     when its first character is an ASCII non-capital and a is 1, a local buffer otherwise;
#   * structure_specialization's two-tier tables: predicted hot keys (HOT_KEYS) in a small table
#     probed first, every other key behind it -- right or wrong, the answers are Python's.
from hipy.function import HLCFunction
from hipy.opt import structure_specialization
from hipy.test_utils import observe_typed_fn, FALLBACK

STOP = frozenset({"the", "of", "and", "a", "in", "über", "élan", "x", "long-stop-word-of-many-bytes", "ß"})

WORDS = ["The", "the", "Of", "OF", "and", "A", "a", "In", "Über", "über", "Élan", "élan", "X", "x",
         "Long-stop-word-of-many-bytes", "long-stop-word-of-many-bytes", "ß", "İn", "zebra", "Zebra",
         "q", "Q", "ab", "日本", "", "USD", "EUR", "usd", "JPY", "$"]


def lower_first(k: str) -> str:
    if k == "":
        return "empty"
    r1 = k[0].lower() + k[1:] in STOP
    r2 = k[0].lower() + k[2:] in STOP           # (a != 1: never a view of k)
    r3 = k[0].lower() + k[1:3] not in STOP
    return str(r1) + " " + str(r2) + " " + str(r3)


def tiers(k: str) -> str:
    rates = {"EUR": 1.0, "USD": 1.09, "GBP": 0.85, "$": 1.09, "NOK": 11.59, "": 1.0, "CHF": 0.98}
    r = 0.0
    if k in rates:
        r = 100.0 / rates[k]
    return str(k in STOP) + " " + str(k not in STOP) + " " + str(k in rates) + " " + str(r)


def _check(udf, hot=()):
    fn = HLCFunction(udf)
    fn.python_fallback = udf
    structure_specialization.HOT_KEYS = frozenset(k.encode() for k in hot)
    try:
        got = observe_typed_fn(fn, [(w,) for w in WORDS])
    finally:
        structure_specialization.HOT_KEYS = frozenset()
    want = [str(udf(w)) for w in WORDS]
    bad = [(w, g, x) for w, g, x in zip(WORDS, got, want) if g != x and g != FALLBACK]
    assert not bad, bad
    # (non-ASCII text may be handed to CPython, but the ASCII words must be compiled answers)
    assert all(g != FALLBACK for w, g in zip(WORDS, got) if w.isascii()), got


def test_lower_first():
    _check(lower_first)


def test_tiers_right_hint():
    _check(tiers, ["the", "of", "and", "a", "in", "EUR", "USD", "GBP", "$"])


def test_tiers_wrong_hint():
    # hot keys that are mostly not in the tables, or long, or non-ASCII: still Python's answers
    _check(tiers, ["zebra", "über", "élan", "long-stop-word-of-many-bytes", "ß", "JPY", "NOK", "CHF", ""])


def test_tiers_lower_first_together():
    _check(lower_first, ["the", "of", "and", "a", "in"])


# --- batched lookups (stream_producers.batch_filter_joins, builtin::string::filter_join_lookup) ---
BIG_STOP = frozenset(["the", "of", "and", "a", "in", "to", "is", "für", "über", "élan", "ß", "long-stop-word-of-many-bytes",
                      "veröffentlichte", "veröffentlicher"] + [f"stop{i}" for i in range(400)])
TEXTS = ["The cat and the dog", "", "  double  spaces  and  the  end ", "Über über Élan élan ß İn",
         " ".join(f"word{i} the stop{i} Of" for i in range(40)),          # (many words: several batches)
         "long-stop-word-of-many-bytes Long-stop-word-of-many-bytes veröffentlichte veröffentlichten",
         "a", "A", "the", "x" * 70 + " the " + "y" * 9, "日本 の the", "\tthe\t of", "stop1 stop399 stop400"]


def filter_lower_first(words: str) -> str:
    return ' '.join([k for k in words.split(' ') if k != '' and k[0].lower() + k[1:] not in BIG_STOP])


def filter_plain(words: str) -> str:
    return ' '.join([k for k in words.split(' ') if k in BIG_STOP])


def _check_batched(udf, hot=(), disabled=()):
    import hipy.opt
    saved = set(hipy.opt.DISABLED)
    hipy.opt.DISABLED.update(disabled)
    fn = HLCFunction(udf)
    fn.python_fallback = udf
    structure_specialization.HOT_KEYS = frozenset(k.encode() for k in hot)
    try:
        got = observe_typed_fn(fn, [(t,) for t in TEXTS])
    finally:
        structure_specialization.HOT_KEYS = frozenset()
        hipy.opt.DISABLED.clear()
        hipy.opt.DISABLED.update(saved)
    want = [str(udf(t)) for t in TEXTS]
    bad = [(t, g, x) for t, g, x in zip(TEXTS, got, want) if g != x and g != FALLBACK]
    assert not bad, bad
    assert all(g != FALLBACK for t, g in zip(TEXTS, got) if t.isascii()), got


def test_batched_lower_first_hot():
    _check_batched(filter_lower_first, ["the", "of", "and", "a", "in", "to", "is"])


def test_batched_lower_first_wrong_hot():
    _check_batched(filter_lower_first, ["zebra", "für", "über", "ß", "stop1", "x"])


def test_batched_lower_first_no_hot():
    _check_batched(filter_lower_first)


def test_batched_without_bloom_or_batching():
    _check_batched(filter_lower_first, ["the", "of"], disabled=("bloom",))
    _check_batched(filter_lower_first, ["the", "of"], disabled=("batching",))


def test_batched_plain_key_keep_hits():
    _check_batched(filter_plain, ["the", "of", "a"])


# --- the hot-tier cost model (structure_specialization.choose_hot), with fixed costs ---
def _choose(hot, keys, batched, costs):
    from hipy.opt import lookup_costs
    saved = lookup_costs._costs
    lookup_costs._costs = costs
    structure_specialization.HOT_KEYS = {k.encode(): p for k, p in hot.items()}
    try:
        return [keys[i] for i in structure_specialization.choose_hot([k.encode() for k in keys], batched)]
    finally:
        structure_specialization.HOT_KEYS = frozenset()
        lookup_costs._costs = saved


_FLAT = {"hot_simd": {b: 0.5 for b in range(3, 16)}, "hot_scalar": {b: 2.0 for b in range(3, 16)},
         "hashset": {16: 12.0, 65536: 12.0}}
_LONG = [f"longer-key-{i}" for i in range(500)]       # (more than 7 bytes: the table behind is a hash set)


def test_cost_model_takes_every_key_that_pays():
    # a flat hot-tier cost: every hinted key with a share pays, those of more than 7 bytes cannot be in it
    hot = {"the": 0.06, "of": 0.04, "and": 0.03, "a": 0.02, "between": 0.002, "longer-key-0": 0.05}
    got = _choose(hot, ["the", "of", "and", "a", "between"] + _LONG, True, _FLAT)
    assert got == ["the", "of", "and", "a", "between"], got


def test_cost_model_stops_at_a_cost_step():
    # the hot tier's probe gets dearer past 2^6 slots: the keys past that step share too little to pay for it
    costs = dict(_FLAT, hot_simd={b: (0.5 if b <= 6 else 3.0) for b in range(3, 16)})
    hot = {f"k{i}": (0.2 if i < 4 else 0.001) for i in range(40)}
    got = _choose(hot, list(hot) + _LONG, True, costs)
    assert len(got) == 16 and got[:4] == ["k0", "k1", "k2", "k3"], got     # (16 keys: 2^(4+2) slots)


def test_cost_model_no_tier_when_it_does_not_pay():
    # converttoeuro's case: the whole table is a PackedTable already, as cheap as a hot tier
    eu = ["EUR", "", "NOK", "AUD", "CAD", "$", "USD", "GBP", "CHF", "ZAR", "SGD", "INR"]
    assert _choose({"EUR": 0.45, "USD": 0.35, "GBP": 0.08, "$": 0.04}, eu, False, _FLAT) == []
    # tiny shares in front of a hash set: 0.01 * 12 ns saved < 0.5 ns paid
    assert _choose({"the": 0.005, "of": 0.005}, ["the", "of"] + _LONG, True, _FLAT) == []


# --- the progressive measurement's switches: ordinary hash-set tables (and tiers), scalar Bloom ---
def _check_disabled(udf, hot, disabled):
    import hipy.opt
    saved = set(hipy.opt.DISABLED)
    hipy.opt.DISABLED.update(disabled)
    try:
        _check(udf, hot)
    finally:
        hipy.opt.DISABLED.clear()
        hipy.opt.DISABLED.update(saved)


def test_hash_set_tables_and_tiers():
    _check_disabled(tiers, ["the", "of", "and", "a", "in", "EUR", "USD", "GBP", "$"], ("perfect_hash",))
    _check_disabled(lower_first, ["the", "of", "and", "a", "in"], ("perfect_hash",))


def test_batched_hash_set_tiers_and_scalar_bloom():
    _check_batched(filter_lower_first, ["the", "of", "and", "a", "in"], disabled=("perfect_hash",))
    _check_batched(filter_lower_first, ["the", "of", "and", "a", "in"], disabled=("perfect_hash", "batching", "bloom"))
    _check_batched(filter_lower_first, ["the", "of", "and", "a", "in"], disabled=("batching",))   # (Bloom, one key at a time)
    _check_batched(filter_plain, ["the", "of", "a"], disabled=("perfect_hash", "batching"))
