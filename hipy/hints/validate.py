# ---------------------------------------------------------------------
# Hint validation: a predictor may answer with malformed or useless
# hints, so each is checked against the UDF's extracted features before compilation:
#
#   types     the UDF calls json.loads; each type parses (hipy/json_shapes.py's grammar);
#             at most the first MAX_TYPES distinct ones are kept
#   dumps     the UDF calls json.dumps; the type is one HiPy compiles json.dumps for
#   shapes    the argument is one of the UDF's string arguments; each shape is a fixed-width
#             regex (hipy/lib/shaped.py: no wildcards, alternation or repetition beyond {n}), so
#             its guard runs in constant time with SIMD instructions
#   hot_keys  the UDF has a constant set/dict it only reads; each key is a key of one, and its
#             share of the lookups is a number in [0, 1]
#
# A hint that fails is dropped (one bad shape or key does not take the others with it) and the
# reason recorded. What passes is still only a prediction: the guards check it at run time. A
# type the UDF's code cannot be compiled for is dropped later, when compiling it fails
# (hipy.speculative.compile_typed_multi).
# ---------------------------------------------------------------------
import numbers

MAX_TYPES = 3


def validate(features, raw):
    """(the hints that pass, [reason for each one dropped]) for the predictor's answer `raw`
    about the UDF whose features are `features`. The hints keep `raw`'s format."""
    hints, rejected = {}, []
    raw = dict(raw or {})
    if "type" in raw and "types" not in raw:        # (one type, written on its own)
        raw["types"] = [raw.pop("type")]
    for kind, value in raw.items():
        check = _CHECKS.get(kind)
        if check is None:
            rejected.append(f"{kind}: not a kind of hint")
            continue
        kept = check(features, value, rejected)
        if kept:
            hints[kind] = kept
    return hints, rejected


def _types(features, value, rejected):
    import hipy.json_shapes as json_shapes
    if not features.calls_to("json.loads"):
        rejected.append("types: the UDF does not call json.loads")
        return None
    out = []
    for t in [value] if isinstance(value, str) else list(value):
        if not isinstance(t, str):
            rejected.append(f"types: {t!r} is not a type")
            continue
        try:
            json_shapes.parse_shape(t)
        except json_shapes.ShapeError as e:
            rejected.append(f"types: {e}")
            continue
        if t in out:
            continue
        if len(out) == MAX_TYPES:
            rejected.append(f"types: {t!r} is beyond the top {MAX_TYPES}")
            continue
        out.append(t)
    return out


def _dumps(features, value, rejected):
    import hipy.speculative as speculative
    if not features.calls_to("json.dumps"):
        rejected.append("dumps: the UDF does not call json.dumps")
        return None
    if value not in speculative.DUMPS_TYPES:
        rejected.append(f"dumps: json.dumps of {value!r} is not compiled (only {sorted(speculative.DUMPS_TYPES)})")
        return None
    return value


def _shapes(features, value, rejected):
    import hipy.lib.shaped as shaped
    if not isinstance(value, dict):
        rejected.append("shapes: not a {argument: shape} mapping")
        return None
    out = {}
    for arg, regexes in value.items():
        if features.string_argument(arg) is None:
            rejected.append(f"shapes: {arg!r} is not a string argument of the UDF")
            continue
        single = isinstance(regexes, str)
        good = []
        for r in [regexes] if single else list(regexes):
            try:
                if not isinstance(r, str):
                    raise shaped.ShapeError(f"{r!r} is not a regex")
                shaped.parse_shape(r)
                good.append(r)
            except shaped.ShapeError as e:
                rejected.append(f"shapes: {arg}: {e}")
        if good:
            out[arg] = good[0] if single else good
    return out


def _hot_keys(features, value, rejected):
    tables = features.lookup_tables()
    if not tables:
        rejected.append("hot_keys: the UDF reads no constant set or dict")
        return None
    keys = set()
    for t in tables:
        keys.update(k for k in t.keys if isinstance(k, str))
    shares = isinstance(value, dict)
    out = {} if shares else []
    for k in value:
        if k not in keys:
            rejected.append(f"hot_keys: {k!r} is not a key of {', '.join(str(t.name) for t in tables)}")
            continue
        if shares:
            p = value[k]
            if isinstance(p, bool) or not isinstance(p, numbers.Real) or not 0 <= p <= 1:
                rejected.append(f"hot_keys: {k!r}'s share {p!r} is not a number in [0, 1]")
                continue
            out[k] = p
        elif k not in out:
            out.append(k)
    return out


_CHECKS = {"types": _types, "dumps": _dumps, "shapes": _shapes, "hot_keys": _hot_keys}
