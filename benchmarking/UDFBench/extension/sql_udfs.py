# ---------------------------------------------------------------------
# UDFs translated into DuckDB SQL: the "inlined SQL" variant of the scans and the queries.
#
# Every UDF the extension compiles has one. KIND says how close each is to the Python UDF:
#   exact   its result on every input -- Python's semantics, not only on UDFBench's data:
#           Python's int(), str.lower(), str.split() and re's Unicode \d, \w and \b are spelled
#           out from Python's own Unicode tables (each with a fast path giving the same result),
#           json.dumps' escaping (ensure_ascii) character by character, the Porter2 stemmer step
#           by step (stem), Counter + heapq.nlargest's order (frequentterms).
#   json    exact on JSON holding strings or lists of strings, objects and JSON strings, and on
#           invalid text; DuckDB's JSON functions accept text Python's json rejects ('[1,]') and
#           the other way round, and write other values (numbers, true) their own way.
#   random  addnoise: Python's random numbers cannot be reproduced in SQL; DuckDB's random() in
#           the same Box-Muller transform as random.gauss -- the same distribution, other numbers.
#           Its results are not compared with CPython's.
#
# install(con, udfbench) creates the translations as macros hipy_sql.main.<name>_sql(...) in an
# in-memory database attached for them, with filterstopwords' stopwords as hipy_sql.main.stopwords:
# every connection to the database sees them, as UDFBench's Python aggregates and table functions
# need -- they run their SQL argument on a cursor of their own, a separate connection. A query's
# inlined variant calls them in place of its UDFs (run_queries.py, variant "sql"), and a scan
# calls them on the UDF's input (scan_udfs.py). `python sql_udfs.py` prints them.
#
# Some are relational inside: stem, frequentterms and filterstopwords unnest the words of their
# argument into rows in a correlated subquery (DuckDB decorrelates it into joins), which is far
# faster than the same steps as nested lambdas over each word.
# ---------------------------------------------------------------------
import unicodedata

_ALL = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]


def _ranges(cps):
    cps = sorted(cps)
    out, start, prev = [], cps[0], cps[0]
    for c in cps[1:]:
        if c != prev + 1:
            out.append((start, prev))
            start = c
        prev = c
    out.append((start, prev))
    return out


def _cls(cps, negate=False):
    """An RE2 character class of these code points."""
    return "[" + ("^" if negate else "") + "".join(
        f"\\x{{{a:X}}}" if a == b else f"\\x{{{a:X}}}-\\x{{{b:X}}}" for a, b in _ranges(cps)) + "]"


def _lit(s):
    return "'" + s.replace("'", "''") + "'"


# int(): Python strips str.isspace() characters, then takes an optional sign and decimal digits of
# any script (str.isdecimal()), with single underscores allowed between digits
_SPACE = [cp for cp in _ALL if chr(cp).isspace()]
_DIGITS = [cp for cp in _ALL if chr(cp).isdecimal()]
_WS, _ND = _cls(_SPACE), _cls(_DIGITS)
_DIGIT_FROM = "".join(chr(cp) for cp in _DIGITS if not 0x30 <= cp <= 0x39)
_DIGIT_TO = "".join(str(int(chr(cp))) for cp in _DIGITS if not 0x30 <= cp <= 0x39)


def py_int(x, on_error, as_type="BIGINT"):
    """Python's int(x) for a VARCHAR expression, as BIGINT (NULL past its range: a UDF declared to
    return BIGINT cannot return such an int to DuckDB either, the query fails) or as DOUBLE
    (Python's float() of the int: both round to nearest); `on_error` where int() raises."""
    s = f"regexp_replace({x}, '^{_WS}+|{_WS}+$', '', 'g')"
    general = (f"CASE WHEN regexp_full_match({s}, '[+-]?{_ND}+(_{_ND}+)*') "
               f"THEN TRY_CAST(replace(translate({s}, {_lit(_DIGIT_FROM)}, {_lit(_DIGIT_TO)}), '_', '') AS {as_type}) "
               f"ELSE {on_error} END")
    # (fast path: an optional minus and at most 18 ASCII digits, which int() and the cast read alike)
    return f"(CASE WHEN regexp_full_match({x}, '-?[0-9]{{1,18}}') THEN CAST({x} AS {as_type}) ELSE {general} END)"


# str.lower(): DuckDB's lower() is Python's except for U+0130 (İ -> i + combining dot) and the
# final sigma (Σ -> ς after a cased letter, case-ignorable characters between, and not before
# one, case-ignorable characters between)
_IGNORABLE = sorted({cp for cp in _ALL if unicodedata.category(chr(cp)) in {"Mn", "Me", "Cf", "Lm", "Sk"}} |
                    {0x27, 0x2E, 0x3A, 0xB7, 0x387, 0x55F, 0x5F4, 0x2018, 0x2019, 0x2024, 0x2027, 0xFE13, 0xFE52,
                     0xFE55, 0xFF07, 0xFF0E, 0xFF1A})
_CASED = [cp for cp in _ALL if chr(cp).islower() or chr(cp).isupper() or chr(cp).istitle()]
_CASED_CLS, _IGN_CLS = _cls(_CASED), _cls(_IGNORABLE)
_NEITHER_CLS = _cls(sorted(set(_CASED) | set(_IGNORABLE)), negate=True)


def py_lower(x):
    sigma = (f"regexp_replace({x}, '({_CASED_CLS}{_IGN_CLS}*)Σ({_IGN_CLS}*)($|{_NEITHER_CLS})', "
             f"'\\1ς\\2\\3', 'g')")
    return f"(CASE WHEN contains({x}, 'Σ') THEN lower(replace({sigma}, 'İ', 'i̇')) ELSE lower(replace({x}, 'İ', 'i̇')) END)"


_EMPTY = "a0 IS NULL OR a0 = ''"
_FIRST = "strpos(a0, '-')"                                       # (1-based; 0: none)
_LAST = "(length(a0) - strpos(reverse(a0), '-') + 1)"            # (1-based, when there is one)
_YEAR = f"CASE WHEN {_FIRST} = 0 THEN substring(a0, 1, length(a0) - 1) ELSE substring(a0, 1, {_FIRST} - 1) END"
_MONTH = (f"CASE WHEN {_FIRST} = 0 THEN substring(a0, 1, length(a0) - 1) "
          f"ELSE substring(a0, {_FIRST} + 1, greatest(0, {_LAST} - {_FIRST} - 1)) END")
_DAY = f"substring(a0, CASE WHEN {_FIRST} = 0 THEN 1 ELSE {_LAST} + 1 END)"
_RATES = {'EUR': 1.00, '': 1.00, 'NOK': 11.59, 'AUD': 1.63, 'CAD': 1.44, '$': 1.09, 'USD': 1.09, 'GBP': 0.85,
          'CHF': 0.98, 'ZAR': 20.41, 'SGD': 1.47, 'INR': 89.61}
_RATE = "CASE a1 " + " ".join(f"WHEN {_lit(k)} THEN {v!r}::DOUBLE" for k, v in _RATES.items()) + " END"
_FIELDS = ("year", "month", "day")

def _fromdate():
    """extractfromdate, as UDFBench registers it: a NULL date gives a struct of NULLs (its batch
    loop skips invalid rows); otherwise -1 for all three if any of the int()s fails."""
    y, m, d = (py_int(e, "NULL", "DOUBLE") for e in (_YEAR, _MONTH, _DAY))
    return ("CASE WHEN a0 IS NULL THEN struct_pack(year := NULL::DOUBLE, month := NULL::DOUBLE, day := NULL::DOUBLE) "
            f"WHEN {y} IS NULL OR {m} IS NULL OR {d} IS NULL "
            "THEN struct_pack(year := -1.0::DOUBLE, month := -1.0::DOUBLE, day := -1.0::DOUBLE) "
            f"ELSE struct_pack(year := ({y})::DOUBLE, month := ({m})::DOUBLE, day := ({d})::DOUBLE) END")


# name -> (parameters, SQL expression over them)
MACROS = {
    "extractyear": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE {py_int(_YEAR, '-1')} END"),
    "extractmonth": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE {py_int(_MONTH, '-1')} END"),
    "extractday": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE {py_int(_DAY, '-1')} END"),
    # (str(arg) first: None is 'None', which no int() accepts; any of the three failing gives -1s)
    "extractfromdate": ("a0", _fromdate()),
    "cleandate": ("a0", f"CASE WHEN {_EMPTY} THEN NULL "
                        "WHEN contains(a0, '-') THEN (CASE length(a0) - length(replace(a0, '-', '')) "
                        "WHEN 1 THEN replace(a0, '-', '/') || '/01' WHEN 2 THEN replace(a0, '-', '/') END) "
                        "WHEN contains(a0, '/') THEN (CASE length(a0) - length(replace(a0, '/', '')) "
                        "WHEN 1 THEN a0 || '/01' WHEN 2 THEN replace(a0, '/', '-') END) END"),
    "extractclass": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE string_split(a0, '::')[2] END"),
    "extractfunder": ("a0", f"CASE WHEN {_EMPTY} THEN NULL WHEN contains(a0, '::') THEN string_split(a0, '::')[1] END"),
    "extractid": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE string_split(a0, '::')[3] END"),
    "extractcode": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE string_split(a0, '::')[3] END"),
    "lowerize": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE {py_lower('a0')} END"),
    "log_10": ("a0", "CASE WHEN a0 > 0 OR isnan(a0) THEN log10(a0) ELSE 0.0 END"),
    "converttoeuro": ("a0, a1", f"CASE WHEN a0 IS NULL OR a1 IS NULL THEN NULL "
                                f"ELSE coalesce(a0::DOUBLE / ({_RATE}), 0.0) END"),
    "jsoncount": ("a0", f"CASE WHEN {_EMPTY} THEN NULL WHEN a0[1] = '[' THEN try(json_array_length(a0)) ELSE 1 END"),
    "jsonparse_q14": ("a0, a1", "NULL"),   # (set below, with _get_last)
}

# ---- building blocks for the rest ----------------------------------------------------------
def let(expr, var, body):
    """`body` with `var` bound to `expr`, evaluated once (a one-element list_transform): a value
    used many times without repeating its expression -- macros expand textually, so nesting them
    would otherwise grow the expression exponentially."""
    return f"(list_transform([{expr}], lambda {var}: {body})[1])"


def ws_split(x):
    r"""Python's x.split(): runs of str.isspace() characters, none at either end, [] for ''."""
    return (f"(CASE WHEN regexp_full_match({x}, '{_WS}*') THEN []::VARCHAR[] "
            f"ELSE regexp_split_to_array(regexp_replace({x}, '^{_WS}+|{_WS}+$', '', 'g'), '{_WS}+') END)")


def json_esc(x):
    r"""The inside of json.dumps(x) for a string x (ensure_ascii: every character outside ' '..'~'
    escaped, \b \f \n \r \t short, the rest \uXXXX, astral characters as surrogate pairs)."""
    one = ("(CASE _c WHEN '\"' THEN '\\\"' WHEN '\\' THEN '\\\\' WHEN chr(8) THEN '\\b' WHEN chr(12) THEN '\\f' "
           "WHEN chr(10) THEN '\\n' WHEN chr(13) THEN '\\r' WHEN chr(9) THEN '\\t' "
           "ELSE (CASE WHEN unicode(_c) BETWEEN 32 AND 126 THEN _c WHEN unicode(_c) < 65536 THEN printf('\\u%04x', unicode(_c)) "
           "ELSE printf('\\u%04x\\u%04x', 55296 + ((unicode(_c) - 65536) >> 10), 56320 + ((unicode(_c) - 65536) & 1023)) END) END)")
    return (f"(CASE WHEN regexp_full_match({x}, '[ !#-\\[\\]-~]*') THEN {x} "
            f"ELSE array_to_string(list_transform(string_split({x}, ''), lambda _c: {one}), '') END)")


def dumps_strs(lst):
    """json.dumps of a list of strings."""
    return f"('[' || array_to_string(list_transform({lst}, lambda _s: '\"' || {json_esc('_s')} || '\"'), ', ') || ']')"


def _chars(x):
    """Python's iteration of a string: its characters ([] for '')."""
    return f"(CASE WHEN {x} = '' THEN []::VARCHAR[] ELSE string_split({x}, '') END)"


def _valid(x):
    return f"coalesce(try(json_valid({x})), false)"


def _j(x):
    """x as JSON, NULL where it is not valid JSON (or NULL): every JSON function after it then
    gives NULL instead of an error -- DuckDB evaluates a constant argument's branches up front."""
    return f"try(CAST(CAST({x} AS VARCHAR) AS JSON))"


def str_items(x):
    """What Python's iteration of json.loads(x) yields, for valid JSON x, when it yields only
    strings: an array's elements, an object's keys (each once, first position), a string's
    characters; NULL when it yields anything else (an array with a non-string element) or
    nothing iterable (a number, true, null)."""
    x = _j(x)
    return (f"(CASE try(json_type({x})) "
            f"WHEN 'ARRAY' THEN {let(f'CAST(json_extract({x}, ' + chr(39) + '$[*]' + chr(39) + ') AS JSON[])', '_es', "(CASE WHEN len(list_filter(_es, lambda _e: json_type(_e) <> 'VARCHAR')) = 0 THEN list_transform(_es, lambda _e: json_extract_string(_e, '$')) END)")} "
            f"WHEN 'OBJECT' THEN {let(f'CAST(json_keys({x}) AS VARCHAR[])', '_ks', 'list_filter(_ks, lambda _k, _i: list_position(_ks, _k) = _i)')} "
            f"WHEN 'VARCHAR' THEN {_chars(f'json_extract_string({x}, ' + chr(39) + '$' + chr(39) + ')')} END)")


def strlist_items(x):
    """For valid JSON x that is an array of arrays of strings: those lists; else NULL."""
    x = _j(x)
    return (f"(CASE WHEN try(json_type({x})) = 'ARRAY' THEN "
            + let(f"CAST(json_extract({x}, '$[*]') AS JSON[])", "_es",
                  "(CASE WHEN len(list_filter(_es, lambda _e: json_type(_e) <> 'ARRAY' OR "
                  "len(list_filter(json_extract(_e, '$[*]'), lambda _f: json_type(_f) <> 'VARCHAR')) > 0)) = 0 "
                  "THEN list_transform(_es, lambda _e: list_transform(json_extract(_e, '$[*]'), "
                  "lambda _f: json_extract_string(_f, '$'))) END)") + " END)")


def item_texts(x):
    """json.dumps of each item of Python's iteration of json.loads(x) (strings; lists of strings;
    any other value as DuckDB writes it -- not always Python's text)."""
    one = ("(CASE json_type(_e) WHEN 'VARCHAR' THEN '\"' || " + json_esc("json_extract_string(_e, '$')") + " || '\"' "
           "WHEN 'ARRAY' THEN (CASE WHEN len(list_filter(json_extract(_e, '$[*]'), lambda _f: json_type(_f) <> 'VARCHAR')) = 0 "
           "THEN " + dumps_strs("list_transform(json_extract(_e, '$[*]'), lambda _f: json_extract_string(_f, '$'))") +
           " ELSE _e::VARCHAR END) ELSE _e::VARCHAR END)")
    x = _j(x)
    return (f"(CASE try(json_type({x})) WHEN 'ARRAY' THEN list_transform(CAST(json_extract({x}, '$[*]') AS JSON[]), lambda _e: {one}) "
            f"WHEN 'OBJECT' THEN list_transform({str_items(x)}, lambda _s: '\"' || {json_esc('_s')} || '\"') "
            f"WHEN 'VARCHAR' THEN list_transform({str_items(x)}, lambda _s: '\"' || {json_esc('_s')} || '\"') END)")


def _sortname(n):
    return f"array_to_string(list_sort(string_split({n}, ' ')), ' ')"


def _removeshort(n):
    return f"array_to_string(list_filter(string_split({n}, ' '), lambda _t: length(_t) > 2), ' ')"


# Python's re module, str patterns: \d is a Unicode decimal digit (category Nd), \w a character
# for which str.isalnum() holds, or '_'
_RE_D = [cp for cp in _ALL if unicodedata.category(chr(cp)) == "Nd"]
_RE_W = [cp for cp in _ALL if chr(cp).isalnum() or chr(cp) == "_"]
_W_CLS, _NW_CLS, _D_CLS = _cls(_RE_W), _cls(_RE_W, negate=True), _cls(_RE_D)
_DD = _D_CLS[:-1] + ".]"                  # [\d.]
_SENT = "chr(1)"


def _keywords():
    r"""re.findall(r'([\d.]+\b|\w+)', input), '.' dropped, joined. RE2 has no \b: a sentinel
    (chr(1), any of the input's own first turned into chr(2) -- neither can be part of a token)
    goes at every \b position -- between a word and a non-word character, either way round, and
    at the end after a word character -- and the first alternative becomes "a [\d.] run (the
    sentinels between its characters skipped) ending at a sentinel"; leftmost-first and greedy,
    RE2 then finds the same matches as Python's backtracking."""
    s1 = "replace(a0, chr(1), chr(2))"
    s2 = f"regexp_replace({s1}, '({_W_CLS})({_NW_CLS})', '\\1' || chr(1) || '\\2', 'g')"
    s3 = f"regexp_replace({s2}, '({_NW_CLS})({_W_CLS})', '\\1' || chr(1) || '\\2', 'g')"
    s4 = f"regexp_replace({s3}, '({_W_CLS})$', '\\1' || chr(1))"
    pat = f"'(?:{_DD}' || chr(1) || '?)*{_DD}' || chr(1) || '|{_W_CLS}+'"
    toks = f"list_transform(regexp_extract_all({s4}, {pat}, 0), lambda _t: replace(_t, chr(1), ''))"
    return (f"CASE WHEN a0 IS NULL OR a0 = '' THEN NULL "
            f"ELSE array_to_string(list_filter({toks}, lambda _t: _t <> '.'), ' ') END")


def _frequentterms():
    """Counter(word.lower() for word in input.split()), heapq.nlargest(N, ..., key=count): by
    count, highest first, ties in order of first appearance (nlargest is stable)."""
    low = f"list_transform({ws_split('a0')}, lambda _w: {py_lower('_w')})"
    body = let(low, "_low", let("list_filter(_low, lambda _x, _i: list_position(_low, _x) = _i)", "_keys",
               "list_sort(list_transform(_keys, lambda _k, _i: struct_pack(c := -len(list_filter(_low, lambda _y: _y = _k)), "
               "p := _i, w := _k)))"))
    return (f"CASE WHEN a0 IS NULL OR a0 = '' THEN NULL WHEN a1 IS NULL THEN '' WHEN a1 <= 0 THEN '' "
            f"ELSE array_to_string(list_transform(list_slice({body}, 1, a1), lambda _e: _e.w), ' ') END")


# ---- Porter2 (stem) ---------------------------------------------------------------------------
def _ends(x, suf):
    return f"suffix({x}, {_lit(suf)})"


def _cut(x, n):
    return f"left({x}, length({x}) - {n})"


_R = "'^[^aeiouy]*[aeiouy]+[^aeiouy]'"


def _r1(x):
    return (f"(CASE WHEN starts_with({x}, 'gener') OR starts_with({x}, 'arsen') THEN 5 WHEN starts_with({x}, 'commun') THEN 6 "
            f"WHEN regexp_matches({x}, {_R}) THEN length(regexp_extract({x}, {_R})) ELSE length({x}) END)")


def _r2(x, r1):
    return let(f"substring({x}, {r1} + 1)", "_sub",
               f"(CASE WHEN regexp_matches(_sub, {_R}) THEN {r1} + length(regexp_extract(_sub, {_R})) ELSE length({x}) END)")


def _ewss(x):
    return (f"((length({x}) = 2 AND regexp_full_match({x}, '[aeiouy][^aeiouy]')) OR "
            f"regexp_matches({x}, '^.*[^aeiouy][aeiouy][^aeiouywxY]$'))")


def _step1b_helper(p):
    doubles = " OR ".join(_ends(p, d) for d in ("bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt"))
    return (f"(CASE WHEN {_ends(p, 'at')} OR {_ends(p, 'bl')} OR {_ends(p, 'iz')} THEN {p} || 'e' "
            f"WHEN {doubles} THEN {_cut(p, 1)} WHEN {_ewss(p)} AND {_r1(p)} = length({p}) THEN {p} || 'e' ELSE {p} END)")


def _step1b(x, r1):
    out = (f"(CASE WHEN {_ends(x, 'eedly')} THEN (CASE WHEN length({x}) - 5 >= {r1} THEN {_cut(x, 3)} ELSE {x} END) "
           f"WHEN {_ends(x, 'eed')} THEN (CASE WHEN length({x}) - 3 >= {r1} THEN {_cut(x, 1)} ELSE {x} END) ")
    for suf in ("ed", "edly", "ing", "ingly"):
        out += (f"WHEN {_ends(x, suf)} THEN " +
                let(_cut(x, len(suf)), "_p", f"(CASE WHEN regexp_matches(_p, '[aeiouy]') THEN {_step1b_helper('_p')} ELSE {x} END)") + " ")
    return out + f"ELSE {x} END)"


_S2 = (('ization', 'ize', []), ('ational', 'ate', []), ('fulness', 'ful', []), ('ousness', 'ous', []),
       ('iveness', 'ive', []), ('tional', 'tion', []), ('biliti', 'ble', []), ('lessli', 'less', []),
       ('entli', 'ent', []), ('ation', 'ate', []), ('alism', 'al', []), ('aliti', 'al', []), ('ousli', 'ous', []),
       ('iviti', 'ive', []), ('fulli', 'ful', []), ('enci', 'ence', []), ('anci', 'ance', []), ('abli', 'able', []),
       ('izer', 'ize', []), ('ator', 'ate', []), ('alli', 'al', []), ('bli', 'ble', []), ('ogi', 'og', ['l']),
       ('li', '', ['c', 'd', 'e', 'g', 'h', 'k', 'm', 'n', 'r', 't']))
_S3 = (('ational', 'ate', False), ('tional', 'tion', False), ('alize', 'al', False), ('icate', 'ic', False),
       ('iciti', 'ic', False), ('ative', '', True), ('ical', 'ic', False), ('ness', '', False), ('ful', '', False))
_S4 = ('al', 'ance', 'ence', 'er', 'ic', 'able', 'ible', 'ant', 'ement', 'ment', 'ent', 'ism', 'ate', 'iti', 'ous',
       'ive', 'ize')
_EXCEPTIONAL = {'skis': 'ski', 'skies': 'sky', 'dying': 'die', 'lying': 'lie', 'tying': 'tie', 'idly': 'idl',
                'gently': 'gentl', 'ugly': 'ugli', 'early': 'earli', 'only': 'onli', 'singly': 'singl', 'sky': 'sky',
                'news': 'news', 'howe': 'howe', 'atlas': 'atlas', 'cosmos': 'cosmos', 'bias': 'bias', 'andes': 'andes'}
_EARLY = ('inning', 'outing', 'canning', 'herring', 'earring', 'proceed', 'exceed', 'succeed')


def _step2(x, r1):
    out = "(CASE "
    for end, repl, prev in _S2:
        n = len(end)
        cond = f"length({x}) - {n} >= {r1}"
        if prev:
            cond += " AND (" + " OR ".join(_ends(_cut(x, n), p_) for p_ in prev) + ")"
        out += f"WHEN {_ends(x, end)} THEN (CASE WHEN {cond} THEN {_cut(x, n)} || {_lit(repl)} ELSE {x} END) "
    return out + f"ELSE {x} END)"


def _step3(x, r1, r2):
    out = "(CASE "
    for end, repl, need_r2 in _S3:
        n = len(end)
        cond = f"length({x}) - {n} >= {r1}" + (f" AND length({x}) - {n} >= {r2}" if need_r2 else "")
        out += f"WHEN {_ends(x, end)} THEN (CASE WHEN {cond} THEN {_cut(x, n)} || {_lit(repl)} ELSE {x} END) "
    return out + f"ELSE {x} END)"


def _step4(x, r2):
    out = "(CASE "
    for end in _S4:
        out += f"WHEN {_ends(x, end)} THEN (CASE WHEN length({x}) - {len(end)} >= {r2} THEN {_cut(x, len(end))} ELSE {x} END) "
    return (out + f"WHEN {_ends(x, 'sion')} OR {_ends(x, 'tion')} THEN (CASE WHEN length({x}) - 3 >= {r2} THEN {_cut(x, 3)} ELSE {x} END) "
            f"ELSE {x} END)")


def _step5(x, r1, r2):
    return (f"(CASE WHEN {_ends(x, 'l')} THEN (CASE WHEN length({x}) - 1 >= {r2} AND substring({x}, length({x}) - 1, 1) = 'l' "
            f"THEN {_cut(x, 1)} ELSE {x} END) "
            f"WHEN {_ends(x, 'e')} THEN (CASE WHEN length({x}) - 1 >= {r2} THEN {_cut(x, 1)} "
            f"WHEN length({x}) - 1 >= {r1} AND NOT {_ewss(_cut(x, 1))} THEN {_cut(x, 1)} ELSE {x} END) ELSE {x} END)")


def _porter2(w):
    """One word, or NULL where Python raises (step_1c's word[-2] on a one-letter word, which makes
    the whole UDF return '')."""
    exc = "CASE _w1 " + " ".join(f"WHEN {_lit(k)} THEN {_lit(v)}" for k, v in _EXCEPTIONAL.items()) + " END"
    early = ", ".join(_lit(e) for e in _EARLY)
    step1c = ("(CASE WHEN suffix(_w5, 'y') OR suffix(_w5, 'Y') THEN (CASE WHEN length(_w5) < 2 THEN NULL "
              "WHEN NOT contains('aeiouy', substring(_w5, length(_w5) - 1, 1)) AND length(_w5) > 2 "
              f"THEN {_cut('_w5', 1)} || 'i' ELSE _w5 END) ELSE _w5 END)")
    cap = "regexp_replace(CASE WHEN starts_with(_w1, 'y') THEN 'Y' || _w1[2:] ELSE _w1 END, '([aeiouy])y', '\\1Y', 'g')"
    step0 = (f"(CASE WHEN {_ends('_w2', chr(39) + 's' + chr(39))} THEN {_cut('_w2', 3)} WHEN {_ends('_w2', chr(39) + 's')} "
             f"THEN {_cut('_w2', 2)} WHEN {_ends('_w2', chr(39))} THEN {_cut('_w2', 1)} ELSE _w2 END)")
    step1a = (f"(CASE WHEN {_ends('_w3', 'sses')} THEN {_cut('_w3', 4)} || 'ss' "
              f"WHEN {_ends('_w3', 'ied')} OR {_ends('_w3', 'ies')} THEN (CASE WHEN length(_w3) > 4 THEN {_cut('_w3', 3)} || 'i' "
              f"ELSE {_cut('_w3', 3)} || 'ie' END) WHEN {_ends('_w3', 'us')} OR {_ends('_w3', 'ss')} THEN _w3 "
              f"WHEN {_ends('_w3', 's')} THEN (CASE WHEN regexp_matches({_cut('_w3', 1)}, '[aeiouy].') THEN {_cut('_w3', 1)} "
              f"ELSE _w3 END) ELSE _w3 END)")
    tail = let(_step2("_w6", "_r1"), "_w7", let(_step3("_w7", "_r1", "_r2"), "_w8", let(_step4("_w8", "_r2"), "_w9",
               let(_step5("_w9", "_r1", "_r2"), "_w10", "replace(_w10, 'Y', 'y')"))))
    after1a = (f"(CASE WHEN _w4 IN ({early}) THEN _w4 ELSE " +
               let(_step1b("_w4", "_r1"), "_w5", let(step1c, "_w6", f"(CASE WHEN _w6 IS NULL THEN NULL ELSE {tail} END)")) + " END)")
    inner = let(cap, "_w2", let(_r1("_w2"), "_r1", let(_r2("_w2", "_r1"), "_r2",
                let(step0, "_w3", let(step1a, "_w4", after1a)))))
    return (f"(CASE WHEN length({w}) <= 2 THEN {w} ELSE " +
            let(f"(CASE WHEN starts_with({w}, {_lit(chr(39))}) THEN {w}[2:] ELSE {w} END)", "_w1",
                f"(CASE WHEN _w1 IN ({', '.join(_lit(k) for k in _EXCEPTIONAL)}) THEN {exc} ELSE {inner} END)") + " END)")


def _stem():
    words = f"list_transform({ws_split('a0')}, lambda _sw: {_porter2('_sw')})"
    return (f"CASE WHEN a0 IS NULL OR a0 = '' THEN NULL ELSE " +
            let(words, "_ps", "(CASE WHEN len(list_filter(_ps, lambda _q: _q IS NULL)) > 0 THEN '' "
                              "ELSE array_to_string(_ps, ' ') END)") + " END")


def _get_last(j, k):
    """data.get(k) for a JSON object j (as VARCHAR, or NULL): the value of the key's last
    occurrence, as json.loads keeps it; NULL if absent."""
    return let(f"CAST(json_keys({j}) AS VARCHAR[])", "_kk", let(f"CAST(json_extract({j}, '$.*') AS JSON[])", "_vv",
               f"(CASE WHEN list_contains(_kk, {k}) THEN json_extract_string(_vv[len(_kk) + 1 - list_position(list_reverse(_kk), {k})], '$') END)"))


def _json_get_pair(k1, k2, f1, f2):
    """(data.get(k1), data.get(k2)) of json.loads(a0): a list's first item (which must be an
    object), an object; NULL for an empty list (the function falls off its loop, returning None);
    both NULL for anything else or invalid JSON."""
    jx = _j("a0")
    first = f"json_extract({jx}, '$[0]')"
    null2 = f"struct_pack({f1} := NULL::VARCHAR, {f2} := NULL::VARCHAR)"
    return (f"CASE WHEN {jx} IS NULL THEN {null2} "
            f"WHEN json_type({jx}) = 'ARRAY' THEN (CASE WHEN json_array_length({jx}) = 0 THEN NULL "
            f"WHEN json_type({first}) = 'OBJECT' THEN struct_pack({f1} := {_get_last(first, k1)}, {f2} := {_get_last(first, k2)}) "
            f"ELSE {null2} END) "
            f"WHEN json_type({jx}) = 'OBJECT' THEN struct_pack({f1} := {_get_last(jx, k1)}, {f2} := {_get_last(jx, k2)}) "
            f"ELSE {null2} END")


_COMBOS = ("list_reduce(range(a1), lambda _acc, _k: flatten(list_transform(_acc, lambda _cb: "
           "list_transform(range(coalesce(_cb[-1] + 1, 0), len(_tx)), lambda _j: _cb || [_j]))), [[]::BIGINT[]])")

MACROS.update({
    "jsort": ("a0", f"CASE WHEN {_j('a0')} IS NULL THEN '[]' "
                    f"WHEN try(json_type(a0)) = 'ARRAY' AND try(json_array_length(a0)) = 0 THEN '[]' "
                    f"WHEN {str_items('a0')} IS NOT NULL THEN {dumps_strs('list_sort(' + str_items('a0') + ')')} "
                    f"WHEN {strlist_items('a0')} IS NOT NULL THEN '[' || array_to_string(list_transform(list_sort({strlist_items('a0')}), "
                    f"lambda _l: {dumps_strs('_l')}), ', ') || ']' ELSE '[]' END"),
    "jsortvalues": ("a0", f"CASE WHEN {_j('a0')} IS NULL THEN '[]' WHEN {str_items('a0')} IS NULL THEN '[]' "
                          f"ELSE {dumps_strs('list_transform(' + str_items('a0') + ', lambda _n: ' + _sortname('_n') + ')')} END"),
    "removeshortterms": ("a0", f"CASE WHEN {_j('a0')} IS NULL THEN '[]' WHEN {str_items('a0')} IS NULL THEN '[]' "
                               f"ELSE {dumps_strs('list_transform(' + str_items('a0') + ', lambda _n: ' + _removeshort('_n') + ')')} END"),
    "clean": ("a0", f"CASE WHEN {_EMPTY} THEN NULL WHEN {_j('a0')} IS NULL THEN '[]' WHEN {str_items('a0')} IS NULL THEN '[]' "
                    f"ELSE {dumps_strs('list_sort(list_transform(' + str_items('a0') + ', lambda _n: ' + _sortname(_removeshort(py_lower('_n'))) + '))')} END"),
    "jpack": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE {dumps_strs(ws_split('a0'))} END"),
    "combinations": ("a0, a1", "(CASE WHEN a0 IS NULL OR CAST(a0 AS VARCHAR) = '' THEN [NULL::VARCHAR] "
                               f"WHEN a0 IS NULL OR a1 IS NULL OR a1 < 0 OR {_j('a0')} IS NULL OR {item_texts('a0')} IS NULL THEN ['[]'] "
                               "ELSE " + let(item_texts('a0'), "_tx",
                                             f"(CASE WHEN a1 > len(_tx) THEN []::VARCHAR[] ELSE list_transform({_COMBOS}, "
                                             "lambda _cb: '[' || array_to_string(list_transform(_cb, lambda _j: _tx[_j + 1]), ', ') || ']') END)")
                               + " END)"),
    "jaccard_udf": ("a0, a1", "CASE WHEN a0 IS NULL OR a1 IS NULL OR " + _j('a0') + " IS NULL OR " + _j('a1') + " IS NULL THEN NULL ELSE " +
                    let("list_distinct(" + "_KEYS0" + ")", "_rs", let("list_distinct(" + "_KEYS1" + ")", "_ss",
                        "(CASE WHEN _rs IS NULL OR _ss IS NULL OR len(list_distinct(_rs || _ss)) = 0 THEN NULL "
                        "ELSE len(list_filter(_rs, lambda _z: list_contains(_ss, _z)))::DOUBLE / len(list_distinct(_rs || _ss)) END)"))
                    + " END"),
    "keywords": ("a0", _keywords()),
    "extractprojectid": ("a0", f"CASE WHEN {_EMPTY} THEN NULL ELSE regexp_extract(a0, '(?:^|{_cls(_RE_D, negate=True)})([0-9]{{6}})(?:{_cls(_RE_D, negate=True)}|$)', 1) END"),
    "frequentterms": ("a0, a1", _frequentterms()),
    "stem": ("a0", _stem()),
    "strsplitv": ("a0", f"struct_pack(term := CASE WHEN a0 IS NULL THEN NULL ELSE {ws_split('CAST(a0 AS VARCHAR)')} END)"),
    "jsonparse": ("a0, a1, a2", _json_get_pair("a1", "a2", "publicationdoi", "fundinginfo")),
    "extractkeys": ("a0, a1, a2", _json_get_pair("coalesce(a1, 'None')", "coalesce(a2, 'None')", "key1", "key2")),
    "filterstopwords": ("a0", "CASE WHEN a0 IS NULL OR a0 = '' THEN NULL ELSE (SELECT coalesce(string_agg(_k, ' ' ORDER BY _i), '') "
                              "FROM (SELECT unnest(string_split(a0, ' ')) AS _k, generate_subscripts(string_split(a0, ' '), 1) AS _i) "
                              f"WHERE _k <> '' AND {py_lower('_k[1]')} || _k[2:] NOT IN (SELECT w FROM hipy_sql.main.stopwords)) END"),
    # (Python's random numbers cannot be reproduced in SQL: DuckDB's random(), the same Box-Muller
    # transform as random.gauss -- same distribution, other numbers)
    "addnoise": ("a0", "CASE WHEN a0 IS NULL OR a0 = 0 THEN NULL ELSE a0::DOUBLE + "
                       "cos(random() * 2 * pi()) * sqrt(-2.0 * ln(1.0 - random())) * 2 END"),
})


def _jaccard_keys(x):
    """jaccard's set elements: a string as 's'+it, a list of strings (tuple(x)) as 't'+its JSON
    text; NULL (the UDF returns None) for an element Python cannot hash (a dict, a list holding a
    list) -- and, not exact, any other element (a number) by its JSON text."""
    one = ("(CASE json_type(_e) WHEN 'VARCHAR' THEN 's' || json_extract_string(_e, '$') "
           "WHEN 'ARRAY' THEN (CASE WHEN len(list_filter(json_extract(_e, '$[*]'), lambda _f: json_type(_f) IN ('ARRAY', 'OBJECT'))) > 0 "
           "THEN NULL WHEN len(list_filter(json_extract(_e, '$[*]'), lambda _f: json_type(_f) <> 'VARCHAR')) = 0 "
           "THEN 't' || " + dumps_strs("list_transform(json_extract(_e, '$[*]'), lambda _f: json_extract_string(_f, '$'))") +
           " ELSE 'n' || _e::VARCHAR END) WHEN 'OBJECT' THEN NULL ELSE 'n' || _e::VARCHAR END)")
    arr = let(f"list_transform(CAST(json_extract({x}, '$[*]') AS JSON[]), lambda _e: {one})", "_ke",
              "(CASE WHEN len(list_filter(_ke, lambda _q: _q IS NULL)) > 0 THEN NULL ELSE _ke END)")
    x = _j(x)
    return (f"(CASE try(json_type({x})) WHEN 'ARRAY' THEN {arr} "
            f"WHEN 'OBJECT' THEN list_transform({str_items(x)}, lambda _s: 's' || _s) "
            f"WHEN 'VARCHAR' THEN list_transform({str_items(x)}, lambda _s: 's' || _s) END)")


MACROS["jaccard_udf"] = ("a0, a1", MACROS["jaccard_udf"][1].replace("_KEYS0", _jaccard_keys("a0")).replace("_KEYS1", _jaccard_keys("a1")))

# How exact each translation is: "exact" -- the Python UDF's result on every input; "json" --
# exact on JSON holding strings (and lists of strings), but DuckDB's JSON functions accept text
# Python's json rejects ('[1,]') and the other way round, and write other values (numbers, true)
# their own way; "random" -- draws different random numbers than Python (not comparable).
KIND = {name: "exact" for name in MACROS}
KIND.update({n: "json" for n in ("jsoncount", "jsonparse_q14", "jsort", "jsortvalues", "removeshortterms", "clean",
                                  "combinations", "jaccard_udf", "jsonparse", "extractkeys")})
KIND["addnoise"] = "random"
EXACT = {name: k == "exact" for name, k in KIND.items()}
RANDOM = {n for n, k in KIND.items() if k == "random"}

QUALIFIED = "hipy_sql.main."


# each translation's parameters, typed as the UDF declares them
TYPES = {"converttoeuro": ("DOUBLE", "VARCHAR"), "log_10": ("DOUBLE",), "addnoise": ("BIGINT",),
         "combinations": ("VARCHAR", "BIGINT"), "frequentterms": ("VARCHAR", "BIGINT")}


def expensive(expr):
    """Whether a body is worth binding its arguments for: one with lambdas, JSON or a subquery.
    Binding costs a one-element list per row, more than a plain string or date body evaluating a
    column twice; a cheap body called on an expensive argument is the expensive caller's concern
    only when it is nested inside one, which binds its own argument."""
    e = expr.lower()
    return "lambda" in e or "json" in e or "select" in e


def bound(name):
    """The macro body with each argument evaluated once. A macro is expanded textually: a body
    using its parameter n times would evaluate the argument n times, and composed translations
    (jpack(frequentterms(stem(...))) in q18) multiply -- an inliner evaluates an argument once.
    The arguments are bound, typed as the UDF declares them, by a one-element lambda, or for a
    body with a subquery (lambdas cannot hold one) by a derived table."""
    import re
    params, expr = MACROS[name]
    if name in _SELF_BOUND or not expensive(expr):
        return f"({expr})"
    names = [x.strip() for x in params.split(",")]
    types = TYPES.get(name, ("VARCHAR",) * len(names))
    if "SELECT" in expr:
        body = expr
        for i, n in enumerate(names):
            body = re.sub(rf"\b{n}\b", f"_b{i}", body)
        cols = ", ".join(f"CAST({n} AS {t}) AS _b{i}" for i, (n, t) in enumerate(zip(names, types)))
        return f"(SELECT {body} FROM (SELECT {cols}))"
    body = expr
    for i, n in enumerate(names):
        body = re.sub(rf"\b{n}\b", f"_p._b{i}", body)
    fields = ", ".join(f"_b{i} := CAST({n} AS {t})" for i, (n, t) in enumerate(zip(names, types)))
    return f"(list_transform([struct_pack({fields})], lambda _p: {body})[1])"


def translatable(name):
    return name in MACROS


def install(con, udfbench, suite=None):
    """The translations as macros hipy_sql.main.<name>_sql in an attached in-memory database
    (see the top), and filterstopwords' stopwords as its table hipy_sql.main.stopwords."""
    con.execute("ATTACH IF NOT EXISTS ':memory:' AS hipy_sql")
    from build_extension import load_udf
    words = load_udf(udfbench, "filterstopwords").__globals__["_stopwords"]
    con.execute("CREATE OR REPLACE TABLE hipy_sql.main.stopwords (w VARCHAR)")
    con.executemany("INSERT INTO hipy_sql.main.stopwords VALUES (?)", [(w,) for w in sorted(words)])
    for name, (params, expr) in MACROS.items():
        con.execute(f"CREATE OR REPLACE MACRO {QUALIFIED}{name}_sql({params}) AS {bound(name)}")


# the TPC-H/QURE and Zillow UDFs' translations (sql_suites.py, which takes its helpers from this
# module: as a script, this file prints the translations of the module proper, below)
if __name__ != "__main__":
    import sql_suites as _suites                     # noqa: E402
    _SELF_BOUND = set(_suites.MACROS)                # (their arguments bound already: sql_suites.bind_args)
    MACROS.update(_suites.MACROS)
    TYPES.update(_suites.TYPES)
    KIND.update(_suites.KIND)


if __name__ == "__main__":
    import sql_udfs as _module                       # noqa: E402
    MACROS, KIND, QUALIFIED, bound = _module.MACROS, _module.KIND, _module.QUALIFIED, _module.bound
    # the translations as SQL: `python sql_udfs.py > translations.sql`
    print("-- The UDFs translated into DuckDB SQL: UDFBench's (benchmarking/UDFBench/extension/sql_udfs.py), then")
    print("-- TPC-H/QURE's (qure_q<N>) and Zillow's (sql_suites.py).")
    print("-- hipy_sql.main.stopwords holds filterstopwords' stopwords (install() creates it).\n")
    notes = {"exact": "", "json": "  (exact on JSON holding strings; DuckDB's JSON dialect differs on other input)",
             "random": "  (DuckDB's random numbers, not Python's: not comparable)"}
    for name, (params, expr) in MACROS.items():
        print(f"-- {name}{notes[KIND[name]]}")
        print(f"CREATE OR REPLACE MACRO {QUALIFIED}{name}_sql({params}) AS {bound(name)};\n")


def _jsonparse_q14():
    jx = _j("a0")
    first = f"json_extract({jx}, '$[0]')"
    return (f"CASE WHEN {jx} IS NULL THEN NULL "
            f"WHEN json_type({jx}) = 'ARRAY' THEN (CASE WHEN json_type({first}) = 'OBJECT' THEN {_get_last(first, 'a1')} END) "
            f"WHEN json_type({jx}) = 'OBJECT' THEN {_get_last(jx, 'a1')} END")


MACROS["jsonparse_q14"] = ("a0, a1", _jsonparse_q14())


# ---- faster forms of stem, frequentterms and keywords (same results) -------------------------
def _porter2_rows():
    """Porter2 over a table of words (_i, _w0): one projection per step, so DuckDB evaluates each
    step over all the words of a chunk at once (nested lambdas per word were ~70 us a word)."""
    exc = "CASE _w1 " + " ".join(f"WHEN {_lit(k)} THEN {_lit(v)}" for k, v in _EXCEPTIONAL.items()) + " END"
    early = ", ".join(_lit(e) for e in _EARLY)
    cap = "regexp_replace(CASE WHEN starts_with(_w1, 'y') THEN 'Y' || _w1[2:] ELSE _w1 END, '([aeiouy])y', '\\1Y', 'g')"
    step0 = (f"(CASE WHEN {_ends('_w2', chr(39) + 's' + chr(39))} THEN {_cut('_w2', 3)} WHEN {_ends('_w2', chr(39) + 's')} "
             f"THEN {_cut('_w2', 2)} WHEN {_ends('_w2', chr(39))} THEN {_cut('_w2', 1)} ELSE _w2 END)")
    step1a = (f"(CASE WHEN {_ends('_w3', 'sses')} THEN {_cut('_w3', 4)} || 'ss' "
              f"WHEN {_ends('_w3', 'ied')} OR {_ends('_w3', 'ies')} THEN (CASE WHEN length(_w3) > 4 THEN {_cut('_w3', 3)} || 'i' "
              f"ELSE {_cut('_w3', 3)} || 'ie' END) WHEN {_ends('_w3', 'us')} OR {_ends('_w3', 'ss')} THEN _w3 "
              f"WHEN {_ends('_w3', 's')} THEN (CASE WHEN regexp_matches({_cut('_w3', 1)}, '[aeiouy].') THEN {_cut('_w3', 1)} "
              f"ELSE _w3 END) ELSE _w3 END)")
    # (step 1b's `preceding` written out where it is used: a short expression)
    step1b = (f"(CASE WHEN {_ends('_w4', 'eedly')} THEN (CASE WHEN length(_w4) - 5 >= _r1 THEN {_cut('_w4', 3)} ELSE _w4 END) "
              f"WHEN {_ends('_w4', 'eed')} THEN (CASE WHEN length(_w4) - 3 >= _r1 THEN {_cut('_w4', 1)} ELSE _w4 END) ")
    for suf in ("ed", "edly", "ing", "ingly"):
        p_ = _cut("_w4", len(suf))
        step1b += f"WHEN {_ends('_w4', suf)} THEN (CASE WHEN regexp_matches({p_}, '[aeiouy]') THEN {_step1b_helper(p_)} ELSE _w4 END) "
    step1b += "ELSE _w4 END)"
    step1c = ("(CASE WHEN suffix(_w5, 'y') OR suffix(_w5, 'Y') THEN (CASE WHEN length(_w5) < 2 THEN NULL "
              "WHEN NOT contains('aeiouy', substring(_w5, length(_w5) - 1, 1)) AND length(_w5) > 2 "
              f"THEN {_cut('_w5', 1)} || 'i' ELSE _w5 END) ELSE _w5 END)")
    r2 = (f"(CASE WHEN regexp_matches(substring(_w2, _r1 + 1), {_R}) THEN _r1 + length(regexp_extract(substring(_w2, _r1 + 1), {_R})) "
          "ELSE length(_w2) END)")
    q = "(SELECT _i, _w0 FROM _words)"
    q = f"(SELECT *, CASE WHEN starts_with(_w0, {_lit(chr(39))}) THEN _w0[2:] ELSE _w0 END AS _w1 FROM {q})"
    q = f"(SELECT *, {cap} AS _w2 FROM {q})"
    q = f"(SELECT *, {_r1('_w2')} AS _r1 FROM {q})"
    q = f"(SELECT *, {r2} AS _r2, {step0} AS _w3 FROM {q})"
    q = f"(SELECT *, {step1a} AS _w4 FROM {q})"
    q = f"(SELECT *, {step1b} AS _w5 FROM {q})"
    q = f"(SELECT *, {step1c} AS _w6 FROM {q})"
    q = f"(SELECT *, {_step2('_w6', '_r1')} AS _w7 FROM {q})"
    q = f"(SELECT *, {_step3('_w7', '_r1', '_r2')} AS _w8 FROM {q})"
    q = f"(SELECT *, {_step4('_w8', '_r2')} AS _w9 FROM {q})"
    q = f"(SELECT *, {_step5('_w9', '_r1', '_r2')} AS _w10 FROM {q})"
    word = (f"CASE WHEN length(_w0) <= 2 THEN _w0 WHEN _w1 IN ({', '.join(_lit(k) for k in _EXCEPTIONAL)}) THEN {exc} "
            f"WHEN _w4 IN ({early}) THEN _w4 WHEN _w6 IS NULL THEN NULL ELSE replace(_w10, 'Y', 'y') END")
    return f"(SELECT _i, {word} AS _st FROM {q})"


def _stem_rows():
    words = ws_split("CAST(a0 AS VARCHAR)")
    sub = (f"(WITH _words AS (SELECT unnest({words}) AS _w0, generate_subscripts({words}, 1) AS _i) "
           f"SELECT CASE WHEN count(*) FILTER (WHERE _st IS NULL) > 0 THEN '' ELSE coalesce(string_agg(_st, ' ' ORDER BY _i), '') END "
           f"FROM {_porter2_rows()})")
    return f"CASE WHEN a0 IS NULL OR a0 = '' THEN NULL ELSE {sub} END"


def _frequentterms_rows():
    """(The text lowered once, then split: Python lowers word by word, but str.lower() never looks
    across whitespace -- whitespace is neither cased nor case-ignorable -- so the words are the same.)"""
    words = ws_split(py_lower("CAST(a0 AS VARCHAR)"))
    sub = (f"(SELECT coalesce(string_agg(_w, ' ' ORDER BY _c DESC, _p), '') FROM (SELECT _w, count(*) AS _c, min(_i) AS _p "
           f"FROM (SELECT unnest({words}) AS _w, generate_subscripts({words}, 1) AS _i) "
           f"GROUP BY _w QUALIFY row_number() OVER (ORDER BY _c DESC, _p) <= a1))")
    return f"CASE WHEN a0 IS NULL OR a0 = '' THEN NULL WHEN a1 IS NULL OR a1 <= 0 THEN '' ELSE {sub} END"


def _keywords_fast():
    r"""keywords, with the same steps over ASCII classes when the text is ASCII (the abstracts):
    on ASCII text Python's \d and \w are [0-9] and [A-Za-z0-9_]."""
    def body(W, NW, DD):
        s1 = "replace(a0, chr(1), chr(2))"
        s2 = f"regexp_replace({s1}, '({W})({NW})', '\\1' || chr(1) || '\\2', 'g')"
        s3 = f"regexp_replace({s2}, '({NW})({W})', '\\1' || chr(1) || '\\2', 'g')"
        s4 = f"regexp_replace({s3}, '({W})$', '\\1' || chr(1))"
        pat = f"'(?:{DD}' || chr(1) || '?)*{DD}' || chr(1) || '|{W}+'"
        toks = f"list_transform(regexp_extract_all({s4}, {pat}, 0), lambda _t: replace(_t, chr(1), ''))"
        return f"array_to_string(list_filter({toks}, lambda _t: _t <> '.'), ' ')"
    return (f"CASE WHEN a0 IS NULL OR a0 = '' THEN NULL "
            f"WHEN regexp_full_match(a0, '[\\x00-\\x7F]*') THEN {body('[A-Za-z0-9_]', '[^A-Za-z0-9_]', '[0-9.]')} "
            f"ELSE {body(_W_CLS, _NW_CLS, _DD)} END")


MACROS["stem"] = ("a0", _stem_rows())
MACROS["frequentterms"] = ("a0, a1", _frequentterms_rows())
MACROS["keywords"] = ("a0", _keywords_fast())
