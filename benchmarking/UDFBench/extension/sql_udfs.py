# ---------------------------------------------------------------------
# UDFs translated into DuckDB SQL: the "inlined SQL" variant of the scans and the queries.
#
# Each translation gives the Python UDF's result on every input -- Python's semantics, not only
# on UDFBench's data -- except where EXACT says otherwise. Python's int() and str.lower() are
# spelled out from Python's own Unicode tables (str.isspace, str.isdecimal, cased and
# case-ignorable characters), each with a fast path for the common case that gives the same
# result: plain ASCII digits go straight to a cast, a string without a capital sigma or dotted I
# goes straight to DuckDB's lower().
#
# Not exact (EXACT[name] False): the JSON UDFs, written with DuckDB's JSON functions, whose parser
# accepts text Python's rejects ('[1,]') and the other way round (a lone surrogate escape); they
# agree on all of UDFBench's data.
#
# install(con) creates the translations as macros hipy_sql.main.<name>_sql(...) in an in-memory
# database attached for them (QUALIFIED): every connection to the database sees them, as
# UDFBench's Python aggregates and table functions need -- they run their SQL argument on a
# cursor of their own, a separate connection, where a temporary macro would not exist. A query's
# inlined variant calls them in place of its UDFs (run_queries.py, variant "sql"), and a scan
# calls them on the UDF's input (scan_udfs.py). filterstopwords splits each row into words
# and anti-joins a stopword table, which no scalar macro can do: its scan runs SCAN_QUERY, and a
# query calling it has no inlined variant.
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
    "jsonparse_q14": ("a0, a1", "CASE WHEN NOT coalesce(try(json_valid(a0)), false) THEN NULL "
                                "WHEN json_type(a0) = 'ARRAY' THEN json_extract_string(a0, '$[0].\"' || a1 || '\"') "
                                "WHEN json_type(a0) = 'OBJECT' THEN json_extract_string(a0, '$.\"' || a1 || '\"') END"),
}
EXACT = {name: name not in ("jsoncount", "jsonparse_q14") for name in MACROS}
EXACT["filterstopwords"] = True

# filterstopwords over a scan input `t` (column a0): the words of each row that are not stopwords,
# in order (Python's test: the word with its first letter lowered, not in the set)
SCAN_QUERY = {
    "filterstopwords": (
        "SELECT CASE WHEN t.a0 IS NULL OR t.a0 = '' THEN NULL ELSE coalesce(f.s, '') END AS v FROM t "
        "LEFT JOIN (SELECT r, string_agg(k, ' ' ORDER BY i) AS s FROM (SELECT rowid AS r, "
        "unnest(string_split(a0, ' ')) AS k, unnest(range(1, len(string_split(a0, ' ')) + 1)) AS i FROM t) "
        f"WHERE k <> '' AND {py_lower('k[1]')} || k[2:] NOT IN (SELECT w FROM __hipy_stopwords) GROUP BY r) f "
        "ON f.r = t.rowid"),
}


QUALIFIED = "hipy_sql.main."


def translatable(name):
    return name in MACROS or name in SCAN_QUERY


def install(con, udfbench=None):
    """The translations as temporary macros <name>_sql on `con` (and, given UDFBench, the
    stopword table SCAN_QUERY's filterstopwords reads)."""
    con.execute("ATTACH IF NOT EXISTS ':memory:' AS hipy_sql")
    for name, (params, expr) in MACROS.items():
        con.execute(f"CREATE OR REPLACE MACRO {QUALIFIED}{name}_sql({params}) AS ({expr})")
    if udfbench is not None:
        from build_extension import load_udf
        words = load_udf(udfbench, "filterstopwords").__globals__["_stopwords"]
        con.execute("CREATE OR REPLACE TEMP TABLE __hipy_stopwords (w VARCHAR)")
        con.executemany("INSERT INTO __hipy_stopwords VALUES (?)", [(w,) for w in sorted(words)])


if __name__ == "__main__":
    # the translations as SQL: `python sql_udfs.py > translations.sql`
    print("-- UDFBench's UDFs translated into DuckDB SQL (benchmarking/UDFBench/extension/sql_udfs.py).")
    print("-- Exact on every input except where marked; scans call <name>_sql(...) on the UDF's input.\n")
    for name, (params, expr) in MACROS.items():
        print(f"-- {name}{'' if EXACT[name] else '  (not exact for every input: DuckDB JSON functions)'}")
        print(f"CREATE OR REPLACE TEMP MACRO {name}_sql({params}) AS ({expr});\n")   # (as a plain temp macro, to try out)
    for name, q in SCAN_QUERY.items():
        print(f"-- {name} (a whole query over the scan input t(a0); __hipy_stopwords holds the UDF's stopwords)")
        print(q + ";\n")
