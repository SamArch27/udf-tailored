# ---------------------------------------------------------------------
# The UDFs of TPC-H/QURE and of Zillow (suites.py) translated into DuckDB SQL: the inlined
# variant of their queries, as sql_udfs.py's are UDFBench's. Each has Python's semantics on every
# input (KIND "exact"), not only on TPC-H's or Zillow's data: str.strip(), str.split(), str.lower()
# and str.upper() of any text (Python's whitespace and case tables), str(float) (DuckDB's cast
# writes Python's repr), round(x, n) (the correctly rounded decimal, as CPython computes it),
# float() and int() of text with Python's grammar, NaN in comparisons (DuckDB orders NaN above
# every number, Python's comparisons with NaN are false), and the errors Python raises where it
# raises (error(): the query fails, as it does when a Python UDF raises). The exceptions are
# noted where they are: format(x, '.2f') of a float of magnitude 1e15 or more (DuckDB's printf
# does not write such a number's exact decimal expansion: an error, not a different result).
#
# Every float constant is written as a DOUBLE (DuckDB reads 0.05 as a DECIMAL), and every
# expression in Python's order of evaluation, so that the arithmetic rounds as Python's does.
# A NULL argument gives NULL (DuckDB's default for the Python UDFs, and the compiled ones').
# ---------------------------------------------------------------------
import unicodedata

from sql_udfs import _ALL, _WS, _ND, _DIGIT_FROM, _DIGIT_TO, _cls, _lit, py_int, py_lower


def d(v):
    """A float constant as a DOUBLE."""
    return f"CAST({float(v)!r} AS DOUBLE)"


def gt(x, c):
    """x > c as Python compares floats (false for NaN)."""
    return f"({x} > {c} AND NOT isnan({x}))"


def ge(x, c):
    return f"({x} >= {c} AND NOT isnan({x}))"


def py_strip(x):
    """str.strip(): Python's whitespace (str.isspace) at both ends."""
    return f"regexp_replace({x}, '^{_WS}+|{_WS}+$', '', 'g')"


def py_lstrip(x):
    return f"regexp_replace({x}, '^{_WS}+', '')"


# str.upper(): DuckDB's upper() is Python's except where Python's mapping is several characters
# (SpecialCasing: 'ß' -> 'SS', 'ŉ' -> 'ʼN', ...) -- those replaced first by Python's own result
# (the code points whose DuckDB 2.0 upper() is not Python's, found by comparing the two on every
# code point: _upper_diff() below computes the list again)
_UPPER_DIFF = [223, 329, 496, 912, 944, 1415, 7830, 7831, 7832, 7833, 7834, 8016, 8018, 8020, 8022, 8064, 8065, 8066, 8067, 8068, 8069, 8070, 8071, 8072, 8073, 8074, 8075, 8076, 8077, 8078, 8079, 8080, 8081, 8082, 8083, 8084, 8085, 8086, 8087, 8088, 8089, 8090, 8091, 8092, 8093, 8094, 8095, 8096, 8097, 8098, 8099, 8100, 8101, 8102, 8103, 8104, 8105, 8106, 8107, 8108, 8109, 8110, 8111, 8114, 8115, 8116, 8118, 8119, 8124, 8130, 8131, 8132, 8134, 8135, 8140, 8146, 8147, 8150, 8151, 8162, 8163, 8164, 8166, 8167, 8178, 8179, 8180, 8182, 8183, 8188, 64256, 64257, 64258, 64259, 64260, 64261, 64262, 64275, 64276, 64277, 64278, 64279]
_UPPER_CLS = _cls(_UPPER_DIFF)


def _upper_diff():
    import duckdb
    chars = [chr(cp) for cp in _ALL]
    got = duckdb.connect().execute("SELECT upper(x) FROM unnest(?) t(x)", [chars]).fetchall()
    return [ord(ch) for ch, (g,) in zip(chars, got) if ch.upper() != g]


def py_upper(x):
    chain = x
    for cp in _UPPER_DIFF:
        chain = f"replace({chain}, {_lit(chr(cp))}, {_lit(chr(cp).upper())})"
    return f"(CASE WHEN regexp_matches({x}, '{_UPPER_CLS}') THEN upper({chain}) ELSE upper({x}) END)"


def py_count(x, sub):
    """x.count(sub) for a non-empty constant sub: non-overlapping, left to right (as replace)."""
    return f"((length({x}) - length(replace({x}, {_lit(sub)}, ''))) // {len(sub)})"


def py_str_float(x):
    """str(x) of a float: DuckDB's cast writes Python's repr (checked on 40,000 doubles)."""
    return f"CAST({x} AS VARCHAR)"


def py_round(x, n):
    """round(x, n), n >= 0: the correctly rounded decimal of x (printf, which rounds the exact value
    of the double, ties to even) read back -- CPython's double_round."""
    return f"CAST(printf('%.{n}f', {x}) AS DOUBLE)"


def py_fixed(x, n):
    """format(x, '.<n>f') of a float. (DuckDB's printf does not write the exact decimal expansion
    of a double of magnitude 1e15 or more: not translated -- an error, not a different result.)"""
    return (f"(CASE WHEN abs({x}) < 1e15 OR isnan({x}) OR isinf({x}) THEN printf('%.{n}f', {x}) "
            f"ELSE error('format of a float this large: not translated') END)")


def py_sqrt(x):
    return f"(CASE WHEN {x} < 0 THEN error('math domain error') ELSE sqrt({x}) END)"


def py_exp(x):
    return f"(CASE WHEN isinf(exp({x})) AND NOT isinf({x}) THEN error('math range error') ELSE exp({x}) END)"


def py_sin(x):
    return f"(CASE WHEN isinf({x}) THEN error('math domain error') ELSE sin({x}) END)"


def py_cos(x):
    return f"(CASE WHEN isinf({x}) THEN error('math domain error') ELSE cos({x}) END)"


def py_pow(x, y):
    """x ** y for floats (CPython's float_pow): ZeroDivisionError for 0.0 ** a negative finite y,
    a complex result (negative ** fractional) not a float, OverflowError where it does not fit."""
    return (f"(CASE WHEN {x} = 0 AND {y} < 0 AND NOT isinf({y}) THEN error('0.0 cannot be raised to a negative power') "
            f"WHEN {x} < 0 AND NOT isinf({x}) AND NOT isinf({y}) AND NOT isnan({y}) AND {y} <> floor({y}) "
            f"THEN error('a negative number raised to a fractional power is complex') "
            f"WHEN isinf(pow({x}, {y})) AND NOT isinf({x}) AND NOT isinf({y}) AND NOT isnan({x}) "
            f"THEN error('Numerical result out of range') ELSE pow({x}, {y}) END)")


def py_div(x, y):
    """x / y for floats: ZeroDivisionError for y == 0."""
    return f"(CASE WHEN {y} = 0 THEN error('float division by zero') ELSE {x} / {y} END)"


def py_zfill(x, w):
    return (f"(CASE WHEN length({x}) >= {w} THEN {x} WHEN {x}[1] IN ('+', '-') "
            f"THEN {x}[1] || repeat('0', {w} - length({x})) || {x}[2:] ELSE repeat('0', {w} - length({x})) || {x} END)")


# float(text): Python's grammar -- whitespace around, a sign, digits of any script with single
# underscores between them, a point, an exponent; inf, infinity, nan in any case
_DIGITS_RUN = f"{_ND}(_?{_ND})*"
_FLOAT = (f"[+-]?(({_DIGITS_RUN}(\\.({_DIGITS_RUN})?)?|\\.{_DIGITS_RUN})([eE][+-]?{_DIGITS_RUN})?"
          f"|[iI][nN][fF]([iI][nN][iI][tT][yY])?|[nN][aA][nN])")


def py_float(x, on_error):
    s = f"regexp_replace({x}, '^{_WS}+|{_WS}+$', '', 'g')"
    general = (f"(CASE WHEN regexp_full_match({s}, '{_FLOAT}') "
               f"THEN CAST(replace(translate({s}, {_lit(_DIGIT_FROM)}, {_lit(_DIGIT_TO)}), '_', '') AS DOUBLE) "
               f"ELSE {on_error} END)")
    # (fast path: ASCII digits with a point, which float() and the cast -- both correctly rounded --
    # read alike)
    return f"(CASE WHEN regexp_full_match({x}, '-?[0-9]{{1,300}}(\\.[0-9]{{0,300}})?') THEN CAST({x} AS DOUBLE) ELSE {general} END)"


def py_int_text(x, width):
    """'%0<width>d' % int(x): the integer of text x (int()'s grammar) as its digits, zero-padded to
    width (the sign counted) -- of any length, as Python's int; NULL where int() raises."""
    s = f"regexp_replace({x}, '^{_WS}+|{_WS}+$', '', 'g')"
    digits = f"ltrim(replace(translate(ltrim({s}, '+-'), {_lit(_DIGIT_FROM)}, {_lit(_DIGIT_TO)}), '_', ''), '0')"
    neg = f"(starts_with({s}, '-') AND {digits} <> '')"
    body = (f"(CASE WHEN {digits} = '' THEN repeat('0', {width}) "
            f"WHEN {neg} THEN '-' || (CASE WHEN length({digits}) >= {width - 1} THEN {digits} ELSE lpad({digits}, {width - 1}, '0') END) "
            f"ELSE (CASE WHEN length({digits}) >= {width} THEN {digits} ELSE lpad({digits}, {width}, '0') END) END)")
    slow = f"(CASE WHEN regexp_full_match({s}, '[+-]?{_ND}+(_{_ND}+)*') THEN {body} END)"
    # (fast path: an optional minus and at most 18 ASCII digits, which printf pads as % does)
    return f"(CASE WHEN regexp_full_match({x}, '-?[0-9]{{1,18}}') THEN printf('%0{width}d', CAST({x} AS BIGINT)) ELSE {slow} END)"


def let(name, expr, body):
    """body with `name` bound to expr, evaluated once."""
    return f"(list_transform([{expr}], lambda {name}: {body})[1])"


def nonnull(params, body):
    """NULL for a NULL argument (the UDF is not called), else body."""
    cond = " OR ".join(f"{p.strip()} IS NULL" for p in params.split(","))
    return f"(CASE WHEN {cond} THEN NULL ELSE {body} END)"


def _rs(flag):
    return f"(CASE WHEN {flag} = 'R' THEN 'Returned' ELSE 'Not Returned' END)"


def _words_len(x, sep=" "):
    return f"len(string_split({x}, {_lit(sep)}))"


Q = {}      # SQL name -> (params, body, types)

# q1: the profit report
_q1_pad0 = "(a0 * (" + d(1.0) + " - a1))"
_q1_pad = f"(CASE WHEN {gt('a2', d(50.0))} THEN _pad0 * ({d(1.0)} - {d(0.05)}) ELSE _pad0 END)"
_q1_bulk = f"(CASE WHEN {gt('a2', d(50.0))} THEN {d(0.05)} ELSE {d(0.0)} END)"
_q1_body = let("_pad0", _q1_pad0, let("_pad", _q1_pad, let("_pwt", f"(_pad * ({d(1.0)} + a4))", let("_profit", f"(_pwt * {d(0.2)})",
    "'Original Price: $' || " + py_str_float("a0") + " || ' Discount Applied: ' || " + py_str_float(f"(a1 * {d(100.0)})")
    + " || '%' || ' Bulk Discount Applied: ' || " + py_str_float(f"({_q1_bulk} * {d(100.0)})") + " || '%'"
    + " || ' Price After Discounts: $' || " + py_str_float("_pad") + " || ' Tax Rate: ' || " + py_str_float(f"(a4 * {d(100.0)})")
    + " || '%' || ' Price After Tax: $' || " + py_str_float("_pwt") + " || ' Profit: $' || " + py_str_float("_profit")
    + " || ' (Profit Margin: ' || " + py_str_float(f"({d(0.2)} * {d(100.0)})") + " || '%)'"
    + f" || (CASE WHEN a3 = 'R' THEN ' Return Penalty: $' || {py_str_float(f'(_pwt * {d(0.1)})')} || ' Profit after Penalty: $' || "
    + f"{py_str_float(f'(_profit - _pwt * {d(0.1)})')} ELSE '' END)"
    + f" || (CASE WHEN {gt('a2', d(50.0))} THEN ' Bulk Order Detected: Extra Discounts Applied.' ELSE '' END)"))))
Q["qure_q1"] = ("a0, a1, a2, a3, a4",
                f"(CASE WHEN a0 < 0 OR a1 < 0 OR {gt('a1', d(1.0))} OR a4 < 0 THEN 'Invalid input data' ELSE {_q1_body} END)",
                ("DOUBLE", "DOUBLE", "DOUBLE", "VARCHAR", "DOUBLE"))

# q2: decay
_q2 = let("_t1", f"(a0 * {py_exp(d(-0.02))} * {d(0.5)})", let("_t2", f"(a1 * {py_exp(d(-0.5))} * {d(0.5)})",
    let("_adj", f"((_t1 + _t2) * {py_sqrt(py_pow('_t1', d(2.0)) + ' + ' + py_pow('_t2', d(2.0)))})",
        f"(CASE WHEN {gt('_adj', d(0.0))} THEN {py_round('_adj', 4)} ELSE {d(0.0)} END)")))
Q["qure_q2"] = ("a0, a1", _q2, ("DOUBLE", "DOUBLE"))

# q3: shipping speed
_q3 = let("_il", py_strip(py_lower("a0")),
          "'Shipping Speed: ' || (CASE WHEN contains(_il, 'express') THEN 'Express Delivery' WHEN contains(_il, 'standard') "
          "THEN 'Standard Delivery' ELSE 'Unknown Delivery' END) || ', Keyword deliver Count: ' || "
          f"CAST({py_count('_il', 'deliver')} AS VARCHAR)")
Q["qure_q3"] = ("a0", _q3, ("VARCHAR",))

# q4: the ship mode's position in the list
Q["qure_q4"] = ("a0", "(CASE a0 WHEN 'AIR' THEN 0 WHEN 'MAIL' THEN 1 WHEN 'RAIL' THEN 2 WHEN 'SHIP' THEN 3 WHEN 'TRUCK' THEN 4 "
                      "WHEN 'REG AIR' THEN 5 ELSE -1 END)", ("VARCHAR",))

# q5: urgency of the instruction
_q5 = let("_ci", py_upper(py_strip("a0")),
          "'Cleaned Instruction: ' || _ci || ', Urgency: ' || (CASE WHEN contains(_ci, 'URGENT') THEN 'High Urgency' "
          "WHEN contains(_ci, 'STANDARD') THEN 'Standard' ELSE 'Unknown Urgency' END) || ', Words: ' || "
          f"CAST({_words_len('_ci')} AS VARCHAR) || ', Summary: ' || (CASE WHEN {_words_len('_ci')} > 5 THEN 'Complex instruction' "
          "ELSE 'Simple instruction' END)")
Q["qure_q5"] = ("a0", _q5, ("VARCHAR",))

# q6: masked and scrambled comment
_q6_masked = "replace(replace(replace(a0, 'confidential', '************'), 'proprietary', '***********'), 'secret', '******')"
_ws_split = (f"(CASE WHEN regexp_full_match(_m, '{_WS}*') THEN []::VARCHAR[] "
             f"ELSE regexp_split_to_array(regexp_replace(_m, '^{_WS}+|{_WS}+$', '', 'g'), '{_WS}+') END)")
_q6 = (f"(CASE WHEN a0 = '' THEN 'No comment provided' ELSE "
       + let("_m", _q6_masked, f"'Masked and Scrambled: ' || array_to_string(list_transform({_ws_split}, "
             "lambda _w: array_to_string(list_sort(string_split(_w, '')), '')), ' ')") + " END)")
Q["qure_q6"] = ("a0", _q6, ("VARCHAR",))

# q7: the price summary
_q7_fp = f"(CASE WHEN {gt('a2', d(50.0))} THEN a0 * ({d(1.0)} - a1) * {d(0.9)} ELSE a0 * ({d(1.0)} - a1) END)"
Q["qure_q7"] = ("a0, a1, a2",
                f"'Original Price: + ' || {py_str_float('a0')} || 'Discount: ' || {py_str_float('a1')} || ' (' || "
                f"(CASE WHEN a1 < {d(0.1)} THEN 'Low' ELSE 'High' END) || '), ' || 'Quantity: ' || {py_str_float('a2')} || ', ' "
                f"|| 'Final Price: ' || {py_str_float(_q7_fp)}", ("DOUBLE", "DOUBLE", "DOUBLE"))

# q8: days between the dates
Q["qure_q8"] = ("a0, a1", let("_d", "(a1 - a0)",
                "(CASE WHEN _d < 0 THEN 'Error in dates' ELSE 'Days Between: ' || CAST(_d AS VARCHAR) || ', Classification: ' || "
                "(CASE WHEN _d <= 5 THEN 'Quick Shipment' WHEN _d <= 10 THEN 'Normal Shipment' ELSE 'Slow Shipment' END) END)"),
                ("DATE", "DATE"))

# q9: initials and word count
_q9 = let("_ws", f"string_split({py_strip('a0')}, ' ')",
          "'Initials: ' || array_to_string(list_transform(list_filter(_ws, lambda _w: _w <> ''), lambda _w: "
          + py_upper("_w[1]") + "), '') || ', Word Count: ' || CAST(len(_ws) AS VARCHAR) || ', Complexity: ' || "
          "(CASE WHEN len(_ws) > 20 THEN 'High complexity' WHEN len(_ws) > 10 THEN 'Medium complexity' ELSE 'Low complexity' END)")
Q["qure_q9"] = ("a0", _q9, ("VARCHAR",))

# q10: lower, then a -> z and i -> z
Q["qure_q10"] = ("a0", f"translate({py_lower('a0')}, 'ai', 'zz')", ("VARCHAR",))

# q11: urgency keywords
_q11_u = " + ".join(py_count("_ic", w) for w in ("urgent", "priority", "express"))
_q11_s = " + ".join(py_count("_ic", w) for w in ("standard", "normal", "routine"))
_q11 = let("_ic", py_strip(py_lower("a0")), let("_u", f"({_q11_u})", let("_s", f"({_q11_s})",
    "'Instruction: ' || a0 || ' ' || 'Urgency Level: ' || (CASE WHEN _u > 0 THEN 'High Urgency' WHEN _s > 0 THEN 'Standard' "
    f"ELSE 'Unknown' END) || ' Word Count: ' || CAST({_words_len('_ic')} AS VARCHAR) || ', Complexity: ' || "
    f"(CASE WHEN {_words_len('_ic')} > 10 THEN 'Complex Instruction' ELSE 'Simple Instruction' END) || ' Urgent Keyword Count: ' || "
    "CAST(_u AS VARCHAR) || ' , Standard Keyword Count: ' || CAST(_s AS VARCHAR) || "
    "(CASE WHEN contains(_ic, 'fragile') THEN ' Warning: The instruction mentions [fragile] - Handle with care.' ELSE '' END) || "
    "(CASE WHEN contains(_ic, 'do not bend') THEN ' Important: Instruction includes [Do not bend].' ELSE '' END) || "
    "(CASE WHEN _u = 0 AND _s = 0 THEN ' No urgency keywords found in the instruction.' ELSE '' END)")))
Q["qure_q11"] = ("a0", _q11, ("VARCHAR",))

# q12: the words that are A or I, joined
Q["qure_q12"] = ("a0", "array_to_string(list_filter(string_split(a0, ' '), lambda _c: _c IN ('A', 'I')), '')", ("VARCHAR",))

# q13: comment analysis
_q13 = let("_cc", py_strip(f"replace(replace({py_lower('a0')}, 'urgent', ''), 'important', '')"),
           "'Original Comment: ' || a0 || ' ' || 'Cleaned Comment: ' || _cc || ' ' || 'Length: ' || CAST(length(a0) AS VARCHAR) || "
           f"', Words: ' || CAST({_words_len('a0')} AS VARCHAR) || ', Vowels: ' || "
           "CAST(length(_cc) - length(regexp_replace(_cc, '[aeiou]', '', 'g')) AS VARCHAR) || ' ' || 'Status: ' || "
           "(CASE WHEN contains(_cc, 'damaged') THEN 'Item Damaged' WHEN contains(_cc, 'late') THEN 'Late Delivery' "
           "ELSE 'No Issues' END)")
Q["qure_q13"] = ("a0", _q13, ("VARCHAR",))

# q14: the ellipse distance (its `distance` -- acos of a value in [0, 1], which cannot raise -- is
# not used: not computed)
_q14 = let("_ang", f"atan2(a1, a0)",
           py_round(py_sqrt(py_pow(f"(a0 - {d(1.0)} * {py_cos('_ang')})", d(2.0)) + " + "
                            + py_pow(f"(a1 - {d(1.0)} * {py_sin('_ang')})", d(2.0))), 4))
# (term1 is computed for its errors only -- an OverflowError of its ** -- as Python computes it)
_q14_checked = let("_t1", f"({py_pow(f'(a0 / {d(1.0)})', d(2.0))} + {py_pow(f'(a1 / {d(1.0)})', d(2.0))})",
                   f"(CASE WHEN _t1 IS NULL THEN NULL ELSE {_q14} END)")
Q["qure_q14"] = ("a0, a1", _q14_checked, ("DOUBLE", "DOUBLE"))

# q15: sentiment and redaction (the loop variable `word` keeps its last value, 'confidential')
_SENS = ("damaged", "late", "urgent", "confidential")
_q15_cc = py_strip(py_lower("a0"))
for _w in _SENS:
    _q15_cc = f"replace({_q15_cc}, {_lit(_w)}, '******')"
_q15_pos = " + ".join(py_count("_cc", w) for w in ("excellent", "good", "satisfied"))
_q15_neg = " + ".join(py_count("_cc", w) for w in ("bad", "delayed", "broken", "terrible"))
_q15_red = ("array_to_string(list_transform(string_split(a0, ' '), lambda _w: CASE WHEN "
            + py_lower("_w") + " IN ('damaged', 'late', 'urgent', 'confidential') THEN '****** ' ELSE 'confidential ' END), '')")
_q15 = let("_cc", _q15_cc, let("_p", f"({_q15_pos})", let("_n", f"({_q15_neg})", let("_lc", py_lower("a0"),
    "'Original Comment: ' || a0 || ' ' || 'Redacted Comment: ' || " + py_strip(_q15_red) + " || ' ' || 'Sentiment: ' || "
    "(CASE WHEN _p > _n THEN 'Positive' WHEN _n > _p THEN 'Negative' ELSE 'Neutral' END) || ' ' || 'Positive Words: ' || "
    "CAST(_p AS VARCHAR) || ', Negative Words: ' || CAST(_n AS VARCHAR) || "
    "(CASE WHEN contains(_lc, 'damaged') THEN ' Warning: The comment mentions a damaged item.' ELSE '' END) || "
    "(CASE WHEN contains(_lc, 'late') THEN ' Warning: The comment mentions late delivery.' ELSE '' END) || "
    "(CASE WHEN contains(_lc, 'confidential') THEN 'Confidential content detected: Handle with care.' ELSE '' END)"))))
Q["qure_q15"] = ("a0", _q15, ("VARCHAR",))

# q16 / q22: transport mode and return status (q16's nested if and q22's elif are the same)
_q16 = let("_sm", py_upper("a0"),
           "'Shipping Mode: ' || (CASE WHEN contains(_sm, 'AIR') THEN 'Air Transport' WHEN contains(_sm, 'RAIL') "
           f"THEN 'Rail Transport' ELSE 'Other Transport' END) || ', Return Status: ' || {_rs('a1')}")
Q["qure_q16"] = ("a0, a1", _q16, ("VARCHAR", "VARCHAR"))
Q["qure_q22"] = ("a0, a1", _q16, ("VARCHAR", "VARCHAR"))

# q17: shipment report (a date is never false: `not l_shipdate` is)
_q17 = let("_r", "(a2 - a1)", let("_c", "(a3 - a1)",
    "(CASE WHEN a0 = '' THEN 'Missing necessary data' ELSE "
    "'Shipping Mode: ' || " + let("_su", py_upper("a0"), "(CASE WHEN contains(_su, 'AIR') THEN 'Air Shipment' "
                                  "WHEN contains(_su, 'RAIL') THEN 'Rail Shipment' ELSE 'Other Shipment' END)")
    + " || chr(10) || 'Days Between Ship and Receipt: ' || CAST(_r AS VARCHAR) || chr(10) || 'Days to Commit: ' || "
    "CAST(_c AS VARCHAR) || chr(10) || 'Performance: ' || (CASE WHEN _r <= _c THEN 'On-time' ELSE 'Delayed' END) || chr(10) || "
    "'Return Status: ' || (CASE WHEN a4 = 'R' THEN 'Returned' ELSE 'Not Returned' END) || "
    f"(CASE WHEN a4 = 'R' THEN chr(10) || 'Return Penalty (in days): ' || {py_fixed(f'(CAST(_r AS DOUBLE) * {d(0.1)})', 2)} ELSE '' END) || "
    "(CASE WHEN _r > 30 THEN chr(10) || 'Warning: Excessive delay in shipment.' ELSE '' END) END)"))
Q["qure_q17"] = ("a0, a1, a2, a3, a4", _q17, ("VARCHAR", "DATE", "DATE", "DATE", "VARCHAR"))

# q18: a Fourier series of the price (Python's order: 2.0 * pi * k * o / period, left to right)
_PI = d(3.141592653589793)
_q18_terms = " + ".join(f"({py_div(d(1.0), d(k))} * {py_sin(f'({d(2.0)} * {_PI} * {d(k)} * a0 / {d(0.01)})')})"
                        for k in range(1, 6))
_q18 = let("_res", f"(({_q18_terms}) + {py_cos(f'(a0 / {d(0.01)})')} * {d(0.05)})",
           py_round(py_div("_res", f"({d(1.0)} + abs(a0) * {d(0.01)})"), 4))
Q["qure_q18"] = ("a0", _q18, ("DOUBLE",))

# q19: an id of the order and part keys
_q19 = ("(CASE WHEN a2 = '' THEN 'Missing ship mode' ELSE "
        f"{py_zfill('CAST(a0 AS VARCHAR)', 6)} || '-' || {py_zfill('CAST(a1 AS VARCHAR)', 6)} || '-' || "
        f"(CASE WHEN contains({py_upper('a2')}, 'VIP') THEN {py_upper('left(a2, 3)')} || '*' ELSE '' END) || "
        f"(CASE WHEN length(a2) > 5 THEN '-' || {py_upper('right(a2, 2)')} ELSE '' END) END)")
Q["qure_q19"] = ("a0, a1, a2", _q19, ("BIGINT", "BIGINT", "VARCHAR"))

# q20: price summary
Q["qure_q20"] = ("a0, a1, a2",
                 f"(CASE WHEN a1 < 0 OR {gt('a1', d(1.0))} OR a0 < 0 THEN 'Invalid price or discount' ELSE "
                 f"'Final Price: ' || {py_str_float(f'(a0 * ({d(1.0)} - a1))')} || ', ' || 'Quantity: ' || {py_str_float('a2')} || ', ' "
                 f"|| 'Order Type: ' || (CASE WHEN {gt('a2', d(50.0))} THEN 'Bulk Order' ELSE 'Regular Order' END) || ', ' || "
                 f"'Discount Category: ' || (CASE WHEN a1 < {d(0.1)} THEN 'Low Discount' ELSE 'High Discount' END) END)",
                 ("DOUBLE", "DOUBLE", "DOUBLE"))

# q21: logistic growth (carrying_capacity and time are ints: 100 * q, -0.03 * 5)
_q21 = let("_lg", py_div(f"({d(100)} * a1)", f"(a1 + ({d(100)} - a1) * {py_exp(f'(-{d(0.03)} * {d(5)})')})"),
           let("_tg", f"(_lg * {py_exp(f'(-{d(0.02)} * {d(5)})')})",
               py_round(f"(_tg + {d(1.5)} * a0 * {d(0.05)} - {py_pow('_tg', d(2.0))} * {d(0.01)})", 4)))
Q["qure_q21"] = ("a0, a1", _q21, ("DOUBLE", "DOUBLE"))

# q23: keyword check
_q23 = let("_cc", f"replace(replace({py_lower('a0')}, '!', ''), '@', '')",
           "(CASE WHEN contains(_cc, 'special') OR contains(_cc, 'urgent') THEN 'Keyword found in comment: ' || _cc "
           "ELSE 'No special keywords in comment: ' || _cc END)")
Q["qure_q23"] = ("a0", _q23, ("VARCHAR",))

# q24: mode and return status
Q["qure_q24"] = ("a0, a1", f"'Mode: ' || {py_upper(py_strip('a0'))} || ', Return Status: ' || {_rs('a1')}", ("VARCHAR", "VARCHAR"))

# q25: transport (is_urgent is always True)
Q["qure_q25"] = ("a0", let("_fm", py_upper(py_strip("a0")),
                 "(CASE WHEN contains(_fm, 'AIR') THEN 'Air transport ( URGENT)' WHEN contains(_fm, 'RAIL') "
                 "THEN 'Rail transport ( URGENT)' ELSE 'Other transport ( URGENT)' END)"), ("VARCHAR",))

# q26: truncated instruction and comment
_q26 = let("_ci", py_strip(py_lower("a0")), let("_cc", py_strip(py_upper("a1")),
    "(CASE WHEN length(_ci) > 20 THEN 'Instruction: ' || left(_ci, 20) || '... (truncated)' ELSE 'Instruction: ' || _ci END) || "
    "chr(10) || (CASE WHEN length(_cc) > 30 THEN 'Comment: ' || left(_cc, 30) || '... (truncated)' ELSE 'Comment: ' || _cc END)"))
Q["qure_q26"] = ("a0, a1", _q26, ("VARCHAR", "VARCHAR"))

# q27: regular / fast / slow
Q["qure_q27"] = ("a0", let("_k", "string_split(a0, ' ')[1]",
                 "(CASE WHEN _k = 'REG' THEN 'regular' WHEN _k IN ('AIR', 'MAIL') THEN 'fast' ELSE 'slow' END)"), ("VARCHAR",))

# ---- Zillow (QFusor's udfs.py) ----------------------------------------------------------
Z = {}
Z["strip"] = ("a0", py_strip("a0"), ("VARCHAR",))
Z["to_lower"] = ("a0", py_lower("a0"), ("VARCHAR",))
Z["replace_o_a"] = ("a0", "replace(a0, 'o', 'a')", ("VARCHAR",))
Z["strip_dollar_sign"] = ("a0", "ltrim(a0, '$')", ("VARCHAR",))
Z["strip_commas"] = ("a0", "replace(a0, ',', '')", ("VARCHAR",))
Z["to_int"] = ("a0", py_int("a0", "error('invalid literal for int()')"), ("VARCHAR",))
Z["add_one"] = ("a0", "(a0 + 1)", ("BIGINT",))
Z["sub_one"] = ("a0", "(a0 - 1)", ("BIGINT",))


def _before(x, mark):
    """x up to its first `mark` (all of x without one): x[:x.find(mark)] or x."""
    import re
    return f"(CASE WHEN contains({x}, {_lit(mark)}) THEN regexp_extract({x}, {_lit('^(.*?)' + re.escape(mark))}, 1, 's') ELSE {x} END)"


def _after_last(x, mark):
    """x from the character after the one following its last `mark` (all of x without one):
    s[s.rfind(mark) + len(mark) + 1:]"""
    import re
    return (f"(CASE WHEN contains({x}, {_lit(mark)}) THEN regexp_extract({x}, {_lit('^.*' + re.escape(mark) + '.?(.*)$')}, 1, 's') "
            f"ELSE {x} END)")


# extract_bd / extract_ba / extract_sqft: the number before ' bd' / ' ba' / ' sqft', after the last ',' (or 'ba ,')
Z["extract_bd"] = ("a0", py_int(_after_last(_before("a0", " bd"), ","), "-1"), ("VARCHAR",))
_ba = let("_f", py_float(_after_last(_before("a0", " ba"), ","), "NULL"),
          f"(CASE WHEN _f IS NULL OR isnan(_f) OR isinf({d(2.0)} * _f) THEN -1 "
          f"ELSE CAST(trunc(ceil({d(2.0)} * _f) / {d(2.0)}) AS BIGINT) END)")
Z["extract_ba"] = ("a0", _ba, ("VARCHAR",))
Z["extract_sqft"] = ("a0", py_int(f"replace({_after_last(_before('a0', ' sqft'), 'ba ,')}, ',', '')", "-1"), ("VARCHAR",))
Z["extract_price"] = ("a0", py_int("replace(substring(a0, 2), ',', '')", "-1"), ("VARCHAR",))
Z["extract_pcode"] = ("a0", f"coalesce({py_int_text('a0', 5)}, '')", ("VARCHAR",))
Z["extract_offer"] = ("a0", let("_o", py_lower("a0"),
                      "(CASE WHEN contains(_o, 'sale') THEN 'sale' WHEN contains(_o, 'rent') THEN 'rent' "
                      "WHEN contains(_o, 'sold') THEN 'sold' WHEN contains(_o, 'foreclose') THEN 'foreclosed' ELSE _o END)"),
                      ("VARCHAR",))

def bind_args(params, types, body):
    """body with each argument evaluated once, cast to its type: a0 as the lambda parameter _b0, ...
    (one-element lambdas, one per argument -- DuckDB reads a nested lambda's captured scalar, not a
    captured struct's field). A macro is expanded textually: nested calls of these (Zillow's Q14)
    would otherwise evaluate their arguments again for each use."""
    import re
    names = [x.strip() for x in params.split(",")]
    for i, n in enumerate(names):
        body = re.sub(rf"\b{n}\b", f"_b{i}", body)
    for i in reversed(range(len(names))):
        body = f"(list_transform([CAST({names[i]} AS {types[i]})], lambda _b{i}: {body})[1])"
    return body


# (each result as the UDF's declared type: a CASE of small integers is an INTEGER in DuckDB)
import suites as _suites
_RET = {n: r for n, _, _, r in _suites.qure_udfs() + _suites.zillow_udfs()}
MACROS = {n: (p, bind_args(p, t, f"CAST({nonnull(p, b)} AS {_RET[n]})")) for n, (p, b, t) in list(Q.items()) + list(Z.items())}
TYPES = {n: t for n, (_, _, t) in list(Q.items()) + list(Z.items())}
KIND = {n: "exact" for n in MACROS}
