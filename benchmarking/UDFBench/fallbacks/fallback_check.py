#!/usr/bin/env python3
"""Counts, row by row, where UDFBench's JSON UDFs would fall back to CPython once compiled
with a single JSON type each (HiPy's compile_typed), on any UDFBench dataset size.

It simulates the fallback conditions in HiPy's cppbackend/builtin.h on the real query inputs:
simdjson rejecting the text (approximated: Python rejects it, a byte-order mark, NaN/Infinity,
a lone surrogate escape, nesting deeper than 256), the wrong root type, a value read with the
wrong type, and the ASCII-only string operations these UDFs use (str.lower, s[0]).

Usage:
    python3 fallback_check.py <UDFBench repo> <size> [<dataset dir>]
size: tiny | small | medium | large. The UDF sources come from the repo; the data from
<dataset dir>/csvs/<size> and <dataset dir>/externalfiles/<size> when given (the Zenodo archive's
layout), else from the repo's dataset/csvs/<size> and dataset/files/<size>.
The CSVs are read from <repo>/dataset/csvs/<size>/ and the external files from
<repo>/dataset/files/<size>/ (the Zenodo archive's layout; tiny ships with the repo).
Needs: duckdb, pandas. Prints one table; share that output.
"""
import collections, importlib.util, json, os, re, sys, time

import duckdb
import pandas as pd

REPO, SIZE = sys.argv[1], sys.argv[2]
CSV = os.path.join(REPO, "dataset", "csvs", SIZE)
FILES = os.path.join(REPO, "dataset", "files", SIZE)
if len(sys.argv) > 3:                       # e.g. the Zenodo archive's dataset/ directory
    CSV = os.path.join(sys.argv[3], "csvs", SIZE)
    FILES = os.path.join(sys.argv[3], "externalfiles", SIZE)
UDFS = os.path.join(REPO, "engines", "duckdb", "udfs", "scalar")

# ------------------------------------------------------------------ fallback conditions ---
SURR = re.compile(r'\\u[dD][89abAB][0-9a-fA-F]{2}(?!\\u[dD][c-fC-F])|(?<!\\u[dD][89abAB][0-9a-fA-F]{2})\\u[dD][c-fC-F][0-9a-fA-F]{2}')


def depth(v, d=1):
    if isinstance(v, list): return max([depth(x, d + 1) for x in v] or [d])
    if isinstance(v, dict): return max([depth(x, d + 1) for x in v.values()] or [d])
    return d


AFTER = False      # model this session's fixes: certainly-invalid JSON raises natively; lower() and
                   # s[0] cover any text


def certainly_invalid(t):              # builtin.h's json_certainly_invalid
    if t.startswith('\ufeff'): return True
    u = t.lstrip(' \t\n\r')
    if not u: return True
    c = u[0]
    if c in '{["': return False
    if c == '-' or '0' <= c <= '9':
        if u.startswith('-Infinity'): return False
        m = re.match(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?', u)
        return not m or bool(u[m.end():].strip(' \t\n\r'))
    for w in ('true', 'false', 'null', 'NaN', 'Infinity'):
        if c == w[0]: return not u.startswith(w) or bool(u[len(w):].strip(' \t\n\r'))
    return True


def parse(t):
    if AFTER and certainly_invalid(t):
        return None, None              # raises in compiled code: the UDF's except answers
    if t.startswith('﻿') or re.search(r'\b(NaN|Infinity)\b', t) or SURR.search(t):
        return None, 'not parsed by simdjson'
    try:
        v = json.loads(t)
    except Exception:
        return None, 'not JSON'
    if depth(v) > 256: return None, 'too deep'
    return v, None


def list_str(v):
    if not isinstance(v, list): return 'root not a list'
    if any(not isinstance(x, str) for x in v): return 'element not a str'


def jsoncount(t):                       # list[str]; only len() is read
    if not t: return None
    if ord(t[0]) >= 0x80 and not AFTER: return 'non-ASCII first char (s[0])'
    if t[0] != '[': return None
    v, e = parse(t)
    if e or v is None: return e
    if not isinstance(v, list): return 'root not a list'


def list_str_udf(t, lower=False):       # jsort, jsortvalues, removeshortterms, clean, jaccard
    if t is None or (lower and not t): return None
    v, e = parse(t)
    if e or v is None: return e
    e = list_str(v)
    if e: return e
    if lower and not AFTER and any(not x.isascii() for x in v): return 'non-ASCII name (str.lower)'
    if lower and AFTER and any('\u03a3' in x for x in v): return 'capital sigma (str.lower)'


def jsonparse_q14(t):                   # list[dict[str,str]]; reads item 0's 'value'
    v, e = parse(t)
    if e or v is None: return e
    if not isinstance(v, list): return 'root not a list'
    if not v: return None
    if not isinstance(v[0], dict): return 'first item not a dict'
    if 'value' in v[0] and not isinstance(v[0]['value'], str): return "'value' not a str"


def jsonparse_table(t):                 # dict[str,str]; reads 'publicationdoi', 'fundinginfo'
    v, e = parse(t)
    if e or v is None: return e
    if not isinstance(v, dict): return 'root not a dict'
    for k in ('publicationdoi', 'fundinginfo'):
        if k in v and not isinstance(v[k], str): return f"'{k}' not a str"


# ------------------------------------------------------------------ original UDFs ---
def udf(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(UDFS, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    f = getattr(m, name)
    return lambda *a: f(None, *a)


# ------------------------------------------------------------------ inputs ---
con = duckdb.connect()
for table, cols in [
    ("artifact_authorlists", "artifactid VARCHAR, authorlist VARCHAR"),
    ("artifact_authors", 'artifactid VARCHAR, affiliation VARCHAR, fullname VARCHAR, "name" VARCHAR, surname VARCHAR, rank INTEGER, authorid VARCHAR'),
    ("artifact_citations", "artifactid VARCHAR, target VARCHAR, citcount BIGINT"),
]:
    # a view over the CSV: rows stream through, nothing is loaded whole (artifact_authors is
    # 3 GB in 'large')
    names = ", ".join(f"'{c.split()[0].strip(chr(34))}': '{c.split()[1]}'" for c in cols.split(", "))
    con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_csv('{os.path.join(CSV, table + '.csv')}', "
                f"header=false, quote='\"', delim=',', columns={{{names}}})")


def col(sql):
    return [r[0] for r in con.execute(sql).fetchall()]


# Each case: (name, verdict function, rows, weight per row). Every row is judged twice: as the
# code stood (before) and with this session's fixes (after: AFTER = True).
results = []


def judge(name, f, rows, weight=1):
    global AFTER
    before, after, n = collections.Counter(), collections.Counter(), 0
    for t in rows:
        AFTER = False
        before[f(t)] += weight
        AFTER = True
        after[f(t)] += weight
        n += weight
    AFTER = False
    results.append((name, n, before, after))
    print(f"  checked {name}", file=sys.stderr, flush=True)


authorlist = col("SELECT authorlist FROM artifact_authorlists WHERE authorlist IS NOT NULL")
cit_join = "FROM artifact_citations c JOIN artifact_authorlists a USING (artifactid)"
judge("q8 jsoncount(target)", jsoncount, col(f"SELECT target {cit_join} WHERE target IS NOT NULL"))
judge("q8 jsoncount(authorlist)", jsoncount, col(f"SELECT authorlist {cit_join} WHERE authorlist IS NOT NULL"))
judge("q9/q16 jsoncount(authorlist)", jsoncount, authorlist)


def py_jsoncount(t):
    try:
        return len(json.loads(t)) if t[0] == '[' else 1
    except Exception:
        return None


counts = [py_jsoncount(t) for t in authorlist]
judge("q9 clean(authorlist)", lambda t: list_str_udf(t, lower=True),
      (t for t, n in zip(authorlist, counts) if n is not None and n <= 50))
lowerize, rst, jsv = udf("lowerize"), udf("removeshortterms"), udf("jsortvalues")
q16 = [lowerize(t) for t, n in zip(authorlist, counts) if n is not None and n < 7]
del authorlist, counts
judge("q16 removeshortterms(lowerize(authorlist))", list_str_udf, q16)
q16 = [rst(t) for t in q16]
judge("q16 jsortvalues(...)", list_str_udf, q16)
judge("q16 jsort(...)", list_str_udf, [jsv(t) for t in q16])
del q16


def stream(sql, i):
    cur = con.execute(sql)
    while True:
        batch = cur.fetchmany(100_000)
        if not batch:
            return
        for r in batch:
            yield r[i]


q14 = ("SELECT authorid, affiliation FROM artifact_authors WHERE affiliation IS NOT NULL AND affiliation <> '[]' "
       "AND authorid IS NOT NULL AND authorid <> '[]'")
judge("q14 jsonparse_q14(authorid,'value')", jsonparse_q14, stream(q14, 0))
judge("q14 jsonparse_q14(affiliation,'value')", jsonparse_q14, stream(q14, 1))

q7 = json.load(open(os.path.join(FILES, "pubmed_q7.txt"), encoding="utf-8"))
for c in ("citations", "authors"):
    judge(f"q7 jsoncount({c})", jsoncount, [r[c] for r in q7 if r.get(c) is not None])

kw, fs, st, ft, jp = (udf(n) for n in ("keywords", "filterstopwords", "stem", "frequentterms", "jpack"))
chain = lambda t: jp(ft(st(fs(kw(t))), 10))
arxiv = [t if isinstance(t, str) else None for t in pd.read_csv(os.path.join(FILES, "arxiv.csv"), header=None)[1]]
pubmed = [json.loads(l)["abstract"] for l in open(os.path.join(FILES, "pubmed.txt"), encoding="utf-8") if l.strip()]
a_terms, p_terms = [chain(t) for t in arxiv], [chain(t) for t in pubmed]
# jaccard runs on every (arxiv, pubmed) pair; a value's verdict doesn't depend on its partner,
# so each value is judged once and counted once per partner
judge("q18 jaccard(arxivterms, .)", list_str_udf, a_terms, weight=len(p_terms))
judge("q18 jaccard(., pmcterms)", list_str_udf, p_terms, weight=len(a_terms))

for q, f in (("q13", "crossref.txt"), ("q21", "data.txt")):
    lines = open(os.path.join(FILES, f), encoding="utf-8").read().splitlines()
    judge(f"{q} jsonparse(line, ...) table fn", jsonparse_table, lines)

# ------------------------------------------------------------------ report ---
print(f"UDFBench '{SIZE}', {time.strftime('%Y-%m-%d %H:%M')}")
print(f"{'UDF and input':45s} {'rows':>12s} {'before':>10s} {'after':>8s}  reasons after (before)")
tb = ta = 0
for name, n, before, after in results:
    fb, fa = (sum(v for k, v in c.items() if k) for c in (before, after))
    tb, ta = tb + fb, ta + fa
    why = ", ".join(f"{k}: {v}" for k, v in after.most_common() if k) or "-"
    why_b = ", ".join(f"{k}: {v}" for k, v in before.most_common() if k)
    print(f"{name:45s} {n:12d} {fb:10d} {fa:8d}  {why}" + (f"  ({why_b})" if why_b else ""))
print(f"{'total':45s} {'':12s} {tb:10d} {ta:8d}")
