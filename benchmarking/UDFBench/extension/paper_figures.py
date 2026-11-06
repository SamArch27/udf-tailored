#!/usr/bin/env python3
"""Tables and figures for the paper from progressive.py's measurements.

    python benchmarking/UDFBench/extension/paper_figures.py --scans progressive_scans.csv \\
        --queries progressive_queries.csv --out paper/

Writes, for the UDF scans and the UDFBench queries:
  *_summary.csv / *_summary.tex    CPython, HiPy, Tailored and the speedups, per UDF / query
  *_progressive.csv / .tex         every step of each progression, its time and its speedup
  scans_times.pdf/.png             CPython / HiPy / Tailored, ns per row (log scale), by lane
  scans_speedup.pdf/.png           Tailored over CPython and over HiPy
  scans_progressive.pdf/.png       per lane: each step's speedup over HiPy
  queries_times / queries_speedup / queries_progressive   the same for the queries
Each value is the median over the measurement's rounds (a scan round's value is itself the median
of its runs; a query's is the median of all its runs but the warm-up). --queries and --scans take
comma-separated lists of CSV files.
"""
import argparse
import csv
import json
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter   # noqa: E402

# (the dataviz reference palette: three categorical slots, validated all-pairs; a 5-step one-hue
# ordinal ramp for the steps of a progression, validated --ordinal)
SERIES = {"cpython": "#2a78d6", "hipy": "#eb6834", "tailored": "#1baf7a"}
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
LANES = ["type", "shape", "structure", "none"]
LANE_TITLE = {"type": "Type specialization", "shape": "Shape specialization",
              "structure_hash": "Structure specialization (hash tables)",
              "structure_text": "Structure specialization (regex, tries)",
              "structure": "Structure specialization", "none": "No specialization"}
STEP_LABEL = {"hipy": "HiPy", "t_guard": "+ type specialization", "t_unbox": "+ object unboxing",
              "t_copy": "+ copy elision", "t_pipe": "+ operator pipelining", "general": "+ general passes",
              "s_guard": "+ shape guard", "s_fold": "+ constant folding",
              "x_phf": "+ perfect hash specialization", "x_bloom": "+ Bloom filter", "x_simd": "+ SIMD/vectorization",
              "x_hotcold": "+ hot/cold key separation", "x_regex": "+ regex compilation", "x_tries": "+ suffix trie",
              "tailored": "Tailored"}
CHAIN = ["hipy", "t_guard", "t_unbox", "t_copy", "t_pipe", "general", "s_guard", "s_fold", "x_phf", "x_bloom", "x_simd",
         "x_hotcold", "x_regex", "x_tries", "tailored"]
HIPY_FALLBACK = set()     # (UDFs HiPy cannot compile: its baseline hands every row to CPython)
VARIANT, SAME_AS_PREV = {}, set()
QUERY_UDFS = {}
CHAIN_VARIANTS = ["hipy", "t_guard", "t_unbox", "t_copy", "t_pipe", "s_guard", "s_fold", "x_phf", "x_bloom", "x_simd",
                  "x_hotcold", "x_regex", "x_tries", "tailored"]
LANE_SHORT = {"type": "Type", "shape": "Shape", "structure": "Structure", "none": "None"}
UDF_LABEL = {"cleandate_q12": "cleandate (q12)", "jsonparse_q14": "jsonparse (q14)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})


def load(path, key, value, scale=1.0):
    """{(item, step): median}, {item: lane or udfs}, {item: [steps in order]}, problems."""
    vals, info, steps, bad = defaultdict(list), {}, defaultdict(list), []
    global VARIANT
    VARIANT = {}
    rows = []
    for f in path.split(","):
        rows += list(csv.DictReader(open(f)))
    # (a query's first run in each invocation of run_queries.py is a warm-up -- cold file cache and
    # interpreter -- and is dropped: progressive.py runs the variants in chain order, CPython first,
    # and in reverse order every other round)
    warm = set()
    if "run" in (rows[0] if rows else {}):
        order = ["cpython"] + CHAIN_VARIANTS
        ran = defaultdict(set)
        for r in rows:
            ran[(r[key], r["round"])].add(r["variant"])
        for (it, rnd), vs in ran.items():
            vs = sorted(vs, key=order.index)
            warm.add((it, rnd, vs[-1] if int(rnd) % 2 else vs[0], "0"))
    for r in rows:
        if (r[key], r.get("round"), r["variant"], r.get("run")) in warm:
            continue
        if not r.get(value):
            bad.append((r[key], r["step"], "no time"))
            continue
        vals[(r[key], r["step"])].append(float(r[value]) * scale)
        VARIANT[(r[key], r["step"])] = r["variant"]
        info[r[key]] = r.get("lane") or r.get("udfs")
        if r["step"] not in steps[r[key]]:
            steps[r[key]].append(r["step"])
        if r.get("matches_cpython") == "False":
            bad.append((r[key], r["step"], "differs from CPython"))
    med = {k: statistics.median(v) for k, v in vals.items()}
    # (Tailored compiled to the same code as the step before it: one measurement, shown once)
    for it in list(steps):
        st = sorted((x for x in steps[it] if x != "cpython"), key=CHAIN.index)
        if len(st) >= 2 and st[-1] == "tailored" and VARIANT.get((it, "tailored")) == VARIANT.get((it, st[-2])) \
                and VARIANT.get((it, "tailored")) != "tailored":
            SAME_AS_PREV.add(it)
    for it in steps:
        steps[it] = sorted((s for s in steps[it] if s != "cpython"), key=CHAIN.index)
    return med, info, steps, bad


FINAL_PASS = {}       # {UDF: the pass its Tailored step adds, where Tailored is a step of its own}
PASS_SIGNS = [("batching", r"filter_join_lookup|batched_"), ("regex compilation", r"CompiledPattern \w+\([^;]*_scan"),
              ("suffix tries", r"[Ss]uffix[Tt]rie|suffix_trie|trie_")]


def find_final_passes(ext_dir, med_steps):
    """Which of Tailored's remaining passes (batching, regex compilation, suffix tries) changed
    each UDF's code at its Tailored step: from the generated code of that step and the one before."""
    import re
    for it, st in med_steps.items():
        if it in SAME_AS_PREV or len(st) < 2 or st[-1] != "tailored":
            continue
        udf = it.split("_q")[0] if not os.path.exists(os.path.join(ext_dir, f"udf_{it}.cpp")) else it
        path = os.path.join(ext_dir, f"udf_{udf}.cpp")
        if not os.path.exists(path):
            continue
        src = open(path).read()

        def body(v):
            m = re.search(rf"(?m)^namespace hipy_{re.escape(udf)}_{v} \{{\n", src)
            if m is None:
                return ""
            n = re.search(r"(?m)^(namespace hipy_\w+ \{|void hipy_register)", src[m.end():])
            return src[m.end(): m.end() + n.start()] if n else src[m.end():]
        a, b = body(VARIANT[(it, st[-2])]), body("tailored")
        found = [name for name, pat in PASS_SIGNS if len(re.findall(pat, b)) > len(re.findall(pat, a))]
        if "suffix tries" not in found and b.count("endswith(") < a.count("endswith("):
            found.append("suffix tries")            # (a suffix trie replaces the chain of endswith tests)
        if found:
            FINAL_PASS[it] = ", ".join(found)


def step_label(st, s, by_lane=True, it=None):
    if s == "tailored" and it is not None:
        passes = FINAL_PASS.get(it) if by_lane else ", ".join(sorted({p for u in QUERY_UDFS.get(it, []) if u in FINAL_PASS for p in FINAL_PASS[u].split(", ")}))
        if passes:
            return f"+ {passes} (Tailored)"
    # (a query's steps come from several lanes: without a type-lane UDF its pipelining step is the
    # general passes, and with both lanes the guards say which)
    if by_lane:
        return STEP_LABEL[s]
    if s == "t_pipe" and "t_guard" not in st:
        return STEP_LABEL["general"]
    return STEP_LABEL[s]


def fmt_x(v):
    return f"{v:.0f}×" if v >= 10 else f"{v:.1f}×"


def log_axis(ax, axis="x"):
    loc = LogLocator(base=10)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    if axis == "x":
        ax.set_xscale("log"); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="x", color=GRID, linewidth=0.5, which="major")
    else:
        ax.set_yscale("log"); ax.yaxis.set_major_locator(loc); ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", color=GRID, linewidth=0.5, which="major")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def ordered_items(info, by_lane):
    if by_lane:
        return [it for lane in LANES for it in sorted(i for i in info if info[i] == lane)]
    return sorted(info, key=lambda q: int(q[1:]) if q[1:].isdigit() else q)


def times_figure(med, info, out, name, unit, by_lane):
    items = ordered_items(info, by_lane)
    fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(items) + 0.7))
    h = 0.26
    for j, (s, label) in enumerate([("cpython", "CPython"), ("hipy", "HiPy"), ("tailored", "Tailored")]):
        ys = [i + (j - 1) * h for i in range(len(items))]
        xs = [med.get((it, s), float("nan")) for it in items]
        ax.barh(ys, xs, height=h * 0.86, color=SERIES[s], label=label, linewidth=0)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([UDF_LABEL.get(i, i) for i in items])
    ax.invert_yaxis()
    log_axis(ax, "x")
    ax.set_xlabel(unit)
    if by_lane:
        _lane_bands(ax, items, info)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7, handlelength=1.2)
    save(fig, out, name)


def _lane_bands(ax, items, info):
    start = 0
    for k in range(1, len(items) + 1):
        if k == len(items) or info[items[k]] != info[items[start]]:
            if k < len(items):
                ax.axhline(k - 0.5, color=INK2, linewidth=0.5)
            ax.text(1.0, (start + k - 1) / 2, " " + LANE_SHORT[info[items[start]]],
                    transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6.5, color=INK2, rotation=-90)
            start = k


def speedup_figure(med, info, out, name, by_lane):
    items = ordered_items(info, by_lane)
    fig, ax = plt.subplots(figsize=(3.4, 0.24 * len(items) + 0.7))
    h = 0.38
    top = 1.0
    for j, (base, label, color) in enumerate([("cpython", "over CPython", SERIES["cpython"]),
                                               ("hipy", "over HiPy", SERIES["hipy"])]):
        ys = [i + (j - 0.5) * h for i in range(len(items))]
        # (over HiPy is left out where HiPy runs the UDF in CPython: the JSON UDFs without a type)
        xs = [float("nan") if base == "hipy" and VARIANT.get((it, "hipy")) == "cpython" and it not in HIPY_FALLBACK
              else med[(it, base)] / med[(it, "tailored")] for it in items]
        ax.barh(ys, xs, height=h * 0.86, color=color, label=f"Tailored {label}", linewidth=0, left=0)
        top = max([top] + [x for x in xs if x == x])
        for y, x in zip(ys, xs):
            if x == x:
                ax.text(x * 1.04, y, fmt_x(x), va="center", ha="left", fontsize=5.5, color=INK2)
    ax.axvline(1, color=INK2, linewidth=0.6)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([UDF_LABEL.get(i, i) for i in items])
    ax.invert_yaxis()
    log_axis(ax, "x")
    ax.set_xlabel("speedup (log scale)")
    ax.set_xlim(right=top * 2.2)        # (room for the value labels)
    if by_lane:
        _lane_bands(ax, items, info)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.2)
    save(fig, out, name)


def _plot_steps(it, steps):
    """The steps drawn for one item: after HiPy; Tailored only where it is a step of its own."""
    st = [x for x in steps[it] if x != "hipy"]
    if it in SAME_AS_PREV:
        st = st[:-1]
    return st


def progressive_udf_figure(med, info, steps, out, name):
    # (the structure lane in two panels: its hash-table steps and its regex/trie steps -- no UDF
    # has both, and each panel's steps then fit the one-hue ramp)
    info = dict(info)
    for i in info:
        if info[i] == "structure":
            info[i] = "structure_text" if {"x_regex", "x_tries"} & set(steps[i]) else "structure_hash"
    order = ["type", "shape", "structure_hash", "structure_text"]
    lanes = [l for l in order if any(info[i] == l for i in info)]
    sizes = [sum(info[i] == l for i in info) for l in lanes]
    fig, axes = plt.subplots(len(lanes), 1, figsize=(3.4, 0.30 * sum(sizes) + 1.25 * len(lanes)),
                             gridspec_kw={"height_ratios": [s + 3.2 for s in sizes]})
    for ax, lane in zip(axes, lanes):
        items = sorted(i for i in info if info[i] == lane)
        drawn = {it: _plot_steps(it, steps) for it in items}
        lane_steps = [s for s in CHAIN if any(s in drawn[i] for i in items)]
        colors = {s: RAMP[round(k * (len(RAMP) - 1) / max(1, len(lane_steps) - 1))] for k, s in enumerate(lane_steps)}
        width = max(len(v) for v in drawn.values())
        h = 0.82 / width
        handles = {}
        for i, it in enumerate(items):
            for k, s in enumerate(drawn[it]):
                y = i - 0.41 + (k + 0.5) * h
                x = med[(it, "hipy")] / med[(it, s)]
                handles[s] = ax.barh([y], [x], height=h * 0.84, color=colors[s], linewidth=0)
            last = med[(it, "hipy")] / med[(it, drawn[it][-1])]
            tag = f"{fmt_x(last)}  {FINAL_PASS[it]}" if drawn[it][-1] == "tailored" and it in FINAL_PASS else fmt_x(last)
            ax.text(last * 1.05, i - 0.41 + (len(drawn[it]) - 0.5) * h, tag, va="center", ha="left",
                    fontsize=5.5, color=INK2)
        ax.axvline(1, color=INK2, linewidth=0.6)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([UDF_LABEL.get(i, i) for i in items])
        ax.invert_yaxis()
        ax.set_xscale("log")
        ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if t <= max(med[(it, "hipy")] / med[(it, s)] for it in items for s in drawn[it]) * 1.6]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        base = "HiPy" if any(i in HIPY_FALLBACK for i in items) or lane != "type" else "CPython (HiPy cannot compile JSON without a type)"
        rows = -(-len(lane_steps) // 2)
        ax.set_title(f"{LANE_TITLE[lane]}: speedup over {base}", fontsize=7.5, loc="left", color=INK, pad=6 + 9.5 * rows)
        labels = [STEP_LABEL[s] for s in lane_steps]
        ax.legend([handles[s] for s in lane_steps], labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
                  frameon=False, fontsize=5.8, handlelength=1.0, columnspacing=1.0, borderaxespad=0.2)
    axes[-1].set_xlabel("cumulative speedup (log scale)")
    fig.tight_layout(h_pad=1.2)
    save(fig, out, name)


def progressive_query_figure(med, steps, out, name, unit):
    """Small multiples, one per query: each step's time as a horizontal bar, top to bottom in the
    order the steps are added; the dashed line is CPython."""
    import textwrap
    items = sorted(steps, key=lambda q: int(q[1:]))
    cols = 3
    rows = -(-len(items) // cols)
    heights = [max(len(steps[q]) for q in items[r * cols:(r + 1) * cols]) for r in range(rows)]
    fig, axes = plt.subplots(rows, cols, figsize=(7.0, 0.16 * sum(heights) + 0.55 * rows),
                             gridspec_kw={"height_ratios": [h + 1.6 for h in heights]})
    for ax, q in zip(axes.flat, items):
        st = steps[q]
        ys = list(range(len(st)))
        xs = [med[(q, s)] for s in st]
        ax.barh(ys, xs, height=0.72, color=[RAMP[min(len(RAMP) - 1, round(k * (len(RAMP) - 1) / max(1, len(st) - 1)))]
                                           for k in range(len(st))], linewidth=0)
        if (q, "cpython") in med:
            ax.axvline(med[(q, "cpython")], color=SERIES["cpython"], linewidth=1.0, linestyle=(0, (3, 2)))
        labels = [step_label(st, s, False, q) for s in st]
        ax.set_yticks(ys)
        ax.set_yticklabels(["\n".join(textwrap.wrap(l, 26)) for l in labels], fontsize=5.0, linespacing=0.9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(xs + [med.get((q, "cpython"), 0)]) * 1.08)
        ax.tick_params(axis="x", labelsize=5.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{q}  ({fmt_x(med[(q, 'hipy')] / med[(q, 'tailored')])} over HiPy)", fontsize=6.8, loc="left", pad=3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(items):]:
        ax.axis("off")
    fig.text(0.5, 0.0, unit, ha="center", va="bottom")
    fig.legend(handles=[plt.Line2D([], [], color=SERIES["cpython"], linestyle=(0, (3, 2)), linewidth=1.0)],
               labels=["CPython"], loc="upper right", frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 0.985), h_pad=0.8, w_pad=0.6)
    save(fig, out, name)


def tables(med, info, steps, out, name, unit, digits, by_lane):
    items = ordered_items(info, by_lane) if by_lane else sorted(steps, key=lambda q: int(q[1:]))
    with open(os.path.join(out, f"{name}_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "lane" if by_lane else "udfs", f"cpython_{unit}", f"hipy_{unit}", f"tailored_{unit}",
                    "speedup_over_cpython", "speedup_over_hipy", "note"])
        for it in items:
            c, h, t = med[(it, "cpython")], med[(it, "hipy")], med[(it, "tailored")]
            note = "HiPy cannot compile it without a JSON type: runs in CPython" if VARIANT.get((it, "hipy")) == "cpython" \
                else "HiPy hands every row to CPython (fallback flag)" if it in HIPY_FALLBACK else ""
            w.writerow([it, info[it], f"{c:.{digits}f}", f"{h:.{digits}f}", f"{t:.{digits}f}", f"{c / t:.2f}", f"{h / t:.2f}", note])
    lines = [r"\begin{tabular}{ll rrr rr}", r"\toprule",
             rf"{'UDF' if by_lane else 'Query'} & {'Lane' if by_lane else 'UDFs'} & CPython & HiPy & Tailored & \multicolumn{{2}}{{c}}{{Speedup over}} \\",
             r"\cmidrule(lr){6-7}", rf" & & \multicolumn{{3}}{{c}}{{({unit})}} & CPython & HiPy \\", r"\midrule"]
    for it in items:
        c, h, t = med[(it, "cpython")], med[(it, "hipy")], med[(it, "tailored")]
        lab = UDF_LABEL.get(it, it).replace("_", r"\_")
        other = info[it] if by_lane else str(len(info[it].split("+")))
        no_hipy = by_lane and VARIANT.get((it, "hipy")) == "cpython"     # (JSON without a type: CPython)
        hipy_cell = r"\textit{n/a}" if no_hipy else f"{h:,.{digits}f}"
        over_hipy = r"\textit{n/a}" if no_hipy else rf"{h / t:.1f}$\times$"
        lines.append(rf"{lab} & {other} & {c:,.{digits}f} & {hipy_cell} & {t:,.{digits}f} & {c / t:.1f}$\times$ & {over_hipy} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, f"{name}_summary.tex"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(out, f"{name}_progressive.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "lane" if by_lane else "udfs", "step", "label", unit, "speedup_over_hipy", "speedup_over_previous"])
        for it in items:
            prev = None
            for s in steps[it]:
                v = med[(it, s)]
                w.writerow([it, info[it], s, step_label(steps[it], s, by_lane, it), f"{v:.{digits}f}", f"{med[(it, 'hipy')] / v:.2f}",
                            "" if prev is None else f"{prev / v:.2f}"])
                prev = v
    lines = [r"\begin{tabular}{l l r r}", r"\toprule", rf"{'UDF' if by_lane else 'Query'} & Step & {unit} & Cumulative \\", r"\midrule"]
    for it in items:
        for k, s in enumerate(steps[it]):
            v = med[(it, s)]
            lab = UDF_LABEL.get(it, it).replace("_", r"\_") if k == 0 else ""
            lines.append(rf"{lab} & {step_label(steps[it], s, by_lane, it)} & {v:,.{digits}f} & {med[(it, 'hipy')] / v:.2f}$\times$ \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, f"{name}_progressive.tex"), "w").write("\n".join(lines) + "\n")


def totals_outputs(path, out):
    """Each UDF scan's whole run time over its input: scans_totals.csv/.tex, scans_total_times."""
    med, info, steps, _ = load(path, "udf", "seconds")
    rows = {}
    for f in path.split(","):
        for r in csv.DictReader(open(f)):
            rows[r["udf"]] = int(r["rows"])
    items = ordered_items(info, True)
    with open(os.path.join(out, "scans_totals.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "lane", "rows", "cpython_s", "hipy_s", "tailored_s"])
        for it in items:
            w.writerow([it, info[it], rows[it]] + [f"{med[(it, s)]:.4f}" for s in ("cpython", "hipy", "tailored")])
    lines = [r"\begin{tabular}{ll r rrr}", r"\toprule",
             r"UDF & Lane & Rows & CPython & HiPy & Tailored \\", r" & & & \multicolumn{3}{c}{(s, whole input)} \\",
             r"\midrule"]
    for it in items:
        lab = UDF_LABEL.get(it, it).replace("_", r"\_")
        lines.append(rf"{lab} & {info[it]} & {rows[it]:,} & " + " & ".join(f"{med[(it, s)]:.3f}" for s in ("cpython", "hipy", "tailored"))
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "scans_totals.tex"), "w").write("\n".join(lines) + "\n")
    times_figure(med, info, out, "scans_total_times", "seconds over the UDF's input (log scale)", True)


def sweep_outputs(path, out):
    """The hint-correctness sweep: per UDF, Tailored's time as the share of rows whose hint holds
    goes from 0 to 100% (the rest made to fail their guards), against HiPy and CPython."""
    vals = defaultdict(list)
    lane, bad = {}, []
    missed = defaultdict(int)
    for r in csv.DictReader(open(path)):
        correct = round(100 * (1 - float(r["fail_rate"])))
        vals[(r["udf"], r["variant"], correct)].append(float(r["ns_per_row"]))
        lane[r["udf"]] = r["lane"]
        if r["matches_cpython"] == "False":
            bad.append((r["udf"], r["variant"], correct))
        if r["variant"] == "tailored" and r["lane"] == "type":
            missed[r["udf"]] += int(r.get("fallbacks") or 0) + int(r.get("type_retries") or 0)
    med = {k: statistics.median(v) for k, v in vals.items()}
    # (a type-lane UDF none of whose rows ever missed has no guard the flag can fail -- jpack only
    # builds JSON, it never parses any -- so its line would say nothing about wrong hints)
    unguarded = sorted(u for u in lane if lane[u] == "type" and missed[u] == 0)
    if unguarded:
        print(f"sweep: left out, no guard to fail: {', '.join(unguarded)}", flush=True)
    udfs = sorted((u for u in lane if u not in unguarded), key=lambda u: (LANES.index(lane[u]), u))
    pcts = sorted({k[2] for k in med if k[1] == "tailored"})
    base = lambda u, v: statistics.median([x for (uu, vv, _), x in med.items() if uu == u and vv == v])
    rows = []
    # (the baseline: the same code without the hint -- every pass on, the shapes or hot keys not
    # used ("nohint"); a type hint's is HiPy, which without its type hands every row to CPython)
    has = {u for (u, v, _) in med if v == "nohint"}
    for u in udfs:
        h, c = base(u, "nohint" if u in has else "hipy"), base(u, "cpython")
        t = {p: med[(u, "tailored", p)] for p in pcts if (u, "tailored", p) in med}
        even = next((p for p in pcts if p in t and t[p] <= h), None)
        rows.append((u, lane[u], c, h, t, t[pcts[0]] / h - 1, even))
    with open(os.path.join(out, "sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["udf", "lane", "cpython_ns", "no_hint_ns"] + [f"tailored_{p}pct_ns" for p in pcts]
                   + ["overhead_at_0pct", "break_even_pct"])
        for u, ln, c, h, t, ov, even in rows:
            w.writerow([u, ln, f"{c:.1f}", f"{h:.1f}"] + [f"{t.get(p, float('nan')):.1f}" for p in pcts]
                       + [f"{ov:.4f}", "" if even is None else even])
    lines = [r"\begin{tabular}{ll rr rrr rr}", r"\toprule",
             r"UDF & Lane & CPython & No hint & \multicolumn{3}{c}{Tailored, hint correct for} & Overhead & Break-even \\",
             r"\cmidrule(lr){5-7}", r" & & \multicolumn{2}{c}{(ns/row)} & 0\% & 50\% & 100\% & at 0\% & \\", r"\midrule"]
    for u, ln, c, h, t, ov, even in rows:
        lab = UDF_LABEL.get(u, u).replace("_", r"\_")
        cells = " & ".join(f"{t[p]:,.0f}" if p in t else "--" for p in (0, 50, 100))
        lines.append(rf"{lab} & {ln} & {c:,.0f} & {h:,.0f} & {cells} & {100 * ov:+.0f}\% & "
                     + ("--" if even is None else f"{even}\\%") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "sweep.tex"), "w").write("\n".join(lines) + "\n")
    cols = 6
    nrow = -(-len(udfs) // cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(7.0, 1.5 * nrow + 0.5), sharex=True)
    for ax, (u, ln, c, h, t, ov, even) in zip(axes.flat, rows):
        xs = [p for p in pcts if p in t]
        ax.plot(xs, [t[p] for p in xs], color=SERIES["tailored"], linewidth=1.6, marker="o", markersize=2.2)
        ax.axhline(h, color=SERIES["hipy"], linewidth=1.2)
        ax.axhline(c, color=SERIES["cpython"], linewidth=1.0, linestyle=(0, (3, 2)))
        ax.set_ylim(0, max(c, h, max(t.values())) * 1.1)
        ax.set_title(f"{UDF_LABEL.get(u, u)}\n{100 * ov:+.0f}% vs no hint at 0%", fontsize=6, loc="left", pad=2,
                     linespacing=1.1)
        ax.tick_params(labelsize=5)
        ax.set_xticks([0, 50, 100])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
    for i, ax in enumerate(list(axes.flat)[len(rows):], len(rows)):
        ax.axis("off")
        if i >= cols:                   # (the panel above an empty one keeps its x labels)
            axes.flat[i - cols].tick_params(labelbottom=True)
    fig.legend(handles=[plt.Line2D([], [], color=SERIES["tailored"], linewidth=1.6, marker="o", markersize=2.2),
                        plt.Line2D([], [], color=SERIES["hipy"], linewidth=1.2),
                        plt.Line2D([], [], color=SERIES["cpython"], linewidth=1.0, linestyle=(0, (3, 2)))],
               labels=["Tailored (with the hint)", "Same code without the hint (HiPy for a type hint)", "CPython"],
               loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.text(0.5, 0.005, "rows whose hint holds (%; the rest fail their guards)", ha="center", fontsize=7)
    fig.text(0.003, 0.5, "ns per row", rotation=90, va="center", fontsize=7)
    fig.tight_layout(rect=(0.012, 0.03, 1, 0.95), h_pad=0.6, w_pad=0.4)
    save(fig, out, "sweep")
    worst = max(rows, key=lambda r: r[5])
    print(f"sweep: {len(rows)} UDFs; largest overhead at 0% correct: {100 * worst[5]:+.1f}% ({worst[0]}); problems:",
          bad or "none")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans")
    ap.add_argument("--queries")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--extension-dir", help="the progressive build: names the pass each UDF's Tailored step adds")
    ap.add_argument("--sweep", help="the hint-correctness sweep's measurements (paper_experiments.py)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.scans:
        med, info, steps, bad = load(args.scans, "udf", "ns_per_row")
        print("scans:", len(info), "UDF inputs;", "problems:", bad or "none")
        if args.extension_dir:
            find_final_passes(args.extension_dir, steps)
            udfs = json.load(open(os.path.join(args.extension_dir, "manifest.json")))["udfs"]
            HIPY_FALLBACK.update(u for u, info in udfs.items() if "hipy" in (info.get("notes") or {}))
            print("Tailored's own pass:", FINAL_PASS)
        tables(med, info, steps, args.out, "scans", "ns/row", 0, True)
        times_figure(med, info, args.out, "scans_times", "ns per row (log scale)", True)
        speedup_figure(med, info, args.out, "scans_speedup", True)
        progressive_udf_figure(med, info, steps, args.out, "scans_progressive")
        if "seconds" in open(args.scans.split(",")[0]).readline():
            totals_outputs(args.scans, args.out)
    if args.queries:
        med, info, steps, bad = load(args.queries, "query", "seconds")
        print("queries:", len(info), "queries;", "problems:", bad or "none")
        QUERY_UDFS.update({q: info[q].split("+") for q in info})
        tables(med, info, steps, args.out, "queries", "s", 2, False)
        times_figure(med, info, args.out, "queries_times", "seconds (log scale)", False)
        speedup_figure(med, info, args.out, "queries_speedup", False)
        progressive_query_figure(med, steps, args.out, "queries_progressive", "seconds")


    if args.sweep:
        sweep_outputs(args.sweep, args.out)


if __name__ == "__main__":
    main()
