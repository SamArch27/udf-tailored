# ---------------------------------------------------------------------
# hipy/regex_scanner.py: every generated matcher compiled with g++ and checked against Python's re
# on random ASCII subjects (search, anchored match at random positions, and findall for patterns
# that cannot match the empty string -- the uses builtin.h's CompiledPattern makes of it).
# ---------------------------------------------------------------------
import os, random, re, subprocess, tempfile
from hipy.regex_scanner import compile_scanner
import re._parser as P


def test_scanners_match_python():
    pats = [r"(?<!\d)[0-9]{6}(?!\d)", r"([\d.]+\b|\w+)", r"^[aeiouy][^aeiouy]$", r".*[^aeiouy][aeiouy][^aeiouywxY]$",
            r"[^aeiouy]*[aeiouy]+[^aeiouy](\w*)", r"([aeiouy])y", r"[aeiouy].", r"[aeiouy]", r"\d+", r"a|ab", r"(a|ab)c",
            r"x*", r"\bfoo\b", r"[^,]+", r"^\s*(\w+)", r".*?b", r"(?<=a)b", r"[a-c]{2,3}", r"\B\w", r"\d+$", r"(\d)?x",
            r"a.c", r"\s+", r"\W+", r"(a*)b", r"[.]+\b", r"$", r"^", r"a{0,2}?b", r"(\w)\b"]
    src = ['#include <cstdint>\n#include <cstddef>\n#include <algorithm>\n#include <cstdio>\n#include <string>\n#include <iostream>\n',
           'inline bool hipy_rx_in(const uint64_t* c, char ch) { const unsigned u = (unsigned char) ch; return (c[u >> 6] >> (u & 63)) & 1; }\n',
           'typedef bool (*Sc)(const char*, size_t, size_t, bool, size_t*);\n']
    names, unsupported = [], []
    for i, p in enumerate(pats):
        r = compile_scanner(p, f"rx{i}")
        if r is None:
            unsupported.append(p); names.append(None); continue
        src.append(r[0]); names.append(r[1])
    src.append("Sc table[] = {" + ",".join(n or "nullptr" for n in names) + "};\n")
    src.append(r'''
    int main() {
        std::string line;
        while (std::getline(std::cin, line)) {
            // line: <pattern index> <mode> <subject>   mode: s=search from 0, m<k>=anchored at k, f=findall
            size_t sp1 = line.find(' '), sp2 = line.find(' ', sp1 + 1);
            int idx = std::stoi(line.substr(0, sp1)); std::string mode = line.substr(sp1 + 1, sp2 - sp1 - 1);
            std::string s = line.substr(sp2 + 1);
            Sc f = table[idx]; size_t ov[4];
            if (mode == "f") {
                size_t i = 0; std::string out;
                while (i <= s.size() && f(s.data(), s.size(), i, false, ov)) {
                    out += "[" + s.substr(ov[0], ov[1]-ov[0]) + "|" + (ov[2]==SIZE_MAX ? std::string("-") : s.substr(ov[2], ov[3]-ov[2])) + "]";
                    i = ov[1];
                }
                std::cout << out << "\n";
            } else {
                size_t k = mode[0] == 'm' ? std::stoul(mode.substr(1)) : 0;
                bool ok = f(s.data(), s.size(), k, mode[0] == 'm', ov);
                if (!ok) std::cout << "none\n";
                else std::cout << ov[0] << "," << ov[1] << "," << (ov[2]==SIZE_MAX ? -1 : (long)ov[2]) << "," << (ov[3]==SIZE_MAX ? -1 : (long)ov[3]) << "\n";
            }
        }
    }
    ''')
    d = tempfile.mkdtemp()
    open(os.path.join(d, "rx.cpp"), "w").write("".join(src))
    subprocess.run(["g++", "-std=c++20", "-O1", os.path.join(d, "rx.cpp"), "-o", os.path.join(d, "rx"), "-w"], check=True)
    random.seed(7)
    alpha = "aeiouybcdxyY01234567 89._,-\tfoo\n"
    cases, expect = [], []
    for t in range(20000):
        i = random.randrange(len(pats))
        if names[i] is None: continue
        s = "".join(random.choice(alpha) for _ in range(random.randrange(0, 14))).replace("\n", "\x0b" if random.random() < .5 else "\n")
        if "\n" in s[:-1]: s = s.replace("\n", " ")       # (lines are the transport; a trailing \n can't be sent either)
        s = s.rstrip("\n")
        rx = re.compile(pats[i])
        nonempty = P.parse(pats[i]).getwidth()[0] > 0
        r = random.random()
        if r < .4 and nonempty:
            mode = "f"
            out = ""
            for m in rx.finditer(s):
                g = m.group(1) if rx.groups else None
                out += "[" + m.group(0) + "|" + ("-" if (g is None) else g) + "]"
            exp = out
        elif r < .7:
            mode = "s"; m = rx.search(s)
            exp = "none" if not m else f"{m.start()},{m.end()},{m.start(1) if rx.groups else -1},{m.end(1) if rx.groups else -1}"
        else:
            k = random.randrange(0, len(s) + 1); mode = f"m{k}"; m = rx.match(s, k)
            exp = "none" if not m else f"{m.start()},{m.end()},{m.start(1) if rx.groups else -1},{m.end(1) if rx.groups else -1}"
        cases.append(f"{i} {mode} {s}"); expect.append(exp)
    out = subprocess.run([os.path.join(d, "rx")], input="\n".join(cases) + "\n", capture_output=True, text=True).stdout.split("\n")
    bad = [(c, e, o) for c, e, o in zip(cases, expect, out) if e != o]
    assert not bad, [(pats[int(b[0].split()[0])], b) for b in bad[:5]]
    assert unsupported == [r"(\d)?x"]   # (a repeated group: PCRE2 only)
