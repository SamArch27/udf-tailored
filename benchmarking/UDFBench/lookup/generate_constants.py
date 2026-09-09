#!/usr/bin/env python3
"""Print C++ constants from the vendored Python UDFs; never reads the database."""
import ast
import json
import random
import string
from pathlib import Path

udfs = Path(__file__).resolve().parent / "udfs"

def literal(filename, variable):
    tree = ast.parse((udfs / filename).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == variable
            for target in node.targets
        ):
            value = node.value
            if isinstance(value, ast.Call):  # _stopwords = set([...])
                value = value.args[0]
            return ast.literal_eval(value)
    raise ValueError(f"{variable} not found in {filename}")

# The sweep's key sets have to exist at compile time, because frozen builds its
# table during constant evaluation.  They are generated here rather than in the
# benchmark so that both see the same keys; the benchmark reads them back with
# keys_of() and draws its probes from them.
SWEEP_LENGTHS = (3, 6, 12)
SWEEP_COUNTS = (8, 64, 512, 4096)

def sweep_keys(length, count):
    rng = random.Random(length * 1000003 + count)
    seen, keys = set(), []
    while len(keys) < count:
        word = "".join(rng.choice(string.ascii_lowercase) for _ in range(length))
        if word not in seen:
            seen.add(word)
            keys.append(word)
    return keys

rates = literal("converttoeuro.py", "euro_equals")
stopwords = sorted(set(literal("filterstopwords.py", "_stopwords")))
quote = lambda s: json.dumps(s, ensure_ascii=False)

# The frozen entries carry the SAME index as the vectors below, so a rate
# lookup through frozen is indexed identically to every other structure.
def entries(name, keys):
    print(f"inline constexpr std::array<std::pair<frozen::string, int32_t>, {len(keys)}> {name}_entries = {{{{")
    print(",\n".join(f"  {{{quote(key)}, {index}}}" for index, key in enumerate(keys)))
    print("}};")
    print(f"inline constexpr auto {name}_frozen = frozen::make_unordered_map({name}_entries);")

print("#pragma once\n#include <array>\n#include <cstdint>\n#include <string>\n#include <utility>\n#include <vector>")
print("#include <frozen/string.h>\n#include <frozen/unordered_map.h>\nnamespace constants {")
print("inline const std::vector<std::string> currencies = {")
print(",\n".join(quote(key) for key in rates))
print("};\ninline const std::vector<double> rates = {")
print(", ".join(repr(value) for value in rates.values()))
print("};\ninline const std::vector<std::string> stopwords = {")
print(",\n".join(quote(key) for key in stopwords))
print("};")
entries("currency", list(rates))
entries("stopword", stopwords)

for length in SWEEP_LENGTHS:
    for count in SWEEP_COUNTS:
        entries(f"sweep_{length}_{count}", sweep_keys(length, count))

# The keys themselves are not emitted twice: the benchmark rebuilds the list
# from the frozen entries, whose value is the key's index.
print("""
template <class Entries>
inline std::vector<std::string> keys_of(const Entries& entries) {
    std::vector<std::string> keys(entries.size());
    for (const auto& entry : entries) keys[entry.second].assign(entry.first.data(), entry.first.size());
    return keys;
}

template <class F>
inline void for_each_sweep_set(F apply) {""")
for length in SWEEP_LENGTHS:
    for count in SWEEP_COUNTS:
        name = f"sweep_{length}_{count}"
        print(f"    apply({length}, {count}, {name}_entries, {name}_frozen);")
print("}")
print("} // namespace constants")
