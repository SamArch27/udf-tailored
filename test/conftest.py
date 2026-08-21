"""
Dumps the HiPy IR (hipy.ir.Module) produced for every UDF compiled during
the test run, one pair of files per compile() call:

    <output_dir>/<test_node_id>__<n>.ir.txt    (Module.__str__() - readable)
    <output_dir>/<test_node_id>__<n>.ir.json   (Module.serialize() - structured)

Works by wrapping hipy.compiler.compile itself, which is the single choke
point every test in this suite goes through (directly, or via
hipy.interpreter.check_prints) -- so no changes are needed to any test file.

Output directory defaults to <repo_root>/ir_dumps/, overridable with the
HIPY_IR_DUMP_DIR environment variable.
"""
import json
import os
import re

import pytest

import hipy.compiler as compiler

IR_DUMP_DIR = os.environ.get("HIPY_IR_DUMP_DIR", os.path.join(os.path.dirname(__file__), "..", "ir_dumps"))


def _sanitize(node_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", node_id)


@pytest.fixture(autouse=True)
def _dump_ir_for_every_compile(request, monkeypatch):
    os.makedirs(IR_DUMP_DIR, exist_ok=True)
    base_name = _sanitize(request.node.nodeid)
    call_index = {"n": 0}
    original_compile = compiler.compile

    def wrapped_compile(*args, **kwargs):
        module = original_compile(*args, **kwargs)
        if module is not None:
            idx = call_index["n"]
            call_index["n"] += 1
            stem = os.path.join(IR_DUMP_DIR, f"{base_name}__{idx}")
            try:
                with open(stem + ".ir.txt", "w") as f:
                    f.write(str(module))
            except Exception as e:
                print(f"[ir dump] failed to write {stem}.ir.txt: {e}")
            try:
                with open(stem + ".ir.json", "w") as f:
                    json.dump(module.serialize(), f, indent=2)
            except Exception as e:
                print(f"[ir dump] failed to write {stem}.ir.json: {e}")
        return module

    monkeypatch.setattr(compiler, "compile", wrapped_compile)
    yield