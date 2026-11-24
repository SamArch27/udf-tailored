import os
import re
import pathlib
import sys
import textwrap
from typing import Any, Dict

from jinja2 import Template, FileSystemLoader, Environment
from hipy import ir
from hipy.opt import stream_producers

current_dir = os.path.dirname(os.path.realpath(__file__))

# Construct the path to the template folder relative to the current module's directory
template_dir = os.path.join(current_dir, 'templates')
template_loader = FileSystemLoader(searchpath=template_dir)
env = Environment(loader=template_loader)

import subprocess


def write_compile_run_cpp(code, release=False):
    standalone_project_path = f"{pathlib.Path(__file__).parent.resolve()}/../../cppbackend"
    standalone_build_path = f"{standalone_project_path}/build-debug" if not release else f"{standalone_project_path}/build-release"
    if "HIPY_STANDALONE_SOURCE" in os.environ:
        standalone_project_path = os.environ["HIPY_STANDALONE_SOURCE"]
    if "HIPY_STANDALONE_BUILD" in os.environ:
        standalone_build_path = os.environ["HIPY_STANDALONE_BUILD"]

    # Write the C++ code to a file
    with open(f'{standalone_project_path}/standalone.cpp', 'w') as file:
        file.write(code)

    cmake_command = ['cmake', '--build', standalone_build_path, '--target', 'standalone']
    cmake_process = subprocess.Popen(cmake_command, stderr=subprocess.PIPE)
    cmake_output, cmake_error = cmake_process.communicate()

    if cmake_process.returncode != 0:
        return (None, cmake_error.decode('utf-8'), cmake_process.returncode)

    # Run the compiled binary
    print(f"env PYTHONPATH={':'.join(sys.path)} {standalone_build_path}/standalone")
    run_command = [f'{standalone_build_path}/standalone']
    # The binary embeds libpython. Left to itself, the embedded interpreter looks for its
    # standard library relative to the binary's own path, and in a build directory finds
    # nothing ("Could not find platform dependent libraries <exec_prefix>": no lib-dynload, so
    # no _decimal, _datetime, ...) -- or the wrong Python's. Point it at the installation of the
    # Python running this (sys.base_prefix: the real one behind a venv, whose site-packages
    # still arrive through PYTHONPATH), unless HIPY_PYTHONHOME says otherwise.
    python_home = os.environ.get("HIPY_PYTHONHOME", sys.base_prefix)
    run_process = subprocess.Popen(run_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   env={"PYTHONPATH": ':'.join(sys.path), "PYTHONHOME": python_home})
    run_output, run_error = run_process.communicate()

    return (run_output.decode('utf-8'), run_error.decode('utf-8'), run_process.returncode)


def get_column_builder(t):
    match t:
        case ir.BoolType():
            return "builtin::tabular::BoolColumnBuilder"
        case ir.IntType():
            return "builtin::tabular::Int64ColumnBuilder"
        case ir.IntegerType(width=w):
            match w:
                case 8:
                    return "builtin::tabular::Int8ColumnBuilder"
                case 16:
                    return "builtin::tabular::Int16ColumnBuilder"
                case 32:
                    return "builtin::tabular::Int32ColumnBuilder"
                case 64:
                    return "builtin::tabular::Int64ColumnBuilder"
        case ir.FloatType(width=w):
            match w:
                case 32:
                    return "builtin::tabular::Float32ColumnBuilder"
                case 64:
                    return "builtin::tabular::Float64ColumnBuilder"
                case _:
                    raise NotImplementedError(f"Float width {w} not implemented")
        case ir.StringType():
            return "builtin::tabular::StrColumnBuilder"
        case ir.ListType(element_type=element_type):
            return f"builtin::tabular::ListColumnBuilder<{get_column_builder(element_type)}>"
        case _:
            raise NotImplementedError(f"Type {t} not implemented")


def get_column_accessor(t):
    match t:
        case ir.BoolType():
            return "builtin::tabular::BoolColumnAccessor"
        case ir.IntType():
            return "builtin::tabular::Int64ColumnAccessor"
        case ir.IntegerType(width=w):
            match w:
                case 8:
                    return "builtin::tabular::Int8ColumnAccessor"
                case 16:
                    return "builtin::tabular::Int16ColumnAccessor"
                case 32:
                    return "builtin::tabular::Int32ColumnAccessor"
                case 64:
                    return "builtin::tabular::Int64ColumnAccessor"
        case ir.FloatType(width=w):
            match w:
                case 32:
                    return "builtin::tabular::Float32ColumnAccessor"
                case 64:
                    return "builtin::tabular::Float64ColumnAccessor"
                case _:
                    raise NotImplementedError(f"Float width {w} not implemented")
        case ir.StringType():
            return "builtin::tabular::StrColumnAccessor"
        case ir.ListType(element_type=element_type):
            return f"builtin::tabular::ListColumnAccessor<{get_column_accessor(element_type)}>"
        case _:
            raise NotImplementedError(f"Type {t} not implemented")


def get_duckdb_type(t):
    """(LogicalType expression, physical C++ type) for one primitive IR
    type, as DuckDB's vectorized-UDF interface sees it: what to declare
    in the CreateVectorizedFunction registration, and what element type
    Vector data of that logical type is physically stored as
    (UnifiedVectorFormat::GetData<T> / FlatVector::GetData<T>).

    Only primitives are supported (bool, the integer widths, float32/64,
    string) -- lists/dicts/records/columns have no single-vector DuckDB
    representation this wrapper knows how to read or produce."""
    def logical(id_):
        return f"duckdb::LogicalType(duckdb::LogicalTypeId::{id_})"

    match t:
        case ir.BoolType():
            return logical("BOOLEAN"), "bool"
        case ir.IntType():
            return logical("BIGINT"), "int64_t"
        case ir.IntegerType(width=w):
            match w:
                case 8:
                    return logical("TINYINT"), "int8_t"
                case 16:
                    return logical("SMALLINT"), "int16_t"
                case 32:
                    return logical("INTEGER"), "int32_t"
                case 64:
                    return logical("BIGINT"), "int64_t"
        case ir.FloatType(width=w):
            match w:
                case 32:
                    return logical("FLOAT"), "float"
                case 64:
                    return logical("DOUBLE"), "double"
        case ir.StringType():
            return logical("VARCHAR"), "duckdb::string_t"
        case ir.DateType():
            # (DuckDB's date_t: its int32 days since 1970-01-01, the same four bytes)
            return logical("DATE"), "int32_t"
    raise NotImplementedError(f"no DuckDB vectorized-UDF mapping for type {t}")



# Operations a try body may contain and still be certain not to fail: no exception, no
# hipy_fail_try, no fallback request. Python's slicing clamps its bounds, concatenation and
# comparison of strings cannot raise.
_CANNOT_FAIL_BUILTINS = {
    "scalar.string.substr", "scalar.string.concatenate", "scalar.string.concat_n",
    "scalar.string.length", "scalar.string.char_length",
    "shape.digits_to_int",      # (n digits the shape guarantees: digit arithmetic, no parse) "scalar.string.compare.eq", "scalar.string.compare.neq",
    "scalar.int.compare.eq", "scalar.int.compare.neq", "scalar.int.compare.lt", "scalar.int.compare.gt",
    "scalar.int.compare.lte", "scalar.int.compare.gte", "scalar.bool.not", "scalar.bool.and", "scalar.bool.or",
}


def _try_body_cannot_fail(fn_ref: ir.SSAValue) -> bool:
    ref = fn_ref.producer
    if not isinstance(ref, ir.FunctionRef):
        return False
    for o in ref.func.body.ops:
        if isinstance(o, (ir.Constant, ir.MakeRecord, ir.RecordGet, ir.Return)):
            continue
        if isinstance(o, ir.CallBuiltin) and o.name in _CANNOT_FAIL_BUILTINS:
            continue
        return False
    return True

class CPPBackend:
    def __init__(self, fn_name, module: ir.Module, release=False):
        self.unique_id = 0
        self.release = release
        self.fn_name = fn_name
        self.module = module
        self.enable_python = False
        self.enable_arrow = False
        self.enable_numpy = False
        self.global_constants = ""
        self.global_py_constants = {}
        self.last_use = {}
        # Set fresh per function by generate_function, mirroring self.last_use
        # above: the loop-carried accumulator (fn.args[1], when fn qualifies
        # per loop_accumulator_by_value) whose RecordGet reads inside this
        # function's own body are safe to bind as a mutable reference instead
        # of `const&` -- see the ir.RecordGet case in generate_op for why
        # that's required for std::move on it to actually move.
        self._current_safe_record = None
        self._owned_records = set()
        # Names of functions that are the `try` half of a try_except op
        # (filled by generate_module). While generating one of them,
        # _in_try_fn is set and _try_fn_ret holds its C++ result type, so
        # builtins with a non-throwing "try" form (json.loads, int(), ...)
        # report failure by flagging builtin::hipy_fail_try() and returning
        # a default result instead of throwing -- see the try_except case
        # in generate_builtin and builtin_commons.h's hipy_fail_try.
        self.try_fns = set()
        self._in_try_fn = False
        self._try_fn_ret = ""
        # pattern text -> already-hoisted __hipy_reN global name, so two
        # re.* ops (anywhere in the module -- across call sites, across
        # specializations of the same source function, or entirely
        # unrelated UDFs) that share the identical pattern text compile
        # exactly one CompiledPattern global between them, instead of
        # independently minting and PCRE2-compiling their own. See
        # generate_re_builtin's own comment for why this was previously
        # missing despite the exact intent being documented right there.
        self.re_pattern_cache = {}
        # (kind, generated-C++-type, value) -> the first occurrence's own
        # result variable name, for every hoisted string/set/frozenset/
        # dict ir.Constant -- the same "same content, multiple
        # occurrences" duplication the regex cache above fixes, but for
        # constant-literal globals (see each ir.Constant case's own
        # comment below). A literal traced once per inlined copy of a
        # helper function (e.g. UDFBench's ~2500-entry stopwords set,
        # traced fresh for each of a function's several compiled
        # specializations) previously became that many independent
        # globals, each separately constructed at static-init time.
        self.constant_global_cache = {}
        # Computed lazily (see loop_accumulator_by_value below) on first
        # use, since it requires a whole-module scan and most modules
        # never ask for it before the first "list.iter"/
        # "scalar.string.iter" or function signature is generated.
        self._loop_accumulator_by_value = None

    @staticmethod
    def _all_ops_recursive(ops):
        """Yields every op in `ops`, plus every op nested inside an
        ir.IfElse's ifBody/elseBody found there, recursively -- e.g. a
        "list.iter" call sitting inside an `if`/`else` branch is still
        found. Mirrors hipy/opt/escape_analysis.py's own _all_ops
        exactly (kept as a separate, local copy rather than importing a
        "private" name from that module, since the two passes are
        otherwise independent)."""
        for op in ops:
            yield op
            for nested in op.get_nested_blocks():
                yield from CPPBackend._all_ops_recursive(nested.ops)

    @property
    def loop_accumulator_by_value(self):
        """The set of ir.Function objects whose 2nd parameter -- the
        loop-carried accumulator, by the calling convention "list.iter"/
        "scalar.string.iter"'s own codegen below establishes (their
        callee's own parameter order is always closure, accumulator,
        element) -- is safe to receive by value instead of by const
        reference, and correspondingly safe to std::move at its one
        call site.

        A function qualifies only if it is the loop-body callee of
        EXACTLY ONE "list.iter"/"scalar.string.iter" op in the whole
        module, referenced with no closure capture of its own
        (FunctionRef(closure=None) -- the only shape either op's own
        codegen ever builds; see generate_builtin's own cases below).
        With exactly one call site, that call site's own codegen (look
        for `std::move` in the "list.iter"/"scalar.string.iter" cases
        below) always immediately overwrites its own accumulator
        variable with the callee's return value -- on *every*
        iteration, not just the last -- so the value passed in on any
        given call is provably dead the instant that call happens.
        That's what makes moving it in at the call site sound with no
        further per-value analysis, and receiving it by value inside
        the function is what then lets the function's own body treat
        fields read out of it (via RecordGet) as safe to move too --
        see _scan_last_use_block's matching special case -- turning the
        loop's genuinely hard inner-body copies (e.g. str.join's
        per-iteration "prepend the growing accumulator" concat,
        previously stuck at a full string copy every single iteration
        because a `const&` parameter can never be moved out of, no
        matter how obviously dead the caller's own copy is) into
        ordinary, already-audited moves.

        A function referenced from more than one call site (were
        list_patterns or some future pass ever to reuse one loop body
        across several "list.iter"/"scalar.string.iter"s) is excluded:
        ambiguous which single call site's "always overwritten"
        guarantee would even apply, and nothing here checks that, so
        the safe default is to leave such a function's accumulator
        exactly as const-reference as before. Every UDFBench loop body
        observed so far has exactly one call site (each is its own
        freshly-generated, uniquely-named function -- fused_list_N,
        loop_fnN, ...), so this is expected to fire broadly rather than
        being a rare exception.

        Computed once per CPPBackend instance (one instance per
        compiled module, see generate_module), read-only over the IR,
        cached after the first call."""
        if self._loop_accumulator_by_value is None:
            call_counts = {}
            excluded = set()
            for fn in self.module.block.ops:
                for op in self._all_ops_recursive(fn.body.ops):
                    if isinstance(op, ir.CallBuiltin) and op.name in ("list.iter", "scalar.string.iter", "json.list_iter",
                                                                       *stream_producers.STREAM_ITERS):
                        match op.args[0].producer:
                            case ir.FunctionRef(func=loop_func, closure=None):
                                call_counts[loop_func] = call_counts.get(loop_func, 0) + 1
                            case ir.FunctionRef(func=loop_func):
                                excluded.add(loop_func)
                            case _:
                                pass
            self._loop_accumulator_by_value = {
                fn for fn, count in call_counts.items() if count == 1 and fn not in excluded
            }
        return self._loop_accumulator_by_value

    def _compute_last_use(self, fn: ir.Function):
        """Returns {SSAValue: {Operation, ...}}: for every value this
        function computes, the *set* of ops that are each a genuine last
        use of it along some execution path through this function, in
        forward execution order -- recursing into nested ir.IfElse
        branches (see _scan_last_use_block below), so a value produced
        and consumed entirely inside one branch (e.g. a list built and
        indexed only inside an `if`) gets a genuine, branch-local
        last-use entry instead of none at all.

        A set, rather than one op, because a value's "last use" is a
        property of an execution *path*, not of the value alone: when a
        value is read from more than once inside one of two mutually
        exclusive branches (or in two sibling/nested branches that each
        happen to read it), each branch's own truly-last read is
        correct *on that branch's path* -- but at runtime only one
        branch ever executes per call, so there is no single op that is
        "the" last use across every possible call. Recording only one
        (the old behavior, a plain assignment) meant whichever branch
        _scan_last_use_block happened to visit last silently clobbered
        every other branch's equally-valid entry, so maybe_move/
        maybe_move_element's `is` check only ever fired for that one
        branch's own read, even though every other branch's own read is
        just as dead-afterward on its own path (found via
        test_cleandate: a 2-way-branching split() result indexed twice
        in one branch and once in another never moved except in
        whichever branch happened to be scanned last). Checking
        membership (`op in last_use.get(v, ())`) instead of identity
        fixes this: every entry this scan adds is independently proven
        correct at the point it's added (see _scan_last_use_block's own
        docstring), so a set of them is sound to check membership
        against -- `op` executing at all already means we're on
        whichever path made that particular entry valid.

        Excludes a value produced by the ir.Function itself, i.e. this
        function's own parameters -- those are already taken by const
        reference, per generate_param_type, so there's nothing to gain
        by ever wrapping one in std::move. hipy/opt/eager_free.py's own
        reverse scan is a *different* pass (it decides where to
        .reset() a ref_ptr) and intentionally stays top-level-only for
        its own reasons; this one doesn't need to match its scope.

        Also excludes a value produced by an ir.Constant whose type is
        ir.StringType, or whose constant value is a set/frozenset/dict:
        unlike every other per-call value a function body computes,
        generate_op's own ir.Constant case (below) hoists a *string*
        constant's result, or a constant-foldable *set* or *dict*
        literal's result, out to self.global_constants -- a single
        process-lifetime C++ global, initialized once, shared by *every*
        call to this function (and every other function that happens to
        reference the identical constant) -- not a fresh local
        recomputed on each invocation the way this whole analysis
        otherwise assumes per function. This was found the hard way: an
        earlier version of this pass moved a join separator's " " string
        constant out of a closure record on its first use, leaving the
        shared global itself moved-from (empty) for every subsequent
        call -- 'sortname("x y")' silently became "xy" starting on the
        second call. Every other producer this scan sees is a genuine
        per-call local, so this is the one deliberate, narrow carve-out.

        A for-loop is represented as a single, opaque "call this
        function once per element" op (e.g. "list.iter"/
        "scalar.string.iter" in generate_builtin): such an op's *single*
        IR-level use of its closure/accumulator arguments is exactly why
        this scan is safe by construction for those two, while still
        being unsafe to build a *codegen-level* move around inside such
        an op's own generated C++ (its argument text is emitted once but
        executes once per loop iteration) -- which is exactly why
        maybe_move only ever fires for an explicit, audited whitelist of
        single-shot ops (MakeRecord, list.append, set.insert, dict.set),
        never generically."""
        last_use = {}
        # The one value a RecordGet is allowed to read *without*
        # disqualifying the result from ever being moved -- see the
        # RecordGet case below and loop_accumulator_by_value's own
        # docstring for the full argument. None (the ordinary case, and
        # the entire story before this fn's by-value exception existed)
        # for any function not in that set, or for its closure
        # parameter (args[0]), which is always still excluded.
        safe_record = fn.args[1] if fn in self.loop_accumulator_by_value else None
        self._owned_records = self._find_owned_records(fn)
        self._scan_last_use_block(fn.body.ops, last_use, set(), safe_record)
        return last_use

    # Builtins whose result is a fresh record owned by the calling function: a loop's final
    # loop-carried values, a try/except's result.
    _OWNED_RESULT_BUILTINS = frozenset({
        "try_except", "try_or_default", "list.iter", "scalar.string.iter", "json.list_iter",
        "json.dict_iter_keys", "json.dict_iter_values", "json.dict_iter_items", "dict.iter_keys",
        "dict.iter_items", "range.iter", "while.iter"}) | stream_producers.STREAM_ITERS \
        | frozenset(stream_producers.FILTER_JOINS.values()) | frozenset(stream_producers.FILTER_JOIN_LOOKUPS.values())

    def _find_owned_records(self, fn: ir.Function):
        """The record values in `fn` that nothing else shares -- the result of a loop or a
        try/except (_OWNED_RESULT_BUILTINS) -- and that are only ever taken apart, each field read
        at most once. Unlike a record received as a parameter (shared with every other call, see
        _scan_last_use_block's RecordGet exclusion), a field of such a record may be moved out at
        its last use: nothing will read it again. Typical gain: a UDF's try/except result, and a
        loop's accumulated string, are moved out instead of copied."""
        uses = {}
        candidates = []

        def walk(block):
            for op in block.ops:
                if not op.get_nested_blocks():
                    # (an ir.IfElse also lists what its branches use; those uses are counted
                    # where they happen, inside the branches)
                    for v in op.get_used_values():
                        uses.setdefault(v, []).append(op)
                if (isinstance(op, ir.CallBuiltin) and op.name in self._OWNED_RESULT_BUILTINS
                        and isinstance(op.result.type, ir.RecordType)):
                    candidates.append(op.result)
                for nested in op.get_nested_blocks():
                    walk(nested)

        walk(fn.body)
        owned = set()
        for r in candidates:
            us = uses.get(r, [])
            if us and all(isinstance(u, ir.RecordGet) for u in us) and len({u.member for u in us}) == len(us):
                owned.add(r)
        return owned

    def _scan_last_use_block(self, ops, last_use, used, safe_record=None):
        """Reverse-scans one straight-line op list -- a function body, or
        one branch of an ir.IfElse -- recording each value's last use
        into the shared `last_use` dict (mutated in place) and recursing
        into nested IfElse branches. `used` accumulates, going backward,
        every value definitely referenced at or after the current scan
        position on some execution path reaching here; a branch is
        scanned with its own independent *copy* of the caller's `used`
        (see the ir.IfElse case below).

        Correctness note this pass got wrong once already (found by
        hand-building IR for `def f(x): y = x + "!"; lst = [];
        lst.append(y); return y` and inspecting the generated code): a
        plain `if isinstance(op, (ir.Return, ir.Yield)): continue` at the
        top of the old, non-recursive version of this scan skipped
        Return/Yield ops *entirely*, including adding their operands to
        `used` -- so a value that was both passed to a whitelisted
        single-shot op (list.append, ...) *and* later returned/yielded
        never got marked "used again after this point", and the
        whitelisted op's own use was wrongly treated as the value's last
        use. Generated code moved `y` into the list and then `return y;`
        returned an empty, moved-from string. Fixed by still walking
        Return/Yield's used values (so `used` reflects the real
        obligation), just never recording a last_use entry for the
        Return op itself -- harmless either way, since ir.Return's own
        codegen never calls maybe_move, but recording one would invite
        exactly this bug back in if that ever changed.

        ir.Yield is different: unlike Return, a branch's terminating
        Yield is never a value's *only* possible use across the whole
        function (an ir.IfElse always has at least one result and every
        result is read by *something* after the if/else, even if only
        an outer merge's own Yield) -- but for a value produced *inside*
        that specific branch (the common case: a plain local read once
        and then yielded), the Yield genuinely is that value's last use
        on this branch's execution path, and this branch's own C++
        block closes immediately afterward, destroying that local
        either way. So this scan *does* add `yield_op` to `last_use[v]`
        for a value whose one use is a branch's Yield (the `used`
        machinery above already guarantees this only happens when
        nothing later, on any path, still needs `v`) -- generate_op's
        ir.IfElse case below is the one caller that acts on it, calling
        maybe_move(ifBody.ops[-1] / elseBody.ops[-1], branch_value) for
        each branch's own merge assignment, matching this scan's own
        per-branch Yield-as-op identity exactly."""
        for op in reversed(ops):
            if isinstance(op, ir.IfElse):
                # The two branches are mutually exclusive at runtime, so
                # each gets its own independent copy of `used`: a value
                # used inside just one branch can get its own, purely
                # branch-local last-use entry there even if the *other*
                # branch also uses the same value (that other use will
                # never execute on this branch's path, and vice versa).
                # Both branches' entries land in the same shared
                # `last_use` dict -- since each value now maps to a
                # *set* of ops (see _compute_last_use's docstring), both
                # survive side by side rather than one clobbering the
                # other; at most one of them will ever match a given
                # call's actual execution path.
                used_if = set(used)
                used_else = set(used)
                self._scan_last_use_block(op.ifBody.ops, last_use, used_if, safe_record)
                self._scan_last_use_block(op.elseBody.ops, last_use, used_else, safe_record)
                # Merging back: a value used on EITHER path must be
                # treated as "possibly used later" from here backward,
                # since op.cond picks one of the two branches at runtime
                # and an op *before* this IfElse executes unconditionally
                # on every path -- it can never treat such a value as
                # safe to move away.
                used |= used_if
                used |= used_else
                used.add(op.cond)
                continue
            for v in op.get_used_values():
                if v not in used:
                    used.add(v)
                    if isinstance(v.producer, ir.Function) and v is not safe_record:
                        # (a parameter is taken by const reference -- except the by-value loop
                        # state, see loop_accumulator_by_value, which this call owns outright and
                        # can move on, e.g. a filtered loop's unchanged state on its skip branch)
                        continue
                    if (isinstance(v.producer, ir.RecordGet) and v.producer.record is not safe_record
                            and v.producer.record not in self._owned_records):
                        # A RecordGet doesn't create a fresh, independently-
                        # owned value -- generate_param_type/RecordGet's own
                        # codegen (Phase 2) binds it as a `const&` straight
                        # into the record's own storage specifically because
                        # the record is typically a per-iteration loop
                        # function's "read-only input" parameter: the exact
                        # same underlying vector/dict/etc. is handed to
                        # *every* call of that function, unchanged, so the
                        # caller (and every other iteration) still needs it
                        # intact after this one call returns. Found the hard
                        # way: hoisting a matrix (list[list[int]]) into a
                        # loop's read-only-input record, then reading a row
                        # via RecordGet and indexing into *that* row with
                        # list.at -- maybe_move_element saw the row's list.at
                        # as its own "last use" (nothing else in *this* call
                        # touched it again) and moved an element out of it;
                        # the very same row, shared unchanged across every
                        # other call to the same loop function, came back
                        # moved-from on the next iteration -- a segfault
                        # (test_schulze) once the resulting corrupted
                        # pointer/size was dereferenced. A function
                        # parameter is already excluded just above for the
                        # identical reason; a RecordGet result is, in every
                        # way that matters here, a view into someone else's
                        # parameter, not a value of its own.
                        #
                        # `safe_record` is the one deliberate exception:
                        # `fn.args[1]`, but only for a function
                        # loop_accumulator_by_value has proven receives that
                        # parameter *by value* (a fresh, uniquely-owned copy
                        # every single call, never shared across iterations
                        # the way the closure parameter and every other
                        # record-threaded value are) -- so a field read out
                        # of *that specific* record has none of this
                        # exclusion's own justification: there is no "every
                        # other iteration" to corrupt, because this call
                        # owns it outright. See that property's docstring
                        # for the full argument.
                        continue
                    if isinstance(v.producer, ir.Constant) and (
                        isinstance(v.type, ir.StringType) or isinstance(v.producer.v, (set, frozenset, dict))
                    ):
                        continue
                    if v.pinned_by_view:
                        # hipy/opt/view_analysis.py sliced at least one
                        # std::string_view out of this value somewhere in
                        # the function -- that view's buffer is *this*
                        # value's own storage, so it must never be
                        # std::move'd away, no matter where its own last
                        # use falls relative to the view's. See that
                        # module's docstring for the full argument.
                        continue
                    if isinstance(op, ir.Return):
                        continue
                    # last_use[v] is a *set* of ops, not one -- see
                    # _compute_last_use's docstring addendum below for
                    # why: two mutually exclusive branches (of the same
                    # or nested ir.IfElse, or sibling branches sharing a
                    # value defined before both) can each have their own,
                    # independently-correct last use of the *same* value
                    # v, and only one of them executes on any given call.
                    # A single-op last_use entry can only remember one of
                    # them, silently overwriting the other -- this
                    # setdefault/add keeps every branch-local last-use op
                    # this scan proves correct, so maybe_move/
                    # maybe_move_element's `op in last_use.get(v, ())`
                    # check (rather than `is`) recognizes whichever one
                    # actually executes.
                    last_use.setdefault(v, set()).add(op)

    def generate_set_cpp_type(self, element_type):
        """The raw (un-ref_ptr'd) std::unordered_set<...> C++ type for a
        set.SetType's element_type. String-keyed sets use
        builtin::string_set (transparent hash/equal, see
        builtin_commons.h) instead of the container's default
        std::unordered_set<std::string> instantiation, so
        set.contains's codegen below can pass a std::string_view key
        (e.g. a view_analysis.py-proven substr_view() result) straight
        through with no allocation. Every place that used to spell
        "std::unordered_set<{elem_t}>" by hand -- set.create, set.from_list,
        set.intersect, set.union, and the Constant(frozenset) global-hoisting
        case -- goes through this instead, so they can't drift out of sync
        with set.contains's expectations. Non-string element types (int,
        etc.) are untouched -- there's no view-vs-owned distinction to
        bridge for those.
        """
        if isinstance(element_type, ir.StringType):
            return "builtin::string_set"
        return f"std::unordered_set<{self.generate_type(element_type)}>"

    # ---- perfect hash tables (hipy/opt/structure_specialization.py) ----------------------
    def phf_cpp_type(self, table):
        v = "bool" if table["val_type"] is None else self._phf_value_type(table["val_type"])
        if table["kind"] == "tiered":
            for sub in (table["hot"], table["cold"]):
                sub["val_type"] = table["val_type"]
            return f"builtin::phf::Tiered<{v}, {self.phf_cpp_type(table['hot'])}, {self.phf_cpp_type(table['cold'])}>"
        if table["kind"] == "filtered":
            table["inner"]["val_type"] = table["val_type"]
            return f"builtin::phf::Filtered<{self.phf_cpp_type(table['inner'])}>"
        cls = {"packed": "PackedTable", "hashed": "HashedTable", "hashset": "HashSetTable"}[table["kind"]]
        return f"builtin::phf::{cls}<{v}>"

    @staticmethod
    def _phf_value_type(t):
        if isinstance(t, ir.StringType):
            return "std::string_view"
        if isinstance(t, ir.BoolType):
            return "bool"
        if isinstance(t, ir.FloatType):
            return "double"
        return "int64_t"

    @staticmethod
    def _phf_bytes(b: bytes):
        """A C++ std::string_view literal of exactly these bytes (octal escapes: a hex escape
        would swallow a following hex digit)."""
        out = []
        for c in b:
            ch = chr(c)
            out.append(ch if (ch.isalnum() and c < 128) or ch in " _-.,:;!?/()[]{}<>@#$%^&*+=|~'" else f"\\{c:03o}")
        return f'std::string_view("{"".join(out)}", {len(b)})'

    def _phf_value(self, t, v):
        if isinstance(t, ir.StringType):
            return self._phf_bytes(v.encode("utf-8", "surrogatepass"))
        if isinstance(t, ir.BoolType):
            return "true" if v else "false"
        if isinstance(t, ir.FloatType):
            import math
            v = float(v)
            if math.isnan(v):
                return "std::numeric_limits<double>::quiet_NaN()"
            if math.isinf(v):
                return ("-" if v < 0 else "") + "std::numeric_limits<double>::infinity()"
            return v.hex()
        return f"INT64_C({int(v)})"

    def generate_phf_constant(self, table):
        """Emits `table`'s arrays and descriptor as globals (once per table) and returns the
        descriptor's name."""
        if "cpp_name" in table:
            return table["cpp_name"]
        name = f"__hipy_phf{self.generate_unique_id()}"
        table["cpp_name"] = name
        cls = self.phf_cpp_type(table)
        vt = table["val_type"]
        if table["kind"] == "tiered":
            hot, cold = self.generate_phf_constant(table["hot"]), self.generate_phf_constant(table["cold"])
            self.global_constants += f"static const {cls} {name}{{&{hot}, &{cold}}};\n"
            return name
        if table["kind"] == "filtered":
            inner = self.generate_phf_constant(table["inner"])
            words = ", ".join(f"0x{b:x}ULL" for b in table["bloom"])
            self.global_constants += (f"alignas(64) static const uint64_t {name}_bloom[{len(table['bloom'])}] = {{{words}}};\n"
                                      f"static const {cls} {name}{{{name}_bloom, &{inner}}};\n")
            return name
        if table["kind"] == "hashset":
            # (keys and entries in key order; the hash set is built once, at load time)
            n = len(table["keys"])
            lines = [f"static const std::string_view {name}_keys[{n}] = {{{', '.join(self._phf_bytes(k) for k in table['keys'])}}};"]
            entries = "nullptr"
            if vt is not None:
                v_cpp = self._phf_value_type(vt)
                vals = ", ".join("{" + self._phf_value(vt, v) + "}" for v in table["values"])
                lines.append(f"static const builtin::phf::Entry<{v_cpp}> {name}_entries[{n}] = {{{vals}}};")
                entries = f"{name}_entries"
            lines.append(f"static const {cls} {name}{{{name}_keys, {n}u, {entries}}};")
            self.global_constants += "\n".join(lines) + "\n"
            return name
        slots = table["slots"]
        lines = []
        entries = "nullptr"
        if vt is not None:
            v_cpp = self._phf_value_type(vt)
            zero = {"std::string_view": "std::string_view()", "bool": "false", "double": "0.0"}.get(v_cpp, "0")
            vals = ", ".join("{" + (self._phf_value(vt, table["values"][i]) if i is not None else zero) + "}" for i in slots)
            lines.append(f"static const builtin::phf::Entry<{v_cpp}> {name}_entries[{len(slots)}] = {{{vals}}};")
            entries = f"{name}_entries"
        # (the one-level perfect hash table, structure_specialization.build_perfect: packed keys, or
        # each key's hash beside the key itself)
        from hipy.opt.structure_specialization import pack7, hash_bytes
        if table["kind"] == "hashed":
            hashes = ", ".join(f"0x{hash_bytes(table['keys'][i]):x}ULL" if i is not None else "0ULL" for i in slots)
            keys = ", ".join(self._phf_bytes(table["keys"][i]) if i is not None else "std::string_view()" for i in slots)
            lines.append(f"static const uint64_t {name}_hashes[{len(slots)}] = {{{hashes}}};")
            lines.append(f"static const std::string_view {name}_keys[{len(slots)}] = {{{keys}}};")
            lines.append(f"static const {cls} {name}{{{name}_hashes, {name}_keys, {entries}, 0x{table['mul']:x}ULL, "
                         f"{64 - table['bits']}u, {table['maxlen']}u}};")
        else:
            keys = ", ".join(f"0x{pack7(table['keys'][i]):x}ULL" if i is not None else "~0ULL" for i in slots)
            lines.append(f"static const uint64_t {name}_keys[{len(slots)}] = {{{keys}}};")
            lines.append(f"static const {cls} {name}{{{name}_keys, {entries}, 0x{table['mul']:x}ULL, "
                         f"{64 - table['bits']}u, {table['maxlen']}u}};")
        self.global_constants += "\n".join(lines) + "\n"
        return name

    def generate_dict_cpp_type(self, key_type, val_type):
        """Same rationale as generate_set_cpp_type above, for
        std::unordered_map<K,V>: a string-keyed dict uses
        builtin::string_keyed_map<V> (transparent hash/equal) so
        dict.get/dict.contains's codegen can look a std::string_view key
        up with no allocation. Non-string keys are untouched."""
        val_t = self.generate_type(val_type)
        if isinstance(key_type, ir.StringType):
            return f"builtin::string_keyed_map<{val_t}>"
        return f"builtin::ordered_map<{self.generate_type(key_type)},{val_t}>"

    def generate_type(self, t):
        match t:
            case ir.VoidType():
                return "uint8_t"
            case ir.StringType(view=True):
                return "std::string_view"
            case ir.StringType():
                return "std::string"
            case ir.IntType():
                return "int64_t"  # todo
            case ir.IntegerType(width=w):
                match w:
                    case 8:
                        return "int8_t"
                    case 16:
                        return "int16_t"
                    case 32:
                        return "int32_t"
                    case 64:
                        return "int64_t"
                    case _:
                        raise NotImplementedError(f"Int width {w} not implemented")
            case ir.BoolType():
                return "bool"
            case ir.DateType():
                return "int32_t"
            case ir.PyObjType():
                self.enable_python |= True
                return "py::object"
            case ir.FloatType(width=w):
                match w:
                    case 32:
                        return "float"
                    case 64:
                        return "double"
                    case _:
                        raise NotImplementedError(f"Float width {w} not implemented")
            case ir.ListType(element_type=element_type, boxed=boxed):
                ptr = "builtin::ref_ptr" if boxed else "builtin::stack_ptr"
                return f"{ptr}<std::vector<{self.generate_type(element_type)}>>"
            case ir.SetType() | ir.DictType() if getattr(t, "phf", None) is not None:
                # a perfect hash table built at compile time (hipy/opt/structure_specialization.py):
                # a pointer to its process-lifetime constant
                return f"builtin::phf::Ref<{self.phf_cpp_type(t.phf)}>"
            case ir.SetType(element_type=element_type, boxed=boxed):
                ptr = "builtin::ref_ptr" if boxed else "builtin::stack_ptr"
                return f"{ptr}<{self.generate_set_cpp_type(element_type)}>"
            case ir.DictType(key_type=key_type, val_type=value_type, boxed=boxed):
                ptr = "builtin::ref_ptr" if boxed else "builtin::stack_ptr"
                return f"{ptr}<{self.generate_dict_cpp_type(key_type, value_type)}>"
            case ir.RecordType(members=members):
                if getattr(t, "by_ref", False):
                    # (hipy/opt/record_by_ref.py: a loop's read-only inputs / a try body's closure,
                    # referring to values that outlive the call instead of copying them)
                    return "std::tuple<" + ", ".join(f"const {self.generate_type(m[1])}&" for m in members) + ">"
                return "std::tuple<" + ", ".join(map(lambda m: self.generate_type(m[1]), members)) + ">"
            case ir.JsonType():
                return "simdjson::dom::element"
            case ir.ArrayType(element_type=element_type, shape=shape):
                self.enable_numpy |= True
                num_dimensions = len(shape)
                return f"builtin::ref_ptr<builtin::ndarray<{self.generate_type(element_type)},{num_dimensions}>>"
            case ir.ColumnType():
                self.enable_arrow |= True
                return f"builtin::ref_ptr<builtin::tabular::Column>"
            case ir.TableType():
                self.enable_arrow |= True
                return f"builtin::ref_ptr<builtin::tabular::Table>"
            case ir.FunctionRefType(arg_types=arg_types, res_type=res_type, closure_type=closure_type):
                if closure_type is None:
                    return f"std::add_pointer<{self.generate_type(res_type)}({', '.join(map(self.generate_param_type, arg_types))})>::type"
                else:
                    return f"builtin::bound_fn<std::add_pointer<{self.generate_type(res_type)}({', '.join(map(self.generate_param_type, arg_types))})>::type, {self.generate_type(closure_type)}>"
            case _:
                raise NotImplementedError(f"Type {t} not implemented")

    def _expensive_to_copy(self, t):
        """True for a type whose by-value copy costs more than binding a
        reference to it (a real buffer copy for StringType, or at least an
        atomic refcount bump for the ref_ptr-backed container types) --
        shared by generate_param_type (whether to take a *parameter* by
        const reference) and the RecordGet codegen (whether to bind a
        record field by const reference instead of copying it out), so the
        two can't drift apart. False for plain scalars/bool/py::object
        (a reference would cost more than the copy it avoids) and for the
        boxed=False list/set/dict case (already a bare, cheap-to-copy
        stack_ptr)."""
        match t:
            case ir.ListType(boxed=False) | ir.SetType(boxed=False) | ir.DictType(boxed=False):
                return False
            case ir.StringType(view=True):
                # A std::string_view is already just a pointer+length --
                # binding a reference to one costs the same as copying it,
                # so there's nothing for generate_param_type to save here.
                return False
            case ir.StringType() | ir.ListType() | ir.SetType() | ir.DictType() | ir.ArrayType() | ir.ColumnType() | ir.TableType() | ir.RecordType():
                return True
            case _:
                return False

    def generate_param_type(self, t):
        # The type to declare a *parameter* with, as opposed to a local
        # variable or return value (generate_type). For anything whose
        # storage type is already a std::string or a builtin::ref_ptr
        # (list/set/dict/array/column/table), passing it into a function
        # by value is a pure cost: a string copy, or a refcount bump+drop,
        # on every call, for a value the callee only ever reads. Taking
        # it by const reference instead is free for the
        # caller (an lvalue binds to a reference with no copy) and safe:
        # every generated call is synchronous and nested, so the
        # argument always outlives the callee's use of it.
        #
        # Scalars, bools, and py::object are cheap enough by value that
        # a reference wouldn't save anything (and for py::object, taking
        # a reference would just add an indirection to a refcounted
        # handle that's already cheap to copy).
        #
        # Records (std::tuple) get the same const-ref treatment: they're
        # HiPy's mechanism for a for-loop body's closure ("read-only
        # inputs", see Context._for in hipy/context.py) and its
        # loop-carried accumulator, both passed into a freshly generated
        # per-iteration function (loop_fnN) -- and, before this, both
        # copied by value on *every single call*, i.e. every iteration.
        # For a closure that never changes across the loop, that's a
        # pure, repeated waste; for an accumulator (e.g. a string built
        # up by str.join), it's an extra full copy of the
        # already-computed-so-far value stacked on top of the
        # concatenation's own cost, every iteration.
        #
        # This is safe for the exact same reason string/list/dict/etc.
        # already are: every generated call is synchronous and nested, so
        # the argument outlives the callee's use of it -- plus records
        # specifically are never mutated in place once built (every
        # MakeRecord constructs a fresh tuple; RecordGet only ever reads
        # one back out, never assigns through std::get<i>(...)), so
        # there's no in-place-mutation semantics a reference could break
        # even in principle. (Unlike list/dict/set, records have no
        # unboxed/stack_ptr representation, so there's no by-value-anyway
        # case to carve out here.)
        if self._expensive_to_copy(t):
            return f"const {self.generate_type(t)}&"
        else:
            return self.generate_type(t)

    def _runs_at_most_once(self, op):
        """True iff `op` provably executes at most once per call of the entry function: it sits
        (possibly inside if/else) in the entry function itself, or in the try/except body of a
        try_except that does. Anything reached through a loop body, a comparator, a call to a
        non-inlined function, ... is "maybe more than once"."""
        if not hasattr(self, "_once_ops"):
            once_fns, todo = [], [self.module.func(self.fn_name)]
            self._once_ops = set()
            while todo:
                fn = todo.pop()
                if fn is None or any(fn is f for f in once_fns):
                    continue
                once_fns.append(fn)
                for o in self._all_ops_recursive(fn.body.ops):
                    self._once_ops.add(id(o))
                    if isinstance(o, ir.CallBuiltin) and o.name == "try_except":
                        for a in o.args:
                            if isinstance(a.producer, ir.FunctionRef):
                                todo.append(a.producer.func)
        return id(op) in self._once_ops

    @staticmethod
    def shape_rows_masks(shape):
        """(lo, span), 16 bytes each over one duckdb::string_t -- its 4-byte length, then its
        inline bytes -- for builtin::shape_rows16 (4 rows per compare), or None if `shape` is
        longer than DuckDB keeps inline (12 bytes) or a position is not one byte range."""
        n = len(shape)
        if not (0 < n <= 12 and all(sorted(a) == list(range(min(a), max(a) + 1)) for a in shape)):
            return None
        lo = list(n.to_bytes(4, "little")) + [min(a) for a in shape] + [0] * (12 - n)
        span = [0, 0, 0, 0] + [max(a) - min(a) for a in shape] + [255] * (12 - n)
        return lo, span

    def shape_guard(self, shape, s_):
        """(declarations, C++ bool expression): does the string `s_` have exactly `shape`
        (hipy/lib/shaped.py: one set of allowed bytes per position)?"""
        if 0 < len(shape) <= 16 and all(sorted(a) == list(range(min(a), max(a) + 1)) for a in shape):
            # every position one byte range (digits, a literal): all positions checked at once,
            # one 16-byte masked load and one unsigned compare (builtin::shape_ranges16)
            name = f"__hipy_shape{self.generate_unique_id()}"
            lo = [min(a) for a in shape] + [0] * (16 - len(shape))
            span = [max(a) - min(a) for a in shape] + [255] * (16 - len(shape))
            decl = (f"alignas(16) static constexpr uint8_t {name}_lo[16] = {{{', '.join(map(str, lo))}}};\n"
                    f"alignas(16) static constexpr uint8_t {name}_span[16] = {{{', '.join(map(str, span))}}};\n")
            return decl, f"builtin::shape_ranges16({s_}, {len(shape)}, {name}_lo, {name}_span)"
        conds = [f"{s_}.size() == {len(shape)}"]
        for i, allowed in enumerate(shape):
            c = f"static_cast<unsigned char>({s_}[{i}])"
            allowed = sorted(allowed)
            if allowed == list(range(48, 58)):
                conds.append(f"static_cast<unsigned char>({c} - 48u) < 10u")
            elif len(allowed) == 1:
                conds.append(f"{c} == {allowed[0]}u")
            else:
                ranges, start = [], allowed[0]
                for a, b in zip(allowed, allowed[1:] + [None]):
                    if b != a + 1:
                        ranges.append((start, a))
                        start = b
                conds.append("(" + " || ".join(f"{c} == {lo}u" if lo == hi else
                                               f"static_cast<unsigned char>({c} - {lo}u) <= {hi - lo}u"
                                               for lo, hi in ranges) + ")")
        return "", "(" + " && ".join(conds) + ")"

    def _fail_try_stmt(self):
        """Statement that aborts the current try body without an exception
        (only valid inside one -- see self._in_try_fn): flags the failure
        for the enclosing try_except and returns a default result."""
        return f"{{ builtin::hipy_fail_try(); return {self._try_fn_ret}(); }}"

    def _stop_on_fallback(self):
        """Statement after a typed json.loads: if it asked for the CPython fallback (text that does
        not fit the body's type), leave the function at once -- inside a try body through the
        no-exception failure path -- rather than run the UDF on stand-in values until something
        throws (a C++ exception costs microseconds). The answer is discarded either way: the flag
        protocol hands the row to the next typed body or to CPython."""
        if self._in_try_fn:
            return f"if (builtin::hipy_fallback_pending()) {self._fail_try_stmt()}"
        return f"if (builtin::hipy_fallback_pending()) return {self._try_fn_ret}();"

    def _loop_exit(self, op):
        """`if (!<flag>) break;` for a loop whose builtin carries a "stop_unless" attribute
        (Context._mark_loop_exit): the loop-carried member that is false once the loop body has
        run a `break`. Empty for every other loop (and for one a pass has rebuilt, e.g. fused
        loops, which lose the attribute -- they simply run to the end, as before)."""
        member = (op.attributes or {}).get("stop_unless")
        if member is None or not isinstance(op.result.type, ir.RecordType):
            return ""
        names = [name for name, _ in op.result.type.members]
        if member not in names or not isinstance(op.result.type.members[names.index(member)][1], ir.BoolType):
            return ""
        return f"if (!std::get<{names.index(member)}>({self.generate_value(op.result)})) break;"

    @staticmethod
    def _format_spec(attrs):
        """builtin::pyfmt::Spec{...} of a format spec parsed by hipy/lib/builtins.py's
        _parse_format_spec (attributes fill, align, sign, width, grouping, precision, type)."""
        ch = lambda c: f"static_cast<char>({ord(c) if c else 0})"
        return (f"builtin::pyfmt::Spec{{{ch(attrs['fill'])}, {ch(attrs['align'])}, {ch(attrs['sign'])}, "
                f"{int(attrs['width'])}, {ch(attrs['grouping'])}, {int(attrs['precision'])}, {ch(attrs['type'])}}}")

    def _raise_or_fail(self, msg: str):
        """Statement for a runtime error with a HiPy-generated check (index
        out of range, missing key, math domain, ...): outside a try body it
        throws builtin::HipyError(msg) exactly as before; inside one it
        fails the try body through the error-code path instead."""
        if self._in_try_fn:
            return self._fail_try_stmt()
        return f'throw builtin::HipyError("{msg}");'

    def _failable_loads_into(self, fn_name: str, arg: str):
        """Statement filling `__hipy_out` from json.loads input `arg`.

        Outside a try body: the throwing builtin::<fn_name>_into. Inside
        one (see self._in_try_fn): the non-throwing <fn_name>_try_into,
        which returns a static error message (or nullptr on success); on
        failure flag the try body as failed and return immediately, so the
        enclosing try_except runs its except body with no exception ever
        constructed, thrown or unwound."""
        if not self._in_try_fn:
            return f"builtin::{fn_name}_into(__hipy_out, {arg});"
        return (f"if (builtin::{fn_name}_try_into(__hipy_out, {arg})) "
                f"{self._fail_try_stmt()}")

    def generate_bulk_fill(self, op, cpp_storage_type: str, into_call: str):
        """Codegen for a "bulk producer" builtin (one that returns a
        fully-populated list/dict in a single call -- str.split(),
        json.loads(), ... -- as opposed to an empty container filled by
        separate append/insert/set ops) whose result
        hipy/opt/escape_analysis.py's _BULK_CONTAINER_PRODUCE-aware pass
        may have proven safe to unbox.

        `cpp_storage_type` is the plain (non-ref_ptr/stack_ptr) C++
        container type, e.g. "std::vector<std::string>". `into_call` is
        a full C++ statement that fills a variable named `__hipy_out`
        (already declared, of type `cpp_storage_type&` or the container
        itself) in place -- e.g.
        'builtin::string::split_into(__hipy_out, val_1, val_2, val_3);'.

        boxed (the common case, and the only option before this): heap
        allocate via make_ref exactly as before, with `__hipy_out` bound
        to *that* storage. Unboxed: declare the same plain local storage
        this function's other boxed=False codegen (list.create,
        set.create, ...) already uses, and fill it directly -- no heap
        allocation, no ref_ptr, no refcounting at all."""
        if not op.result.type.boxed:
            storage_var = f"{self.generate_value(op.result)}_storage"
            return (f"{cpp_storage_type} {storage_var};\n"
                    f"{self.generate_result(op.result)}(&{storage_var});\n"
                    f"{{ auto& __hipy_out = {storage_var}; {into_call} }}")
        return (f"{self.generate_result(op.result)} = builtin::make_ref<{cpp_storage_type}>();\n"
                f"{{ auto& __hipy_out = *{self.generate_value(op.result)}; {into_call} }}")

    def generate_value(self, val: ir.SSAValue):
        return f"val_{val.id}"

    def escape_for_cpp(self, string):
        escaped_string = string.replace('\\', '\\\\')
        escaped_string = escaped_string.replace('\n', '\\n')
        escaped_string = escaped_string.replace('\t', '\\t')
        escaped_string = escaped_string.replace('\r', '\\r')
        escaped_string = escaped_string.replace('"', '\\"')
        return escaped_string

    def generate_constant(self, v):
        match v:
            case None:
                return 0

            case bool():
                return "true" if v else "false"
            case int() | float():
                if f"{v}"=="nan":
                    return "NAN"
                return f"{v}"
            case str():
                # The string's UTF-8 bytes, with an explicit byte count (len(v) counts characters:
                # it cut every non-ASCII literal short) and everything but plain printable ASCII
                # as a three-digit octal escape, so no byte can be misread by the C++ lexer.
                data = v.encode("utf-8")
                literal = "".join(chr(b) if 0x20 <= b < 0x7f and chr(b) not in '"\\?' else "\\%03o" % b for b in data)
                return f"std::string(\"{literal}\",{len(data)})"
            case _:
                raise NotImplementedError()

    def generate_result(self, val: ir.SSAValue):
        return f"{self.generate_type(val.type)} {self.generate_value(val)}"

    def generate_unique_id(self):
        self.unique_id += 1
        return self.unique_id

    def _dedup_constant_global(self, r, kind, value_key):
        """Checks self.constant_global_cache for a prior hoisted global
        with the same (kind, generated C++ type, value) -- if found,
        emits a reference alias to it (`{type}& val_R = val_existing;`,
        into self.global_constants alongside every other hoisted global)
        and returns True, so the caller's own case can skip building
        (and separately static-initializing) an identical copy. On a
        miss, records this occurrence as the cache entry future
        duplicates will alias to, and returns False so the caller
        proceeds to build it as usual.

        A plain reference alias -- rather than trying to make
        generate_value(r) itself resolve to the existing variable's name
        -- keeps this entirely local to the three ir.Constant cases: the
        rest of the code generator still emits `val_{r.id}` for every
        other use of `r` (generate_value is a pure function of the
        SSAValue's own id, unconditionally), and a C++ reference at
        namespace scope makes that name behave exactly like the shared
        object for every read, method call, or operator use -- the same
        way a `T&` RecordGet binding already stands in for a value it
        doesn't own elsewhere in this file. Both the alias and its target
        have process lifetime, so the reference is valid for as long as
        anything could read it."""
        key = (kind, self.generate_type(r.type), value_key)
        if key in self.constant_global_cache:
            existing = self.constant_global_cache[key]
            self.global_constants += f"{self.generate_type(r.type)}& {self.generate_value(r)} = {existing};\n"
            return True
        self.constant_global_cache[key] = self.generate_value(r)
        return False

    @staticmethod
    def _python_repl_to_ecma(repl):
        # Translates a Python-style replacement template (\g<1>, \1) into
        # std::regex_replace's ECMAScript-flavored one ($1), escaping any
        # literal '$' in the original template first so it isn't
        # misinterpreted as the start of a backreference.
        import re as _re
        out = repl.replace("$", "$$")
        out = _re.sub(r"\\g<(\d+)>", r"$\1", out)
        out = _re.sub(r"\\(\d)", r"$\1", out)
        return out

    def _suffix_mask_fn(self, suffixes):
        """A hoisted `uint64_t f(std::string_view w)` setting bit i iff w ends with suffixes[i]
        (bytes): a trie of the reversed suffixes, one nested switch per level."""
        key = tuple(suffixes)
        cache = self.__dict__.setdefault("_suffix_mask_cache", {})
        if key in cache:
            return cache[key]
        name = f"__hipy_sfx{self.generate_unique_id()}"
        cache[key] = name
        trie = {}
        for i, s in enumerate(suffixes):
            node = trie
            for c in reversed(s):
                node = node.setdefault(c, {})
            node.setdefault(None, 0)
            node[None] |= 1 << i

        def emit(node, depth, indent):
            out = []
            pad = " " * indent
            if node.get(None):
                out.append(f"{pad}m |= {node[None]}ull;")
            kids = [(c, n) for c, n in node.items() if c is not None]
            if kids:
                out.append(f"{pad}if (n > {depth}) switch (static_cast<unsigned char>(w[n - {depth + 1}])) {{")
                for c, n in sorted(kids):
                    out.append(f"{pad}case {c}: {{")
                    out.extend(emit(n, depth + 1, indent + 4))
                    out.append(f"{pad}    break; }}")
                out.append(f"{pad}default: break;")
                out.append(f"{pad}}}")
            return out

        body = "\n".join(emit(trie, 0, 4))
        self.global_constants += (f"static inline uint64_t {name}(std::string_view w) {{\n"
                                  f"    const size_t n = w.size();\n    uint64_t m = 0;\n{body}\n    return m;\n}}\n")
        return name

    def _re_var(self, pattern, scan=False):
        """The process-lifetime global CompiledPattern for `pattern` (one per distinct pattern
        text, see generate_re_builtin's comment). `scan`: the op asks for regex compilation
        (hipy/opt's "regex" pass marks re.* ops with attributes["scan"])."""
        key = (pattern, bool(scan))
        if key in self.re_pattern_cache:
            return self.re_pattern_cache[key]
        re_var = f"__hipy_re{self.generate_unique_id()}"
        self.re_pattern_cache[key] = re_var
        # regex compilation (hipy/regex_scanner.py): a matcher generated for this pattern answers
        # ASCII subjects, PCRE2 the rest -- unless the pattern is outside what it compiles
        scanner = None
        if scan and not os.environ.get("HIPY_NO_REGEX_SCANNER"):
            import re._parser as _sre_parse
            from hipy.regex_scanner import compile_scanner
            scanner = compile_scanner(pattern, f"{re_var}_scan")
        if scanner is None:
            self.global_constants += f'const builtin::string::CompiledPattern {re_var}(R"HIPYRE({pattern})HIPYRE");\n'
        else:
            src, entry = scanner
            nonempty = _sre_parse.parse(pattern).getwidth()[0] > 0
            self.global_constants += src
            self.global_constants += (f'const builtin::string::CompiledPattern {re_var}(R"HIPYRE({pattern})HIPYRE", '
                                      f'&{entry}, {"true" if nonempty else "false"});\n')
        return re_var

    def _loop_element_type(self, op):
        """The type of the element parameter (args[2]) of a loop builtin's function."""
        ref = op.args[0].producer
        if isinstance(ref, ir.FunctionRef) and len(ref.func.args) >= 3:
            return ref.func.args[2].type
        return None

    def _loop_continue_expr(self, op):
        """For a loop written as a callback returning "go on?": the expression that is false once
        the loop body has run a `break` (the "stop_unless" member, see _loop_exit), else true."""
        member = (op.attributes or {}).get("stop_unless")
        if member is None or not isinstance(op.result.type, ir.RecordType):
            return "true"
        names = [name for name, _ in op.result.type.members]
        if member not in names or not isinstance(op.result.type.members[names.index(member)][1], ir.BoolType):
            return "true"
        return f"static_cast<bool>(std::get<{names.index(member)}>({self.generate_value(op.result)}))"

    def generate_re_builtin(self, op):
        pattern = op.attributes["pattern"]
        # Hoisted to a real, process-lifetime C++ global -- compiled
        # exactly once, before main() ever runs, via the same
        # self.global_constants mechanism cppbackend already uses for
        # string/set/dict constants (see generate_op's `case
        # ir.Constant`). The pattern is always a compile-time constant
        # (see hipy/lib/re.py), so every call site with the same pattern
        # text is safe to share -- there's nothing per-call or per-thread
        # to isolate; a plain global, not thread_local, matches that: the
        # CompiledPattern is read-only after this one construction.
        #
        # This used to be a function-local `static` instead: also
        # compiled only once in practice, but a local static still pays a
        # guard-variable check (has this been initialized yet?) on every
        # single call to decide that -- and, being a variable-length
        # object with a non-trivial destructor, the compiler can't always
        # optimize that check away. A true global is initialized
        # unconditionally at program startup, so every call to the
        # generated function just uses it -- no per-call check at all.
        #
        # Cached by pattern *text* in self.re_pattern_cache: two re.* ops
        # with the identical pattern -- whether from two call sites of
        # the same helper function inlined separately, or two unrelated
        # UDFs that happen to use the same regex -- share one compiled
        # global instead of each minting (and PCRE2-compiling) their own.
        # Found via a real audit: a Porter-stemmer-shaped UDF compiled 23
        # CompiledPattern globals from only 6 distinct pattern texts
        # before this cache existed, 17 of them pure duplicates paid for
        # again at every process startup.
        #
        # PCRE2-backed (builtin::string::CompiledPattern,
        # cppbackend/builtin.h) rather than std::regex -- a real
        # backtracking engine, supports lookahead/lookbehind/backreferences
        # that std::regex's ECMAScript grammar doesn't (at least in this
        # libstdc++ build).
        re_var = self._re_var(pattern, (op.attributes or {}).get("scan"))
        match op.name:
            case "re.findall_group1":
                # Bulk producer, same shape as scalar.string.split above:
                # hipy/opt/escape_analysis.py's _BULK_CONTAINER_PRODUCE
                # may have proven the result vector never escapes this
                # call, in which case generate_bulk_fill emits stack
                # storage filled by re_findall_group1_into instead of a
                # heap-allocated, refcounted ref_ptr.
                into = f"builtin::string::re_findall_group1_into(__hipy_out, {self.generate_value(op.args[0])}, {re_var});"
                return self.generate_bulk_fill(op, "std::vector<std::string>", into)
            case "re.test":
                return f"{self.generate_result(op.result)} = builtin::string::re_test({self.generate_value(op.args[0])}, {re_var});"
            case "re.match_group1_start":
                chars = "true" if op.attributes.get("cp") else "false"     # see hipy/lib/re.py
                return f"{self.generate_result(op.result)} = builtin::string::re_match_group1_start({self.generate_value(op.args[0])}, {self.generate_value(op.args[1])}, {re_var}, {chars});"
            case "re.match_group1":
                chars = "true" if op.attributes.get("cp") else "false"     # see hipy/lib/re.py
                return f"{self.generate_result(op.result)} = builtin::string::re_match_group1({self.generate_value(op.args[0])}, {self.generate_value(op.args[1])}, {re_var}, {chars});"
            case "re.sub_group1":
                ecma_fmt = self._python_repl_to_ecma(op.attributes["repl"])
                return f'{self.generate_result(op.result)} = builtin::string::re_sub_group1({self.generate_value(op.args[0])}, {re_var}, R"HIPYRE({ecma_fmt})HIPYRE");'
            case _:
                raise NotImplementedError()

    def generate_builtin(self, op: ir.CallBuiltin):
        def binary_op(fn):
            return f"{self.generate_result(op.result)} = {fn(self.generate_value(op.args[0]), self.generate_value(op.args[1]))};"

        def py_cmp_op(cmp_type):
            return f"{self.generate_result(op.result)} = py::reinterpret_steal<py::object>(PyObject_RichCompare({self.generate_value(op.args[0])}.ptr(),{self.generate_value(op.args[1])}.ptr(), {cmp_type}));"

        def iter_rec(array, D, d, indices, fn):
            if d == D:
                return fn(indices)
            else:
                return f"""
    for (int64_t i{d} = 0; i{d} < {self.generate_value(array)}->getDimension({d}); i{d}++){{
        {iter_rec(array, D, d + 1, indices + [f"i{d}"], fn)}
    }}
    """

        def call(func, arg_str):
            match func.producer:
                case ir.FunctionRef(name=fn_name, closure=closure):
                    if closure is None:
                        return f"{fn_name}({arg_str})"
                    else:
                        return f"{fn_name}({arg_str}{"," if arg_str else ""}{self.generate_value(closure)})"
                case _:
                    return self.generate_value(func)

        match op.name:
            case "dbg.print":
                return f"builtin::print({self.generate_value(op.args[0])});"
            case "scalar.int.add_checked" | "scalar.int.sub_checked" | "scalar.int.mul_checked":
                # (in code compiled with a Python fallback: an overflow is CPython's row)
                fn = "builtin::int_" + op.name[len("scalar.int."):]
                return binary_op(lambda x, y: f"{fn}({x}, {y})")
            case "error.raise":
                return self._raise_or_fail(op.attributes["msg"])
            case "scalar.int.add":
                return binary_op(lambda x, y: f"{x}+{y}")
            case "scalar.int.sub":
                return binary_op(lambda x, y: f"{x}-{y}")
            case "scalar.int.mul":
                return binary_op(lambda x, y: f"{x}*{y}")
            case "scalar.int.div" | "scalar.int.mod" | "scalar.float.div":
                # Python raises ZeroDivisionError here (C++: a crash for ints, inf/nan for
                # floats); and int // and % floor rather than truncate.
                a, b = self.generate_value(op.args[0]), self.generate_value(op.args[1])
                expr = {"scalar.int.div": f"builtin::py_floordiv({a}, {b})",
                        "scalar.int.mod": f"builtin::py_mod({a}, {b})",
                        "scalar.float.div": f"{a} / {b}"}[op.name]
                return (f"{self.generate_result(op.result)};\n"
                        f"if ({b} == 0) {{ {self._raise_or_fail('division by zero')} }}\n"
                        f"{self.generate_value(op.result)} = {expr};")
            case "scalar.int.compare.lt":
                return binary_op(lambda x, y: f"{x}<{y}")
            case "scalar.int.compare.gt":
                return binary_op(lambda x, y: f"{x}>{y}")
            case "scalar.int.compare.eq":
                return binary_op(lambda x, y: f"{x}=={y}")
            case "scalar.int.compare.neq":
                return binary_op(lambda x, y: f"{x}!={y}")
            case "scalar.int.compare.lte":
                return binary_op(lambda x, y: f"{x}<={y}")
            case "scalar.int.compare.gte":
                return binary_op(lambda x, y: f"{x}>={y}")
            case "scalar.float.add":
                return binary_op(lambda x, y: f"{x}+{y}")
            case "scalar.float.sub":
                return binary_op(lambda x, y: f"{x}-{y}")
            case "scalar.float.mul":
                return binary_op(lambda x, y: f"{x}*{y}")
            case "scalar.float.compare.lt":
                return binary_op(lambda x, y: f"{x}<{y}")
            case "scalar.float.compare.gt":
                return binary_op(lambda x, y: f"{x}>{y}")
            case "scalar.float.compare.eq":
                return binary_op(lambda x, y: f"{x}=={y}")
            case "scalar.float.compare.neq":
                return binary_op(lambda x, y: f"{x}!={y}")
            case "scalar.float.compare.lte":
                return binary_op(lambda x, y: f"{x}<={y}")
            case "scalar.float.compare.gte":
                return binary_op(lambda x, y: f"{x}>={y}")
            case "scalar.bool.and":
                return binary_op(lambda x, y: f"{x}&&{y}")
            case "scalar.bool.or":
                return binary_op(lambda x, y: f"{x}||{y}")
            case "scalar.bool.not":
                return f"{self.generate_result(op.result)} = !{self.generate_value(op.args[0])};"
            case "scalar.string.ord":
                return f"{self.generate_result(op.result)} = builtin::string::ord({self.generate_value(op.args[0])});"
            case "scalar.string.isdigit":
                return f"{self.generate_result(op.result)} = builtin::string::isdigit({self.generate_value(op.args[0])});"
            case "scalar.string.chr":
                return f"{self.generate_result(op.result)} = builtin::string::chr({self.generate_value(op.args[0])});"
            case "scalar.string.repr":
                return f"{self.generate_result(op.result)} = builtin::string::repr({self.generate_value(op.args[0])});"
            case "scalar.string.suffix_mask":
                # hipy/opt/suffix_tries.py: bit i set iff the word ends with suffixes[i]; the
                # reversed suffixes as a trie of nested switches over the word's last bytes
                fn = self._suffix_mask_fn(op.attributes["suffixes"])
                return f"{self.generate_result(op.result)} = static_cast<int64_t>({fn}({self.generate_value(op.args[0])}));"
            case "scalar.int.test_bit":
                return f"{self.generate_result(op.result)} = ((static_cast<uint64_t>({self.generate_value(op.args[0])}) >> {op.attributes['bit']}) & 1) != 0;"
            case "scalar.string.join_list":
                prefix, sep, lst = (self.generate_value(x) for x in op.args)
                fn = "builtin::json_join_list" if op.attributes.get("escaped") else "builtin::string::join_list"
                return f"{self.generate_result(op.result)} = {fn}({prefix}, {sep}, *{lst});"
            case "scalar.string.lower_first_concat":
                # (peepholes._fuse_lower_first) a view of s, or of a buffer declared right here
                s_, a_, b_ = (self.generate_value(x) for x in op.args)
                buf = f"{self.generate_value(op.result)}_buf"
                return (f"std::string {buf};\n"
                        f"{self.generate_result(op.result)} = builtin::string::lower_first_concat({s_}, {a_}, {b_}, {buf});")
            case "scalar.string.concat_n":
                # a + b + c + ...: one allocation of the total size (peepholes.fuse_concat_chains)
                a = op.args[0]
                if (op in self.last_use.get(a, ()) and self._expensive_to_copy(a.type)
                        and all(x is not a for x in op.args[1:])):
                    rest = ", ".join(map(self.generate_value, op.args[1:]))
                    return f"{self.generate_result(op.result)} = builtin::string::concat_n_move(std::move({self.generate_value(a)}), {rest});"
                return f"{self.generate_result(op.result)} = builtin::string::concat_n({', '.join(map(self.generate_value, op.args))});"
            case "scalar.string.concatenate":
                # When the left operand is proven dead right after this
                # call (maybe_move), grow its own buffer in place via
                # concat_move instead of allocating a fresh one -- see
                # that function's comment in builtin.h. maybe_move
                # already refuses to move a std::string_view (there's no
                # owned buffer there to reuse), so concat_move only ever
                # receives a genuine owned std::string&&.
                a, b = op.args
                if op in self.last_use.get(a, ()) and self._expensive_to_copy(a.type):
                    return f"{self.generate_result(op.result)} =  builtin::string::concat_move(std::move({self.generate_value(a)}),{self.generate_value(b)});"
                return f"{self.generate_result(op.result)} =  builtin::string::concat({self.generate_value(a)},{self.generate_value(b)});"
            case "scalar.int.to_string":
                return f"{self.generate_result(op.result)} =  std::to_string({self.generate_value(op.args[0])});"
            case "scalar.float.from_string":
                # float(str): ValueError for no float literal; text beyond ASCII is CPython's row
                x, r = self.generate_value(op.args[0]), self.generate_result(op.result)
                fail = self._fail_try_stmt() if self._in_try_fn else \
                    'throw builtin::HipyError("could not convert string to float");'
                return f"""
    {r};
    switch (builtin::pyfmt::parse_float({x}, {self.generate_value(op.result)})) {{
        case 1: break;
        case -1: builtin::hipy_request_fallback(); {fail}
        default: {fail}
    }}
    """
            case "scalar.int.from_string":
                if self._in_try_fn:
                    # See _failable_loads_into: no exception on a malformed
                    # literal, just flag the try body failed and return.
                    return (f"{self.generate_result(op.result)};\n"
                            f"if (!builtin::string::try_int_from_string({self.generate_value(op.args[0])}, {self.generate_value(op.result)})) "
                            f"{self._fail_try_stmt()}")
                return f"{self.generate_result(op.result)} =  builtin::string::int_from_string({self.generate_value(op.args[0])});"
            case "scalar.bool.to_string":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])} ? \"True\" : \"False\";"
            case "scalar.bool.to_python":
                return f"{self.generate_result(op.result)} =  py::bool_({self.generate_value(op.args[0])});"
            case "scalar.bool.from_python":
                return f"{self.generate_result(op.result)} =  (bool)PyObject_IsTrue({self.generate_value(op.args[0])}.ptr());"
            case "scalar.float.to_string":
                return f"{self.generate_result(op.result)} =  builtin::float_to_string({self.generate_value(op.args[0])});"
            case "scalar.float.to_python":
                match op.args[0].producer:
                    case ir.Constant(v=v):
                        self.global_py_constants[self.generate_value(op.result)] = f"py::float_({v});"
                        return ""
                    case _:
                        return f"{self.generate_result(op.result)} =  py::float_({self.generate_value(op.args[0])});"
            case "scalar.float.from_python":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])}.cast<{self.generate_type(op.result.type)}>();"
            case "scalar.float.from_int":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])};"
            case "scalar.float.to_int":
                return f"{self.generate_result(op.result)} =  builtin::float_to_int({self.generate_value(op.args[0])});"
            case "scalar.int.pyint_to_int64":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])};"
            case "scalar.int.int64_to_pyint":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])};"
            case "scalar.int.to_python":
                match op.args[0].producer:
                    case ir.Constant(v=v):
                        self.global_py_constants[self.generate_value(op.result)] = f"py::int_({v});"
                        return ""
                    case _:
                        return f"{self.generate_result(op.result)} =  py::int_({self.generate_value(op.args[0])});"
            case "scalar.int.from_python":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])}.cast<{self.generate_type(op.result.type)}>();"
            case "scalar.float.sqrt" | "scalar.float.log":
                # math.sqrt of a negative number / math.log of a non-positive one raise ValueError
                fn, bad = ("std::sqrt", "< 0") if op.name == "scalar.float.sqrt" else ("std::log", "<= 0")
                return f"""
    if ({self.generate_value(op.args[0])} {bad}) {{
        {self._raise_or_fail("math domain error")}
    }}
    {self.generate_result(op.result)} = {fn}(builtin::opaque({self.generate_value(op.args[0])}));
    """
            case "scalar.float.log10":
                return f"""
    if ({self.generate_value(op.args[0])} <= 0) {{
        {self._raise_or_fail("math domain error")}
    }}
    {self.generate_result(op.result)} = std::log10(builtin::opaque({self.generate_value(op.args[0])}));
    """
            case "scalar.float.exp":
                # (math.exp: OverflowError where the result does not fit a double)
                x = self.generate_value(op.args[0])
                return f"""
    {self.generate_result(op.result)} = std::exp(builtin::opaque({x}));
    if (std::isinf({self.generate_value(op.result)}) && std::isfinite({x})) {{
        {self._raise_or_fail("math range error")}
    }}
    """
            case "scalar.float.sin_checked" | "scalar.float.cos_checked":
                # (math.sin / math.cos: ValueError for an infinite argument)
                x = self.generate_value(op.args[0])
                fn = "std::sin" if op.name == "scalar.float.sin_checked" else "std::cos"
                return f"""
    if (std::isinf({x})) {{
        {self._raise_or_fail("math domain error")}
    }}
    {self.generate_result(op.result)} = {fn}(builtin::opaque({x}));
    """
            case "scalar.float.acos" | "scalar.float.asin_checked":
                x = self.generate_value(op.args[0])
                fn = "std::acos" if op.name == "scalar.float.acos" else "std::asin"
                return f"""
    if ({x} < -1.0 || {x} > 1.0) {{
        {self._raise_or_fail("math domain error")}
    }}
    {self.generate_result(op.result)} = {fn}(builtin::opaque({x}));
    """
            case "scalar.date.days":
                return f"{self.generate_result(op.result)} = static_cast<int64_t>({self.generate_value(op.args[0])});"
            case "scalar.date.to_python":
                self.enable_python |= True
                return f"{self.generate_result(op.result)} = builtin::date_to_py({self.generate_value(op.args[0])});"
            case "scalar.date.isoformat":
                return f"{self.generate_result(op.result)} = builtin::date_isoformat({self.generate_value(op.args[0])});"
            case "scalar.date.repr_args":
                return f"{self.generate_result(op.result)} = builtin::date_repr_args({self.generate_value(op.args[0])});"
            case "scalar.float.atan2":
                return f"{self.generate_result(op.result)} = std::atan2(builtin::opaque({self.generate_value(op.args[0])}), builtin::opaque({self.generate_value(op.args[1])}));"
            case "scalar.float.abs":
                return f"{self.generate_result(op.result)} = std::fabs({self.generate_value(op.args[0])});"
            case "scalar.int.abs":
                # (|INT64_MIN| is a Python int beyond 64 bits: CPython's row)
                x, r = self.generate_value(op.args[0]), self.generate_value(op.result)
                return f"""
    {self.generate_result(op.result)};
    if ({x} == INT64_MIN) {{ builtin::hipy_request_fallback(); {r} = 0; }}
    else {{ {r} = {x} < 0 ? -{x} : {x}; }}
    """
            case "scalar.float.ceil_int" | "scalar.float.floor_int" | "scalar.float.round_int":
                # math.ceil / math.floor / round(x): a Python int -- ValueError for NaN,
                # OverflowError for an infinity, and beyond 64 bits CPython's row
                x = self.generate_value(op.args[0])
                fn = {"scalar.float.ceil_int": "std::ceil", "scalar.float.floor_int": "std::floor",
                      "scalar.float.round_int": "std::nearbyint"}[op.name]
                r = self.generate_value(op.result)
                return f"""
    {self.generate_result(op.result)};
    if (std::isnan({x})) {{
        {self._raise_or_fail("cannot convert float NaN to integer")}
    }}
    if (std::isinf({x})) {{
        {self._raise_or_fail("cannot convert float infinity to integer")}
    }}
    {{
        double __hipy_r = {fn}({x});
        if (!(__hipy_r >= -9223372036854775808.0 && __hipy_r < 9223372036854775808.0)) {{
            builtin::hipy_request_fallback(); {r} = 0;
        }} else {{
            {r} = static_cast<int64_t>(__hipy_r);
        }}
    }}
    """
            case "scalar.float.round_ndigits":
                # round(x, n): a negative n (tens, hundreds) is CPython's row
                x, n = self.generate_value(op.args[0]), self.generate_value(op.args[1])
                r = self.generate_value(op.result)
                return f"""
    {self.generate_result(op.result)};
    if ({n} < 0) {{ builtin::hipy_request_fallback(); {r} = 0.0; }}
    else {{ {r} = builtin::pyfmt::round_ndigits({x}, {n}); }}
    """
            case "scalar.int.format" | "scalar.float.format" | "scalar.string.format":
                spec = self._format_spec(op.attributes)
                x = self.generate_value(op.args[0])
                if op.name == "scalar.int.format":
                    call = f"builtin::pyfmt::format_int({x}, {spec})"
                elif op.name == "scalar.float.format":
                    call = f"builtin::pyfmt::format_float({x}, {spec}, [](double d) {{ return builtin::float_to_string(d); }})"
                else:
                    call = f"builtin::pyfmt::format_str({x}, {spec})"
                return f"{self.generate_result(op.result)} = {call};"
            case "scalar.string.lstrip_chars" | "scalar.string.rstrip_chars" | "scalar.string.strip_chars":
                x, chars = self.generate_value(op.args[0]), self.generate_value(op.args[1])
                if op.name == "scalar.string.lstrip_chars":
                    e = f"builtin::pyfmt::lstrip_chars({x}, {chars})"
                elif op.name == "scalar.string.rstrip_chars":
                    e = f"builtin::pyfmt::rstrip_chars({x}, {chars})"
                else:
                    e = f"builtin::pyfmt::rstrip_chars(builtin::pyfmt::lstrip_chars({x}, {chars}), {chars})"
                return f"{self.generate_result(op.result)} = std::string({e});"
            case "scalar.string.zfill":
                return f"{self.generate_result(op.result)} = builtin::pyfmt::zfill({self.generate_value(op.args[0])}, {self.generate_value(op.args[1])});"
            case "scalar.string.translate":
                frm, to = op.attributes["from"], op.attributes["to"]
                return (f"{self.generate_result(op.result)} = builtin::pyfmt::translate({self.generate_value(op.args[0])}, "
                        f"\"{self.escape_for_cpp(frm)}\", \"{self.escape_for_cpp(to)}\");")
            case "scalar.float.erf":
                return f"{self.generate_result(op.result)} =  std::erf(builtin::opaque({self.generate_value(op.args[0])}));"
            case "scalar.float.sin":
                return f"{self.generate_result(op.result)} =  std::sin(builtin::opaque({self.generate_value(op.args[0])}));"
            case "scalar.float.cos":
                return f"{self.generate_result(op.result)} =  std::cos(builtin::opaque({self.generate_value(op.args[0])}));"
            case "scalar.float.arcsin":
                return f"{self.generate_result(op.result)} =  std::asin(builtin::opaque({self.generate_value(op.args[0])}));"
            case "scalar.float.pow":
                # x ** y as CPython's float_pow: ZeroDivisionError for 0.0 ** negative, a complex
                # result (negative ** fractional) CPython's row, OverflowError where the result
                # does not fit; else libm's pow, as CPython calls it (builtin::libm_pow)
                x, y = self.generate_value(op.args[0]), self.generate_value(op.args[1])
                r = self.generate_value(op.result)
                return f"""
    {self.generate_result(op.result)};
    if ({x} == 0.0 && {y} < 0.0 && std::isfinite({y})) {{
        {self._raise_or_fail("0.0 cannot be raised to a negative power")}
    }} else if ({x} < 0.0 && std::isfinite({x}) && std::isfinite({y}) && {y} != std::floor({y})) {{
        builtin::hipy_request_fallback(); {r} = 0.0;
    }} else {{
        {r} = builtin::libm_pow({x}, {y});
        if (std::isinf({r}) && std::isfinite({x}) && std::isfinite({y})) {{
            {self._raise_or_fail("Numerical result out of range")}
        }}
    }}
    """
            case "random.rand":
                return f"{self.generate_result(op.result)} =  drand48();"
            case "random.gauss":
                return f"{self.generate_result(op.result)} =  builtin::random_gauss({self.generate_value(op.args[0])}, {self.generate_value(op.args[1])});"

            case "scalar.string.to_python":
                match op.args[0].producer:
                    case ir.Constant(v=v):
                        self.global_py_constants[self.generate_value(op.result)] = f"py::str(\"{self.escape_for_cpp(v)}\");"
                        return ""
                    case _:
                        return f"{self.generate_result(op.result)} =  py::str({self.generate_value(op.args[0])});"
            case "scalar.bytes.to_python":
                return f"{self.generate_result(op.result)} =  py::bytes({self.generate_value(op.args[0])});"
            case "scalar.string.from_python":
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])}.cast<std::string>();"
            case "scalar.string.strip":
                return f"{self.generate_result(op.result)} =  builtin::string::strip({self.generate_value(op.args[0])});"
            case "scalar.string.rstrip":
                return f"{self.generate_result(op.result)} =  builtin::string::rstrip({self.generate_value(op.args[0])});"
            case "scalar.string.split":
                # (a list of std::string_view when hipy/opt/list_views.py proved the pieces only read)
                into = (f"builtin::string::split_into(__hipy_out, {self.generate_value(op.args[0])},"
                        f"{self.generate_value(op.args[1])},{self.generate_value(op.args[2])});")
                return self.generate_bulk_fill(op, f"std::vector<{self.generate_type(op.result.type.element_type)}>", into)
            case "scalar.string.sorted_chars":
                into = f"builtin::pyfmt::sorted_chars_into(__hipy_out, {self.generate_value(op.args[0])});"
                return self.generate_bulk_fill(op, f"std::vector<{self.generate_type(op.result.type.element_type)}>", into)
            case "scalar.string.split_whitespace":
                into = (f"builtin::string::split_whitespace_into(__hipy_out, {self.generate_value(op.args[0])},"
                        f"{self.generate_value(op.args[1])});")
                return self.generate_bulk_fill(op, f"std::vector<{self.generate_type(op.result.type.element_type)}>", into)
            case "scalar.string.count":
                return f"{self.generate_result(op.result)} =  builtin::string::count({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.startswith":
                return f"{self.generate_result(op.result)} =  builtin::string::startswith({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.endswith":
                return f"{self.generate_result(op.result)} =  builtin::string::endswith({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.find_isolated_digit_run":
                return f"{self.generate_result(op.result)} =  builtin::string::find_isolated_digit_run({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "re.findall_group1" | "re.test" | "re.match_group1_start" | "re.match_group1" | "re.sub_group1":
                return self.generate_re_builtin(op)
            case "json.loads_list_str":
                into = self._failable_loads_into("json_loads_list_str", self.generate_value(op.args[0]))
                return self.generate_bulk_fill(op, "std::vector<std::string>", into) + "\n" + self._stop_on_fallback()
            # ---- typed JSON handles: hipy/lib/json.py's json_list/json_dict, builtin.h's
            # "Typed JSON handles" block. Every one of these may request the CPython fallback.
            case "json.loads_handle":
                if not self._runs_at_most_once(op):
                    raise NotImplementedError(
                        f"{self.fn_name}: a typed json.loads inside a loop is not supported (its handles "
                        "would not survive the next iteration's parse)")
                parser = f"__hipy_json_parser{self.generate_unique_id()}"
                root_is_list = "true" if op.attributes["root"] == "list" else "false"
                if self._in_try_fn:
                    # See _failable_loads_into: certainly-invalid text flags the try body failed,
                    # so the UDF's except body runs with no C++ exception thrown.
                    return (f"struct {parser}_tag {{}}; simdjson::dom::parser& {parser} = builtin::hipy_site_parser<{parser}_tag>();\n"
                            f"{self.generate_result(op.result)};\n"
                            f"if (!builtin::json_loads_handle_try({parser}, {self.generate_value(op.args[0])}, "
                            f"{root_is_list}, {self.generate_value(op.result)})) {self._fail_try_stmt()}\n"
                            f"{self._stop_on_fallback()}")
                return (f"struct {parser}_tag {{}}; simdjson::dom::parser& {parser} = builtin::hipy_site_parser<{parser}_tag>();\n"
                        f"{self.generate_result(op.result)} = builtin::json_loads_handle({parser}, "
                        f"{self.generate_value(op.args[0])}, {root_is_list});\n"
                        f"{self._stop_on_fallback()}")
            case "json.null":
                return f"{self.generate_result(op.result)} = builtin::json_null_element();"
            case "json.expect_list":
                return f"(void) builtin::json_array({self.generate_value(op.args[0])});"
            case "json.expect_dict":
                return f"(void) builtin::json_object({self.generate_value(op.args[0])});"
            case "json.as_str":
                return f"{self.generate_result(op.result)} = builtin::json_as<std::string>({self.generate_value(op.args[0])});"
            case "json.list_len":
                return f"{self.generate_result(op.result)} = builtin::json_list_len({self.generate_value(op.args[0])});"
            case "json.dict_len":
                return f"{self.generate_result(op.result)} = builtin::json_dict_len({self.generate_value(op.args[0])});"
            case "json.dict_contains":
                return (f"{self.generate_result(op.result)} = builtin::json_dict_contains("
                        f"{self.generate_value(op.args[0])}, {self.generate_value(op.args[1])});")
            case "json.dict_find":
                return (f"{self.generate_result(op.result)} = builtin::json_dict_lookup("
                        f"{self.generate_value(op.args[0])}, {self.generate_value(op.args[1])});")
            case "json.list_at" | "json.dict_get":
                find, msg = (("json_list_at", "list index out of range") if op.name == "json.list_at"
                             else ("json_dict_find", "key not found"))
                return f"""
    {self.generate_result(op.result)};
    {{
        simdjson::dom::element __hipy_el;
        if (!builtin::{find}({self.generate_value(op.args[0])}, {self.generate_value(op.args[1])}, __hipy_el)) {{
            {self._raise_or_fail(msg)}
        }}
        {self.generate_value(op.result)} = builtin::json_as<{self.generate_type(op.result.type)}>(__hipy_el);
    }}
    """
            case "json.list_iter":
                iter_var = f"v{self.generate_unique_id()}"
                elem_t = self.generate_type(op.args[0].producer.func.args[2].type)
                acc = self._loop_accumulator_call_arg(op)
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    for (auto {iter_var}: builtin::json_array({self.generate_value(op.args[3])})){{
        {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{acc}, builtin::json_as<{elem_t}>({iter_var}));
        {self._loop_exit(op)}
    }}
                """
            case "json.dict_iter_keys" | "json.dict_iter_values" | "json.dict_iter_items":
                elem_type = op.args[0].producer.func.args[2].type
                match op.name:
                    case "json.dict_iter_keys":
                        elem = "__hipy_k" if getattr(elem_type, "view", False) else "std::string(__hipy_k)"
                    case "json.dict_iter_values":
                        elem = f"builtin::json_as<{self.generate_type(elem_type)}>(__hipy_v)"
                    case _:
                        elem = (f"std::make_tuple(std::string(__hipy_k), "
                                f"builtin::json_as<{self.generate_type(elem_type.members[1][1])}>(__hipy_v))")
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    builtin::json_dict_for_each({self.generate_value(op.args[3])}, [&](std::string_view __hipy_k, simdjson::dom::element __hipy_v) {{
        (void) __hipy_k; (void) __hipy_v;
        {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, {elem});
    }});
                """
            case "fallback.take":
                return f"{self.generate_result(op.result)} = builtin::hipy_take_fallback();"
            case "json.dumps_list_str":
                return f"{self.generate_result(op.result)} =  builtin::json_dumps_list_str({self.generate_value(op.args[0])});"
            case "json.dumps_str_escape":
                # One-element leaf: JSON-quote/escape a single string, with
                # no list traversal of its own -- see hipy/lib/json.py's
                # dumps() for why this exists as a per-element op rather
                # than json.dumps_list_str's bulk-list shape (it's what
                # makes json.dumps fusable with a comprehension/genexp that
                # feeds it, the same way str.join already is).
                return f"{self.generate_result(op.result)} =  builtin::json_dumps_str_escape({self.generate_value(op.args[0])});"
            case "scalar.string.concatenate_json_escaped":
                a, x = op.args
                if op in self.last_use.get(a, ()) and self._expensive_to_copy(a.type):
                    acc = f"std::move({self.generate_value(a)})"
                elif isinstance(a.type, ir.StringType) and a.type.view:
                    acc = f"std::string({self.generate_value(a)})"
                else:
                    acc = self.generate_value(a)
                return f"{self.generate_result(op.result)} =  builtin::concat_json_escaped({acc}, {self.generate_value(x)});"
            case "scalar.string.split.nth" | "scalar.string.split_whitespace.nth" | "re.findall_group1.nth":
                # s.split(sep)[k] / re.findall(p, s)[k] without the list (peepholes.py)
                args = [self.generate_value(a) for a in op.args]
                match op.name:
                    case "scalar.string.split.nth":
                        call = f"builtin::string::split_nth({', '.join(args)})"
                    case "scalar.string.split_whitespace.nth":
                        call = f"builtin::string::split_whitespace_nth({', '.join(args)})"
                    case _:
                        call = f"builtin::string::re_findall_group1_nth({args[0]}, {self._re_var(op.attributes['pattern'], op.attributes.get('scan'))}, {args[1]})"
                return f"""
    {self.generate_result(op.result)};
    {{
        auto __hipy_piece = {call};
        if (!__hipy_piece) {{
            {self._raise_or_fail("list index out of range")}
        }}
        {self.generate_value(op.result)} = std::string(*__hipy_piece);
    }}
    """
            case "shape.matches":
                decl, expr = self.shape_guard(op.attributes["shape"], self.generate_value(op.args[0]))
                self.global_constants += decl
                return f"{self.generate_result(op.result)} = {expr};"
            case "shape.digits_to_int":
                # int() of a string the shape guarantees is n digits: no parse, no error path
                s_ = self.generate_value(op.args[0])
                n = op.attributes["n"]
                expr = " + ".join(f"INT64_C({10 ** (n - 1 - i)}) * ({s_}[{i}] - '0')" for i in range(n))
                return f"{self.generate_result(op.result)} = {expr};"
            case "scalar.string.at_eq":
                # s[i] == "c" / s[i] != "c" without the one-character string (peepholes.py),
                # with scalar.string.at's bounds check
                s_, i_ = (self.generate_value(a) for a in op.args)
                c = op.attributes["char"]
                c_lit = str(ord(c))     # (an ASCII char, compared as its code)
                cmp = "!=" if op.attributes["negate"] else "=="
                if (op.attributes or {}).get("cp"):
                    # character index (builtin.h's char_offset): the character there equals the
                    # ASCII `c` iff its first byte does
                    b = f"__hipy_b{self.generate_unique_id()}"
                    return (f"{self.generate_result(op.result)};\n"
                            f"size_t {b} = {i_} < 0 ? SIZE_MAX : builtin::string::char_offset({s_}, {i_});\n"
                            f"if ({b} >= {s_}.size()) "
                            f"{self._raise_or_fail('string index out of range')}\n"
                            f"{self.generate_value(op.result)} = static_cast<unsigned char>({s_}[{b}]) {cmp} {c_lit};")
                return (f"{self.generate_result(op.result)};\n"
                        f"if ({i_} < 0 || static_cast<size_t>({i_}) >= {s_}.size()) "
                        f"{self._raise_or_fail('string index out of range')}\n"
                        f"{self.generate_value(op.result)} = static_cast<unsigned char>({s_}[static_cast<size_t>({i_})]) {cmp} {c_lit};")
            case "scalar.string.lower":
                return f"{self.generate_result(op.result)} =  builtin::string::lower({self.generate_value(op.args[0])});"
            case "scalar.string.upper":
                return f"{self.generate_result(op.result)} =  builtin::string::upper({self.generate_value(op.args[0])});"
            case "scalar.string.substr":
                # hipy/opt/view_analysis.py may have proven this
                # particular substr's result never needs to own its own
                # buffer (every use is view-safe, and the source is
                # pinned against move-on-last-use -- see that module's
                # docstring) -- in which case op.result.type is
                # StringType(view=True) and generate_type above already
                # emits std::string_view for it; substr_view returns a
                # view into args[0]'s existing buffer instead of
                # allocating a new one. Otherwise this is the original,
                # always-safe, always-copying path.
                fn = "substr_view" if op.result.type.view else "substr"
                if (op.attributes or {}).get("cp"):
                    fn = fn.replace("substr", "substr_cp")      # character bounds, see builtin.h
                return f"{self.generate_result(op.result)} =  builtin::string::{fn}({self.generate_value(op.args[0])},{self.generate_value(op.args[1])},{self.generate_value(op.args[2])});"
            case "scalar.string.contains":
                return f"{self.generate_result(op.result)} =  builtin::string::contains({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.compare.eq":
                return binary_op(lambda x, y: f"{x}=={y}")
            case "scalar.string.compare.neq":
                return binary_op(lambda x, y: f"{x}!={y}")
            case "scalar.string.compare.lt":
                return binary_op(lambda x, y: f"{x}<{y}")
            case "scalar.string.compare.gt":
                return binary_op(lambda x, y: f"{x}>{y}")
            case "scalar.string.compare.lte":
                return binary_op(lambda x, y: f"{x}<={y}")
            case "scalar.string.compare.gte":
                return binary_op(lambda x, y: f"{x}>={y}")
            case "scalar.string.at" if (op.attributes or {}).get("cp"):
                s_, i_ = (self.generate_value(a) for a in op.args)
                b = f"__hipy_b{self.generate_unique_id()}"
                return (f"{self.generate_result(op.result)};\n"
                        f"size_t {b} = {i_} < 0 ? SIZE_MAX : builtin::string::char_offset({s_}, {i_});\n"
                        f"if ({b} >= {s_}.size()) {self._raise_or_fail('string index out of range')}\n"
                        f"{self.generate_value(op.result)} = std::string({s_}.substr({b}, builtin::string::char_bytes_at({s_}, {b})));")
            case "scalar.string.at":
                if self._in_try_fn:
                    # Same bounds check builtin::string::at makes, done
                    # here so a failure takes the error-code path; the
                    # at() call below then can't throw.
                    return (f"{self.generate_result(op.result)};\n"
                            f"if ({self.generate_value(op.args[1])} < 0 || static_cast<size_t>({self.generate_value(op.args[1])}) >= {self.generate_value(op.args[0])}.size()) "
                            f"{self._fail_try_stmt()}\n"
                            f"{self.generate_value(op.result)} = builtin::string::at({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});")
                return f"{self.generate_result(op.result)} =  builtin::string::at({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}.size();"
            case "scalar.string.char_length":
                return f"{self.generate_result(op.result)} = builtin::string::char_length({self.generate_value(op.args[0])});"
            case "scalar.string.require_ascii":
                return f"builtin::string::require_ascii({self.generate_value(op.args[0])});"
            case "scalar.string.require_ascii_prefix":
                return (f"builtin::string::require_ascii_prefix({self.generate_value(op.args[0])}, "
                        f"{self.generate_value(op.args[1])});")
            case "scalar.string.find":
                return f"{self.generate_result(op.result)} =  builtin::string::find({self.generate_value(op.args[0])},{self.generate_value(op.args[1])},{self.generate_value(op.args[2])},{self.generate_value(op.args[3])});"
            case "scalar.string.rfind":
                return f"{self.generate_result(op.result)} =  builtin::string::rfind({self.generate_value(op.args[0])},{self.generate_value(op.args[1])},{self.generate_value(op.args[2])},{self.generate_value(op.args[3])});"
            case "scalar.string.replace":
                return f"{self.generate_result(op.result)} =  builtin::string::replace({self.generate_value(op.args[0])},{self.generate_value(op.args[1])},{self.generate_value(op.args[2])});"
            case "list.create":
                elem_t = self.generate_type(op.result.type.element_type)
                if not op.result.type.boxed:
                    # See builtin_commons.h's stack_ptr: the actual
                    # storage is a plain stack local declared right here,
                    # at the value's single "creation" point; every other
                    # generated use of this value (append, sort, packing
                    # into a read-only-input tuple, ...) already goes
                    # through -> / * unchanged, so nothing past this one
                    # statement needs to know it isn't heap-allocated.
                    storage_var = f"{self.generate_value(op.result)}_storage"
                    return (f"std::vector<{elem_t}> {storage_var};\n"
                            f"{self.generate_result(op.result)}(&{storage_var});")
                return f"{self.generate_result(op.result)} = builtin::make_ref<std::vector<{elem_t}>>();"
            case "list.append":
                if isinstance(op.args[1].type, ir.StringType) and op.args[1].type.view:
                    # a std::string_view (view_analysis): the list stores its own copy
                    return f"{self.generate_value(op.args[0])}->emplace_back({self.generate_value(op.args[1])});"
                return f"{self.generate_value(op.args[0])}->push_back({self.maybe_move(op, op.args[1])});"
            case "list.iter":
                iter_var = f"v{self.generate_unique_id()}"
                acc = self._loop_accumulator_call_arg(op)
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    for (auto& {iter_var}: *{self.generate_value(op.args[3])}){{
        {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{acc}, {iter_var});
        {self._loop_exit(op)}
    }}
                """
            case "scalar.string.iter":
                iter_var = f"v{self.generate_unique_id()}"
                acc = self._loop_accumulator_call_arg(op)
                return f"""
            {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
            for (auto {iter_var}=0ull;{iter_var}<{self.generate_value(op.args[3])}.size();{iter_var}++){{
                {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{acc}, std::string(1,{self.generate_value(op.args[3])}[{iter_var}]));
                {self._loop_exit(op)}
            }}
                        """
            case "kmeans1d.labels":
                a = [self.generate_value(x) for x in op.args]
                return (f"{self.generate_result(op.result)} = builtin::kmeans1d_labels(*{a[0]}, {a[1]}, {a[2]}, "
                        f"static_cast<double>({a[3]}), {a[4]});")
            case "list.json_escape_each":
                # (stream_producers.hoist_json_escapes) each element json.dumps-quoted, once
                return self.generate_bulk_fill(
                    op, "builtin::recycling_strings" if not op.result.type.boxed else "std::vector<std::string>",
                    f"builtin::json_escape_each_into(__hipy_out, *{self.generate_value(op.args[0])});")
            case "itertools.combinations":
                return (f"{self.generate_result(op.result)} = builtin::itertools_combinations("
                        f"*{self.generate_value(op.args[0])}, {self.generate_value(op.args[1])});")
            case "itertools.combinations.iter":
                # (hipy/opt/stream_producers.py) each combination in one reused buffer, read-only
                acc = self._loop_accumulator_call_arg(op)
                go_on = self._loop_continue_expr(op)
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    builtin::combinations_for_each(*{self.generate_value(op.args[3])}, {self.generate_value(op.args[4])},
        [&](const auto& __hipy_comb) {{ {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{acc}, __hipy_comb); return {go_on}; }});
                """
            case ("scalar.string.split.iter" | "scalar.string.split_whitespace.iter" | "re.findall_group1.iter"
                  | "dict.top_n_keys_by_value.iter"):
                # A loop over the pieces of a split/findall as they are found, without the list
                # (hipy/opt/stream_producers.py): args = [fn, ro, iv, <the producer's args>].
                acc = self._loop_accumulator_call_arg(op)
                elem_t = self._loop_element_type(op)
                elem = "__hipy_piece" if isinstance(elem_t, ir.StringType) and elem_t.view else "std::string(__hipy_piece)"
                go_on = self._loop_continue_expr(op)
                body = (f"[&](std::string_view __hipy_piece) {{ {self.generate_value(op.result)} = "
                        f"{self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{acc}, {elem}); "
                        f"return {go_on}; }}")
                src = op.args[3:]
                match op.name:
                    case "dict.top_n_keys_by_value.iter":
                        return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    builtin::top_n_keys_by_value_for_each(*{self.generate_value(src[0])}, {self.generate_value(src[1])}, {body});
                """
                    case "scalar.string.split.iter":
                        call = (f"builtin::string::split_for_each({self.generate_value(src[0])}, "
                                f"{self.generate_value(src[1])}, {self.generate_value(src[2])}, {body});")
                    case "scalar.string.split_whitespace.iter":
                        call = (f"builtin::string::split_whitespace_for_each({self.generate_value(src[0])}, "
                                f"{self.generate_value(src[1])}, {body});")
                    case _:
                        call = (f"builtin::string::re_findall_group1_for_each({self.generate_value(src[0])}, "
                                f"{self._re_var(op.attributes['pattern'], op.attributes.get('scan'))}, {body});")
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    {call}
                """
            case "scalar.string.split.filter_join_lookup":
                # (stream_producers.batch_filter_joins) the split and its lookups batched, see
                # builtin::string::filter_join_lookup; args = [s, d, maxsplit, sep, prefix, T]
                s_, d_, _m, sep_, pre_, tbl = (self.generate_value(x) for x in op.args)
                at = op.attributes
                fields = ", ".join("__hipy_fj.first" if m == at["first"] else "std::move(__hipy_fj.second)"
                                   for m, _ in op.result.type.members)
                b = lambda k: "true" if at[k] else "false"
                return f"""
    {self.generate_result(op.result)};
    {{
        auto __hipy_fj = builtin::string::filter_join_lookup({s_}, {d_}, {sep_}, {pre_}, *{tbl}, {b("negate")}, {b("nonempty")}, {b("lower_first")});
        {self.generate_value(op.result)} = std::make_tuple({fields});
    }}
                """
            case "scalar.string.split.filter_join" | "scalar.string.split_whitespace.filter_join":
                # (stream_producers.fuse_filter_joins) sep.join(x for x in s.split(d) if pred(x)):
                # args = [pred, ro, iv, <the split's args>, sep]; the kept pieces appended to one
                # string, which with the "first" flag becomes the record the loop used to return
                pred_elem_t = self._loop_element_type(op)
                elem = "__hipy_piece" if isinstance(pred_elem_t, ir.StringType) and pred_elem_t.view else "std::string(__hipy_piece)"
                src, sep = op.args[3:-1], self.generate_value(op.args[-1])
                f_m, a_m = op.attributes["first"], op.attributes["acc"]
                init = op.args[2].producer
                prefix = self.generate_value(init.values[a_m])
                fn, ro = self.generate_value(op.args[0]), self.generate_value(op.args[1])
                body = (f"[&](std::string_view __hipy_piece) {{ if ({fn}({ro}, std::tuple<>{{}}, {elem})) {{ "
                        f"if (!__hipy_first) __hipy_out.append({sep}); __hipy_first = false; "
                        f"__hipy_out.append(__hipy_piece); }} return true; }}")
                if op.name == "scalar.string.split.filter_join":
                    call = (f"builtin::string::split_for_each({self.generate_value(src[0])}, "
                            f"{self.generate_value(src[1])}, {self.generate_value(src[2])}, {body});")
                else:
                    call = (f"builtin::string::split_whitespace_for_each({self.generate_value(src[0])}, "
                            f"{self.generate_value(src[1])}, {body});")
                fields = ", ".join("__hipy_first" if m == f_m else "std::move(__hipy_out)"
                                   for m, _ in op.result.type.members)
                return f"""
    {self.generate_result(op.result)};
    {{
        std::string __hipy_out = builtin::pooled_string(std::string_view({prefix}).size() + std::string_view({self.generate_value(src[0])}).size());
        __hipy_out.append({prefix});
        bool __hipy_first = true;
        {call}
        {self.generate_value(op.result)} = std::make_tuple({fields});
    }}
                """
            case "list.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "list.at":
                elem = self.maybe_move_element(op, op.args[0], "__hipy_lst[__hipy_idx]", op.result.type)
                return f"""
    {self.generate_result(op.result)};
    {{
        auto& __hipy_lst = *{self.generate_value(op.args[0])};
        auto __hipy_idx = {self.generate_value(op.args[1])};
        if (__hipy_idx < 0 || static_cast<size_t>(__hipy_idx) >= __hipy_lst.size()) {{
            {self._raise_or_fail("list index out of range")}
        }}
        {self.generate_value(op.result)} = {elem};
    }}
    """
            case "list.set":
                return f"(*{self.generate_value(op.args[0])})[{self.generate_value(op.args[1])}] = {self.generate_value(op.args[2])};"
            case "list.sort":
                # The comparator is invoked O(n log n) times by std::sort,
                # so by-value lambda params (the previous `auto left, auto
                # right`) copied two elements out of the vector on *every*
                # comparison -- for a list[str], two full string copies per
                # comparison, even though the comparator function itself
                # (op.args[1], e.g. a user sort key/cmp compiled to a
                # top-level function) already takes its own params by
                # const reference (see generate_param_type). `const auto&`
                # here removes that copy entirely; std::sort's own element
                # swaps/moves (reordering the vector's actual storage) are
                # unaffected, since those already go through std::string's
                # move assignment regardless of this lambda's signature.
                et = getattr(op.args[0].type, "element_type", None)
                if isinstance(et, ir.StringType) and et.view:
                    # (list_views.py: the default `<`, on the views themselves)
                    return f"std::sort({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end());"
                return f"std::sort({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end(),[&](const auto& left, const auto& right){{return {call(op.args[1],"left,right")};}});"
            case "set.from_list":
                return f"{self.generate_result(op.result)} = builtin::make_ref<{self.generate_set_cpp_type(op.result.type.element_type)}>({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end());"
            case "set.create":
                # Empty-set counterpart to set.from_list above, plus
                # set.insert below for single-element mutation -- see
                # set.__create__ in hipy/lib/builtins.py for why this
                # (rather than always going through the bulk set.from_list
                # call) exists: it lets set(...) construction be written
                # as a genuinely traced per-element loop, which HiPy's
                # generic loop-fusion pass (hipy/opt/list_patterns.py) can
                # then fuse with a comprehension/genexp feeding it.
                elem_t = self.generate_type(op.result.type.element_type)
                set_t = self.generate_set_cpp_type(op.result.type.element_type)
                if not op.result.type.boxed:
                    storage_var = f"{self.generate_value(op.result)}_storage"
                    return (f"{set_t} {storage_var};\n"
                            f"{self.generate_result(op.result)}(&{storage_var});")
                return f"{self.generate_result(op.result)} = builtin::make_ref<{set_t}>();"
            case "set.insert":
                if isinstance(op.args[1].type, ir.StringType) and op.args[1].type.view:
                    # a std::string_view (view_analysis): heterogeneous lookup first, so a piece
                    # already in the set is not copied
                    s = self.generate_value(op.args[0])
                    v = self.generate_value(op.args[1])
                    if isinstance(op.args[0].type.element_type, ir.StringType):
                        return f"{s}->insert({v});"     # (builtin::string_set: copies only when absent)
                    return f"if (!{s}->contains({v})) {s}->emplace({v});"
                return f"{self.generate_value(op.args[0])}->insert({self.maybe_move(op, op.args[1])});"
            case "set.to_list":
                elem_t = self.generate_type(op.result.type.element_type)
                into = f"__hipy_out.assign({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end());"
                return self.generate_bulk_fill(op, f"std::vector<{elem_t}>", into)
            case "set.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "set.contains":
                # args[1] (the key) is only ever read here -- .count()
                # does a hash+equality-compare, never stores or returns
                # it -- so it's in _VIEW_SAFE_ARG at position 1 (see
                # hipy/opt/view_analysis.py). That's only allocation-free
                # for a std::string_view key because the set itself is
                # instantiated via generate_set_cpp_type's transparent
                # hash/equal (builtin::string_set) when its element type
                # is a string -- see generate_type's ir.SetType case and
                # builtin_commons.h's transparent_string_hash/_equal.
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->count({self.generate_value(op.args[1])}) > 0;"
            case "set.intersect":
                # Bulk producer, same shape as set.to_list above: proven
                # non-escaping by escape_analysis lets generate_bulk_fill
                # give this stack storage instead of always heap
                # allocating -- e.g. jaccard's intersection/union, which
                # are only ever read (size(), iterated) and never
                # returned or stored.
                set_t = self.generate_set_cpp_type(op.result.type.element_type)
                a = self.generate_value(op.args[0])
                b = self.generate_value(op.args[1])
                into = f"""auto& __hipy_a = *{a}; auto& __hipy_b = *{b};
        auto& __hipy_small = __hipy_a.size() < __hipy_b.size() ? __hipy_a : __hipy_b;
        auto& __hipy_big = __hipy_a.size() < __hipy_b.size() ? __hipy_b : __hipy_a;
        for (const auto& __hipy_v : __hipy_small) {{
            if (__hipy_big.count(__hipy_v) > 0) {{
                __hipy_out.insert(__hipy_v);
            }}
        }}"""
                return self.generate_bulk_fill(op, set_t, into)
            case "set.union":
                set_t = self.generate_set_cpp_type(op.result.type.element_type)
                a = self.generate_value(op.args[0])
                b = self.generate_value(op.args[1])
                into = f"__hipy_out = {set_t}(*{a}); __hipy_out.insert({b}->begin(), {b}->end());"
                return self.generate_bulk_fill(op, set_t, into)
            case "try_or_default":
                # HiPy-internal failures (index errors, parse errors,
                # etc.) throw builtin::HipyError; genuine foreign
                # exceptions (pybind11/Python-object interop) can surface
                # too. `catch (...)` covers both the same way Python's
                # bare `except:` does.
                return f"""
    {self.generate_result(op.result)};
    try{{
        {self.generate_value(op.result)} = {self.generate_value(op.args[0])}();
        }} catch (...) {{
        {self.generate_value(op.result)} = {self.generate_value(op.args[1])};
        }}
    """
            case "try_except" if _try_body_cannot_fail(op.args[0]):
                # A try body made only of operations that cannot fail (slicing, concatenation,
                # comparisons, constants -- see _try_body_cannot_fail) never runs its except:
                # the call is the try body's own, with no try block, no catch handler and no
                # read of the try-failed flag after it.
                return f"{self.generate_result(op.result)} = {call(op.args[0], '')};"
            case "try_except":
                # Same reasoning as try_or_default above, except the try
                # body can also fail *without* throwing: builtins with a
                # non-throwing form (see _failable_loads_into) flag
                # builtin::hipy_fail_try() and return a default result,
                # which is read right after the call. The except body is
                # deliberately run outside both the try block and the
                # catch handler, so an exception it throws propagates
                # exactly as before and is not re-caught by this site.
                return f"""
    {self.generate_result(op.result)};
    {{
        bool __try_failed = false;
        try{{
            {self.generate_value(op.result)} = {call(op.args[0], "")};
            __try_failed = builtin::hipy_take_try_failed();
        }} catch (...) {{
            __try_failed = true;
        }}
        if (__try_failed) {{
            {self.generate_value(op.result)} = {call(op.args[1], "")};
        }}
    }}
    """
            case "test.apply":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}({', '.join(map(self.generate_value, op.args[1:]))});"
            case "range.iter":
                start = self.generate_value(op.args[3])
                stop = self.generate_value(op.args[4])
                step = self.generate_value(op.args[5])
                initial_value = self.generate_value(op.args[2])
                read_only = self.generate_value(op.args[1])
                iter_var = f"i{self.generate_unique_id()}"
                return f"""
    {self.generate_result(op.result)} = {initial_value};
    for (int64_t {iter_var} = {start}; {step}<0 ? ({iter_var}>{stop}):({iter_var}<{stop});{iter_var}+={step}){{
        {self.generate_value(op.result)} = {call(op.args[0], f"{read_only},{self.generate_value(op.result)},{iter_var}")};
        {self._loop_exit(op)}
    }}
    """
            case "while.iter":
                initial_value = self.generate_value(op.args[3])
                read_only = self.generate_value(op.args[2])
                iter_var = f"i{self.generate_unique_id()}"
                return f"""
    {self.generate_result(op.result)} = {initial_value};
    while({call(op.args[0], f"{read_only},{self.generate_value(op.result)}")}){{
        {self.generate_value(op.result)} = {call(op.args[1], f"{read_only},{self.generate_value(op.result)}")};
    }}
    """
            case "python.create_list":
                return f"{self.generate_result(op.result)} = py::list();"
            case "python.get_none":
                return f"{self.generate_result(op.result)} = py::none();"
            case "python.create_slice":
                return f"{self.generate_result(op.result)} = py::slice({self.generate_value(op.args[0])},{self.generate_value(op.args[1])},{self.generate_value(op.args[2])});"
            case "python.create_dict":
                return f"{self.generate_result(op.result)} = py::dict();"
            case "python.tuple_from_list":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}.cast<py::tuple>();"
            case "python.operator.gt":
                return py_cmp_op("Py_GT")
            case "python.operator.lt":
                return py_cmp_op("Py_LT")
            case "python.operator.eq":
                return py_cmp_op("Py_EQ")
            case "python.operator.add":
                return binary_op(lambda x, y: f"{x}+{y}")
            case "python.operator.sub":
                return binary_op(lambda x, y: f"{x}-{y}")
            case "python.operator.mul":
                return binary_op(lambda x, y: f"{x}*{y}")
            case "python.operator.div":
                return binary_op(lambda x, y: f"{x}/{y}")
            case "python.operator.mod":
                return binary_op(lambda x, y: f"{x}%{y}")
            case "python.operator.contains":
                return binary_op(lambda x, y: f"{x}.contains({y})")
            case "dict.create":
                dict_t = self.generate_dict_cpp_type(op.result.type.key_type, op.result.type.val_type)
                if not op.result.type.boxed:
                    storage_var = f"{self.generate_value(op.result)}_storage"
                    return (f"{dict_t} {storage_var};\n"
                            f"{self.generate_result(op.result)}(&{storage_var});")
                return f"{self.generate_result(op.result)} = builtin::make_ref<{dict_t}>();"
            case "dict.set":
                # Unlike dict.get/dict.contains below, operator[] has no
                # C++20 heterogeneous overload (P0919 only added it to
                # find/count/contains/erase/equal_range) -- an *insertion*
                # needs a real key_type to actually construct/store, so
                # this key can never be a view. Not in _VIEW_SAFE_ARG.
                return f"{self.generate_value(op.args[0])}->operator[]({self.maybe_move(op, op.args[1])}) = {self.maybe_move(op, op.args[2])};"
            case "null.set":
                return "builtin::hipy_set_null();"
            case "null.settle":
                # a None that is used rather than returned: CPython takes over (Context._settle_none)
                return "if (builtin::hipy_take_null()) { builtin::hipy_request_fallback(); }"
            case "fallback.request":
                return "builtin::hipy_request_fallback();"
            case "guard.forced_miss":
                return f"{self.generate_result(op.result)} = builtin::hipy_forced_miss();"
            case "fallback.take_retry":
                return f"{self.generate_result(op.result)} = builtin::hipy_take_fallback_retry();"
            case "null.take":
                return f"{self.generate_result(op.result)} = builtin::hipy_take_null();"
            case "null.clear":
                return "builtin::hipy_clear_null();"
            case "dict.get" if getattr(op.args[0].type, "phf", None) is not None:
                # a perfect hash table (hipy/opt/structure_specialization.py): one probe; a miss
                # raises KeyError exactly as the hash map did. The constant is never moved from.
                return f"""
    {self.generate_result(op.result)};
    {{
        auto __hipy_e = {self.generate_value(op.args[0])}->find({self.generate_value(op.args[1])});
        if (__hipy_e == nullptr) {{
            {self._raise_or_fail("key not found")}
        }}
        {self.generate_value(op.result)} = __hipy_e->second;
    }}
    """
            case "dict.get":
                elem = self.maybe_move_element(op, op.args[0], "__hipy_it->second", op.result.type)
                return f"""
    {self.generate_result(op.result)};
    {{
        auto& __hipy_map = *{self.generate_value(op.args[0])};
        auto __hipy_it = __hipy_map.find({self.generate_value(op.args[1])});
        if (__hipy_it == __hipy_map.end()) {{
            {self._raise_or_fail("key not found")}
        }}
        {self.generate_value(op.result)} = {elem};
    }}
    """
            case "set.intersect_size":
                # len(a & b) without building a & b (peepholes.py)
                a, b = (self.generate_value(v) for v in op.args)
                return f"""
    {self.generate_result(op.result)} = 0;
    {{
        auto& __hipy_a = *{a}; auto& __hipy_b = *{b};
        auto& __hipy_small = __hipy_a.size() < __hipy_b.size() ? __hipy_a : __hipy_b;
        auto& __hipy_big = __hipy_a.size() < __hipy_b.size() ? __hipy_b : __hipy_a;
        for (const auto& __hipy_v : __hipy_small) {{ if (__hipy_big.contains(__hipy_v)) {self.generate_value(op.result)}++; }}
    }}
    """
            case "set.union_size":
                # len(a | b) without building a | b: |a| + |b \\ a| (peepholes.py)
                a, b = (self.generate_value(v) for v in op.args)
                return f"""
    {self.generate_result(op.result)} = {a}->size();
    {{
        auto& __hipy_a = *{a};
        for (const auto& __hipy_v : *{b}) {{ if (!__hipy_a.contains(__hipy_v)) {self.generate_value(op.result)}++; }}
    }}
    """
            case "dict.count_add":
                # `if k in d: d[k] = d[k] + a else: d[k] = b` in one lookup (peepholes.py); a view
                # key is copied only when it is inserted (ordered_map::try_emplace is heterogeneous)
                return (f"{{ auto __hipy_ins = {self.generate_value(op.args[0])}->try_emplace("
                        f"{self.maybe_move(op, op.args[1])}, {op.attributes['init']}); "
                        f"if (!__hipy_ins.second) __hipy_ins.first->second += {op.attributes['add']}; }}")
            case "dict.contains":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->contains({self.generate_value(op.args[1])});"
            case "dict.iter_keys":
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
            {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
            for (auto& {iter_var}: *{self.generate_value(op.args[3])}){{
                {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, {iter_var}.first);
                {self._loop_exit(op)}
            }}
                        """
            case "dict.iter_items":
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
            {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
            for (auto& {iter_var}: *{self.generate_value(op.args[3])}){{
                {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, std::make_tuple({iter_var}.first, {iter_var}.second));
                {self._loop_exit(op)}
            }}
                        """
            case "dict.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "dict.top_n_keys_by_value":
                key_t = self.generate_type(op.result.type.element_type)
                d = self.generate_value(op.args[0])
                n = self.generate_value(op.args[1])
                # heapq.nlargest(n, d, key=d.get): see builtin::top_n_keys_by_value_for_each
                into = (f"builtin::top_n_keys_by_value_for_each(*{d}, {n}, [&](const auto& __hipy_k) "
                        f"{{ __hipy_out.push_back(__hipy_k); return true; }});")
                return self.generate_bulk_fill(op, f"std::vector<{key_t}>", into)
            case "array.create_empty":
                num_dimensions = len(op.result.type.shape)
                dims = f"builtin::tupleToArray({self.generate_value(op.args[0])})"
                return f"{self.generate_result(op.result)} = builtin::make_ref<builtin::ndarray<{self.generate_type(op.result.type.element_type)},{num_dimensions}>>({dims});"
            case "array.reshape":
                num_dimensions = len(op.result.type.shape)
                dims = f"builtin::tupleToArray({self.generate_value(op.args[1])})"
                return f"{self.generate_result(op.result)} ={self.generate_value(op.args[0])}->reshape({dims});"
            case "array.to_python":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->to_numpy();"
            case "array.fill":
                return iter_rec(op.args[0], len(op.args[0].type.shape), 0, [], lambda
                    indices: f"{self.generate_value(op.args[0])}->byIndices({{ {",".join(indices)} }}) = {self.generate_value(op.args[1])}(std::make_tuple({",".join(indices)}));")
            case "array.apply_scalar":
                res = f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->with_same_dims<{self.generate_type(op.result.type.element_type)}>();"
                res += iter_rec(op.args[0], len(op.args[0].type.shape), 0, [], lambda
                    indices: f"{self.generate_value(op.result)}->byIndices({{ {",".join(indices)} }}) = {self.generate_value(op.args[1])}({self.generate_value(op.args[0])}->byIndices({{ {",".join(indices)} }}));")
                return res
            case "array.binary_op":
                res = f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->with_same_dims<{self.generate_type(op.result.type.element_type)}>();"
                res += iter_rec(op.args[0], len(op.args[0].type.shape), 0, [], lambda
                    indices: f"{self.generate_value(op.result)}->byIndices({{ {",".join(indices)} }}) = {self.generate_value(op.args[2])}({self.generate_value(op.args[0])}->byIndices({{ {",".join(indices)} }}),{self.generate_value(op.args[1])}->byIndices({{ {",".join(indices)} }}));")
                return res
            case "array.compute":
                res = f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->with_same_dims<{self.generate_type(op.result.type.element_type)}>();"
                res += iter_rec(op.args[0], len(op.args[0].type.shape), 0, [], lambda
                    indices: f"{self.generate_value(op.result)}->byIndices({{ {",".join(indices)} }}) = {call(op.args[-1], ", ".join([f"{self.generate_value(a)}->byIndices({{ {",".join(indices)} }})" for a in op.args[:-1]]))};")
                return res
            case "array.get":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->byIndices({{ {",".join(map(self.generate_value, op.args[1:]))} }});"
            case "array.set":
                return f"{self.generate_value(op.args[0])}->byIndices({{ {",".join(map(self.generate_value, op.args[1:-1]))} }}) = {self.generate_value(op.args[-1])};"
            case "array.copy":
                return iter_rec(op.args[0], len(op.args[0].type.shape), 0, [], lambda
                    indices: f"{self.generate_value(op.args[0])}->byIndices({{ {",".join(indices)} }}) = {self.generate_value(op.args[1])}->byIndices({{ {",".join(indices)} }});")
            case "array.create_view":
                array = op.args[0]
                info_vector = f"view_infos{self.generate_unique_id()}"
                offset = f"offset{self.generate_unique_id()}"
                dims = f"dims{self.generate_unique_id()}"
                strides = f"strides{self.generate_unique_id()}"

                def create_view_info(arg):
                    match arg.type:
                        case ir.IntType():
                            return f"{{ .selective=true, .offset=(size_t){self.generate_value(arg)}, .end=0, .step=1 }}"
                        case ir.RecordType():
                            return f"{{ .selective=false, .offset=(size_t)std::get<0>({self.generate_value(arg)}), .end=(size_t)std::get<1>({self.generate_value(arg)}), .step=(size_t)std::get<2>({self.generate_value(arg)}) }}"
                        case _:
                            raise NotImplementedError(f"Type {arg.type} not implemented")

                return f"""
                std::vector<builtin::view_info> {info_vector};
                {"\n".join([f"{info_vector}.push_back({create_view_info(view_info)});" for view_info in op.args[1:]])}
                auto [{offset}, {dims}, {strides}] = builtin::computeOffsetAndStrides<{len(op.result.type.shape)}>({info_vector}, {self.generate_value(array)}->getStrides(), {self.generate_value(array)}->getOffset());
                {self.generate_result(op.result)} = builtin::make_ref<builtin::ndarray<{self.generate_type(array.type.element_type)},{len(op.result.type.shape)}>>({self.generate_value(array)}->get_data(), {dims}, {strides}, {offset});
                """
            case "array.dim":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->getDimension({self.generate_value(op.args[1])});"
            case "array.from_nested_list":
                num_dimensions = len(op.result.type.shape)
                dims = f"dims{self.generate_unique_id()}"
                res = f"std::array<int64_t,{num_dimensions}> {dims} = {{ {",".join(["-1" for i in range(num_dimensions)])} }};"
                res += f"builtin::dimensions_from_nested_list({self.generate_value(op.args[0])},0, {dims});"
                res += f"{self.generate_result(op.result)} = builtin::make_ref<builtin::ndarray<{self.generate_type(op.result.type.element_type)},{num_dimensions}>>({dims});\n"
                res += iter_rec(op.result, len(op.result.type.shape), 0, [], lambda
                    indices: f"{self.generate_value(op.result)}->byIndices({{ {",".join(indices)} }}) = {self.generate_value(op.args[1])}({self.generate_value(op.args[0])}->operator[]({")->operator[](".join(indices)}));")
                return res

            case "column.from_list":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                for (const auto& {iter_var}: *{self.generate_value(op.args[0])}){{
                    {builder_var}.append({iter_var});
                }}
                {self.generate_result(op.result)} = {builder_var}.build();
                """
            case "column.to_python":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->to_python();"
            case "table.from_dict":
                list_var = f"cols{self.generate_unique_id()}"
                field_names = [field for field, _ in op.args[0].type.members]
                return f"""
    std::vector<std::pair<std::string,builtin::ref_ptr<builtin::tabular::Column>>> {list_var};
    {"\n".join([f"{list_var}.push_back({{ \"{field}\",std::get<{offset}>({self.generate_value(op.args[0])}) }});" for offset, field in enumerate(field_names)])}
    {self.generate_result(op.result)} = builtin::tabular::Table::from_columns({list_var});
                """
            case "table.to_python":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->to_python();"
            case "column.apply_scalar":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                {self.generate_value(op.args[0])}->iterate<{get_column_accessor(op.args[0].type.element_type)}>([&](auto iter_val){{
                    {builder_var}.append({self.generate_value(op.args[1])}(iter_val));
                }});
                {self.generate_result(op.result)} = {builder_var}.build();
                """
            case "column.binary_op":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                {self.generate_value(op.args[0])}->iterateZipped<{get_column_accessor(op.args[0].type.element_type)},{get_column_accessor(op.args[1].type.element_type)}>({self.generate_value(op.args[1])},[&](auto left_val, auto right_val){{
                    {builder_var}.append({self.generate_value(op.args[2])}(left_val, right_val));
                }});
                {self.generate_result(op.result)} = {builder_var}.build();
                """
            case "column.filter":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                {self.generate_value(op.args[0])}->iterateZipped<{get_column_accessor(op.args[0].type.element_type)},{get_column_accessor(op.args[1].type.element_type)}>({self.generate_value(op.args[1])},[&](auto left_val, auto right_val){{
                    if (right_val){{
                        {builder_var}.append(left_val);
                    }}
                }});
                {self.generate_result(op.result)} = {builder_var}.build();
                """
            case "column.aggregate":
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[1])};
    {self.generate_value(op.args[0])}->iterate<{get_column_accessor(op.args[0].type.element_type)}>([&](auto iter_val){{
        {self.generate_value(op.result)}={self.generate_value(op.args[2])}({self.generate_value(op.result)},iter_val);
    }});
                 """
            case "column.unique":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->unique();"
            case "column.isin_column":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->isIn({self.generate_value(op.args[1])});"
            case "column.sequential":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                for (int64_t {iter_var}=0;{iter_var}<{self.generate_value(op.args[0])};{iter_var}++){{
                    {builder_var}.append({iter_var});
                }}
                {self.generate_result(op.result)} = {builder_var}.build();
                """
            case "table.sort":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->sort({self.generate_value(op.args[1])},{self.generate_value(op.args[2])});"
            case "table.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "table.slice":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->slice({self.generate_value(op.args[1])},{self.generate_value(op.args[2])});"
            case "table.get_column":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->getColumn(\"{self.escape_for_cpp(op.attributes["column"])}\");"
            case "table.select":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->selectColumns({{ {",".join([f"\"{self.escape_for_cpp(name)}\"" for name in op.attributes["columns"]])} }});"
            case "table.set_column":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->setColumn(\"{self.escape_for_cpp(op.attributes["column"])}\",{self.generate_value(op.args[1])});"
            case "table.add_index_column":
                builder_type = get_column_builder(ir.i64)
                builder_var = f"col_builder{self.generate_unique_id()}"
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                for (int64_t {iter_var}=0;{iter_var}<{self.generate_value(op.args[0])}->size();{iter_var}++){{
                    {builder_var}.append({iter_var});
                }}
                
                {self.generate_result(op.result)} = {self.generate_value(op.args[0])}->setColumn(\"{self.escape_for_cpp(op.attributes["name"])}\",{builder_var}.build());"""
            case "table.apply_row_wise_scalar":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                {self.generate_value(op.args[0])}->iterateBatches([&](auto batch){{
                {"\n".join([f"auto col_accessor{offset} = {get_column_accessor(m[1])}(batch->column({offset}));" for offset, m in enumerate(op.args[0].type.members)])}
                for (int64_t i = 0; i < batch->num_rows(); i++){{
                    {builder_var}.append({call(op.args[1], f"std::make_tuple({", ".join([f"col_accessor{offset}.access(i)" for offset, _ in enumerate(op.args[0].type.members)])})")});
                    }}
                }});
                {self.generate_result(op.result)} = {builder_var}.build();
                """
            case "table.compute":
                required_cols=op.attributes["input"]
                computed_cols=op.attributes["output"]
                builder_vars = {col: f"col_builder{self.generate_unique_id()}" for col in computed_cols}
                column_vars = {col: f"built_column_{self.generate_unique_id()}" for col in computed_cols}
                accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in required_cols}
                res_col_types = {col: type for col, type in op.result.type.members}
                arg_col_types = {col: type for col, type in op.args[0].type.members}
                arg_col_offsets = {col: offset for offset, (col, _) in enumerate(op.args[0].type.members)}
                res_col_offsets = {col: offset for offset, (col, _) in enumerate(op.result.type.members)}
                sorted_computed_cols = sorted(computed_cols, key=lambda col: res_col_offsets[col])
                builder_inits = [f"{get_column_builder(res_col_types[col])} {builder_vars[col]};" for col in
                                 computed_cols]
                return f"""
                {"\n".join(builder_inits)}
                {self.generate_value(op.args[0])}->iterateBatches([&](auto batch){{
                {"\n".join([f"auto {accessor_vars[col]} = {get_column_accessor(arg_col_types[col])}(batch->column({arg_col_offsets[col]}));" for col in required_cols])}
                for (int64_t i = 0; i < batch->num_rows(); i++){{
                    auto tmp={call(op.args[1], ", ".join([f"{accessor_vars[col]}.access(i)" for col in required_cols]))};
                    {"\n".join([f"{builder_vars[col]}.append({f"std::get<{computed_cols.index(col)}>(tmp)" if len(computed_cols) > 1 else "tmp"});" for col in computed_cols])}
                    }}
                }});
                {"\n".join([f"auto {column_vars[col]} = {builder_vars[col]}.build();" for col in computed_cols])}
                {self.generate_result(op.result)} = {self.generate_value(op.args[0])}{"".join([f"->setColumn(\"{col}\",{column_vars[col]})" for col in sorted_computed_cols])};
                """
            case "table.opt_boundary":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])};"
            case "table.filter_by_func":
                required_cols = op.attributes["columns"]
                table_cols = [col for col, _ in op.result.type.members]
                builder_vars = {col: f"col_builder{self.generate_unique_id()}" for col in table_cols}
                column_vars = {col: f"built_column_{self.generate_unique_id()}" for col in table_cols}
                accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in table_cols}
                res_col_types = {col: type for col, type in op.result.type.members}
                arg_col_types = {col: type for col, type in op.args[0].type.members}
                arg_col_offsets = {col: offset for offset, (col, _) in enumerate(op.args[0].type.members)}
                res_col_offsets = {col: offset for offset, (col, _) in enumerate(op.result.type.members)}
                sorted_computed_cols = sorted(table_cols, key=lambda col: res_col_offsets[col])
                builder_inits = [f"{get_column_builder(res_col_types[col])} {builder_vars[col]};" for col in table_cols]
                return f"""
                {"\n".join(builder_inits)}
                {self.generate_value(op.args[0])}->iterateBatches([&](auto batch){{
                {"\n".join([f"auto {accessor_vars[col]} = {get_column_accessor(arg_col_types[col])}(batch->column({arg_col_offsets[col]}));" for col in table_cols])}
                for (int64_t i = 0; i < batch->num_rows(); i++){{
                    auto tmp={call(op.args[1], ", ".join([f"{accessor_vars[col]}.access(i)" for col in required_cols]))};
                    if(tmp){{
                        {"\n".join([f"{builder_vars[col]}.append({accessor_vars[col]}.access(i));" for col in table_cols])}
                    }}
                    }}
                }});
                {"\n".join([f"auto {column_vars[col]} = {builder_vars[col]}.build();" for col in table_cols])}
                {self.generate_result(op.result)} =builtin::tabular::Table::from_columns({{ {",".join([f"{{\"{col}\",{column_vars[col]} }}" for col in sorted_computed_cols])} }});
                """
            case "table.join_inner":
                left = op.args[0]
                right = op.args[1]
                left_on=op.attributes["left_on"]
                right_on=op.attributes["right_on"]
                left_keep=op.attributes["left_keep"]
                right_keep=op.attributes["right_keep"]
                left_cols=[col for col,_ in left.type.members]
                right_cols=[col for col,_ in right.type.members]
                left_col_offsets={col: offset for offset,(col, t) in enumerate(left.type.members)}
                right_col_offsets={col: offset for offset,(col,t) in enumerate(right.type.members)}
                left_col_types = {col: type for col, type in left.type.members}
                right_col_types = {col: type for col, type in right.type.members}
                left_key_types = [left_col_types[col] for col in left_on]
                right_key_types = [right_col_types[col] for col in right_on]
                left_val_types = [left_col_types[col] for col in left_keep]
                right_val_types = [right_col_types[col] for col in right_keep]
                left_accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in left_on+left_keep}
                right_accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in right_on+right_keep}
                res_table_cols = [col for col, _ in op.result.type.members]
                res_col_types={col: type for col, type in op.result.type.members}
                column_vars = {col: f"built_column_{self.generate_unique_id()}" for col in res_table_cols}

                builder_vars = {col: f"col_builder{self.generate_unique_id()}" for col in res_table_cols}
                builder_inits = [f"{get_column_builder(res_col_types[col])} {builder_vars[col]};" for col in res_table_cols]
                sorted_res_cols = [col for col,_ in op.result.type.members]
                map_var=f"right_map{self.generate_unique_id()}"

                def _load_val(col):
                    if col in left_on or col in left_keep:
                        return f"{left_accessor_vars[col]}.access(i)"
                    else:
                        return f"std::get<{right_keep.index(col)}>(it->second)"
                return f"""
                std::unordered_multimap<std::tuple<{", ".join(map(self.generate_type, right_key_types))}>, std::tuple<{", ".join(map(self.generate_type, right_val_types))}>> {map_var};
                {self.generate_value(right)}->iterateBatches([&](auto batch){{
                    {"\n".join([f"auto {right_accessor_vars[col]} = {get_column_accessor(right_col_types[col])}(batch->column({right_col_offsets[col]}));" for col in right_cols if col in right_on+right_keep])}
                    for (int64_t i = 0; i < batch->num_rows(); i++){{
                        {map_var}.insert({{ {{ {", ".join([f"{right_accessor_vars[col]}.access(i)" for col in right_on])} }}, {{ {", ".join([f"{right_accessor_vars[col]}.access(i)" for col in right_keep])} }} }});
                    }}
                }});
                {"\n".join(builder_inits)}
                {self.generate_value(left)}->iterateBatches([&](auto batch){{
                    {"\n".join([f"auto {left_accessor_vars[col]} = {get_column_accessor(left_col_types[col])}(batch->column({left_col_offsets[col]}));" for col in left_cols if col in left_on+left_keep])}
                    for (int64_t i = 0; i < batch->num_rows(); i++){{
                        auto range = {map_var}.equal_range({{ {", ".join([f"{left_accessor_vars[col]}.access(i)" for col in left_on])} }});
                        for (auto it = range.first; it != range.second; ++it){{
                       {"\n".join([f"{builder_vars[col]}.append({_load_val(col)});" for col in res_table_cols])}
                        }}
                    }}
                }});
                {"\n".join([f"auto {column_vars[col]} = {builder_vars[col]}.build();" for col in res_table_cols])}
                {self.generate_result(op.result)} =builtin::tabular::Table::from_columns({{ {",".join([f"{{\"{col}\",{column_vars[col]} }}" for col in sorted_res_cols])} }});
                """
            case "table.aggregate":
                table = op.args[0]
                group_by = list(op.attributes["group_by"])
                col_types = {col: type for col, type in table.type.members}
                key_types=[col_types[col] for col in group_by]
                input_cols = list(op.attributes["input"])
                init_fn=op.args[1]
                agg_fn=op.args[2]
                finalize_fn=op.args[3]
                agg_type=init_fn.type.res_type
                output_cols = op.attributes["output"]
                table_col_offsets = {col: offset for offset, (col, t) in enumerate(table.type.members)}
                accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in group_by+input_cols}

                res_col_offsets = {col: offset for offset, (col, t) in enumerate(op.result.type.members)}
                res_table_cols = [col for col, _ in op.result.type.members]
                res_col_types={col: type for col, type in op.result.type.members}
                column_vars = {col: f"built_column_{self.generate_unique_id()}" for col in res_table_cols}

                builder_vars = {col: f"col_builder{self.generate_unique_id()}" for col in res_table_cols}
                builder_inits = [f"{get_column_builder(res_col_types[col])} {builder_vars[col]};" for col in res_table_cols]
                sorted_res_cols = [col for col,_ in op.result.type.members]
                map_var=f"agg_map{self.generate_unique_id()}"

                return f"""
                std::unordered_map<std::tuple<{", ".join(map(self.generate_type, key_types))}>, {self.generate_type(agg_type)}> {map_var};
                {self.generate_value(table)}->iterateBatches([&](auto batch){{
                    {"\n".join([f"auto {accessor_vars[col]} = {get_column_accessor(col_types[col])}(batch->column({table_col_offsets[col]}));" for col in col_types if col in group_by+input_cols])}
                    for (int64_t i = 0; i < batch->num_rows(); i++){{
                        auto key=std::make_tuple({", ".join([f"{accessor_vars[col]}.access(i)" for col in group_by])});
                        if(!{map_var}.contains(key)){{
                            {map_var}.insert({{ key, {call(init_fn,"")} }});
                        }}
                        {map_var}[key]={call(agg_fn, f"{map_var}[key], std::make_tuple({", ".join([f"{accessor_vars[col]}.access(i)" for col in input_cols]) })")};
                    }}
                }});
                {"\n".join(builder_inits)}
                for (const auto& [key, val]: {map_var}){{
                    {"\n".join([f"{builder_vars[col]}.append(std::get<{i}>(key));" for i,col in enumerate(group_by)])}
                    auto final_val={call(finalize_fn,"val")};
                    {"\n".join([f"{builder_vars[col]}.append(std::get<{i}>(final_val));" for i, col in enumerate(output_cols)])}
                }}
                {"\n".join([f"auto {column_vars[col]} = {builder_vars[col]}.build();" for col in res_table_cols])}
                {self.generate_result(op.result)} =builtin::tabular::Table::from_columns({{ {",".join([f"{{\"{col}\",{column_vars[col]} }}" for col in sorted_res_cols])} }});

                """
            case "table.join_left":
                left = op.args[0]
                right = op.args[1]
                left_on=op.attributes["left_on"]
                right_on=op.attributes["right_on"]
                left_keep=op.attributes["left_keep"]
                right_keep=op.attributes["right_keep"]
                left_cols=[col for col,_ in left.type.members]
                right_cols=[col for col,_ in right.type.members]
                left_col_offsets={col: offset for offset,(col, t) in enumerate(left.type.members)}
                right_col_offsets={col: offset for offset,(col,t) in enumerate(right.type.members)}
                left_col_types = {col: type for col, type in left.type.members}
                right_col_types = {col: type for col, type in right.type.members}
                left_key_types = [left_col_types[col] for col in left_on]
                right_key_types = [right_col_types[col] for col in right_on]
                left_val_types = [left_col_types[col] for col in left_keep]
                right_val_types = [right_col_types[col] for col in right_keep]
                left_accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in left_on+left_keep}
                right_accessor_vars = {col: f"col_accessor{self.generate_unique_id()}" for col in right_on+right_keep}
                res_table_cols = [col for col, _ in op.result.type.members]
                res_col_types={col: type for col, type in op.result.type.members}
                column_vars = {col: f"built_column_{self.generate_unique_id()}" for col in res_table_cols}

                builder_vars = {col: f"col_builder{self.generate_unique_id()}" for col in res_table_cols}
                builder_inits = [f"{get_column_builder(res_col_types[col])} {builder_vars[col]};" for col in res_table_cols]
                sorted_res_cols = [col for col,_ in op.result.type.members]
                map_var = f"right_map{self.generate_unique_id()}"

                def _load_val(col):
                    if col in left_on or col in left_keep:
                        return f"{left_accessor_vars[col]}.access(i)"
                    else:
                        return f"std::get<{right_keep.index(col)}>(it->second)"
                return f"""
                std::unordered_multimap<std::tuple<{", ".join(map(self.generate_type, right_key_types))}>, std::tuple<{", ".join(map(self.generate_type, right_val_types))}>> {map_var};
                {self.generate_value(right)}->iterateBatches([&](auto batch){{
                    {"\n".join([f"auto {right_accessor_vars[col]} = {get_column_accessor(right_col_types[col])}(batch->column({right_col_offsets[col]}));" for col in right_cols if col in right_on+right_keep])}
                    for (int64_t i = 0; i < batch->num_rows(); i++){{
                        {map_var}.insert({{ {{ {", ".join([f"{right_accessor_vars[col]}.access(i)" for col in right_on])} }}, {{ {", ".join([f"{right_accessor_vars[col]}.access(i)" for col in right_keep])} }} }});
                    }}
                }});
                {"\n".join(builder_inits)}
                {self.generate_value(left)}->iterateBatches([&](auto batch){{
                    {"\n".join([f"auto {left_accessor_vars[col]} = {get_column_accessor(left_col_types[col])}(batch->column({left_col_offsets[col]}));" for col in left_cols if col in left_on+left_keep])}
                    for (int64_t i = 0; i < batch->num_rows(); i++){{
                        bool foundMatch=false;
                        auto range = {map_var}.equal_range({{ {", ".join([f"{left_accessor_vars[col]}.access(i)" for col in left_on])} }});
                        for (auto it = range.first; it != range.second; ++it){{
                       {"\n".join([f"{builder_vars[col]}.append({_load_val(col)});" for col in res_table_cols])}
                            foundMatch=true;
                        }}
                        if(!foundMatch){{
                        {"\n".join([f"{builder_vars[col]}.append({left_accessor_vars[col]}.access(i));" if col in left_keep else f"{builder_vars[col]}.append(NAN);" for col in res_table_cols])}
                        }}
                    }}
                }});
                {"\n".join([f"auto {column_vars[col]} = {builder_vars[col]}.build();" for col in res_table_cols])}
                {self.generate_result(op.result)} =builtin::tabular::Table::from_columns({{ {",".join([f"{{\"{col}\",{column_vars[col]} }}" for col in sorted_res_cols])} }});
                """

            case "table.filter":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->filterByColumn({self.generate_value(op.args[1])});"
            case "column.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "column.value_by_index":
                self.enable_arrow = True
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->byIndex<{get_column_accessor(op.args[0].type.element_type)}>({self.generate_value(op.args[1])});"
            case "column.from_array":
                builder_type = get_column_builder(op.result.type.element_type)
                builder_var = f"col_builder{self.generate_unique_id()}"
                i_var = f"i{self.generate_unique_id()}"
                return f"""
                {builder_type} {builder_var};
                for (int64_t {i_var} = 0; {i_var} < {self.generate_value(op.args[0])}->size(); {i_var}++){{
                    {builder_var}.append({self.generate_value(op.args[0])}->byOffset( {i_var} ));
                }}
                {self.generate_result(op.result)} = {builder_var}.build();
                
                """
            case "benchmark.load_arrow":
                self.enable_arrow = True
                return f"{self.generate_result(op.result)} = builtin::tabular::load({self.generate_value(op.args[0])});"
            case "benchmark.read_file_to_lines":
                return f"{self.generate_result(op.result)} = builtin::read_file_to_lines({self.generate_value(op.args[0])});"

            case "date.parse":
                return f"{self.generate_result(op.result)} = builtin::date::parseDateToNanoseconds({self.generate_value(op.args[0])});"
            case "date.get_hour":
                return f"{self.generate_result(op.result)} = builtin::date::extractHour({self.generate_value(op.args[0])});"
            case "date.get_year":
                return f"{self.generate_result(op.result)} = builtin::date::extractYear({self.generate_value(op.args[0])});"
            case "scalar.float.isnan":
                return f"{self.generate_result(op.result)} = std::isnan({self.generate_value(op.args[0])});"
            case _:
                raise NotImplementedError(f"builtin {op.name} not implemented")

    def generate_op(self, op):
        import hipy.cppbackend.cppir as cppir
        match op:
            case ir.Undef(result=r):
                return f"{self.generate_result(op.result)} = {{}};"
            case ir.Free(v=v):
                match v.type:
                    case ir.ArrayType() | ir.ListType() | ir.SetType() | ir.DictType() | ir.ColumnType() | ir.TableType():
                        # All of these are builtin::ref_ptr<...>-backed
                        # (see generate_type above), so .reset() drops
                        # this value's own reference immediately rather
                        # than waiting for the enclosing function to
                        # return -- the whole point of eager_free.
                        return f"{self.generate_value(v)}.reset();"
                    case _:
                        return "// free not implemented for this type"
            case ir.Constant(result=r) if getattr(r.type, "phf", None) is not None:
                # hipy/opt/structure_specialization.py proved this literal read-only and built
                # its perfect hash table: point at the table's process-lifetime constant
                name = self.generate_phf_constant(r.type.phf)
                self.global_constants += f"{self.generate_result(r)} = &{name};\n"
                return ""
            case ir.Constant(result=r, v=v) if isinstance(v, (set, frozenset)):
                # A constant-foldable set/frozenset (hipy/context.py's
                # get_by_name fast path for a module-level `set([...])`
                # global, e.g. UDFBench's 3881-entry `_stopwords`) --
                # hoisted to a single process-lifetime C++ global, built
                # once at static-init time, exactly like the StringType
                # case below already does for string literals. Without
                # this, every reference to such a name re-traced the
                # entire "build it" sequence -- catastrophic when that
                # reference sat inside a per-element loop body, rebuilding
                # the whole set from scratch on every iteration.
                #
                # A ref_ptr global is immortal (see below): it is
                # read-only after construction, and copying it must not
                # write its refcount.
                #
                # std::unordered_set's constructor overload set includes
                # one taking std::initializer_list<value_type>, but that
                # overload can't be reached by simply writing
                # make_ref<unordered_set<T>>({e1, e2, ...}): template
                # argument deduction cannot infer a forwarding-reference
                # parameter pack from a bare, untyped braced-init-list.
                # Spelling it as an explicitly-typed
                # std::initializer_list<T>{...} makes the argument's type
                # concrete, so deduction (and then perfect-forwarding into
                # unordered_set's initializer_list constructor) succeeds.
                if self._dedup_constant_global(r, "set", frozenset(v)):
                    return ""
                elem_t = self.generate_type(r.type.element_type)
                set_t = self.generate_set_cpp_type(r.type.element_type)
                # (sorted: a Python set's iteration order varies between compilations, and the
                # generated code would with it)
                elems = ", ".join(self.generate_constant(e) for e in sorted(v, key=lambda e: (type(e).__name__, repr(e))))
                init_list = f"std::initializer_list<{elem_t}>{{{elems}}}"
                if not r.type.boxed:
                    # Proven by escape_analysis._is_container_producer's
                    # Constant case (hipy/opt/escape_analysis.py) to never
                    # be aliased through a second reference -- e.g. read
                    # only via set.contains. This global's storage has
                    # process lifetime either way, so the ref_ptr below's
                    # shared-ownership/refcounting exists only to support
                    # an aliasing possibility that provably never happens
                    # here; a plain non-owning stack_ptr into a directly
                    # value-initialized storage global skips it entirely.
                    # Same declaration shape as set.create's own
                    # boxed=False branch above, just filled at
                    # static-init time instead of via set.insert calls.
                    storage_var = f"{self.generate_value(r)}_storage"
                    code = (f"{set_t} {storage_var} = {init_list};\n"
                            f"{self.generate_result(r)}(&{storage_var});")
                    self.global_constants += code + "\n"
                    return ""
                # (immortal: a copy of a ref_ptr changes its non-atomic refcount, and HiPy's code
                # does copy these globals -- converttoeuro's packs its dict into a tuple -- so a
                # counted global copied by DuckDB's worker threads at once is a data race (it
                # crashed converttoeuro under multi-threaded scans). An immortal one is never
                # written, so one global is safe, with no thread_local lookup per access.)
                code = f"{self.generate_result(r)} = builtin::make_immortal_ref<{set_t}>({init_list});"
                self.global_constants += code + "\n"
                return ""
            case ir.Constant(result=r, v=v) if isinstance(v, dict):
                # A constant-foldable dict literal (hipy/lib/builtins.py's
                # _concrete_dict.__abstract__ fast path, e.g. a
                # function-local `{"EUR": 1.0, "USD": 1.09, ...}` literal
                # like UDFBench's converttoeuro) -- hoisted to a single
                # process-lifetime C++ global, built once at static-init
                # time, exactly like the set/frozenset case just above.
                # Without this, the dict was rebuilt (one dict.create plus
                # one insert per entry) every time it was forced to a real
                # value -- for a dict literal written inside a function
                # body, that's every single call.
                #
                # std::unordered_map's constructor overload set includes
                # one taking std::initializer_list<value_type> (value_type
                # here being std::pair<const K, V>), reached the same way
                # as the set case above: an explicitly-typed
                # std::initializer_list<...>{...} so template argument
                # deduction has a concrete type to deduce Args from.
                # (keyed by the items in order: two dicts with the same items in another order
                # iterate differently)
                if self._dedup_constant_global(r, "dict", tuple(v.items())):
                    return ""
                key_t = self.generate_type(r.type.key_type)
                val_t = self.generate_type(r.type.val_type)
                dict_t = self.generate_dict_cpp_type(r.type.key_type, r.type.val_type)
                pair_t = f"std::pair<const {key_t}, {val_t}>"
                entries = ", ".join(
                    f"{{{self.generate_constant(k)}, {self.generate_constant(val)}}}" for k, val in v.items())
                init_list = f"std::initializer_list<{pair_t}>{{{entries}}}"
                if not r.type.boxed:
                    # Same reasoning as the set/frozenset case above.
                    storage_var = f"{self.generate_value(r)}_storage"
                    code = (f"{dict_t} {storage_var} = {init_list};\n"
                            f"{self.generate_result(r)}(&{storage_var});")
                    self.global_constants += code + "\n"
                    return ""
                # (immortal: see the set case above)
                code = f"{self.generate_result(r)} = builtin::make_immortal_ref<{dict_t}>({init_list});"
                self.global_constants += code + "\n"
                return ""
            case ir.Constant(result=r, v=v):
                if isinstance(r.type, ir.StringType):
                    if self._dedup_constant_global(r, "str", v):
                        return ""
                    code = f"{self.generate_result(r)} = {self.generate_constant(v)};"
                    self.global_constants += code + "\n"
                    return ""
                else:
                    return f"{self.generate_result(r)} = {self.generate_constant(v)};"
            case ir.Return(values=[value]):
                if (isinstance(value.producer, ir.RecordGet) and self._expensive_to_copy(value.type)
                        and (value.producer.record is self._current_safe_record
                             or value.producer.record in self._owned_records)):
                    # (a reference into a record this call owns: returning it would copy)
                    return f"return std::move({self.generate_value(value)});"
                return f"return {self.generate_value(value)};"
            case ir.CallBuiltin():
                return self.generate_builtin(op)
            case ir.MakeRecord(values=values, result=r):
                if getattr(r.type, "by_ref", False):
                    vals = [self.generate_value(values[field]) for field, _ in r.type.members]
                    return f"{self.generate_result(r)} = std::forward_as_tuple({', '.join(vals)});"
                vals = [self.maybe_move(op, values[field]) for field, _ in r.type.members]
                return f"{self.generate_result(r)} = std::make_tuple({', '.join(vals)});"
            case ir.RecordGet(record=record, member=field, result=r):
                # Binds a reference to the field inside `record` instead of
                # copying it out, for exactly the types where that copy is
                # worth avoiding (see _expensive_to_copy) -- safe because
                # (a) `record` (now itself taken by const reference at any
                # function boundary, per generate_param_type) outlives this
                # op's own scope, and (b) records are never mutated in
                # place once built (MakeRecord always constructs a fresh
                # tuple; nothing ever assigns through std::get<i>(...)), so
                # there's no risk of the reference observing a later
                # mutation that wouldn't already be visible in Python's own
                # (copy-free, immutable-tuple) semantics. C++ doesn't
                # distinguish a `const T&` from a `T` at any later use site
                # (arithmetic, comparisons, passing to another `const&`
                # parameter all just work) -- the only thing this forecloses
                # is later `std::move`-ing out of this specific value, which
                # would just silently fall back to a copy, not break.
                #
                # Exception: `record is self._current_safe_record` means
                # `record` is this function's own loop-carried accumulator
                # parameter (fn.args[1], only ever set when the function
                # qualified via loop_accumulator_by_value -- see that
                # property's docstring). In that one case the value read out
                # is provably dead on every call (the accumulator is always
                # immediately overwritten by the loop-body call's return
                # value), so callers rely on actually moving out of it, not
                # copying -- see _loop_accumulator_call_arg and the
                # RecordGet-exclusion carve-out in _scan_last_use_block. A
                # `const&` binding would still compile and run correctly
                # either way (nothing here ever writes through the
                # reference), it would just silently defeat that move by
                # falling back to a copy -- so bind mutable specifically for
                # this case instead.
                field_names = [m[0] for m in record.type.members]
                pos = field_names.index(field)
                get_expr = f"std::get<{pos}>({self.generate_value(record)})"
                if record is self._current_safe_record or record in self._owned_records:
                    return f"{self.generate_type(r.type)}& {self.generate_value(r)} = {get_expr};"
                elif self._expensive_to_copy(r.type):
                    return f"const {self.generate_type(r.type)}& {self.generate_value(r)} = {get_expr};"
                else:
                    return f"{self.generate_result(r)} = {get_expr};"
            case ir.PyImport(name=name, result=r):
                self.global_py_constants[self.generate_value(r)] = f"py::module::import(\"{(name)}\")";
                return ""
            case ir.PyGetAttr(on=on, name=attr, result=r):
                if self.generate_value(on) in self.global_py_constants:
                    self.global_py_constants[self.generate_value(r)] = f"{self.generate_value(on)}.attr(\"{attr}\")"
                    return ""
                name_var = f"py_attr_str{self.generate_unique_id()}"
                self.global_py_constants[name_var] = f"py::str(\"{self.escape_for_cpp(attr)}\")";
                return f"{self.generate_result(r)} = py::reinterpret_steal<py::object>(PyObject_GetAttr({self.generate_value(on)}.ptr(), {name_var}.ptr()));"
                #return f"{self.generate_result(r)} = {self.generate_value(on)}.attr(\"{attr}\");"
            case ir.PySetAttr(on=on, name=attr, value=value):
                self.enable_python = True
                return f"{self.generate_value(on)}.attr(\"{attr}\") = {self.generate_value(value)};"
            case ir.PythonCall(callable=fn, args=args, kw_args=kw_args, result=r):
                #if len(kw_args) ==0 and len(args) != 0:
                #    return f"{self.generate_result(r)} = py::reinterpret_steal <py::object> (PyObject_CallFunctionObjArgs({self.generate_value(fn)}.ptr(), {",".join([f"{self.generate_value(v)}.ptr()" for v in args])},NULL));"
                kw_args_def = ""
                kw_args_use = ""
                kw_args_id = self.generate_unique_id()
                if len(kw_args) > 0:
                    kw_args_def = f"""
    py::kwargs kwargs{kw_args_id};
    {"\n".join([f'kwargs{kw_args_id}["{k}"] = {self.generate_value(v)};' for k, v in kw_args])}
                    """
                    kw_args_use = f"{"," if args else ""} **kwargs{kw_args_id}"
                return f"{kw_args_def}{self.generate_result(r)} = {self.generate_value(fn)}({', '.join(map(self.generate_value, args))}{kw_args_use});"
            case ir.FunctionRef(func=func, name=name, closure=closure, result=r):
                if closure is None:
                    if func in self.loop_accumulator_by_value:
                        # generate_result(r) would declare this pointer
                        # variable from r.type (ir.FunctionRefType), whose
                        # own arg_types were captured from `func` at the
                        # point this FunctionRef op was built and are
                        # rendered uniformly via generate_param_type
                        # (case ir.FunctionRefType above) -- i.e. always
                        # `const T&` for an expensive-to-copy type,
                        # regardless of _generate_fn_param_type's by-value
                        # exception for this function's own accumulator
                        # parameter. `func`'s actual definition (see
                        # generate_function/generate_function_decl, which
                        # both call _generate_fn_param_type) takes that
                        # parameter by value, so `&{name}` is the address
                        # of a function whose real C++ type disagrees with
                        # that generic declaration -- not just a style
                        # mismatch but a distinct function type, which
                        # `-fpermissive` still refuses as an invalid
                        # pointer conversion. Build the pointer type from
                        # the same per-argument helper the function's own
                        # definition/declaration use instead, so the two
                        # always agree.
                        arg_ts = ', '.join(self._generate_fn_param_type(func, i) for i in range(len(func.args)))
                        ptr_t = f"std::add_pointer<{self.generate_type(func.res_type)}({arg_ts})>::type"
                        return f"{ptr_t} {self.generate_value(r)} = &{name};"
                    return f"{self.generate_result(r)} = &{name};"
                else:
                    if getattr(op, "_called_directly_only", False):
                        # try_except calls the function by name with its closure (generate_builtin's
                        # call()): a builtin::bound_fn here would only copy the closure, unused
                        return ""
                    return f"{self.generate_result(r)} = builtin::bound_fn(&{name}, {self.generate_value(closure)});"

            case ir.IfElse(cond=cond, ifBody=ifBody, elseBody=elseBody, results=results):
                if_yield = ifBody.ops[-1]
                else_yield = elseBody.ops[-1]
                return f"""
    {"\n".join(map(lambda r: f"{self.generate_result(r)};", results))}

    if ({self.generate_value(cond)}){{
    {"\n".join(map(self.generate_op, ifBody.ops[:-1]))}
    {"\n".join(map(lambda r: f"{self.generate_value(r[0])} = {self.maybe_move(if_yield, r[1])};", zip(results, if_yield.values)))}
    }} else {{
    {"\n".join(map(self.generate_op, elseBody.ops[:-1]))}
    {"\n".join(map(lambda r: f"{self.generate_value(r[0])} = {self.maybe_move(else_yield, r[1])};", zip(results, else_yield.values)))}
    }}
    """
            case ir.Call(name=func, args=args, result=r):
                return f"{self.generate_result(r)} = {func}({', '.join(map(self.generate_value, args))});"

            case cppir.CppOp():
                return op.produce(self)

            case ir.CallIndirect(fnref=fnref, args=args, result=r):
                return f"{self.generate_result(r)} = ({self.generate_value(fnref)})({', '.join(map(self.generate_value, args))});"
            case _:
                raise NotImplementedError(f"Op {op} not implemented")

    def maybe_move(self, op, v):
        """Returns generate_value(v), wrapped in std::move(...) iff `op` is
        one of v's recorded last-use ops in the current function
        (self.last_use[v], a *set* -- computed fresh per function by
        generate_function below; see _compute_last_use's docstring for
        why it's a set rather than one op) and v's type is one
        _expensive_to_copy says is actually worth moving.

        Only call this from an op's own codegen case, passing that same
        op -- never speculatively. It's only safe to call from a
        whitelisted, audited set of op kinds whose generated C++ text
        references each of their used values exactly once, unconditionally
        (MakeRecord, "list.append", "set.insert", "dict.set",
        "scalar.string.concatenate" today, plus ir.IfElse's own per-branch
        merge assignment -- called with that branch's terminating
        ir.Yield as `op`, per _scan_last_use_block's matching per-branch
        recording): a
        value's IR-level "last use" is a single op instance *along a given
        execution path*, but that op's *generated text* isn't always
        single-shot -- "list.iter" and
        "scalar.string.iter" (see generate_builtin) each reference their
        closure/accumulator arguments exactly once in the Python template
        string, but that template is a for-loop body, so the real,
        run-time last read of that argument is on the *final* iteration,
        not textually visible to any per-op analysis. Wrapping such an
        argument in std::move here would move it out from under every
        iteration but the last -- silently reading a moved-from value on
        every earlier one. Because self.last_use only ever maps a value to
        the set of op objects that are its recorded last-use candidates
        (each independently proven correct on its own branch/path),
        calling this from any op not in that set is already a no-op (the
        membership check fails and it falls back to a plain copy) -- the
        discipline that matters is not calling it at all from a
        non-whitelisted op's case, so a future whitelist addition needs
        the same "does this op's own codegen text use each argument
        exactly once, unconditionally" audit before being added here."""
        if op in self.last_use.get(v, ()) and self._expensive_to_copy(v.type):
            return f"std::move({self.generate_value(v)})"
        return self.generate_value(v)

    def maybe_move_element(self, op, container: ir.SSAValue, element_expr: str, element_type):
        """Returns `element_expr` (a C++ expression reading one element
        out of `container`, e.g. "__hipy_lst[__hipy_idx]" or
        "__hipy_it->second"), wrapped in std::move(...) iff `op` is one
        of `container`'s recorded last-use ops in the current function
        (self.last_use[container], a *set* -- see _compute_last_use's
        docstring) -- in which case, on whichever execution path made
        that entry valid, the whole container is dead immediately after
        this read, so moving this one element out of it can never be
        observed by anything else on that path.

        This is the mirror image of maybe_move: that one moves an
        incoming value *into* a container at the container's own last
        write; this one moves a value *out of* a container at the
        container's own last read. Only call this from "list.at" and
        "dict.get"'s own codegen: both read via a single, textually
        single-shot index/lookup (never a loop template), same audit
        requirement as maybe_move's whitelist.

        Safe even for a container that's actually a function parameter
        (read repeatedly across many calls) or the read-only-input record
        field of a per-iteration loop function (read once per element,
        many iterations overall): self.last_use never has an entry for
        either kind of value (parameters and loop-carried record fields
        are excluded/never tracked -- see _compute_last_use and
        _scan_last_use_block), so `op in self.last_use.get(container, ())`
        is always False for them and this always falls back to a plain
        copy, exactly as before. It only ever fires for a container this
        function created and will never touch again along the executing
        path -- e.g. the result of a locally-computed str.split()
        indexed once per branch of an if/elif chain, each branch's own
        index read moving independently of the others."""
        if op in self.last_use.get(container, ()) and self._expensive_to_copy(element_type):
            return f"std::move({element_expr})"
        return element_expr

    def _loop_accumulator_call_arg(self, op: ir.CallBuiltin):
        """For a "list.iter"/"scalar.string.iter" op, returns the C++
        expression to pass as its callee's accumulator argument:
        std::move(op.result) when that callee is in
        self.loop_accumulator_by_value (safe unconditionally, on every
        iteration, per that property's own docstring -- this template's
        very next statement always overwrites op.result's old value
        with the call's return, whether or not the callee is in that
        set), else the same bare value as before."""
        match op.args[0].producer:
            case ir.FunctionRef(func=loop_func, closure=None) if loop_func in self.loop_accumulator_by_value:
                return f"std::move({self.generate_value(op.result)})"
            case _:
                return self.generate_value(op.result)

    def _generate_fn_param_type(self, func: ir.Function, index: int):
        """generate_param_type(func.args[index].type), except for
        exactly one case: `index == 1` (the loop-carried accumulator
        position, by the calling convention list.iter/scalar.string.iter
        establish) and `func in self.loop_accumulator_by_value` -- see
        that property's own docstring for the full soundness argument.
        There, the by-value type is used instead (plain
        generate_type, no const&), matching the std::move this same
        function's one call site (in generate_builtin's "list.iter"/
        "scalar.string.iter" cases) passes it with."""
        t = func.args[index].type
        if index == 1 and func in self.loop_accumulator_by_value:
            return self.generate_type(t)
        return self.generate_param_type(t)

    def generate_function(self, func: ir.Function):
        template = env.from_string("""
    inline {{ret_type}} {{fn_name}}({{fn_args}}){
    {{fn_ops}}
    }
    """)

        def generate_args():
            return ", ".join(f"{self._generate_fn_param_type(func, i)} val_{arg.id}"
                              for i, arg in enumerate(func.args))

        self.last_use = self._compute_last_use(func)
        self._in_try_fn = func.name in self.try_fns
        self._try_fn_ret = self.generate_type(func.res_type)
        self._current_safe_record = func.args[1] if func in self.loop_accumulator_by_value else None
        return template.render(ret_type=self.generate_type(func.res_type), fn_name=func.name, fn_args=generate_args(),
                               fn_ops=textwrap.indent(
                                   "\n".join(map(lambda op: self.generate_op(op), func.body.ops)),
                                   " " * 4))

    def generate_function_decl(self, func: ir.Function):
        template = env.from_string("""
    inline {{ret_type}} {{fn_name}}({{fn_args}});
    """)

        def generate_args():
            return ", ".join(f"{self._generate_fn_param_type(func, i)} val_{arg.id}"
                              for i, arg in enumerate(func.args))

        return template.render(ret_type=self.generate_type(func.res_type), fn_name=func.name, fn_args=generate_args())

    def _collect_try_fns(self, block: ir.Block):
        for op in block.ops:
            match op:
                case ir.CallBuiltin(name="try_except", args=args):
                    match args[0].producer:
                        case ir.FunctionRef(name=fn_name):
                            self.try_fns.add(fn_name)
            for nested in op.get_nested_blocks():
                self._collect_try_fns(nested)

    def generate_module(self, module: ir.Module):
        res = ""
        self.try_fns = set()
        for func in module.block.ops:
            self._collect_try_fns(func.body)
        for func in module.block.ops:
            res += self.generate_function_decl(func)
        for func in module.block.ops:
            res += self.generate_function(func)
        return res

    def run(self):
        python_init = ""
        for el in self.module.imports.items():
            python_init += f'mainModule.add_object("{el[0]}",py::module_::import("{el[1]}"));\n'
        for name, el in self.module.py_functions.items():
            python_init += f'py::exec("{self.escape_for_cpp(el)}");\n'   # (several statements: the fallback helper's defs and its slot)
        method_definitions = self.generate_module(self.module)
        self.enable_python |= self.enable_arrow
        self.enable_python |= self.enable_numpy
        return {"method_definitions": method_definitions,
                "fn": self.fn_name,
                "init_python": python_init,
                "py_enabled": "1" if self.enable_python else "0",
                "arrow_enabled": "1" if self.enable_arrow else "0",
                "numpy_enabled": "1" if self.enable_numpy else "0",
                "global_constants": self.global_constants,
                "global_py_decl": "\n".join([f"py::object {name};" for name in self.global_py_constants.keys()]),
                "global_py_init": "\n".join([f"{name} = {value};" for name, value in self.global_py_constants.items()]),
                "global_py_deinit": "\n".join([f"{name} = {{}};" for name, value in self.global_py_constants.items()])}

    def _module_has_typed_loads(self):
        """Whether any function of the module parses JSON with a type (a typed json.loads)."""
        for fn in self.module.block.ops:
            if isinstance(fn, ir.Function):
                for op in self._all_ops(fn.body):
                    if isinstance(op, ir.CallBuiltin) and op.name in ("json.loads_handle", "json.loads_list_str"):
                        return True
        return False

    @staticmethod
    def _all_ops(block):
        for op in block.ops:
            yield op
            for nested in op.get_nested_blocks():
                yield from CPPBackend._all_ops(nested)

    def generate_duckdb_wrapper(self, sql_name=None, extension=False, ret_logical=None, shape_fast=None,
                                shape_generic=None):
        """Emit a DuckDB vectorized-scalar-UDF wrapper around the entry function.

        Produces `static void <fn>_duckdb(DataChunk&, ExpressionState&, Vector&)`
        and `static void register_<fn>(duckdb::Connection&)`. Must be called
        after run() (so enable_python etc. are final). Pure C++ and primitive
        types only. Exceptions are deliberately not caught. A NULL in any input
        gives a NULL output; a None returned by the UDF (observed through
        builtin::hipy_take_null) becomes a NULL output row.

        `ret_logical`: the result's DuckDB LogicalType (a C++ expression) where the UDF returns
        a list or a tuple -- a LIST or a STRUCT, written by hipy_duckdb_values.h (extension
        builds only); its Python fallback's result is converted the same way.

        `shape_fast`: the UDF's shape fast paths, compiled on their own (hipy.speculative's
        shape_fast), each {"ns": its namespace, "entry": its function, "shapes": {argument
        position: shape}, "views": its string arguments are std::string_view, "pure": it cannot
        fail, return None or ask for the fallback (hipy/opt/arg_views.py)}. Then the chunk is run
        in two passes: first every row whose arguments have one of the shapes, through that fast
        path directly -- DuckDB's strings read in place, and for a pure fast path no flags, no
        try, nothing after the call -- and then the other rows: through `shape_generic` (its
        namespace, its function, its parameters' C++ types), the generic path without the guards,
        which pass 1 has already evaluated for every row; or, without one (a shape whose fast path
        did not compile, say), through the entry function as before, guards included.
        """
        func = self.module.func(self.fn_name)
        fallback = self.module.udf_fallback
        # A typed json.loads in the UDF: a row it hands to CPython has had its JSON parsed already;
        # the fallback then gets that document as Python objects (hipy_json_py.h) through
        # _FALLBACK_HELPER's slot, read by the json.loads of the UDF's `<name>__hipy_reuse` copy.
        reuse = bool(fallback) and self._module_has_typed_loads()
        if self.enable_python:
            raise NotImplementedError(
                f"{self.fn_name}: DuckDB wrapper supports pure-C++ UDFs only (Python interop is required)")
        arg_logical, arg_phys = [], []
        for a in func.args:
            if isinstance(a.type, ir.ListType) and isinstance(a.type.element_type, (ir.FloatType, ir.IntType, ir.StringType)):
                # a LIST argument, read row by row into a std::vector (hipy_duckdb_values.h)
                el, ep = get_duckdb_type(a.type.element_type)
                arg_logical.append(f"duckdb::LogicalType::LIST({el})")
                arg_phys.append(("list", ep))
                continue
            l, p = get_duckdb_type(a.type)
            arg_logical.append(l)
            arg_phys.append(p)
        nested = isinstance(func.res_type, (ir.ListType, ir.RecordType))
        if nested:
            if ret_logical is None or not extension:
                raise NotImplementedError(f"{self.fn_name}: a list/tuple result needs ret_logical (extension builds)")
            ret_phys = None
        else:
            ret_logical, ret_phys = get_duckdb_type(func.res_type)

        n = len(func.args)
        lines = []
        lines.append(f"static void {self.fn_name}_duckdb(duckdb::DataChunk &args, duckdb::ExpressionState &, "
                     f"duckdb::Vector &result) {{")
        lines.append("    const duckdb::idx_t count = args.size();")
        if fallback:
            # The embedding program runs without the GIL (this thread may be any DuckDB worker):
            # take it, and build the Python fallback, lazily at the first row of the chunk that
            # needs it. py_udf is declared after gil, so it is destroyed first.
            lines.append("    std::optional<py::gil_scoped_acquire> gil;")
            lines.append("    std::optional<py::object> py_udf;")
            if reuse:
                # (the fallback's json.loads slot, see below; None where the program has not
                # installed it -- the UDF's own json.loads then parses as before)
                lines.append("    std::optional<py::object> py_slot;")
            # Once a compiled row succeeds after rows handed to CPython, the GIL is let go (other
            # threads' fallbacks run while this one runs compiled rows), keeping this thread's
            # Python thread state; the next fallback takes it back. A run of consecutive fallback
            # rows -- every row, for a UDF HiPy cannot compile -- keeps it throughout, as DuckDB's
            # own Python UDFs do: handing it back after every row made DuckDB's threads queue for
            # it row by row. Declared after the Python objects, so destroyed -- the GIL taken
            # back -- before they are.
            lines.append("    std::optional<py::gil_scoped_release> gil_off;")
        for i in range(n):
            lines.append(f"    duckdb::UnifiedVectorFormat in{i};")
            lines.append(f"    args.data[{i}].ToUnifiedFormat(count, in{i});")
            if isinstance(arg_phys[i], tuple):
                lines.append(f"    hipy_duck::ListArg<{arg_phys[i][1]}> list{i}(args.data[{i}], count);")
                continue
            lines.append(f"    const auto *in{i}_data = duckdb::UnifiedVectorFormat::GetData<{arg_phys[i]}>(in{i});")
        lines.append("    result.SetVectorType(duckdb::VectorType::FLAT_VECTOR);")
        if nested:
            lines.append("    auto set_null = [&](duckdb::idx_t row) { hipy_duck::write_null(result, row); };")
        else:
            lines.append(f"    auto *out_data = hipy_duck::out_data<{ret_phys}>(result);")
            lines.append("    auto &out_validity = hipy_duck::out_validity(result);")
            lines.append("    auto set_null = [&](duckdb::idx_t row) { out_validity.SetInvalid(row); };")
        # the flags, found once per chunk (see builtin_commons.h's hipy_take_fallback(bool&))
        lines.append("    bool &null_flag = builtin::hipy_null_flag;")
        if fallback:
            lines.append("    bool &fallback_flag = builtin::hipy_fallback_flag;")
        def write_result(indent):
            if nested:
                return [f"{indent}hipy_duck::write(result, row, res);",
                        f"{indent}hipy_duck::recycle(res);       // (its strings' buffers, for the next row)"]
            if ret_phys == "duckdb::string_t":
                return [f"{indent}out_data[row] = hipy_duck::to_string_t(result, res.data(), res.size());"]
            return [f"{indent}out_data[row] = static_cast<{ret_phys}>(res);"]

        if shape_fast:
            # Pass 1: the rows with a predicted shape, straight into their fast path. Every other
            # row is left for pass 2. The guards come first, for the whole chunk: a shape of at most
            # 12 bytes is checked 4 rows per SIMD compare on DuckDB's strings in place
            # (builtin::shape_rows16); a longer one, row by row in the loop (shape_ranges16).
            lines.append("    // pass 1: every row whose arguments have a predicted shape, through its fast path")
            lines.append("    duckdb::idx_t slow_rows[STANDARD_VECTOR_SIZE];")
            lines.append("    bool slow_forced[STANDARD_VECTOR_SIZE];      // (the sweep's forced guard misses)")
            lines.append("    duckdb::idx_t n_slow = 0;")
            # (the generic path takes the arguments as the entry function does: a std::string, or
            # a view; only a view cannot be passed where it wants a std::string)
            if shape_generic and any("string_view" in self._generate_fn_param_type(func, i) and "string_view" not in t
                                     for i, t in enumerate(shape_generic["param_types"])):
                shape_generic = None
            # A row whose shape matched but whose fast path asked for the fallback is run again from
            # its guard (the fallback is counted there), not by the generic path.
            slow_retry = bool(shape_generic and fallback and any(not fp["pure"] for fp in shape_fast))
            if slow_retry:
                lines.append("    bool slow_retry[STANDARD_VECTOR_SIZE];       // (a fast path asked for the fallback)")
            rows_ok = {}            # (fast path, argument position) -> its per-row result array
            for k, fp in enumerate(shape_fast):
                for i, shape in sorted(fp["shapes"].items()):
                    masks = self.shape_rows_masks(shape) if arg_phys[i] == "duckdb::string_t" else None
                    if masks is None:
                        continue
                    if not rows_ok:
                        lines.append("    static_assert(sizeof(duckdb::string_t) == 16 && duckdb::string_t::INLINE_LENGTH == 12);")
                    name = f"__hipy_rows{self.generate_unique_id()}"
                    lo, span = masks
                    lines.append(f"    alignas(16) static constexpr uint8_t {name}_lo[16] = {{{', '.join(map(str, lo))}}};")
                    lines.append(f"    alignas(16) static constexpr uint8_t {name}_span[16] = {{{', '.join(map(str, span))}}};")
                    ok = f"ok{k}_{i}"
                    lines.append(f"    uint8_t {ok}[STANDARD_VECTOR_SIZE];")
                    at = f"reinterpret_cast<const char*>(in{i}_data + {{}})"
                    lines.append(f"    if (!in{i}.sel->IsSet())      // (a flat vector: its rows' strings one after another)")
                    lines.append(f"        builtin::shape_rows16<true>(count, [&](size_t r) {{ return {at.format('r')}; }}, "
                                 f"{name}_lo, {name}_span, {ok});")
                    lines.append("    else")
                    lines.append(f"        builtin::shape_rows16<false>(count, [&](size_t r) {{ return {at.format(f'in{i}.sel->get_index(r)')}; }}, "
                                 f"{name}_lo, {name}_span, {ok});")
                    rows_ok[(k, i)] = ok
            for k, fp in enumerate(shape_fast):
                if not fp["views"]:
                    for i in fp["shapes"]:
                        lines.append(f"    std::string fast{k}_arg{i};")
            lines.append("    for (duckdb::idx_t row = 0; row < count; row++) {")
            for i in range(n):
                lines.append(f"        const duckdb::idx_t idx{i} = in{i}.sel->get_index(row);")
            if n:
                cond = " || ".join(f"!in{i}.validity.RowIsValid(idx{i})" for i in range(n))
                lines.append(f"        if ({cond}) {{")
                lines.append("            set_null(row);")
                lines.append("            continue;")
                lines.append("        }")
            lines.append("        builtin::hipy_next_row_guard();")
            lines.append("        const bool forced = builtin::hipy_forced_miss();")
            if slow_retry:
                lines.append("        bool retry = false;")
            for i in range(n):
                if arg_phys[i] == "duckdb::string_t":
                    lines.append(f"        const std::string_view sv{i}(in{i}_data[idx{i}].GetData(), in{i}_data[idx{i}].GetSize());")
            lines.append("        if (!forced) {")
            for k, fp in enumerate(shape_fast):
                decls, conds = [], []
                for i, shape in sorted(fp["shapes"].items()):
                    if (k, i) in rows_ok:
                        conds.append(f"{rows_ok[(k, i)]}[row]")
                        continue
                    d, e = self.shape_guard(shape, f"sv{i}")
                    decls.append(d)
                    conds.append(e)
                for d in decls:
                    for l in d.splitlines():
                        lines.append(f"            {l}")
                fargs = []
                for i in range(n):
                    if arg_phys[i] == "duckdb::string_t":
                        if i in fp["shapes"] and not fp["views"]:
                            fargs.append(f"(fast{k}_arg{i}.assign(sv{i}), fast{k}_arg{i})")
                        elif i in fp["shapes"]:
                            fargs.append(f"sv{i}")
                        else:
                            fargs.append(f"std::string(sv{i})")
                    elif isinstance(arg_phys[i], tuple):
                        fargs.append(f"list{i}.row<{self.generate_type(func.args[i].type.element_type)}>(idx{i})")
                    else:
                        fargs.append(f"in{i}_data[idx{i}]")
                fcall = f"{fp['ns']}::{fp['entry']}({', '.join(fargs)})"
                lines.append(f"            if ({' && '.join(conds)}) {{")
                layout = fp.get("layout")
                if fp["pure"] and layout is not None and ret_phys == "duckdb::string_t" and fp["views"]:
                    # the result's layout is fixed (hipy/opt/arg_views.py's output_layout): its
                    # bytes copied straight into DuckDB's string, no std::string in between
                    total = sum(len(pc[1]) if pc[0] == "lit" else pc[3] - pc[2] for pc in layout)
                    if total <= 12:
                        lines.append("                char out_buf[12];")
                        dst = "out_buf"
                    else:
                        lines.append(f"                duckdb::string_t out_str = duckdb::StringVector::EmptyString(result, {total});")
                        lines.append("                char* out_buf = out_str.GetDataWriteable();")
                        dst = "out_buf"
                    at = 0
                    for pc in layout:
                        if pc[0] == "lit":
                            lit = "".join(f"\\{b:03o}" for b in pc[1])
                            lines.append(f'                std::memcpy({dst} + {at}, "{lit}", {len(pc[1])});')
                            at += len(pc[1])
                        else:
                            lines.append(f"                std::memcpy({dst} + {at}, sv{pc[1]}.data() + {pc[2]}, {pc[3] - pc[2]});")
                            at += pc[3] - pc[2]
                    if total <= 12:
                        lines.append(f"                out_data[row] = duckdb::string_t(out_buf, {total});")
                    else:
                        lines.append("                out_str.Finalize();")
                        lines.append("                out_data[row] = out_str;")
                    lines.append("                continue;")
                    lines.append("            }")
                    continue
                if fp["pure"]:
                    lines.append(f"                auto res = {fcall};")
                else:
                    lines.append("                null_flag = false;")
                    if fallback:
                        lines.append("                fallback_flag = false;")
                    lines.append(f"                decltype({fcall}) res{{}};")
                    lines.append("                bool to_slow = false;")
                    lines.append("                try {")
                    lines.append(f"                    res = {fcall};")
                    lines.append("                } catch (...) {")
                    lines.append("                    if (!" + ("fallback_flag" if fallback else "false") + ") throw;")
                    lines.append("                }")
                    if fallback:
                        # (pass 2 runs the row again, from its guard: the fallback is counted there)
                        lines.append("                if (fallback_flag) { fallback_flag = false; null_flag = false; to_slow = true; "
                                     + ("retry = true; " if slow_retry else "") + "}")
                    lines.append("                if (!to_slow) {")
                    lines.append("                    if (builtin::hipy_take(null_flag)) { set_null(row); continue; }")
                    lines.extend(write_result("                    "))
                    lines.append("                    continue;")
                    lines.append("                }")
                    lines.append("            }")
                    continue
                lines.extend(write_result("                "))
                lines.append("                continue;")
                lines.append("            }")
            lines.append("        }")
            lines.append("        slow_forced[n_slow] = forced;")
            if slow_retry:
                lines.append("        slow_retry[n_slow] = retry;")
            lines.append("        slow_rows[n_slow++] = row;")
            lines.append("    }")
            lines.append("    // pass 2: every other row, through the " + ("generic path (pass 1 checked its shapes)" if shape_generic
                         else "entry function (its guards again, then the generic path)"))
        loop_at = len(lines)      # (where per-call buffers are declared, see below)
        if shape_fast:
            lines.append("    for (duckdb::idx_t slow = 0; slow < n_slow; slow++) {")
            lines.append("        const duckdb::idx_t row = slow_rows[slow];")
        else:
            lines.append("    for (duckdb::idx_t row = 0; row < count; row++) {")
        for i in range(n):
            lines.append(f"        const duckdb::idx_t idx{i} = in{i}.sel->get_index(row);")
        if n:
            cond = " || ".join(f"!in{i}.validity.RowIsValid(idx{i})" for i in range(n))
            lines.append(f"        if ({cond}) {{")
            lines.append("            set_null(row);")
            lines.append("            continue;")
            lines.append("        }")
        call_args = []
        for i, a in enumerate(func.args):
            if isinstance(arg_phys[i], tuple):
                lines.append(f"        auto arg{i} = list{i}.row<{self.generate_type(a.type.element_type)}>(idx{i});")
                call_args.append(f"arg{i}")
                continue
            if arg_phys[i] == "duckdb::string_t":
                ptype = self._generate_fn_param_type(func, i)
                if "string_view" in ptype:
                    lines.append(f"        std::string_view arg{i}(in{i}_data[idx{i}].GetData(), "
                                 f"in{i}_data[idx{i}].GetSize());")
                else:
                    # one buffer per call (per chunk), declared before the row loop and reused
                    # row after row: a copy, but no allocation once it is as long as the longest
                    # input so far, and -- unlike a thread_local -- no TLS lookup per row (the
                    # UDF takes it by const&)
                    lines.insert(loop_at, f"    std::string arg{i};")
                    loop_at += 1
                    # (with simdjson's padding past the end: a json.loads of the argument parses
                    # this buffer as it is, where without it simdjson copies it into a padded one)
                    lines.append(f"        builtin::assign_padded(arg{i}, in{i}_data[idx{i}].GetData(), in{i}_data[idx{i}].GetSize());")
                call_args.append(f"arg{i}")
            else:
                call_args.append(f"in{i}_data[idx{i}]")
        lines.append("        null_flag = false;")
        if shape_fast:
            lines.append("        builtin::hipy_row_guard_as(slow_forced[slow]);")   # (pass 1 drew it)
        else:
            lines.append("        builtin::hipy_next_row_guard();")    # (forced guard misses: off unless built for them)
        call = f"{self.fn_name}({', '.join(call_args)})"
        if shape_fast and shape_generic:
            generic_call = f"{shape_generic['ns']}::{shape_generic['entry']}({', '.join(call_args)})"
            call = f"(slow_retry[slow] ? {call} : {generic_call})" if slow_retry else generic_call
        if not fallback:
            lines.append(f"        auto res = {call};")
        else:
            # A flag-protocol UDF (hipy/speculative.py's compile_typed; builtin_commons.h's
            # "fallback requested" flag): if the compiled call asked for the fallback, whatever
            # it returned -- or threw, while running on stand-in values -- is discarded, and
            # the original Python UDF answers this row instead. `_hipy_make_fallback`
            # (hipy/compiler.py) wraps it so that the result is None or of the declared type,
            # converted the way DuckDB converts a native Python UDF's result.
            ret_sql = None if nested else re.search(r"LogicalTypeId::(\w+)", ret_logical).group(1)
            # (a DATE argument reaches the Python UDF as a datetime.date, as DuckDB's own Python
            # UDFs get it)
            py_args = ", ".join(f"py::cast(*{c})" if isinstance(arg_phys[i], tuple)
                                else f"builtin::date_to_py({c})" if isinstance(func.args[i].type, ir.DateType)
                                else f"py::cast({c})"
                                for i, c in enumerate(call_args))
            lines.append("        fallback_flag = false;")
            lines.append(f"        decltype({call}) res{{}};")
            lines.append("        try {")
            lines.append(f"            res = {call};")
            lines.append("        } catch (...) {")
            lines.append("            if (!fallback_flag) throw;")
            lines.append("        }")
            if reuse:
                # (the sweep's forced misses, for a type-hinted UDF: a row made to miss goes to
                # CPython even when it never reached a type guard -- an empty string, say -- as
                # it would under HiPy, which hands every row to CPython; compiles away otherwise)
                lines.append("        if (builtin::hipy_forced_miss()) fallback_flag = true;")
            lines.append("        if (builtin::hipy_take_fallback(fallback_flag)) {")
            lines.append("            null_flag = false;")
            lines.append("            if (!gil) gil.emplace(); else gil_off.reset();")
            lines.append("            if (!py_udf) {")
            lines.append("                py::module_ main = py::module_::import(\"__main__\");")
            target = f'main.attr("{fallback}")'
            if reuse:
                # (this thread's slot, for this chunk: the GIL, once taken, is held to the chunk's end)
                lines.append(f"                const bool reuse = py::hasattr(main, \"_hipy_json_slot_of_thread\") && py::hasattr(main, \"{fallback}__hipy_reuse\");")
                lines.append("                py_slot.emplace(reuse ? py::object(main.attr(\"_hipy_json_slot_of_thread\")()) : py::object(py::none()));")
                target = f'(reuse ? main.attr("{fallback}__hipy_reuse") : main.attr("{fallback}"))'
            if nested:
                lines.append(f"                py_udf.emplace({target});")
            else:
                lines.append(f"                py_udf.emplace(main.attr(\"_hipy_make_fallback\")({target}, \"{ret_sql}\"));")
            lines.append("            }")
            if reuse:
                # the arguments as named objects: the slot names the very string object the UDF's
                # json.loads must be called with to take the prebuilt document instead of parsing
                for i, c in enumerate(call_args):
                    cast = f"py::cast(*{c})" if isinstance(arg_phys[i], tuple) else \
                        f"builtin::date_to_py({c})" if isinstance(func.args[i].type, ir.DateType) else f"py::cast({c})"
                    lines.append(f"            py::object pa{i} = {cast};")
                lines.append("            bool slot_set = false;")
                lines.append("            if (!py_slot->is_none()) {")
                lines.append("                PyObject* handed = nullptr;      // (one (str, result) tuple, or a list of them)")
                for i, a in enumerate(func.args):
                    if arg_phys[i] == "duckdb::string_t":
                        lines.append(f"                if (const auto* doc = builtin::json_row_cache_doc(std::string_view(arg{i})))")
                        lines.append("                    if (PyObject* built = builtin::json_to_py(*doc)) {")
                        lines.append(f"                        PyObject* pair = PyTuple_Pack(2, pa{i}.ptr(), built);")
                        lines.append("                        Py_DECREF(built);")
                        lines.append("                        if (handed == nullptr) handed = pair;")
                        lines.append("                        else { if (PyTuple_CheckExact(handed)) { PyObject* l = PyList_New(0); PyList_Append(l, handed); Py_DECREF(handed); handed = l; }")
                        lines.append("                               PyList_Append(handed, pair); Py_DECREF(pair); }")
                        lines.append("                    }")
                lines.append("                if (handed != nullptr) { PyList_SetItem(py_slot->ptr(), 0, handed); slot_set = true; }   // (steals)")
                lines.append("            }")
                lines.append(f"            py::object py_res = (*py_udf)({', '.join(f'pa{i}' for i in range(len(call_args)))});")
                lines.append("            if (slot_set) { Py_INCREF(Py_None); PyList_SetItem(py_slot->ptr(), 0, Py_None); }     // (not taken: not this row's)")
            else:
                lines.append(f"            py::object py_res = (*py_udf)({py_args});")
            lines.append("            if (py_res.is_none()) {")
            lines.append("                set_null(row);")
            lines.append("                continue;")
            lines.append("            }")
            if nested:
                lines.append("            hipy_duck::write_py(result, row, py_res);")
            elif ret_phys == "duckdb::string_t":
                lines.append("            std::string py_str = py_res.cast<std::string>();")
                lines.append("            out_data[row] = duckdb::StringVector::AddString(result, py_str.data(), py_str.size());")
            else:
                lines.append(f"            out_data[row] = py_res.cast<{ret_phys}>();")
            lines.append("            continue;")
            lines.append("        }")
            lines.append("        if (gil && !gil_off) gil_off.emplace();     // (a compiled row: let other threads' fallbacks run)")
        lines.append("        if (builtin::hipy_take(null_flag)) {")
        lines.append("            set_null(row);")
        lines.append("            continue;")
        lines.append("        }")
        lines.extend(write_result("        "))
        lines.append("    }")
        lines.append("}")
        lines.append("")
        if extension:
            # registered by a loadable extension (benchmarking/UDFBench/extension) under `sql_name`
            lines.append(f"static void register_{self.fn_name}(duckdb::ExtensionLoader &loader) {{")
            lines.append(f"    duckdb::ScalarFunction f(\"{sql_name or self.fn_name}\", "
                         f"duckdb::vector<duckdb::LogicalType>{{{', '.join(arg_logical)}}}, "
                         f"{ret_logical}, {self.fn_name}_duckdb);")
            lines.append("    f.SetNullHandling(duckdb::FunctionNullHandling::SPECIAL_HANDLING);   // NULLs are handled above")
            # HIPY_UDF_VOLATILE set when the extension loads: registered as volatile, as a Python UDF
            # with side_effects=True is -- DuckDB then calls it on every row, never once per
            # distinct value of a dictionary vector (ExecuteFunctionState::TryExecuteDictionaryExpression)
            lines.append("    if (std::getenv(\"HIPY_UDF_VOLATILE\")) f.SetStability(duckdb::FunctionStability::VOLATILE);")
            # HIPY_UDF_NO_DICTIONARY: registered as able to throw (true of compiled code, which can
            # raise like the Python it came from). DuckDB evaluates only non-throwing functions once
            # per dictionary entry (TryExecuteDictionaryExpression), so this too makes it run on every
            # row -- without what VOLATILE also changes in the plan (DuckDB 2.0 plans q15's join as
            # a cross product with a filter when its UDFs are volatile).
            lines.append("    if (std::getenv(\"HIPY_UDF_NO_DICTIONARY\")) f.SetErrorMode(duckdb::FunctionErrors::CAN_THROW_RUNTIME_ERROR);")
            lines.append("    loader.RegisterFunction(f);")
            lines.append("}")
        else:
            lines.append(f"static void register_{self.fn_name}(duckdb::Connection &con) {{")
            lines.append(f"    con.CreateVectorizedFunction(\"{sql_name or self.fn_name}\", "
                         f"duckdb::vector<duckdb::LogicalType>{{{', '.join(arg_logical)}}}, "
                         f"{ret_logical}, {self.fn_name}_duckdb);")
            lines.append("}")
        return "\n".join(lines) + "\n"


def generate_duckdb_bench(fn_name, module: ir.Module, release=True):
    """Full self-contained C++ source of a `<fn>_bench.cpp` for DuckDB."""
    backend = CPPBackend(fn_name, module, release)
    params = backend.run()
    params["duckdb_wrapper"] = backend.generate_duckdb_wrapper()
    if module.udf_fallback:
        params["py_enabled"] = "1"
    return env.get_template('duckdb_bench.cpp').render(**params)


def write_duckdb_bench(fn_name, module: ir.Module, out_path, release=True):
    src = generate_duckdb_bench(fn_name, module, release)
    with open(out_path, "w") as f:
        f.write(src)
    return out_path


def run(fn_name, module: ir.Module, release=False):
    params = CPPBackend(fn_name, module, release).run()
    def_str = env.get_template('standalone.cpp').render(**params)
    return write_compile_run_cpp(def_str, release=release)


def run_udf_scan(fn_name, module: ir.Module,columns: Dict[str, Any],data_file, release=True):
    res_type=module.func(fn_name).res_type

    params = CPPBackend(fn_name, module, release).run()
    params["arrow_enabled"]="1"
    params["py_enabled"]="1"
    params["numpy_enabled"]="1"
    params["column_accessors"]= "\n".join([f"auto col_{col} = {get_column_accessor(columns[col])}(batch->column({i}));" for i,col in enumerate(columns)])
    params["column_vals"]= ",".join([f"col_{col}.access(i)" for col in columns])
    def_str = env.get_template('udf_eval.cpp').render(**params,data_file=data_file,res_builder_type=get_column_builder(res_type))
    return write_compile_run_cpp(def_str, release=release)