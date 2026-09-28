import os
import pathlib
import sys
import textwrap
from typing import Any, Dict

from jinja2 import Template, FileSystemLoader, Environment
from hipy import ir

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
    run_process = subprocess.Popen(run_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   env={"PYTHONPATH": ':'.join(sys.path)})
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
        self.json_shape_helpers = {}
        self.last_use = {}

    def _compute_last_use(self, fn: ir.Function):
        """Returns {SSAValue: Operation}: for every value this function
        computes, the single Operation that is its last use, in forward
        execution order -- recursing into nested ir.IfElse branches (see
        _scan_last_use_block below), so a value produced and consumed
        entirely inside one branch (e.g. a list built and indexed only
        inside an `if`) gets a genuine, branch-local last-use entry
        instead of none at all. hipy/opt/eager_free.py's own reverse
        scan is a *different* pass (it decides where to .reset() a
        ref_ptr) and intentionally stays top-level-only for its own
        reasons; this one doesn't need to match its scope.

        Excludes a value produced by the ir.Function itself, i.e. this
        function's own parameters -- those are already taken by const
        reference, per generate_param_type, so there's nothing to gain
        by ever wrapping one in std::move.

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
        self._scan_last_use_block(fn.body.ops, last_use, set())
        return last_use

    def _scan_last_use_block(self, ops, last_use, used):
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
        Return/Yield op itself -- harmless either way, since neither
        op's own codegen ever calls maybe_move, but recording one would
        invite exactly this bug back in if that ever changed."""
        for op in reversed(ops):
            if isinstance(op, ir.IfElse):
                # The two branches are mutually exclusive at runtime, so
                # each gets its own independent copy of `used`: a value
                # used inside just one branch can get its own, purely
                # branch-local last-use entry there even if the *other*
                # branch also uses the same value (that other use will
                # never execute on this branch's path, and vice versa --
                # whichever entry ends up in the shared `last_use` dict,
                # last write wins, is always one of the two genuinely
                # correct last-use ops, never a wrong one).
                used_if = set(used)
                used_else = set(used)
                self._scan_last_use_block(op.ifBody.ops, last_use, used_if)
                self._scan_last_use_block(op.elseBody.ops, last_use, used_else)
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
                    if isinstance(v.producer, ir.Function):
                        continue
                    if isinstance(v.producer, ir.RecordGet):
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
                        continue
                    if isinstance(v.producer, ir.Constant) and (
                        isinstance(v.type, ir.StringType) or isinstance(v.producer.v, (set, frozenset, dict))
                    ):
                        continue
                    if isinstance(op, (ir.Return, ir.Yield)):
                        continue
                    last_use[v] = op

    def _ensure_json_shape_helpers(self, shape):
        """Returns (is_fn_name, convert_fn_name): the names of the C++
        classify/convert functions for `shape` (a hipy.json_shapes
        descriptor tuple), generating their recursive definitions into
        self.global_constants the first time this exact shape is needed
        and reusing them (by mangled shape) for every later call site --
        including nested call sites for sub-shapes, e.g. list[dict[str,str]]
        and dict[str,str] share the same dict[str,str] helpers. This is
        what lets json.parse_dispatch (below) support any shape
        expressible in hipy.json_shapes' grammar instead of a fixed,
        hand-written menu of shapes."""
        import hipy.json_shapes as json_shapes
        key = json_shapes.mangle_shape(shape)
        if key in self.json_shape_helpers:
            return self.json_shape_helpers[key]
        is_name = f"__hipy_json_is_{key}"
        conv_name = f"__hipy_json_convert_{key}"
        # Reserve the names before recursing so a shape that (transitively)
        # mentions itself wouldn't infinite-loop -- JSON shapes here never
        # actually do, but this keeps the memoization safe regardless.
        self.json_shape_helpers[key] = (is_name, conv_name)
        kind = shape[0]
        if kind == "str":
            self.global_constants += f"""
inline bool {is_name}(const nlohmann::json& __v) {{ return __v.is_string(); }}
inline std::string {conv_name}(const nlohmann::json& __v) {{ return __v.get<std::string>(); }}
"""
        elif kind == "list":
            inner_is, inner_conv = self._ensure_json_shape_helpers(shape[1])
            result_t = json_shapes.cpp_type(shape)
            elem_t = json_shapes.cpp_type(shape[1])
            self.global_constants += f"""
inline bool {is_name}(const nlohmann::json& __v) {{
    if (!__v.is_array()) return false;
    for (const auto& __el : __v) {{ if (!{inner_is}(__el)) return false; }}
    return true;
}}
inline {result_t} {conv_name}(const nlohmann::json& __v) {{
    auto __result = builtin::make_ref<std::vector<{elem_t}>>();
    __result->reserve(__v.size());
    for (const auto& __el : __v) {{ __result->push_back({inner_conv}(__el)); }}
    return __result;
}}
"""
        elif kind == "dict_str":
            inner_is, inner_conv = self._ensure_json_shape_helpers(shape[1])
            result_t = json_shapes.cpp_type(shape)
            val_t = json_shapes.cpp_type(shape[1])
            self.global_constants += f"""
inline bool {is_name}(const nlohmann::json& __v) {{
    if (!__v.is_object()) return false;
    for (const auto& [__k, __val] : __v.items()) {{ if (!{inner_is}(__val)) return false; }}
    return true;
}}
inline {result_t} {conv_name}(const nlohmann::json& __v) {{
    auto __result = builtin::make_ref<std::unordered_map<std::string,{val_t}>>();
    for (const auto& [__k, __val] : __v.items()) {{ (*__result)[__k] = {inner_conv}(__val); }}
    return __result;
}}
"""
        else:
            raise json_shapes.ShapeError(f"unknown shape descriptor {shape!r}")
        return self.json_shape_helpers[key]

    def generate_type(self, t):
        match t:
            case ir.VoidType():
                return "uint8_t"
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
            case ir.SetType(element_type=element_type, boxed=boxed):
                ptr = "builtin::ref_ptr" if boxed else "builtin::stack_ptr"
                return f"{ptr}<std::unordered_set<{self.generate_type(element_type)}>>"
            case ir.DictType(key_type=key_type, val_type=value_type, boxed=boxed):
                ptr = "builtin::ref_ptr" if boxed else "builtin::stack_ptr"
                return f"{ptr}<std::unordered_map<{self.generate_type(key_type)},{self.generate_type(value_type)}>>"
            case ir.RecordType(members=members):
                return "std::tuple<" + ", ".join(map(lambda m: self.generate_type(m[1]), members)) + ">"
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
                escaped = self.escape_for_cpp(v)
                return f"std::string(\"{escaped}\",{len(v)})"
            case _:
                raise NotImplementedError()

    def generate_result(self, val: ir.SSAValue):
        return f"{self.generate_type(val.type)} {self.generate_value(val)}"

    def generate_unique_id(self):
        self.unique_id += 1
        return self.unique_id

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

    def generate_re_builtin(self, op):
        pattern = op.attributes["pattern"]
        re_var = f"__hipy_re{self.generate_unique_id()}"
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
        # PCRE2-backed (builtin::string::CompiledPattern,
        # cppbackend/builtin.h) rather than std::regex -- a real
        # backtracking engine, supports lookahead/lookbehind/backreferences
        # that std::regex's ECMAScript grammar doesn't (at least in this
        # libstdc++ build).
        self.global_constants += f'const builtin::string::CompiledPattern {re_var}(R"HIPYRE({pattern})HIPYRE");\n'
        match op.name:
            case "re.findall_group1":
                return f"{self.generate_result(op.result)} = builtin::string::re_findall_group1({self.generate_value(op.args[0])}, {re_var});"
            case "re.test":
                return f"{self.generate_result(op.result)} = builtin::string::re_test({self.generate_value(op.args[0])}, {re_var});"
            case "re.match_group1_start":
                return f"{self.generate_result(op.result)} = builtin::string::re_match_group1_start({self.generate_value(op.args[0])}, {self.generate_value(op.args[1])}, {re_var});"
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
            case "scalar.int.add":
                return binary_op(lambda x, y: f"{x}+{y}")
            case "scalar.int.sub":
                return binary_op(lambda x, y: f"{x}-{y}")
            case "scalar.int.mul":
                return binary_op(lambda x, y: f"{x}*{y}")
            case "scalar.int.div":
                return binary_op(lambda x, y: f"{x}/{y}")
            case "scalar.int.mod":
                return binary_op(lambda x, y: f"{x}%{y}")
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
            case "scalar.float.div":
                return binary_op(lambda x, y: f"{x}/{y}")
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
                return f"{self.generate_result(op.result)} = (int64_t)({self.generate_value(op.args[0])}[0]);"
            case "scalar.string.concatenate":
                return binary_op(lambda x, y: f"{x}+{y}")
            case "scalar.int.to_string":
                return f"{self.generate_result(op.result)} =  std::to_string({self.generate_value(op.args[0])});"
            case "scalar.int.from_string":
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
                return f"{self.generate_result(op.result)} =  {self.generate_value(op.args[0])};"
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
            case "scalar.float.sqrt":
                return f"{self.generate_result(op.result)} =  std::sqrt({self.generate_value(op.args[0])});"
            case "scalar.float.log":
                return f"{self.generate_result(op.result)} =  std::log({self.generate_value(op.args[0])});"
            case "scalar.float.log10":
                return f"""
    if ({self.generate_value(op.args[0])} <= 0) {{
        throw builtin::HipyError("math domain error");
    }}
    {self.generate_result(op.result)} = std::log10({self.generate_value(op.args[0])});
    """
            case "scalar.float.exp":
                return f"{self.generate_result(op.result)} =  std::exp({self.generate_value(op.args[0])});"
            case "scalar.float.erf":
                return f"{self.generate_result(op.result)} =  std::erf({self.generate_value(op.args[0])});"
            case "scalar.float.sin":
                return f"{self.generate_result(op.result)} =  std::sin({self.generate_value(op.args[0])});"
            case "scalar.float.cos":
                return f"{self.generate_result(op.result)} =  std::cos({self.generate_value(op.args[0])});"
            case "scalar.float.arcsin":
                return f"{self.generate_result(op.result)} =  std::asin({self.generate_value(op.args[0])});"
            case "scalar.float.pow":
                return f"{self.generate_result(op.result)} =  std::pow({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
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
                into = (f"builtin::string::split_into(__hipy_out, {self.generate_value(op.args[0])},"
                        f"{self.generate_value(op.args[1])},{self.generate_value(op.args[2])});")
                return self.generate_bulk_fill(op, "std::vector<std::string>", into)
            case "scalar.string.split_whitespace":
                into = (f"builtin::string::split_whitespace_into(__hipy_out, {self.generate_value(op.args[0])},"
                        f"{self.generate_value(op.args[1])});")
                return self.generate_bulk_fill(op, "std::vector<std::string>", into)
            case "scalar.string.count":
                return f"{self.generate_result(op.result)} =  builtin::string::count({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.startswith":
                return f"{self.generate_result(op.result)} =  builtin::string::startswith({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.endswith":
                return f"{self.generate_result(op.result)} =  builtin::string::endswith({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.find_isolated_digit_run":
                return f"{self.generate_result(op.result)} =  builtin::string::find_isolated_digit_run({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "re.findall_group1" | "re.test" | "re.match_group1_start" | "re.sub_group1":
                return self.generate_re_builtin(op)
            case "json.loads_list_str":
                into = f"builtin::json_loads_list_str_into(__hipy_out, {self.generate_value(op.args[0])});"
                return self.generate_bulk_fill(op, "std::vector<std::string>", into)
            case "json.loads_dict_str_str":
                into = f"builtin::json_loads_dict_str_str_into(__hipy_out, {self.generate_value(op.args[0])});"
                return self.generate_bulk_fill(op, "std::unordered_map<std::string,std::string>", into)
            case "json.loads_list_dict_str_str":
                return f"{self.generate_result(op.result)} =  builtin::json_loads_list_dict_str_str({self.generate_value(op.args[0])});"
            case "json.loads_list_list_str":
                return f"{self.generate_result(op.result)} =  builtin::json_loads_list_list_str({self.generate_value(op.args[0])});"
            case "json.parse_dispatch":
                # Backs hipy/speculative.py's compile_speculative: parses
                # attributes["shapes"] -- the *full*, priority-ordered list
                # of candidate shape descriptor strings for one
                # json.loads(...) call site, exactly as passed to
                # compile_speculative -- and, from exactly ONE
                # nlohmann::json::parse of the input, builds a single
                # std::tuple<int64_t, T0, T1, ...> (op.result.type is the
                # matching ir.RecordType, built by
                # hipy.internal_values._named_tuple.NamedTupleType) holding
                # both the index (into that same list -- so index 0 is the
                # highest-priority/most-likely candidate) of the first shape
                # the actual JSON matches (or -1), *and* the concretely
                # converted value for every candidate shape, default
                # -constructed where it doesn't apply. hipy/speculative.py's
                # generated dispatcher compares the index field against each
                # surviving candidate's own position (see _named_tuple's
                # __hipy_getattr__, which turns `.idx`/`.v{i}` into a plain
                # RecordGet/std::get<...>), and every surviving candidate
                # reads its own `.v{i}` field the same way -- so the input is
                # parsed exactly once, full stop, no matter how many
                # candidates there are or which one (if any) matches.
                import hipy.json_shapes as json_shapes
                shapes = [json_shapes.parse_shape(s) for s in op.attributes["shapes"]]
                helper_names = [self._ensure_json_shape_helpers(s) for s in shapes]
                members = op.result.type.members  # [("_elt0", idx type), ("_elt1", T0), ...]
                decls = "\n        ".join(
                    f"{self.generate_type(members[i + 1][1])} __v{i}{{}};" for i in range(len(shapes)))
                check_lines = []
                for i, (is_name, conv_name) in enumerate(helper_names):
                    kw = "if" if i == 0 else "else if"
                    check_lines.append(f"{kw} ({is_name}(__parsed)) {{ __idx = {i}; __v{i} = {conv_name}(__parsed); }}")
                checks = "\n            ".join(check_lines)
                make_tuple_args = ", ".join(["__idx"] + [f"__v{i}" for i in range(len(shapes))])
                return f"""
    {self.generate_result(op.result)};
    {{
        nlohmann::json __parsed;
        bool __ok = true;
        try {{
            __parsed = nlohmann::json::parse({self.generate_value(op.args[0])});
        }} catch (...) {{
            __ok = false;
        }}
        int64_t __idx = -1;
        {decls}
        if (__ok) {{
            {checks}
        }}
        {self.generate_value(op.result)} = std::make_tuple({make_tuple_args});
    }}
    """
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
            case "scalar.string.lower":
                return f"{self.generate_result(op.result)} =  builtin::string::lower({self.generate_value(op.args[0])});"
            case "scalar.string.upper":
                return f"{self.generate_result(op.result)} =  builtin::string::upper({self.generate_value(op.args[0])});"
            case "scalar.string.substr":
                return f"{self.generate_result(op.result)} =  builtin::string::substr({self.generate_value(op.args[0])},{self.generate_value(op.args[1])},{self.generate_value(op.args[2])});"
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
            case "scalar.string.at":
                return f"{self.generate_result(op.result)} =  builtin::string::at({self.generate_value(op.args[0])},{self.generate_value(op.args[1])});"
            case "scalar.string.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}.size();"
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
                return f"{self.generate_value(op.args[0])}->push_back({self.maybe_move(op, op.args[1])});"
            case "list.iter":
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
    {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
    for (auto& {iter_var}: *{self.generate_value(op.args[3])}){{
        {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, {iter_var});
    }}
                """
            case "scalar.string.iter":
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
            {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
            for (auto {iter_var}=0ull;{iter_var}<{self.generate_value(op.args[3])}.size();{iter_var}++){{
                {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, std::string(1,{self.generate_value(op.args[3])}[{iter_var}]));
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
            throw builtin::HipyError("list index out of range");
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
                return f"std::sort({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end(),[&](const auto& left, const auto& right){{return {call(op.args[1],"left,right")};}});"
            case "set.from_list":
                return f"{self.generate_result(op.result)} = builtin::make_ref<std::unordered_set<{self.generate_type(op.result.type.element_type)}>>({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end());"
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
                if not op.result.type.boxed:
                    storage_var = f"{self.generate_value(op.result)}_storage"
                    return (f"std::unordered_set<{elem_t}> {storage_var};\n"
                            f"{self.generate_result(op.result)}(&{storage_var});")
                return f"{self.generate_result(op.result)} = builtin::make_ref<std::unordered_set<{elem_t}>>();"
            case "set.insert":
                return f"{self.generate_value(op.args[0])}->insert({self.maybe_move(op, op.args[1])});"
            case "set.to_list":
                elem_t = self.generate_type(op.result.type.element_type)
                into = f"__hipy_out.assign({self.generate_value(op.args[0])}->begin(), {self.generate_value(op.args[0])}->end());"
                return self.generate_bulk_fill(op, f"std::vector<{elem_t}>", into)
            case "set.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "set.contains":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->count({self.generate_value(op.args[1])}) > 0;"
            case "set.intersect":
                elem_t = self.generate_type(op.result.type.element_type)
                a = self.generate_value(op.args[0])
                b = self.generate_value(op.args[1])
                return f"""
    {self.generate_result(op.result)} = builtin::make_ref<std::unordered_set<{elem_t}>>();
    {{
        auto& __hipy_small = {a}->size() < {b}->size() ? *{a} : *{b};
        auto& __hipy_big = {a}->size() < {b}->size() ? *{b} : *{a};
        for (const auto& __hipy_v : __hipy_small) {{
            if (__hipy_big.count(__hipy_v) > 0) {{
                {self.generate_value(op.result)}->insert(__hipy_v);
            }}
        }}
    }}
    """
            case "set.union":
                elem_t = self.generate_type(op.result.type.element_type)
                a = self.generate_value(op.args[0])
                b = self.generate_value(op.args[1])
                return f"""
    {self.generate_result(op.result)} = builtin::make_ref<std::unordered_set<{elem_t}>>(*{a});
    {self.generate_value(op.result)}->insert({b}->begin(), {b}->end());
    """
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
            case "try_except":
                # Same reasoning as try_or_default above.
                return f"""
    {self.generate_result(op.result)};
    try{{
        {self.generate_value(op.result)} = {call(op.args[0], "")};
        }} catch (...) {{
        {self.generate_value(op.result)} = {call(op.args[1], "")};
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
                key_t = self.generate_type(op.result.type.key_type)
                val_t = self.generate_type(op.result.type.val_type)
                if not op.result.type.boxed:
                    storage_var = f"{self.generate_value(op.result)}_storage"
                    return (f"std::unordered_map<{key_t},{val_t}> {storage_var};\n"
                            f"{self.generate_result(op.result)}(&{storage_var});")
                return f"{self.generate_result(op.result)} = builtin::make_ref<std::unordered_map<{key_t},{val_t}>>();"
            case "dict.set":
                return f"{self.generate_value(op.args[0])}->operator[]({self.maybe_move(op, op.args[1])}) = {self.maybe_move(op, op.args[2])};"
            case "null.set":
                return "builtin::hipy_set_null();"
            case "dict.get":
                elem = self.maybe_move_element(op, op.args[0], "__hipy_it->second", op.result.type)
                return f"""
    {self.generate_result(op.result)};
    {{
        auto& __hipy_map = *{self.generate_value(op.args[0])};
        auto __hipy_it = __hipy_map.find({self.generate_value(op.args[1])});
        if (__hipy_it == __hipy_map.end()) {{
            throw builtin::HipyError("key not found");
        }}
        {self.generate_value(op.result)} = {elem};
    }}
    """
            case "dict.contains":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->contains({self.generate_value(op.args[1])});"
            case "dict.iter_keys":
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
            {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
            for (auto& {iter_var}: *{self.generate_value(op.args[3])}){{
                {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, {iter_var}.first);
            }}
                        """
            case "dict.iter_items":
                iter_var = f"v{self.generate_unique_id()}"
                return f"""
            {self.generate_result(op.result)} = {self.generate_value(op.args[2])};
            for (auto& {iter_var}: *{self.generate_value(op.args[3])}){{
                {self.generate_value(op.result)} = {self.generate_value(op.args[0])}({self.generate_value(op.args[1])},{self.generate_value(op.result)}, std::make_tuple({iter_var}.first, {iter_var}.second));
            }}
                        """
            case "dict.length":
                return f"{self.generate_result(op.result)} = {self.generate_value(op.args[0])}->size();"
            case "dict.top_n_keys_by_value":
                key_t = self.generate_type(op.result.type.element_type)
                val_t = self.generate_type(op.args[0].type.val_type)
                d = self.generate_value(op.args[0])
                n = self.generate_value(op.args[1])
                into = f"""
        std::vector<std::pair<{val_t}, {key_t}>> __hipy_pairs;
        __hipy_pairs.reserve({d}->size());
        for (auto& __hipy_kv : *{d}) {{ __hipy_pairs.emplace_back(__hipy_kv.second, __hipy_kv.first); }}
        int64_t __hipy_n = std::min<int64_t>({n}, (int64_t) __hipy_pairs.size());
        std::partial_sort(__hipy_pairs.begin(), __hipy_pairs.begin() + __hipy_n, __hipy_pairs.end(),
            [](const auto& a, const auto& b) {{ return a.first > b.first; }});
        for (int64_t __hipy_i = 0; __hipy_i < __hipy_n; __hipy_i++) {{
            __hipy_out.push_back(__hipy_pairs[__hipy_i].second);
        }}
    """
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
                # A plain global (never thread_local): the value is
                # read-only after this one construction, so there is
                # nothing per-thread to protect and nothing to gain from
                # a separate copy per thread.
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
                elem_t = self.generate_type(r.type.element_type)
                elems = ", ".join(self.generate_constant(e) for e in v)
                init_list = f"std::initializer_list<{elem_t}>{{{elems}}}"
                str = f"{self.generate_result(r)} = builtin::make_ref<std::unordered_set<{elem_t}>>({init_list});"
                self.global_constants += str + "\n"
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
                key_t = self.generate_type(r.type.key_type)
                val_t = self.generate_type(r.type.val_type)
                pair_t = f"std::pair<const {key_t}, {val_t}>"
                entries = ", ".join(
                    f"{{{self.generate_constant(k)}, {self.generate_constant(val)}}}" for k, val in v.items())
                init_list = f"std::initializer_list<{pair_t}>{{{entries}}}"
                str = f"{self.generate_result(r)} = builtin::make_ref<std::unordered_map<{key_t},{val_t}>>({init_list});"
                self.global_constants += str + "\n"
                return ""
            case ir.Constant(result=r, v=v):
                str = f"{self.generate_result(r)} = {self.generate_constant(v)};"
                if isinstance(r.type, ir.StringType):
                    self.global_constants += str + "\n"
                    return ""
                else:
                    return str
            case ir.Return(values=[value]):
                return f"return {self.generate_value(value)};"
            case ir.CallBuiltin():
                return self.generate_builtin(op)
            case ir.MakeRecord(values=values, result=r):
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
                field_names = [m[0] for m in record.type.members]
                pos = field_names.index(field)
                get_expr = f"std::get<{pos}>({self.generate_value(record)})"
                if self._expensive_to_copy(r.type):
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
            case ir.FunctionRef(name=name, closure=closure, result=r):
                if closure is None:
                    return f"{self.generate_result(r)} = &{name};"
                else:
                    return f"{self.generate_result(r)} = builtin::bound_fn(&{name}, {self.generate_value(closure)});"

            case ir.IfElse(cond=cond, ifBody=ifBody, elseBody=elseBody, results=results):
                return f"""
    {"\n".join(map(lambda r: f"{self.generate_result(r)};", results))}
    
    if ({self.generate_value(cond)}){{
    {"\n".join(map(self.generate_op, ifBody.ops[:-1]))}
    {"\n".join(map(lambda r: f"{self.generate_value(r[0])} = {self.generate_value(r[1])};", zip(results, ifBody.ops[-1].values)))}
    }} else {{
    {"\n".join(map(self.generate_op, elseBody.ops[:-1]))}
    {"\n".join(map(lambda r: f"{self.generate_value(r[0])} = {self.generate_value(r[1])};", zip(results, elseBody.ops[-1].values)))}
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
        exactly v's last use in the current function (self.last_use,
        computed fresh per function by generate_function below) and v's
        type is one _expensive_to_copy says is actually worth moving.

        Only call this from an op's own codegen case, passing that same
        op -- never speculatively. It's only safe to call from a
        whitelisted, audited set of op kinds whose generated C++ text
        references each of their used values exactly once, unconditionally
        (MakeRecord, "list.append", "set.insert", "dict.set" today): a
        value's IR-level "last use" is a single op instance, but that op's
        *generated text* isn't always single-shot -- "list.iter" and
        "scalar.string.iter" (see generate_builtin) each reference their
        closure/accumulator arguments exactly once in the Python template
        string, but that template is a for-loop body, so the real,
        run-time last read of that argument is on the *final* iteration,
        not textually visible to any per-op analysis. Wrapping such an
        argument in std::move here would move it out from under every
        iteration but the last -- silently reading a moved-from value on
        every earlier one. Because self.last_use only ever maps a value to
        the *one* op object that is its recorded last use, calling this
        from any op other than that exact one is already a no-op (the
        identity check fails and it falls back to a plain copy) -- the
        discipline that matters is not calling it at all from a
        non-whitelisted op's case, so a future whitelist addition needs
        the same "does this op's own codegen text use each argument
        exactly once, unconditionally" audit before being added here."""
        if self.last_use.get(v) is op and self._expensive_to_copy(v.type):
            return f"std::move({self.generate_value(v)})"
        return self.generate_value(v)

    def maybe_move_element(self, op, container: ir.SSAValue, element_expr: str, element_type):
        """Returns `element_expr` (a C++ expression reading one element
        out of `container`, e.g. "__hipy_lst[__hipy_idx]" or
        "__hipy_it->second"), wrapped in std::move(...) iff `op` is
        exactly `container`'s last use in the current function -- in
        which case the whole container is dead immediately after this
        read, so moving this one element out of it can never be observed
        by anything else.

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
        _scan_last_use_block), so `self.last_use.get(container) is op`
        is always False for them and this always falls back to a plain
        copy, exactly as before. It only ever fires for a container this
        function created and will never touch again -- e.g. the result
        of a locally-computed str.split() indexed exactly once."""
        if self.last_use.get(container) is op and self._expensive_to_copy(element_type):
            return f"std::move({element_expr})"
        return element_expr

    def generate_function(self, func: ir.Function):
        template = env.from_string("""
    inline {{ret_type}} {{fn_name}}({{fn_args}}){
    {{fn_ops}}
    }
    """)

        def generate_args():
            return ", ".join(map(lambda arg: f"{self.generate_param_type(arg.type)} val_{arg.id}", func.args))

        self.last_use = self._compute_last_use(func)
        return template.render(ret_type=self.generate_type(func.res_type), fn_name=func.name, fn_args=generate_args(),
                               fn_ops=textwrap.indent(
                                   "\n".join(map(lambda op: self.generate_op(op), func.body.ops)),
                                   " " * 4))

    def generate_function_decl(self, func: ir.Function):
        template = env.from_string("""
    inline {{ret_type}} {{fn_name}}({{fn_args}});
    """)

        def generate_args():
            return ", ".join(map(lambda arg: f"{self.generate_param_type(arg.type)} val_{arg.id}", func.args))

        return template.render(ret_type=self.generate_type(func.res_type), fn_name=func.name, fn_args=generate_args())

    def generate_module(self, module: ir.Module):
        res = ""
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
            python_init += f'py::eval<pybind11::eval_single_statement>("{self.escape_for_cpp(el)}");\n'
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