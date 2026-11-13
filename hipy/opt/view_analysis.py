# --- Analysis pass: std::string_view candidates for scalar.string.substr --
#
# Every "scalar.string.substr" call generates an owned std::string copy of
# the sliced range (see cppbackend/builtin.h's substr()), even when the
# result is only ever read locally and thrown away -- e.g.
# `int(s[:sep])`, where the sliced substring exists purely to be handed to
# int_from_string() and never touched again. This pass finds substr
# results provably safe to represent as a non-owning std::string_view into
# the source string's own buffer instead (substr_view(), no allocation).
#
# --- The soundness condition --------------------------------------------
#
# A substr result R is a candidate iff:
#
#   1. Every use of R, anywhere in the module, is at a whitelisted
#      argument position of a builtin whose C++ implementation is known
#      to only *read* the string for the duration of the call, never
#      stash a reference to it or hand it back out to the caller
#      (_VIEW_SAFE_ARG). Started deliberately narrow -- just
#      scalar.int.from_string, the concrete case this pass was first
#      built for -- then broadened to cover the rest of the read-only
#      scalar.string.* builtins (strip/rstrip, count, startswith,
#      endswith, contains, at, find, rfind, replace, length, the six
#      compare.* ops, and substr itself for chaining) once each one's
#      C++ implementation in builtin.h was individually audited and,
#      where the parameter was previously `const std::string&`, widened
#      to `std::string_view`. concatenate is the one entry that needed
#      more than a signature widening: std::string_view has no
#      operator+, so its codegen case now calls a dedicated
#      builtin::string::concat() that reads both operands into a new
#      owned std::string, rather than emitting `a+b` directly -- see
#      that function's comment in builtin.h. Every whitelist entry is
#      still a case-by-case audit, not a blanket "read-only string
#      builtins are safe" rule: a *new* scalar.string.* builtin must be
#      individually checked before being added here.
#
#   2. R is never itself returned, stored, or passed to anything not on
#      that whitelist -- any other use disqualifies it, exactly like
#      escape_analysis._is_safe's container-escape reasoning, just for a
#      read-only view instead of a mutable container. In particular, a
#      value used only as the direct operand of an ir.Return, or passed
#      into a real (non-builtin) ir.Call, is never a candidate under this
#      pass: neither is in _VIEW_SAFE_ARG, and soundly adding either
#      would need inter-procedural/whole-call-graph analysis this pass
#      deliberately doesn't do (mirrors escape_analysis's own stated
#      intra-function-only scope). A slice that's concatenated before
#      being returned (`return word[:-1] + suffix`) still qualifies,
#      though -- concatenation is itself a materialization point (see
#      point 1), so the view never actually reaches the Return.
#
#      ir.Yield is the one exception to "any other use disqualifies it":
#      a Yield only ever feeds an ir.IfElse's merged result (see the
#      if/else-merge extension below), never a real, independent escape
#      of its own -- so a value used only as a Yield operand defers to
#      whether *that* merged result is itself safe, rather than being
#      disqualified outright the way a Return operand is.
#
# Unlike escape_analysis's unboxing (which only needs the *result's* uses
# to be safe), a view additionally has a lifetime dependency the source
# container-unboxing case doesn't: the view's buffer is *owned by
# something else* (the string substr() was called on), so that source
# value must be guaranteed to survive for as long as the view is read.
# cppbackend/__init__.py's move-on-last-use optimization (maybe_move) can
# std::move a string out of its owning variable at that variable's last
# use, which -- if the source were moved while a view into it was still
# going to be read later in the same function -- would leave the view
# reading a moved-from string's unspecified leftover state. This pass
# closes that gap by pinning every view's source (op.args[0].pinned_by_view
# = True): hipy/cppbackend/__init__.py's _scan_last_use_block skips
# recording *any* last-use for a pinned value, so maybe_move can never
# fire on it, for the entire function, regardless of where the view's own
# last use falls relative to the source's other uses. Conservative by
# design -- it gives up on moving the source even where a more precise,
# ordering-aware analysis might still find it safe -- traded here for a
# much simpler and more obviously-correct soundness argument.
#
# Purely a type-annotation change (StringType.view = True) plus a
# pinned_by_view flag on the source SSAValue -- no ops are added, removed
# or moved, so cppbackend is the only thing that acts differently
# afterward (see its "scalar.string.substr" codegen case and
# generate_type's StringType(view=True) -> std::string_view mapping).
#
# --- Extension: views surviving an if/else merge ------------------------
#
# A substr result doesn't stop being a candidate just because it's
# yielded from one branch of an if/else instead of used directly -- e.g.
# `s = s[1:] if s.startswith("'") else s`. cppbackend's ir.IfElse codegen
# declares the merged result once, before the branches, and each branch
# just assigns its ir.Yield'd value into it (see generate_op's ir.IfElse
# case) -- so if the *merged* value's own downstream uses are all
# view-safe (_is_view_safe below, extended to treat a value used only as
# an ir.Yield operand as deferring to the enclosing ir.IfElse's merged
# result rather than disqualifying it outright), the merge's declared
# type can be std::string_view too, and each branch's assignment into it
# is either already a view-to-view copy or a std::string ->
# std::string_view *implicit* conversion (the reverse direction is what
# needs an explicit constructor -- see re_findall_group1's comment in
# builtin.h -- not this one). No cppbackend change is needed to make
# that conversion happen: generate_op's ir.IfElse case already just
# assigns `{generate_value(result)} = {generate_value(branch_value)};`
# and lets C++ overload resolution pick the right (always implicit,
# here) conversion.
#
# Downstream-use safety alone isn't sufficient here, though -- a merge
# introduces a second soundness obligation _is_view_safe doesn't (and
# can't, since it only looks at uses) account for: *where* the value
# backing the view is allowed to live. ir.IfElse is the only Operation
# in this IR with nested blocks (its ifBody/elseBody -- see ir.py's
# default Operation.get_nested_blocks), and cppbackend lowers each
# branch to a real, separately-scoped C++ `{ ... }` block that closes
# right after that branch's Yield assignment runs. A value produced
# *inside* one of those blocks -- whether a plain local or another
# nested merge's own result -- has C++ storage scoped to that block and
# is destroyed at its closing brace, before the *enclosing* merge's
# result is ever read again (that read always happens after the whole
# if/else, past both closing braces). So a branch's contribution can
# only safely back an outer merge's view if its *effective* source --
# resolved transitively through any chain of substr/nested-merge
# producers (_resolve below) -- was produced outside that specific
# ir.IfElse entirely; _resolve's `scope_ok` check is exactly this,
# checked independently at every merge level (a value can be a safe
# source for an *inner* merge while still being too narrowly scoped for
# an *outer* one it also happens to flow into, since the inner merge's
# own result is itself scoped to the outer branch's block). Failing this
# check doesn't disqualify the branch's own value from being a view --
# it just means the *outer* merge stays a materialized std::string
# instead (an ordinary, always-valid std::string_view -> std::string
# copy at the assignment, no different from any other point where a
# view's chain ends), while everything up to that point still avoided a
# copy.
#
# Whatever ends up backing a view -- a plain value becoming a view of
# itself, or a substr's own args[0] -- gets pinned exactly like a
# standalone substr's source, for the same reason (move-on-last-use must
# never fire on it for the rest of the function).
import hipy.ir as ir
from hipy.opt.escape_analysis import _all_ops, _ModuleIndex

_VIEW_SAFE_ARG = {
    "scalar.int.from_string": {0},
    # (builtin_pyformat.h: each reads its std::string_view arguments during the call only)
    "scalar.float.from_string": {0},
    "scalar.string.format": {0},
    "scalar.string.lstrip_chars": {0, 1},
    "scalar.string.rstrip_chars": {0, 1},
    "scalar.string.strip_chars": {0, 1},
    "scalar.string.zfill": {0},
    "scalar.string.translate": {0},
    "scalar.string.sorted_chars": {0},
    # Broadened from the original int_from_string-only cut: every op
    # below has had its C++ implementation (cppbackend/builtin.h) audited
    # and, where needed, widened to take std::string_view at these
    # positions -- each one only *reads* its string argument(s) for the
    # duration of the call, never stashes a reference or hands the
    # argument itself back out to the caller. See each function's own
    # comment in builtin.h for the per-op reasoning; the two categories
    # worth calling out here:
    #  - scalar.string.concatenate is safe on *both* positions even
    #    though std::string_view has no operator+, because its codegen
    #    case now calls a dedicated builtin::string::concat() that reads
    #    both operands into a brand-new owned std::string -- the op is
    #    itself a materialization point, so a view fed into either side
    #    never escapes through the result.
    #  - scalar.string.substr is safe on position 0 (self-referential):
    #    chaining a substr off of a view result is sound automatically,
    #    since each view-producing substr op pins its own immediate
    #    source (see apply_view_specialization below) independent of
    #    whether that source is itself a view or an owned string -- see
    #    the module docstring's "transitive/chaining" note.
    "scalar.string.strip": {0},
    "scalar.string.rstrip": {0},
    "scalar.string.count": {0},
    "scalar.string.startswith": {0},
    "scalar.string.endswith": {0},
    "scalar.string.contains": {0},
    "scalar.string.at": {0},
    "shape.matches": {0},           # hipy/lib/shaped.py: the guard and int() of a digit run only read
    "shape.digits_to_int": {0},
    "scalar.string.find": {0},
    "scalar.string.rfind": {0},
    "scalar.string.replace": {0},
    "scalar.string.length": {0},
    "scalar.string.substr": {0},
    "scalar.string.compare.eq": {0, 1},
    "scalar.string.compare.neq": {0, 1},
    "scalar.string.compare.lt": {0, 1},
    "scalar.string.compare.gt": {0, 1},
    "scalar.string.compare.lte": {0, 1},
    "scalar.string.compare.gte": {0, 1},
    "scalar.string.concatenate": {0, 1},
    # (peepholes' fused a + b + c + ...: reads every part, like concatenate)
    "scalar.string.concat_n": set(range(64)),
    # (peepholes' fused join loop: prefix and separator only read)
    "scalar.string.join_list": {0, 1},
    # re.* builtins (PCRE2-backed, cppbackend/builtin.h's
    # builtin::string::re_*): the subject string (op.args[0] in every
    # one of these -- see generate_re_builtin) is only ever read via
    # pcre2_match/pcre2_substitute for the duration of the call, which
    # take an explicit pointer+length rather than relying on a null
    # terminator, so a std::string_view's .data()/.size() work exactly
    # like a std::string's. All four signatures were widened to
    # std::string_view accordingly.
    "re.test": {0},
    "re.match_group1_start": {0},
    "re.match_group1": {0},
    "re.sub_group1": {0},
    "re.findall_group1": {0},
    # dict/set membership and lookup: unlike dict.set (which needs a
    # real key_type to insert/construct, and so can never take a view --
    # see its comment in hipy/cppbackend/__init__.py), find/count/contains
    # are C++20 heterogeneous lookups (P0919): dict.get/dict.contains/
    # set.contains's codegen calls ->find()/->contains()/->count() on a
    # container built with transparent hash+equal (generate_set_cpp_type/
    # generate_dict_cpp_type -> builtin::string_set/string_keyed_map, see
    # builtin_commons.h's transparent_string_hash/_equal) whenever the
    # key type is a plain string, so a std::string_view key is looked up
    # with zero allocation, and the key is never stored or returned. Note
    # the *key* is the position that matters here, not the container --
    # position 0 in each of these ops is the dict/set itself (always a
    # ref_ptr/stack_ptr, never string-typed, so never a view candidate on
    # its own terms), position 1 is the key.
    "dict.get": {1},
    "dict.contains": {1},
    "set.contains": {1},
    # Materialization points: the codegen emplaces an owned std::string built from the view
    # (list.append -> emplace_back, set.insert -> emplace after a heterogeneous contains), and
    # lower/upper read the view into the new string they return. Only for a container of plain
    # strings (_container_of_str below).
    "list.append": {1},
    "set.insert": {1},
    # read-only (builtin.h's char_length, json_dumps_str_escape take std::string_view), and the
    # peephole ops of peepholes.py: the accumulator of concatenate_json_escaped is copied
    # into the result (std::string(view)), the escaped one only read
    "scalar.string.char_length": {0},
    # (peepholes' s[0].lower() + s[a:b]: s only read; its result views s or a local buffer)
    "scalar.string.lower_first_concat": {0},
    # (stream_producers.batch_filter_joins: the text, the separators and the prefix only read)
    "scalar.string.split.filter_join_lookup": {0, 1, 3, 4},
    "json.dumps_str_escape": {0},
    "scalar.string.concatenate_json_escaped": {0, 1},
    "scalar.string.at_eq": {0},
    "dict.count_add": {1},      # (heterogeneous try_emplace: copied only when inserted)
    "scalar.string.split.nth": {0, 1},
    "scalar.string.split_whitespace.nth": {0},
    "re.findall_group1.nth": {0},
    "scalar.string.lower": {0},
    "scalar.string.upper": {0},
}
_ELEMENT_INSERTS = {"list.append", "set.insert"}


def _container_of_str(op) -> bool:
    t = op.args[0].type
    return isinstance(getattr(t, "element_type", None), ir.StringType)


def _build_yield_owners(module: ir.Module):
    """Maps id(yield_op) -> the ir.IfElse whose branch that ir.Yield op
    terminates, for every branch-terminating Yield in the module (see
    generate_op's ir.IfElse codegen case: each branch's last op is always
    its Yield, feeding the merge's results in order). Consulted by
    _is_view_safe to look straight through "value is this branch's
    Yield'd value at position i" to "so check ifelse.results[i]'s own
    uses instead", and by apply_view_specialization to find both
    branches' contributions once a merge point is confirmed safe."""
    owners = {}
    for fn in module.block.ops:
        for op in _all_ops(fn.body):
            if isinstance(op, ir.IfElse):
                if op.ifBody.ops and isinstance(op.ifBody.ops[-1], ir.Yield):
                    owners[id(op.ifBody.ops[-1])] = op
                if op.elseBody.ops and isinstance(op.elseBody.ops[-1], ir.Yield):
                    owners[id(op.elseBody.ops[-1])] = op
    return owners


def _is_view_safe(value: ir.SSAValue, idx: _ModuleIndex, yield_owners: dict, seen: set, memo: dict) -> bool:
    # `memo` caches the final answer per value across the *whole*
    # find_view_candidates scan (not just one root call's recursion) --
    # a long if/elif/else chain (Porter-stemmer-shaped code is the
    # motivating case) lowers to a linear chain of nested ir.IfElse ops,
    # and each of the N results along that chain independently recurses
    # into the same shared tail once it reaches the outermost merge.
    # Without this cache that's the usual"each of N nodes re-walks the
    # rest of the chain" shape, O(N^2) at best; find_view_candidates
    # additionally calls in here once per substr op *and* once per
    # result position of every ir.IfElse, so the same tail gets re-walked
    # from that many independent starting points too. The cache is sound
    # because the answer for a given value never depends on how it was
    # reached (only on its own uses), unlike `seen`, which is purely a
    # same-call cycle guard and stays uncached/per-path.
    if value in memo:
        return memo[value]
    if value in seen:
        # Defensive only -- this analysis never revisits a value on its
        # own recursion path (see the ir.Yield case below: it only ever
        # recurses "outward" to an enclosing merge's result, a distinct,
        # freshly produced value), so a real cycle would mean a module
        # shape this pass doesn't expect. Treat as unsafe rather than
        # infinite-loop. Deliberately not memoized (a cycle is a property
        # of the path, not of the value).
        return False
    seen = seen | {value}
    result = _is_view_safe_uncached(value, idx, yield_owners, seen, memo)
    memo[value] = result
    return result


def _is_view_safe_uncached(value: ir.SSAValue, idx: _ModuleIndex, yield_owners: dict, seen: set, memo: dict) -> bool:
    for op in idx.uses_by_value.get(value, []):
        if isinstance(op, ir.IfElse):
            # Same bookkeeping artifact as escape_analysis._is_safe's
            # identical IfElse skip -- a string value is never itself an
            # if-condition, so this "use" is always just IfElse.get_used_values()'s
            # flattening of the branches' real uses, which are checked on
            # their own below, not an independent use to reason about here.
            continue
        if isinstance(op, ir.CallBuiltin):
            safe_positions = _VIEW_SAFE_ARG.get(op.name, set())
            positions = [i for i, a in enumerate(op.args) if a == value]
            if positions and all(i in safe_positions for i in positions) and (
                    op.name not in _ELEMENT_INSERTS or _container_of_str(op)):
                continue
            return False
        if isinstance(op, ir.Yield):
            # `value` is this branch's contribution to some ir.IfElse's
            # merged result -- not a use in its own right. Whether that's
            # safe depends entirely on whether the *merged* result's own
            # downstream uses are safe, which is exactly this same
            # question one level out; recursing here is what lets a
            # chain of nested if/elif/else branches (each lowered to its
            # own ir.IfElse) all resolve to the same underlying
            # soundness check as a single straight-line use.
            ifelse = yield_owners.get(id(op))
            if ifelse is None or op.values.count(value) != 1:
                # No owning IfElse on record, or `value` yielded more
                # than once from the same branch (each occurrence would
                # need its own, independently-checked position) --
                # neither shape is produced by this pass's own chaining,
                # so bail conservatively rather than guess.
                return False
            pos = op.values.index(value)
            if not _is_view_safe(ifelse.results[pos], idx, yield_owners, seen, memo):
                return False
            continue
        return False
    return True


def _build_enclosing_ifelses(module: ir.Module):
    """value -> frozenset of id(ifelse) for every ir.IfElse whose ifBody
    or elseBody (at any nesting depth) contains value's producing op.
    ir.IfElse is the only Operation with nested blocks in this IR (see
    ir.py's default Operation.get_nested_blocks), so this is exactly the
    lexical-scope nesting _resolve's `scope_ok` check needs: a value
    produced inside one of some ir.IfElse's own branches is destroyed at
    that branch's closing brace, before that specific ir.IfElse's own
    merge result is ever read again."""
    enclosing = {}

    def walk(block: ir.Block, path: frozenset):
        for op in block.ops:
            for v in op.get_produced_values():
                enclosing[v] = path
            if isinstance(op, ir.IfElse):
                walk(op.ifBody, path | {id(op)})
                walk(op.elseBody, path | {id(op)})

    for fn in module.block.ops:
        walk(fn.body, frozenset())
    return enclosing


def _resolve(value: ir.SSAValue, idx: _ModuleIndex, yield_owners: dict, enclosing: dict,
             safety_memo: dict, resolve_memo: dict):
    """Returns (is_view, leaves): whether `value` -- a substr result, an
    ir.IfElse's own (string-typed) result, or any other value -- ends up
    represented as a std::string_view once every marking decision in the
    module is finalized, and if so, the set of SSAValues whose buffer it
    (transitively, through any chain of substr/nested-merge producers)
    aliases -- i.e. exactly what must be pinned against move-on-last-use
    to keep that alias valid for as long as `value` (or anything that in
    turn views `value`) is read. For a value that isn't itself a substr
    or ir.IfElse result, is_view is always False -- it isn't *derived*
    from some other value's buffer, so from *its own* producer's
    perspective there's nothing to resolve; if something else ends up
    viewing it, that's handled from that something else's own call into
    here (leaves defaults to {value} itself in the `else` branch below).

    Driven purely by data dependencies (substr's args[0], an ir.IfElse
    result's own two branch values) rather than by module-scan order, so
    -- unlike a naive single top-down pass -- correctly resolves a
    nested merge before the outer merge that consumes it needs to know
    whether that inner merge ended up a view or a materialized
    std::string (see the module docstring's if/else-merge extension for
    why that distinction changes what an outer merge is allowed to
    alias). Memoized per value across the whole find_view_candidates
    scan for the same reason escape_analysis-style analyses always are
    here: a long if/elif/else chain (the motivating, Porter-stemmer-
    shaped case) is a linear chain of nested ir.IfElse ops, and every
    node along it would otherwise re-walk the same shared tail."""
    if value in resolve_memo:
        return resolve_memo[value]
    producer = value.producer
    if isinstance(producer, ir.CallBuiltin) and producer.name == "scalar.string.substr" and value == producer.result:
        if not _is_view_safe(value, idx, yield_owners, set(), safety_memo):
            result = (False, frozenset())
        else:
            src_is_view, src_leaves = _resolve(producer.args[0], idx, yield_owners, enclosing, safety_memo,
                                                 resolve_memo)
            leaves = src_leaves if src_is_view else frozenset({producer.args[0]})
            result = (True, leaves)
    elif isinstance(producer, ir.IfElse) and isinstance(value.type, ir.StringType):
        if not _is_view_safe(value, idx, yield_owners, set(), safety_memo):
            result = (False, frozenset())
        else:
            pos = producer.results.index(value)
            leaves = frozenset()
            for body in (producer.ifBody, producer.elseBody):
                branch_value = body.ops[-1].values[pos]
                v_is_view, v_leaves = _resolve(branch_value, idx, yield_owners, enclosing, safety_memo, resolve_memo)
                leaves = leaves | (v_leaves if v_is_view else frozenset({branch_value}))
            scope_ok = all(id(producer) not in enclosing.get(leaf, frozenset()) for leaf in leaves)
            result = (True, leaves) if scope_ok else (False, frozenset())
    else:
        result = (False, frozenset())
    resolve_memo[value] = result
    return result


def find_view_candidates(module: ir.Module):
    """Returns (substr_candidates, merge_candidates, pins):
      substr_candidates: {function_name: [ir.CallBuiltin (the substr op)]}
      merge_candidates:  {function_name: [(ir.IfElse, result_position)]}
      pins: frozenset of every SSAValue that needs pinned_by_view=True
    for every scalar.string.substr call and every ir.IfElse string-typed
    merge result in the module resolved (_resolve) to end up a
    std::string_view. Read-only."""
    idx = _ModuleIndex.build(module)
    yield_owners = _build_yield_owners(module)
    enclosing = _build_enclosing_ifelses(module)
    safety_memo = {}
    resolve_memo = {}
    substr_candidates = {}
    merge_candidates = {}
    pins = frozenset()
    for fn in module.block.ops:
        s_candidates = []
        m_candidates = []
        for op in _all_ops(fn.body):
            if isinstance(op, ir.CallBuiltin) and op.name == "scalar.string.substr":
                is_view, leaves = _resolve(op.result, idx, yield_owners, enclosing, safety_memo, resolve_memo)
                if is_view:
                    s_candidates.append(op)
                    pins = pins | leaves
            elif isinstance(op, ir.IfElse):
                for i, r in enumerate(op.results):
                    if isinstance(r.type, ir.StringType):
                        is_view, leaves = _resolve(r, idx, yield_owners, enclosing, safety_memo, resolve_memo)
                        if is_view:
                            m_candidates.append((op, i))
                            pins = pins | leaves
        if s_candidates:
            substr_candidates[fn.name] = s_candidates
        if m_candidates:
            merge_candidates[fn.name] = m_candidates
    return substr_candidates, merge_candidates, pins


def apply_view_specialization(module: ir.Module):
    """Marks every view candidate's result type StringType(view=True) and
    pins every SSAValue find_view_candidates identified as backing one --
    against move-on-last-use for the rest of that value's owning
    function -- see the module docstring for why the pin is unconditional
    (the whole function) rather than scoped to just the span between the
    source's other uses and the view's. Must run after cppbackend's
    per-function last-use analysis has not yet been computed for
    anything (it reads .pinned_by_view fresh every time it runs, per
    function, so ordering relative to *other* optimization passes only
    matters in that it should run once the module's ops are in their
    final shape -- same placement rationale as
    escape_analysis.apply_unboxing).

    Deliberately rebinds a candidate's .type to a *fresh*
    StringType(view=True) instance rather than mutating .type.view in
    place, unlike escape_analysis._mark_unboxed's in-place
    `.boxed = False`: tracing constructs a genuinely fresh
    ListType/DictType/SetType instance at every occurrence (see
    _mark_unboxed's docstring), but every plain string-typed value in
    the whole module shares the exact same StringType *object* -- the
    module-level `ir.string` singleton (see ir.py), and an ir.IfElse
    result's return_types come from the same tracer machinery and can
    equally well be that shared instance. Mutating it in place for one
    candidate was found, by actually building and running the generated
    C++, to silently flip *every* other string value in the entire
    compiled module to view=True too -- including hoisted constants and
    std::to_string(...) results, producing a guaranteed dangling
    std::string_view onto a temporary. Rebinding to a new instance here
    only changes what this one SSAValue's .type attribute points at,
    leaving the shared singleton (and everyone else still holding it)
    untouched."""
    substr_candidates, merge_candidates, pins = find_view_candidates(module)
    for ops in substr_candidates.values():
        for op in ops:
            op.result.type = ir.StringType(view=True)
    for entries in merge_candidates.values():
        for ifelse, pos in entries:
            ifelse.results[pos].type = ir.StringType(view=True)
    for v in pins:
        v.pinned_by_view = True
    return module
