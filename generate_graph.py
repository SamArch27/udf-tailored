import json
import sys
from graphviz import Digraph


# ---------------------------------------------------------------------------
# Data dependency graph (original functionality, unchanged)
# ---------------------------------------------------------------------------

def parse_ast_to_pdf(json_data: dict, output_filename: str = "dependency_graph"):
    """Parses JSON AST data and generates a PDF data-dependency graph."""
    dot = Digraph(comment="AST Dependency Graph", format="pdf")
    dot.attr(rankdir="LR", size="16,10")

    # Global Graphviz styling
    dot.attr("node", fontname="Helvetica", fontsize="10")
    dot.attr("edge", fontname="Helvetica", fontsize="9")

    created_value_nodes = set()

    def add_value_node(val_dict: dict, is_arg: bool = False, subgraph=dot) -> str:
        """Helper to create or retrieve value/variable nodes."""
        if not isinstance(val_dict, dict) or val_dict.get("kind") != "value":
            return None

        val_id = val_dict.get("id")
        if val_id is None:
            return None

        node_key = f"val_{val_id}"
        if node_key not in created_value_nodes:
            created_value_nodes.add(node_key)
            val_type = val_dict.get("type", {}).get("name", "unknown")

            if is_arg:
                label = f"Arg %{val_id}\n({val_type})"
                fillcolor = "#A8E6CF"  # Green tint for function arguments
            else:
                label = f"%{val_id}\n({val_type})"
                fillcolor = "#E0F7FA"  # Cyan tint for intermediate variables

            subgraph.node(
                node_key,
                label=label,
                shape="ellipse",
                style="filled",
                fillcolor=fillcolor,
            )

        return node_key

    def process_statement(stmt: dict, subgraph):
        """Recursively parses AST statement nodes and draws edges."""
        kind = stmt.get("kind")
        stmt_id = f"op_{id(stmt)}"

        # Result value produced by this statement (if any)
        res_node = None
        if "result" in stmt:
            res_node = add_value_node(stmt["result"], subgraph=subgraph)

        if kind == "Constant":
            val = stmt.get("value")
            label = f"Const: {json.dumps(val)}"
            subgraph.node(
                stmt_id,
                label=label,
                shape="box",
                style="filled",
                fillcolor="#FFF9C4",
            )
            if res_node:
                subgraph.edge(stmt_id, res_node)

        elif kind == "CallBuiltin":
            name = stmt.get("name", "CallBuiltin")
            label = f"CallBuiltin\n{name}"
            subgraph.node(
                stmt_id,
                label=label,
                shape="box",
                style="filled",
                fillcolor="#BBDEFB",
            )
            for arg in stmt.get("args", []):
                arg_node = add_value_node(arg, subgraph=subgraph)
                if arg_node:
                    subgraph.edge(arg_node, stmt_id)
            if res_node:
                subgraph.edge(stmt_id, res_node)

        elif kind == "MakeRecord":
            subgraph.node(
                stmt_id,
                label="MakeRecord",
                shape="box",
                style="filled",
                fillcolor="#E1BEE7",
            )
            for key, val in stmt.get("values", {}).items():
                val_node = add_value_node(val, subgraph=subgraph)
                if val_node:
                    subgraph.edge(val_node, stmt_id, label=key)
            if res_node:
                subgraph.edge(stmt_id, res_node)

        elif kind == "RecordGet":
            member = stmt.get("member", "")
            subgraph.node(
                stmt_id,
                label=f"RecordGet: {member}",
                shape="box",
                style="filled",
                fillcolor="#E1BEE7",
            )
            rec_node = add_value_node(stmt.get("record"), subgraph=subgraph)
            if rec_node:
                subgraph.edge(rec_node, stmt_id)
            if res_node:
                subgraph.edge(stmt_id, res_node)

        elif kind == "FunctionRef":
            fn_name = stmt.get("name", "")
            subgraph.node(
                stmt_id,
                label=f"FnRef: {fn_name}",
                shape="box",
                style="filled",
                fillcolor="#D1C4E9",
            )
            if res_node:
                subgraph.edge(stmt_id, res_node)

        elif kind == "IfElse":
            subgraph.node(
                stmt_id,
                label="IfElse",
                shape="diamond",
                style="filled",
                fillcolor="#FFCC80",
            )
            cond_node = add_value_node(stmt.get("cond"), subgraph=subgraph)
            if cond_node:
                subgraph.edge(cond_node, stmt_id, label="cond")

            # Traverse conditional block bodies
            for body_stmt in stmt.get("ifBody", []):
                process_statement(body_stmt, subgraph)
            for body_stmt in stmt.get("elseBody", []):
                process_statement(body_stmt, subgraph)

            for r in stmt.get("results", []):
                r_node = add_value_node(r, subgraph=subgraph)
                if r_node:
                    subgraph.edge(stmt_id, r_node)

        elif kind == "Yield":
            subgraph.node(
                stmt_id,
                label="Yield",
                shape="box",
                style="filled",
                fillcolor="#FFCDD2",
            )
            for val in stmt.get("values", []):
                v_node = add_value_node(val, subgraph=subgraph)
                if v_node:
                    subgraph.edge(v_node, stmt_id)

        else:
            # Fallback for unrecognized AST nodes
            subgraph.node(
                stmt_id,
                label=f"Kind: {kind}",
                shape="box",
                style="filled",
                fillcolor="#E0E0E0",
            )
            if res_node:
                subgraph.edge(stmt_id, res_node)

    # Process each function defined in the module
    for fn in json_data.get("functions", []):
        fn_name = fn.get("name", "anon_fn")

        with dot.subgraph(name=f"cluster_{fn_name}") as sub:
            sub.attr(
                label=f"Function: {fn_name}", style="dashed", color="#9E9E9E"
            )

            # Register explicit input arguments
            for arg in fn.get("args", []):
                if isinstance(arg, dict):
                    if arg.get("kind") == "value":
                        add_value_node(arg, is_arg=True, subgraph=sub)
                    elif "result" in arg:
                        add_value_node(arg["result"], is_arg=True, subgraph=sub)

            # Parse function body statements
            for stmt in fn.get("body", []):
                process_statement(stmt, subgraph=sub)

    dot.render(output_filename, cleanup=True)
    print(f"Successfully generated dependency graph: {output_filename}.pdf")


# ---------------------------------------------------------------------------
# Control flow graph (new functionality)
#
# Basic blocks are maximal straight-line runs of statements. A new block
# boundary is introduced at every IfElse (which becomes a diamond decision
# node with "true"/"false" edges into the two branch bodies) and every
# Yield (a terminator that jumps straight to the function's exit node).
# Branches that fall through past the end of an IfElse are wired into
# whatever block comes next; branches that end in a Yield are not, since
# control never returns from them.
# ---------------------------------------------------------------------------

def _val_ref(val_dict) -> str:
    """Renders a value/argument dict as a short '%id' style reference."""
    if isinstance(val_dict, dict) and val_dict.get("kind") == "value":
        return f"%{val_dict.get('id')}"
    return "?"


def _stmt_summary(stmt: dict) -> str:
    """One-line human readable summary of a statement, for block labels."""
    kind = stmt.get("kind")
    res = _val_ref(stmt["result"]) if "result" in stmt else None
    prefix = f"{res} = " if res else ""

    if kind == "Constant":
        return f"{prefix}Const {json.dumps(stmt.get('value'))}"
    elif kind == "CallBuiltin":
        name = stmt.get("name", "?")
        args = ", ".join(_val_ref(a) for a in stmt.get("args", []))
        return f"{prefix}Call {name}({args})"
    elif kind == "MakeRecord":
        fields = ", ".join(f"{k}={_val_ref(v)}" for k, v in stmt.get("values", {}).items())
        return f"{prefix}MakeRecord{{{fields}}}"
    elif kind == "RecordGet":
        member = stmt.get("member", "")
        return f"{prefix}{_val_ref(stmt.get('record'))}.{member}"
    elif kind == "FunctionRef":
        return f"{prefix}FnRef {stmt.get('name', '')}"
    elif kind == "Yield":
        vals = ", ".join(_val_ref(v) for v in stmt.get("values", []))
        return f"yield {vals}"
    else:
        return f"{prefix}{kind}"


# Block node sizing: fixed width + a per-instruction line height, so that
# two blocks with the same number of instructions always render at the same
# size regardless of how long any individual instruction's text happens to
# be. Long lines are truncated (with '…') rather than allowed to stretch
# the box.
_BLOCK_WIDTH_IN = 2.6
_BLOCK_MAX_CHARS = 30
_BLOCK_LINE_HEIGHT_IN = 0.28
_BLOCK_MIN_HEIGHT_IN = 0.45


def _truncate(text: str, max_len: int = _BLOCK_MAX_CHARS) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _format_block_label(stmts) -> str:
    if not stmts:
        return "(empty)"
    # '\l' left-justifies each line in Graphviz box labels.
    lines = [_truncate(_stmt_summary(s)) for s in stmts]
    return "\\l".join(lines) + "\\l"


def _block_size(num_stmts: int):
    """Returns (width, height) in inches, a pure function of instruction
    count so identical-length blocks are always identically sized."""
    height = _BLOCK_MIN_HEIGHT_IN + _BLOCK_LINE_HEIGHT_IN * num_stmts
    return _BLOCK_WIDTH_IN, height


class _BlockCounter:
    def __init__(self):
        self._n = 0

    def next_id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}_{self._n}"


def _build_cfg(body, subgraph, counter: "_BlockCounter", prefix: str, exit_id: str):
    """
    Builds the control flow graph for one straight-line statement list
    (a function body, or an if/else branch body), recursing into nested
    IfElse branches.

    Returns (entry_id, open_exits):
      entry_id   -- node id of this body's first basic block
      open_exits -- block ids whose control falls through past the end of
                    this body (empty if every path terminates in a Yield)
    """
    blk_id = counter.next_id(f"{prefix}_blk")
    entry_id = blk_id
    stmts_in_block = []

    def flush_current():
        width, height = _block_size(len(stmts_in_block))
        subgraph.node(
            blk_id,
            label=_format_block_label(stmts_in_block),
            shape="box",
            style="filled,rounded",
            fillcolor="#E3F2FD",
            fontname="Courier",
            fontsize="9",
            width=f"{width:.2f}",
            height=f"{height:.2f}",
            fixedsize="true",
        )

    i = 0
    n = len(body)
    while i < n:
        stmt = body[i]
        kind = stmt.get("kind")

        if kind == "IfElse":
            flush_current()
            pred_id = blk_id

            cond_id = counter.next_id(f"{prefix}_cond")
            subgraph.node(
                cond_id,
                label=f"if {_val_ref(stmt.get('cond'))}",
                shape="diamond",
                style="filled",
                fillcolor="#FFCC80",
            )
            subgraph.edge(pred_id, cond_id)

            true_entry, true_open = _build_cfg(
                stmt.get("ifBody", []), subgraph, counter, f"{prefix}_t{i}", exit_id
            )
            subgraph.edge(cond_id, true_entry, label="true")

            false_entry, false_open = _build_cfg(
                stmt.get("elseBody", []), subgraph, counter, f"{prefix}_e{i}", exit_id
            )
            subgraph.edge(cond_id, false_entry, label="false")

            remaining = body[i + 1:]
            if remaining:
                next_id, next_open = _build_cfg(
                    remaining, subgraph, counter, f"{prefix}_n{i}", exit_id
                )
                for p in true_open + false_open:
                    subgraph.edge(p, next_id)
                return entry_id, next_open
            else:
                return entry_id, true_open + false_open

        elif kind == "Yield":
            stmts_in_block.append(stmt)
            flush_current()
            subgraph.edge(blk_id, exit_id)
            # Terminator: nothing after this can be reached, so it's dropped.
            return entry_id, []

        else:
            stmts_in_block.append(stmt)
            i += 1

    # Ran off the end of the body without hitting a terminator: falls through.
    flush_current()
    return entry_id, [blk_id]


def _format_fn_args(fn: dict) -> str:
    parts = []
    for arg in fn.get("args", []):
        if isinstance(arg, dict):
            if arg.get("kind") == "value":
                parts.append(_val_ref(arg))
            elif "result" in arg:
                parts.append(_val_ref(arg["result"]))
    return ", ".join(parts)


def parse_ast_to_cfg_pdf(json_data: dict, output_filename: str = "control_flow_graph"):
    """Parses JSON AST data and generates a PDF control-flow graph."""
    dot = Digraph(comment="AST Control Flow Graph", format="pdf")
    dot.attr(rankdir="TB", size="16,12")

    dot.attr("node", fontname="Helvetica", fontsize="10")
    dot.attr("edge", fontname="Helvetica", fontsize="9")

    for fn_idx, fn in enumerate(json_data.get("functions", [])):
        fn_name = fn.get("name", f"anon_fn_{fn_idx}")
        prefix = f"fn{fn_idx}"

        with dot.subgraph(name=f"cluster_{prefix}") as sub:
            sub.attr(label=f"Function: {fn_name}", style="dashed", color="#9E9E9E")

            start_id = f"{prefix}_start"
            exit_id = f"{prefix}_exit"
            sub.node(
                start_id,
                label=f"entry({_format_fn_args(fn)})",
                shape="circle",
                style="filled",
                fillcolor="#66BB6A",
                fontcolor="white",
            )
            sub.node(
                exit_id,
                label="exit",
                shape="doublecircle",
                style="filled",
                fillcolor="#EF5350",
                fontcolor="white",
            )

            body = fn.get("body", [])
            if body:
                counter = _BlockCounter()
                entry_id, open_exits = _build_cfg(body, sub, counter, prefix, exit_id)
                sub.edge(start_id, entry_id)
                for oe in open_exits:
                    # Dashed = implicit fall-off-the-end termination, as
                    # opposed to a solid edge from an explicit Yield.
                    sub.edge(oe, exit_id, style="dashed")
            else:
                sub.edge(start_id, exit_id)

    dot.render(output_filename, cleanup=True)
    print(f"Successfully generated control flow graph: {output_filename}.pdf")


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "both"
    file_arg = None
    for a in args:
        if a in ("--data", "--cfg", "--both"):
            mode = a.lstrip("-")
        else:
            file_arg = a

    if file_arg:
        with open(file_arg, "r") as f:
            data = json.load(f)
    else:
        # Load directly from stdin if piped
        data = json.load(sys.stdin)

    if mode in ("data", "both"):
        parse_ast_to_pdf(data, "dependency_graph")
    if mode in ("cfg", "both"):
        parse_ast_to_cfg_pdf(data, "control_flow_graph")