import json
import sys
from graphviz import Digraph


def parse_ast_to_pdf(json_data: dict, output_filename: str = "dependency_graph"):
    """Parses JSON AST data and generates a PDF dependency graph."""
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


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r") as f:
            data = json.load(f)
    else:
        # Load directly from stdin if piped
        data = json.load(sys.stdin)

    parse_ast_to_pdf(data, "dependency_graph")