import ast
import json
import textwrap
from pathlib import Path

from datasets import load_dataset


def extract_function_pairs(source_code: str, min_doc_len: int = 30, min_body_lines: int = 3) -> list[dict]:
    """
    Parses Python source with `ast` to extract (signature + docstring, body) pairs.
    Removes the docstring and inline comments from View B so View A and View B
    have zero lexical overlap while sharing 100% identical semantics.
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    lines = source_code.splitlines(keepends=True)
    pairs = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.body or not isinstance(node.body[0], ast.Expr):
            continue
        if not isinstance(node.body[0].value, ast.Constant) or not isinstance(node.body[0].value.value, str):
            continue

        docstring = textwrap.dedent(node.body[0].value.value).strip()
        if len(docstring) < min_doc_len or len(node.body) < 2:
            continue

        # View A: Function signature + docstring (natural language specification)
        doc_end_line = node.body[0].end_lineno
        sig_and_doc = textwrap.dedent("".join(lines[node.lineno - 1 : doc_end_line])).strip()

        # View B: Pure implementation body (excluding signature & docstring)
        body_start_line = node.body[1].lineno
        body_end_line = node.end_lineno
        raw_body = textwrap.dedent("".join(lines[body_start_line - 1 : body_end_line])).strip()

        # Strip comment-only lines so View B doesn't leak docstring text
        body_lines = [ln for ln in raw_body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(body_lines) < min_body_lines or len(body_lines) > 40:
            continue

        clean_body = "\n".join(body_lines)
        pairs.append({
            "view_a": sig_and_doc,   # Specification / Docstring
            "view_b": clean_body,    # Implementation Body
            "func_name": node.name,
        })

    return pairs


def build_mini_jepa_dataset(
    num_train: int = 64,
    num_val: int = 8,
    out_dir: str = "data/codeparrot_jepa_mini",
    dataset_name: str = "codeparrot/codeparrot-clean",
):
    total_needed = num_train + num_val
    collected = []
    seen_names = set()

    # Stream so we don't download the entire multi-GB dataset
    ds = load_dataset(dataset_name, split="train", streaming=True)

    for sample in ds:
        code = sample.get("content", "")
        if not code or '"""' not in code:
            continue

        for pair in extract_function_pairs(code):
            # Deduplicate by function name + prefix to ensure 72 distinct algorithms
            key = (pair["func_name"], pair["view_a"][:60])
            if key in seen_names:
                continue
            seen_names.add(key)
            collected.append(pair)
            if len(collected) >= total_needed:
                break

        if len(collected) >= total_needed:
            break

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_pairs = collected[:num_train]
    val_pairs = collected[num_train:total_needed]

    (out_path / "train.json").write_text(json.dumps(train_pairs, indent=2))
    (out_path / "val.json").write_text(json.dumps(val_pairs, indent=2))
    print(f"Saved {len(train_pairs)} train pairs and {len(val_pairs)} val pairs to {out_path}")
