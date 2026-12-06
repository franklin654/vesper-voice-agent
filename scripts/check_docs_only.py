#!/usr/bin/env python3
"""Verify that changes under src/ are limited to docstrings and comments.

Compares the AST of each changed Python file under ``src/`` against a git base
ref after stripping module, class, and function docstrings (substituting
``ast.Pass()`` when a class or function body becomes empty). Any remaining AST
difference fails the check.

Uses the Python standard library only.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import subprocess
import sys
from pathlib import Path

_DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _is_docstring_stmt(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


class _DocstringStripper(ast.NodeTransformer):
    def _strip(self, node: ast.AST) -> ast.AST:
        self.generic_visit(node)
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and _is_docstring_stmt(body[0]):
            body = body[1:]
            if not body and not isinstance(node, ast.Module):
                body = [ast.Pass()]
            node.body = body  # type: ignore[attr-defined]
        return node

    visit_Module = _strip
    visit_ClassDef = _strip
    visit_FunctionDef = _strip
    visit_AsyncFunctionDef = _strip


def _normalised_ast_dump(source: str, filename: str) -> str:
    tree = ast.parse(source, filename=filename)
    stripped = _DocstringStripper().visit(tree)
    ast.fix_missing_locations(stripped)
    return ast.dump(stripped, include_attributes=False, indent=2)


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _changed_src_py_files(base: str) -> list[str]:
    tracked = _git("diff", "--name-only", base, "--", "src/").splitlines()
    untracked = _git(
        "ls-files", "--others", "--exclude-standard", "--", "src/"
    ).splitlines()
    return sorted({p for p in (*tracked, *untracked) if p.endswith(".py")})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that src/ Python changes are docstrings/comments only."
    )
    parser.add_argument(
        "--base",
        default="2.0",
        help="Git ref to compare working tree against (default: 2.0).",
    )
    args = parser.parse_args(argv)

    files = _changed_src_py_files(args.base)
    if not files:
        print(f"check_docs_only: OK (no changed .py files under src/ vs {args.base})")
        return 0

    failures: list[str] = []
    for rel_path in files:
        work_path = Path(rel_path)
        if not work_path.exists():
            failures.append(f"{rel_path}: deleted in working tree")
            continue

        try:
            base_src = _git("show", f"{args.base}:{rel_path}")
        except subprocess.CalledProcessError:
            failures.append(f"{rel_path}: new file under src/ (not in {args.base})")
            continue

        work_src = work_path.read_text(encoding="utf-8")
        try:
            base_dump = _normalised_ast_dump(base_src, f"{args.base}:{rel_path}")
            work_dump = _normalised_ast_dump(work_src, rel_path)
        except SyntaxError as exc:
            failures.append(f"{rel_path}: syntax error: {exc}")
            continue

        if base_dump != work_dump:
            diff = "\n".join(
                difflib.unified_diff(
                    base_dump.splitlines(),
                    work_dump.splitlines(),
                    fromfile=f"{args.base}:{rel_path}",
                    tofile=rel_path,
                    lineterm="",
                )
            )
            failures.append(
                f"{rel_path}: AST changed beyond docstrings/comments\n{diff}"
            )

    if failures:
        print("check_docs_only: FAILED", file=sys.stderr)
        for msg in failures:
            print(msg, file=sys.stderr)
        return 1

    print(
        f"check_docs_only: OK ({len(files)} changed .py file(s) under src/ vs {args.base})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
