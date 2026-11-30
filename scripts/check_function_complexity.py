"""AST guard checking Python function length, cyclomatic complexity, and nesting depth.

Used as a local pre-commit hook and CI quality gate to prevent overly long or
complex functions across production modules, apps, and scripts.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import NamedTuple

DEFAULT_MAX_LINES = 70  # Hard physical line limit per function (target 15-35 lines)
DEFAULT_MAX_COMPLEXITY = 9  # McCabe cyclomatic complexity ceiling (strictly < 10)
DEFAULT_MAX_NESTING = 3  # Maximum control-flow nesting depth (elif-aware)
DEFAULT_MAX_LOOP_DEPTH = 2  # Maximum nested loop depth (bans 3+ level loop pyramids)
DEFAULT_TARGET_PATHS = ("src/python", "src/apps", "scripts")

_CONTROL_FLOW_NODES = (ast.For, ast.AsyncFor, ast.While, ast.Match)
_LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)
_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.IfExp,
    ast.comprehension,
    ast.match_case,
)


class ComplexityLimits(NamedTuple):
    """Thresholds enforced for every Python function definition."""

    max_lines: int = DEFAULT_MAX_LINES
    max_complexity: int = DEFAULT_MAX_COMPLEXITY
    max_nesting: int = DEFAULT_MAX_NESTING
    max_loop_depth: int = DEFAULT_MAX_LOOP_DEPTH


class FunctionMetrics(NamedTuple):
    """Measured structural complexity metrics for a single function."""

    path: Path
    name: str
    lineno: int
    line_span: int
    complexity: int
    nesting_depth: int
    loop_depth: int


def _iter_function_body_nodes(node: ast.AST) -> list[ast.AST]:
    """Collect descendant AST nodes belonging to a function, excluding nested defs/classes."""
    collected: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        collected.append(current)
        stack.extend(ast.iter_child_nodes(current))
    return collected


def compute_cyclomatic_complexity(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Compute McCabe cyclomatic complexity for a function excluding nested definitions."""
    complexity = 1
    for node in _iter_function_body_nodes(func_node):
        if isinstance(node, _BRANCH_NODES):
            complexity += 1
        elif isinstance(node, ast.BoolOp):
            complexity += len(node.values) - 1
    return complexity


def _measure_if_nesting(if_node: ast.If, depth: int) -> int:
    """Measure control-flow nesting inside an if/elif/else chain without penalizing elif."""
    best = depth
    for stmt in if_node.body:
        best = max(best, _measure_node_nesting(stmt, depth))
    if len(if_node.orelse) == 1 and isinstance(if_node.orelse[0], ast.If):
        return max(best, _measure_if_nesting(if_node.orelse[0], depth))
    for stmt in if_node.orelse:
        best = max(best, _measure_node_nesting(stmt, depth))
    return best


def _measure_node_nesting(node: ast.AST, depth: int) -> int:
    """Evaluate a single AST node's contribution to control-flow nesting depth."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return depth
    if isinstance(node, ast.If):
        return _measure_if_nesting(node, depth + 1)
    if isinstance(node, _CONTROL_FLOW_NODES):
        return compute_nesting_depth(node, depth + 1)
    return compute_nesting_depth(node, depth)


def compute_nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """Compute maximum control-flow nesting depth (if/for/while/match), elif-aware."""
    best = depth
    for child in ast.iter_child_nodes(node):
        best = max(best, _measure_node_nesting(child, depth))
    return best


def compute_loop_depth(node: ast.AST, depth: int = 0) -> int:
    """Compute maximum nested loop depth (for/async for/while) inside a function."""
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_depth = depth + 1 if isinstance(child, _LOOP_NODES) else depth
        best = max(best, compute_loop_depth(child, next_depth))
    return best


def inspect_file(path: Path) -> list[FunctionMetrics]:
    """Parse a Python source file and compute complexity metrics for every function."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    results: list[FunctionMetrics] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        line_span = (node.end_lineno or node.lineno) - node.lineno + 1
        results.append(
            FunctionMetrics(
                path=path,
                name=node.name,
                lineno=node.lineno,
                line_span=line_span,
                complexity=compute_cyclomatic_complexity(node),
                nesting_depth=compute_nesting_depth(node),
                loop_depth=compute_loop_depth(node),
            )
        )
    return sorted(results, key=lambda item: item.lineno)


def find_violations(metrics: list[FunctionMetrics], limits: ComplexityLimits) -> list[str]:
    """Format actionable violation diagnostics for functions exceeding configured limits."""
    violations: list[str] = []
    for item in metrics:
        reasons = _check_metric_against_limits(item, limits)
        if reasons:
            detail = ", ".join(reasons)
            violations.append(f"{item.path.as_posix()}:{item.lineno}: `{item.name}` exceeds limits ({detail})")
    return violations


def _check_metric_against_limits(item: FunctionMetrics, limits: ComplexityLimits) -> list[str]:
    """Return list of threshold breach messages for a single function's metrics."""
    checks = (
        (item.line_span > limits.max_lines, f"lines={item.line_span} > {limits.max_lines}"),
        (item.complexity > limits.max_complexity, f"cc={item.complexity} > {limits.max_complexity}"),
        (item.nesting_depth > limits.max_nesting, f"nesting={item.nesting_depth} > {limits.max_nesting}"),
        (item.loop_depth > limits.max_loop_depth, f"loops={item.loop_depth} > {limits.max_loop_depth}"),
    )
    return [message for exceeded, message in checks if exceeded]


def collect_python_files(targets: list[str]) -> list[Path]:
    """Expand file and directory paths into a sorted list of Python source files."""
    files: list[Path] = []
    for raw_target in targets:
        target = Path(raw_target)
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
    return sorted(set(files))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the function complexity checker."""
    parser = argparse.ArgumentParser(description="Check Python functions for excessive length and complexity.")
    parser.add_argument("paths", nargs="*", default=list(DEFAULT_TARGET_PATHS), help="Files or directories to check.")
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help="Max physical lines per function.")
    parser.add_argument("--max-complexity", type=int, default=DEFAULT_MAX_COMPLEXITY, help="Max McCabe complexity.")
    parser.add_argument("--max-nesting", type=int, default=DEFAULT_MAX_NESTING, help="Max control-flow nesting depth.")
    parser.add_argument("--max-loop-depth", type=int, default=DEFAULT_MAX_LOOP_DEPTH, help="Max nested loop depth.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run function length and complexity checks across target paths."""
    args = _parse_args(argv)
    limits = ComplexityLimits(
        max_lines=args.max_lines,
        max_complexity=args.max_complexity,
        max_nesting=args.max_nesting,
        max_loop_depth=args.max_loop_depth,
    )
    violations: list[str] = []
    for file_path in collect_python_files(args.paths):
        violations.extend(find_violations(inspect_file(file_path), limits))
    if violations:
        print("Function length/complexity violations found:", file=sys.stderr)
        for line in violations:
            print(f"  - {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
