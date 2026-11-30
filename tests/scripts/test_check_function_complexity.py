"""Unit tests for scripts/check_function_complexity.py AST complexity and length guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_function_complexity import (
    ComplexityLimits,
    find_violations,
    inspect_file,
    main,
)


@pytest.fixture()
def sample_snippets() -> dict[str, str]:
    """Provide controlled Python source snippets exercising each complexity threshold."""
    clean_fn = (
        "def clean_helper(items: list[int]) -> int:\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        if item > 0:\n"
        "            total += item\n"
        "    return total\n"
    )
    elif_chain = (
        "def flat_elif_chain(code: int) -> str:\n"
        "    if code == 1:\n"
        "        return 'a'\n"
        "    elif code == 2:\n"
        "        return 'b'\n"
        "    elif code == 3:\n"
        "        return 'c'\n"
        "    elif code == 4:\n"
        "        return 'd'\n"
        "    return 'other'\n"
    )
    long_body = "\n".join(f"    x += {idx}" for idx in range(72))
    too_long_fn = f"def overly_long() -> int:\n    x = 0\n{long_body}\n    return x\n"
    branch_lines = "\n".join(f"    if value == {idx}:\n        total += {idx}" for idx in range(10))
    high_cc_fn = f"def high_complexity(value: int) -> int:\n    total = 0\n{branch_lines}\n    return total\n"
    deep_nesting_fn = (
        "def deeply_nested(a: bool, b: bool, c: bool, d: bool) -> int:\n"
        "    if a:\n"
        "        if b:\n"
        "            if c:\n"
        "                if d:\n"
        "                    return 1\n"
        "    return 0\n"
    )
    triple_loop_fn = (
        "def triple_loop(grid: list[list[list[int]]]) -> int:\n"
        "    total = 0\n"
        "    for plane in grid:\n"
        "        for row in plane:\n"
        "            for cell in row:\n"
        "                total += cell\n"
        "    return total\n"
    )
    return {
        "clean": clean_fn,
        "elif_chain": elif_chain,
        "too_long": too_long_fn,
        "high_cc": high_cc_fn,
        "deep_nesting": deep_nesting_fn,
        "triple_loop": triple_loop_fn,
    }


@pytest.mark.parametrize(
    ("snippet_key", "expected_substring"),
    [
        ("clean", None),
        ("elif_chain", None),
        ("too_long", "lines="),
        ("high_cc", "cc="),
        ("deep_nesting", "nesting="),
        ("triple_loop", "loops="),
    ],
    ids=[
        "clean_function_passes",
        "elif_chain_does_not_inflate_nesting",
        "long_function_flagged",
        "high_cyclomatic_complexity_flagged",
        "deep_control_flow_nesting_flagged",
        "triple_nested_loop_flagged",
    ],
)
def test_find_violations_enforces_all_limits(
    tmp_path: Path,
    sample_snippets: dict[str, str],
    snippet_key: str,
    expected_substring: str | None,
) -> None:
    """Verify length, cyclomatic complexity, elif-aware nesting, and loop-depth rules."""
    target = tmp_path / f"{snippet_key}.py"
    target.write_text(sample_snippets[snippet_key], encoding="utf-8")
    violations = find_violations(inspect_file(target), ComplexityLimits())

    if expected_substring is None:
        assert violations == []
    else:
        assert len(violations) == 1
        assert expected_substring in violations[0]


@pytest.mark.parametrize(
    ("snippet_key", "expected_exit_code"),
    [
        ("clean", 0),
        ("too_long", 1),
    ],
    ids=["cli_passes_on_clean_file", "cli_fails_on_violation"],
)
def test_cli_main_exit_code(
    tmp_path: Path,
    sample_snippets: dict[str, str],
    snippet_key: str,
    expected_exit_code: int,
) -> None:
    """Verify CLI entrypoint returns 0 on compliant code and 1 on threshold breach."""
    target = tmp_path / f"{snippet_key}.py"
    target.write_text(sample_snippets[snippet_key], encoding="utf-8")
    assert main([str(target)]) == expected_exit_code
