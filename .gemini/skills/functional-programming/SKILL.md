---
name: functional-programming
description: "Authoritative skill for writing clean, testable, and maintainable Python and PySpark code using functional programming principles: pure functions, Column-first composition, .withColumns() projections, functools.reduce pipelines, and immutable configs."
compatibility: "Python (>= 3.10), PySpark (>= 3.4, >= 4.0)"
metadata:
  version: "2.3.0"
category: Python Engineering
tags:
  - functional-programming
  - pyspark
  - withColumns
  - transform
  - functools-reduce
  - pure-functions
  - immutability
  - oop-design
---

# Functional Programming for Python & PySpark Data Engineering (v2.3)

This skill defines functional programming (FP) patterns and clean object-oriented design for Python and PySpark Lakehouse engineering, grounded in **Mikołaj Sędek's Functional PySpark methodology** and the **Palantir PySpark Style Guide**.

---

## 1. Core Principles in Python & PySpark

1. **Pure Transformation Functions (`DataFrame -> DataFrame` and `Column -> Column`)**:
   - Every transformation function is a pure mathematical mapping from input to output with zero side effects, zero global state, and zero I/O calls.
2. **Atomic Responsibility (Micro-Transformations)**:
   - Break large transformations into small, composable functions where each function performs a **single logical operation** (e.g., `filter_valid_users`, `standardize_user_attributes`, `deduplicate_latest_records`).
   - Strictly enforce the **Function Size & Complexity Budgets** in Section 4: target **15–35 lines** (hard max **≤ 70 lines**, **≤ 50 statements**), **McCabe cyclomatic complexity < 10** (`C901`), **≤ 9 branches** (`PLR0912`), **≤ 6 returns** (`PLR0911`), **control-flow nesting depth ≤ 3** (`elif`-aware), and **loop nesting depth ≤ 2** (never write 3+ level nested loops).
   - **Zero Magic Numbers & Strings**: Every threshold, decay rate, weight, multiplier, or status code must be exposed as a function argument with an explicit default value and explanatory comment, or defined as a documented module-level constant.
3. **Batch Column Projections via `.withColumns()`**:
   - Never mutate a DataFrame reference repeatedly with `.withColumn()`. Construct a declarative dictionary `dict[str, Column]` and apply `.withColumns(col_dict)` in a single Catalyst projection.
4. **Declarative Composition via `.transform()` and `functools.reduce`**:
   - Chain atomic `DataFrame -> DataFrame` functions using `.transform()` or `functools.reduce` over a tuple of transformation functions.
5. **Immutable Domain Configurations & Pydantic Dataclasses**:
   - Prefer Pydantic dataclasses (`from pydantic.dataclasses import dataclass`) over standard library dataclasses for domain configs, outcomes, and records to ensure runtime validation, type coercion, and strict immutability (`frozen=True`).
6. **Refactor Complex Logical Operations (Palantir Style Guide)**:
   - In `.filter()` and `F.when()`, avoid inline logic with more than 3 expressions. Group complex boolean logic into descriptive named boolean `Column` variables. Eliminates parenthesis soup and redundant sub-conditions.
7. **Limit Chaining of Expressions & Isolate Contexts (Palantir Style Guide)**:
   - Avoid chaining operations of different types or contexts (`.select`, `.filter`, `.withColumns`, `.join`) in one monolithic multi-line expression. Isolate into sequential steps: 1: select & filter; 2: withColumns; 3: joins; 4: final select contract. Limit chains to at most 3–5 operations per logical concern. Never use `\` for line breaks; assign intermediate DataFrames to descriptive variable names.
8. **OOP & Design Principles (Dependency Injection, Composition & Prototypes)**:
   - **Dependency Injection over Singletons**: Pass collaborating services, connection pools, token providers, clocks, and configs explicitly via constructor or function parameters instead of relying on global singletons or ambient module-level state.
   - **Composition over Inheritance**: Always prefer composition (`typing.Protocol` interfaces, composite delegates) over class inheritance hierarchies. Inherit only when extending standard framework classes (e.g. `PythonModel`, `StreamingQueryListener`).
   - **Prototypes over Factory Methods**: Prefer prototype cloning/copying (`dataclasses.replace`, `.clone()`, prototype instances) over complex factory classes/methods when generating configured variants of objects.
   - **Factory Method Discipline**: Restrict factory methods to cases with legitimate polymorphic dispatch based on runtime configuration strings or deserialization of dynamic payloads.
   - **Small Methods & Properties**: Keep methods and properties small (ideally 5–25 lines) with single logical responsibility. Properties must be fast, side-effect-free accessors.

---

## 2. Two-Tier Functional Architecture: `Column` Functions + `DataFrame` Functions

### Tier 1: Pure `Column -> Column` Expression Builders
Encapsulate domain formulas, string normalizations, and conditional classifications as pure functions returning `pyspark.sql.Column`:

```python
from pyspark.sql import Column, functions as F

def trim_upper(col_name: str) -> Column:
    """Normalize a string column by trimming whitespace and converting to uppercase."""
    return F.upper(F.trim(F.col(col_name)))

def safe_ratio(numerator: Column, denominator: Column, scale: int = 4) -> Column:
    """Compute a division ratio safely guarding against zero or null denominators."""
    is_valid_denom = denominator.isNotNull() & (denominator > F.lit(0))
    return F.when(is_valid_denom, F.round(numerator / denominator, scale)).otherwise(F.lit(0.0))
```

### Tier 2: Atomic `DataFrame -> DataFrame` Step Functions
Use Tier 1 `Column` builders inside focused `DataFrame` step functions using `.withColumns()`:

```python
from functools import reduce
from typing import Callable
from pyspark.sql import DataFrame

TransformStep = Callable[[DataFrame], DataFrame]

def run_pipeline_steps(df: DataFrame, *steps: TransformStep) -> DataFrame:
    """Sequentially apply a pipeline of pure DataFrame transformation functions."""
    return reduce(lambda acc, step: acc.transform(step), steps, df)
```

---

## 3. Eliminating Loops over DataFrames

Never iterate over `df.columns` with a `for` loop that reassigns `df = df.withColumn(...)`. Instead:
- Use `df.withColumns({col_name: expr(col_name) for col_name in target_cols})` for adding/updating columns.
- Use `df.select(*[F.col(c).alias(c, metadata=...) for c in df.columns])` for single-pass schema/metadata projection.
- Use Spark SQL Higher-Order Functions (`F.transform`, `F.filter`, `F.exists`, `F.aggregate`) for array column manipulation.

---

## 4. Function Size, Complexity Budgets & Decomposition Patterns

Overly long or deeply branched functions obscure intent, hide edge-case bugs, and resist targeted unit testing. Every Python and PySpark function MUST stay within these mechanically enforced budgets:

| Metric | Target | Hard Ceiling | Automated Enforcement |
| :--- | :---: | :---: | :--- |
| **Physical lines per function** | 15–35 lines (methods: 5–25) | **≤ 70 lines** | `scripts/check_function_complexity.py` |
| **AST statements per function** | ≤ 25 | **≤ 50** | Ruff `PLR0915` (`max-statements = 50`) |
| **McCabe cyclomatic complexity** | ≤ 6 | **< 10 (≤ 9)** | Ruff `C901` (`max-complexity = 9`) & AST hook |
| **Branches per function** | ≤ 5 | **≤ 9** | Ruff `PLR0912` (`max-branches = 9`) |
| **Return statements per function** | 1–3 | **≤ 6** | Ruff `PLR0911` (`max-returns = 6`) |
| **Control-flow nesting depth (`elif`-aware)** | ≤ 2 | **≤ 3** | `scripts/check_function_complexity.py` |
| **Loop nesting depth (`for`/`while`)** | ≤ 1 | **≤ 2** | `scripts/check_function_complexity.py` |
| **Module / file length** | ≤ 200 lines | **≤ 250–300 lines** | Code review (`REVIEW_STANDARDS.md` PY-4) |

### Decomposition Patterns

1. **Thin Orchestrator + Named Phase Helpers** (pipelines, entrypoints, multi-step workflows):
   Keep the top-level orchestrator to 20–35 lines so it reads top-to-bottom like a table of contents, delegating each cohesive phase to a focused private helper:
   ```python
   def run_bootstrap_catalog_and_backfill(spark: SparkSession, config: RecommenderProjectConfig) -> dict[str, int]:
       """Execute DDL bootstrap, dimension loads, thumbnail sync, and non-destructive event backfill."""
       _execute_catalog_ddls(spark, config)
       products, users = _load_dimension_tables(spark, config)
       studio_copied, fallback_written = _sync_thumbnails_if_enabled(products, config)
       events_count = _backfill_historical_events(spark, config, users, products)
       return {
           "products_count": len(products),
           "users_count": len(users),
           "events_count": events_count,
           "studio_images_copied": studio_copied,
           "fallback_images_written": fallback_written,
       }
   ```
2. **Guard Clauses & Early Returns (Flatten Nesting)**:
   Validate preconditions and handle empty/skip paths immediately at the top of the function to keep the happy path unindented:
   ```python
   # BAD: 4-level arrow code
   def sync_item(item: dict | None, enabled: bool) -> int:
       if enabled:
           if item is not None:
               if item.get("active"):
                   return _write(item)
       return 0

   # GOOD: flat fail-fast guards
   def sync_item(item: dict | None, enabled: bool) -> int:
       if not enabled or item is None or not item.get("active"):
           return 0
       return _write(item)
   ```
3. **Declarative Dispatch Maps over Long `if/elif` Chains**:
   Replace > 3-branch `if/elif` dispatchers with a typed dictionary (`dict[str, Callable[..., T]]`) or Spark `F.create_map` / `F.element_at`.
4. **Bundle Cohesive Parameters into Frozen Pydantic Dataclasses**:
   When a function requires more than 5–6 related parameters (paths, thresholds, window sizes), group them into a frozen Pydantic dataclass instead of threading loose arguments through helper chains.
5. **Pure Core vs. Thin I/O Shell (Without Over-Fragmenting)**:
   Extract pure domain transformations away from I/O, retries, and logging so each helper is independently unit-testable. Do **not** over-fragment into trivial 1–2 line single-use wrappers that merely obscure control flow without introducing a clear domain concept or reuse boundary.

### Verification Commands
```bash
uv run ruff check src/python src/apps scripts tests
uv run python scripts/check_function_complexity.py src/python src/apps scripts
```
