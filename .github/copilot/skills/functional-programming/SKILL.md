---
name: functional-programming
description: "Authoritative skill for writing clean, testable, and maintainable Python and PySpark code using functional programming principles: pure functions, Column-first composition, .withColumns() projections, functools.reduce pipelines, and immutable configs."
compatibility: "Python (>= 3.10), PySpark (>= 3.4, >= 4.0)"
metadata:
  version: "2.4.0"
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

# Functional Programming for Python & PySpark Data Engineering (v2.4)

This skill defines functional programming (FP) patterns and clean object-oriented design for Python and PySpark Lakehouse engineering, grounded in **Mikołaj Sędek's Functional PySpark methodology** and the **Palantir PySpark Style Guide**.

---

## 1. Core Principles in Python & PySpark

1. **Pure Transformation Functions (`DataFrame -> DataFrame` and `Column -> Column`)**:
   - Every transformation function is a pure mathematical mapping from input to output with zero side effects, zero global state, and zero I/O calls.
2. **Atomic Responsibility (Micro-Transformations)**:
   - Break large transformations into small, composable functions where each function performs a **single logical operation** (e.g., `filter_valid_users`, `standardize_user_attributes`, `deduplicate_latest_records`).
   - Strictly enforce the **Module Length, Function Size, Parameter & Complexity Budgets** in Section 4: module sweet spot **100–500 lines** (warning threshold **1,000 lines**, cohesion beats line count), function target **15–35 lines** (hard max **≤ 70 lines**, **≤ 50 statements**), **0–3 parameters** sweet spot (**≤ 5 parameters** ceiling, `PLR0913`), **McCabe cyclomatic complexity < 10** (`C901`), **≤ 9 branches** (`PLR0912`), **≤ 6 returns** (`PLR0911`), **control-flow nesting depth ≤ 3** (`elif`-aware), and **loop nesting depth ≤ 2** (never write 3+ level nested loops).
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

## 4. Module Length, Function Size, Parameters & Complexity Budgets

Overly long modules, bloated parameter lists, or deeply branched functions obscure intent, hide edge-case bugs, and resist targeted unit testing. Every Python and PySpark module and function MUST follow these budgets:

| Metric | Sweet Spot / Target | Warning / Hard Ceiling | Automated Enforcement |
| :--- | :---: | :---: | :--- |
| **Module / file length** | **100–500 lines** | **≤ 1,000 lines** (Pylint `max-module-lines`; cohesion beats line count) | Pylint `C0302` (`--enable=too-many-lines --max-module-lines=1000`) |
| **Function parameters** | **0–3 parameters** | **≤ 5 parameters** (Pylint `max-args` / Ruff `PLR0913`) | Ruff `PLR0913` (`max-args = 5`) |
| **AST statements per function** | ≤ 25 | **≤ 50** | Ruff `PLR0915` (`max-statements = 50`) |
| **McCabe cyclomatic complexity** | ≤ 6 | **< 10 (≤ 9)** | Ruff `C901` (`max-complexity = 9`) |
| **Cognitive complexity** | ≤ 10 | **≤ 15** | `complexipy` (`--max-complexity-allowed 15`) |
| **Branches per function** | ≤ 5 | **≤ 9** | Ruff `PLR0912` (`max-branches = 9`) |
| **Return statements per function** | 1–3 | **≤ 6** | Ruff `PLR0911` (`max-returns = 6`) |

### Python Module Length Guidelines
- **Sweet spot (100–500 lines)**: Small enough to hold in your head at once and easy to navigate without excessive scrolling.
- **Warning threshold (1,000 lines)**: Pylint's default `max-module-lines` limit is 1,000. Once a file crosses this mark, it typically contains multiple unrelated responsibilities that should be split into a package or focused sibling modules (e.g., separating config/schemas, pure domain logic, and I/O transport).
- **When to ignore the limit (Cohesion beats line count)**: A 1,200-line module doing one well-defined job (e.g., a single parser or state machine) is better than six fragmented 200-line files that force you to jump back and forth to follow the logic (as in Python's standard library). When justified, document the cohesion rationale and opt out explicitly on line 1 (`# pylint: disable=too-many-lines`).

### Python Function Parameter Guidelines
- **Sweet spot (0–3 parameters)**: Functions with three or fewer arguments are easy to read, remember, and unit test.
- **Warning threshold (> 5 parameters)**: Both Pylint (`max-args`) and Ruff (`PLR0913`) flag functions with more than 5 arguments by default.
- **How to fix too many parameters**:
  1. **Group related data**: If you pass `host`, `port`, `user`, and `password` (or simulation/ranking/sink settings) together, bundle them into a frozen `@dataclass(frozen=True)` (preferring Pydantic dataclasses when validation is helpful) or `NamedTuple`.
  2. **Use keyword-only arguments (`*`)**: If a function genuinely needs many optional settings (common in configuration or data-science APIs), enforce keyword-only arguments with `*` so callers cannot pass error-prone positional argument lists:
     ```python
     # BAD: 7 positional parameters — impossible to read at call sites
     def connect_db(host: str, port: int, user: str, password: str, database: str, sslmode: str, timeout: int) -> None: ...

     # GOOD (Option 1 — group related data into a frozen dataclass / NamedTuple):
     @dataclass(frozen=True)
     class DatabaseConnectionConfig:
         host: str
         port: int = 5432
         user: str = "app"
         database: str = "databricks_postgres"
         sslmode: str = "verify-full"
         timeout_seconds: int = 30

     def connect_db(config: DatabaseConnectionConfig, *, token_provider: Callable[[], str]) -> None: ...

     # GOOD (Option 2 — enforce keyword-only arguments with `*` for optional config APIs):
     def fit_ranker(
         train_df: DataFrame,
         *,
         learning_rate: float = 0.05,
         num_leaves: int = 31,
         min_child_samples: int = 20,
     ) -> Any: ...
     ```

### Decomposition Patterns

1. **Thin Orchestrator + Named Phase Helpers** (pipelines, entrypoints, multi-step workflows):
   Keep the top-level orchestrator to 20–35 lines so it reads top-to-bottom like a table of contents, delegating each cohesive phase to a focused private helper:
   ```python
   def run_bootstrap_catalog_and_backfill(
       spark: SparkSession,
       config: RecommenderProjectConfig,
       options: BackfillRunOptions | None = None,
   ) -> dict[str, int]:
       """Execute DDL bootstrap, dimension loads, thumbnail sync, and non-destructive event backfill."""
       resolved = options or BackfillRunOptions()
       _execute_catalog_ddls(spark, config)
       products, users = _load_dimension_tables(spark, config)
       studio_copied, fallback_written = _sync_thumbnails_if_enabled(products, config, resolved)
       events_count = _backfill_historical_events(spark, config, users, products, resolved)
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
4. **Bundle Cohesive Parameters into Frozen Dataclasses / `NamedTuple`s (and `*` for Optional APIs)**:
   Keep function signatures in the **0–3 parameter** sweet spot (**≤ 5** ceiling) by bundling related settings into frozen Pydantic dataclasses or `NamedTuple`s, and using keyword-only `*` when optional settings remain.
5. **Pure Core vs. Thin I/O Shell (Without Over-Fragmenting)**:
   Extract pure domain transformations away from I/O, retries, and logging so each helper is independently unit-testable. Do **not** over-fragment into trivial 1–2 line single-use wrappers that merely obscure control flow without introducing a clear domain concept or reuse boundary.

### Verification Commands
```bash
uv run ruff check src/python src/apps scripts tests
uv run complexipy --max-complexity-allowed 15 --failed src/python src/apps scripts
uv run pylint --recursive=y --disable=all --enable=too-many-lines --max-module-lines=1000 --score=no src/python src/apps scripts
```
