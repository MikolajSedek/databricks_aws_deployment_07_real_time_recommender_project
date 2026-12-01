---
name: pyspark-style-guide
description: "Authoritative skill and coding standards for writing idiomatic, performant, and testable PySpark code on Databricks Lakehouse, combining the Palantir PySpark Style Guide and Mikołaj Sędek's Lakehouse PySpark engineering principles."
compatibility: "PySpark (>= 3.4, >= 4.0), Databricks Runtime (>= 15.4 LTS, >= 16.x)"
metadata:
  version: "2.3.0"
category: Data Engineering
tags:
  - pyspark
  - palantir-style-guide
  - functional-pyspark
  - withColumns
  - databricks
  - catalyst-optimizer
---

# PySpark Lakehouse Style Guide (v2.3)

This skill is the authoritative engineering reference for authoring, reviewing, and refactoring PySpark code on the Databricks Lakehouse. It synthesizes the complete **Palantir Foundry PySpark Style Guide** (`https://www.palantir.com/docs/foundry/transforms-python-spark/pyspark-style-guide`) and **Mikołaj Sędek's Functional PySpark Architecture** (*"How to write really good PySpark code"*, `https://medium.com/@mikoajsdek/how-to-write-really-good-pyspark-code-ca2e8781952d`).

---

## 1. The Ten Commandments of Production PySpark

1. **Never Chain Multiple `.withColumn()` Calls — Always Use `.withColumns({...})`**:
   - Every `.withColumn()` call appends a new `Project` node to Spark's Catalyst unresolved logical plan. Chaining `.withColumn()` (or calling it inside a `for` loop) causes quadratic plan analysis overhead and driver `StackOverflowError`s.
   - Group all column derivations into a dictionary `dict[str, Column]` and apply them in a **single projection** via `df.withColumns(column_map)`.
2. **Operate on `Column` Objects First, Attach to `DataFrame` Last**:
   - Define `Column` expressions and pure helper functions (`Column -> Column`) first. Compose complex expressions at the `Column` level, and attach them to the `DataFrame` at the end via `.withColumns()` or `.select()`.
3. **Limit Method Chaining & Isolate Contexts (Max 3–5 Chained Calls)**:
   - Never mix heterogeneous operations (filtering + column creation + multi-table joins + dropping) in one giant 15-line method chain.
   - Keep chains to **at most 3–5 statements** of a single logical concern, or decompose into atomic pure helper functions composed via `.transform()` or `functools.reduce`.
4. **Explicit `StructType` Contracts & Explicit Nullability**:
   - Declare `StructField(name, DataType, nullable=False/True)` explicitly on all schemas:
     - Primary / business keys, surrogate hash keys (`hk_*`, `sk_*`), foreign keys, and mandatory audit timestamps (`_ldts`, `_rsrc`, `updated_at`) MUST be `nullable=False`.
     - Optional descriptive attributes or left-joined nullable metrics should explicitly declare `nullable=True`.
5. **Use `select()` as an Explicit Schema Contract**:
   - Place a clean `.select(...)` at the end of a transformation to explicitly define the output schema contract and column order rather than relying on sprawling `.drop()` or `.withColumnRenamed()` chains.
6. **Decompose Complex Logical Conditions (Max 3 Conditions Inline)**:
   - Never write deeply nested boolean expressions inside `.filter(...)` or `F.when(...)`. Extract sub-predicates into named `Column` variables or `Column -> Column` helper functions.
7. **Strict Join Discipline**:
   - Always specify `how="..."` explicitly (`how="inner"`, `how="left"`).
   - Never use `how="right"` — swap DataFrame order and use `how="left"`.
   - Trim/project right-side DataFrames before joining or use `.alias()` to prevent duplicate column collisions.
   - Never mask a join explosion with `.dropDuplicates()` or `.distinct()`.
8. **Explicit Window Frames & Null Ordering**:
   - Always specify explicit window ordering (`F.col(...).asc_nulls_last()` / `desc_nulls_last()`) and explicit frame bounds (`rowsBetween`) for rolling/cumulative windows. Never use an empty `Window.partitionBy()`.
9. **Zero Driver-Side Collects or Python UDFs in ETL**:
   - Never call `.collect()`, `.first()`, `.head()`, `.take()`, or `.show()` inside pipeline transformations.
   - Avoid Python UDFs in favor of native `pyspark.sql.functions` and Higher-Order Functions (`F.transform`, `F.filter`, `F.aggregate`).
10. **Strict Module Length, Parameter & Function Complexity Budgets (Mechanically Enforced)**:
     - **Module length**: Target the **100–500 line** sweet spot; treat **1,000 lines** (Pylint `max-module-lines`) as the warning threshold to split mixed responsibilities into a package/submodules. **Cohesion beats line count** — never fragment a single cohesive transformation/state-machine module arbitrarily into tiny files.
     - **Function parameters**: Target **0–3 parameters** (warning threshold **> 5 parameters**, Pylint `max-args` / Ruff `PLR0913`). Bundle related settings into frozen `@dataclass(frozen=True)` / `NamedTuple` configs, and enforce keyword-only arguments with `*` when a configuration or data-science API genuinely needs multiple optional settings.
     - **Function size & complexity**: Target **15–35 lines** per function, **≤ 50 statements** (`PLR0915`), **McCabe cyclomatic complexity < 10** (`C901`, `max-complexity = 9`), **cognitive complexity ≤ 15** (`complexipy`), **≤ 9 branches** (`PLR0912`), and **≤ 6 returns** (`PLR0911`).
     - Keep pipeline entrypoints/orchestrators thin (20–35 lines), delegating multi-step DataFrame work to composable Tier-1 (`Column -> Column`) and Tier-2 (`DataFrame -> DataFrame`) steps via `.transform()`. Flatten conditionals with guard clauses and replace long `if/elif` chains with dispatch maps or `F.create_map`.
     - Avoid magic numbers and strings; parameterize all thresholds, weights, and multipliers with defaults and comments, bundling cohesive config parameters into frozen Pydantic dataclasses.
     - Enforced in pre-commit and CI by `ruff check` (`C901`, `PLR0911`, `PLR0912`, `PLR0913`, `PLR0915`), `complexipy` (`--max-complexity-allowed 15`), and Pylint `C0302` (`--enable=too-many-lines --max-module-lines=1000`).

---

## 2. `.withColumns()` vs. Chained `.withColumn()` (Mikołaj Sędek Pattern)

### Anti-Pattern (BAD — Multiple Catalyst `Project` Nodes & Loops)
```python
# BAD: 6 separate Catalyst Project nodes!
df = (
    df.withColumn("user_id", F.upper(F.trim(F.col("user_id"))))
    .withColumn("email", F.lower(F.trim(F.col("email"))))
    .withColumn("first_name", F.initcap(F.trim(F.col("first_name"))))
    .withColumn("last_name", F.initcap(F.trim(F.col("last_name"))))
    .withColumn("country_code", F.upper(F.trim(F.col("country_code"))))
    .withColumn("loyalty_tier", F.upper(F.trim(F.col("loyalty_tier"))))
)

# BAD: .withColumn inside a for-loop!
for col_name in df.columns:
    df = df.withColumn(col_name, F.col(col_name).alias(col_name, metadata={"comment": desc}))
```

### Best Practice (GOOD — Single `.withColumns()` Dictionary Projection)
```python
from pyspark.sql import Column, DataFrame, functions as F

def norm_upper_col(col_name: str) -> Column:
    """Return a trimmed, uppercase Column expression."""
    return F.upper(F.trim(F.col(col_name)))

def norm_lower_col(col_name: str) -> Column:
    """Return a trimmed, lowercase Column expression."""
    return F.lower(F.trim(F.col(col_name)))

def norm_title_col(col_name: str) -> Column:
    """Return a trimmed, title-case Column expression."""
    return F.initcap(F.trim(F.col(col_name)))

def standardize_user_columns(df: DataFrame) -> DataFrame:
    """Normalize all user string attributes in a single Catalyst projection."""
    return df.withColumns(
        {
            "user_id": norm_upper_col("user_id"),
            "email": norm_lower_col("email"),
            "first_name": norm_title_col("first_name"),
            "last_name": norm_title_col("last_name"),
            "country_code": norm_upper_col("country_code"),
            "loyalty_tier": norm_upper_col("loyalty_tier"),
        }
    )

def attach_column_descriptions(df: DataFrame, descriptions: dict[str, str]) -> DataFrame:
    """Attach Unity Catalog comments to all columns in a single .select() projection."""
    return df.select(
        *[
            F.col(c).alias(c, metadata={"comment": descriptions[c]})
            if c in descriptions
            else F.col(c)
            for c in df.columns
        ]
    )
```

---

## 3. Two-Tier Functional Architecture: Column vs. DataFrame

Group transformations into two distinct conceptual tiers:

1. **Tier 1 — `Column -> Column` Builders**: Pure expressions that encapsulate business logic, math formulas, string formatting, or conditional classifications. They have zero dependencies on a specific DataFrame schema and are trivially unit-tested.
2. **Tier 2 — `DataFrame -> DataFrame` Step Functions**: Pure transformation steps that consume and return a `DataFrame`. They apply Tier 1 expressions via `.withColumns()` or `.select()`, and filter rows.

```python
# Tier 1: Pure Column expressions
def calc_net_revenue_col(gross_col: str, discount_col: str) -> Column:
    """Compute net revenue after deducting discount amount."""
    return F.round(F.col(gross_col) - F.coalesce(F.col(discount_col), F.lit(0.0)), 2)

def is_churn_candidate_col(days_since_last_order_col: str, max_inactivity_days: int = 90) -> Column:
    """Flag customer as churn candidate when inactive beyond threshold."""
    return (F.col(days_since_last_order_col) >= F.lit(max_inactivity_days)).cast("integer")

# Tier 2: DataFrame step function
def derive_order_financial_metrics(df: DataFrame) -> DataFrame:
    """Derive financial metrics and churn indicators across orders."""
    return df.withColumns(
        {
            "net_revenue": calc_net_revenue_col("gross_amount", "discount_amount"),
            "is_churn_candidate": is_churn_candidate_col("days_since_last_order"),
        }
    )
```

---

## 4. Pipeline Composition via `.transform()`

Chain Tier 2 step functions linearly using PySpark's native `.transform()` method instead of nesting function calls `f(g(h(df)))`:

```python
def filter_non_empty_user_keys(df: DataFrame) -> DataFrame:
    """Filter out rows missing essential user identifier."""
    return df.filter(F.col("user_id").isNotNull() & (F.trim(F.col("user_id")) != F.lit("")))

def deduplicate_users_by_latest_update(df: DataFrame) -> DataFrame:
    """Deduplicate users keeping the latest updated_at record per user_id."""
    from pyspark.sql.window import Window
    window_spec = Window.partitionBy("user_id").orderBy(F.col("updated_at").desc_nulls_last())
    return (
        df.withColumns({"_row_num": F.row_number().over(window_spec)})
        .filter(F.col("_row_num") == F.lit(1))
        .drop("_row_num")
    )

def clean_users_df(df: DataFrame) -> DataFrame:
    """Execute the complete user cleaning pipeline via composable atomic steps."""
    return (
        df.transform(filter_non_empty_user_keys)
        .transform(standardize_user_columns)
        .transform(deduplicate_users_by_latest_update)
        .transform(attach_column_descriptions)
    )
```

---

## 5. Refactoring Complex Logical Operations (Palantir Style Guide)

Avoid inlining more than 3 boolean sub-expressions inside `.filter()` or `F.when()`. Break complex predicates into descriptive, named boolean `Column` variables. This eliminates parenthesis soup, surfaces intent, and avoids repeating sub-conditions across branches:

```python
# BAD: Unreadable nested boolean expression with duplicated sub-conditions
df = df.filter(
    (
        (F.col("status") == F.lit("ACTIVE"))
        & (F.col("country").isin("US", "CA"))
        & (F.col("score") > F.lit(0.75))
    )
    | (
        (F.col("status") == F.lit("ACTIVE"))
        & (F.col("is_internal") == F.lit(True))
    )
)

# GOOD: Factor into named boolean Column variables and combine cleanly
is_active = F.col("status") == F.lit("ACTIVE")
is_qualifying_geo = F.col("country").isin("US", "CA") & (F.col("score") > F.lit(0.75))
is_internal = F.col("is_internal") == F.lit(True)

df = df.filter(is_active & (is_qualifying_geo | is_internal))
```

---

## 6. Limiting Chaining of Expressions & Isolating Contexts (Palantir Style Guide)

Avoid chaining heterogeneous operations (`.select`, `.filter`, `.withColumns`, `.join`) in one long multi-line expression. Isolate operations into distinct, sequential steps by logical concern:

1. **Step 1: Input selection & filtering**: Prune unnecessary columns and rows early.
2. **Step 2: Derivations & calculations**: Apply `.withColumns({...})` transformations.
3. **Step 3: Joins & lookups**: Enrich with broadcast dimensions or lookup tables.
4. **Step 4: Final output contract**: Project the final schema order with `.select(...)`.

```python
# BAD: Monolithic 12-line chain mixing filtering, withColumns, joins, and select
scored_df = (
    events_df.filter(F.col("event_type") == "PURCHASE")
    .withColumns({"event_weight": F.lit(1.0)})
    .join(products_df, on="product_id", how="inner")
    .join(users_df, on="user_id", how="left")
    .withColumns({"adjusted_score": F.col("event_weight") * F.col("user_multiplier")})
    .select("user_id", "product_id", "adjusted_score")
)

# GOOD: Contexts isolated into sequential steps with clear DataFrame variable names
purchase_events_df = events_df.filter(F.col("event_type") == "PURCHASE").withColumns(
    {"event_weight": F.lit(1.0)}
)

joined_df = (
    purchase_events_df.join(products_df, on="product_id", how="inner")
    .join(users_df, on="user_id", how="left")
)

scored_df = joined_df.withColumns(
    {"adjusted_score": F.col("event_weight") * F.col("user_multiplier")}
)

final_df = scored_df.select("user_id", "product_id", "adjusted_score")
```

Rules:
- Never use backslashes (`\`) for line continuations; wrap multi-line expressions in parentheses.
- Keep individual method chains to $\le 3\text{--}5$ operations per logical concern.
- Assign intermediate DataFrames to descriptive variable names (`filtered_df`, `joined_df`, `scored_df`).
- Extract longer transformation sequences into composable step functions via `.transform()`.

---

## 7. Explicit Schema Contracts & `StructType` Nullability

1. **Mandatory vs. Nullable Fields in `StructType`**:
   - Primary keys, foreign keys, timestamps, and core measures must specify `nullable=False`.
   - Optional attributes (e.g., `subcategory`, `page_url`) may specify `nullable=True`.
2. **Typed Null Placeholders**:
   - When creating an empty column to satisfy a schema contract, always use `F.lit(None).cast("string")` (or appropriate type), never `F.lit("")` or `F.lit("NA")`.
3. **Final `select()` Schema Contract**:
   - Place simple column names first, followed by aliased or cast expressions on separate lines. Never embed `.when()` conditionals inside `.select()` — compute them in `.withColumns()` first.

---

## 8. Code Review Checklist (Validation Gate)

Before approving any PySpark module, verify:
- [ ] **Zero chained `.withColumn()` calls**: Are all multi-column additions/modifications wrapped in `.withColumns({...})`?
- [ ] **Zero `for` loops mutating a DataFrame**: Are column loops replaced with `.select(*[...])` list comprehensions or `.withColumns({...})` dictionary comprehensions?
- [ ] **Short transformation chains**: Is every method chain $\le 3\text{--}5$ operations, separated by logical concern (filter vs. compute vs. join vs. select)?
- [ ] **`Column`-level helper functions**: Are reusable calculations written as `Column -> Column` functions rather than `DataFrame -> DataFrame` wrappers?
- [ ] **Named boolean predicates**: Are complex `.filter()` and `F.when()` expressions factored into named `Column` variables?
- [ ] **Explicit `how=` on all `.join()` calls**: Are all joins using explicit `how="inner"` or `how="left"`, with zero right joins?
- [ ] **Module length, parameters & function complexity limits**: Is every module in the **100–500 line** sweet spot (or cohesively justified under the **1,000-line** Pylint `C0302` warning ceiling), every function at **0–3 parameters** (**≤ 5** `PLR0913` ceiling; related args bundled into frozen `@dataclass`/`NamedTuple` or keyword-only `*`), **≤ 50 statements** (`PLR0915`), **$\text{CC} < 10$** (`C901`), and **cognitive complexity ≤ 15** (`complexipy`) — verified by `ruff check`, `complexipy`, and Pylint `C0302`?
