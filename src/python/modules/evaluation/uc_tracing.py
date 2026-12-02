"""Unity Catalog OpenTelemetry trace storage setup and legacy experiment trace migration.

Implements the official Databricks MLflow 3 Unity Catalog tracing and migration patterns:
- https://docs.databricks.com/aws/en/mlflow3/genai/tracing/trace-unity-catalog
- https://docs.databricks.com/aws/en/mlflow3/genai/tracing/migrate-to-uc
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import posixpath
from typing import Any

import mlflow
from loguru import logger
from mlflow.entities.trace_location import UnityCatalog
from pydantic.dataclasses import dataclass


@dataclass(frozen=True)
class TraceMigrationOutcome:
    """Immutable summary of a Unity Catalog trace setup and migration operation."""

    source_experiment_id: str | None
    target_experiment_id: str
    uc_trace_prefix_fqn: str
    migration_method: str
    migrated_trace_count: int
    migrated_trace_ids: tuple[str, ...]


@dataclass(frozen=True)
class UcTraceMigrationConfig:
    """Validated source/target experiment coordinates and options for Unity Catalog trace migration."""

    source_experiment_name: str
    target_experiment_name: str
    catalog_name: str
    schema_name: str
    table_prefix: str
    sql_warehouse_id: str | None = None
    start_time_ms: int | None = None
    force_remigrate: bool = False

    @property
    def prefix_fqn(self) -> str:
        """Return three-level Unity Catalog trace table prefix."""
        return f"{self.catalog_name}.{self.schema_name}.{self.table_prefix}"


@dataclasses.dataclass(frozen=True)
class _TraceMigrationContext:
    """Resolved experiment IDs and prefix metadata shared between SDK migration and replay fallback."""

    source_experiment_name: str
    target_experiment_name: str
    source_exp_id: str
    target_exp_id: str
    prefix_fqn: str
    start_time_ms: int | None = None


def is_databricks_tracking_uri(tracking_uri: str | None = None) -> bool:
    """Return True if the active MLflow tracking URI points to a Databricks workspace."""
    uri = (tracking_uri if tracking_uri is not None else mlflow.get_tracking_uri()).strip().lower()
    return uri == "databricks" or uri.startswith("databricks://")


def _pick_preferred_sql_warehouse_id(warehouses: list[Any]) -> str | None:
    """Select Serverless Starter Warehouse, else any serverless warehouse, else first valid warehouse ID."""
    valid = [wh for wh in warehouses if str(getattr(wh, "id", "") or "").strip()]
    if not valid:
        return None
    for wh in valid:
        if str(getattr(wh, "name", "") or "").strip().lower() == "serverless starter warehouse":
            return str(wh.id).strip()
    for wh in valid:
        if bool(getattr(wh, "enable_serverless_compute", False)):
            return str(wh.id).strip()
    return str(valid[0].id).strip()


def resolve_tracing_sql_warehouse_id(
    sql_warehouse_id: str | None = None,
    *,
    workspace_client: Any | None = None,
) -> str | None:
    """Resolve a SQL Warehouse ID for UC traces from explicit arg, env var, or Databricks SDK discovery."""
    explicit = (sql_warehouse_id or "").strip()
    if explicit:
        return explicit
    env_val = os.environ.get("MLFLOW_TRACING_SQL_WAREHOUSE_ID", "").strip()
    if env_val:
        return env_val
    if workspace_client is None and not is_databricks_tracking_uri():
        return None
    try:
        client = workspace_client
        if client is None:
            from databricks.sdk import WorkspaceClient

            client = WorkspaceClient()
        discovered = _pick_preferred_sql_warehouse_id(list(client.warehouses.list()))
        if discovered:
            logger.info("Auto-discovered SQL Warehouse '{}' for MLflow Unity Catalog tracing.", discovered)
        return discovered
    except Exception as exc:  # noqa: BLE001
        logger.debug("SQL Warehouse auto-discovery for UC tracing unavailable: {}", exc)
        return None


def _ensure_experiment_parent_dir(
    experiment_name: str,
    *,
    workspace_client: Any | None = None,
) -> None:
    """Ensure the parent Databricks workspace folder exists before MLflow creates an experiment."""
    cleaned = experiment_name.strip().rstrip("/")
    if not cleaned.startswith("/"):
        return
    parent_dir = posixpath.dirname(cleaned)
    if parent_dir in {"", "/", "/Shared", "/Users"}:
        return
    if workspace_client is None and not is_databricks_tracking_uri():
        return
    try:
        client = workspace_client
        if client is None:
            from databricks.sdk import WorkspaceClient

            client = WorkspaceClient()
        client.workspace.mkdirs(parent_dir)
        logger.debug("Ensured MLflow experiment parent directory '{}' exists.", parent_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not ensure workspace folder '{}' for experiment '{}': {}", parent_dir, experiment_name, exc
        )


def configure_uc_experiment_tracing(
    experiment_name: str,
    catalog_name: str,
    schema_name: str,
    table_prefix: str,
    sql_warehouse_id: str | None = None,
) -> str:
    """Create or activate an MLflow experiment bound to a Unity Catalog OpenTelemetry trace location.

    When running against a Databricks tracking server, binds `experiment_name` to
    `UnityCatalog(catalog_name=catalog_name, schema_name=schema_name, table_prefix=table_prefix)`
    so all spans are persisted in `<table_prefix>_otel_spans`, `<table_prefix>_otel_logs`,
    `<table_prefix>_otel_annotations`, and `<table_prefix>_otel_metrics`. On local SQLite/file
    tracking URIs, activates the experiment without a UC location binding.
    """
    resolved_wh = resolve_tracing_sql_warehouse_id(sql_warehouse_id)
    if resolved_wh and not os.environ.get("MLFLOW_TRACING_SQL_WAREHOUSE_ID"):
        os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = resolved_wh

    _ensure_experiment_parent_dir(experiment_name)

    if is_databricks_tracking_uri():
        uc_location = UnityCatalog(
            catalog_name=catalog_name,
            schema_name=schema_name,
            table_prefix=table_prefix,
        )
        try:
            exp = mlflow.set_experiment(experiment_name=experiment_name, trace_location=uc_location)
            logger.info(
                "Bound MLflow experiment '{}' (id={}) to UC trace location '{}.{}.{}'.",
                experiment_name,
                exp.experiment_id,
                catalog_name,
                schema_name,
                table_prefix,
            )
            return str(exp.experiment_id)
        except Exception as exc:
            logger.warning(
                "Failed to bind Unity Catalog trace location {}.{}.{} for experiment '{}'; "
                "falling back to standard experiment activation: {}",
                catalog_name,
                schema_name,
                table_prefix,
                experiment_name,
                exc,
            )

    exp = mlflow.set_experiment(experiment_name=experiment_name)
    logger.info("Activated MLflow experiment '{}' (id={}).", experiment_name, exp.experiment_id)
    return str(exp.experiment_id)


def _replay_single_child_span(child_data: Any) -> None:
    """Replay one child span's name, type, inputs, and outputs inside an active parent span."""
    with mlflow.start_span(
        name=str(getattr(child_data, "name", "migrated_child_span")),
        span_type=str(getattr(child_data, "span_type", "UNKNOWN")),
    ) as child_span:
        if getattr(child_data, "inputs", None) is not None:
            child_span.set_inputs(child_data.inputs)
        if getattr(child_data, "outputs", None) is not None:
            child_span.set_outputs(child_data.outputs)


def _replay_trace_spans(source_trace: Any, source_experiment_id: str) -> str | None:
    """Replay a legacy experiment trace's root and child spans into the active UC-bound experiment."""
    spans = list(getattr(getattr(source_trace, "data", None), "spans", []) or [])
    if not spans:
        return None

    info = getattr(source_trace, "info", None)
    src_trace_id = str(getattr(info, "trace_id", "unknown_trace"))
    root_span_data = next((s for s in spans if getattr(s, "parent_id", None) is None), spans[0])
    child_spans_data = [s for s in spans if s is not root_span_data]

    with mlflow.start_span(
        name=str(getattr(root_span_data, "name", "migrated_root_span")),
        span_type=str(getattr(root_span_data, "span_type", "CHAIN")),
    ) as root_span:
        root_span.set_inputs(getattr(root_span_data, "inputs", None) or {"migrated_from_trace_id": src_trace_id})
        root_span.set_attributes(
            {
                "migrated_from_trace_id": src_trace_id,
                "migrated_from_experiment_id": source_experiment_id,
            }
        )
        for child_data in child_spans_data:
            _replay_single_child_span(child_data)
        root_span.set_outputs(getattr(root_span_data, "outputs", None) or {"status": "migrated_to_uc"})

    return mlflow.get_last_active_trace_id()


def _try_databricks_sdk_trace_migration(ctx: _TraceMigrationContext) -> TraceMigrationOutcome | None:
    """Attempt native server-side trace migration via `databricks.migrations`, returning None to fall back to replay."""
    try:
        dbx_mod = importlib.import_module("databricks.migrations.migrate_traces_to_uc")
        kwargs: dict[str, Any] = {
            "source_experiment_id": ctx.source_exp_id,
            "target_experiment_id": ctx.target_exp_id,
        }
        if ctx.start_time_ms is not None:
            kwargs["start_time_ms"] = ctx.start_time_ms
        dbx_mod.run(**kwargs)
        mlflow.set_experiment_tags(
            {
                "migrated_from_experiment_id": ctx.source_exp_id,
                "uc_trace_prefix_fqn": ctx.prefix_fqn,
            }
        )
        logger.info(
            "Migrated traces via databricks.migrations SDK from experiment '{}' ({}) -> '{}' ({}).",
            ctx.source_experiment_name,
            ctx.source_exp_id,
            ctx.target_experiment_name,
            ctx.target_exp_id,
        )
        return TraceMigrationOutcome(
            source_experiment_id=ctx.source_exp_id,
            target_experiment_id=ctx.target_exp_id,
            uc_trace_prefix_fqn=ctx.prefix_fqn,
            migration_method="databricks_migrations_sdk",
            migrated_trace_count=0,
            migrated_trace_ids=(),
        )
    except ModuleNotFoundError:
        logger.info(
            "databricks.migrations SDK is not installed; falling back to MLflow trace replay for '{}' -> '{}'.",
            ctx.source_experiment_name,
            ctx.target_experiment_name,
        )
    except Exception as exc:
        logger.warning(
            "databricks.migrations.migrate_traces_to_uc failed for '{}' -> '{}'; falling back to trace replay: {}",
            ctx.source_experiment_name,
            ctx.target_experiment_name,
            exc,
        )
    return None


def _replay_experiment_traces_to_target(ctx: _TraceMigrationContext) -> TraceMigrationOutcome:
    """Query source experiment traces via MLflow API and replay each span tree into the active UC experiment."""
    filter_str = f"trace.timestamp_ms >= {ctx.start_time_ms}" if ctx.start_time_ms is not None else None
    source_traces = mlflow.search_traces(
        locations=[ctx.source_exp_id],
        filter_string=filter_str,
        return_type="list",
        include_spans=True,
    )
    migrated_ids = [
        new_id
        for src_trace in source_traces
        if (new_id := _replay_trace_spans(src_trace, ctx.source_exp_id)) is not None
    ]

    if hasattr(mlflow, "flush_trace_async_logging"):
        mlflow.flush_trace_async_logging()

    mlflow.set_experiment_tags(
        {
            "migrated_from_experiment_id": ctx.source_exp_id,
            "migrated_trace_count": str(len(migrated_ids)),
            "uc_trace_prefix_fqn": ctx.prefix_fqn,
        }
    )
    logger.info(
        "Replayed {} traces from experiment_id={} into target_experiment_id={} (prefix='{}').",
        len(migrated_ids),
        ctx.source_exp_id,
        ctx.target_exp_id,
        ctx.prefix_fqn,
    )
    return TraceMigrationOutcome(
        source_experiment_id=ctx.source_exp_id,
        target_experiment_id=ctx.target_exp_id,
        uc_trace_prefix_fqn=ctx.prefix_fqn,
        migration_method="mlflow_trace_replay_to_uc",
        migrated_trace_count=len(migrated_ids),
        migrated_trace_ids=tuple(migrated_ids),
    )


def migrate_experiment_traces_to_uc(config: UcTraceMigrationConfig) -> TraceMigrationOutcome:
    """Migrate existing MLflow traces from legacy experiment storage to Unity Catalog Delta tables.

    Follows the 3-step idempotent migration protocol:
    1. Activate/bind the UC-backed target experiment and skip if no distinct legacy source exists.
    2. Short-circuit via experiment tags when the source was already migrated (unless `force_remigrate=True`).
    3. Prefer `databricks.migrations.migrate_traces_to_uc`, falling back to MLflow span replay.
    """
    prefix_fqn = config.prefix_fqn
    target_exp_id = configure_uc_experiment_tracing(
        experiment_name=config.target_experiment_name,
        catalog_name=config.catalog_name,
        schema_name=config.schema_name,
        table_prefix=config.table_prefix,
        sql_warehouse_id=config.sql_warehouse_id,
    )

    source_exp = mlflow.get_experiment_by_name(config.source_experiment_name)
    if source_exp is None or str(source_exp.experiment_id) == target_exp_id:
        logger.debug("No distinct legacy source experiment '{}' to migrate.", config.source_experiment_name)
        return TraceMigrationOutcome(
            source_experiment_id=None,
            target_experiment_id=target_exp_id,
            uc_trace_prefix_fqn=prefix_fqn,
            migration_method="no_source_experiment",
            migrated_trace_count=0,
            migrated_trace_ids=(),
        )

    source_exp_id = str(source_exp.experiment_id)
    target_exp = mlflow.get_experiment(target_exp_id)
    target_tags = dict(getattr(target_exp, "tags", {}) or {})
    if not config.force_remigrate and target_tags.get("migrated_from_experiment_id") == source_exp_id:
        logger.info("Skipping trace migration: source_experiment_id={} already migrated to UC.", source_exp_id)
        return TraceMigrationOutcome(
            source_experiment_id=source_exp_id,
            target_experiment_id=target_exp_id,
            uc_trace_prefix_fqn=prefix_fqn,
            migration_method="already_migrated_to_uc",
            migrated_trace_count=int(target_tags.get("migrated_trace_count", "0")),
            migrated_trace_ids=(),
        )

    ctx = _TraceMigrationContext(
        source_experiment_name=config.source_experiment_name,
        target_experiment_name=config.target_experiment_name,
        source_exp_id=source_exp_id,
        target_exp_id=target_exp_id,
        prefix_fqn=prefix_fqn,
        start_time_ms=config.start_time_ms,
    )
    sdk_outcome = _try_databricks_sdk_trace_migration(ctx)
    if sdk_outcome is not None:
        return sdk_outcome

    return _replay_experiment_traces_to_target(ctx)


def migrate_v1_uc_traces_to_v2(
    v1_source_schema: str,
    v2_destination_prefix: str,
) -> str:
    """Migrate legacy schema-linked UC trace tables (`catalog.schema`) to prefix format (`catalog.schema.prefix`)."""
    try:
        v1_v2_mod = importlib.import_module("databricks.migrations.v1_to_v2")
        migration = v1_v2_mod.V1ToV2SqlMigration(
            v1_source_schema=v1_source_schema,
            v2_destination_prefix=v2_destination_prefix,
        )
        migration.run()
        logger.info("Migrated v1 UC traces '{}' -> v2 prefix '{}'.", v1_source_schema, v2_destination_prefix)
        return "migrated_v1_to_v2_sql"
    except ModuleNotFoundError:
        logger.info("databricks.migrations.v1_to_v2 SDK is not installed; skipping v1->v2 UC trace migration.")
        return "v1_to_v2_sdk_not_installed"
