"""Databricks Zerobus gRPC connection settings, OAuth/SDK resolution, and stream factory helpers."""

from __future__ import annotations

import dataclasses
import importlib
import os
import threading
from collections.abc import Callable
from typing import Any

from loguru import logger
from pydantic import Field
from pydantic.dataclasses import dataclass

try:
    from zerobus.sdk.shared import AckCallback as _BaseAckCallback
except ImportError:  # pragma: no cover - optional dependency fallback
    _BaseAckCallback = object  # type: ignore[misc, assignment]

DEFAULT_ZEROBUS_CLIENT_ID_KEY: str = "client_id"
DEFAULT_ZEROBUS_CLIENT_SECRET_KEY: str = "client_secret"


@dataclass(frozen=True)
class ZerobusConnectionSettings:
    """Validated runtime connection parameters for a Databricks Zerobus gRPC stream."""

    server_endpoint: str
    workspace_url: str
    client_id: str
    client_secret: str = Field(repr=False)


@dataclasses.dataclass(frozen=True)
class ZerobusClientOptions:
    """Bundled endpoint, credential scope, and injectable client options for Zerobus streams."""

    server_endpoint: str | None = None
    workspace_url: str | None = None
    zerobus_region: str | None = None
    secret_scope: str | None = None
    client_id_key: str = DEFAULT_ZEROBUS_CLIENT_ID_KEY
    client_secret_key: str = DEFAULT_ZEROBUS_CLIENT_SECRET_KEY
    spark: Any | None = None
    workspace_client: Any | None = None
    secret_reader: Callable[[str, str], str] | None = None
    stream_factory: Any | None = None


class _TrackingAckCallback(_BaseAckCallback):  # type: ignore[misc]
    """Thread-safe Zerobus AckCallback subclass tracking durable offsets and transient errors."""

    def __init__(self) -> None:
        """Initialize atomic counters for durable acknowledgments and errors."""
        self._lock = threading.Lock()
        self.acked_count = 0
        self.error_count = 0
        self.last_error: str | None = None

    def on_ack(self, offset: Any) -> None:
        """Record a durable Zerobus acknowledgment for the committed record offset."""
        _ = offset
        with self._lock:
            self.acked_count += 1

    def on_error(self, offset: Any, error_message: str) -> None:
        """Record a Zerobus delivery error for logging and telemetry."""
        with self._lock:
            self.error_count += 1
            self.last_error = f"offset={offset}: {error_message}"
        logger.warning("Zerobus AckCallback error at offset={}: {}", offset, error_message)


def _normalize_https_url(raw_url: str) -> str:
    """Ensure a Databricks workspace or Zerobus endpoint URL carries an explicit https:// scheme."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.startswith(("https://", "http://")):
        return cleaned
    return f"https://{cleaned}"


def _build_raw_user_events_schema() -> Any:
    """Return the explicit Unity Catalog Bronze `raw_user_events` StructType schema."""
    from pyspark.sql import types as T

    return T.StructType(
        [
            T.StructField("event_id", T.StringType(), nullable=False),
            T.StructField("user_id", T.StringType(), nullable=False),
            T.StructField("session_id", T.StringType(), nullable=False),
            T.StructField("product_id", T.StringType(), nullable=False),
            T.StructField("category", T.StringType(), nullable=False),
            T.StructField("subcategory", T.StringType(), nullable=False),
            T.StructField("event_type", T.StringType(), nullable=False),
            T.StructField("search_query", T.StringType(), nullable=True),
            T.StructField("unit_price_usd", T.DoubleType(), nullable=False),
            T.StructField(
                "device",
                T.StructType(
                    [
                        T.StructField("channel", T.StringType(), nullable=True),
                        T.StructField("geo_country", T.StringType(), nullable=True),
                        T.StructField("triggered_by", T.StringType(), nullable=True),
                    ]
                ),
                nullable=True,
            ),
            T.StructField("event_timestamp_ms", T.LongType(), nullable=False),
            T.StructField("event_date", T.StringType(), nullable=False),
        ]
    )


def _get_workspace_client(workspace_client: Any | None = None) -> Any | None:
    """Return an injected or default Databricks SDK `WorkspaceClient`, failing softly when unconfigured."""
    if workspace_client is not None:
        return workspace_client
    try:
        from databricks.sdk import WorkspaceClient

        return WorkspaceClient()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Databricks SDK WorkspaceClient auto-discovery unavailable: {}", exc)
        return None


def _discover_workspace_url_via_spark(spark: Any | None = None) -> str:
    """Resolve the canonical workspace deployment URL from Spark conf on classic/serverless clusters."""
    if spark is None:
        return ""
    try:
        raw_url = spark.conf.get("spark.databricks.workspaceUrl", "")
        return _normalize_https_url(str(raw_url or ""))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to read spark.databricks.workspaceUrl from SparkSession: {}", exc)
        return ""


def _discover_workspace_url_via_sdk(workspace_client: Any | None = None) -> str:
    """Resolve the Databricks workspace URL from Databricks SDK `WorkspaceClient().config.host`."""
    client = _get_workspace_client(workspace_client)
    if client is None:
        return ""
    host = getattr(getattr(client, "config", None), "host", "") or ""
    return _normalize_https_url(str(host))


def _discover_workspace_region_via_sdk(client: Any) -> str:
    """Resolve the workspace cloud region from Unity Catalog metastore summary via Databricks SDK."""
    metastores_api = getattr(client, "metastores", None)
    if metastores_api is None or not hasattr(metastores_api, "summary"):
        return ""
    try:
        return str(getattr(metastores_api.summary(), "region", "") or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to query metastore region from Databricks SDK for Zerobus endpoint: {}", exc)
        return ""


def _discover_zerobus_endpoint_via_sdk(zerobus_region: str | None, workspace_client: Any | None = None) -> str:
    """Derive the Zerobus gRPC server endpoint from Databricks SDK workspace ID and AWS/cloud region."""
    client = _get_workspace_client(workspace_client)
    if client is None or not hasattr(client, "get_workspace_id"):
        return ""
    region = (
        zerobus_region or os.environ.get("ZEROBUS_REGION", "") or _discover_workspace_region_via_sdk(client)
    ).strip()
    if not region:
        return ""
    try:
        workspace_id = str(client.get_workspace_id()).strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to query workspace_id from Databricks SDK for Zerobus endpoint: {}", exc)
        return ""
    if not workspace_id:
        return ""
    return f"https://{workspace_id}.zerobus.{region}.cloud.databricks.com"


def _read_databricks_secret(
    secret_scope: str,
    secret_key: str,
    *,
    spark: Any | None = None,
    secret_reader: Callable[[str, str], str] | None = None,
) -> str:
    """Read a secret from a Databricks Secret Scope via injected reader or Databricks SDK runtime `dbutils`."""
    if secret_reader is not None:
        return str(secret_reader(secret_scope, secret_key) or "").strip()

    try:
        from databricks.sdk.runtime import dbutils as sdk_dbutils

        if sdk_dbutils is not None:
            return str(sdk_dbutils.secrets.get(scope=secret_scope, key=secret_key) or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("databricks.sdk.runtime.dbutils unavailable for secret scope '{}': {}", secret_scope, exc)

    if spark is not None:
        try:
            from pyspark.dbutils import DBUtils

            return str(DBUtils(spark).secrets.get(scope=secret_scope, key=secret_key) or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("pyspark.dbutils unavailable for secret scope '{}': {}", secret_scope, exc)
    return ""


def _resolve_oauth_credentials(options: ZerobusClientOptions) -> tuple[str, str]:
    """Resolve Service Principal OAuth client ID and secret from runtime env vars or Databricks Secret Scope."""
    client_id = os.environ.get("DATABRICKS_CLIENT_ID", "").strip()
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET", "").strip()
    resolved_scope = (options.secret_scope or os.environ.get("ZEROBUS_SECRET_SCOPE", "")).strip()
    if resolved_scope and not client_id:
        client_id = _read_databricks_secret(
            resolved_scope, options.client_id_key, spark=options.spark, secret_reader=options.secret_reader
        )
    if resolved_scope and not client_secret:
        client_secret = _read_databricks_secret(
            resolved_scope, options.client_secret_key, spark=options.spark, secret_reader=options.secret_reader
        )
    return client_id, client_secret


def resolve_zerobus_settings(options: ZerobusClientOptions | None = None) -> ZerobusConnectionSettings:
    """Resolve Zerobus endpoint, workspace URL, and OAuth credentials using env vars and Databricks SDK."""
    opts = options or ZerobusClientOptions()
    resolved_endpoint = _normalize_https_url(
        opts.server_endpoint
        or os.environ.get("ZEROBUS_SERVER_ENDPOINT", "")
        or _discover_zerobus_endpoint_via_sdk(opts.zerobus_region, workspace_client=opts.workspace_client)
    )
    resolved_workspace = _normalize_https_url(
        opts.workspace_url
        or os.environ.get("DATABRICKS_HOST", "")
        or os.environ.get("DATABRICKS_WORKSPACE_URL", "")
        or _discover_workspace_url_via_spark(opts.spark)
        or _discover_workspace_url_via_sdk(workspace_client=opts.workspace_client)
    )
    client_id, client_secret = _resolve_oauth_credentials(opts)
    if not all((resolved_endpoint, resolved_workspace, client_id, client_secret)):
        raise ValueError(
            "Zerobus ingestion requires ZEROBUS_SERVER_ENDPOINT, DATABRICKS_HOST (or Databricks SDK config), "
            "and OAuth credentials via DATABRICKS_CLIENT_ID/DATABRICKS_CLIENT_SECRET or --secret-scope."
        )
    return ZerobusConnectionSettings(
        server_endpoint=resolved_endpoint,
        workspace_url=resolved_workspace,
        client_id=client_id,
        client_secret=client_secret,
    )


def _create_zerobus_stream(
    target_table_fqn: str,
    settings: ZerobusConnectionSettings,
    ack_callback: Any,
) -> Any:
    """Instantiate a Databricks Zerobus SDK stream configured for JSON table ingestion."""
    sdk_mod = importlib.import_module("zerobus.sdk.sync")
    sdk = sdk_mod.ZerobusSdk(settings.server_endpoint, settings.workspace_url)
    table_properties = sdk_mod.TableProperties(target_table_fqn)
    stream_options = sdk_mod.StreamConfigurationOptions(
        record_type=sdk_mod.RecordType.JSON,
        ack_callback=ack_callback,
    )
    return sdk.create_stream(settings.client_id, settings.client_secret, table_properties, stream_options)


def _resolve_zerobus_stream(
    target_table_fqn: str,
    ack_callback: _TrackingAckCallback,
    options: ZerobusClientOptions | None = None,
) -> Any:
    """Open a Zerobus stream via an injected factory or validated Databricks SDK / runtime settings."""
    opts = options or ZerobusClientOptions()
    if opts.stream_factory is not None:
        return opts.stream_factory(target_table_fqn, ack_callback)

    settings = resolve_zerobus_settings(opts)
    logger.info(
        "Opening Zerobus gRPC stream -> table='{}' endpoint='{}' workspace='{}'",
        target_table_fqn,
        settings.server_endpoint,
        settings.workspace_url,
    )
    return _create_zerobus_stream(target_table_fqn, settings, ack_callback)
