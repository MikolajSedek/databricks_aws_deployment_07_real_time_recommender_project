# Databricks notebook source
# MAGIC %md
# MAGIC # Live E-Commerce User Traffic Producer (Databricks Zerobus Ingest)
# MAGIC
# MAGIC Interactive Databricks Notebook that streams realistic Markov-chain user interaction events
# MAGIC (`PRODUCT_SEARCH`, `PRODUCT_CLICK`, `PRODUCT_ADD_TO_WISHLIST`, `PRODUCT_ADDED_TO_CART`,
# MAGIC `PRODUCT_PURCHASE_STARTED`, `PRODUCT_PURCHASED`) directly into `recommender_dev.bronze.raw_user_events`
# MAGIC via the **Databricks Zerobus Ingest Python gRPC SDK** (`AckCallback`, non-blocking `ingest_record_offset`).
# MAGIC
# MAGIC > **Security Note**: OAuth Service Principal credentials (`DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`)
# MAGIC > are injected exclusively via runtime environment variables or `dbutils.secrets.get()` — never hardcoded.

# COMMAND ----------

from __future__ import annotations

import os

from pyspark.sql import SparkSession

from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.zerobus_producer import (
    ZerobusClientOptions,
    ZerobusTrafficOptions,
    stream_live_ecommerce_traffic,
)
from src.python.modules.utils.config import RecommenderProjectConfig


def _get_widget_or_env(name: str, default: str) -> str:
    """Resolve parameter from Databricks notebook widgets when available, else environment/default."""
    try:
        return str(dbutils.widgets.get(name))  # type: ignore[name-defined]  # noqa: F821
    except Exception:
        return os.environ.get(name.upper(), default)


# COMMAND ----------

catalog = _get_widget_or_env("catalog", "recommender_dev")
events_per_second = int(_get_widget_or_env("events_per_second", "25"))
duration_seconds = int(_get_widget_or_env("duration_seconds", "300"))
mode = _get_widget_or_env("mode", "zerobus")

config = RecommenderProjectConfig(catalog=catalog)
spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()

# Load governed catalog & users from Unity Catalog when available; fall back to deterministic generators
try:
    products = [row.asDict(recursive=True) for row in spark.table(config.dim_products_fqn).collect()]
    users = [row.asDict(recursive=True) for row in spark.table(config.dim_users_fqn).collect()]
except Exception:
    products = generate_product_catalog(volume_base_path=config.product_images_volume_path)
    users = generate_user_personas()

stats = stream_live_ecommerce_traffic(
    users=users,
    products=products,
    target_table_fqn=config.raw_events_fqn,
    options=ZerobusTrafficOptions(
        events_per_second=events_per_second,
        duration_seconds=duration_seconds,
        mode=mode,
        client=ZerobusClientOptions(spark=spark),
    ),
)
print(
    f"Live traffic session finished: mode={stats.mode}, enqueued={stats.enqueued_count}, "
    f"acked={stats.acked_count}, errors={stats.error_count}"
)
