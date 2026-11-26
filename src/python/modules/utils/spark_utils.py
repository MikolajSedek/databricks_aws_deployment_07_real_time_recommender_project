"""Shared PySpark catalog helper utilities with narrowed exception handling."""

from __future__ import annotations

import logging

from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession

logger = logging.getLogger(__name__)

_LOCAL_SINGLE_PART_NAMESPACE_ERROR_CLASS = "REQUIRES_SINGLE_PART_NAMESPACE"


def read_optional_table(spark: SparkSession, table_fqn: str) -> DataFrame | None:
    """Return Spark DataFrame for `table_fqn` when registered, otherwise None.

    Only swallows `AnalysisException` with error class `REQUIRES_SINGLE_PART_NAMESPACE`
    (raised by local non-Unity-Catalog `spark_catalog` for 3-part names) and emits a
    warning. Real operational failures such as `PERMISSION_DENIED` or missing catalogs
    are re-raised immediately so pipelines never silently degrade in production.
    """
    try:
        if not spark.catalog.tableExists(table_fqn):
            return None
        return spark.table(table_fqn)
    except AnalysisException as exc:
        error_class = exc.getCondition() if hasattr(exc, "getCondition") else exc.getErrorClass()
        if error_class == _LOCAL_SINGLE_PART_NAMESPACE_ERROR_CLASS or (
            _LOCAL_SINGLE_PART_NAMESPACE_ERROR_CLASS in str(exc)
        ):
            logger.warning(
                "Optional table '%s' cannot be resolved in local single-part spark_catalog (%s); "
                "continuing with None.",
                table_fqn,
                error_class or _LOCAL_SINGLE_PART_NAMESPACE_ERROR_CLASS,
            )
            return None
        raise
