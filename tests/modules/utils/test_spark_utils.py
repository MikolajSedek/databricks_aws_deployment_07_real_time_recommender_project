"""Unit tests for shared PySpark utility helpers (read_optional_table narrow exception handling)."""

from __future__ import annotations

from typing import Any

import pytest
from pyspark.errors import AnalysisException
from pytest_mock import MockerFixture

from src.python.modules.utils.spark_utils import read_optional_table


class _StubAnalysisException(AnalysisException):
    """Test double for PySpark AnalysisException carrying an explicit error class."""

    def __init__(self, message: str, error_class: str) -> None:
        Exception.__init__(self, message)
        self._msg = message
        self._error_class = error_class
        self._errorClass = error_class

    def __str__(self) -> str:
        return self._msg

    def getErrorClass(self) -> str:  # noqa: N802
        """Return the configured Spark SQL error class."""
        return self._error_class

    def getCondition(self) -> str:  # noqa: N802
        """Return the configured Spark SQL error condition (PySpark 4.x)."""
        return self._error_class


@pytest.fixture()
def mock_spark_session(mocker: MockerFixture) -> object:
    """Provide a mocked SparkSession with catalog.tableExists and table() hooks."""
    spark = mocker.MagicMock()
    spark.table.return_value = mocker.MagicMock(name="loaded_df")
    return spark


def test_read_optional_table_returns_dataframe_when_table_exists(mock_spark_session: object) -> None:
    """Verify read_optional_table returns spark.table(fqn) when catalog reports table exists."""
    spark: Any = mock_spark_session
    spark.catalog.tableExists.return_value = True

    result = read_optional_table(spark, "recommender_dev.ml_features.product_visual_similarity")

    assert result is spark.table.return_value
    spark.catalog.tableExists.assert_called_once_with("recommender_dev.ml_features.product_visual_similarity")
    spark.table.assert_called_once_with("recommender_dev.ml_features.product_visual_similarity")


def test_read_optional_table_returns_none_when_table_missing(mock_spark_session: object) -> None:
    """Verify read_optional_table returns None without calling spark.table when table does not exist."""
    spark: Any = mock_spark_session
    spark.catalog.tableExists.return_value = False

    result = read_optional_table(spark, "recommender_dev.ml_features.product_image_embeddings")

    assert result is None
    spark.table.assert_not_called()


def test_read_optional_table_falls_back_with_warning_on_single_part_namespace_error(
    mock_spark_session: object,
    mocker: MockerFixture,
) -> None:
    """Verify local spark_catalog REQUIRES_SINGLE_PART_NAMESPACE triggers warning and returns None."""
    spark: Any = mock_spark_session
    spark.catalog.tableExists.side_effect = _StubAnalysisException(
        "REQUIRES_SINGLE_PART_NAMESPACE: catalog requires single-part namespace",
        error_class="REQUIRES_SINGLE_PART_NAMESPACE",
    )
    warn_spy = mocker.patch("src.python.modules.utils.spark_utils.logger.warning")

    result = read_optional_table(spark, "recommender_dev.ml_features.product_visual_similarity")

    assert result is None
    warn_spy.assert_called_once()


@pytest.mark.parametrize(
    ("error_class", "message"),
    [
        ("PERMISSION_DENIED", "User does not have SELECT on Table"),
        ("CATALOG_NOT_FOUND", "Catalog recommender_dev does not exist"),
    ],
    ids=["permission_denied", "catalog_not_found"],
)
def test_read_optional_table_reraises_non_namespace_analysis_exceptions(
    mock_spark_session: object,
    error_class: str,
    message: str,
) -> None:
    """Verify real Unity Catalog errors such as PERMISSION_DENIED are never silently swallowed."""
    spark: Any = mock_spark_session
    spark.catalog.tableExists.side_effect = _StubAnalysisException(message, error_class=error_class)

    with pytest.raises(AnalysisException, match=message):
        read_optional_table(spark, "recommender_dev.ml_features.product_visual_similarity")
