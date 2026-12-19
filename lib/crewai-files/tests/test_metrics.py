"""Tests for file operation metrics logging."""

import logging

import pytest

from crewai_files.cache.metrics import (
    FileOperationMetrics,
    log_file_operation,
    measure_operation,
)


class TestFileOperationMetricsToDict:
    def test_metadata_cannot_overwrite_measured_fields(self) -> None:
        metrics = FileOperationMetrics(
            operation="upload",
            success=True,
            metadata={"operation": "evil", "success": False, "attempt": 1},
        )

        result = metrics.to_dict()

        assert result["operation"] == "upload"
        assert result["success"] is True
        assert result["metadata_operation"] == "evil"
        assert result["metadata_success"] is False
        assert result["attempt"] == 1

    def test_reserved_log_record_keys_are_prefixed(self) -> None:
        metrics = FileOperationMetrics(
            operation="upload",
            metadata={"name": "x", "msg": "y", "message": "z"},
        )

        result = metrics.to_dict()

        assert result["metadata_name"] == "x"
        assert result["metadata_msg"] == "y"
        assert result["metadata_message"] == "z"


class TestMetricsLogging:
    def test_log_file_operation_with_reserved_metadata_key(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="crewai_files.cache.metrics"):
            log_file_operation("upload", name="x", success=True)

        assert "upload completed" in caplog.text

    def test_measure_operation_preserves_original_exception(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            caplog.at_level(logging.INFO, logger="crewai_files.cache.metrics"),
            pytest.raises(RuntimeError, match="original failure"),
            measure_operation("upload", log_level=logging.INFO, name="x"),
        ):
            raise RuntimeError("original failure")
