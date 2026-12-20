"""Tests for RPMController max_rpm validation."""

import pytest
from pydantic import ValidationError

from crewai.utilities.rpm_controller import RPMController


@pytest.mark.parametrize("max_rpm", [0, -1, -100])
def test_non_positive_max_rpm_rejected(max_rpm):
    with pytest.raises(ValidationError):
        RPMController(max_rpm=max_rpm)


def test_none_max_rpm_means_no_limit():
    controller = RPMController(max_rpm=None)

    assert controller.check_or_wait() is True


def test_positive_max_rpm_accepted():
    controller = RPMController(max_rpm=2)
    try:
        assert controller.check_or_wait() is True
        assert controller.check_or_wait() is True
    finally:
        controller.stop_rpm_counter()
