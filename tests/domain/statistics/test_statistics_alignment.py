"""Timestamp-preserving alignment contract for paired comparisons."""

from __future__ import annotations

import sys
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from tradingdev.domain.statistics.alignment import (
    align_masked_pair,
    declared_cadence,
    infer_cadence,
)


def _series(
    days: tuple[int, ...], values: tuple[float | None, ...], *, tz: str = "UTC"
) -> pd.Series:
    index = pd.to_datetime(
        [f"2024-01-{day:02d}T00:00:00" for day in days], utc=True
    ).tz_convert(tz)
    return pd.Series(values, index=index, dtype="float64")


def test_partial_overlap_reports_original_lengths_and_exclusions() -> None:
    a = _series((1, 2, 3), (0.01, 0.02, 0.03))
    b = _series((2, 3, 4), (0.04, 0.05, 0.06))
    result = align_masked_pair(a, b)
    assert result.original_lengths == {"a": 3, "b": 3}
    assert result.overlap == 2
    assert result.valid_count == 2
    assert [item.reason for item in result.excluded] == ["not_in_b", "not_in_a"]
    assert list(result.paired.index) == list(a.index[1:])
    assert result.calendar_policy == "exact_utc_intersection_no_fill"


def test_no_overlap_has_an_independent_reason() -> None:
    a = _series((1, 2), (0.01, 0.02))
    b = _series((3, 4), (0.03, 0.04))
    result = align_masked_pair(a, b)
    assert result.overlap == 0
    assert result.valid_count == 0
    assert {item.reason for item in result.excluded} == {"not_in_b", "not_in_a"}


def test_timezone_mixing_and_naive_index_are_rejected() -> None:
    aware = _series((1, 2), (0.01, 0.02))
    naive = pd.Series(
        [0.01, 0.02],
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        dtype="float64",
    )
    with pytest.raises(ValueError, match="timezone-naive.*source timezone"):
        align_masked_pair(naive, aware)
    local = _series((1, 2), (0.01, 0.02), tz="Asia/Taipei")
    local_labels = pd.DatetimeIndex(local.index).tz_localize(None)
    result = align_masked_pair(
        aware, local.set_axis(local_labels.tz_localize("Asia/Taipei"))
    )
    assert result.overlap == 2
    assert list(result.paired.index) == list(aware.index)


def test_warm_up_nan_keeps_coordinates_and_is_not_shifted() -> None:
    a = _series((1, 2, 3, 4), (None, None, 0.03, 0.04))
    b = _series((1, 2, 3, 4), (None, 0.02, 0.03, 0.04))
    result = align_masked_pair(a, b)
    assert result.overlap == 4
    assert result.valid_count == 2
    assert list(result.paired.index) == list(a.index[2:])
    assert result.warmup_excluded == {"a": 2, "b": 1}
    assert result.gap_excluded == {"a": 0, "b": 0}
    assert result.valid_mask == (False, False, True, True)


def test_unsorted_input_is_classified_by_timestamp_order() -> None:
    index = pd.to_datetime(
        [
            "2024-01-01T00:00:00",
            "2024-01-02T00:00:00",
            "2024-01-03T00:00:00",
            "2024-01-04T00:00:00",
        ],
        utc=True,
    )
    a = pd.Series([0.04, np.nan, 0.02, np.nan], index=index, dtype="float64")
    b = pd.Series([0.04, 0.03, 0.02, 0.01], index=index, dtype="float64")
    result = align_masked_pair(a.iloc[np.array([2, 0, 3, 1])], b)
    assert result.warmup_excluded == {"a": 0, "b": 0}
    assert result.gap_excluded["a"] == 2
    assert list(result.paired.index) == [index[0], index[2]]


def test_interior_gap_is_not_relabelled_as_warmup() -> None:
    a = _series((1, 2, 3, 4), (0.01, None, 0.03, 0.04))
    b = _series((1, 2, 3, 4), (0.01, 0.02, 0.03, 0.04))
    result = align_masked_pair(a, b)
    assert result.warmup_excluded == {"a": 0, "b": 0}
    assert result.gap_excluded == {"a": 1, "b": 0}
    assert any(
        item.reason == "interior_gap" and item.absent_from == "a"
        for item in result.excluded
    )


def test_duplicate_timestamps_are_rejected() -> None:
    a = _series((1, 2, 3), (0.01, 0.02, 0.03))
    duplicated = pd.concat([a.iloc[:1], a])
    with pytest.raises(ValueError, match="duplicate timestamps"):
        align_masked_pair(duplicated, a)


def test_missing_calendar_period_is_reported_not_compressed() -> None:
    a = _series((1, 2, 4), (0.01, 0.02, 0.04))
    b = _series((1, 2, 4), (0.01, 0.02, 0.04))
    result = align_masked_pair(a, b)
    assert result.cadence_complete is False
    assert result.missing_timestamps == ("2024-01-03T00:00:00+00:00",)
    assert result.valid_count == 3


def test_declared_daily_cadence_with_hourly_steps_is_incomplete() -> None:
    index = pd.date_range("2024-01-01", periods=4, freq="12h", tz="UTC")
    series = pd.Series([0.01, 0.02, 0.03, 0.04], index=index, dtype="float64")
    result = align_masked_pair(series, series, cadence="1d")
    assert result.valid_count == 4
    assert result.cadence_complete is False


def test_unsupported_cadence_refuses_inference_qualification() -> None:
    a = _series((1, 2, 3), (0.01, 0.02, 0.03))
    result = align_masked_pair(a, a, cadence="3d")
    assert result.cadence == "unsupported"
    assert result.cadence_complete is False


def test_non_finite_values_stay_excluded_without_imputation() -> None:
    a = _series((1, 2, 3), (0.01, np.nan, 0.03))
    b = _series((1, 2, 3), (0.01, 0.02, 0.03))
    result = align_masked_pair(a, b)
    assert result.valid_count == 2
    assert np.isnan(result.common.loc[a.index[1], "a"])
    assert result.paired.loc[a.index[2], "a"] == 0.03


def test_missing_time_is_never_a_shared_observation() -> None:
    coordinates = pd.DatetimeIndex([pd.Timestamp("2024-01-01", tz="UTC"), pd.NaT])
    values = pd.Series([0.4, 0.6], index=coordinates)
    with pytest.raises(ValueError, match="missing timestamp"):
        align_masked_pair(values, values, cadence="unsupported")


@pytest.mark.parametrize("invalid", [["0.01", "0.02"], [1 + 2j, 3 + 4j], [0.1, True]])
def test_alignment_preserves_real_measurements_only(invalid: list[object]) -> None:
    index = pd.date_range("2024-01-01", periods=2, tz="UTC")
    with pytest.raises(ValueError, match="real numbers"):
        align_masked_pair(
            pd.Series(invalid, index=index, dtype=object),
            pd.Series([0.1, 0.2], index=index),
        )
    nullable = pd.Series([pd.NA, 0.1], index=index, dtype="Float64")
    assert align_masked_pair(nullable, nullable).valid_mask == (False, True)


def test_warmup_uses_each_full_series_before_taking_the_intersection() -> None:
    left = _series((1, 2, 3), (0.1, None, 0.3))
    right = _series((2, 3), (None, None))
    result = align_masked_pair(left, right)
    day2 = left.index[1].isoformat()
    assert {
        (e.absent_from, e.reason) for e in result.excluded if e.timestamp == day2
    } == {
        ("a", "interior_gap"),
        ("b", "empty_series"),
    }
    assert result.warmup_excluded == {"a": 0, "b": 0}
    assert result.gap_excluded == {"a": 1, "b": 2}
    assert result.valid_count == 0


def test_declared_frequency_matches_equivalent_observed_fixed_intervals() -> None:
    for frequency, alias in [("15min", "900s"), ("1h", "60min"), ("1D", "24h")]:
        index = pd.date_range("2024-01-01", periods=4, freq=frequency, tz="Asia/Taipei")
        assert infer_cadence(index) == declared_cadence(alias) != "unsupported"
    assert declared_cadence("15min") != declared_cadence("30min")
    assert declared_cadence("01MS") == declared_cadence("MS") == "1MS"
    assert declared_cadence("M") != declared_cadence("ME")
    assert declared_cadence("minutes") == declared_cadence(None) == "unsupported"


def test_frequency_requires_verified_regular_timestamps() -> None:
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    for invalid in (
        index[:1],
        index[[0, 1, 3]],
        index[[0, 0]],
        index[::-1],
        index.tz_localize(None),
        pd.DatetimeIndex([index[0], pd.NaT]),
    ):
        assert infer_cadence(invalid) == "unsupported"


def test_calendar_audit_handles_distant_nanosecond_coordinates() -> None:
    index = pd.to_datetime(["1800-01-01", "2200-01-01"], utc=True).as_unit("ns")
    series = pd.Series([0.1, 0.2], index=index)
    result = align_masked_pair(series, series)
    assert result.overlap == result.valid_count == 2
    assert not result.cadence_complete
    assert len(result.missing_timestamps) == 146096
    assert result.missing_timestamps[0] == "1800-01-02T00:00:00+00:00"
    assert result.missing_timestamps[-1] == "2199-12-31T00:00:00+00:00"
    assert (
        infer_cadence(index)
        == infer_cadence(index.as_unit("us"))
        == declared_cadence("146097d")
    )


def test_mixed_timestamp_resolutions_keep_only_exact_shared_coordinates() -> None:
    coarse = pd.to_datetime(["1500-01-01", "2024-01-01"], utc=True).as_unit("us")
    fine = pd.date_range("2024-01-01", freq="ns", periods=2, tz="UTC", unit="ns")
    a = pd.Series([1.0, 2.0], index=coarse)
    b = pd.Series([3.0, 4.0], index=fine)
    for left, right, expected in [(a, b, [2.0, 3.0]), (b, a, [3.0, 2.0])]:
        result = align_masked_pair(left, right)
        assert result.paired.to_numpy().tolist() == [expected]
        assert list(result.paired.index) == [fine[0]]
        assert {e.timestamp for e in result.excluded} == {
            coarse[0].isoformat(),
            fine[-1].isoformat(),
        }


def test_unrepresentable_frequency_is_unknown() -> None:
    limit = sys.get_int_max_str_digits()
    if limit:
        assert declared_cadence("9" * limit + "d") == "unsupported"


def test_empty_aware_series_and_invalid_input_containers() -> None:
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    assert align_masked_pair(empty, empty).overlap == 0
    with pytest.raises(ValueError, match="datetime"):
        align_masked_pair(pd.Series([0.1]), empty)
    with pytest.raises(ValueError, match="both inputs"):
        align_masked_pair(cast("Any", [0.1]), empty)
