"""Prepare caller-supplied timestamped observations for paired analysis.

At shared UTC coordinates, each side's missing values are classified on its
own full chronological series. Missing values before its first finite value
are warm-up, later ones are gaps, and an entirely nonfinite side is empty.
A one-sided coordinate records the other side's absence regardless of the
value on the present side. Values and timestamps retain their original places.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd

from tradingdev.domain.performance.sampling import (
    bar_duration_ns,
    calendar_month_frequency,
)
from tradingdev.domain.statistics._validation import real_array

_X: Literal["a"] = "a"
_Y: Literal["b"] = "b"
_FREQUENCIES = {"1d": "D", "1h": "h"}

type ExclusionReason = Literal[
    "not_in_a", "not_in_b", "warmup", "interior_gap", "empty_series"
]


@dataclass(frozen=True)
class ExcludedObservation:
    """One original coordinate that did not become a valid pair."""

    timestamp: str
    absent_from: Literal["a", "b"]
    reason: ExclusionReason


@dataclass(frozen=True)
class MaskedPairAlignment:
    """Common timestamps, the joint finite-value mask, and per-side exclusions.

    ``cadence_complete`` describes the shared timestamps. ``valid_mask`` selects
    the usable pairs at those timestamps, which can have gaps on a complete grid.
    ``gap_excluded`` counts interior and empty-series exclusions on shared
    coordinates per side; one-sided absences appear only in ``excluded``.
    With fewer than two shared timestamps or an unsupported cadence, the grid
    audit is skipped: ``cadence_complete`` is false and ``missing_timestamps``
    is empty, regardless of the finite pairs. An audited grid with additional
    off-grid timestamps can also be incomplete without any missing timestamp.
    """

    common: pd.DataFrame
    paired: pd.DataFrame
    valid_mask: tuple[bool, ...]
    original_lengths: dict[str, int]
    excluded: tuple[ExcludedObservation, ...]
    overlap: int
    valid_count: int
    warmup_excluded: dict[str, int]
    gap_excluded: dict[str, int]
    missing_timestamps: tuple[str, ...]
    cadence: str
    cadence_complete: bool
    calendar_policy: Literal["exact_utc_intersection_no_fill"]
    timezone: Literal["UTC"]


def _utc_index(values: object, label: str) -> pd.DatetimeIndex:
    if not isinstance(values, pd.Index):
        raise ValueError(f"series {label} requires a DatetimeIndex")
    if not isinstance(values, pd.DatetimeIndex):
        raise ValueError(f"series {label} requires datetime timestamps")
    if values.hasnans:
        raise ValueError(f"series {label} has a missing timestamp")
    if values.tz is None:
        raise ValueError(
            f"series {label} has timezone-naive timestamps; "
            "localize them to their source timezone before comparison"
        )
    return pd.DatetimeIndex(values).tz_convert("UTC")


def _numeric(values: pd.Series, label: str) -> pd.Series:
    try:
        numeric = real_array(values.to_numpy(na_value=np.nan), f"series {label}")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"series {label} must contain real numbers") from exc
    return pd.Series(numeric, index=values.index, name=values.name)


def _reason_map(series: pd.Series) -> dict[pd.Timestamp, ExclusionReason]:
    """Classify each missing coordinate on one series' own timeline."""
    valid = np.array(series.notna().to_numpy(), dtype=bool, copy=True)
    valid &= np.isfinite(series.to_numpy())
    found = np.flatnonzero(valid)
    if found.size == 0:
        return dict.fromkeys(series.index, "empty_series")
    result: dict[pd.Timestamp, ExclusionReason] = {}
    first = int(found[0])
    for position, timestamp in enumerate(series.index):
        if not bool(valid[position]):
            result[timestamp] = "warmup" if position < first else "interior_gap"
    return result


def align_masked_pair(
    a: pd.Series,
    b: pd.Series,
    *,
    cadence: str = "1d",
) -> MaskedPairAlignment:
    """Align two series on their exact shared UTC timestamps.

    Each coordinate must have a unique, timezone-aware timestamp. If labels
    are naive, localize them to their actual source timezone first; alignment
    converts aware labels to UTC. Observations must be real numbers. Missing
    values in numeric series and nonfinite observations are excluded at shared
    coordinates. Booleans, strings (including numeric strings) and complex
    observations raise ``ValueError`` for the entire input.
    The caller supplies the cadence (default ``1d``). Given at least two shared
    timestamps, ``1d`` and ``1h`` audit the grid from the first shared coordinate
    through the last, independently of value validity. Both grid construction
    and the missing-coordinate list can grow with the full time span.
    Extra off-grid coordinates make the grid incomplete and retain any finite
    pair. The missing list can be empty when the audit is skipped or there
    are extra coordinates without missing expected ones.

    Invalid series or timestamp coordinates raise ``ValueError``. Converting an
    oversized observation to float64 can raise ``OverflowError``. Other cadence
    strings return an alignment with ``cadence="unsupported"`` and no grid audit.
    """
    if not isinstance(a, pd.Series) or not isinstance(b, pd.Series):
        raise ValueError("both inputs must be pandas Series")
    a_index = _utc_index(a.index, _X)
    b_index = _utc_index(b.index, _Y)
    for label, index in ((_X, a_index), (_Y, b_index)):
        if index.has_duplicates:
            raise ValueError(f"series {label} has duplicate timestamps")
    left = _numeric(a, _X)
    right = _numeric(b, _Y)
    left.index = a_index
    right.index = b_index
    # Classify warm-up by chronological position, not by incoming row order;
    # timestamps themselves are never renumbered or shifted.
    left = left.sort_index()
    right = right.sort_index()

    # Compare individual timestamps before combining indexes. Converting a
    # whole microsecond index to nanoseconds can overflow on a non-shared date.
    left_rows = {timestamp: i for i, timestamp in enumerate(left.index)}
    right_rows = {timestamp: i for i, timestamp in enumerate(right.index)}
    shared = sorted(left_rows.keys() & right_rows.keys())
    left_common = left.take([left_rows[t] for t in shared])
    common = pd.DatetimeIndex(left_common.index)
    right_common = right.take([right_rows[t] for t in shared]).set_axis(common)
    frame = pd.concat([left_common.rename(_X), right_common.rename(_Y)], axis=1)
    left_reasons = _reason_map(left)
    right_reasons = _reason_map(right)
    excluded: list[ExcludedObservation] = []
    for timestamp in sorted(left_rows.keys() - right_rows.keys()):
        excluded.append(ExcludedObservation(timestamp.isoformat(), _Y, "not_in_b"))
    for timestamp in sorted(right_rows.keys() - left_rows.keys()):
        excluded.append(ExcludedObservation(timestamp.isoformat(), _X, "not_in_a"))
    for timestamp in common:
        reason = left_reasons.get(timestamp)
        if reason is not None:
            excluded.append(ExcludedObservation(timestamp.isoformat(), _X, reason))
        reason = right_reasons.get(timestamp)
        if reason is not None:
            excluded.append(ExcludedObservation(timestamp.isoformat(), _Y, reason))

    finite = np.isfinite(frame.to_numpy(dtype="float64"))
    valid = np.all(finite, axis=1)
    mask = tuple(bool(value) for value in valid)
    paired = frame.iloc[valid]

    missing: tuple[str, ...] = ()
    complete = False
    if cadence in _FREQUENCIES and len(common) >= 2:
        expected = pd.date_range(
            common[0],
            common[-1],
            freq=_FREQUENCIES[cadence],
            tz="UTC",
            unit=common.unit,
        )
        missing = tuple(
            timestamp.isoformat() for timestamp in expected.difference(common)
        )
        complete = not missing and len(common) == len(expected)

    def count(reason: ExclusionReason, side: str) -> int:
        return sum(
            1 for item in excluded if item.absent_from == side and item.reason == reason
        )

    return MaskedPairAlignment(
        common=frame,
        paired=paired,
        valid_mask=mask,
        original_lengths={_X: int(len(left)), _Y: int(len(right))},
        excluded=tuple(excluded),
        overlap=int(len(common)),
        valid_count=int(len(paired)),
        warmup_excluded={_X: count("warmup", _X), _Y: count("warmup", _Y)},
        gap_excluded={
            _X: count("interior_gap", _X) + count("empty_series", _X),
            _Y: count("interior_gap", _Y) + count("empty_series", _Y),
        },
        missing_timestamps=missing,
        cadence=cadence if cadence in _FREQUENCIES else "unsupported",
        cadence_complete=complete,
        calendar_policy="exact_utc_intersection_no_fill",
        timezone="UTC",
    )


def _fixed_cadence(nanoseconds: int) -> str:
    if nanoseconds == pd.Timedelta(days=1).value:
        return "1d"
    if nanoseconds == pd.Timedelta(hours=1).value:
        return "1h"
    try:
        return f"{nanoseconds}ns"
    except ValueError:
        # Normalizing the multiplier to nanoseconds can exceed Python's
        # integer-to-decimal conversion limit even when the input fitted.
        return "unsupported"


def declared_cadence(frequency: object) -> str:
    """Normalize equivalent fixed durations and preserve calendar-month suffixes."""
    if not isinstance(frequency, str):
        return "unsupported"
    duration = bar_duration_ns(frequency)
    if duration is not None:
        return _fixed_cadence(duration)
    return calendar_month_frequency(frequency) or "unsupported"


def infer_cadence(index: pd.DatetimeIndex) -> str:
    """Identify the observed spacing in at least two timezone-aware timestamps.

    Missing, unordered, duplicate or unequally spaced timestamps give
    ``unsupported``. Even perfectly regular observations may omit every other
    point of a finer declared schedule.
    """
    if len(index) < 2 or index.hasnans or index.tz is None:
        return "unsupported"
    # Subtract in Python integers so distant dates do not overflow int64.
    steps = (
        end - start for start, end in pairwise(map(int, index.to_numpy(dtype="int64")))
    )
    first = next(steps)
    if first <= 0 or any(step != first for step in steps):
        return "unsupported"
    return _fixed_cadence(first * pd.Timedelta(1, unit=index.unit).value)
