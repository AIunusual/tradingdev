"""Implied independent trials for a correlated fixed-grid search.

Bailey and Lopez de Prado (2014), Appendix A.3, estimate how many independent
trials an ``M``-trial search contains. With the equal-weighted average
off-diagonal correlation ``rho`` of the trials' return series (Eq. 8), the
implied number of independent trials is

``N = rho + (1 - rho) * M``  (Eq. 9)

so ``rho = 1`` (identical trials) gives ``N = 1`` and ``rho = 0`` gives
``N = M``. The estimate is an interpolation between those endpoints, not the
number of statistical factors behind the returns.

This module is pure computation. It takes already aligned per-trial return
series and never reads runs, artifacts, or caches. Callers own the evidence
gates: the series must come from the same verified training scope, the same
frequency, annualisation, risk-free rate, capital and cost basis, and the same
observation grid. A scalar Sharpe list cannot supply these correlations.

Limits, following the paper and the project's inference floor:

* Fewer than ``MIN_TRIAL_OBSERVATIONS`` common observations is refused; a
  correlation on a handful of periods is not evidence.
* More than ``MAX_TRIAL_COUNT`` trials is refused to bound the ``O(M**2 * T)``
  work and the ``O(M**2)`` correlation matrix.
* More trials than common observations is refused: the paper notes that the
  sample correlation matrix is then ill-conditioned and the average
  correlation may itself be overfit.
* Every trial must have a varying, finite series. Constant and unaligned
  series keep their own unavailable reason instead of being dropped, zero
  filled, or treated as independent.

The result is capped at ``M``. Eq. 9 extrapolates above ``M`` when the
average correlation is negative (perfectly opposed trials give ``M + 1``), but
a search cannot contain more independent trials than trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from tradingdev.domain.statistics._scaling import rescaled_columns
from tradingdev.domain.statistics._validation import positive_int, real_array

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt


MIN_TRIAL_OBSERVATIONS = 20
MAX_TRIAL_COUNT = 1000
METHOD: Literal["average_correlation"] = "average_correlation"
METHOD_VERSION = "blp-2014-a3-v1"

_ASSUMPTIONS = (
    "Trial returns are aligned daily excess returns on one frozen basis.",
    "Correlation is Pearson linear dependence; non-linear dependence is not captured.",
    "Independent trials interpolate between 1 and M by the equal-weighted "
    "average off-diagonal correlation (Bailey and Lopez de Prado 2014, Eq. 9).",
)

EffectiveTrialsReason = Literal[
    "incomplete_population",
    "insufficient_observations",
    "search_population_too_large",
    "search_exceeds_observations",
    "unaligned_series",
    "constant_returns",
    "undefined_correlation",
]


@dataclass(frozen=True)
class EffectiveTrials:
    """Implied independent trials for one complete, aligned search population.

    Attributes:
        method: Estimation family; currently only the paper's average
            correlation method.
        method_version: Version of this implementation's fixed rules, so a
            saved result can be interpreted after the code changes.
        raw_attempted: Recorded attempts in the search, including any trial
            without a usable series. Equal to ``comparable_trials`` for an
            available estimate.
        comparable_trials: Trials whose return series entered the estimate.
        observations: Common number of daily observations per trial.
        average_correlation: Equal-weighted mean of the off-diagonal Pearson
            correlations; ``None`` for a single trial, where no pair exists.
        effective_trials: Implied independent trials ``N`` in ``[1, M]``.
        assumptions: Short statements a reader needs to interpret the number.
    """

    method: Literal["average_correlation"]
    method_version: str
    raw_attempted: int
    comparable_trials: int
    observations: int
    average_correlation: float | None
    effective_trials: float
    assumptions: tuple[str, ...] = _ASSUMPTIONS


@dataclass(frozen=True)
class EffectiveTrialsUnavailable:
    """Why an implied trial count cannot be estimated, with the observed size.

    Attributes:
        reason: Which condition failed, checked in the order documented by
            :func:`estimate_effective_trials`.
        raw_attempted: Recorded attempts supplied by the caller.
        comparable_trials: Series supplied to this call, before any refusal.
        observations: Common length when the series align, otherwise ``0``.
        detail: One sentence naming the failing trial or size.
    """

    reason: EffectiveTrialsReason
    raw_attempted: int
    comparable_trials: int
    observations: int
    detail: str


def estimate_effective_trials(
    trial_returns: Iterable[Iterable[float]],
    *,
    raw_attempted: int,
) -> EffectiveTrials | EffectiveTrialsUnavailable:
    """Estimate implied independent trials from aligned trial return series.

    ``trial_returns`` holds one series per recorded trial, in grid order, and
    every series must have the same length. ``raw_attempted`` is the saved
    search size; it must equal the number of supplied series for an available
    estimate, because dropping a trial would understate the search and
    under-correct the selection hurdle.

    Refusals are checked in this order, so the first that applies wins:

    * ``"search_population_too_large"``: more than ``MAX_TRIAL_COUNT`` series.
    * ``"incomplete_population"``: fewer series than ``raw_attempted``.
    * ``"unaligned_series"``: series of different lengths.
    * ``"insufficient_observations"``: fewer than
      ``MIN_TRIAL_OBSERVATIONS`` common observations.
    * ``"search_exceeds_observations"``: more trials than common observations.
    * ``"constant_returns"``: a trial series has no dispersion, so its
      correlation is undefined.
    * ``"undefined_correlation"``: the computed correlations are not finite.

    A single trial is available with ``effective_trials == 1`` and
    ``average_correlation is None``: there is no selection to deflate.

    Raises:
        ValueError: If ``raw_attempted`` is not a positive built-in integer,
            a series is not numeric, is not one-dimensional, or more series
            are supplied than ``raw_attempted``.
    """
    raw = positive_int(raw_attempted, "raw_attempted")
    series = [
        _series(values, position) for position, values in enumerate(trial_returns)
    ]
    supplied = len(series)
    if supplied > raw:
        raise ValueError("raw_attempted must not be smaller than the trial returns")
    if supplied > MAX_TRIAL_COUNT:
        return _unavailable(
            "search_population_too_large",
            raw,
            supplied,
            0,
            f"{supplied} trial series exceed the {MAX_TRIAL_COUNT}-trial bound",
        )
    if supplied < raw:
        return _unavailable(
            "incomplete_population",
            raw,
            supplied,
            0,
            f"{supplied} aligned series for {raw} recorded attempts",
        )
    lengths = {int(values.size) for values in series}
    if len(lengths) != 1:
        return _unavailable(
            "unaligned_series",
            raw,
            supplied,
            0,
            "trial return series have different lengths: "
            + ", ".join(str(length) for length in sorted(lengths)),
        )
    observations = lengths.pop()
    if observations < MIN_TRIAL_OBSERVATIONS:
        return _unavailable(
            "insufficient_observations",
            raw,
            supplied,
            observations,
            f"{observations} common observations, fewer than the "
            f"{MIN_TRIAL_OBSERVATIONS} required",
        )
    if supplied > observations:
        return _unavailable(
            "search_exceeds_observations",
            raw,
            supplied,
            observations,
            f"{supplied} trials exceed {observations} common observations",
        )
    matrix = np.vstack(series)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("trial returns must be finite")
    if supplied == 1:
        return EffectiveTrials(
            method=METHOD,
            method_version=METHOD_VERSION,
            raw_attempted=raw,
            comparable_trials=1,
            observations=observations,
            average_correlation=None,
            effective_trials=1.0,
        )

    constant = np.flatnonzero(matrix.max(axis=1) == matrix.min(axis=1))
    if constant.size:
        positions = ", ".join(str(int(position)) for position in constant[:5])
        return _unavailable(
            "constant_returns",
            raw,
            supplied,
            observations,
            f"constant trial returns at positions {positions}",
        )

    # Correlation is scale invariant; per-column rescaling keeps the
    # covariance products away from overflow and underflow.
    scaled = rescaled_columns(matrix.T).T
    correlations = np.corrcoef(scaled)
    if not np.all(np.isfinite(correlations)):
        return _unavailable(
            "undefined_correlation",
            raw,
            supplied,
            observations,
            "the trial correlation matrix has a non-finite entry",
        )
    pairs = supplied * (supplied - 1)
    # Eq. 8: (sum of all entries - M) / (M * (M - 1)), the equal-weighted
    # mean of the off-diagonal correlations.
    average = float((float(correlations.sum()) - supplied) / pairs)
    effective = average + (1.0 - average) * supplied
    # Eq. 9 can exceed M when rho is negative (rho = -1 gives M + 1). A
    # search cannot contain more independent trials than trials, so the
    # documented cap applies; the lower endpoint is 1.
    effective = min(max(effective, 1.0), float(supplied))
    return EffectiveTrials(
        method=METHOD,
        method_version=METHOD_VERSION,
        raw_attempted=raw,
        comparable_trials=supplied,
        observations=observations,
        average_correlation=average,
        effective_trials=effective,
    )


def _series(values: Iterable[float], position: int) -> npt.NDArray[np.float64]:
    """One trial's returns as a one-dimensional float array.

    A generator has no ``dtype`` and ``np.asarray`` would treat it as one
    object element. Materialize iterables without a dtype first; keep
    dtype-bearing inputs so ``real_array`` still sees their original values
    for the boolean check. A two-dimensional trial would otherwise make
    ``vstack`` produce more rows than the supplied trial count.
    """
    materialized = (
        values if getattr(values, "dtype", None) is not None else list(values)
    )
    array = real_array(materialized, f"trial returns {position}")
    if array.ndim != 1:
        raise ValueError(f"trial returns {position} must be one-dimensional")
    return array


def _unavailable(
    reason: EffectiveTrialsReason,
    raw_attempted: int,
    comparable_trials: int,
    observations: int,
    detail: str,
) -> EffectiveTrialsUnavailable:
    return EffectiveTrialsUnavailable(
        reason=reason,
        raw_attempted=raw_attempted,
        comparable_trials=comparable_trials,
        observations=observations,
        detail=detail,
    )
