"""Fixed-seed calibration matrix for implied independent trials and the DSR.

The matrix fixes the seed, sample size, candidate count, trial bound and error
standard so the measured numbers can be reproduced and quoted as the method's
validated range. It uses three known designs:

* independent trials: the implied count should stay at ``M`` and the DSR should
  remove the selection inflation, centring near 0.5 under a zero true Sharpe;
* fully duplicated trials: every series is identical, so ``N = 1`` and the DSR
  equals the PSR, which is calibrated at the nominal 5% tail;
* group-correlated trials: four groups of ten with within-group correlation
  0.9. The paper's linear interpolation gives an analytic ``N`` near 31.9 for
  ``M = 40``; the resulting DSR is expected to be conservative because the
  average-correlation interpolation is not the number of common factors.

The DSR is a probability, not a p-value with a uniform null distribution. The
calibration claim measured here is therefore: under a zero true Sharpe the DSR
of the selected trial is centred near 0.5, while the uncorrected PSR is near 1,
and the 0.95 threshold is crossed no more often than its nominal 5%.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tradingdev.domain.statistics.sharpe import (
    deflated_sharpe_ratio_with_effective_trials,
    sharpe_ratio,
)
from tradingdev.domain.statistics.trials import (
    EffectiveTrials,
    estimate_effective_trials,
)

SEED = 20261205
TRIALS = 40
OBSERVATIONS = 500
REPLICATIONS = 300
GROUPS = 4
GROUP_SIZE = 10
WITHIN_GROUP_CORRELATION = 0.9
PERIODS_PER_YEAR = 365.0
TAIL = 0.95


def _group_correlation() -> float:
    """Population average correlation of the block design, from its definition."""
    within_pairs = GROUPS * math.comb(GROUP_SIZE, 2)
    total_pairs = math.comb(TRIALS, 2)
    return within_pairs * WITHIN_GROUP_CORRELATION / total_pairs


def _analytic_group_trials() -> float:
    average = _group_correlation()
    return average + (1.0 - average) * TRIALS


def _returns(kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "independent":
        return rng.normal(0.0, 1.0, (TRIALS, OBSERVATIONS))
    if kind == "duplicated":
        return np.repeat(rng.normal(0.0, 1.0, (1, OBSERVATIONS)), TRIALS, axis=0)
    factors = rng.normal(0.0, 1.0, (GROUPS, OBSERVATIONS))
    series = np.empty((TRIALS, OBSERVATIONS))
    root = math.sqrt(WITHIN_GROUP_CORRELATION)
    residual = math.sqrt(1.0 - WITHIN_GROUP_CORRELATION)
    for group in range(GROUPS):
        for member in range(GROUP_SIZE):
            series[group * GROUP_SIZE + member] = root * factors[group] + (
                residual * rng.normal(0.0, 1.0, OBSERVATIONS)
            )
    return series


_SCENARIO_SEEDS = {"independent": 0, "duplicated": 1, "group": 2}


def _simulate(kind: str) -> tuple[list[float], list[float], list[float]]:
    rng = np.random.default_rng([SEED, _SCENARIO_SEEDS[kind]])
    counts: list[float] = []
    dsrs: list[float] = []
    psrs: list[float] = []
    for _ in range(REPLICATIONS):
        series = _returns(kind, rng)
        sharpes: list[float] = []
        for row in series:
            value = sharpe_ratio(row, periods_per_year=PERIODS_PER_YEAR)
            assert value is not None
            sharpes.append(value)
        estimate = estimate_effective_trials(series, raw_attempted=TRIALS)
        assert isinstance(estimate, EffectiveTrials)
        selected = int(np.argmax(sharpes))
        result = deflated_sharpe_ratio_with_effective_trials(
            series[selected],
            sharpes,
            periods_per_year=PERIODS_PER_YEAR,
            raw_attempted=TRIALS,
            effective_trials=estimate.effective_trials,
        )
        assert result is not None
        counts.append(estimate.effective_trials)
        dsrs.append(result.dsr)
        psrs.append(result.psr_vs_zero)
    return counts, dsrs, psrs


@pytest.fixture(scope="module")
def matrix() -> dict[str, tuple[list[float], list[float], list[float]]]:
    return {kind: _simulate(kind) for kind in ("independent", "duplicated", "group")}


def test_implied_trials_follow_the_known_designs(
    matrix: dict[str, tuple[list[float], list[float], list[float]]],
) -> None:
    independent = float(np.mean(matrix["independent"][0]))
    duplicated = matrix["duplicated"][0]
    grouped = float(np.mean(matrix["group"][0]))

    # Independent trials keep the raw count; finite-sample correlation only
    # nudges the mean below M, and the documented cap keeps it at most M.
    assert 0.97 * TRIALS <= independent < TRIALS
    assert duplicated == pytest.approx([1.0] * REPLICATIONS)
    # The block design has a hand-derived average correlation, so its implied
    # count is an independent expected value, not a copy of the output.
    assert grouped == pytest.approx(_analytic_group_trials(), abs=1.0)
    assert 1.0 < grouped < independent


def test_selection_correction_is_centred_and_conservative(
    matrix: dict[str, tuple[list[float], list[float], list[float]]],
) -> None:
    for kind in ("independent", "duplicated", "group"):
        dsrs = np.asarray(matrix[kind][1])
        psrs = np.asarray(matrix[kind][2])
        tail_rate = float(np.mean(dsrs >= TAIL))
        # Nominal 5%; a conservative method may cross less often, never more
        # than the Monte Carlo error allows.
        assert tail_rate <= 0.05 + 2.0 * math.sqrt(0.05 * 0.95 / REPLICATIONS)

        if kind == "independent":
            # Uncorrected PSR is inflated by the maximum of 40 trials; the
            # DSR should remove that inflation and centre near one half.
            assert float(np.median(psrs)) >= 0.90
            assert float(np.median(dsrs)) == pytest.approx(0.5, abs=0.08)
            assert float(np.mean(psrs)) - float(np.mean(dsrs)) >= 0.30
        elif kind == "duplicated":
            # With one independent trial the DSR is the PSR and the nominal
            # tail rate is the calibration reference.
            assert float(np.median(dsrs)) == pytest.approx(0.5, abs=0.10)
        else:
            # The average-correlation interpolation treats four groups as
            # about 32 trials, so the correction is conservative rather than
            # anti-conservative. This is the measured limitation, not a pass.
            assert float(np.median(dsrs)) <= 0.50
