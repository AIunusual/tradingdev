"""Tests for the implied independent-trial estimate of a correlated search."""

import math

import numpy as np
import pytest

from tradingdev.domain.statistics.trials import (
    MAX_TRIAL_COUNT,
    MIN_TRIAL_OBSERVATIONS,
    EffectiveTrials,
    EffectiveTrialsUnavailable,
    estimate_effective_trials,
)


def _estimate(
    series: list[list[float]], *, raw_attempted: int | None = None
) -> EffectiveTrials:
    result = estimate_effective_trials(
        series, raw_attempted=len(series) if raw_attempted is None else raw_attempted
    )
    assert isinstance(result, EffectiveTrials)
    return result


def _refusal(
    series: list[list[float]], *, raw_attempted: int | None = None
) -> EffectiveTrialsUnavailable:
    result = estimate_effective_trials(
        series, raw_attempted=len(series) if raw_attempted is None else raw_attempted
    )
    assert isinstance(result, EffectiveTrialsUnavailable)
    return result


def _repeat(values: list[float], times: int = 4) -> list[float]:
    """Repeat a pattern while preserving its sample correlation."""
    return values * times


class TestEffectiveTrials:
    def test_single_trial_has_no_pair_to_correlate(self) -> None:
        result = _estimate([[0.01, -0.02, 0.03] * 7])

        assert result.comparable_trials == 1
        assert result.observations == 21
        assert result.average_correlation is None
        assert result.effective_trials == 1.0
        assert result.raw_attempted == 1
        assert "Pearson" in result.assumptions[1]

    def test_identical_trials_collapse_to_one_independent_trial(self) -> None:
        series = [0.01, -0.02, 0.03, 0.0] * 6
        result = _estimate([series, list(series), list(series)])

        assert result.average_correlation == pytest.approx(1.0)
        assert result.effective_trials == 1.0

    def test_orthogonal_trials_keep_the_raw_count(self) -> None:
        # Deviations from each mean are orthogonal, so the sample
        # correlation is exactly zero and Eq. 9 returns M.
        x = _repeat([1.0, 2.0, 3.0, 4.0, 5.0])
        y = _repeat([2.0, 1.0, 0.0, 1.0, 2.0])

        result = _estimate([x, y])

        assert result.average_correlation == pytest.approx(0.0, abs=1e-12)
        assert result.effective_trials == pytest.approx(2.0, abs=1e-12)

    def test_half_correlated_pair_interpolates_linearly(self) -> None:
        # x = [1..5]; y = x + sqrt(3) * e with e orthogonal to x and to the
        # constant, so the sample correlation is 1 / sqrt(1 + 3) = 0.5.
        root = math.sqrt(3.0)
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        noise = [1.0, -2.0, 0.0, 2.0, -1.0]
        y = [value + root * error for value, error in zip(x, noise, strict=True)]

        result = _estimate([_repeat(x), _repeat(y)])

        assert result.average_correlation == pytest.approx(0.5, abs=1e-12)
        assert result.effective_trials == pytest.approx(1.5, abs=1e-12)

    def test_negative_average_correlation_is_capped_at_the_trial_count(self) -> None:
        # Perfectly opposed trials give rho = -1, where Eq. 9 would
        # extrapolate to M + 1. A search cannot contain more independent
        # trials than trials, so the documented cap applies.
        result = _estimate(
            [_repeat([1.0, 2.0, 3.0, 4.0, 5.0]), _repeat([5.0, 4.0, 3.0, 2.0, 1.0])]
        )

        assert result.average_correlation == pytest.approx(-1.0)
        assert result.effective_trials == 2.0

    def test_same_inputs_are_deterministic(self) -> None:
        series = [[0.01, -0.02, 0.03, 0.0] * 6, [0.02, 0.01, -0.01, 0.0] * 6]

        assert _estimate(series) == _estimate(series)

    def test_incomplete_population_is_not_estimated(self) -> None:
        series = [[0.01, -0.02, 0.03] * 7, [0.02, 0.01, -0.01] * 7]

        result = _refusal(series, raw_attempted=3)

        assert result.reason == "incomplete_population"
        assert result.raw_attempted == 3
        assert result.comparable_trials == 2
        assert "2 aligned series for 3 recorded attempts" in result.detail

    def test_no_series_is_an_incomplete_population(self) -> None:
        result = _refusal([], raw_attempted=1)

        assert result.reason == "incomplete_population"
        assert result.comparable_trials == 0

    def test_unaligned_series_is_refused_with_its_lengths(self) -> None:
        result = _refusal([[0.01, -0.02, 0.03] * 7, [0.02, 0.01] * 10])

        assert result.reason == "unaligned_series"
        assert result.observations == 0
        assert "20, 21" in result.detail

    def test_short_common_period_is_refused(self) -> None:
        result = _refusal([[0.01, -0.02] * 9, [0.02, 0.01] * 9])

        assert result.reason == "insufficient_observations"
        assert result.observations == MIN_TRIAL_OBSERVATIONS - 2
        assert str(MIN_TRIAL_OBSERVATIONS) in result.detail

    def test_more_trials_than_observations_is_refused(self) -> None:
        observations = MIN_TRIAL_OBSERVATIONS
        series = [
            [0.01 * ((index + step) % 3 - 1) for step in range(observations)]
            for index in range(observations + 1)
        ]

        result = _refusal(series)

        assert result.reason == "search_exceeds_observations"
        assert result.comparable_trials == observations + 1
        assert result.observations == observations

    def test_constant_trial_returns_are_refused_not_dropped(self) -> None:
        series = [[0.01, -0.02, 0.03] * 7, [0.5] * 21]

        result = _refusal(series)

        assert result.reason == "constant_returns"
        assert "positions 1" in result.detail

    def test_trial_bound_is_refused_before_reading_the_matrix(self) -> None:
        series = [[0.01]] * (MAX_TRIAL_COUNT + 1)

        result = _refusal(series)

        assert result.reason == "search_population_too_large"
        assert str(MAX_TRIAL_COUNT) in result.detail

    def test_non_finite_correlation_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Defensive path: the inputs are finite and varying, but the computed
        # correlation matrix is not. It must not become an estimate.
        def broken(_: object) -> np.ndarray:
            return np.array([[1.0, math.nan], [math.nan, 1.0]])

        monkeypatch.setattr("tradingdev.domain.statistics.trials.np.corrcoef", broken)

        result = _refusal([[0.01, -0.02, 0.03] * 7, [0.02, 0.01, -0.01] * 7])

        assert result.reason == "undefined_correlation"
        assert "non-finite" in result.detail

    def test_non_finite_returns_raise(self) -> None:
        with pytest.raises(ValueError, match="trial returns must be finite"):
            estimate_effective_trials(
                [[0.01, -0.02, 0.03] * 7, [0.01, math.inf, 0.03] * 7],
                raw_attempted=2,
            )

    def test_single_non_finite_series_raises(self) -> None:
        # The single-trial path is not exempt from the finiteness contract.
        with pytest.raises(ValueError, match="trial returns must be finite"):
            estimate_effective_trials(
                [[0.01, math.nan, 0.03] * 7],
                raw_attempted=1,
            )

    def test_generator_trial_series_is_materialized(self) -> None:
        # A generator satisfies Iterable[Iterable[float]] but has no dtype;
        # it must not be read as one object element.
        result = estimate_effective_trials(
            [(value for value in [0.01, -0.02, 0.03] * 7)],
            raw_attempted=1,
        )

        assert isinstance(result, EffectiveTrials)
        assert result.observations == 21
        assert result.effective_trials == 1.0

    def test_two_dimensional_trial_series_is_refused(self) -> None:
        with pytest.raises(ValueError, match="one-dimensional"):
            estimate_effective_trials(
                [np.array([[0.01] * 20, [0.02] * 20])],
                raw_attempted=1,
            )

    def test_boolean_returns_raise(self) -> None:
        with pytest.raises(ValueError, match="must be numbers"):
            estimate_effective_trials(
                [[0.01, True, 0.03] * 7, [0.01, 0.02, 0.03] * 7],
                raw_attempted=2,
            )

    def test_more_series_than_recorded_attempts_raises(self) -> None:
        with pytest.raises(ValueError, match="raw_attempted must not be smaller"):
            estimate_effective_trials(
                [[0.01, 0.02] * 10, [0.02, 0.01] * 10], raw_attempted=1
            )

    @pytest.mark.parametrize("raw_attempted", [True, 1.0, "2"])
    def test_raw_attempted_requires_a_positive_integer(
        self, raw_attempted: object
    ) -> None:
        with pytest.raises(
            ValueError, match="raw_attempted must be a positive integer"
        ):
            estimate_effective_trials(
                [[0.01, 0.02] * 10],
                raw_attempted=raw_attempted,  # type: ignore[arg-type]
            )
