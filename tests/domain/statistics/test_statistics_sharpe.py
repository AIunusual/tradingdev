"""Tests for the Sharpe ratio, its bootstrap interval, PSR, and DSR."""

import itertools
import math
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from arch.bootstrap import IIDBootstrap, optimal_block_length

from tradingdev.domain.statistics.periods import period_returns
from tradingdev.domain.statistics.sharpe import (
    MIN_BOOTSTRAP_OBSERVATIONS,
    IntervalUnavailable,
    SharpeInterval,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_with_effective_trials,
    probabilistic_sharpe_ratio,
    sharpe_interval_outcome,
    sharpe_ratio,
)

_DAILY = 365.0
_MONTHLY = 12.0


def _ar1(n: int, phi: float, seed: int) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0, 0.01, n)
    values = np.empty(n)
    values[0] = shocks[0]
    for t in range(1, n):
        values[t] = phi * values[t - 1] + shocks[t]
    return values + 0.0005


def _regime_returns(seed: int, n: int = 1000) -> npt.NDArray[np.float64]:
    """Returns whose volatility switches between two regimes, as in review.

    Each period the regime switches with probability 0.01; the standard
    deviations are 0.001 and 0.02 and the innovations are independent, so
    the returns are nearly uncorrelated while their volatility persists.
    """
    rng = np.random.default_rng(seed)
    state = np.empty(n, dtype=int)
    state[0] = rng.integers(2)
    switches = rng.random(n - 1) < 0.01
    for t in range(1, n):
        state[t] = 1 - state[t - 1] if switches[t - 1] else state[t - 1]
    return 0.01 + np.where(state, 0.02, 0.001) * rng.normal(size=n)


# Per-period Sharpe of _regime_returns, from its stationary distribution.
_REGIME_SHARPE = 0.01 / math.sqrt((0.02**2 + 0.001**2) / 2)


def _annual_sharpe(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.array([np.mean(values) / np.std(values, ddof=1) * math.sqrt(_DAILY)])


class TestSharpeRatio:
    def test_known_value(self) -> None:
        returns = [0.01, -0.01, 0.02, 0.0]
        expected = np.mean(returns) / np.std(returns, ddof=1) * math.sqrt(_DAILY)

        assert sharpe_ratio(returns, periods_per_year=_DAILY) == pytest.approx(expected)

    def test_accepts_numpy_arrays(self) -> None:
        returns = np.array([0.01, -0.01, 0.02, 0.0])

        assert sharpe_ratio(returns, periods_per_year=252.0) == pytest.approx(
            sharpe_ratio(list(returns), periods_per_year=252.0)
        )


class TestFrequencyDependence:
    def test_same_curve_gives_different_annualised_sharpe_per_frequency(
        self,
    ) -> None:
        """Daily and monthly Sharpe of one equity curve differ, by design.

        This is expected behaviour, not a bug. Annualising with
        ``sqrt(periods_per_year)`` assumes independent periods, but these
        daily returns are positively autocorrelated (AR(1), phi = 0.5), so a
        month's return varies more than 30 independent days would and the
        monthly figure comes out systematically lower, about
        ``sqrt((1 - phi) / (1 + phi)) = 0.58`` times the daily one in theory.
        Monthly returns are also compounded rather than summed. Thirty years
        keep the 360 monthly returns from drowning the effect in sampling
        noise: across 40 seeds the ratio stayed between 0.63 and 0.79, so
        the assertion does not hinge on this seed. The test exists so that nobody
        "fixes" the two numbers into agreement: report the frequency with
        every Sharpe ratio and compare Sharpes only at the same frequency.
        """
        daily_returns = _ar1(30 * 365, 0.5, seed=3) + 0.0003
        equity = 10_000.0 * np.cumprod(1.0 + daily_returns)
        days = pd.date_range("1990-01-01", periods=len(equity), freq="D", tz="UTC")

        daily = sharpe_ratio(
            period_returns(equity, days, "daily"), periods_per_year=_DAILY
        )
        monthly = sharpe_ratio(
            period_returns(equity, days, "monthly"), periods_per_year=_MONTHLY
        )

        assert daily is not None
        assert monthly is not None
        assert monthly != pytest.approx(daily, rel=0.1)
        assert 0.0 < monthly < 0.85 * daily


class TestProbabilisticSharpeRatio:
    def test_benchmark_equal_to_estimate_gives_one_half(self) -> None:
        returns = np.random.default_rng(1).normal(0.001, 0.01, 500)
        per_period = float(np.mean(returns) / np.std(returns, ddof=1))

        psr = probabilistic_sharpe_ratio(returns, benchmark_sr=per_period)
        assert psr == pytest.approx(0.5)

    def test_matches_normal_closed_form_on_iid_normal_returns(self) -> None:
        returns = np.random.default_rng(2).normal(0.0005, 0.01, 2_000)
        sr = float(np.mean(returns) / np.std(returns, ddof=1))
        expected = NormalDist().cdf(
            sr * math.sqrt(len(returns) - 1) / math.sqrt(1.0 + sr**2 / 2.0)
        )

        psr = probabilistic_sharpe_ratio(returns)
        assert psr == pytest.approx(expected, abs=0.02)

    def test_strong_edges_are_near_certain(self) -> None:
        rng = np.random.default_rng(3)
        winning = rng.normal(0.002, 0.01, 1_000)

        assert probabilistic_sharpe_ratio(winning) == pytest.approx(1.0, abs=1e-3)
        assert probabilistic_sharpe_ratio(-winning) == pytest.approx(0.0, abs=1e-3)

    def test_is_calibrated_under_a_zero_true_sharpe(self) -> None:
        rng = np.random.default_rng(4)
        psrs = [
            probabilistic_sharpe_ratio(rng.normal(0.0, 0.01, 250)) for _ in range(800)
        ]
        values = np.array([p for p in psrs if p is not None])

        assert values.size == 800
        assert np.mean(values > 0.95) == pytest.approx(0.05, abs=0.025)
        assert np.mean(values) == pytest.approx(0.5, abs=0.05)

    def test_decreases_with_benchmark(self) -> None:
        returns = np.random.default_rng(5).normal(0.001, 0.01, 500)
        psrs = [
            probabilistic_sharpe_ratio(returns, benchmark_sr=b)
            for b in (-0.05, 0.0, 0.05, 0.1)
        ]

        assert all(p is not None for p in psrs)
        assert psrs == sorted(psrs, reverse=True)  # type: ignore[type-var]

    def test_negative_skew_lowers_probability(self) -> None:
        noise = np.random.default_rng(6).exponential(0.01, 1_000)
        noise -= noise.mean()
        right_skewed = 0.001 + noise
        left_skewed = 0.001 - noise

        right = probabilistic_sharpe_ratio(right_skewed)
        left = probabilistic_sharpe_ratio(left_skewed)
        assert right is not None
        assert left is not None
        assert left < right


class TestConfidenceInterval:
    def test_autocorrelated_returns_widen_the_interval(self) -> None:
        returns = _ar1(1_000, 0.6, seed=7)
        interval = sharpe_interval_outcome(returns, periods_per_year=_DAILY, seed=11)
        assert isinstance(interval, SharpeInterval)

        iid = IIDBootstrap(returns, seed=np.random.default_rng(11))
        draws = iid.apply(_annual_sharpe, 1_000)[:, 0]
        iid_lower, iid_upper = np.quantile(draws, [0.025, 0.975])

        assert interval.block_size > 1
        assert interval.upper - interval.lower > 1.5 * (iid_upper - iid_lower)
        assert interval.lower < interval.sharpe < interval.upper

    def test_interval_fields(self) -> None:
        returns = np.random.default_rng(8).normal(0.001, 0.01, 400)
        interval = sharpe_interval_outcome(
            returns, periods_per_year=_DAILY, confidence=0.9, reps=200, seed=1
        )

        assert isinstance(interval, SharpeInterval)
        assert interval.sharpe == pytest.approx(
            sharpe_ratio(returns, periods_per_year=_DAILY)
        )
        assert interval.confidence == pytest.approx(0.9)
        assert interval.reps == 200
        assert interval.valid_reps == 200
        assert interval.block_size >= 1
        assert interval.lower < interval.upper

    def test_seed_makes_the_interval_reproducible(self) -> None:
        returns = _ar1(300, 0.3, seed=9)
        first = sharpe_interval_outcome(returns, periods_per_year=_DAILY, seed=5)
        second = sharpe_interval_outcome(returns, periods_per_year=_DAILY, seed=5)

        assert isinstance(first, SharpeInterval)
        assert first == second


class TestDegenerateReturns:
    @pytest.mark.parametrize("returns", [[], [0.01]], ids=["empty", "single"])
    def test_too_few_returns(self, returns: list[float]) -> None:
        assert sharpe_ratio(returns, periods_per_year=_DAILY) is None
        assert probabilistic_sharpe_ratio(returns) is None
        outcome = sharpe_interval_outcome(returns, periods_per_year=_DAILY)
        assert isinstance(outcome, IntervalUnavailable)
        assert outcome.reason == "insufficient_observations"
        assert outcome.observations == len(returns)

    def test_too_few_returns_to_bootstrap(self) -> None:
        returns = np.random.default_rng(10).normal(
            0.001, 0.01, MIN_BOOTSTRAP_OBSERVATIONS - 1
        )

        assert sharpe_ratio(returns, periods_per_year=_DAILY) is not None
        assert probabilistic_sharpe_ratio(returns) is not None
        outcome = sharpe_interval_outcome(returns, periods_per_year=_DAILY)
        assert isinstance(outcome, IntervalUnavailable)
        assert outcome.reason == "insufficient_observations"
        assert outcome.estimate is not None

    @pytest.mark.parametrize("value", [0.0, 0.1, -0.003], ids=["zero", "pos", "neg"])
    def test_constant_returns(self, value: float) -> None:
        returns = [value] * 100

        assert sharpe_ratio(returns, periods_per_year=_DAILY) is None
        assert probabilistic_sharpe_ratio(returns) is None


class TestExtremeMagnitudes:
    # Every statistic here is unchanged by a positive scale of the returns.
    # Returns near 1e-170 underflowed the variance to zero and raised
    # ZeroDivisionError; returns near 1e200 overflowed it and gave 0.0.
    @pytest.mark.parametrize("exponent", [-565, 664], ids=["tiny", "huge"])
    def test_power_of_two_scale_leaves_every_result_unchanged(
        self, exponent: int
    ) -> None:
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)
        scaled = np.ldexp(returns, exponent)

        assert sharpe_ratio(scaled, periods_per_year=_DAILY) == sharpe_ratio(
            returns, periods_per_year=_DAILY
        )
        assert probabilistic_sharpe_ratio(scaled) == probabilistic_sharpe_ratio(returns)
        assert sharpe_interval_outcome(
            scaled, periods_per_year=_DAILY, reps=200, seed=0
        ) == sharpe_interval_outcome(returns, periods_per_year=_DAILY, reps=200, seed=0)
        assert deflated_sharpe_ratio(
            scaled, [0.5, 1.0, 1.5], periods_per_year=_DAILY
        ) == deflated_sharpe_ratio(returns, [0.5, 1.0, 1.5], periods_per_year=_DAILY)

    @pytest.mark.parametrize("scale", [1e-170, 1e200], ids=["1e-170", "1e200"])
    def test_reported_magnitudes_match_the_unscaled_sharpe(self, scale: float) -> None:
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)
        expected = sharpe_ratio(returns, periods_per_year=_DAILY)

        sharpe = sharpe_ratio(returns * scale, periods_per_year=_DAILY)

        assert expected is not None
        assert sharpe == pytest.approx(expected, rel=1e-12)
        assert sharpe != 0.0

    @pytest.mark.parametrize("scale", [1e80, 1e-80, 1e150], ids=str)
    def test_moments_inside_the_magnitude_range_do_not_overflow(
        self, scale: float
    ) -> None:
        # A fourth moment overflows above about 1e77 although the returns
        # themselves are far from the float limit.
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)
        expected = probabilistic_sharpe_ratio(returns)

        assert expected is not None
        assert probabilistic_sharpe_ratio(returns * scale) == pytest.approx(
            expected, rel=1e-12
        )

    @pytest.mark.parametrize("scale", [1e100, 1e-100], ids=str)
    def test_block_length_does_not_depend_on_magnitude(self, scale: float) -> None:
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)
        expected = sharpe_interval_outcome(returns, periods_per_year=_DAILY, seed=0)
        outcome = sharpe_interval_outcome(
            returns * scale, periods_per_year=_DAILY, seed=0
        )

        assert isinstance(expected, SharpeInterval)
        assert isinstance(outcome, SharpeInterval)
        assert outcome.block_size == expected.block_size == 3

    @pytest.mark.parametrize("exponent", [-480, -499, 900], ids=str)
    def test_tiny_spread_is_rescaled_by_the_spread(self, exponent: int) -> None:
        # The magnitude alone looked safe, but the squared deviations of a
        # spread 2**-40 times smaller underflowed: a wrong eleventh digit at
        # 2**-480 and ZeroDivisionError at 2**-499.
        noise = np.random.default_rng(1).normal(size=200)
        returns = 1.0 + 2.0**-40 * noise

        assert sharpe_ratio(
            np.ldexp(returns, exponent), periods_per_year=_DAILY
        ) == sharpe_ratio(returns, periods_per_year=_DAILY)

    @pytest.mark.parametrize("outlier", [1e250, 1e300], ids=str)
    def test_one_huge_outlier_keeps_every_resample_defined(
        self, outlier: float
    ) -> None:
        # Rescaling the whole series by the outlier's spread used to push
        # the other returns so low that resamples without the outlier had a
        # zero variance and raised ZeroDivisionError.
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)
        returns[5] = outlier

        outcome = sharpe_interval_outcome(
            returns, periods_per_year=_DAILY, reps=200, seed=0
        )

        assert isinstance(outcome, SharpeInterval)
        assert outcome.valid_reps == 200
        assert outcome.sharpe == sharpe_ratio(returns, periods_per_year=_DAILY)
        assert math.isfinite(outcome.lower)
        assert math.isfinite(outcome.upper)

    def test_extreme_constant_returns_stay_undefined(self) -> None:
        for value in (1e-170, 1e200):
            assert sharpe_ratio([value] * 50, periods_per_year=_DAILY) is None
            assert probabilistic_sharpe_ratio([value] * 50) is None

    def test_dispersed_trial_sharpes_give_a_finite_hurdle(self) -> None:
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)

        result = deflated_sharpe_ratio(
            returns, [1e200, -1e200, 0.0], periods_per_year=_DAILY
        )

        assert result is not None
        assert result.trial_sharpe_std_annualised == pytest.approx(1e200)
        assert result.dsr == 0.0

    def test_trial_sharpes_beyond_a_finite_hurdle_are_refused(self) -> None:
        returns = np.random.default_rng(0).normal(0.001, 0.01, 300)

        with pytest.raises(ValueError, match="trial Sharpes are too dispersed"):
            deflated_sharpe_ratio(returns, [1.7e308, -1.7e308], periods_per_year=_DAILY)


class TestIntervalOutcome:
    def test_short_monthly_sample_reports_counts_and_the_estimate(self) -> None:
        returns = np.random.default_rng(12).normal(0.01, 0.03, 12)

        outcome = sharpe_interval_outcome(returns, periods_per_year=_MONTHLY)

        assert isinstance(outcome, IntervalUnavailable)
        assert outcome.reason == "insufficient_observations"
        assert outcome.observations == 12
        assert outcome.min_observations == MIN_BOOTSTRAP_OBSERVATIONS
        assert outcome.reps == 0
        assert outcome.estimate == pytest.approx(
            sharpe_ratio(returns, periods_per_year=_MONTHLY)
        )
        assert "12 observations" in outcome.message
        assert f"{MIN_BOOTSTRAP_OBSERVATIONS} needed" in outcome.message

    def test_constant_returns_are_an_undefined_statistic(self) -> None:
        outcome = sharpe_interval_outcome([0.01] * 100, periods_per_year=_DAILY)

        assert isinstance(outcome, IntervalUnavailable)
        assert outcome.reason == "undefined_statistic"
        assert outcome.estimate is None
        assert outcome.observations == 100

    def test_short_sample_wins_over_an_undefined_statistic(self) -> None:
        outcome = sharpe_interval_outcome([0.01], periods_per_year=_DAILY)

        assert isinstance(outcome, IntervalUnavailable)
        assert outcome.reason == "insufficient_observations"
        assert outcome.estimate is None

    def test_all_constant_resamples_are_no_valid_resample(self) -> None:
        # One non-zero return among zeros: with this seed, all three
        # resamples miss it, so every resampled Sharpe is undefined.
        returns = [0.0] * (MIN_BOOTSTRAP_OBSERVATIONS - 1) + [0.01]

        outcome = sharpe_interval_outcome(
            returns, periods_per_year=_DAILY, reps=3, seed=24
        )

        assert isinstance(outcome, IntervalUnavailable)
        assert outcome.reason == "no_valid_resample"
        assert outcome.reps == 3
        assert outcome.estimate == pytest.approx(
            sharpe_ratio(returns, periods_per_year=_DAILY)
        )

    def test_twenty_months_give_an_interval(self) -> None:
        returns = np.random.default_rng(13).normal(
            0.01, 0.03, MIN_BOOTSTRAP_OBSERVATIONS
        )

        outcome = sharpe_interval_outcome(
            returns, periods_per_year=_MONTHLY, reps=200, seed=0
        )

        assert isinstance(outcome, SharpeInterval)
        assert outcome.reps == 200
        assert outcome.lower < outcome.upper


class TestVolatilityClustering:
    """Blocks must keep volatility persistence, not only autocorrelation."""

    def test_the_review_simulation_covers_far_more_often(self) -> None:
        # The review's reproduction, unchanged. Blocks fitted to the returns
        # alone had a median length of 2 and covered the true Sharpe in 49
        # of 100 samples; the rule measured 70. That is still well below the
        # nominal 95%, a limitation the docstring states: the bound checks
        # the improvement, it does not claim calibration.
        covered = 0
        blocks = []
        for seed in range(100):
            result = sharpe_interval_outcome(
                _regime_returns(seed),
                periods_per_year=1,
                confidence=0.95,
                reps=300,
                seed=0,
            )
            assert isinstance(result, SharpeInterval)
            covered += result.lower <= _REGIME_SHARPE <= result.upper
            blocks.append(result.block_size)

        assert covered >= 65
        assert np.median(blocks) >= 30

    def test_volatility_regimes_lengthen_the_block(self) -> None:
        values = _regime_returns(0)
        result = sharpe_interval_outcome(values, periods_per_year=1, reps=50, seed=0)

        assert isinstance(result, SharpeInterval)
        squared = float(optimal_block_length(values**2)["stationary"].iloc[0])
        assert result.block_size == math.ceil(squared)
        assert result.block_size > 10 * math.ceil(
            float(optimal_block_length(values)["stationary"].iloc[0])
        )

    def test_independent_returns_keep_a_short_block(self) -> None:
        values = 0.05 + np.random.default_rng(0).normal(size=1000)
        result = sharpe_interval_outcome(values, periods_per_year=1, reps=50, seed=0)

        assert isinstance(result, SharpeInterval)
        assert result.block_size <= 3

    def test_mean_dependence_is_still_kept(self) -> None:
        # Squares of an AR(1) are less persistent than the series itself, so
        # the squares alone would shorten the block.
        values = _ar1(2000, 0.5, seed=1)
        result = sharpe_interval_outcome(values, periods_per_year=1, reps=50, seed=0)
        raw = math.ceil(float(optimal_block_length(values)["stationary"].iloc[0]))

        assert isinstance(result, SharpeInterval)
        assert result.block_size >= raw

    def test_a_given_block_size_is_used_and_reported(self) -> None:
        values = _regime_returns(0)
        fixed = sharpe_interval_outcome(
            values, periods_per_year=1, reps=200, seed=0, block_size=7
        )
        other = sharpe_interval_outcome(
            values, periods_per_year=1, reps=200, seed=0, block_size=80
        )

        assert isinstance(fixed, SharpeInterval)
        assert isinstance(other, SharpeInterval)
        assert fixed.block_size == 7
        assert other.block_size == 80
        assert (fixed.lower, fixed.upper) != (other.lower, other.upper)


class TestValidation:
    @pytest.mark.parametrize("periods_per_year", [0.0, -1.0, math.inf, math.nan])
    def test_rejects_invalid_periods_per_year(self, periods_per_year: float) -> None:
        with pytest.raises(ValueError, match="periods_per_year"):
            sharpe_ratio([0.01, 0.02], periods_per_year=periods_per_year)

    def test_rejects_non_finite_returns(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            probabilistic_sharpe_ratio([0.01, math.nan, 0.02])

    def test_rejects_non_finite_benchmark(self) -> None:
        with pytest.raises(ValueError, match="benchmark_sr"):
            probabilistic_sharpe_ratio([0.01, 0.02], benchmark_sr=math.inf)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"confidence": 0.0}, "confidence"),
            ({"confidence": 1.0}, "confidence"),
            ({"reps": 0}, "reps"),
            ({"reps": True}, "reps"),
        ],
    )
    def test_rejects_invalid_bootstrap_settings(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            sharpe_interval_outcome(
                [0.01, 0.02],
                periods_per_year=_DAILY,
                **kwargs,  # type: ignore[arg-type]
            )


def _selected_returns() -> npt.NDArray[np.float64]:
    return np.random.default_rng(7).normal(0.001, 0.01, 365)


class TestDeflatedSharpeRatio:
    def test_single_trial_equals_psr_against_zero(self) -> None:
        returns = _selected_returns()

        result = deflated_sharpe_ratio(returns, [1.8], periods_per_year=_DAILY)

        assert result is not None
        assert result.n_trials == 1
        assert result.hurdle_annualised == 0.0
        assert result.trial_sharpe_std_annualised is None
        assert result.dsr == pytest.approx(probabilistic_sharpe_ratio(returns))
        assert result.dsr == pytest.approx(result.psr_vs_zero)

    def test_equal_trial_sharpes_equal_psr_against_zero(self) -> None:
        returns = _selected_returns()

        result = deflated_sharpe_ratio(returns, [1.2] * 5, periods_per_year=_DAILY)

        assert result is not None
        assert result.n_trials == 5
        assert result.trial_sharpe_std_annualised == 0.0
        assert result.hurdle_annualised == 0.0
        assert result.dsr == pytest.approx(probabilistic_sharpe_ratio(returns))

    def test_hurdle_grows_with_the_number_of_trials(self) -> None:
        hurdles = []
        for n_trials in (2, 5, 10, 50, 200):
            result = deflated_sharpe_ratio(
                _selected_returns(),
                [0.5, 1.5],
                periods_per_year=_DAILY,
                n_trials=n_trials,
            )
            assert result is not None
            assert result.n_trials == n_trials
            hurdles.append(result.hurdle_annualised)

        assert all(a < b for a, b in itertools.pairwise(hurdles))

    def test_hurdle_grows_with_trial_sharpe_dispersion(self) -> None:
        hurdles = []
        for width in (0.25, 0.5, 1.0, 2.0):
            result = deflated_sharpe_ratio(
                _selected_returns(),
                [1.0 - width, 1.0, 1.0 + width],
                periods_per_year=_DAILY,
            )
            assert result is not None
            hurdles.append(result.hurdle_annualised)

        assert all(a < b for a, b in itertools.pairwise(hurdles))

    @pytest.mark.parametrize(
        ("trial_sharpes", "n_trials"),
        [([1.0], None), ([0.5, 1.5], None), ([-1.0, 0.0, 2.0], 100), ([3.0, 3.0], 2)],
    )
    def test_dsr_never_exceeds_psr_against_zero(
        self, trial_sharpes: list[float], n_trials: int | None
    ) -> None:
        result = deflated_sharpe_ratio(
            _selected_returns(),
            trial_sharpes,
            periods_per_year=_DAILY,
            n_trials=n_trials,
        )

        assert result is not None
        assert result.hurdle_annualised >= 0.0
        assert result.dsr <= result.psr_vs_zero

    def test_annualised_trial_sharpes_are_converted_per_period(self) -> None:
        """Regression test for feeding annualised Sharpes as per-period ones.

        The same per-period trial Sharpes expressed at 365 and at 252
        periods per year must give the same per-period hurdle, so the DSR
        is unchanged and the annualised hurdles differ by sqrt(252 / 365).
        """
        returns = _selected_returns()
        daily = [0.4, 1.1, 1.9, 2.6]
        trading = [value * math.sqrt(252) / math.sqrt(365) for value in daily]

        at_365 = deflated_sharpe_ratio(returns, daily, periods_per_year=365)
        at_252 = deflated_sharpe_ratio(returns, trading, periods_per_year=252)

        assert at_365 is not None
        assert at_252 is not None
        assert at_252.hurdle_annualised / at_365.hurdle_annualised == pytest.approx(
            math.sqrt(252 / 365)
        )
        assert 0.01 < at_365.dsr < 0.99
        assert at_252.dsr == pytest.approx(at_365.dsr)

    def test_hurdle_matches_hand_calculation(self) -> None:
        result = deflated_sharpe_ratio(
            _selected_returns(),
            [-6.00, -6.67, -7.57],
            periods_per_year=365,
            n_trials=3,
        )

        assert result is not None
        assert 0.6 <= result.hurdle_annualised <= 0.75
        normal = NormalDist()
        gamma = 0.5772156649015329
        expected_max = (1 - gamma) * normal.inv_cdf(2 / 3) + gamma * normal.inv_cdf(
            1 - 1 / (3 * math.e)
        )
        std = float(np.std([-6.00, -6.67, -7.57], ddof=1))
        assert result.trial_sharpe_std_annualised == pytest.approx(std)
        assert result.hurdle_annualised == pytest.approx(std * expected_max)
        per_period_hurdle = std * expected_max / math.sqrt(365)
        assert result.dsr == pytest.approx(
            probabilistic_sharpe_ratio(
                _selected_returns(), benchmark_sr=per_period_hurdle
            )
        )

    def test_rejects_numpy_integer_trial_count(self) -> None:
        # n_trials follows the package rule for counts: a built-in int.
        # len(result.trials) + result.dropped_count is one.
        with pytest.raises(ValueError, match="n_trials must be a positive integer"):
            deflated_sharpe_ratio(
                _selected_returns(),
                [0.5, 1.5],
                periods_per_year=_DAILY,
                n_trials=np.int64(5),  # type: ignore[arg-type]
            )

    def test_huge_trial_count_keeps_a_finite_hurdle(self) -> None:
        result = deflated_sharpe_ratio(
            _selected_returns(),
            [0.5, 1.5],
            periods_per_year=_DAILY,
            n_trials=10**18,
        )

        assert result is not None
        assert math.isfinite(result.hurdle_annualised)
        assert result.hurdle_annualised > 0.0

    def test_trial_count_near_float_limit_keeps_a_finite_hurdle(self) -> None:
        # N * e would overflow to infinity here; 1/N divided by e does not.
        result = deflated_sharpe_ratio(
            _selected_returns(),
            [0.5, 1.5],
            periods_per_year=_DAILY,
            n_trials=10**308,
        )

        assert result is not None
        assert math.isfinite(result.hurdle_annualised)

    def test_trial_count_beyond_float_range_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="n_trials is too large"):
            deflated_sharpe_ratio(
                _selected_returns(),
                [0.5, 1.5],
                periods_per_year=_DAILY,
                n_trials=10**400,
            )

    def test_trial_count_beyond_float_range_raises_before_returning_none(
        self,
    ) -> None:
        # One trial Sharpe with N >= 2 would otherwise return None first.
        with pytest.raises(ValueError, match="n_trials is too large"):
            deflated_sharpe_ratio(
                _selected_returns(),
                [0.5],
                periods_per_year=_DAILY,
                n_trials=10**400,
            )

    def test_single_trial_count_without_trial_sharpes(self) -> None:
        returns = _selected_returns()

        result = deflated_sharpe_ratio(returns, [], periods_per_year=_DAILY, n_trials=1)

        assert result is not None
        assert result.hurdle_annualised == 0.0
        assert result.dsr == pytest.approx(probabilistic_sharpe_ratio(returns))

    def test_too_few_trial_sharpes_for_several_trials(self) -> None:
        assert (
            deflated_sharpe_ratio(
                _selected_returns(), [1.0], periods_per_year=_DAILY, n_trials=3
            )
            is None
        )

    def test_undefined_psr_returns_none(self) -> None:
        assert (
            deflated_sharpe_ratio([0.01] * 30, [0.5, 1.5], periods_per_year=_DAILY)
            is None
        )

    @pytest.mark.parametrize(
        ("returns", "trial_sharpes", "kwargs", "match"),
        [
            ([0.01, math.nan, 0.02], [1.0, 2.0], {}, "returns must be finite"),
            ([0.01, 0.02], [1.0, math.inf], {}, "trial Sharpe 1 is not finite"),
            ([0.01, 0.02], [1.0, None], {}, "trial Sharpe 1 is not numeric"),
            ([0.01, 0.02], [], {}, "empty; give n_trials"),
            ([0.01, 0.02], [1.0], {"n_trials": 0}, "n_trials"),
            ([0.01, 0.02], [1.0], {"n_trials": True}, "n_trials"),
            ([0.01, 0.02], [1.0], {"n_trials": 2.0}, "n_trials"),
            ([0.01, 0.02], [1.0, 2.0, 3.0], {"n_trials": 2}, "smaller"),
        ],
        ids=[
            "nan-return",
            "inf-trial",
            "none-trial",
            "no-trials",
            "zero-n",
            "bool-n",
            "float-n",
            "n-below-trials",
        ],
    )
    def test_rejects_invalid_inputs(
        self,
        returns: list[float],
        trial_sharpes: list[object],
        kwargs: dict[str, object],
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            deflated_sharpe_ratio(
                returns,
                trial_sharpes,  # type: ignore[arg-type]
                periods_per_year=_DAILY,
                **kwargs,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("periods_per_year", [0.0, -1.0, math.inf, math.nan])
    def test_rejects_invalid_periods_per_year(self, periods_per_year: float) -> None:
        with pytest.raises(ValueError, match="periods_per_year"):
            deflated_sharpe_ratio(
                [0.01, 0.02], [1.0, 2.0], periods_per_year=periods_per_year
            )


class TestDeflatedSharpeWithEffectiveTrials:
    def test_effective_count_equal_to_trials_matches_the_integer_contract(self) -> None:
        returns = _selected_returns()
        trial_sharpes = [1.2, 0.4, 2.0, -0.3]

        integer = deflated_sharpe_ratio(returns, trial_sharpes, periods_per_year=_DAILY)
        effective = deflated_sharpe_ratio_with_effective_trials(
            returns,
            trial_sharpes,
            periods_per_year=_DAILY,
            raw_attempted=len(trial_sharpes),
            effective_trials=float(len(trial_sharpes)),
        )

        assert integer is not None and effective is not None
        assert effective.dsr == pytest.approx(integer.dsr)
        assert effective.psr_vs_zero == pytest.approx(integer.psr_vs_zero)
        assert effective.hurdle_annualised == pytest.approx(integer.hurdle_annualised)
        assert effective.trial_sharpe_std_annualised == pytest.approx(
            integer.trial_sharpe_std_annualised
        )

    def test_one_effective_trial_has_no_selection_hurdle(self) -> None:
        returns = _selected_returns()

        result = deflated_sharpe_ratio_with_effective_trials(
            returns,
            [1.5],
            periods_per_year=_DAILY,
            raw_attempted=1,
            effective_trials=1.0,
        )

        assert result is not None
        assert result.hurdle_annualised == 0.0
        assert result.dsr == pytest.approx(probabilistic_sharpe_ratio(returns))
        assert result.trial_sharpe_std_annualised is None

    def test_near_redundant_search_does_not_deflate_below_psr(self) -> None:
        # The paper's asymptotic expected maximum turns negative just above
        # N = 1; the documented floor keeps the hurdle at zero instead of
        # pushing the DSR above the PSR.
        returns = _selected_returns()

        result = deflated_sharpe_ratio_with_effective_trials(
            returns,
            [0.5, 2.5],
            periods_per_year=_DAILY,
            raw_attempted=500,
            effective_trials=1.001,
        )

        assert result is not None
        assert result.hurdle_annualised == 0.0
        assert result.dsr == pytest.approx(result.psr_vs_zero)

    def test_hurdle_increases_with_the_effective_count(self) -> None:
        returns = _selected_returns()
        trial_sharpes = [0.2, 0.8, 1.4, 2.0]

        hurdles = []
        for effective in (1.0, 1.5, 2.0, 4.0):
            result = deflated_sharpe_ratio_with_effective_trials(
                returns,
                trial_sharpes,
                periods_per_year=_DAILY,
                raw_attempted=40,
                effective_trials=effective,
            )
            assert result is not None
            hurdles.append(result.hurdle_annualised)

        assert hurdles == sorted(hurdles)
        assert len(set(hurdles)) == len(hurdles)

    def test_raw_attempts_are_reported_separately_from_the_estimate(self) -> None:
        result = deflated_sharpe_ratio_with_effective_trials(
            _selected_returns(),
            [0.5, 1.0, 1.5],
            periods_per_year=_DAILY,
            raw_attempted=500,
            effective_trials=1.5,
        )

        assert result is not None
        assert result.raw_attempted == 500
        assert result.effective_trials == 1.5

    def test_non_finite_per_period_hurdle_raises(self) -> None:
        # A huge trial dispersion times the expected maximum overflows the
        # per-period hurdle; the documented refusal is a ValueError.
        with pytest.raises(ValueError, match="too dispersed"):
            deflated_sharpe_ratio_with_effective_trials(
                _selected_returns(),
                [1e308, -1e308] * 500,
                periods_per_year=1.0,
                raw_attempted=1000,
                effective_trials=1000.0,
            )

    def test_undefined_psr_returns_none(self) -> None:
        assert (
            deflated_sharpe_ratio_with_effective_trials(
                [0.01] * 30,
                [0.5, 1.5],
                periods_per_year=_DAILY,
                raw_attempted=2,
                effective_trials=2.0,
            )
            is None
        )

    @pytest.mark.parametrize(
        ("returns", "trial_sharpes", "raw", "effective", "match"),
        [
            ([0.01, math.nan, 0.02], [1.0, 2.0], 2, 2.0, "returns must be finite"),
            ([0.01, 0.02], [1.0, math.inf], 2, 2.0, "trial Sharpe 1 is not finite"),
            ([0.01, 0.02], [], 1, 1.0, "annualised_trial_sharpes is empty"),
            ([0.01, 0.02], [1.0], 0, 1.0, "raw_attempted must be a positive integer"),
            (
                [0.01, 0.02],
                [1.0],
                True,
                1.0,
                "raw_attempted must be a positive integer",
            ),
            ([0.01, 0.02], [1.0, 2.0], 1, 2.0, "raw_attempted must not be smaller"),
            ([0.01, 0.02], [1.0, 2.0], 2, 0.5, "effective_trials must be finite"),
            ([0.01, 0.02], [1.0, 2.0], 2, math.nan, "effective_trials must be finite"),
            ([0.01, 0.02], [1.0, 2.0], 2, math.inf, "effective_trials must be finite"),
            ([0.01, 0.02], [1.0, 2.0], 2, 3.0, "must not exceed the trial Sharpes"),
            ([0.01, 0.02], [1.0, 2.0], 2, True, "effective_trials is not numeric"),
            ([0.01, 0.02], [1.0, 2.0], 2, "2", "effective_trials is not numeric"),
        ],
        ids=[
            "nan-return",
            "inf-trial",
            "no-trials",
            "zero-raw",
            "bool-raw",
            "raw-below-trials",
            "effective-below-one",
            "nan-effective",
            "inf-effective",
            "effective-above-trials",
            "bool-effective",
            "text-effective",
        ],
    )
    def test_rejects_invalid_inputs(
        self,
        returns: list[float],
        trial_sharpes: list[object],
        raw: object,
        effective: object,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            deflated_sharpe_ratio_with_effective_trials(
                returns,
                trial_sharpes,  # type: ignore[arg-type]
                periods_per_year=_DAILY,
                raw_attempted=raw,  # type: ignore[arg-type]
                effective_trials=effective,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("periods_per_year", [0.0, -1.0, math.inf, math.nan])
    def test_rejects_invalid_periods_per_year(self, periods_per_year: float) -> None:
        with pytest.raises(ValueError, match="periods_per_year"):
            deflated_sharpe_ratio_with_effective_trials(
                [0.01, 0.02],
                [1.0, 2.0],
                periods_per_year=periods_per_year,
                raw_attempted=2,
                effective_trials=2.0,
            )
