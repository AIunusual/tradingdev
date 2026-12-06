"""Validation of the verified search-population evidence."""

import pytest
from pydantic import ValidationError

from tradingdev.domain.optimization.selection import SearchPopulation


def _population(**overrides: object) -> SearchPopulation:
    values: dict[str, object] = {
        "run_id": "run",
        "manifest_hash": "a" * 64,
        "source_hash": "b" * 64,
        "selected_train_scope": "trial/1/train",
        "objective": "sharpe_ratio",
        "direction": "maximize",
        "planned": 3,
        "raw_attempted": 3,
        "completed": 3,
        "objective_available": 3,
        "objective_unavailable": 0,
        "trial_scopes": 3,
        "available_trials": 3,
        "comparable_trials": 3,
        "excluded_trials": {},
        "parameter_axes": {"fast": 3},
        "grid_digest": "c" * 64,
    }
    values.update(overrides)
    return SearchPopulation(**values)  # type: ignore[arg-type]


def test_a_complete_population_needs_no_exclusions() -> None:
    population = _population()

    assert population.coverage == "single_complete_grid_only"
    assert population.kind == "single_complete_grid"


def test_an_unevaluated_population_uses_null_counts() -> None:
    population = _population(
        available_trials=None,
        comparable_trials=None,
        excluded_trials={"not_evaluated": 3},
    )

    assert population.available_trials is None
    assert population.comparable_trials is None
    assert population.excluded_trials == {"not_evaluated": 3}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"available_trials": 4}, "Available trials exceed trial scopes"),
        (
            {"available_trials": 2, "comparable_trials": 3},
            "Comparable trials exceed available trials",
        ),
        (
            {"available_trials": None, "comparable_trials": 2},
            "Comparable trials need an available count",
        ),
        (
            {"comparable_trials": 2, "excluded_trials": {"gap": 0}},
            "Excluded trial counts must be positive",
        ),
        ({"parameter_axes": {"fast": 0}}, "at least one level"),
        (
            {"comparable_trials": 2, "excluded_trials": {}},
            "Excluded trials do not account for every trial",
        ),
        (
            {"available_trials": None, "comparable_trials": None},
            "Excluded trials do not account for every trial",
        ),
    ],
    ids=[
        "available-above-scopes",
        "comparable-above-available",
        "comparable-without-available",
        "zero-exclusion",
        "empty-axis",
        "unaccounted-trial",
        "unevaluated-without-exclusions",
    ],
)
def test_inconsistent_population_counts_are_rejected(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _population(**overrides)
