"""Saved trade-case evidence: bounded selection, integrity and refusals."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC
from typing import TYPE_CHECKING, Any, cast

import pytest
from tests.trade_case_fixtures import (
    BARS,
    FEES,
    SLIPPAGE,
    fixture_result,
    observations_bundle,
)

from tradingdev.domain.backtest.pipeline_result import PipelineResult
from tradingdev.domain.performance.artifacts import scope_from_backtest
from tradingdev.domain.performance.rolling_trace import storable_trace
from tradingdev.domain.performance.trade_cases import (
    CASE_KIND_ORDER,
    MAX_CASE_BARS,
    MAX_CASES,
    WINDOW_BEFORE,
    CaseBar,
    CaseFill,
    CaseRejection,
    CaseSelection,
    TradeCase,
    TradeCaseBundle,
    TradeCaseIdentity,
    build_trade_case_artifacts,
    build_trade_cases,
    cases_from_pipeline,
    verify_trade_cases,
)

if TYPE_CHECKING:
    from tradingdev.domain.backtest.result import BacktestResult


def _bundle(result: BacktestResult) -> TradeCaseBundle:
    return build_trade_cases(
        run_id="run",
        scope="full",
        result=result,
        identity=TradeCaseIdentity(strategy_id="fixture"),
        manifest_hash=None,
        split="full",
        fold_index=None,
    )


def _verified(bundle: TradeCaseBundle, result: BacktestResult) -> None:
    verify_trade_cases(
        build_trade_case_artifacts("run", None, {"full": bundle}),
        observations_bundle(result),
    )


def test_signal_precedes_its_fill_by_exactly_one_bar() -> None:
    """A signal at bar N closes; the fill is at bar N+1's open, never the same bar."""
    bundle = _bundle(fixture_result("mixed"))
    entry = next(case for case in bundle.cases if case.kind == "long_entry")
    signal_bar = next(
        bar for bar in entry.bars if bar.bar_index == entry.anchor_bar_index - 1
    )
    fill_bar = next(
        bar for bar in entry.bars if bar.bar_index == entry.anchor_bar_index
    )
    assert signal_bar.signal == 1
    assert signal_bar.fills == ()
    assert signal_bar.target_position == 0
    assert len(fill_bar.fills) == 1
    assert fill_bar.fills[0].side == "buy"
    # The strategy still targets long on the fill bar; only the applied target
    # (shifted by one bar) drives the execution.
    assert fill_bar.signal == 1
    assert fill_bar.target_position == 1


def test_fill_price_fees_and_utc_come_from_the_recorded_execution() -> None:
    """Prices and costs must match the saved execution, not a re-estimate."""
    result = fixture_result("mixed")
    bundle = _bundle(result)
    entry = next(case for case in bundle.cases if case.kind == "long_entry")
    fill_bar = next(
        bar for bar in entry.bars if bar.bar_index == entry.anchor_bar_index
    )
    fill = fill_bar.fills[0]
    assert result.market_bars is not None
    open_price = float(result.market_bars[entry.anchor_bar_index][0])
    assert fill.price == pytest.approx(open_price * (1 + SLIPPAGE), rel=1e-12)
    assert fill.fees == pytest.approx(fill_bar.position_after * fill.price * FEES)
    assert fill.slippage_cost == pytest.approx(
        fill_bar.position_after * open_price * SLIPPAGE
    )
    assert fill_bar.timestamp == "2024-01-01T03:00:00+00:00"


def test_reversal_case_shows_the_opening_fill_on_the_flip_bar() -> None:
    bundle = _bundle(fixture_result("mixed"))
    reversal = next(case for case in bundle.cases if case.kind == "reversal")
    anchor = next(
        bar for bar in reversal.bars if bar.bar_index == reversal.anchor_bar_index
    )
    assert [fill.side for fill in anchor.fills] == ["buy"]
    assert reversal.direction == "long"
    assert reversal.entry_bar_index == reversal.anchor_bar_index
    assert reversal.exit_bar_index == BARS - 1
    assert reversal.exit_in_window is False


def test_terminal_liquidation_is_labelled_by_the_engine_not_by_price() -> None:
    result = fixture_result("mixed")
    assert result.terminal_liquidation_bar == BARS - 1
    bundle = _bundle(result)
    liquidation = next(
        case for case in bundle.cases if case.kind == "terminal_liquidation"
    )
    assert liquidation.anchor_bar_index == BARS - 1
    bar = next(
        item
        for item in liquidation.bars
        if item.bar_index == liquidation.anchor_bar_index
    )
    assert [fill.reason for fill in bar.fills] == ["terminal_liquidation"]
    assert [fill.side for fill in bar.fills] == ["sell"]
    assert result.market_bars is not None
    close = float(result.market_bars[-1][3])
    assert bar.fills[0].price == pytest.approx(close * (1 - SLIPPAGE), rel=1e-12)


def test_only_the_appended_liquidation_is_labelled_on_a_shared_final_bar() -> None:
    """A reversal fill on the last bar must keep its signal reason."""
    result = fixture_result("flip_at_end")
    assert result.terminal_liquidation_bar == 23
    assert result.terminal_liquidation_execution_id is not None
    bundle = _bundle(result)
    final_bar = next(
        bar
        for case in bundle.cases
        if case.anchor_bar_index == 23
        for bar in case.bars
        if bar.bar_index == 23
    )
    reasons = {fill.side: fill.reason for fill in final_bar.fills}
    assert reasons == {"buy": "order", "sell": "terminal_liquidation"}


def test_an_entry_from_flat_on_the_last_bar_is_not_a_reversal() -> None:
    """The trade's own liquidation must not make its entry look like a reversal."""
    result = fixture_result("enter_at_end")
    assert result.terminal_liquidation_bar == 23
    bundle = _bundle(result)
    kinds = {(case.trade_id, case.kind) for case in bundle.cases}
    assert (0, "long_entry") in kinds
    assert (0, "terminal_liquidation") in kinds
    assert (0, "reversal") not in kinds


def test_a_reversal_into_a_position_that_stays_open_is_a_reversal() -> None:
    """The flip is a reversal even when the new position never closes."""
    base = fixture_result("open")
    trades = [
        {"direction": 1, "entry_idx": 0, "exit_idx": 5, "status": "closed"},
        {"direction": -1, "entry_idx": 5, "exit_idx": 5, "status": "open"},
    ]
    bundle = _bundle(replace(base, trades=trades, terminal_liquidation_bar=None))
    kinds = {(case.trade_id, case.kind) for case in bundle.cases}
    assert (1, "reversal") in kinds
    assert (1, "open_position") in kinds
    assert (1, "short_entry") not in kinds


def test_a_reversal_on_the_last_bar_is_not_a_liquidation_for_the_old_trade() -> None:
    """Only the appended fill closes the final position; the flip is an order."""
    bundle = _bundle(fixture_result("flip_at_end"))
    kinds = {(case.trade_id, case.kind) for case in bundle.cases}
    assert (0, "short_entry") in kinds
    assert (0, "terminal_liquidation") not in kinds
    assert (1, "reversal") in kinds
    assert (1, "terminal_liquidation") in kinds


def test_a_fractional_captured_signal_is_rejected_not_truncated() -> None:
    base = fixture_result("mixed")
    assert base.bar_signals is not None
    fractional = base.bar_signals.astype(float)
    fractional[3] = 0.5
    with pytest.raises(ValueError, match="outside -1/0/1"):
        _bundle(replace(base, bar_signals=fractional))


def test_a_boolean_captured_signal_is_rejected() -> None:
    base = fixture_result("mixed")
    assert base.bar_signals is not None
    with pytest.raises(ValueError, match="not an integer direction"):
        _bundle(replace(base, bar_signals=base.bar_signals.astype(bool)))


def test_verify_rejects_a_closed_trade_whose_case_drops_the_exit() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(
        item
        for item in bundle.cases
        if item.trade_id is not None and item.exit_bar_index is not None
    )
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(
                    update={"exit_bar_index": None, "exit_in_window": False}
                ),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="trade reference differs"):
        _verified(tampered, result)


def test_open_trade_case_anchors_on_the_last_bar_and_has_no_exit() -> None:
    bundle = _bundle(fixture_result("open"))
    case = next(item for item in bundle.cases if item.kind == "open_position")
    assert case.anchor_bar_index == 11
    assert case.exit_bar_index is None
    assert case.exit_in_window is False
    assert case.entry_in_window is False
    assert case.bars[-1].position_after > 0
    _verified(bundle, fixture_result("open"))
    _verified(bundle, fixture_result("open"))


def test_rejected_attempt_is_evidence_but_never_a_fill() -> None:
    bundle = _bundle(fixture_result("rejected"))
    assert [case.kind for case in bundle.cases] == ["rejected_order"]
    case = bundle.cases[0]
    assert case.trade_id is None
    assert case.direction is None
    bar = next(item for item in case.bars if item.bar_index == case.anchor_bar_index)
    assert bar.fills == ()
    assert [item.reason for item in bar.rejections] == ["size_is_zero"]


def test_zero_trade_scope_reports_no_cases_and_its_reason() -> None:
    bundle = _bundle(fixture_result("flat"))
    assert bundle.status == "available"
    assert bundle.cases == ()
    assert bundle.empty_reason == "no_trades"
    assert bundle.selection is not None
    assert bundle.selection.available_kinds == ()


def test_selection_is_reproducible_and_capped() -> None:
    result = fixture_result("mixed")
    first = _bundle(result)
    second = _bundle(result)
    assert first == second
    assert 0 < len(first.cases) <= MAX_CASES
    assert all(len(case.bars) <= MAX_CASE_BARS for case in first.cases)
    selection = first.selection
    assert selection is not None
    assert selection.rule == "fixed-kind-then-time-v1"
    assert selection.window_before == WINDOW_BEFORE
    assert sum(selection.candidate_counts.values()) >= len(first.cases)
    assert tuple(selection.available_kinds) == tuple(
        kind for kind in CASE_KIND_ORDER if kind in selection.candidate_counts
    )
    assert tuple(selection.selected_kinds) == tuple(
        dict.fromkeys(case.kind for case in first.cases)
    )


def test_selection_keeps_one_case_per_kind_before_filling_by_time() -> None:
    """With more evidence than slots, every observed kind must still appear."""
    bundle = _bundle(fixture_result("varied"))
    assert bundle.selection is not None
    assert bundle.selection.truncated is True
    assert len(bundle.cases) == MAX_CASES
    assert set(bundle.selection.available_kinds) <= set(bundle.selection.selected_kinds)
    # Ten long entries precede the only short entry, so a time-only cap would
    # drop it; the fixed per-kind pass keeps it in the excerpt.
    assert "short_entry" in {case.kind for case in bundle.cases}
    assert sum(bundle.selection.candidate_counts.values()) > len(bundle.cases)


def test_verify_accepts_the_published_bundle_and_rejects_a_foreign_scope() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    _verified(bundle, result)
    other = build_trade_cases(
        run_id="run",
        scope="other",
        result=result,
        identity=TradeCaseIdentity(strategy_id="fixture"),
        manifest_hash=None,
        split="full",
        fold_index=None,
    )
    with pytest.raises(ValueError, match="unknown observation scope"):
        verify_trade_cases(
            build_trade_case_artifacts("run", None, {"other": other}),
            observations_bundle(result),
        )


def test_verify_rejects_a_tampered_bar_close() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = bundle.cases[0]
    tampered_bar = case.bars[0].model_copy(update={"close": case.bars[0].close + 1.0})
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"bars": (tampered_bar, *case.bars[1:])}),
                *bundle.cases[1:],
            )
        }
    )
    with pytest.raises(ValueError, match="close differs"):
        _verified(tampered, result)


def test_verify_rejects_a_tampered_position() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = bundle.cases[0]
    tampered_bar = case.bars[0].model_copy(
        update={"position_after": case.bars[0].position_after + 1.0}
    )
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"bars": (tampered_bar, *case.bars[1:])}),
                *bundle.cases[1:],
            )
        }
    )
    with pytest.raises(ValueError, match="position differs"):
        _verified(tampered, result)


def test_verify_rejects_a_fill_without_its_recorded_execution() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(item for item in bundle.cases if item.kind == "long_entry")
    bars = list(case.bars)
    index = next(
        offset
        for offset, bar in enumerate(bars)
        if bar.bar_index == case.anchor_bar_index
    )
    fill = bars[index].fills[0].model_copy(update={"execution_id": 999})
    bars[index] = bars[index].model_copy(update={"fills": (fill,)})
    tampered = bundle.model_copy(
        update={
            "cases": (case.model_copy(update={"bars": tuple(bars)}), *bundle.cases[1:])
        }
    )
    with pytest.raises(ValueError, match="no recorded filled execution"):
        _verified(tampered, result)


def test_verify_rejects_a_bar_outside_the_saved_sequence() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = bundle.cases[0]
    shift = BARS * 2
    shifted = tuple(
        bar.model_copy(update={"bar_index": bar.bar_index + shift}) for bar in case.bars
    )
    broken = case.model_copy(
        update={
            "bars": shifted,
            "window_start_index": shifted[0].bar_index,
            "anchor_bar_index": case.anchor_bar_index + shift,
            "entry_bar_index": case.entry_bar_index + shift
            if case.entry_bar_index is not None
            else None,
            "exit_bar_index": case.exit_bar_index + shift
            if case.exit_bar_index is not None
            else None,
        }
    )
    tampered = bundle.model_copy(update={"cases": (broken, *bundle.cases[1:])})
    with pytest.raises(ValueError, match="outside the saved observation"):
        _verified(tampered, result)


def test_case_bar_rejects_an_impossible_candle_and_a_fill_marked_rejected() -> None:
    with pytest.raises(ValueError, match="high is below"):
        CaseBar(
            bar_index=0,
            timestamp="2024-01-01T00:00:00+00:00",
            open=10.0,
            high=9.0,
            low=8.0,
            close=9.5,
            signal=0,
            target_position=0,
            position_after=0.0,
        )
    with pytest.raises(ValueError, match="both filled and rejected"):
        CaseBar(
            bar_index=0,
            timestamp="2024-01-01T00:00:00+00:00",
            open=10.0,
            high=11.0,
            low=9.0,
            close=9.5,
            signal=0,
            target_position=0,
            position_after=0.0,
            fills=(
                CaseFill(
                    execution_id=1,
                    order_id=1,
                    side="buy",
                    price=10.0,
                    fees=0.1,
                    slippage_cost=0.1,
                    reason="order",
                ),
            ),
            rejections=(
                CaseRejection(execution_id=1, status="rejected", reason="size_is_zero"),
            ),
        )


def test_case_window_must_be_contiguous_and_cover_its_anchor() -> None:
    bundle = _bundle(fixture_result("mixed"))
    case = bundle.cases[0]
    gapped = (
        case.bars[0],
        *(
            bar.model_copy(update={"bar_index": bar.bar_index + 1})
            for bar in case.bars[1:]
        ),
    )
    with pytest.raises(ValueError, match="contiguous"):
        type(case).model_validate(case.model_dump() | {"bars": gapped})
    with pytest.raises(ValueError, match="anchor lies outside"):
        type(case).model_validate(
            case.model_dump() | {"anchor_bar_index": case.bars[-1].bar_index + 5}
        )


def test_bundle_refuses_available_evidence_without_a_selection() -> None:
    with pytest.raises(ValueError, match="requires its selection record"):
        TradeCaseBundle(
            run_id="run",
            scope="full",
            split="full",
            mode="signal",
            identity=TradeCaseIdentity(strategy_id="fixture"),
            status="available",
        )


def test_selection_refuses_counts_that_do_not_cover_the_available_kinds() -> None:
    with pytest.raises(ValueError, match="cover exactly the available kinds"):
        CaseSelection(
            rule="fixed-kind-then-time-v1",
            algorithm_version="saved-trade-case-v1",
            max_cases=8,
            max_case_bars=13,
            window_before=6,
            window_after=6,
            available_kinds=("long_entry",),
            selected_kinds=("long_entry",),
            candidate_counts={"short_entry": 1},
            truncated=False,
        )


def test_volume_mode_is_unavailable_instead_of_guessed() -> None:
    bundle = _bundle(replace(fixture_result("flat"), mode="volume"))
    assert bundle.status == "unavailable"
    assert bundle.reason == "unsupported_volume_accounting"
    assert bundle.cases == ()


def test_missing_capture_is_reported_instead_of_invented() -> None:
    bundle = _bundle(replace(fixture_result("mixed"), market_bars=None))
    assert bundle.status == "unavailable"
    assert bundle.reason == "missing_market_bars"


def test_cases_from_pipeline_uses_the_same_scope_ids_as_performance() -> None:
    result = fixture_result("mixed")
    scope, observations = scope_from_backtest(result)
    pipeline = PipelineResult(mode="simple", backtest_result=result)
    artifacts = cases_from_pipeline(
        "run",
        pipeline,
        strategy_id="fixture",
        revision_id=None,
        source_hash=None,
        dataset_id=None,
        symbol="BTCUSDT",
        timeframe="1h",
        scope_parameters={"full": scope.parameters},
    )
    assert set(artifacts.scopes) == {"full"}
    verify_trade_cases(artifacts, observations_bundle(result))


def _valid_case(bundle: TradeCaseBundle) -> dict[str, object]:
    return bundle.cases[0].model_dump()


def _valid_selection(bundle: TradeCaseBundle) -> dict[str, object]:
    assert bundle.selection is not None
    return bundle.selection.model_dump()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"window_start_index": 99}, "window start differs"),
        ({"anchor_bar_index": 999}, "anchor lies outside"),
        ({"kind": "rejected_order"}, "omit a trade reference"),
        ({"direction": None}, "requires its recorded direction"),
        ({"entry_in_window": False}, "entry flag must match"),
    ],
)
def test_case_rejects_incoherent_windows(
    override: dict[str, object], message: str
) -> None:
    bundle = _bundle(fixture_result("mixed"))
    payload = _valid_case(bundle) | override
    with pytest.raises(ValueError, match=message):
        TradeCase.model_validate(payload)


def test_case_rejects_an_exit_flag_that_disagrees_with_the_saved_bar() -> None:
    bundle = _bundle(fixture_result("mixed"))
    case = bundle.cases[0]
    payload = _valid_case(bundle) | {"exit_in_window": not case.exit_in_window}
    with pytest.raises(ValueError, match="exit flag must match"):
        TradeCase.model_validate(payload)


def test_case_rejects_a_rejected_order_that_claims_a_direction() -> None:
    bundle = _bundle(fixture_result("rejected"))
    payload = _valid_case(bundle) | {"direction": "long"}
    with pytest.raises(ValueError, match="no trade direction"):
        TradeCase.model_validate(payload)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"max_case_bars": 12}, "window limits disagree"),
        ({"candidate_counts": {}}, "cover exactly the available kinds"),
        (
            {"selected_kinds": ("long_entry", "long_entry")},
            "Selected kinds must be unique",
        ),
        (
            {"selected_kinds": ("open_position",)},
            "come from available evidence",
        ),
    ],
)
def test_selection_rejects_incoherent_records(
    override: dict[str, object], message: str
) -> None:
    bundle = _bundle(fixture_result("mixed"))
    payload = _valid_selection(bundle) | override
    with pytest.raises(ValueError, match=message):
        CaseSelection.model_validate(payload)


def _bundle_payload(bundle: TradeCaseBundle) -> dict[str, object]:
    return bundle.model_dump()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"reason": "no_trades"}, "cannot carry a refusal reason"),
        ({"detail": "why"}, "cannot carry a refusal reason"),
        ({"selection": None}, "requires its selection record"),
        ({"empty_reason": "no_trades"}, "cannot claim an empty result"),
        (
            {
                "selection": {
                    "rule": "r",
                    "algorithm_version": "v",
                    "max_cases": 8,
                    "max_case_bars": 13,
                    "window_before": 6,
                    "window_after": 6,
                    "available_kinds": ("long_entry", "short_entry"),
                    "selected_kinds": ("short_entry", "long_entry"),
                    "candidate_counts": {"long_entry": 1, "short_entry": 1},
                    "truncated": False,
                }
            },
            "must match the saved cases in order",
        ),
    ],
)
def test_bundle_rejects_incoherent_availability(
    override: dict[str, object], message: str
) -> None:
    bundle = _bundle(fixture_result("mixed"))
    payload = _bundle_payload(bundle) | override
    with pytest.raises(ValueError, match=message):
        TradeCaseBundle.model_validate(payload)


def test_bundle_rejects_unavailable_evidence_that_still_carries_cases() -> None:
    bundle = _bundle(fixture_result("mixed"))
    payload = _bundle_payload(bundle) | {"status": "unavailable"}
    with pytest.raises(ValueError, match="requires an explicit reason"):
        TradeCaseBundle.model_validate(payload)
    payload = _bundle_payload(bundle) | {
        "status": "unavailable",
        "cases": (),
        "selection": None,
        "reason": "missing_market_bars",
        "empty_reason": "no_trades",
    }
    with pytest.raises(ValueError, match="cannot be empty-but-available"):
        TradeCaseBundle.model_validate(payload)


def test_empty_available_evidence_requires_the_no_trades_reason() -> None:
    bundle = _bundle(fixture_result("flat"))
    payload = _bundle_payload(bundle) | {"empty_reason": None}
    with pytest.raises(ValueError, match="requires a no-trades reason"):
        TradeCaseBundle.model_validate(payload)


def test_bundle_rejects_duplicate_case_ids() -> None:
    bundle = _bundle(fixture_result("mixed"))
    payload = _bundle_payload(bundle)
    cases = list(cast("tuple[dict[str, Any], ...]", payload["cases"]))
    cases[1] = {**cases[1], "case_id": cases[0]["case_id"]}
    payload["cases"] = tuple(cases)
    with pytest.raises(ValueError, match="Case IDs must be unique"):
        TradeCaseBundle.model_validate(payload)


@pytest.mark.parametrize(
    ("attribute", "reason"),
    [
        ("timestamps", "missing_timestamps"),
        ("execution_records", "missing_execution_records"),
        ("account_history", "missing_account_history"),
        ("bar_signals", "missing_market_bars"),
        ("bar_targets", "missing_market_bars"),
    ],
)
def test_missing_capture_is_reported_per_stream(attribute: str, reason: str) -> None:
    base = fixture_result("mixed")
    result = replace(base, **{attribute: None})  # type: ignore[arg-type]
    bundle = _bundle(result)
    assert bundle.status == "unavailable"
    assert bundle.reason == reason


def test_empty_executed_input_is_available_without_cases() -> None:
    """An empty frame executes nothing; that is no_trades, not missing evidence."""
    import pandas as pd

    from tradingdev.domain.backtest.engines import create_backtest_engine
    from tradingdev.domain.backtest.schemas import BacktestConfig

    timestamps = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    config = BacktestConfig(
        symbol="BTCUSDT",
        timeframe="1h",
        start_date=timestamps[0].to_pydatetime(),
        end_date=timestamps[-1].to_pydatetime(),
        init_cash=1000.0,
    )
    empty = pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "signal"]
    )
    result = create_backtest_engine(config).run(empty)
    bundle = _bundle(result)
    assert bundle.status == "available"
    assert bundle.empty_reason == "no_trades"
    assert bundle.cases == ()


def test_empty_bar_sequence_is_available_without_cases() -> None:
    base = fixture_result("mixed")
    assert base.market_bars is not None
    assert base.bar_signals is not None
    assert base.bar_targets is not None
    assert base.timestamps is not None
    result = replace(
        base,
        market_bars=base.market_bars[:0],
        bar_signals=base.bar_signals[:0],
        bar_targets=base.bar_targets[:0],
        timestamps=base.timestamps[:0],
        account_history=[],
        execution_records=[],
        trades=[],
    )
    bundle = _bundle(result)
    assert bundle.status == "available"
    assert bundle.empty_reason == "no_trades"


def test_mismatched_capture_lengths_are_rejected() -> None:
    base = fixture_result("mixed")
    assert base.bar_signals is not None
    result = replace(base, bar_signals=base.bar_signals[:-1])
    with pytest.raises(ValueError, match="different lengths"):
        _bundle(result)


def test_verify_rejects_foreign_run_and_manifest_identity() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    artifacts = build_trade_case_artifacts("run", None, {"full": bundle})
    foreign = artifacts.model_copy(update={"run_id": "other"})
    with pytest.raises(ValueError, match="different run"):
        verify_trade_cases(foreign, observations_bundle(result))
    manifest = artifacts.model_copy(update={"manifest_hash": "c" * 64})
    with pytest.raises(ValueError, match="identity differs"):
        verify_trade_cases(manifest, observations_bundle(result))


def test_verify_rejects_a_rejection_that_differs_from_its_execution() -> None:
    result = fixture_result("rejected")
    bundle = _bundle(result)
    case = bundle.cases[0]
    bars = list(case.bars)
    index = next(
        offset
        for offset, bar in enumerate(bars)
        if bar.bar_index == case.anchor_bar_index
    )
    rejection = bars[index].rejections[0].model_copy(update={"execution_id": 7})
    bars[index] = bars[index].model_copy(update={"rejections": (rejection,)})
    tampered = bundle.model_copy(
        update={
            "cases": (case.model_copy(update={"bars": tuple(bars)}), *bundle.cases[1:])
        }
    )
    with pytest.raises(ValueError, match="no recorded rejected execution"):
        _verified(tampered, result)


def test_verify_rejects_a_trade_reference_outside_the_saved_trades() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(item for item in bundle.cases if item.trade_id is not None)
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"trade_id": 99}),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="outside the saved sequence"):
        _verified(tampered, result)


def test_verify_rejects_a_trade_whose_entry_differs() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(item for item in bundle.cases if item.trade_id is not None)
    assert case.entry_bar_index is not None
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"entry_bar_index": case.entry_bar_index + 1}),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="trade reference differs"):
        _verified(tampered, result)


def test_verify_rejects_a_trade_whose_direction_differs() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(item for item in bundle.cases if item.trade_id is not None)
    assert case.direction is not None
    flipped = "short" if case.direction == "long" else "long"
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"direction": flipped}),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="trade reference differs"):
        _verified(tampered, result)


def test_verify_rejects_a_trade_whose_exit_differs() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(
        item
        for item in bundle.cases
        if item.trade_id is not None and item.exit_bar_index is not None
    )
    assert case.exit_bar_index is not None
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"exit_bar_index": case.exit_bar_index + 1}),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="trade reference differs"):
        _verified(tampered, result)


def test_verify_requires_observations_with_timestamps_and_account_history() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    observations = observations_bundle(result)
    scope = observations.scopes["full"]
    no_timestamps = observations.model_copy(
        update={
            "scopes": {
                "full": scope.model_copy(update={"timestamps": None}),
            }
        }
    )
    with pytest.raises(ValueError, match="observation timestamps"):
        verify_trade_cases(
            build_trade_case_artifacts("run", None, {"full": bundle}), no_timestamps
        )
    no_history = observations.model_copy(
        update={
            "scopes": {
                "full": scope.model_copy(update={"account_history": None}),
            }
        }
    )
    with pytest.raises(ValueError, match="account history"):
        verify_trade_cases(
            build_trade_case_artifacts("run", None, {"full": bundle}), no_history
        )
    no_ledger = observations.model_copy(
        update={
            "scopes": {
                "full": scope.model_copy(update={"execution_records": None}),
            }
        }
    )
    with pytest.raises(ValueError, match="execution ledger"):
        verify_trade_cases(
            build_trade_case_artifacts("run", None, {"full": bundle}), no_ledger
        )


def test_case_bar_rejects_a_low_above_another_price() -> None:
    with pytest.raises(ValueError, match="low is above"):
        CaseBar(
            bar_index=0,
            timestamp="2024-01-01T00:00:00+00:00",
            open=10.0,
            high=12.0,
            low=11.0,
            close=10.5,
            signal=0,
            target_position=0,
            position_after=0.0,
        )


def test_selection_rejects_a_zero_candidate_count() -> None:
    bundle = _bundle(fixture_result("mixed"))
    counts = dict(cast("dict[str, int]", _valid_selection(bundle)["candidate_counts"]))
    counts[next(iter(counts))] = 0
    payload = _valid_selection(bundle) | {"candidate_counts": counts}
    with pytest.raises(ValueError, match="at least one candidate"):
        CaseSelection.model_validate(payload)


def test_artifacts_reject_a_bundle_keyed_by_another_scope() -> None:
    bundle = _bundle(fixture_result("mixed"))
    with pytest.raises(ValueError, match="identity differs from its artifact"):
        build_trade_case_artifacts("run", None, {"other": bundle})


def test_numeric_observation_indices_are_not_timestamps() -> None:
    result = fixture_result("mixed")
    import numpy as np

    numeric = replace(result, timestamps=np.arange(len(result.equity_curve)))
    with pytest.raises(ValueError, match="Numeric observation indices"):
        _bundle(numeric)


def test_verify_rejects_a_changed_fill_price() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(item for item in bundle.cases if item.kind == "long_entry")
    bars = list(case.bars)
    index = next(
        offset
        for offset, bar in enumerate(bars)
        if bar.bar_index == case.anchor_bar_index
    )
    fill = bars[index].fills[0].model_copy(update={"price": 1.0})
    bars[index] = bars[index].model_copy(update={"fills": (fill,)})
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"bars": tuple(bars)}),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="differs from its recorded execution"):
        _verified(tampered, result)


def test_verify_rejects_a_changed_fill_bar_close() -> None:
    result = fixture_result("mixed")
    bundle = _bundle(result)
    case = next(item for item in bundle.cases if item.kind == "long_entry")
    bars = list(case.bars)
    index = next(
        offset
        for offset, bar in enumerate(bars)
        if bar.bar_index == case.anchor_bar_index
    )
    # Change both the bar close and the saved account mark so only the
    # execution market reference can reject the tampered bar.
    observations = observations_bundle(result)
    scope = observations.scopes["full"]
    assert scope.account_history is not None
    history = list(scope.account_history)
    state = history[index]
    history[index] = state.model_copy(update={"mark_price": state.mark_price + 1.0})
    tampered_observations = observations.model_copy(
        update={
            "scopes": {"full": scope.model_copy(update={"account_history": history})}
        }
    )
    bar = bars[index]
    bars[index] = bar.model_copy(
        update={
            "close": bar.close + 1.0,
            "high": bar.high + 1.0,
        }
    )
    tampered = bundle.model_copy(
        update={
            "cases": (
                case.model_copy(update={"bars": tuple(bars)}),
                *[item for item in bundle.cases if item is not case],
            )
        }
    )
    with pytest.raises(ValueError, match="recorded market"):
        verify_trade_cases(
            build_trade_case_artifacts("run", None, {"full": tampered}),
            tampered_observations,
        )


def test_verify_rejects_a_rejection_recorded_on_another_bar() -> None:
    result = fixture_result("rejected")
    bundle = _bundle(result)
    case = bundle.cases[0]
    bars = list(case.bars)
    index = next(
        offset
        for offset, bar in enumerate(bars)
        if bar.bar_index == case.anchor_bar_index
    )
    moved = bars[index].model_copy(
        update={
            "rejections": (
                bars[index].rejections[0].model_copy(update={"execution_id": 0}),
            )
        }
    )
    # Move the rejection onto a neighbouring bar that keeps the same window.
    bars[index] = bars[index].model_copy(update={"rejections": ()})
    bars[index + 1] = bars[index + 1].model_copy(
        update={"rejections": moved.rejections}
    )
    tampered = bundle.model_copy(
        update={"cases": (case.model_copy(update={"bars": tuple(bars)}),)}
    )
    with pytest.raises(ValueError, match="rejection differs"):
        _verified(tampered, result)


def test_a_scope_that_cannot_be_captured_keeps_the_run_publishable() -> None:
    """Supplementary evidence must never abort an already completed backtest."""
    result = fixture_result("mixed")
    assert result.market_bars is not None
    broken = result.market_bars.copy()
    broken[4] = (broken[4][0], broken[4][2], broken[4][1], broken[4][3])
    pipeline = PipelineResult(
        mode="simple", backtest_result=replace(result, market_bars=broken)
    )
    artifacts = cases_from_pipeline(
        "run",
        pipeline,
        strategy_id="fixture",
        revision_id=None,
        source_hash=None,
        dataset_id=None,
        symbol="BTCUSDT",
        timeframe="1h",
        scope_parameters={"full": {}},
    )
    bundle = artifacts.scopes["full"]
    assert bundle.status == "unavailable"
    assert bundle.reason == "case_evidence_failed"
    assert bundle.cases == ()


def test_timestamps_without_a_value_are_rejected() -> None:
    import numpy as np

    base = fixture_result("mixed")
    assert base.timestamps is not None
    missing = np.full(
        len(base.timestamps), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"
    )
    with pytest.raises(ValueError, match="Missing observation timestamp"):
        _bundle(replace(base, timestamps=missing))


def test_trades_without_a_usable_direction_or_entry_are_skipped() -> None:
    base = fixture_result("rejected")
    bundle = _bundle(
        replace(
            base,
            trades=[
                {"direction": True, "entry_idx": 3, "exit_idx": 3, "status": "closed"},
                {"direction": 1, "entry_idx": -1, "exit_idx": 3, "status": "closed"},
                {"direction": 1, "entry_idx": 3, "exit_idx": 3, "status": "closed"},
            ],
        )
    )
    # The two malformed trades are skipped; the valid one and the recorded
    # rejected attempt remain as evidence.
    assert [case.trade_id for case in bundle.cases] == [2, None]


def test_a_captured_signal_outside_the_vocabulary_is_rejected() -> None:

    base = fixture_result("mixed")
    assert base.bar_signals is not None
    signals = base.bar_signals.copy()
    signals[3] = 2
    with pytest.raises(ValueError, match="outside -1/0/1"):
        _bundle(replace(base, bar_signals=signals))


def test_a_declared_rolling_trace_is_bound_to_the_case_identity() -> None:
    import hashlib
    import json

    base = fixture_result("mixed")
    trace = {"entries": [{"fold": 0, "model": "m1", "revision": "r1"}]}
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    expected = hashlib.sha256(
        json.dumps(trace, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()
    assert bundle.identity.rolling_trace_sha256 == expected
    assert bundle.status == "available"


@pytest.mark.parametrize(
    "trace",
    [
        [],
        {},
        {"rolls": []},
        {"rolls": [{"trained": False, "retrain_bar": 3}]},
        {"entries": [{}]},
        # A trained flag alone does not say which model was fitted or on what.
        {"rolls": [{"trained": True}]},
        # A boolean is not a model identifier, even though bool is an int.
        {"rolls": [{"model_id": False}]},
        {"rolls": [{"model_id": 7}]},
        {"entries": [{"model": ""}]},
        # A trained roll whose window runs backwards is not a valid record.
        {
            "rolls": [
                {"trained": True, "retrain_bar": 3, "train_start": 10, "train_end": 5}
            ]
        },
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": "2024-01-02T00:00:00Z",
                    "train_end": "2024-01-01T00:00:00Z",
                }
            ]
        },
        # A non-boolean trained flag is a malformed record, not evidence.
        {"rolls": [{"trained": "yes", "retrain_bar": 3}]},
        # An impossible date must not fall back to a string comparison.
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": "2024-02-30T00:00:00Z",
                    "train_end": "2024-03-01T00:00:00Z",
                }
            ]
        },
        # A naive and an aware timestamp cannot be ordered, so the record fails.
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": "2024-01-01T00:00:00Z",
                    "train_end": "2024-01-02T00:00:00",
                }
            ]
        },
        # A number and a timestamp are not a comparable window.
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": 3,
                    "train_end": "2024-01-02T00:00:00Z",
                }
            ]
        },
        # An impossible date must not fall back to a string comparison.
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": "2024-02-30T00:00:00Z",
                    "train_end": "2024-03-01T00:00:00Z",
                }
            ]
        },
        # A naive and an aware timestamp cannot be ordered, so the record fails.
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": "2024-01-01T00:00:00Z",
                    "train_end": "2024-01-02T00:00:00",
                }
            ]
        },
        # A number and a timestamp are not a comparable window.
        {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": 3,
                    "train_start": 3,
                    "train_end": "2024-01-02T00:00:00Z",
                }
            ]
        },
        # An available initial model does not excuse an incoherent roll.
        {
            "initial_model_available": True,
            "rolls": [
                {"trained": True, "retrain_bar": 3, "train_start": 10, "train_end": 5}
            ],
        },
    ],
)
def test_a_declared_but_unusable_rolling_trace_is_unavailable(trace: object) -> None:
    base = fixture_result("mixed")
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    assert bundle.status == "unavailable"
    assert bundle.reason == "missing_model_evidence"


def test_a_trained_roll_is_accepted_as_model_evidence() -> None:
    base = fixture_result("mixed")
    trace = {
        "rolls": [
            {
                "index": 0,
                "trained": True,
                "retrain_bar": 3,
                "train_start": "2024-01-01T00:00:00Z",
                "train_end": "2024-01-02T00:00:00Z",
            }
        ]
    }
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    assert bundle.status == "available"
    assert bundle.identity.rolling_trace_sha256 is not None


def test_a_trace_that_cannot_be_digested_is_unavailable_not_an_error() -> None:
    """A malformed record must not abort publication of a completed backtest."""
    base = fixture_result("mixed")
    trace = {
        "rolls": [
            {"trained": True, "retrain_bar": 3, "train_start": 1, "train_end": 2}
        ],
        1: "mixed keys cannot be written canonically",
    }
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    assert bundle.status == "unavailable"
    assert bundle.reason == "missing_model_evidence"


def test_a_window_of_datetime_objects_is_accepted() -> None:
    """The rolling producer records datetimes, not only ISO strings."""
    from datetime import datetime

    base = fixture_result("mixed")
    trace = {
        "rolls": [
            {
                "trained": True,
                "retrain_bar": 3,
                "train_start": datetime(2024, 1, 1, tzinfo=UTC),
                "train_end": datetime(2024, 1, 2, tzinfo=UTC),
            }
        ]
    }
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    assert bundle.status == "available"
    stored, digest = storable_trace(trace)
    assert stored is not None
    rolls = stored["rolls"]
    assert isinstance(rolls, list)
    first = rolls[0]
    assert isinstance(first, dict)
    assert first["train_start"] == "2024-01-01T00:00:00+00:00"
    assert bundle.identity.rolling_trace_sha256 == digest


def test_a_starved_rolling_run_keeps_its_initial_model_evidence() -> None:
    """Every retrain can be skipped while the initial model still scores."""
    base = fixture_result("mixed")
    trace = {
        "initial_model_available": True,
        "bars": 24,
        "bars_scored": 24,
        "rolls": [
            {
                "index": 0,
                "trained": False,
                "retrain_bar": 5,
                "train_start": "2024-01-01T00:00:00Z",
                "train_end": "2024-01-02T00:00:00Z",
            }
        ],
    }
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    assert bundle.status == "available"
    assert bundle.identity.rolling_trace_sha256 is not None


def test_pickling_a_result_drops_the_case_scratch_arrays() -> None:
    import pickle

    result = fixture_result("mixed")
    assert result.market_bars is not None
    restored = pickle.loads(pickle.dumps(result))
    assert restored.market_bars is None
    assert restored.bar_signals is None
    assert restored.bar_targets is None
    assert restored.trades == result.trades


def test_a_huge_integer_window_is_rejected_without_an_overflow() -> None:
    """A bound that cannot become a float is still just a malformed window."""
    base = fixture_result("mixed")
    trace = {
        "rolls": [
            {
                "trained": True,
                "retrain_bar": 3,
                "train_start": 10**400,
                "train_end": 2,
            }
        ]
    }
    bundle = _bundle(replace(base, metric_metadata={"rolling_trace": trace}))
    assert bundle.status == "unavailable"
    assert bundle.reason == "missing_model_evidence"


def test_a_trained_roll_past_the_last_bar_is_not_evidence() -> None:
    """A roll at or beyond the scored bars cannot have produced their signals."""
    base = fixture_result("mixed")
    assert base.market_bars is not None
    count = len(base.market_bars)

    def trace(retrain_bar: int) -> dict[str, object]:
        return {
            "rolls": [
                {
                    "trained": True,
                    "retrain_bar": retrain_bar,
                    "train_start": "2024-01-01T00:00:00Z",
                    "train_end": "2024-01-02T00:00:00Z",
                }
            ]
        }

    inside = _bundle(replace(base, metric_metadata={"rolling_trace": trace(count - 1)}))
    assert inside.status == "available"
    past = _bundle(replace(base, metric_metadata={"rolling_trace": trace(count)}))
    assert past.status == "unavailable"
    assert past.reason == "missing_model_evidence"
