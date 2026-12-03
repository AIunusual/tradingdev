"""Fixed synthetic cases: signal timing, fills, rejections and identity."""

from __future__ import annotations

import re

import pandas as pd
import pytest
from pydantic import ValidationError
from tests.domain.test_confirmation_presentation import _manifest

from tradingdev.adapters.presentation.confirmation_cases import (
    render_case_html,
    render_case_text,
)
from tradingdev.domain.confirmation_cases import (
    CASE_ALGORITHM_VERSION,
    CASE_DISCLAIMER,
    MAX_CASE_BARS,
    MIN_CASE_BARS,
    CaseEvidence,
    build_case_evidence,
    current_case_frame,
    unavailable_case_evidence,
)


def _frame(
    signals: list[int],
    *,
    start: str = "2024-01-01T00:00:00Z",
) -> pd.DataFrame:
    rows = len(signals)
    # Deterministic 100, 101, 102 ... closes; open is always close - 0.5.
    close = [100.0 + index for index in range(rows)]
    origin = pd.Timestamp(start)
    origin = (
        origin.tz_convert("UTC")
        if origin.tzinfo is not None
        else origin.tz_localize("UTC")
    )
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(origin, periods=rows, freq="h"),
            "open": [value - 0.5 for value in close],
            "high": [value + 1.0 for value in close],
            "low": [value - 1.0 for value in close],
            "close": close,
            "volume": [1000.0] * rows,
            "signal": signals,
        }
    )


def _evidence(signals: list[int], **backtest: object) -> CaseEvidence:
    manifest = _manifest(backtest=dict(backtest))
    return build_case_evidence(manifest, _frame(signals))


def test_long_entry_fills_on_the_next_open_with_slippage() -> None:
    # Signal at index 2; the engine's fixed shift fills at index 3's open.
    # Hand-computed: open[3] = 103 - 0.5 = 102.5; buy slippage 0.2%
    # => 102.5 * 1.002 = 102.705.
    evidence = _evidence([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], slippage=0.002)
    assert evidence.available, evidence.unavailable
    bars = evidence.cases[0].bars
    assert bars[2].signal == 1
    assert not bars[2].fills
    assert bars[2].position_after == 0
    fill = bars[3].fills[0]
    assert fill is not None
    assert fill.side == "buy"
    assert fill.signal_bar_index == 2
    assert fill.price == pytest.approx(102.705)
    assert fill.reason == "signal"
    assert fill.slippage_cost > 0
    assert fill.slippage_cost == pytest.approx(abs(102.705 - 102.5) * fill.size)
    assert bars[3].position_after == 1
    assert "signal_fill_next_bar" in evidence.cases[0].behaviors
    assert "long_entry" in evidence.cases[0].behaviors


def test_short_entry_and_reversal_use_the_same_shifted_rules() -> None:
    # Long from index 1, short from index 3: one reversal at index 4.
    evidence = _evidence([0, 1, 1, -1, -1, 0, 0, 0, 0, 0, 0, 0])
    assert evidence.available, evidence.unavailable
    bars = evidence.cases[0].bars
    reversal = bars[4].fills[0]
    assert reversal is not None
    assert reversal.side == "sell"
    assert reversal.signal_bar_index == 3
    assert bars[4].position_after == -1
    assert "short_entry" in evidence.cases[0].behaviors
    assert "reversal" in evidence.cases[0].behaviors


def test_open_position_at_window_end_is_reported() -> None:
    evidence = _evidence([0, 1] + [1] * 58)
    assert evidence.available, evidence.unavailable
    case = evidence.cases[0]
    assert len(case.bars) == MAX_CASE_BARS
    assert case.bars[-1].position_after == 1
    assert "open_position_at_window_end" in case.behaviors


def test_no_trade_lists_every_untriggered_behavior() -> None:
    evidence = _evidence([0] * 20)
    assert evidence.available, evidence.unavailable
    case = evidence.cases[0]
    assert case.behaviors == ("no_trade",)
    assert "long_entry" in case.untriggered
    assert "rejected_order" in case.untriggered
    assert "沒有交易訊號" in case.label


def test_rejected_order_is_never_rendered_as_a_buy() -> None:
    # A fixed value below the engine's minimum size is rejected, not filled.
    evidence = _evidence([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], position_size=1e-9)
    assert evidence.available, evidence.unavailable
    case = evidence.cases[0]
    rejected = [bar for bar in case.bars if bar.rejection is not None]
    assert rejected, case.behaviors
    assert not rejected[0].fills
    assert rejected[0].rejection is not None
    assert rejected[0].rejection.reason == "minsizenotreached"
    assert rejected[0].position_after == 0
    assert "rejected_order" in case.behaviors
    assert "long_entry" in case.untriggered
    text = render_case_text(evidence)
    assert "拒絕（minsizenotreached）" in text
    assert re.search(r"買入 \d", text) is None
    html = render_case_html(evidence)
    assert "拒絕（minsizenotreached）" in html
    assert re.search(r"買入 \d", html) is None


def test_terminal_liquidation_uses_the_final_close_price() -> None:
    # Position stays long; the engine closes it at the final close with costs.
    # Hand-computed: close[-1] = 111; sell slippage 0.2% => 111 * 0.998 = 110.778.
    evidence = _evidence([0] + [1] * 11, slippage=0.002, fees=0.0)
    assert evidence.available, evidence.unavailable
    bars = evidence.cases[0].bars
    terminal = bars[-1].fills[0]
    assert terminal is not None
    assert terminal.reason == "terminal_liquidation"
    assert terminal.side == "sell"
    assert terminal.price == pytest.approx(110.778)
    assert "terminal_liquidation" in evidence.cases[0].behaviors


def test_timestamps_are_explicit_utc() -> None:
    manifest = _manifest()
    evidence = build_case_evidence(
        manifest, _frame([0, 1, 1, 1, 1, 1, 1, 1], start="2024-03-01T00:00:00+08:00")
    )
    assert evidence.available, evidence.unavailable
    assert evidence.cases[0].bars[0].timestamp == "2024-02-29T16:00:00Z"


def test_binding_is_tied_to_one_manifest_and_algorithm_version() -> None:
    frame = current_case_frame()
    frame["signal"] = [0, 0, 1] + [0] * (len(frame) - 3)
    evidence = build_case_evidence(_manifest(), frame)
    assert evidence.binding.algorithm_version == CASE_ALGORITHM_VERSION
    evidence.verify_for_manifest(evidence.binding.manifest_hash)
    with pytest.raises(ValueError, match="another execution"):
        evidence.verify_for_manifest("0" * 64)
    payload = evidence.binding.model_dump(mode="json")
    payload["binding_hash"] = "f" * 64
    with pytest.raises(ValidationError, match="binding hash"):
        type(evidence.binding).model_validate(payload)


def test_evidence_from_another_fixture_is_rejected_for_the_current_plan() -> None:
    manifest = _manifest()
    evidence = build_case_evidence(
        manifest, _frame([0, 1, 1, 1, 1, 1, 1, 1], start="2024-01-02T00:00:00Z")
    )
    assert evidence.available, evidence.unavailable
    with pytest.raises(ValueError, match="fixture"):
        evidence.verify_for_manifest(manifest.manifest_hash)


def test_long_indicator_name_is_reported_without_blocking() -> None:
    frame = _frame([0, 1, 1, 1, 1, 1, 1, 1])
    frame["x" * 33] = [100.0 + index for index in range(len(frame))]
    evidence = build_case_evidence(_manifest(), frame)
    assert not evidence.available
    assert evidence.unavailable is not None
    assert evidence.unavailable.code == "case_evidence_failed"


def test_long_engine_failure_message_is_reported_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tradingdev.domain.confirmation_cases as cases

    def explode(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("x" * 1000)

    monkeypatch.setattr(cases, "create_backtest_engine", explode)
    evidence = build_case_evidence(_manifest(), _frame([0, 1, 1, 1, 1, 1, 1, 1]))
    assert not evidence.available
    assert evidence.unavailable is not None
    assert evidence.unavailable.code == "case_simulation_failed"
    assert len(evidence.unavailable.message) <= 600


def test_unavailable_evidence_keeps_the_confirmation_flow() -> None:
    manifest = _manifest()
    evidence = build_case_evidence(manifest, None)
    assert not evidence.available
    assert evidence.unavailable is not None
    assert evidence.unavailable.code == "synthetic_signals_unavailable"
    assert evidence.unavailable.known_rules
    text = render_case_text(evidence)
    assert "目前不提供案例" in text
    assert CASE_DISCLAIMER in text

    trained = unavailable_case_evidence(
        manifest,
        code="training_required",
        message="此策略須先訓練，沒有可用模型時不提供案例。",
    )
    assert trained.availability.reason == "training_required"
    assert trained.cases == ()


def test_final_window_is_added_only_when_it_shows_an_outcome() -> None:
    quiet = _evidence([0, 1] + [0] * 78)
    assert len(quiet.cases) == 1
    active = _evidence([0, 1] + [0] * 68 + [1] * 10)
    assert len(active.cases) == 2
    assert active.cases[1].window_start_index == 80 - 16
    assert "long_entry" in active.cases[1].behaviors


def test_case_evidence_rejects_more_than_its_bounds() -> None:
    evidence = _evidence([0, 1, 1, 1, 1, 1, 1, 1])
    payload = evidence.model_dump(mode="json")
    case = evidence.cases[0]
    payload["cases"] = (case, case, case)
    with pytest.raises(ValidationError, match="window bound"):
        CaseEvidence.model_validate(payload)


def test_preflight_payload_rejects_cases_from_another_manifest() -> None:
    from tests.domain.test_confirmation_presentation import _receipt

    from tradingdev.domain.preflight import PreflightPayload

    first = _manifest()
    second = _manifest(backtest={"fees": 0.001})
    evidence = build_case_evidence(first, _frame([0, 1, 1, 1, 1, 1, 1, 1]))
    with pytest.raises(ValidationError, match="another execution"):
        PreflightPayload(
            manifest=second,
            original_config_path="/tmp/config.yaml",
            receipt=_receipt(second),
            cases=evidence,
        )


def test_short_entry_from_flat_uses_the_same_delay() -> None:
    evidence = _evidence([0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert evidence.available, evidence.unavailable
    bars = evidence.cases[0].bars
    fill = bars[2].fills[0]
    assert fill.side == "sell"
    assert fill.signal_bar_index == 1
    assert bars[2].position_after == -1
    assert "short_entry" in evidence.cases[0].behaviors
    assert "long_entry" in evidence.cases[0].untriggered


def test_insufficient_synthetic_bars_is_reported() -> None:
    manifest = _manifest()
    evidence = build_case_evidence(manifest, _frame([0, 1, 1, 1]))
    assert not evidence.available
    assert evidence.unavailable is not None
    assert evidence.unavailable.code == "insufficient_synthetic_bars"
    assert "4" in evidence.unavailable.message


def test_late_first_signal_still_produces_a_minimum_case_window() -> None:
    # A first signal near the end of the fixture must not create a window
    # shorter than SyntheticCase.bars allows; optional cases must degrade to
    # an explicit reason, never fail preparation.
    signals = [0] * 240
    signals[238] = 1
    evidence = _evidence(signals)
    assert evidence.available, evidence.unavailable
    assert evidence.cases
    window = evidence.cases[0]
    assert len(window.bars) >= MIN_CASE_BARS
    assert window.window_start_index <= 238
    assert window.window_start_index + len(window.bars) > 238
    # The engine fills at bar 239's open and liquidates at its close, so the
    # same bar shows both a long entry and an exit-to-flat.
    assert "long_entry" in window.behaviors
    assert "exit_to_flat" in window.behaviors
    assert "terminal_liquidation" in window.behaviors
    assert "long_entry" not in window.untriggered
    assert "exit_to_flat" not in window.untriggered


def test_volume_reversal_keeps_both_same_bar_fills() -> None:
    # Volume mode closes and re-opens at the same open price on a reversal.
    evidence = _evidence(
        [0, 1, 1, -1, -1, 0, 0, 0, 0, 0, 0, 0],
        mode="volume",
        position_size=200.0,
    )
    assert evidence.available, evidence.unavailable
    bars = evidence.cases[0].bars
    reversal = bars[4].fills
    # Closing the long and opening the short are both sells at the same open.
    assert [fill.side for fill in reversal] == ["sell", "sell"]
    assert reversal[0].price == pytest.approx(103.5)
    assert reversal[1].price == pytest.approx(103.5)
    assert bars[4].position_after == -1
    assert "reversal" in evidence.cases[0].behaviors
    # Volume mode keeps a position when signal=0 (signal_as_position=False).
    assert bars[6].position_after == -1
    assert bars[-1].fills[0].reason == "terminal_liquidation"
    assert bars[-1].position_after == 0


def test_volume_stop_reentry_keeps_engine_reason() -> None:
    # A small stop on a persistent long signal triggers an intra-bar stop and
    # the shared engine re-enters at that bar's close (re_entry_after_sl=True).
    close = [100.0, 100.0, 100.0, 90.0] + [90.0] * 8
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2024-01-01T00:00:00Z", periods=len(close), freq="h"
            ),
            "open": [value - 0.5 for value in close],
            "high": [value + 1.0 for value in close],
            "low": [value - 1.0 for value in close],
            "close": close,
            "volume": [1000.0] * len(close),
            "signal": [0, 1] + [1] * 10,
        }
    )
    manifest = _manifest(
        backtest={
            "mode": "volume",
            "position_size": 200.0,
            "stop_loss": 0.01,
            "re_entry_after_sl": True,
            "monthly_max_loss": 100000.0,
        }
    )
    evidence = build_case_evidence(manifest, frame)
    assert evidence.available, evidence.unavailable
    fills = [fill for bar in evidence.cases[0].bars for fill in bar.fills]
    reentry = [
        fill
        for fill in fills
        if fill.side == "buy" and fill.price == pytest.approx(90.0)
    ]
    assert reentry, "The engine must re-enter at the stop bar's close"
    assert reentry[0].reason == "engine"
    assert reentry[0].signal_bar_index is None


def test_html_and_text_are_offline_and_bounded() -> None:
    from tradingdev.adapters.presentation.confirmation_cases import (
        MAX_CASE_HTML_BYTES,
        MAX_CASE_TEXT_BYTES,
        render_case_documents,
    )

    evidence = _evidence([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    documents = render_case_documents(evidence)
    assert "<script" not in documents.html
    assert "http://" not in documents.html
    assert "https://" not in documents.html
    assert len(documents.html.encode()) <= MAX_CASE_HTML_BYTES
    assert len(documents.text.encode()) <= MAX_CASE_TEXT_BYTES
    assert CASE_DISCLAIMER in documents.html
    assert CASE_DISCLAIMER in documents.text


def test_html_draws_k_bars_with_signal_and_fill_markers() -> None:
    # Signal at bar 2, fill at bar 3: both must be visible on the offline chart.
    evidence = _evidence([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    html = render_case_html(evidence)
    assert "<svg" in html
    assert "data-kind='signal'" in html
    assert "data-kind='fill'" in html
    assert "data-bar='3'" in html
    assert "data-bar='4'" in html
    assert "訊號" in html and "成交" in html


def test_volume_signal_as_position_exit_clears_the_position() -> None:
    evidence = _evidence(
        [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        mode="volume",
        position_size=200.0,
        signal_as_position=True,
    )
    assert evidence.available, evidence.unavailable
    bars = evidence.cases[0].bars
    assert bars[3].position_after == 1
    assert bars[4].position_after == 0
    assert bars[4].fills[0].side == "sell"
    assert "exit_to_flat" in evidence.cases[0].behaviors


def test_case_models_reject_incoherent_rows() -> None:
    from tradingdev.domain.confirmation_cases import (
        CaseBar,
        CaseFill,
        CaseRejection,
        SyntheticCase,
    )

    fill = CaseFill(
        side="buy", price=1.0, size=1.0, fees=0.0, slippage_cost=0.0, reason="signal"
    )
    rejection = CaseRejection(reason="minsizenotreached", requested_price=1.0)
    with pytest.raises(ValidationError, match="both fill and reject"):
        CaseBar(
            timestamp="2024-01-01T00:00:00Z",
            open=1.0,
            high=2.0,
            low=0.5,
            close=1.0,
            signal=1,
            target_position=1,
            position_after=1,
            fills=(fill,),
            rejection=rejection,
        )
    with pytest.raises(ValidationError, match="indicator bound"):
        CaseBar(
            timestamp="2024-01-01T00:00:00Z",
            open=1.0,
            high=2.0,
            low=0.5,
            close=1.0,
            signal=1,
            target_position=1,
            position_after=1,
            indicators={"a": 1.0, "b": 2.0, "c": 3.0},
        )
    with pytest.raises(ValidationError, match="short and non-empty"):
        CaseBar(
            timestamp="2024-01-01T00:00:00Z",
            open=1.0,
            high=2.0,
            low=0.5,
            close=1.0,
            signal=1,
            target_position=1,
            position_after=1,
            indicators={"x" * 33: 1.0},
        )

    case = _evidence([0, 1, 1, 1, 1, 1, 1, 1]).cases[0]
    payload = case.model_dump(mode="json")
    duplicated = {**payload, "behaviors": [payload["behaviors"][0]] * 2}
    with pytest.raises(ValidationError, match="distinct"):
        SyntheticCase.model_validate(duplicated)
    missing = {**payload, "untriggered": payload["untriggered"][1:]}
    with pytest.raises(ValidationError, match="exactly once"):
        SyntheticCase.model_validate(missing)
    overlap = {
        **payload,
        "behaviors": payload["behaviors"] + [payload["untriggered"][0]],
    }
    with pytest.raises(ValidationError, match="both triggered and untriggered"):
        SyntheticCase.model_validate(overlap)


def test_case_evidence_rejects_incoherent_availability() -> None:
    evidence = _evidence([0, 1, 1, 1, 1, 1, 1, 1])
    payload = evidence.model_dump(mode="json")
    with pytest.raises(ValidationError, match="either available or unavailable"):
        CaseEvidence.model_validate(
            {**payload, "unavailable": {"code": "training_required", "message": "x"}}
        )
    with pytest.raises(ValidationError, match="requires cases or an unavailable"):
        CaseEvidence.model_validate({**payload, "cases": []})
    with pytest.raises(ValidationError, match="fixed disclaimer"):
        CaseEvidence.model_validate({**payload, "disclaimer": "not the fixed text"})
    object.__setattr__(evidence.binding, "binding_hash", "0" * 64)
    with pytest.raises(ValueError, match="binding changed"):
        evidence.verify_for_manifest(evidence.binding.manifest_hash)


def test_minute_timeframe_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _manifest()
    rows = 12
    close = [100.0 + index for index in range(rows)]
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2024-01-01T00:00:00Z", periods=rows, freq="30min"
            ),
            "open": [value - 0.5 for value in close],
            "high": [value + 1.0 for value in close],
            "low": [value - 1.0 for value in close],
            "close": close,
            "volume": [1000.0] * rows,
            "signal": [0, 1] + [1] * 10,
        }
    )
    evidence = build_case_evidence(manifest, frame)
    assert evidence.available, evidence.unavailable
    assert evidence.binding.fixture is not None
    assert evidence.binding.fixture.timeframe == "30m"


def test_indicators_are_saved_and_rendered() -> None:
    manifest = _manifest()
    frame = _frame([0, 1, 1, 1, 1, 1, 1, 1])
    frame["sma"] = [100.0 + index for index in range(len(frame))]
    evidence = build_case_evidence(manifest, frame)
    assert evidence.available, evidence.unavailable
    bar = evidence.cases[0].bars[3]
    assert bar.indicators == {"sma": 103.0}
    assert "sma=103" in render_case_text(evidence)
    assert "sma=103" in render_case_html(evidence)


def test_engine_failure_is_reported_instead_of_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tradingdev.domain.confirmation_cases as cases

    def explode(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic engine failure")

    monkeypatch.setattr(cases, "create_backtest_engine", explode)
    evidence = build_case_evidence(_manifest(), _frame([0, 1, 1, 1, 1, 1, 1, 1]))
    assert not evidence.available
    assert evidence.unavailable is not None
    assert evidence.unavailable.code == "case_simulation_failed"
    assert "synthetic engine failure" in evidence.unavailable.message
