"""Bounded synthetic trading cases for the pre-execution confirmation page.

The evidence here answers one question only: on a fixed, synthetic bar series,
which signals did the captured strategy emit, what position did each bar target,
and which fills or rejections did the shared execution engine record? It is an
illustration, not a historical backtest, and it never reads market data.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tradingdev.domain.backtest.engines import create_backtest_engine
from tradingdev.domain.backtest.execution_policy import EXECUTION_POLICY_VERSION
from tradingdev.domain.backtest.schemas import BacktestConfig

if TYPE_CHECKING:
    from tradingdev.domain.backtest.result import BacktestResult
    from tradingdev.domain.execution import ExecutionManifest

CASE_ALGORITHM_VERSION = "confirmation-case-v1"
CASE_FIXTURE_ID = "synthetic-dry-run-240-v1"
MAX_CASE_BARS = 40
FINAL_CASE_BARS = 16
MAX_CASE_INDICATORS = 2
MIN_CASE_BARS = 8
CASE_DISCLAIMER = "假設示意，非歷史回測、非績效證據。"
CASE_KNOWN_RULES = (
    "訊號成立後，於下一根 K 棒開盤成交（固定延遲一根）。",
    "成交價依設定的滑價率調整；手續費與滑價成本分開顯示。",
    "期末仍有持倉時，以最後一根收盤價平倉並計入出場成本。",
)

type CaseBehavior = Literal[
    "long_entry",
    "short_entry",
    "reversal",
    "exit_to_flat",
    "rejected_order",
    "signal_fill_next_bar",
    "terminal_liquidation",
    "open_position_at_window_end",
    "no_trade",
]
type CaseFillReason = Literal["signal", "terminal_liquidation", "engine"]
type CaseSide = Literal["buy", "sell"]
type CaseDirection = Literal[-1, 0, 1]
type CaseUnavailableCode = Literal[
    "training_required",
    "bundled_strategy_not_executed",
    "comparison_plan",
    "synthetic_signals_unavailable",
    "insufficient_synthetic_bars",
    "case_simulation_failed",
    "case_evidence_failed",
    "case_render_failed",
]

CASE_BEHAVIORS: tuple[CaseBehavior, ...] = (
    "long_entry",
    "short_entry",
    "reversal",
    "exit_to_flat",
    "rejected_order",
    "signal_fill_next_bar",
    "terminal_liquidation",
    "open_position_at_window_end",
    "no_trade",
)
CASE_BEHAVIOR_LABELS: dict[CaseBehavior, str] = {
    "long_entry": "多單進場",
    "short_entry": "空單進場",
    "reversal": "反向翻倉",
    "exit_to_flat": "出場空手",
    "rejected_order": "委託被拒絕",
    "signal_fill_next_bar": "訊號後下一根成交",
    "terminal_liquidation": "期末平倉",
    "open_position_at_window_end": "視窗結束仍持倉",
    "no_trade": "沒有成交",
}

_OHLCV = ("open", "high", "low", "close", "volume")
_RESERVED = {"timestamp", "signal", "size_weight", *_OHLCV}


class _CaseModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


def _tuple_from_json(value: object) -> object:
    """Accept JSON arrays for immutable sequences without coercing scalars."""
    return tuple(value) if isinstance(value, list) else value


class CaseFixtureIdentity(_CaseModel):
    """Fixed synthetic input identity; never a historical market series."""

    fixture_id: str = Field(min_length=1, max_length=64)
    rows: int = Field(ge=MIN_CASE_BARS)
    timeframe: str = Field(min_length=1, max_length=16)
    start: str = Field(min_length=20, max_length=40)
    ohlcv_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CaseExecutionSettings(_CaseModel):
    """Effective execution rules that produced the displayed fills."""

    mode: Literal["signal", "volume"]
    fees: float
    slippage: float
    init_cash: float | None = None
    position_size: float | None = None
    signal_as_position: bool
    stop_loss: float | None = None
    take_profit: float | None = None
    execution_policy_version: str


class CaseBinding(_CaseModel):
    """Everything that makes this evidence valid for exactly one plan."""

    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    strategy_id: str
    revision_id: str | None = None
    source_hash: str | None = None
    fixture: CaseFixtureIdentity | None = None
    execution: CaseExecutionSettings
    algorithm_version: str
    binding_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @staticmethod
    def digest(payload: dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    def recompute_hash(self) -> str:
        payload = self.model_dump(mode="json", exclude={"binding_hash"})
        return self.digest(payload)

    @model_validator(mode="after")
    def matching_hash(self) -> Self:
        if self.binding_hash != self.recompute_hash():
            raise ValueError("Case binding hash does not match its identity")
        return self


class CaseFill(_CaseModel):
    """One engine-recorded fill, at the price the engine actually used."""

    side: CaseSide
    price: float = Field(gt=0)
    size: float = Field(gt=0)
    fees: float = Field(ge=0)
    slippage_cost: float = Field(ge=0)
    reason: CaseFillReason
    signal_bar_index: int | None = Field(default=None, ge=0)


class CaseRejection(_CaseModel):
    """An attempted order the engine refused; it must never read as a fill."""

    side: CaseSide | None = None
    reason: str = Field(min_length=1, max_length=64)
    requested_price: float = Field(gt=0)


class CaseBar(_CaseModel):
    """One bounded synthetic bar with its signal, target and engine outcome."""

    timestamp: str = Field(min_length=20, max_length=40)
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    indicators: dict[str, float | None] = Field(default_factory=dict)
    signal: CaseDirection
    target_position: CaseDirection
    position_after: CaseDirection
    fills: tuple[CaseFill, ...] = ()
    rejection: CaseRejection | None = None

    @field_validator("fills", mode="before")
    @classmethod
    def json_fills(cls, value: object) -> object:
        return _tuple_from_json(value)

    @model_validator(mode="after")
    def coherent_outcome(self) -> Self:
        if self.fills and self.rejection is not None:
            raise ValueError("A bar cannot both fill and reject the same order")
        if len(self.indicators) > MAX_CASE_INDICATORS:
            raise ValueError("Case evidence exceeds its indicator bound")
        for name in self.indicators:
            if not name or len(name) > 32:
                raise ValueError("Case indicator names must be short and non-empty")
        return self


class SyntheticCase(_CaseModel):
    """One fixed window of bars with the behaviors it did and did not show."""

    case_id: str = Field(pattern=r"^case_[1-9][0-9]?$")
    label: str = Field(min_length=1, max_length=80)
    window_start_index: int = Field(ge=0)
    bars: tuple[CaseBar, ...] = Field(
        min_length=MIN_CASE_BARS, max_length=MAX_CASE_BARS
    )
    behaviors: tuple[CaseBehavior, ...]
    untriggered: tuple[CaseBehavior, ...]

    @field_validator("bars", "behaviors", "untriggered", mode="before")
    @classmethod
    def json_sequences(cls, value: object) -> object:
        return _tuple_from_json(value)

    @model_validator(mode="after")
    def consistent_behaviors(self) -> Self:
        if len(set(self.behaviors)) != len(self.behaviors):
            raise ValueError("Triggered case behaviors must be distinct")
        if len(set(self.untriggered)) != len(self.untriggered):
            raise ValueError("Untriggered case behaviors must be distinct")
        if set(self.behaviors) | set(self.untriggered) != set(CASE_BEHAVIORS):
            raise ValueError("Every case behavior must be reported exactly once")
        if set(self.behaviors) & set(self.untriggered):
            raise ValueError("A behavior cannot be both triggered and untriggered")
        return self


class CaseUnavailable(_CaseModel):
    """An explicit reason instead of an invented illustration."""

    code: CaseUnavailableCode
    message: str = Field(min_length=1, max_length=600)
    known_rules: tuple[str, ...] = ()

    @field_validator("known_rules", mode="before")
    @classmethod
    def json_rules(cls, value: object) -> object:
        return _tuple_from_json(value)


class CaseAvailability(_CaseModel):
    """The confirmation-page statement about optional cases; never an approval."""

    available: bool
    reason: str | None = None
    message: str = Field(min_length=1, max_length=600)
    case_count: int = Field(default=0, ge=0)


class CaseEvidence(_CaseModel):
    """The complete, bounded, self-describing case evidence for one plan."""

    schema_version: Literal[1] = 1
    algorithm_version: str
    binding: CaseBinding
    cases: tuple[SyntheticCase, ...] = ()
    unavailable: CaseUnavailable | None = None
    disclaimer: str = CASE_DISCLAIMER

    @field_validator("cases", mode="before")
    @classmethod
    def json_cases(cls, value: object) -> object:
        return _tuple_from_json(value)

    @model_validator(mode="after")
    def coherent_availability(self) -> Self:
        if self.cases and self.unavailable is not None:
            raise ValueError("Case evidence is either available or unavailable")
        if not self.cases and self.unavailable is None:
            raise ValueError("Case evidence requires cases or an unavailable reason")
        if len(self.cases) > 2:
            raise ValueError("Case evidence exceeds its window bound")
        if self.disclaimer != CASE_DISCLAIMER:
            raise ValueError("Case evidence requires the fixed disclaimer")
        return self

    @property
    def available(self) -> bool:
        return bool(self.cases)

    def verify_for_manifest(self, manifest_hash: str) -> None:
        """Reject evidence that was produced for another captured execution."""
        if self.binding.manifest_hash != manifest_hash:
            raise ValueError("Case evidence belongs to another execution")
        if self.binding.binding_hash != self.binding.recompute_hash():
            raise ValueError("Case evidence binding changed")
        if (
            self.binding.fixture is not None
            and self.binding.fixture != current_case_fixture()
        ):
            raise ValueError(
                "Case evidence fixture differs from the current synthetic fixture"
            )

    @property
    def stale(self) -> bool:
        """Saved cases remain readable after an algorithm change, never as new."""
        return self.binding.algorithm_version != CASE_ALGORITHM_VERSION

    @property
    def availability(self) -> CaseAvailability:
        if self.unavailable is not None:
            return CaseAvailability(
                available=False,
                reason=self.unavailable.code,
                message=self.unavailable.message,
            )
        return CaseAvailability(
            available=True,
            message=(
                f"可選觀看 {len(self.cases)} 段固定合成案例；"
                "未觀看不影響確認，查看也不會批准計畫。"
            ),
            case_count=len(self.cases),
        )


def comparison_case_availability() -> CaseAvailability:
    """Fixed-comparison plans do not generate per-candidate cases yet."""
    return CaseAvailability(
        available=False,
        reason="comparison_plan",
        message=(
            "此計畫包含多組候選，確認頁第一版不提供合成案例；"
            "仍可閱讀每組候選的設定與程式檢查結果並繼續確認。"
        ),
    )


def unavailable_case_evidence(
    manifest: ExecutionManifest,
    *,
    code: CaseUnavailableCode,
    message: str,
    known_rules: tuple[str, ...] = CASE_KNOWN_RULES,
) -> CaseEvidence:
    """Build explicit unavailable evidence bound to the captured execution."""
    binding = _binding(manifest, None)
    return CaseEvidence(
        algorithm_version=CASE_ALGORITHM_VERSION,
        binding=binding,
        unavailable=CaseUnavailable(
            code=code, message=message, known_rules=known_rules
        ),
    )


def build_case_evidence(
    manifest: ExecutionManifest,
    frame: pd.DataFrame | None,
) -> CaseEvidence:
    """Derive bounded cases from one synthetic frame and the shared engine.

    Never downloads data, trains a model, or starts a formal run. Engine failure
    becomes an explicit unavailable reason so confirmation can continue.
    """
    if frame is None or "signal" not in frame.columns:
        return unavailable_case_evidence(
            manifest,
            code="synthetic_signals_unavailable",
            message=(
                "此策略沒有可用的合成訊號輸出，因此不提供 K 棒案例；"
                "仍可閱讀設定與程式檢查結果並繼續確認。"
            ),
        )
    if len(frame) < MIN_CASE_BARS:
        return unavailable_case_evidence(
            manifest,
            code="insufficient_synthetic_bars",
            message=(
                f"合成測資只有 {len(frame)} 根 K 線，少於案例所需的 "
                f"{MIN_CASE_BARS} 根，因此不提供案例。"
            ),
        )
    config = BacktestConfig.model_validate(manifest.config_for_execution()["backtest"])
    try:
        result = create_backtest_engine(config).run(frame.copy())
    except Exception as exc:  # noqa: BLE001 - presentation must not block approval
        return unavailable_case_evidence(
            manifest,
            code="case_simulation_failed",
            message=(
                "固定合成資料上的成交模擬未完成，因此不提供案例；"
                f"仍可閱讀設定與程式檢查結果並繼續確認。原因：{str(exc)[:200]}"
            ),
        )
    try:
        fixture = _fixture_identity(frame)
        binding = _binding(manifest, fixture)
        series = _bar_series(frame, result, config)
        windows = _select_windows(series)
        cases = tuple(
            _build_case(index, window, series)
            for index, window in enumerate(windows, start=1)
        )
    except Exception as exc:  # noqa: BLE001 - presentation must not block approval
        return unavailable_case_evidence(
            manifest,
            code="case_evidence_failed",
            message=(
                "固定合成資料的成交結果無法整理成案例，因此不提供；"
                f"仍可閱讀設定與程式檢查結果並繼續確認。原因：{str(exc)[:200]}"
            ),
        )
    return CaseEvidence(
        algorithm_version=CASE_ALGORITHM_VERSION,
        binding=binding,
        cases=cases,
    )


def _fixture_identity(frame: pd.DataFrame) -> CaseFixtureIdentity:
    columns = [name for name in ("timestamp", *_OHLCV) if name in frame.columns]
    canonical = frame.loc[:, columns].to_csv(index=False, lineterminator="\n")
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    return CaseFixtureIdentity(
        fixture_id=CASE_FIXTURE_ID,
        rows=len(frame),
        timeframe=_infer_timeframe(timestamps),
        start=_timestamp_text(timestamps.iloc[0]),
        ohlcv_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


def current_case_frame() -> pd.DataFrame:
    """The deterministic synthetic frame used by the checked dry-run fixture."""
    from tradingdev.domain.strategies.contract import (  # noqa: PLC0415 - avoid import cycle
        DRY_RUN_FIXTURE_ROWS,
        _fixture_df,
    )

    return _fixture_df(DRY_RUN_FIXTURE_ROWS)


def current_case_fixture() -> CaseFixtureIdentity:
    """Fixture identity that case evidence must carry to bind to a new plan."""
    return _fixture_identity(current_case_frame())


def _infer_timeframe(timestamps: pd.Series) -> str:
    if len(timestamps) < 2:
        return "1h"
    delta = timestamps.iloc[1] - timestamps.iloc[0]
    minutes = int(delta.total_seconds() // 60)
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def _binding(
    manifest: ExecutionManifest, fixture: CaseFixtureIdentity | None
) -> CaseBinding:
    config = manifest.config_for_execution()
    backtest = config["backtest"]
    strategy = config["strategy"]
    execution = CaseExecutionSettings(
        mode=cast("Literal['signal', 'volume']", str(backtest["mode"])),
        fees=float(backtest["fees"]),
        slippage=float(backtest["slippage"]),
        init_cash=(
            None if backtest["init_cash"] is None else float(backtest["init_cash"])
        ),
        position_size=(
            None
            if backtest["position_size"] is None
            else float(backtest["position_size"])
        ),
        signal_as_position=bool(backtest["signal_as_position"]),
        stop_loss=(
            None if backtest["stop_loss"] is None else float(backtest["stop_loss"])
        ),
        take_profit=(
            None if backtest["take_profit"] is None else float(backtest["take_profit"])
        ),
        execution_policy_version=EXECUTION_POLICY_VERSION,
    )
    revision_id = (
        None if strategy.get("revision_id") is None else str(strategy["revision_id"])
    )
    source_hash = (
        None if strategy.get("source_hash") is None else str(strategy["source_hash"])
    )
    payload = {
        "manifest_hash": manifest.manifest_hash,
        "strategy_id": str(strategy["id"]),
        "revision_id": revision_id,
        "source_hash": source_hash,
        "fixture": None if fixture is None else fixture.model_dump(mode="json"),
        "execution": execution.model_dump(mode="json"),
        "algorithm_version": CASE_ALGORITHM_VERSION,
    }
    return CaseBinding(
        manifest_hash=manifest.manifest_hash,
        strategy_id=str(strategy["id"]),
        revision_id=revision_id,
        source_hash=source_hash,
        fixture=fixture,
        execution=execution,
        algorithm_version=CASE_ALGORITHM_VERSION,
        binding_hash=CaseBinding.digest(payload),
    )


class _Series:
    """Per-bar observations derived once from one engine result."""

    def __init__(
        self,
        bars: list[CaseBar],
        *,
        mode: Literal["signal", "volume"],
    ) -> None:
        self.bars = bars
        self.mode = mode


def _bar_series(
    frame: pd.DataFrame, result: BacktestResult, config: BacktestConfig
) -> _Series:
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    signal = frame["signal"].astype(int).tolist()
    indicators = _indicator_columns(frame)
    position = _position_series(result, len(frame), config)
    fills, rejections = _outcomes(result, frame, config)
    targets = _target_series(signal, config)
    bars = []
    for index in range(len(frame)):
        row = frame.iloc[index]
        bars.append(
            CaseBar(
                timestamp=_timestamp_text(timestamps.iloc[index]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                indicators={name: _optional_float(row[name]) for name in indicators},
                signal=_direction(signal[index]),
                target_position=_direction(targets[index]),
                position_after=_direction(position[index]),
                fills=tuple(fills.get(index, ())),
                rejection=rejections.get(index),
            )
        )
    return _Series(bars, mode=config.mode)


def _indicator_columns(frame: pd.DataFrame) -> list[str]:
    numeric = [
        str(name)
        for name in frame.columns
        if str(name) not in _RESERVED
        and pd.api.types.is_numeric_dtype(frame[name])
        and not pd.api.types.is_bool_dtype(frame[name])
    ]
    return sorted(numeric)[:MAX_CASE_INDICATORS]


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    return number if math.isfinite(number) else None


def _direction(value: int) -> CaseDirection:
    return 1 if value > 0 else -1 if value < 0 else 0


def _timestamp_text(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _target_series(signal: list[int], config: BacktestConfig) -> list[int]:
    if config.mode == "signal" or config.signal_as_position:
        return signal
    targets: list[int] = []
    current = 0
    for value in signal:
        if value != 0:
            current = value
        targets.append(current)
    return targets


def _position_series(
    result: BacktestResult, rows: int, config: BacktestConfig
) -> list[int]:
    if config.mode == "signal":
        positions = [0] * rows
        for state in result.account_history or []:
            if 0 <= state.bar_index < rows:
                value = state.position
                positions[state.bar_index] = 1 if value > 0 else -1 if value < 0 else 0
        return positions
    positions = [0] * rows
    for trade in result.trades or []:
        direction = int(trade["direction"])
        start = int(trade["entry_idx"])
        end = int(trade["exit_idx"])
        # The exit fill happens at this bar's open, so the position at the end of
        # that bar is flat unless a later trade re-enters on the same bar.
        for index in range(start, min(end, rows)):
            positions[index] = direction
    return positions


def _outcomes(
    result: BacktestResult, frame: pd.DataFrame, config: BacktestConfig
) -> tuple[dict[int, list[CaseFill]], dict[int, CaseRejection]]:
    if config.mode == "signal":
        return _signal_outcomes(result, frame)
    return _volume_outcomes(result, frame, config)


def _signal_outcomes(
    result: BacktestResult, frame: pd.DataFrame
) -> tuple[dict[int, list[CaseFill]], dict[int, CaseRejection]]:
    fills: dict[int, list[CaseFill]] = {}
    rejections: dict[int, CaseRejection] = {}
    last = len(frame) - 1
    close = float(frame["close"].iloc[last])
    for record in result.execution_records or []:
        if record.status == "filled":
            assert record.filled_price is not None
            assert record.filled_size is not None
            assert record.fees is not None
            side: CaseSide = "buy" if record.side == "buy" else "sell"
            requested = record.requested_price
            slippage = abs(record.filled_price - requested) * record.filled_size
            reason: CaseFillReason = "signal"
            candidate = record.bar_index - 1
            signal_bar: int | None = candidate
            direction = 1 if record.before.position > 0 else -1
            if (
                record.bar_index == last
                and candidate >= 0
                and int(frame["signal"].iloc[candidate]) == direction
                and math.isclose(requested, close, rel_tol=0, abs_tol=1e-9)
            ):
                # The engine liquidates a remaining position at the final close;
                # no signal requested this exit.
                reason = "terminal_liquidation"
                signal_bar = None
            elif candidate < 0 or not _signal_requested(
                frame, candidate, record.before.position, record.after.position
            ):
                reason = "engine"
                signal_bar = None
            fills.setdefault(record.bar_index, []).append(
                CaseFill(
                    side=side,
                    price=record.filled_price,
                    size=record.filled_size,
                    fees=record.fees,
                    slippage_cost=slippage,
                    reason=reason,
                    signal_bar_index=signal_bar,
                )
            )
        else:
            rejections[record.bar_index] = CaseRejection(
                side=record.side,
                reason=record.status_info or record.status,
                requested_price=record.requested_price,
            )
    return fills, rejections


def _signal_requested(
    frame: pd.DataFrame, signal_bar: int, before: float, after: float
) -> bool:
    if signal_bar >= len(frame):
        return False
    signal = int(frame["signal"].iloc[signal_bar])
    if before > 0 and after < 0:
        return signal < 0
    if before < 0 and after > 0:
        return signal > 0
    if before == 0 and after != 0:
        return signal == (1 if after > 0 else -1)
    if after == 0 and before != 0:
        return signal == 0
    return False


def _volume_outcomes(
    result: BacktestResult, frame: pd.DataFrame, config: BacktestConfig
) -> tuple[dict[int, list[CaseFill]], dict[int, CaseRejection]]:
    fills: dict[int, list[CaseFill]] = {}
    last = len(frame) - 1
    closes = [float(value) for value in frame["close"]]
    last_close = closes[last]
    shifted = frame["signal"].shift(1).fillna(0).astype(int).tolist()
    exit_directions = {
        int(trade["exit_idx"]): int(trade["direction"]) for trade in result.trades or []
    }
    for trade in result.trades or []:
        direction = int(trade["direction"])
        entry = int(trade["entry_idx"])
        exit_index = int(trade["exit_idx"])
        entry_price = float(trade["entry_price"])
        # The shared volume engine re-enters after a stop at that bar's close,
        # not at the next open after a signal. A same-bar reversal enters at
        # the open, so the close price and unchanged direction identify it.
        re_entry = exit_directions.get(entry) == direction and math.isclose(
            entry_price, closes[entry], rel_tol=0.0, abs_tol=1e-9
        )
        signal_entry = not re_entry and shifted[entry] != 0
        fills.setdefault(entry, []).append(
            CaseFill(
                side="buy" if direction > 0 else "sell",
                price=entry_price,
                size=float(trade["size"]),
                fees=float(trade["entry_fees"]),
                slippage_cost=float(trade["entry_slippage"]),
                reason="signal" if signal_entry else "engine",
                signal_bar_index=entry - 1 if signal_entry else None,
            )
        )
        signal_exit = shifted[exit_index] != 0 and shifted[exit_index] != direction
        if config.signal_as_position and shifted[exit_index] == 0:
            signal_exit = True
        terminal = (
            exit_index == last
            and not signal_exit
            and float(trade["exit_price"]) == last_close
        )
        fills.setdefault(exit_index, []).append(
            CaseFill(
                side="sell" if direction > 0 else "buy",
                price=float(trade["exit_price"]),
                size=float(trade["size"]),
                fees=float(trade["exit_fees"]),
                slippage_cost=float(trade["exit_slippage"]),
                reason=(
                    "terminal_liquidation"
                    if terminal
                    else "signal"
                    if signal_exit
                    else "engine"
                ),
                signal_bar_index=exit_index - 1 if signal_exit else None,
            )
        )
    return fills, {}


def _select_windows(series: _Series) -> list[tuple[int, int]]:
    rows = len(series.bars)
    first = next(
        (index for index, bar in enumerate(series.bars) if bar.signal != 0), None
    )
    if first is None:
        return [(0, min(rows, MAX_CASE_BARS))]
    start = max(0, first - 3)
    end = min(rows, start + MAX_CASE_BARS)
    if end - start < MIN_CASE_BARS:
        # A signal near the fixture end leaves fewer bars than the case schema
        # allows. Shift the window back instead of raising during publication;
        # cases are optional and must not reject an otherwise valid plan.
        start = max(0, rows - MIN_CASE_BARS)
        end = rows
    windows = [(start, end)]
    final_start = max(end, rows - FINAL_CASE_BARS)
    if (
        final_start < rows
        and rows - final_start >= MIN_CASE_BARS
        and _window_has_outcome(series, final_start, rows)
    ):
        windows.append((final_start, rows))
    return windows


def _window_has_outcome(series: _Series, start: int, end: int) -> bool:
    return any(
        series.bars[index].fills
        or series.bars[index].rejection is not None
        or series.bars[index].position_after != 0
        for index in range(start, end)
    )


def _build_case(
    case_number: int, window: tuple[int, int], series: _Series
) -> SyntheticCase:
    start, end = window
    bars = tuple(series.bars[start:end])
    behaviors = _behaviors(bars, series.bars[start - 1].position_after if start else 0)
    return SyntheticCase(
        case_id=f"case_{case_number}",
        label=_case_label(bars, start),
        window_start_index=start,
        bars=bars,
        behaviors=tuple(
            behavior for behavior in CASE_BEHAVIORS if behavior in behaviors
        ),
        untriggered=tuple(
            behavior for behavior in CASE_BEHAVIORS if behavior not in behaviors
        ),
    )


def _case_label(bars: tuple[CaseBar, ...], start: int) -> str:
    if all(bar.signal == 0 for bar in bars):
        return f"第 {start + 1} 根起 {len(bars)} 根：沒有交易訊號"
    first = next(index for index, bar in enumerate(bars) if bar.signal != 0)
    return f"第 {start + first + 1} 根首次訊號前後 {len(bars)} 根"


def _behaviors(bars: tuple[CaseBar, ...], initial_position: int) -> set[CaseBehavior]:
    behaviors: set[CaseBehavior] = set()
    previous = initial_position
    for bar in bars:
        after = bar.position_after
        if bar.fills:
            # A terminal liquidation can close a position opened earlier in the
            # same bar, so pre/post bar positions alone miss both events.
            if (
                previous == 0
                and after == 0
                and bar.fills[-1].reason == "terminal_liquidation"
            ):
                if bar.fills[-1].side == "sell":
                    behaviors.add("long_entry")
                elif bar.fills[-1].side == "buy":
                    behaviors.add("short_entry")
                behaviors.add("exit_to_flat")
            if (
                previous <= 0
                and after > 0
                and any(fill.side == "buy" for fill in bar.fills)
            ):
                behaviors.add("long_entry")
            if (
                previous >= 0
                and after < 0
                and any(fill.side == "sell" for fill in bar.fills)
            ):
                behaviors.add("short_entry")
            if previous * after < 0:
                behaviors.add("reversal")
            if previous != 0 and after == 0:
                behaviors.add("exit_to_flat")
            if any(fill.reason == "terminal_liquidation" for fill in bar.fills):
                behaviors.add("terminal_liquidation")
            if any(
                fill.reason == "signal" and fill.signal_bar_index is not None
                for fill in bar.fills
            ):
                behaviors.add("signal_fill_next_bar")
        if bar.rejection is not None:
            behaviors.add("rejected_order")
        previous = after
    if bars[-1].position_after != 0:
        behaviors.add("open_position_at_window_end")
    if not any(bar.fills for bar in bars):
        behaviors.add("no_trade")
    return behaviors
