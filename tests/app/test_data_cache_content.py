"""Published market bars must still match the receipt that points at them.

A receipt records the provider query, not the bytes that were published for it.
These cases rewrite a published generation in place, keeping its path, columns,
timestamps and receipt, and require every read path to notice.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError
from tests.data_cache import seed_market_cache

from tradingdev.adapters.storage.data_cache import DataCache
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.data_manager import DataManager
from tradingdev.app.data_service import DataService
from tradingdev.app.dvol_data import DVOLData
from tradingdev.domain.backtest.schemas import BacktestConfig
from tradingdev.domain.data.cache import (
    BarsFormatError,
    CacheContentError,
    CacheReceipt,
    bars_fingerprint,
)
from tradingdev.domain.data.crawlers.base import BaseCrawler
from tradingdev.domain.data.loader import DataLoader
from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest

if TYPE_CHECKING:
    from pathlib import Path

    from tradingdev.domain.data.schemas import DataConfig as DataConfigType

SYMBOL = "BTC/USDT"
TIMEFRAME = "1d"
YEAR = 2024


def _annual_bars(year: int, close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                f"{year}-01-01", f"{year}-12-31", freq="D", tz=UTC
            ),
            **dict.fromkeys(("open", "high", "low", "close"), close),
            "volume": 1.0,
        }
    )


def _rewrite_close(path: Path, *, row: int, value: float) -> None:
    """Keep path, columns, timestamps and receipt; change one published price."""
    frame = pd.read_parquet(path)
    assert frame.loc[row, "close"] != value
    frame.loc[row, "close"] = value
    frame.to_parquet(path, index=False)


def _counting_crawler(
    monkeypatch: pytest.MonkeyPatch, *, close: float
) -> list[dict[str, Any]]:
    fetches: list[dict[str, Any]] = []

    def provider(source: str, config: DataConfigType) -> Mock:
        assert source == config.source
        crawler = Mock(spec=BaseCrawler)

        def fetch(**kwargs: Any) -> pd.DataFrame:
            fetches.append(kwargs)
            return _annual_bars(int(pd.Timestamp(kwargs["start"]).year), close)

        crawler.fetch.side_effect = fetch
        crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(
            path, index=False
        )
        return crawler

    monkeypatch.setattr("tradingdev.app.data_service.create_crawler", provider)
    return fetches


def _service(tmp_path: Path) -> DataService:
    return DataService(WorkspacePaths(tmp_path / "workspace"))


def _config() -> dict[str, Any]:
    return {"data": {"source": "binance_vision", "market_type": "futures/um"}}


def _backtest(year: int = YEAR) -> BacktestConfig:
    return BacktestConfig(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        start_date=f"{year}-01-01",
        end_date=f"{year}-12-31",
        init_cash=10000.0,
    )


def _load_cached(service: DataService) -> Any:
    return service.load_cached(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        start_date=f"{YEAR}-01-01",
        end_date=f"{YEAR}-12-31",
        raw_config=_config(),
    )


def test_rewritten_price_is_queried_again_instead_of_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The issue's reproduction: one close price changes, everything else stays."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)

    first = service.load(_config(), _backtest())
    assert len(fetches) == 1
    assert first.frame["close"].eq(100.0).all()

    _rewrite_close(first.processed_path, row=100, value=99.0)

    second = service.load(_config(), _backtest())
    assert len(fetches) == 2, "published bars no longer match their receipt"
    assert second.frame["close"].eq(100.0).all()
    assert second.processed_path != first.processed_path
    assert first.processed_path.is_file(), "the old generation stays readable"


def test_cached_only_read_refuses_rewritten_bars_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)

    published = service.load(_config(), _backtest())
    assert _load_cached(service).frame["close"].eq(100.0).all()

    _rewrite_close(published.processed_path, row=100, value=99.0)
    rewritten = published.processed_path.read_bytes()
    receipt_path = published.processed_path.parent / f"{YEAR}.json"
    receipt_bytes = receipt_path.read_bytes()

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"
    assert "same data configuration" in str(caught.value)
    assert len(fetches) == 1, "a read-only load must never query the provider"
    assert published.processed_path.read_bytes() == rewritten
    assert receipt_path.read_bytes() == receipt_bytes, "a read must not re-sign"


def test_untampered_settled_generation_stays_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A normal published file is still read, including its Parquet round trip."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)

    published = service.load(_config(), _backtest())
    cached = _load_cached(service)
    assert cached.frame["close"].eq(100.0).all()
    assert cached.processed_path == published.processed_path
    service.load(_config(), _backtest())
    assert len(fetches) == 1


def test_receipt_without_a_fingerprint_is_unverifiable_and_requeried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Receipts published before content fingerprints cannot be trusted blindly."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)

    published = service.load(_config(), _backtest())
    receipt_path = published.processed_path.parent / f"{YEAR}.json"
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["version"] = 2
    payload.pop("bars_sha256")
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "unverifiable"
    assert "fingerprint" in str(caught.value)
    assert len(fetches) == 1
    assert not service.data_available(
        SYMBOL,
        TIMEFRAME,
        f"{YEAR}-01-01",
        f"{YEAR}-12-31",
        raw_config=_config(),
    ), "unverifiable evidence is not available for reuse"
    assert service.list_available_data(_config()) == [], (
        "an unverifiable receipt is preserved but not advertised"
    )

    service.load(_config(), _backtest())
    assert len(fetches) == 2
    assert service.data_available(
        SYMBOL,
        TIMEFRAME,
        f"{YEAR}-01-01",
        f"{YEAR}-12-31",
        raw_config=_config(),
    ), "the re-queried generation records a fingerprint"
    assert [
        entry["years_available"] for entry in service.list_available_data(_config())
    ] == [[YEAR]], "the re-queried generation is advertised again"


@pytest.mark.parametrize("tamper", ["timestamp", "dropped-row", "added-row"])
def test_any_bar_change_is_a_mismatch_not_only_price_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    frame = pd.read_parquet(published.processed_path)
    if tamper == "timestamp":
        stamps = pd.to_datetime(frame["timestamp"], utc=True).tolist()
        stamps[100] = stamps[100] + timedelta(hours=1)
        frame["timestamp"] = pd.to_datetime(stamps, utc=True)
    elif tamper == "dropped-row":
        frame = frame.drop(index=100).reset_index(drop=True)
    else:
        extra = frame.iloc[[-1]].copy()
        extra["timestamp"] = pd.to_datetime(
            [stamp + timedelta(days=1) for stamp in extra["timestamp"]], utc=True
        )
        frame = pd.concat([frame, extra], ignore_index=True)
    frame.to_parquet(published.processed_path, index=False)

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"


def test_inspection_reports_rewritten_bars_instead_of_counting_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**_config(), "backtest": _backtest().model_dump(mode="json")}),
        encoding="utf-8",
    )
    before = service.inspect_dataset(config_path)["market"]
    assert before["rows"] == len(_annual_bars(YEAR, 100.0)) and before["errors"] == []

    _rewrite_close(published.processed_path, row=100, value=99.0)

    after = service.inspect_dataset(config_path)["market"]
    assert after["rows"] is None, "unverified observations must not be counted"
    assert any("no longer matches" in error for error in after["errors"])


def test_automatic_dvol_generation_is_verified_before_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared receipt format covers automatic feature caches too."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    # A settled interval, so the second load really reuses the generation.
    now = pd.Timestamp("2024-01-10", tz=UTC).to_pydatetime()
    managed = DVOLData(
        DataConfig(
            raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed")
        ),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date="2024-01-01",
            end_date="2024-01-02",
        ),
        now_fn=lambda: now,
    )
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **kwargs: pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", "2024-01-02", freq="D", tz=UTC),
            "dvol_close": [10.0, 20.0],
        }
    )
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)

    assert managed.load(lambda: crawler)["dvol_close"].tolist() == [10.0, 20.0]
    assert managed.load(lambda: crawler)["dvol_close"].tolist() == [10.0, 20.0]
    assert crawler.fetch.call_count == 1, "a settled generation is reused"
    receipt = managed.receipt()
    assert receipt is not None
    path = managed.cache.processed_path(receipt)
    frame = pd.read_parquet(path)
    frame.loc[1, "dvol_close"] = 99.0
    frame.to_parquet(path, index=False)

    assert managed.load(lambda: crawler)["dvol_close"].tolist() == [10.0, 20.0]
    assert crawler.fetch.call_count == 2


def test_fingerprint_refuses_bars_it_cannot_describe() -> None:
    """Hashing must not silently accept a frame the cache cannot represent."""
    stamped = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=2, freq="h", tz=UTC),
            "close": [1.0, 2.0],
        }
    )
    with pytest.raises(BarsFormatError, match="timestamp column"):
        bars_fingerprint(stamped.drop(columns=["timestamp"]))
    with pytest.raises(BarsFormatError, match="must be present"):
        missing = stamped.copy()
        missing["timestamp"] = pd.Series([pd.NaT, pd.NaT], dtype="datetime64[ns, UTC]")
        bars_fingerprint(missing)
    with pytest.raises(BarsFormatError, match="unsupported dtype"):
        bars_fingerprint(stamped.assign(close=["not", "numeric"]))
    duplicated = pd.concat([stamped, stamped["close"]], axis=1)
    with pytest.raises(BarsFormatError, match="unique column names"):
        bars_fingerprint(duplicated)
    beyond_nanoseconds = stamped.assign(
        timestamp=pd.Series(np.array(["2500-01-01"] * 2, dtype="datetime64[us]"))
    )
    with pytest.raises(BarsFormatError, match="UTC nanoseconds"):
        bars_fingerprint(beyond_nanoseconds)
    wrapped = stamped.assign(volume=pd.Series([2**64 - 1, 1], dtype="uint64"))
    with pytest.raises(BarsFormatError, match="int64 range"):
        bars_fingerprint(wrapped)


def test_integer_volume_generation_is_readable_without_a_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integer volumes are part of the cacheable format, not an unsupported type."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    workspace = WorkspacePaths(tmp_path / "workspace")
    frame = _annual_bars(YEAR, 100.0)
    frame["volume"] = [10, 20, 30] * (len(frame) // 3) + [10] * (len(frame) % 3)
    published = seed_market_cache(workspace.processed_data, frame, timeframe=TIMEFRAME)
    assert pd.read_parquet(published)["volume"].dtype == "int64"

    loaded = DataService(workspace).load_cached(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        start_date=f"{YEAR}-01-01",
        end_date=f"{YEAR}-12-31",
    )
    assert loaded.frame["volume"].tolist() == frame["volume"].tolist()


@pytest.mark.parametrize(
    "payload",
    [
        {"bars_sha256": "not-a-digest"},
        {"bars_sha256": "a" * 63},
        {"bars_sha256": None},
        {"version": 2},
        {"version": 2, "bars_sha256": "a" * 64},
    ],
    ids=["non-hex", "short", "missing", "v3-without", "v2-with"],
)
def test_receipt_rejects_a_fingerprint_that_disagrees_with_its_version(
    payload: dict[str, Any],
) -> None:
    """A receipt may not claim a version whose fingerprint rules it breaks."""
    base = {
        "version": 3,
        "identity": {
            "source": "binance_api",
            "market_type": "spot",
            "symbol": SYMBOL,
            "timeframe": TIMEFRAME,
        },
        "generation": "0" * 32,
        "query_start": "2024-01-01T00:00:00Z",
        "query_end": "2024-01-02T00:00:00Z",
        "fetched_at": "2024-01-09T00:00:00Z",
        "bars_sha256": "a" * 64,
    }
    CacheReceipt.model_validate(base)
    with pytest.raises(ValidationError):
        CacheReceipt.model_validate({**base, **payload})


def test_inspection_reports_a_receipt_without_a_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy receipt is an unverifiable observation, not a readable row count."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())
    receipt_path = published.processed_path.parent / f"{YEAR}.json"
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["version"] = 2
    payload.pop("bars_sha256")
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**_config(), "backtest": _backtest().model_dump(mode="json")}),
        encoding="utf-8",
    )

    market = service.inspect_dataset(config_path)["market"]
    assert market["rows"] is None
    assert any("fingerprint" in error for error in market["errors"])


def test_feature_inspection_does_not_report_unverified_dvol_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed managed DVOL file is not presented as read observations."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"
    config: dict[str, Any] = {
        "data": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(processed_dir),
            "requirements": {
                "market": {"symbol": SYMBOL, "timeframe": TIMEFRAME},
                "features": [{"type": "dvol", "source": "deribit", "column": "dvol"}],
            },
        }
    }
    backtest = BacktestConfig(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        start_date="2024-01-01",
        end_date="2024-01-02",
        init_cash=10000.0,
    )
    now = pd.Timestamp("2024-01-10", tz=UTC).to_pydatetime()
    managed = DVOLData(
        DataConfig(raw_dir=str(raw_dir), processed_dir=str(processed_dir)),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date="2024-01-01",
            end_date="2024-01-02",
        ),
        now_fn=lambda: now,
    )
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **kwargs: pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", "2024-01-02", freq="D", tz=UTC),
            "dvol_close": [10.0, 20.0],
        }
    )
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    managed.load(lambda: crawler)
    receipt = managed.receipt()
    assert receipt is not None
    path = managed.cache.processed_path(receipt)
    frame = pd.read_parquet(path)
    frame.loc[1, "dvol_close"] = 99.0
    frame.to_parquet(path, index=False)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**config, "backtest": backtest.model_dump(mode="json")}),
        encoding="utf-8",
    )
    feature = DataService(WorkspacePaths(tmp_path / "workspace")).inspect_dataset(
        config_path
    )["features"][0]
    assert feature["query_reusable"] is False
    assert feature["rows"] is None
    assert any("no longer matches" in error for error in feature["errors"])
    assert any("DVOL feature" in error for error in feature["errors"]), (
        "the DVOL message must name the operation that owns the generation"
    )


def test_inspection_reports_unreadable_generations_without_counting_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable file is an error, not an empty observation set."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())
    published.processed_path.write_bytes(b"not a parquet file")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**_config(), "backtest": _backtest().model_dump(mode="json")}),
        encoding="utf-8",
    )

    market = service.inspect_dataset(config_path)["market"]
    assert market["rows"] is None
    assert any(str(published.processed_path) in error for error in market["errors"])


def test_feature_inspection_reports_an_unreadable_dvol_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable managed DVOL file is an error, not a zero-row observation."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"
    now = pd.Timestamp("2024-01-10", tz=UTC).to_pydatetime()
    managed = DVOLData(
        DataConfig(raw_dir=str(raw_dir), processed_dir=str(processed_dir)),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date="2024-01-01",
            end_date="2024-01-02",
        ),
        now_fn=lambda: now,
    )
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **kwargs: pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", "2024-01-02", freq="D", tz=UTC),
            "dvol_close": [10.0, 20.0],
        }
    )
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    managed.load(lambda: crawler)
    receipt = managed.receipt()
    assert receipt is not None
    published = managed.cache.processed_path(receipt)
    published.write_bytes(b"not a parquet file")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "raw_dir": str(raw_dir),
                    "processed_dir": str(processed_dir),
                    "requirements": {
                        "market": {"symbol": SYMBOL, "timeframe": TIMEFRAME},
                        "features": [
                            {"type": "dvol", "source": "deribit", "column": "dvol"}
                        ],
                    },
                },
                "backtest": BacktestConfig(
                    symbol=SYMBOL,
                    timeframe=TIMEFRAME,
                    start_date="2024-01-01",
                    end_date="2024-01-02",
                    init_cash=10000.0,
                ).model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )
    feature = DataService(WorkspacePaths(tmp_path / "workspace")).inspect_dataset(
        config_path
    )["features"][0]
    assert feature["exists"] is True
    assert feature["rows"] is None
    assert feature["missing_values"] is None
    assert any(str(published) in error for error in feature["errors"])


def test_undescribable_bars_are_reported_as_content_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A readable Parquet with a changed schema is content, not an internal error."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    frame = pd.read_parquet(published.processed_path)
    frame["close"] = frame["close"].astype(str)
    frame.to_parquet(published.processed_path, index=False)

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"
    assert "same data configuration" in str(caught.value)
    assert len(fetches) == 1

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**_config(), "backtest": _backtest().model_dump(mode="json")}),
        encoding="utf-8",
    )
    market = service.inspect_dataset(config_path)["market"]
    assert market["rows"] is None
    assert any("no longer be described" in error for error in market["errors"])

    loaded = service.load(_config(), _backtest())
    assert len(fetches) == 2, "formal acquisition re-queries instead of aborting"
    assert loaded.frame["close"].eq(100.0).all()


def test_missing_integers_are_a_content_error_not_a_bare_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nullable integer column that lost a value is a format change, not a crash."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    frame = pd.read_parquet(published.processed_path)
    frame["volume"] = pd.array(frame["volume"].tolist(), dtype="Int64")
    frame.loc[100, "volume"] = pd.NA
    frame.to_parquet(published.processed_path, index=False)
    assert str(pd.read_parquet(published.processed_path)["volume"].dtype) == "Int64"

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"
    assert "missing integers" in str(caught.value)
    assert len(fetches) == 1

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**_config(), "backtest": _backtest().model_dump(mode="json")}),
        encoding="utf-8",
    )
    market = service.inspect_dataset(config_path)["market"]
    assert market["rows"] is None
    assert any("missing integers" in error for error in market["errors"])

    loaded = service.load(_config(), _backtest())
    assert len(fetches) == 2, "formal acquisition re-queries instead of aborting"
    assert loaded.frame["close"].eq(100.0).all()


def test_sampling_selection_does_not_materialise_a_dvol_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bounded sample must not load a whole generation to pick its input."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    now = pd.Timestamp("2024-01-10", tz=UTC).to_pydatetime()
    managed = DVOLData(
        DataConfig(
            raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed")
        ),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date="2024-01-01",
            end_date="2024-01-02",
        ),
        now_fn=lambda: now,
    )
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **kwargs: pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", "2024-01-02", freq="D", tz=UTC),
            "dvol_close": [10.0, 20.0],
        }
    )
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    managed.load(lambda: crawler)

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("sampling selection must not read published bars")

    monkeypatch.setattr(DataLoader, "load_parquet", forbidden)
    receipt = managed.receipt()
    assert receipt is not None
    assert managed.reusable_path() == managed.cache.processed_path(receipt)


def test_first_read_after_publication_is_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change landing between publication and that read must not be returned."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    _counting_crawler(monkeypatch, close=100.0)
    publish = DataCache.publish

    def publish_then_change(self: DataCache, key: str, **kwargs: Any) -> CacheReceipt:
        receipt = publish(self, key, **kwargs)
        path = self.processed_path(receipt)
        frame = pd.read_parquet(path)
        frame.loc[0, "close"] = 99.0
        frame.to_parquet(path, index=False)
        return receipt

    monkeypatch.setattr(DataCache, "publish", publish_then_change)
    with pytest.raises(CacheContentError, match="no longer matches"):
        service.load(_config(), _backtest())


def test_first_read_of_a_published_dvol_generation_is_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    now = pd.Timestamp("2024-01-10", tz=UTC).to_pydatetime()
    managed = DVOLData(
        DataConfig(
            raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed")
        ),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date="2024-01-01",
            end_date="2024-01-02",
        ),
        now_fn=lambda: now,
    )
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **kwargs: pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", "2024-01-02", freq="D", tz=UTC),
            "dvol_close": [10.0, 20.0],
        }
    )
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    publish = DataCache.publish

    def publish_then_change(self: DataCache, key: str, **kwargs: Any) -> CacheReceipt:
        receipt = publish(self, key, **kwargs)
        path = self.processed_path(receipt)
        frame = pd.read_parquet(path)
        frame.loc[1, "dvol_close"] = 99.0
        frame.to_parquet(path, index=False)
        return receipt

    monkeypatch.setattr(DataCache, "publish", publish_then_change)
    with pytest.raises(CacheContentError, match="no longer matches"):
        managed.load(lambda: crawler)


def test_a_rejected_replacement_never_becomes_the_active_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verification happens before the switch, so the previous receipt survives."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **_kwargs: _annual_bars(YEAR, 100.0)
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    manager = DataManager(
        DataConfig(
            source="binance_vision",
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
        ),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date=f"{YEAR}-01-01",
            end_date=f"{YEAR}-01-02",
        ),
        crawler=crawler,
        # Three days after the interval ends, so every load queries again.
        now_fn=lambda: datetime(YEAR, 1, 5, tzinfo=UTC),
    )
    _, published = manager.load()
    pointer = published.parent / f"{YEAR}.json"
    before = pointer.read_bytes()

    original = DataLoader.load_parquet

    def tamper_staged(self: DataLoader, path: Path) -> pd.DataFrame:
        frame = original(self, path)
        if ".pending-" in str(path):
            frame.loc[0, "close"] = 99.0
        return frame

    monkeypatch.setattr(DataLoader, "load_parquet", tamper_staged)

    with pytest.raises(CacheContentError, match="no longer matches"):
        manager.load()
    assert pointer.read_bytes() == before, "the rejected generation must not activate"
    assert published.is_file(), "the previous generation stays readable"
    assert not list(published.parent.glob(".pending-*")), (
        "the rejected attempt leaves no staged files"
    )


def test_out_of_range_timestamps_are_a_content_error_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Times outside the nanosecond range must reach the content-error path."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    frame = pd.read_parquet(published.processed_path)
    frame["timestamp"] = pd.Series(
        np.array(["2500-01-01"] * len(frame), dtype="datetime64[us]")
    )
    frame.to_parquet(published.processed_path, index=False)

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"
    assert "UTC nanoseconds" in str(caught.value)
    assert len(fetches) == 1

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({**_config(), "backtest": _backtest().model_dump(mode="json")}),
        encoding="utf-8",
    )
    market = service.inspect_dataset(config_path)["market"]
    assert market["rows"] is None
    assert any("UTC nanoseconds" in error for error in market["errors"])

    loaded = service.load(_config(), _backtest())
    assert len(fetches) == 2, "formal acquisition re-queries instead of aborting"
    assert loaded.frame["close"].eq(100.0).all()


def test_unsigned_values_above_int64_are_a_content_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrapped unsigned value must not be described by a colliding digest."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    frame = pd.read_parquet(published.processed_path)
    frame["volume"] = pd.Series(np.array([2**64 - 1] * len(frame), dtype="uint64"))
    frame.to_parquet(published.processed_path, index=False)
    assert str(pd.read_parquet(published.processed_path)["volume"].dtype) == "uint64"

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"
    assert "int64 range" in str(caught.value)
    assert len(fetches) == 1


def test_a_dropped_timestamp_column_is_a_content_error_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A still-valid Parquet without its timestamp must reach the content path."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    service = _service(tmp_path)
    fetches = _counting_crawler(monkeypatch, close=100.0)
    published = service.load(_config(), _backtest())

    frame = pd.read_parquet(published.processed_path)
    frame.drop(columns=["timestamp"]).to_parquet(published.processed_path, index=False)

    with pytest.raises(CacheContentError) as caught:
        _load_cached(service)
    assert caught.value.status == "mismatch"
    assert "published shape" in str(caught.value)
    assert len(fetches) == 1

    loaded = service.load(_config(), _backtest())
    assert len(fetches) == 2, "formal acquisition re-queries instead of aborting"
    assert loaded.frame["close"].eq(100.0).all()


def test_a_dropped_dvol_timestamp_column_is_a_content_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The managed DVOL read path reports the same way."""
    monkeypatch.delenv("TRADINGDEV_DATA_ROOT", raising=False)
    now = pd.Timestamp("2024-01-10", tz=UTC).to_pydatetime()
    managed = DVOLData(
        DataConfig(
            raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed")
        ),
        MarketDataRequest(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            start_date="2024-01-01",
            end_date="2024-01-02",
        ),
        now_fn=lambda: now,
    )
    crawler = Mock(spec=BaseCrawler)
    crawler.fetch.side_effect = lambda **kwargs: pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", "2024-01-02", freq="D", tz=UTC),
            "dvol_close": [10.0, 20.0],
        }
    )
    crawler.save_raw.side_effect = lambda frame, path: frame.to_csv(path, index=False)
    managed.load(lambda: crawler)
    receipt = managed.receipt()
    assert receipt is not None
    path = managed.cache.processed_path(receipt)
    pd.read_parquet(path).drop(columns=["timestamp"]).to_parquet(path, index=False)

    with pytest.raises(CacheContentError) as caught:
        managed.cache.load_verified(receipt)
    assert caught.value.status == "mismatch"
    assert "published shape" in str(caught.value)

    # The formal load treats it as absent evidence and queries again.
    assert managed.load(lambda: crawler)["dvol_close"].tolist() == [10.0, 20.0]
    assert crawler.fetch.call_count == 2
