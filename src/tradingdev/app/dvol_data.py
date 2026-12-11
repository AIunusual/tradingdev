"""Exact-range DVOL query caching using the shared publication and reuse policy."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from tradingdev.adapters.storage.data_cache import DataCache
from tradingdev.domain.data.cache import CacheContentError, CacheReceipt, DataIdentity
from tradingdev.domain.data.loader import DataLoader

if TYPE_CHECKING:
    from collections.abc import Callable

    from tradingdev.domain.data.crawlers.base import BaseCrawler
    from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest


def _now_utc() -> datetime:
    return datetime.now(UTC)


class DVOLData:
    """Keep automatic feature cache evidence separate from user-supplied files."""

    def __init__(
        self,
        config: DataConfig,
        request: MarketDataRequest,
        *,
        now_fn: Callable[[], datetime] = _now_utc,
    ) -> None:
        self.request = request
        self._now_fn = now_fn
        self.cache = DataCache(
            Path(config.raw_dir),
            Path(config.processed_dir),
            DataIdentity(
                kind="dvol",
                source="deribit",
                market_type=None,
                symbol=request.symbol.split("/")[0],
                timeframe=request.timeframe,
            ),
        )
        bounds = json.dumps(
            [
                request.start_date.isoformat(),
                request.end_date.isoformat(),
            ]
        )
        self.key = "query-" + hashlib.sha256(bounds.encode("utf-8")).hexdigest()

    def receipt(self) -> CacheReceipt | None:
        return self.cache.receipt(self.key)

    def reusable_generation(self) -> tuple[pd.DataFrame, Path] | None:
        """Return a verified reusable generation, or None when a query is required.

        Published bars must still match their receipt. A changed file is treated
        as absent evidence and is never re-signed from what is on disk.
        """
        receipt = self.receipt()
        if receipt is None or not receipt.reusable(
            self.request.start_date,
            self.request.end_date,
        ):
            return None
        path = self.cache.processed_path(receipt)
        frame = DataLoader().load_parquet(path)
        try:
            receipt.validate_bars(frame)
        except CacheContentError:
            return None
        return frame, path

    def reusable_path(self) -> Path | None:
        """Select a bounded-sampling input from receipt metadata only.

        Bounded sampling must not materialise a whole generation, so this checks
        only that a fingerprinted receipt covers the request and is settled.
        ``reusable_generation`` verifies the bars themselves for formal loads.
        """
        receipt = self.receipt()
        if receipt is None or not receipt.reusable(
            self.request.start_date,
            self.request.end_date,
        ):
            return None
        return self.cache.processed_path(receipt)

    def load(self, crawler_factory: Callable[[], BaseCrawler]) -> pd.DataFrame:
        request = self.request
        if request.end_date > self._now_fn():
            raise ValueError("DVOL request includes future timestamps")
        with self.cache.lock(self.key):
            found = self.reusable_generation()
            if found is None:
                crawler = crawler_factory()
                raw = crawler.fetch(
                    symbol=self.cache.identity.symbol,
                    timeframe=request.timeframe,
                    start=request.start_date,
                    end=request.end_date,
                ).copy()
                raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
                frame = raw.loc[
                    raw["timestamp"].between(request.start_date, request.end_date)
                ].reset_index(drop=True)
                receipt = self.cache.publish(
                    self.key,
                    raw=raw,
                    frame=frame,
                    query_start=request.start_date,
                    query_end=request.end_date,
                    fetched_at=self._now_fn(),
                    save_raw=crawler.save_raw,
                )
                path = self.cache.processed_path(receipt)
                published = DataLoader().load_parquet(path)
                # Verify the bytes that were just written, so the first read
                # after publication carries the same guarantee as reuse.
                receipt.validate_bars(published)
                return published
            return found[0]
