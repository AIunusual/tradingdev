"""Publish immutable data generations with an atomic successful-query receipt."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

from filelock import FileLock

from tradingdev.domain.data.cache import (
    CacheContentError,
    CacheReceipt,
    DataIdentity,
    bars_fingerprint,
)
from tradingdev.domain.data.loader import DataLoader

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    import pandas as pd


class DataCache:
    """Serialize refreshes and keep already-published generation paths readable."""

    def __init__(
        self, raw_dir: Path, processed_dir: Path, identity: DataIdentity
    ) -> None:
        self.identity = identity
        self.raw_dir = raw_dir / "cache-v2" / identity.key
        self.processed_dir = processed_dir / "cache-v2" / identity.key

    def lock(self, key: str) -> FileLock:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        return FileLock(self.processed_dir / f"{key}.lock", timeout=60)

    def receipt(self, key: str) -> CacheReceipt | None:
        path = self.processed_dir / f"{key}.json"
        if not path.exists():
            return None
        receipt = CacheReceipt.model_validate_json(path.read_bytes())
        if receipt.identity != self.identity:
            raise ValueError("Cache identity does not match the requested data")
        if not self.processed_path(receipt).is_file():
            raise ValueError("Cache receipt references a missing data generation")
        return receipt

    def load_verified(self, receipt: CacheReceipt) -> tuple[pd.DataFrame, Path]:
        """Read a generation and check it against the receipt that published it.

        This is the shared verified-read boundary. A file that is still valid
        Parquet but no longer has the published shape — for example a dropped
        ``timestamp`` column — is a content change, so a loader failure is
        reported as ``CacheContentError`` instead of escaping as a raw
        ``KeyError`` that callers would not recognise as damaged content.
        """
        path = self.processed_path(receipt)
        try:
            frame = DataLoader().load_parquet(path)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise CacheContentError(
                "mismatch",
                f"published cache content for generation {receipt.generation} can no "
                f"longer be read in its published shape ({error!r}); re-fetch this "
                "interval through formal acquisition with the same data "
                "configuration",
            ) from error
        receipt.validate_bars(frame)
        return frame, path

    def load_for_acquisition(
        self, key: str, *, start: datetime, end: datetime
    ) -> tuple[pd.DataFrame, Path] | None:
        """Return a verified reusable generation, or None when a query is required.

        Call under lock. ``CacheContentError`` reports published bars that no
        longer match their receipt, so the caller can say so before querying the
        provider again. This never rewrites, re-signs or deletes a generation.
        """
        receipt = self.receipt(key)
        if receipt is None or not receipt.reusable(start, end):
            return None
        return self.load_verified(receipt)

    def processed_path(self, receipt: CacheReceipt) -> Path:
        return self.processed_dir / f"{receipt.generation}.parquet"

    def raw_path(self, receipt: CacheReceipt) -> Path:
        return self.raw_dir / f"{receipt.generation}.csv"

    def publish(
        self,
        key: str,
        *,
        raw: pd.DataFrame,
        frame: pd.DataFrame,
        query_start: datetime,
        query_end: datetime,
        fetched_at: datetime,
        save_raw: Callable[[pd.DataFrame, Path], None],
    ) -> CacheReceipt:
        """Call under lock; a failed refresh never changes the previous pointer.

        The staged generation is verified against the receipt it will be
        published with before the pointer switches, so a rejected replacement
        leaves the previous receipt and generation readable. Readers can retain
        old immutable paths after dropping the lock. Published generations are
        retained; only this attempt's unpublished files are removed.
        """
        receipt = CacheReceipt(
            identity=self.identity,
            generation=uuid4().hex,
            query_start=query_start,
            query_end=query_end,
            fetched_at=fetched_at,
            bars_sha256=bars_fingerprint(frame),
        )
        previous = self.receipt(key)
        if previous is not None and (
            receipt.fetched_at < previous.fetched_at
            or not receipt.covers(previous.query_start, previous.query_end)
        ):
            raise ValueError(
                "Refresh cannot replace newer or wider cached query evidence"
            )
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        raw_path, processed_path = self.raw_path(receipt), self.processed_path(receipt)
        published = False
        try:
            with (
                TemporaryDirectory(prefix=".pending-", dir=self.raw_dir) as raw_temp,
                TemporaryDirectory(
                    prefix=".pending-", dir=self.processed_dir
                ) as processed_temp,
            ):
                raw_stage = Path(raw_temp) / "raw.csv"
                data_stage = Path(processed_temp) / "data.parquet"
                receipt_stage = Path(processed_temp) / "receipt.json"
                save_raw(raw, raw_stage)
                frame.to_parquet(data_stage, index=False)
                # Verify the bytes that will become this generation before the
                # pointer switches, so a rejected replacement never becomes
                # active and the previous receipt stays readable.
                receipt.validate_bars(DataLoader().load_parquet(data_stage))
                receipt_stage.write_text(receipt.model_dump_json(), encoding="utf-8")
                for path in (raw_stage, data_stage, receipt_stage):
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                raw_stage.replace(raw_path)
                data_stage.replace(processed_path)
                receipt_stage.replace(self.processed_dir / f"{key}.json")
                published = True
            return receipt
        finally:
            if not published:
                raw_path.unlink(missing_ok=True)
                processed_path.unlink(missing_ok=True)
