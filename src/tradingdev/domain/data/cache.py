"""Lossless data identities, published bar fingerprints and query evidence."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final, Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from tradingdev.domain.data.crawlers.registry import describe_sources

if TYPE_CHECKING:
    from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest

# A reuse boundary, not a guarantee about exchange corrections or missing bars.
SETTLEMENT_DELAY = timedelta(days=7)

# Receipts published before content fingerprints cannot prove what they published.
FINGERPRINTED_RECEIPT_VERSION: Final[Literal[3]] = 3
_BARS_DOMAIN = b"tradingdev.market_cache.bars.v1\0"
_CANONICAL_NAN = 0x7FF8000000000000


class CacheContentError(ValueError):
    """Published cache bars are unverifiable or no longer match their receipt.

    ``status`` separates a receipt that never recorded a fingerprint from one
    whose recorded fingerprint disagrees with the bytes on disk.
    """

    def __init__(
        self, status: Literal["mismatch", "unverifiable"], detail: str
    ) -> None:
        super().__init__(detail)
        self.status: Literal["mismatch", "unverifiable"] = status
        self.detail = detail


class BarsFormatError(ValueError):
    """A frame cannot be described by the published cache bar format."""


def _encoded_timestamps(values: pd.Series) -> bytes:
    """Encode bar times as UTC nanoseconds, whatever the caller published."""
    try:
        index = pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns")
    except (ValueError, TypeError) as error:
        # Times outside the nanosecond range, or values that are not times at
        # all, cannot be described by the published format. Report them as a
        # format error so callers take the content-error path instead of
        # surfacing a raw pandas exception.
        raise BarsFormatError(
            f"cached bar timestamps cannot be encoded as UTC nanoseconds: {error}"
        ) from error
    if index.hasnans:
        raise BarsFormatError("cached bar timestamps must be present")
    return b"t" + index.to_numpy(dtype="datetime64[ns]").view("<i8").tobytes()


def _encoded_column(values: pd.Series) -> bytes:
    """Encode one numeric column in a layout a Parquet round trip reproduces."""
    dtype = values.dtype
    if pd.api.types.is_integer_dtype(dtype):
        # int64 has no missing-value representation, so a nullable column that
        # lost a value cannot be described and must not raise a bare ValueError.
        if values.isna().any():
            raise BarsFormatError(
                f"cached bar column {values.name!r} has missing integers"
            )
        # Casting an out-of-range unsigned value to int64 wraps it, which would
        # let two different values share one digest.
        if (
            pd.api.types.is_unsigned_integer_dtype(dtype)
            and int(values.max()) > np.iinfo(np.int64).max
        ):
            raise BarsFormatError(
                f"cached bar column {values.name!r} exceeds the int64 range"
            )
        return b"i" + values.to_numpy(dtype="<i8").tobytes()
    if pd.api.types.is_float_dtype(dtype):
        encoded = values.to_numpy(dtype="<f8", na_value=np.nan).copy()
        encoded.view("<u8")[np.isnan(encoded)] = _CANONICAL_NAN
        return b"f" + encoded.tobytes()
    raise BarsFormatError(
        f"cached bar column {values.name!r} has unsupported dtype {dtype}"
    )


def bars_fingerprint(bars: pd.DataFrame) -> str:
    """Hash ordered bar values, independent of how the file was encoded.

    The digest covers the row count, the column names in order and every value.
    The ``timestamp`` column is hashed as UTC nanoseconds so a frame published
    with string times still matches the datetime column read back from Parquet;
    other columns must be numeric. Rewriting one price, moving a timestamp or
    changing the row count therefore changes the digest, while a round trip of
    the same values does not.
    """
    if "timestamp" not in bars.columns:
        raise BarsFormatError("cached bars require a timestamp column")
    if bars.columns.has_duplicates:
        raise BarsFormatError("cached bars require unique column names")
    digest = hashlib.sha256(_BARS_DOMAIN)
    digest.update(f"rows={len(bars)}\0".encode())
    digest.update(b"columns=")
    digest.update("\0".join(str(column) for column in bars.columns).encode())
    digest.update(b"\0")
    if bars.empty:
        return digest.hexdigest()
    for column in bars.columns:
        values = bars[column]
        digest.update(
            _encoded_timestamps(values)
            if str(column) == "timestamp"
            else _encoded_column(values)
        )
    return digest.hexdigest()


class DataIdentity(BaseModel):
    """The effective provider and exact symbols; never strip punctuation/case."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["ohlcv", "dvol"] = "ohlcv"
    source: str
    market_type: str | None
    symbol: str
    timeframe: str

    @property
    def key(self) -> str:
        encoded = json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @classmethod
    def market(cls, config: DataConfig, request: MarketDataRequest) -> Self:
        details = next(
            (row for row in describe_sources() if row["source"] == config.source), None
        )
        if details is None:
            raise ValueError(f"Unknown data source: {config.source}")
        markets = details["market_types"]
        if markets and config.market_type not in markets:
            raise ValueError(
                f"Unsupported market_type for {config.source}: {config.market_type}"
            )
        return cls(
            source=config.source,
            market_type=config.market_type if markets else None,
            symbol=request.symbol,
            timeframe=request.timeframe,
        )


class CacheReceipt(BaseModel):
    """One successful provider query and the bar content it published."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal[2, 3] = FINGERPRINTED_RECEIPT_VERSION
    identity: DataIdentity
    generation: str
    query_start: datetime
    query_end: datetime
    fetched_at: datetime
    bars_sha256: str | None = None

    @field_validator("generation")
    @classmethod
    def safe_generation(cls, value: str) -> str:
        if len(value) != 32 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("Invalid cache generation")
        return value

    @field_validator("bars_sha256")
    @classmethod
    def safe_fingerprint(cls, value: str | None) -> str | None:
        if value is not None and (
            len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError("Invalid cache content fingerprint")
        return value

    @field_validator("query_start", "query_end", "fetched_at")
    @classmethod
    def aware_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("Cache query times must have a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def fingerprint_declared(self) -> Self:
        """A fingerprint and a fingerprinting receipt version arrive together."""
        if (self.version == FINGERPRINTED_RECEIPT_VERSION) != (
            self.bars_sha256 is not None
        ):
            raise ValueError("Cache receipt version and content fingerprint disagree")
        return self

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.query_start <= self.query_end <= self.fetched_at:
            raise ValueError("Cache query bounds must precede acquisition time")
        return self

    @property
    def verifiable(self) -> bool:
        """Whether published bar content can be checked against this receipt."""
        return self.bars_sha256 is not None

    def recovery_hint(self) -> str:
        """Name the operation that owns this generation when a re-fetch is needed.

        ``ensure_data`` only fetches OHLCV into the workspace defaults, so it is
        never the right advice for a managed DVOL generation or for a cache under
        a configured root.
        """
        if self.identity.kind == "dvol":
            return (
                "re-fetch this interval with a formal load that requires this DVOL "
                "feature and the same data configuration"
            )
        return (
            "re-fetch this interval through formal acquisition with the same data "
            "configuration"
        )

    def validate_bars(self, bars: pd.DataFrame) -> None:
        """Raise ``CacheContentError`` unless these bars match the published digest.

        Callers pass the bars they are about to use. A receipt without a
        fingerprint is reported as unverifiable rather than treated as a match.
        Bars that the published format can no longer describe are a content
        change too: publication only succeeds for describable frames.
        """
        if self.bars_sha256 is None:
            raise CacheContentError(
                "unverifiable",
                f"cache receipt for generation {self.generation} records no content "
                f"fingerprint, so published bars cannot be verified; "
                f"{self.recovery_hint()}",
            )
        try:
            observed = bars_fingerprint(bars)
        except BarsFormatError as error:
            raise CacheContentError(
                "mismatch",
                f"published cache content for generation {self.generation} can no "
                f"longer be described by its published format ({error}); "
                f"{self.recovery_hint()}",
            ) from error
        if observed != self.bars_sha256:
            raise CacheContentError(
                "mismatch",
                f"published cache content for generation {self.generation} no longer "
                f"matches its receipt (expected sha256 {self.bars_sha256}, read "
                f"{observed}); {self.recovery_hint()}",
            )

    def covers(self, start: datetime, end: datetime) -> bool:
        return self.query_start <= start <= end <= self.query_end

    def reusable(self, start: datetime, end: datetime) -> bool:
        """Whether this receipt permits reuse without asking the provider again.

        Unverifiable content is never reusable: the caller cannot tell whether
        the published bars are the ones this query produced.
        """
        return (
            self.verifiable
            and self.covers(start, end)
            and end <= self.fetched_at - SETTLEMENT_DELAY
        )
