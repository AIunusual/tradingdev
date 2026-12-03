"""One storable form of the rolling provenance a strategy declares.

The performance metadata and the saved trade cases must describe the same
record: the cases bind a digest of the trace, so the trace they name has to be
the trace that was actually saved. Datetimes are written as ISO-8601, which is
storable and still parses as a window bound.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import TYPE_CHECKING, Any

from tradingdev.shared.utils.json_values import normalize_json_object

if TYPE_CHECKING:
    from pydantic import JsonValue


def storable_trace(trace: Any) -> tuple[dict[str, JsonValue] | None, str | None]:
    """Return the trace as it will be saved, and the digest of that saved form.

    A trace that is not a mapping, or that still cannot be stored after date
    normalization, returns ``(None, None)``: callers must not claim provenance
    they cannot show.
    """
    if trace is None:
        return None, None
    prepared = _iso_ready(trace)
    if not isinstance(prepared, dict):
        return None, None
    try:
        normalized = normalize_json_object(prepared)
    except TypeError, ValueError:
        return None, None
    payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
    return normalized, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _iso_ready(value: Any) -> Any:
    """Copy the trace with dates as ISO-8601 strings, leaving everything else."""
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _iso_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_iso_ready(item) for item in value]
    return value
