"""Order status lookup tool.

Everything the data-dictionary calls out is enforced here in code, not left to
prompting, because these are hard privacy/correctness constraints:
  - Never return customer.name / email / shipping_address / internal.*
  - status is authoritative; suppress stale shipping fields for
    cancelled/returned orders
  - shipped + null estimated_delivery -> say "unavailable", never invent one
  - exception status -> flag for human handoff
  - unknown / malformed IDs handled safely, no guessing
  - harmless input normalization (case, whitespace, punctuation)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_ORDER_ID_RE = re.compile(r"^ORD-\d+$")

# Fields the model is ever allowed to see. Anything not in this allowlist
# (customer.*, internal.*) is dropped even if a future schema change adds a
# new field - allowlisting is safer than blocklisting for PII.
_SAFE_FIELDS = [
    "order_id",
    "membership_tier",
    "items",
    "placed_at",
    "status",
    "status_updated_at",
    "shipped_at",
    "delivered_at",
    "carrier",
    "tracking_number",
    "estimated_delivery",
    "customer_safe_message",
]
_SAFE_ITEM_FIELDS = ["name", "quantity", "final_sale"]

# Fields that stop meaning "still coming" once the order is terminal.
_STALE_WHEN_TERMINAL = {"carrier", "tracking_number", "estimated_delivery"}
_TERMINAL_STATUSES = {"cancelled", "returned"}


@dataclass
class OrderLookupResult:
    ok: bool
    order_id_input: str
    normalized_id: str | None
    error: str | None = None
    data: dict | None = None
    needs_handoff: bool = False
    handoff_reason: str | None = None


def normalize_order_id(raw: str) -> str:
    """Harmless normalization only: strip whitespace, uppercase, strip trailing
    punctuation a user might paste in ('ORD-1007.', 'ord 1007'). Does NOT try to
    fuzzy-match or guess a different ID."""
    cleaned = raw.strip().upper()
    cleaned = re.sub(r"[.,!?;:]+$", "", cleaned)
    cleaned = cleaned.replace(" ", "-")
    cleaned = re.sub(r"-+", "-", cleaned)
    # A missing separator ("ORD1007") is the same harmless formatting gap as a
    # space ("ORD 1007"), which already gets normalized above - insert the
    # hyphen so both forms resolve the same way instead of one being treated
    # as malformed.
    cleaned = re.sub(r"^ORD(\d)", r"ORD-\1", cleaned)
    return cleaned


class OrderLookupTool:
    def __init__(self, orders_path: str):
        raw = json.loads(Path(orders_path).read_text(encoding="utf-8"))
        self.snapshot_at = raw["snapshot_at"]
        self._by_id = {o["order_id"]: o for o in raw["orders"]}

    def lookup(self, order_id_raw: str | None) -> OrderLookupResult:
        if not order_id_raw or not order_id_raw.strip():
            return OrderLookupResult(
                ok=False,
                order_id_input=order_id_raw or "",
                normalized_id=None,
                error="missing_order_id",
            )

        normalized = normalize_order_id(order_id_raw)

        if not _ORDER_ID_RE.match(normalized):
            return OrderLookupResult(
                ok=False,
                order_id_input=order_id_raw,
                normalized_id=normalized,
                error="malformed_order_id",
            )

        order = self._by_id.get(normalized)
        if order is None:
            return OrderLookupResult(
                ok=False,
                order_id_input=order_id_raw,
                normalized_id=normalized,
                error="not_found",
            )

        safe_data = self._project_safe_fields(order)

        needs_handoff = order["status"] == "exception"
        handoff_reason = "order_exception" if needs_handoff else None

        return OrderLookupResult(
            ok=True,
            order_id_input=order_id_raw,
            normalized_id=normalized,
            data=safe_data,
            needs_handoff=needs_handoff,
            handoff_reason=handoff_reason,
        )

    def cancellation_window_check(self, order_id_raw: str) -> dict:
        """Uses snapshot_at (not wall-clock time) as 'now', per the data
        dictionary's instruction for deterministic evaluation of the
        30-minute cancellation window."""
        from datetime import datetime

        result = self.lookup(order_id_raw)
        if not result.ok:
            return {"eligible": False, "reason": result.error}

        order = self._by_id[result.normalized_id]
        if order["status"] != "pending":
            return {"eligible": False, "reason": "not_pending", "status": order["status"]}

        placed = datetime.fromisoformat(order["placed_at"].replace("Z", "+00:00"))
        now = datetime.fromisoformat(self.snapshot_at.replace("Z", "+00:00"))
        minutes_elapsed = (now - placed).total_seconds() / 60
        eligible = minutes_elapsed <= 30
        return {
            "eligible": eligible,
            "reason": "within_window" if eligible else "window_expired",
            "minutes_elapsed": round(minutes_elapsed, 1),
        }

    def _project_safe_fields(self, order: dict) -> dict:
        status = order["status"]
        out = {}
        for f in _SAFE_FIELDS:
            if f not in order:
                continue
            if f in _STALE_WHEN_TERMINAL and status in _TERMINAL_STATUSES:
                # Drop stale shipping fields entirely once terminal - do not
                # let the model see (and potentially repeat) an old ETA.
                continue
            if f == "items":
                out["items"] = [
                    {k: item.get(k) for k in _SAFE_ITEM_FIELDS} for item in order["items"]
                ]
            else:
                out[f] = order[f]
        return out
