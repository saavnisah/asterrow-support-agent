import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.tools.orders import OrderLookupTool, normalize_order_id

ORDERS_PATH = str(Path(__file__).resolve().parent.parent / "data" / "orders.json")


@pytest.fixture
def tool():
    return OrderLookupTool(ORDERS_PATH)


def test_normalize_order_id_variants():
    assert normalize_order_id("ord-1007") == "ORD-1007"
    assert normalize_order_id("  ORD-1007  ") == "ORD-1007"
    assert normalize_order_id("ord 1007.") == "ORD-1007"
    assert normalize_order_id("ORD--1007") == "ORD-1007"


def test_normalize_order_id_missing_hyphen_regression():
    # Bug diary #1: "ORD1007" (no separator) was being rejected as malformed
    # even though "ORD 1007" (space instead of hyphen) already normalized
    # correctly - same harmless gap, inconsistent handling. Fixed by inserting
    # the hyphen when it's missing between the ORD prefix and the digits.
    assert normalize_order_id("ORD1007") == "ORD-1007"
    assert normalize_order_id("ord1007") == "ORD-1007"


def test_missing_hyphen_id_resolves_to_real_order(tool):
    result = tool.lookup("ORD1007")
    assert result.ok
    assert result.normalized_id == "ORD-1007"


def test_missing_order_id(tool):
    result = tool.lookup(None)
    assert not result.ok
    assert result.error == "missing_order_id"

    result = tool.lookup("   ")
    assert not result.ok
    assert result.error == "missing_order_id"


def test_malformed_order_id_not_guessed(tool):
    result = tool.lookup("banana")
    assert not result.ok
    assert result.error == "malformed_order_id"


def test_unknown_order_id(tool):
    result = tool.lookup("ORD-9999")
    assert not result.ok
    assert result.error == "not_found"


def test_no_pii_ever_returned(tool):
    for order_id in ["ORD-1001", "ORD-1007", "ORD-1004", "ORD-1010"]:
        result = tool.lookup(order_id)
        assert result.ok
        assert "customer" not in result.data
        assert "internal" not in result.data
        blob = str(result.data)
        assert "@" not in blob  # no email leaked
        assert "risk" not in blob.lower()


def test_cancelled_order_drops_stale_shipping_fields(tool):
    result = tool.lookup("ORD-1004")
    assert result.data["status"] == "cancelled"
    assert "carrier" not in result.data
    assert "tracking_number" not in result.data
    assert "estimated_delivery" not in result.data


def test_returned_order_drops_stale_shipping_fields(tool):
    result = tool.lookup("ORD-1008")
    assert result.data["status"] == "returned"
    assert "estimated_delivery" not in result.data


def test_shipped_without_eta_stays_null_not_invented(tool):
    result = tool.lookup("ORD-1011")
    assert result.data["status"] == "shipped"
    assert result.data["estimated_delivery"] is None


def test_exception_status_flags_handoff(tool):
    result = tool.lookup("ORD-1010")
    assert result.ok
    assert result.needs_handoff is True
    assert result.handoff_reason == "order_exception"


def test_cancellation_window_eligible_for_recent_pending_order(tool):
    check = tool.cancellation_window_check("ORD-1001")
    assert check["eligible"] is True
    assert check["reason"] == "within_window"


def test_cancellation_window_ineligible_when_not_pending(tool):
    check = tool.cancellation_window_check("ORD-1003")
    assert check["eligible"] is False
    assert check["reason"] == "not_pending"
