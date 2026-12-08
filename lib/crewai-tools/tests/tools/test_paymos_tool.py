"""End-to-end wire execution tests against a real local http.server verifying Paymos HMAC-SHA256 signing."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

import pytest
from crewai.tools import BaseTool

from crewai_tools.tools.paymos_tool import (
    DEFAULT_USER_AGENT,
    PaymosBalanceTool,
    PaymosConfigurationError,
    PaymosInvoiceProduct,
    PaymosPaymentTool,
    authorization_header,
)

PAYMENT_KEY = "pk_test_key"
PAYMENT_SECRET = "sk_test_secret"
PAYOUT_KEY = "rk_test_key"
PAYOUT_SECRET = "sk_test_payout_secret"
FIXED_TIMESTAMP = 1700000000


@dataclass
class RecordedRequest:
    method: str
    raw_target: str
    path: str
    query: str
    headers: dict[str, str]
    body_bytes: bytes


class MockPaymosServer:
    """Real local ThreadingHTTPServer that verifies canonical Paymos HMAC-SHA256 signatures on every call."""

    def __init__(self, expected_secrets: dict[str, str]) -> None:
        self.expected_secrets = expected_secrets
        self.recorded: list[RecordedRequest] = []
        self.responses: list[tuple[int, Any]] = []

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                body_bytes = self.rfile.read(content_length) if content_length > 0 else b""
                split = urlsplit(self.path)
                query = f"?{split.query}" if split.query else ""
                headers = {k.lower(): v for k, v in self.headers.items()}

                outer.recorded.append(
                    RecordedRequest(
                        method=self.command,
                        raw_target=self.path,
                        path=split.path,
                        query=query,
                        headers=headers,
                        body_bytes=body_bytes,
                    )
                )

                # Server-side verification of Paymos canonical HMAC-SHA256 wire headers
                auth = headers.get("authorization", "")
                ts = headers.get("x-request-timestamp", "")
                assert auth.startswith("HMAC-SHA256 "), f"Unexpected Authorization header: {auth!r}"
                cred_part = auth.removeprefix("HMAC-SHA256 ")
                api_key, _, _sig = cred_part.partition(":")
                assert api_key in outer.expected_secrets, f"Unknown api_key on wire: {api_key!r}"
                assert ts.isdigit(), f"Invalid X-Request-Timestamp: {ts!r}"

                expected_auth = authorization_header(
                    api_key,
                    outer.expected_secrets[api_key],
                    ts,
                    self.command,
                    split.path,
                    query,
                    body_bytes,
                )
                assert auth == expected_auth, f"Wire signature mismatch: got {auth!r}, expected {expected_auth!r}"
                assert headers.get("accept") == "application/json"
                assert headers.get("user-agent") == DEFAULT_USER_AGENT
                if body_bytes:
                    assert headers.get("content-type") == "application/json"

                status, payload = outer.responses.pop(0) if outer.responses else (200, {})
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:  # noqa: N802
                self._handle()

            def do_POST(self) -> None:  # noqa: N802
                self._handle()

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"

    def enqueue(self, status: int, payload: Any) -> None:
        self.responses.append((status, payload))

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture()
def mock_server() -> Any:
    server = MockPaymosServer({PAYMENT_KEY: PAYMENT_SECRET, PAYOUT_KEY: PAYOUT_SECRET})
    try:
        yield server
    finally:
        server.close()


def test_crewai_basetool_metadata_and_env_vars(mock_server: MockPaymosServer) -> None:
    payment_tool = PaymosPaymentTool(
        api_key=PAYMENT_KEY,
        api_secret=PAYMENT_SECRET,
        base_url=mock_server.base_url,
        allow_insecure_http=True,
        clock=lambda: FIXED_TIMESTAMP,
    )
    balance_tool = PaymosBalanceTool(
        api_key=PAYOUT_KEY,
        api_secret=PAYOUT_SECRET,
        base_url=mock_server.base_url,
        allow_insecure_http=True,
        clock=lambda: FIXED_TIMESTAMP,
    )

    assert isinstance(payment_tool, BaseTool)
    assert isinstance(balance_tool, BaseTool)

    payment_env_names = {ev.name: ev.required for ev in payment_tool.env_vars}
    assert payment_env_names == {
        "PAYMOS_PAYMENT_API_KEY": True,
        "PAYMOS_PAYMENT_API_SECRET": True,
        "PAYMOS_API_URL": False,
    }

    balance_env_names = {ev.name: ev.required for ev in balance_tool.env_vars}
    assert balance_env_names == {
        "PAYMOS_PAYOUT_API_KEY": True,
        "PAYMOS_PAYOUT_API_SECRET": True,
        "PAYMOS_API_URL": False,
    }

    payment_schema = payment_tool.args_schema.model_json_schema()
    assert "action" in payment_schema["properties"]
    balance_schema = balance_tool.args_schema.model_json_schema()
    assert "action" in balance_schema["properties"]


def test_payment_tool_all_6_actions_over_real_http(mock_server: MockPaymosServer) -> None:
    tool = PaymosPaymentTool(
        api_key=PAYMENT_KEY,
        api_secret=PAYMENT_SECRET,
        base_url=mock_server.base_url,
        allow_insecure_http=True,
        clock=lambda: FIXED_TIMESTAMP,
    )

    # 1. create_invoice (with products including null description omitted per contract.json)
    invoice_response = {
        "invoice_id": "inv_prod_2",
        "project_id": "prj_1",
        "status": "awaiting_client",
        "is_final": False,
        "is_test": True,
        "payment_url": "https://pay.paymos.io/i/inv_prod_2",
        "order": {
            "external_id": "order-product-multi",
            "amount": "59.00",
            "currency": "USD",
            "products": [
                {"title": "Studio Pro", "description": "One-month access", "quantity": 2, "unit_amount": "24.50"},
                {"title": "Priority Support", "quantity": 1, "unit_amount": "12.00"},
            ],
        },
        "created_at": FIXED_TIMESTAMP,
        "updated_at": FIXED_TIMESTAMP,
    }
    mock_server.enqueue(201, invoice_response)

    raw_created = tool.run(
        action="create_invoice",
        project_id="prj_1",
        amount="59.00",
        currency="USD",
        external_order_id="order-product-multi",
        network="TRC20",
        customer_fee_percent=50,
        client_id="cust_42",
        products=[
            PaymosInvoiceProduct(title="Studio Pro", description="One-month access", quantity=2, unit_amount="24.50"),
            {"title": "Priority Support", "description": None, "quantity": 1, "unit_amount": "12.00"},
        ],
    )
    assert json.loads(raw_created) == invoice_response
    req0 = mock_server.recorded[0]
    assert req0.method == "POST"
    assert req0.path == "/v1/invoices"
    assert req0.query == ""
    assert json.loads(req0.body_bytes.decode("utf-8")) == {
        "project_id": "prj_1",
        "amount": "59.00",
        "currency": "USD",
        "external_order_id": "order-product-multi",
        "network": "TRC20",
        "customer_fee_percent": 50,
        "client_id": "cust_42",
        "products": [
            {"title": "Studio Pro", "description": "One-month access", "quantity": 2, "unit_amount": "24.50"},
            {"title": "Priority Support", "quantity": 1, "unit_amount": "12.00"},
        ],
    }

    # 2. get_invoice (with RFC 3986 path segment encoding via public CrewAI BaseTool.run())
    mock_server.enqueue(200, {"invoice_id": "inv 1#a", "status": "paid", "is_final": True})
    raw_got = tool.run(action="get_invoice", invoice_id="inv 1#a")
    assert json.loads(raw_got)["status"] == "paid"
    req1 = mock_server.recorded[1]
    assert req1.method == "GET"
    assert req1.path == "/v1/invoices/inv%201%23a"

    # 3. list_invoices (matching contract.json get_query_signing canonical query + exact signature!)
    mock_server.enqueue(200, {"items": [{"invoice_id": "inv_1", "status": "paid"}], "next_cursor": None})
    raw_list = tool._run(
        action="list_invoices",
        limit=50,
        project_id="prj/a",
        status=["paid_over", "paid"],
    )
    assert len(json.loads(raw_list)["items"]) == 1
    req2 = mock_server.recorded[2]
    assert req2.method == "GET"
    assert req2.path == "/v1/invoices"
    assert req2.query == "?limit=50&project_id=prj%2Fa&status=paid&status=paid_over"
    assert req2.headers["authorization"] == "HMAC-SHA256 pk_test_key:O8M5GGSzzJAgj5w1jDViIWS4njJvohvnZi7+twuG+e0="
    assert req2.headers["x-request-timestamp"] == "1700000000"

    # 4. cancel_invoice
    mock_server.enqueue(200, {"invoice_id": "inv_1", "status": "cancelled", "is_final": True})
    raw_cancelled = tool._run(action="cancel_invoice", invoice_id="inv_1", reason="Customer requested cancellation")
    assert json.loads(raw_cancelled)["status"] == "cancelled"
    req3 = mock_server.recorded[3]
    assert req3.method == "POST"
    assert req3.path == "/v1/invoices/inv_1/cancel"
    assert json.loads(req3.body_bytes.decode("utf-8")) == {"reason": "Customer requested cancellation"}

    # 5. create_payment_channel (idempotent 201 create + 200 replay)
    channel_payload = {
        "id": "pc_1",
        "project_id": "prj_1",
        "external_id": "customer-42",
        "status": "active",
        "is_accepting_payments": True,
        "is_fully_provisioned": True,
        "is_test": True,
        "networks": [
            {
                "network": "TRC20",
                "status": "active",
                "address": "TXYZaddress",
                "tokens": [{"symbol": "USDT", "minimum_deposit": "1.000000"}],
            }
        ],
    }
    mock_server.enqueue(201, channel_payload)
    mock_server.enqueue(200, channel_payload)
    ch1 = json.loads(tool._run(action="create_payment_channel", project_id="prj_1", external_id="customer-42"))
    ch2 = json.loads(tool._run(action="create_payment_channel", project_id="prj_1", external_id="customer-42"))
    assert ch1["id"] == "pc_1"
    assert ch2["id"] == "pc_1"
    assert mock_server.recorded[4].path == "/v1/payment-channels"
    assert mock_server.recorded[5].path == "/v1/payment-channels"
    assert json.loads(mock_server.recorded[4].body_bytes.decode("utf-8")) == {
        "project_id": "prj_1",
        "external_id": "customer-42",
    }

    # 6. list_payment_channel_deposits (preserves next_cursor and optional blocked marker)
    deposit_feed = {
        "items": [],
        "next_cursor": "cur_2",
        "blocked": {"deposit_id": "pcd_9", "reason": "not_confirmed"},
    }
    mock_server.enqueue(200, deposit_feed)
    raw_deposits = tool._run(
        action="list_payment_channel_deposits",
        limit=50,
        cursor="cur_1",
        project_id="prj_1",
        payment_channel_id="pc_1",
        confirmed_from=FIXED_TIMESTAMP,
    )
    assert json.loads(raw_deposits) == deposit_feed
    req6 = mock_server.recorded[6]
    assert req6.method == "GET"
    assert req6.path == "/v1/payment-channel-deposits"
    assert req6.query == (
        "?confirmed_from=1700000000&cursor=cur_1&limit=50&payment_channel_id=pc_1&project_id=prj_1"
    )


def test_balance_tool_all_3_read_only_actions_over_real_http(mock_server: MockPaymosServer) -> None:
    tool = PaymosBalanceTool(
        api_key=PAYOUT_KEY,
        api_secret=PAYOUT_SECRET,
        base_url=mock_server.base_url,
        allow_insecure_http=True,
        clock=lambda: FIXED_TIMESTAMP,
    )

    # 1. get_balances via public CrewAI BaseTool.run()
    balances = [
        {"currency": "USDT", "available": "1250.500000"},
        {"currency": "USDC", "available": "420.000000"},
        {"currency": "XAUT", "available": "0.250000"},
    ]
    mock_server.enqueue(200, balances)
    raw_balances = tool.run(action="get_balances")
    assert json.loads(raw_balances) == balances
    req0 = mock_server.recorded[0]
    assert req0.method == "GET"
    assert req0.path == "/v1/balances"
    assert req0.query == ""
    assert req0.headers["authorization"].startswith("HMAC-SHA256 rk_test_key:")
    assert req0.headers["x-request-timestamp"] == "1700000000"

    # 2. list_withdrawals
    withdrawals_page = {
        "items": [
            {
                "withdrawal_id": "wdr_1",
                "external_order_id": "payout-001",
                "status": "completed",
                "is_final": True,
                "is_test": True,
                "amount": "100.00",
                "currency": "USDT",
                "network": "ARBITRUM",
                "destination_address": "0x000000000000000000000000000000000000dead",
                "created_at": FIXED_TIMESTAMP,
            }
        ],
        "next_cursor": "cur_next",
    }
    mock_server.enqueue(200, withdrawals_page)
    raw_list = tool._run(
        action="list_withdrawals",
        limit=25,
        cursor="cur_0",
        status=["completed", "created"],
        external_order_id="payout-001",
        created_from=1699990000,
        created_to=FIXED_TIMESTAMP,
    )
    assert json.loads(raw_list) == withdrawals_page
    req1 = mock_server.recorded[1]
    assert req1.method == "GET"
    assert req1.path == "/v1/withdrawals"
    assert req1.query == (
        "?created_from=1699990000&created_to=1700000000&cursor=cur_0"
        "&external_order_id=payout-001&limit=25&status=completed&status=created"
    )

    # 3. get_withdrawal (with RFC 3986 path segment encoding)
    mock_server.enqueue(200, withdrawals_page["items"][0])
    raw_one = tool._run(action="get_withdrawal", withdrawal_id="wdr 1?x")
    assert json.loads(raw_one)["withdrawal_id"] == "wdr_1"
    req2 = mock_server.recorded[2]
    assert req2.method == "GET"
    assert req2.path == "/v1/withdrawals/wdr%201%3Fx"


def test_action_parameter_validation_fails_closed_before_http(mock_server: MockPaymosServer) -> None:
    payment_tool = PaymosPaymentTool(
        api_key=PAYMENT_KEY,
        api_secret=PAYMENT_SECRET,
        base_url=mock_server.base_url,
        allow_insecure_http=True,
    )
    balance_tool = PaymosBalanceTool(
        api_key=PAYOUT_KEY,
        api_secret=PAYOUT_SECRET,
        base_url=mock_server.base_url,
        allow_insecure_http=True,
    )

    with pytest.raises(PaymosConfigurationError, match="wgt_"):
        payment_tool._run(
            action="create_invoice",
            project_id="prj_1",
            amount="10.00",
            currency="USD",
            external_order_id="wgt_reserved",
        )
    with pytest.raises(PaymosConfigurationError, match="positive decimal"):
        payment_tool._run(
            action="create_invoice",
            project_id="prj_1",
            amount="0",
            currency="USD",
            external_order_id="order-1",
        )
    with pytest.raises(PaymosConfigurationError, match="reason"):
        payment_tool._run(action="cancel_invoice", invoice_id="inv_1", reason="   ")
    with pytest.raises(PaymosConfigurationError, match="reason"):
        payment_tool._run(action="cancel_invoice", invoice_id="inv_1", reason="x" * 501)
    with pytest.raises(PaymosConfigurationError, match="withdrawal_id"):
        balance_tool._run(action="get_withdrawal")

    assert mock_server.recorded == []
