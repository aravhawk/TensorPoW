"""Exercise testnet proxy failures with a local RPC peer and real HTTP clients."""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
from scripts.testnet_ops import FaucetLimiter, FaucetState, create_testnet_http_server

from tensorpow.state import TEMPLATE_PKH, UTXO, Outpoint
from tensorpow.wallet import Wallet, utxos_to_json


@contextmanager
def _serve(server: HTTPServer) -> Iterator[int]:
    with server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=5)


@contextmanager
def _proxy(
    reply: bytes, *, missing_bytes: int = 0, faucet: FaucetState | None = None
) -> Iterator[int]:
    class RpcPeer(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Length", str(len(reply) + missing_bytes))
            self.end_headers()
            self.wfile.write(reply)

    with _serve(HTTPServer(("127.0.0.1", 0), RpcPeer)) as rpc_port:
        server = create_testnet_http_server(
            port=0, rpc_url=f"http://127.0.0.1:{rpc_port}/rpc", faucet_state=faucet
        )
        with _serve(server) as port:
            yield port


def _request(port: int, path: str, body: dict[str, str] | None = None) -> tuple[int, object]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        if body is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(body))
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@pytest.mark.parametrize(
    "reply",
    [
        b"not JSON",
        b'{"jsonrpc":"2.0","id":"getmempool","error":{"code":-32603,"message":"internal"}}',
        b'{"jsonrpc":"2.0","id":"getblock","result":{"found":false}}',
    ],
)
def test_explorer_returns_gateway_error_on_failed_or_unrelated_reply(reply: bytes) -> None:
    with _proxy(reply) as port:
        assert _request(port, "/explorer/mempool") == (
            HTTPStatus.BAD_GATEWAY,
            {"error": "RPC request failed"},
        )


def test_raw_transaction_proxy_reports_truncated_reply() -> None:
    with _proxy(b"{", missing_bytes=10) as port:
        assert _request(port, "/faucet", {"rawtx": "00"}) == (
            HTTPStatus.BAD_GATEWAY,
            {"error": "RPC request failed"},
        )


@pytest.mark.parametrize(
    ("reply", "missing_bytes"),
    [
        (b"{", 10),
        (b'{"jsonrpc":"2.0","id":"other","result":{"accepted":true}}', 0),
    ],
)
def test_failed_payout_keeps_utxo_and_releases_reservation(
    tmp_path: Path, reply: bytes, missing_bytes: int
) -> None:
    wallet = Wallet.recover("57" * 32)
    owner = wallet.pubkey_hash()
    utxo = UTXO(
        Outpoint(bytes.fromhex("79" * 32), 0),
        1000,
        TEMPLATE_PKH,
        owner_pubkey_hash=owner,
        payload=owner,
    )
    path = tmp_path / "utxos.json"
    original = utxos_to_json((utxo,))
    path.write_text(original, encoding="utf-8")
    faucet = FaucetState(wallet=wallet, utxos_path=path, amount_matoms=100, fee_matoms=100)
    body = {"address": Wallet.recover("68" * 32).address}
    with _proxy(reply, missing_bytes=missing_bytes, faucet=faucet) as port:
        for _ in range(2):
            result = _request(port, "/faucet", body)
            assert path.read_text(encoding="utf-8") == original
            assert result == (HTTPStatus.BAD_GATEWAY, {"error": "RPC request failed"})


def test_out_of_order_failure_preserves_later_payout_in_rolling_window() -> None:
    now = 0.0
    limiter = FaucetLimiter(max_dispenses_per_hour=2, clock=lambda: now)
    assert limiter.reserve(address="first", client_ip="1") is None
    now = 1.0
    assert limiter.reserve(address="second", client_ip="2") is None
    limiter.release(address="first", client_ip="1")

    now = 3600.0
    assert limiter.reserve(address="third", client_ip="3") is None
    assert limiter.reserve(address="fourth", client_ip="4") == "faucet hourly limit reached"


def test_late_failure_does_not_clear_renewed_cooldowns() -> None:
    now = 0.0
    limiter = FaucetLimiter(address_cooldown_seconds=10, ip_cooldown_seconds=10, clock=lambda: now)
    first = limiter.reserve_payout(address="a", client_ip="1")
    assert not isinstance(first, str)
    now = 10.0
    assert limiter.reserve(address="a", client_ip="1") is None
    limiter.release_payout(first)

    assert limiter.reserve(address="a", client_ip="2") == "address recently funded"
    assert limiter.reserve(address="b", client_ip="1") == "client recently funded"
