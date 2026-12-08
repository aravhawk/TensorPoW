"""Audit tests for JSON-RPC request handling and the CLI entry points."""

from __future__ import annotations

import json
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import pytest

from tensorpow.cli.mine import main as mine_main
from tensorpow.cli.node import main as node_main
from tensorpow.rpc.server import (
    DEFAULT_EVENT_DRAIN_LIMIT,
    DEFAULT_GETUTXOS_LIMIT,
    INVALID_PARAMS,
    INVALID_REQUEST,
    MAX_EVENT_DRAIN_LIMIT,
    MAX_GETUTXOS_LIMIT,
    MAX_JSON_RPC_BATCH_SIZE,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    InMemoryRpcBackend,
    JsonRpcError,
    JsonRpcServer,
    RpcHttpServer,
    SubscriptionHub,
    _limit_from_query,
    _read_websocket_frame,
    create_http_server,
    openrpc_document,
)
from tensorpow.state import UTXOSet
from tensorpow.tx.transaction import MAX_TX_BYTES
from tests.unit.test_cli_wallet_node import _read_stderr
from tests.unit.test_rpc_server import (
    ADDRESS1,
    _decode_response,
    _error_code,
    _handle,
    _rpc,
    _utxo,
)

AUTH_TOKEN = "audit-token-0123456789"


def _request(method: str, params: object = None, request_id: object = 1) -> dict[str, object]:
    request: dict[str, object] = {"jsonrpc": "2.0", "method": method, "id": request_id}
    if params is not None:
        request["params"] = params
    return request


def _error(server: JsonRpcServer, payload: object) -> dict[str, object]:
    response = _decode_response(_handle(server, payload))
    assert isinstance(response, dict)
    error = response["error"]
    assert isinstance(error, dict)
    return error


@contextmanager
def _unstarted_http_server(**kwargs: object) -> Iterator[RpcHttpServer]:
    httpd = create_http_server(
        rpc_server=JsonRpcServer(InMemoryRpcBackend()),
        port=0,
        **kwargs,  # type: ignore[arg-type]
    )
    try:
        yield httpd
    finally:
        httpd.server_close()


@contextmanager
def _running_http_server(**kwargs: object) -> Iterator[int]:
    with _unstarted_http_server(**kwargs) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield int(httpd.server_address[1])
        finally:
            httpd.shutdown()
            thread.join(timeout=5)


def _raw_exchange(port: int, payload: bytes) -> bytes:
    """Send raw bytes and return everything the server writes before closing."""

    chunks: list[bytes] = []
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


# --- JSON parsing -----------------------------------------------------------------


def test_excessively_nested_json_is_a_parse_error_not_an_exception() -> None:
    server = JsonRpcServer()

    assert _error_code(server.handle_json(b"[" * 200_000)) == PARSE_ERROR
    assert _error_code(server.handle_json('{"a":' * 200_000)) == PARSE_ERROR


def test_oversized_integer_literal_is_a_parse_error_not_an_exception() -> None:
    server = JsonRpcServer()
    huge = "1" * 5_000

    as_id = '{"jsonrpc":"2.0","id":' + huge + ',"method":"getshardtree"}'
    assert _error_code(server.handle_json(as_id)) == PARSE_ERROR
    as_param = (
        '{"jsonrpc":"2.0","id":1,"method":"getutxos","params":{"address":"'
        + ADDRESS1
        + '","offset":'
        + huge
        + "}}"
    )
    assert _error_code(server.handle_json(as_param.encode("utf-8"))) == PARSE_ERROR


@pytest.mark.parametrize(
    "payload",
    [b"", b"   ", b"{", b"\xff\xfe", b'\xef\xbb\xbf{"jsonrpc":"2.0"}', b"{'jsonrpc': '2.0'}"],
)
def test_undecodable_payloads_are_parse_errors_with_null_id(payload: bytes) -> None:
    response = _decode_response(JsonRpcServer().handle_json(payload))

    assert isinstance(response, dict)
    assert response["id"] is None
    assert response["error"]["code"] == PARSE_ERROR


# --- request envelope -------------------------------------------------------------


@pytest.mark.parametrize("request_id", [0, -7, 2**70, "", "abc", None])
def test_valid_request_ids_are_echoed_exactly(request_id: object) -> None:
    response = _decode_response(
        _handle(JsonRpcServer(), _request("getshardtree", request_id=request_id))
    )

    assert isinstance(response, dict)
    assert "result" in response
    assert response["id"] == request_id
    assert type(response["id"]) is type(request_id)


@pytest.mark.parametrize("request_id", [True, False, 1.5, [1], {"a": 1}])
def test_invalid_request_id_types_are_rejected_with_null_id(request_id: object) -> None:
    response = _decode_response(
        _handle(JsonRpcServer(), _request("getshardtree", request_id=request_id))
    )

    assert isinstance(response, dict)
    assert response["id"] is None
    assert response["error"]["code"] == INVALID_REQUEST


@pytest.mark.parametrize(
    "message",
    [
        1,
        "getshardtree",
        None,
        True,
        {},
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "1.0", "method": "getshardtree", "id": 1},
        {"jsonrpc": 2.0, "method": "getshardtree", "id": 1},
        {"jsonrpc": "2.0", "method": 5, "id": 1},
        {"jsonrpc": "2.0", "method": None, "id": 1},
        {"jsonrpc": "2.0", "method": "getshardtree", "id": 1, "params": None},
        {"jsonrpc": "2.0", "method": "getshardtree", "id": 1, "params": "x"},
        {"jsonrpc": "2.0", "method": "getshardtree", "id": 1, "params": 3},
    ],
)
def test_malformed_envelopes_are_invalid_requests(message: object) -> None:
    assert _error_code(JsonRpcServer().handle_json(json.dumps(message))) == INVALID_REQUEST


def test_notifications_never_produce_a_response_even_on_errors() -> None:
    server = JsonRpcServer()

    assert _handle(server, {"jsonrpc": "2.0", "method": "getshardtree"}) is None
    assert _handle(server, {"jsonrpc": "2.0", "method": "no_such_method"}) is None
    assert _handle(server, {"jsonrpc": "2.0", "method": "getblock", "params": {}}) is None


def test_batch_size_boundary_and_mixed_entries() -> None:
    server = JsonRpcServer()
    call = _request("getshardtree")

    at_limit = _decode_response(_handle(server, [call] * MAX_JSON_RPC_BATCH_SIZE))
    assert isinstance(at_limit, list)
    assert len(at_limit) == MAX_JSON_RPC_BATCH_SIZE
    assert all("result" in item for item in at_limit)

    over_limit = _decode_response(_handle(server, [call] * (MAX_JSON_RPC_BATCH_SIZE + 1)))
    assert isinstance(over_limit, dict)
    assert over_limit["error"]["code"] == INVALID_REQUEST
    assert over_limit["id"] is None

    assert _error_code(_handle(server, [])) == INVALID_REQUEST
    assert _handle(server, [{"jsonrpc": "2.0", "method": "getshardtree"}] * 3) is None

    mixed = _decode_response(
        _handle(
            server,
            [
                7,
                {"jsonrpc": "2.0", "method": "getshardtree"},
                _request("no_such_method", request_id="a"),
                _request("getshardtree", request_id="b"),
            ],
        )
    )
    assert isinstance(mixed, list)
    assert [item["id"] for item in mixed] == [None, "a", "b"]
    assert mixed[0]["error"]["code"] == INVALID_REQUEST
    assert mixed[1]["error"]["code"] == METHOD_NOT_FOUND
    assert "result" in mixed[2]


# --- parameter validation ---------------------------------------------------------


@pytest.mark.parametrize("method", ["getblock", "gettx", "getfinality"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        "ab",
        "0" * 63,
        "0" * 62,
        "0" * 66,
        "AB" * 32,
        "zz" * 32,
        " " + "0" * 63,
        "0" * 63 + "\n",
        "0x" + "0" * 62,
        "00 " * 21 + "0",
        5,
        None,
        True,
        ["0" * 64],
    ],
)
def test_hash_params_must_be_canonical_32_byte_hex(method: str, value: object) -> None:
    name = "txid" if method == "gettx" else "block_hash"

    assert _error(JsonRpcServer(), _request(method, {name: value}))["code"] == INVALID_PARAMS
    assert _error(JsonRpcServer(), _request(method, [value]))["code"] == INVALID_PARAMS


@pytest.mark.parametrize("rawtx", ["", "abc", "ABCD", "zz", " 00", "00 ", 7, None, False, ["00"]])
def test_sendrawtx_rejects_non_canonical_hex(rawtx: object) -> None:
    assert _error(JsonRpcServer(), _request("sendrawtx", {"rawtx": rawtx}))["code"] == (
        INVALID_PARAMS
    )


def test_sendrawtx_size_boundary() -> None:
    server = JsonRpcServer()

    at_limit = _rpc(server, "sendrawtx", {"rawtx": "00" * MAX_TX_BYTES})
    assert at_limit == {"accepted": False, "reason": "malformed_tx"}

    error = _error(server, _request("sendrawtx", {"rawtx": "00" * (MAX_TX_BYTES + 1)}))
    assert error["code"] == INVALID_PARAMS
    assert error["data"] == {"field": "rawtx", "maximum_bytes": MAX_TX_BYTES}


@pytest.mark.parametrize(
    "params",
    [
        {"address": ADDRESS1, "offset": True},
        {"address": ADDRESS1, "offset": -1},
        {"address": ADDRESS1, "offset": 1.0},
        {"address": ADDRESS1, "offset": "1"},
        {"address": ADDRESS1, "offset": None},
        {"address": ADDRESS1, "limit": True},
        {"address": ADDRESS1, "limit": False},
        {"address": ADDRESS1, "limit": 0},
        {"address": ADDRESS1, "limit": -1},
        {"address": ADDRESS1, "limit": 2.0},
        {"address": ADDRESS1, "limit": MAX_GETUTXOS_LIMIT + 1},
        {"address": ADDRESS1, "limit": 2**80},
        {"address": ADDRESS1, "extra": 1},
        {"address": ADDRESS1.upper()},
        {"address": ADDRESS1 + "q"},
        {"address": 5},
        {"address": ""},
        {},
        [ADDRESS1, 0, 1, 2],
    ],
)
def test_getutxos_rejects_invalid_params(params: object) -> None:
    assert _error(JsonRpcServer(), _request("getutxos", params))["code"] == INVALID_PARAMS


@pytest.mark.parametrize("shard_id", [True, False, 1.0, "0", -1, [0], {}])
def test_getmempool_rejects_non_integer_or_negative_shard_ids(shard_id: object) -> None:
    error = _error(JsonRpcServer(), _request("getmempool", {"shard_id": shard_id}))

    assert error["code"] == INVALID_PARAMS


def test_getutxos_pagination_covers_every_utxo_exactly_once() -> None:
    utxos = [_utxo(seed, amount=1_000 + seed) for seed in range(1, 6)]
    server = JsonRpcServer(InMemoryRpcBackend(utxo_set=UTXOSet(tuple(utxos))))

    everything = _rpc(server, "getutxos", {"address": ADDRESS1})
    assert everything["offset"] == 0
    assert everything["limit"] == DEFAULT_GETUTXOS_LIMIT
    assert everything["total"] == 5
    all_utxos = everything["utxos"]
    assert isinstance(all_utxos, list)
    assert len(all_utxos) == 5

    paged: list[object] = []
    for offset in range(0, 6, 2):
        page = _rpc(server, "getutxos", {"address": ADDRESS1, "offset": offset, "limit": 2})
        assert page["total"] == 5
        assert page["offset"] == offset
        assert page["limit"] == 2
        page_utxos = page["utxos"]
        assert isinstance(page_utxos, list)
        assert len(page_utxos) == min(2, 5 - offset)
        paged.extend(page_utxos)
    assert paged == all_utxos

    last = _rpc(server, "getutxos", {"address": ADDRESS1, "offset": 4, "limit": 1})
    assert last["utxos"] == all_utxos[4:]
    for offset in (5, 6, 2**70):
        beyond = _rpc(server, "getutxos", {"address": ADDRESS1, "offset": offset})
        assert beyond["utxos"] == []
        assert beyond["total"] == 5

    at_max = _rpc(server, "getutxos", [ADDRESS1, 1, MAX_GETUTXOS_LIMIT])
    assert at_max["utxos"] == all_utxos[1:]

    balance = _rpc(server, "getbalance", [ADDRESS1])
    assert balance["utxo_count"] == 5
    assert balance["balance_matoms"] == sum(utxo.amount_matoms for utxo in utxos)


def test_every_openrpc_method_is_dispatched_and_enforces_its_required_params() -> None:
    server = JsonRpcServer()
    methods = openrpc_document()["methods"]
    assert isinstance(methods, list)
    assert len(methods) == 10

    for method in methods:
        assert isinstance(method, dict)
        params = method["params"]
        assert isinstance(params, list)
        required = [param["name"] for param in params if param["required"]]  # type: ignore[index]
        response = _decode_response(_handle(server, _request(str(method["name"]))))
        assert isinstance(response, dict)
        if required:
            assert response["error"]["code"] == INVALID_PARAMS
            assert response["error"]["data"] == {"missing": required}
        else:
            assert "result" in response

        too_many = _request(str(method["name"]), [None] * (len(params) + 1))
        assert _error(server, too_many)["code"] == INVALID_PARAMS

    assert _error(server, _request("GetBlock", {"block_hash": "0" * 64}))["code"] == (
        METHOD_NOT_FOUND
    )
    assert _error(server, _request(""))["code"] == METHOD_NOT_FOUND


# --- subscriptions ----------------------------------------------------------------


def test_subscription_drain_is_fifo_and_bounded_by_limit() -> None:
    server = JsonRpcServer(subscription_hub=SubscriptionHub(max_events_per_subscription=4))
    subscription = _rpc(server, "subscribe", {"topic": "blocks"})
    subscription_id = str(subscription["subscription_id"])
    assert subscription["events_path"] == f"/subscriptions/{subscription_id}/events"

    for index in range(6):
        assert server.publish("blocks", index) == 1
    assert server.publish("other", "ignored") == 0

    first = server.drain_subscription(subscription_id, limit=3)
    assert [event["payload"] for event in first["events"]] == [2, 3, 4]  # type: ignore[index,union-attr]
    second = server.drain_subscription(subscription_id, limit=3)
    assert [event["payload"] for event in second["events"]] == [5]  # type: ignore[index,union-attr]
    assert server.drain_subscription(subscription_id)["events"] == []

    assert _rpc(server, "unsubscribe", [subscription_id])["unsubscribed"] is True
    with pytest.raises(JsonRpcError) as excinfo:
        server.drain_subscription(subscription_id)
    assert excinfo.value.code == INVALID_PARAMS
    again = _error(server, _request("unsubscribe", {"subscription_id": subscription_id}))
    assert again["code"] == INVALID_PARAMS


@pytest.mark.parametrize("topic", ["", 5, None, True, ["blocks"], {"t": 1}])
def test_subscribe_rejects_non_string_or_empty_topics(topic: object) -> None:
    server = JsonRpcServer()

    assert _error(server, _request("subscribe", {"topic": topic}))["code"] == INVALID_PARAMS
    assert _error(server, _request("unsubscribe", {"subscription_id": topic}))["code"] == (
        INVALID_PARAMS
    )


def test_event_limit_query_parsing() -> None:
    assert _limit_from_query("") == DEFAULT_EVENT_DRAIN_LIMIT
    assert _limit_from_query("limit=7") == 7
    assert _limit_from_query("limit=1") == 1
    assert _limit_from_query(f"limit={MAX_EVENT_DRAIN_LIMIT}") == MAX_EVENT_DRAIN_LIMIT
    assert _limit_from_query(f"limit={MAX_EVENT_DRAIN_LIMIT + 1}") == MAX_EVENT_DRAIN_LIMIT
    assert _limit_from_query("limit=" + "9" * 5_000) <= MAX_EVENT_DRAIN_LIMIT
    for bad in ("limit=abc", "limit=1.5", "limit=0", "limit=-3", "limit="):
        assert 1 <= _limit_from_query(bad) <= MAX_EVENT_DRAIN_LIMIT


# --- HTTP access checks -----------------------------------------------------------


def test_check_request_host_origin_and_token_rules() -> None:
    with _unstarted_http_server(
        auth_token=AUTH_TOKEN,
        allowed_origins=("https://wallet.example",),
        allowed_hosts=("Node.Example",),
    ) as httpd:
        good = {"Host": "127.0.0.1:28332", "Authorization": f"Bearer {AUTH_TOKEN}"}
        assert httpd.check_request(good) is None
        assert httpd.check_request({**good, "Authorization": f"bearer  {AUTH_TOKEN} "}) is None
        assert httpd.check_request({**good, "Host": "node.example:28332"}) is None
        assert httpd.check_request({**good, "Host": "[::1]:28332"}) is None
        assert httpd.check_request({**good, "Host": "LOCALHOST"}) is None
        assert httpd.check_request({**good, "Origin": "https://wallet.example"}) is None

        assert httpd.check_request({"Authorization": good["Authorization"]}) == "host not allowed"
        for host in ("evil.example", "127.0.0.1.evil.example", "localhost.evil.example:80", ""):
            assert httpd.check_request({**good, "Host": host}) == "host not allowed"
        for origin in ("https://evil.example", "null", "https://wallet.example.evil", ""):
            assert httpd.check_request({**good, "Origin": origin}) == "origin not allowed"

        for authorization in (
            None,
            "",
            "Bearer",
            "Bearer ",
            f"Basic {AUTH_TOKEN}",
            AUTH_TOKEN,
            f"Bearer {AUTH_TOKEN}x",
            f"Bearer {AUTH_TOKEN[:-1]}",
            f"Bearer {AUTH_TOKEN.upper()}",
        ):
            headers = {"Host": "127.0.0.1"}
            if authorization is not None:
                headers["Authorization"] = authorization
            assert httpd.check_request(headers) == "unauthorized"
        assert httpd.check_request({"Host": "127.0.0.1"}, query="token=wrong") == "unauthorized"
        assert httpd.check_request({"Host": "127.0.0.1"}, query="token=") == "unauthorized"

    with _unstarted_http_server() as open_httpd:
        assert open_httpd.check_request({"Host": "localhost:1"}) is None
        assert open_httpd.check_request({"Host": "example.com"}) == "host not allowed"


@pytest.mark.parametrize("auth_token", ["", "short", "x" * 15])
def test_http_server_refuses_weak_auth_tokens(auth_token: str) -> None:
    with (
        pytest.raises(ValueError, match="auth_token"),
        _unstarted_http_server(auth_token=auth_token),
    ):
        pass


@pytest.mark.parametrize(
    ("request_line", "content_length", "status"),
    [
        (b"POST /rpc HTTP/1.1", b"99999999", b"413"),
        (b"POST /rpc HTTP/1.1", b"-1", b"413"),
        (b"POST /rpc HTTP/1.1", b"abc", b"400"),
        (b"POST /nope HTTP/1.1", b"120", b"404"),
    ],
)
def test_rejected_post_body_is_never_parsed_as_a_second_request(
    request_line: bytes,
    content_length: bytes,
    status: bytes,
) -> None:
    """A POST refused without reading its body must close the connection."""

    smuggled_body = b'{"jsonrpc":"2.0","id":7,"method":"getshardtree"}'
    smuggled = (
        b"POST /rpc HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        b"Content-Length: " + str(len(smuggled_body)).encode() + b"\r\n\r\n" + smuggled_body
    )
    outer = (
        request_line
        + b"\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: "
        + content_length
        + b"\r\n\r\n"
    )

    with _running_http_server(request_timeout_seconds=1.0) as port:
        data = _raw_exchange(port, outer + smuggled)

    assert data.startswith(b"HTTP/1.1 " + status)
    assert data.count(b"HTTP/1.1 ") == 1
    assert b'"result"' not in data


def test_post_without_content_length_never_runs_trailing_bytes_as_a_request() -> None:
    """A 411 leaves any body unread, so the connection must not be reused."""

    smuggled_body = b'{"jsonrpc":"2.0","id":7,"method":"getshardtree"}'
    smuggled = (
        b"POST /rpc HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        b"Content-Length: " + str(len(smuggled_body)).encode() + b"\r\n\r\n" + smuggled_body
    )
    outer = (
        b"POST /rpc HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
    )

    with _running_http_server(request_timeout_seconds=1.0) as port:
        data = _raw_exchange(port, outer + smuggled)

    assert data.startswith(b"HTTP/1.1 411")
    assert data.count(b"HTTP/1.1 ") == 1
    assert b'"result"' not in data


def test_valid_post_keeps_the_connection_usable_for_a_second_request() -> None:
    body = b'{"jsonrpc":"2.0","id":7,"method":"getshardtree"}'
    request = (
        b"POST /rpc HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n"
    )

    with _running_http_server(request_timeout_seconds=1.0) as port:
        data = _raw_exchange(
            port, request + b"\r\n" + body + request + b"Connection: close\r\n\r\n" + body
        )

    assert data.count(b"HTTP/1.1 200") == 2
    assert data.count(b'"result"') == 2


def _ws_frame(
    first: int, length_bytes: bytes, payload: bytes = b"", *, masked: bool = True
) -> bytes:
    mask = b"\x01\x02\x03\x04"
    head = bytes((first, (length_bytes[0] | 0x80) if masked else length_bytes[0]))
    body = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return head + length_bytes[1:] + (mask + body if masked else payload)


def _read_frame(data: bytes, *, max_payload_bytes: int = 1_000) -> object:
    left, right = socket.socketpair()
    try:
        left.sendall(data)
        left.shutdown(socket.SHUT_WR)
        right.settimeout(5)
        return _read_websocket_frame(right, max_payload_bytes=max_payload_bytes)
    finally:
        left.close()
        right.close()


def test_websocket_frame_reader_accepts_boundary_lengths() -> None:
    empty_ping = _read_frame(_ws_frame(0x89, b"\x00"))
    assert (empty_ping.fin, empty_ping.opcode, empty_ping.payload) == (True, 0x9, b"")  # type: ignore[attr-defined]

    for size in (1, 125, 126, 1_000):
        payload = bytes(index % 251 for index in range(size))
        length_bytes = bytes((size,)) if size <= 125 else b"\x7e" + size.to_bytes(2, "big")
        frame = _read_frame(_ws_frame(0x81, length_bytes, payload))
        assert (frame.fin, frame.opcode, frame.payload) == (True, 0x1, payload)  # type: ignore[attr-defined]

    fragment = _read_frame(_ws_frame(0x01, b"\x02", b"hi"))
    assert (fragment.fin, fragment.opcode, fragment.payload) == (False, 0x1, b"hi")  # type: ignore[attr-defined]

    assert _read_frame(b"") is None
    assert _read_frame(_ws_frame(0x81, b"\x05", b"hello")[:-1]) is None


@pytest.mark.parametrize(
    "data",
    [
        _ws_frame(0x81, b"\x02", b"hi", masked=False),
        _ws_frame(0xC1, b"\x02", b"hi"),
        _ws_frame(0x09, b"\x00"),
        _ws_frame(0x88, b"\x7e\x00\x7e", b"x" * 126),
        _ws_frame(0x81, b"\x7e\x00\x7d", b"x" * 125),
        _ws_frame(0x81, b"\x7f" + (65_535).to_bytes(8, "big")),
        _ws_frame(0x81, b"\x7f" + (2**63).to_bytes(8, "big")),
        _ws_frame(0x81, b"\x7e" + (1_001).to_bytes(2, "big")),
        _ws_frame(0x81, b"\x7f" + (2**40).to_bytes(8, "big")),
    ],
)
def test_websocket_frame_reader_rejects_protocol_violations(data: bytes) -> None:
    with pytest.raises(JsonRpcError):
        _read_frame(data)


# --- CLI --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--start-nonce", "-1", "--max-nonce", "3"],
        ["--start-nonce", str(2**64), "--max-nonce", str(2**64)],
        ["--start-nonce", "0", "--max-nonce", str(2**64)],
        ["--start-nonce", "0", "--max-nonce", "-1"],
    ],
)
def test_mine_cli_rejects_out_of_range_nonces_with_exit_code_one(
    extra: list[str],
    capsys: object,
) -> None:
    assert mine_main(["--target", "ff" * 32, "--backend", "cpu", *extra]) == 1
    assert _read_stderr(capsys).startswith("error: ")


def test_mine_cli_reports_exhausted_range_as_failure(capsys: object) -> None:
    assert mine_main(["--target", "00" * 32, "--backend", "cpu", "--max-nonce", "2"]) == 1
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert json.loads(captured.out) == {"found": False}


@pytest.mark.parametrize("argv", [["--backend", "gpu"], ["--start-nonce", "x"], ["--bogus"]])
def test_mine_cli_usage_errors_exit_with_status_two(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        mine_main(argv)
    assert excinfo.value.code == 2


@pytest.mark.parametrize("command", ["status", "peers", "stop", "start"])
def test_node_cli_commands_fail_cleanly_before_init(
    command: str,
    tmp_path: Path,
    capsys: object,
) -> None:
    data_dir = tmp_path / "missing"

    assert node_main([command, "--data-dir", str(data_dir)]) == 1
    assert _read_stderr(capsys) == "error: node is not initialized"
    assert not data_dir.exists()


def test_node_cli_init_validates_and_reports_corrupt_state(tmp_path: Path, capsys: object) -> None:
    data_dir = tmp_path / "node"

    assert node_main(["init", "--data-dir", str(data_dir), "--network", ""]) == 1
    assert _read_stderr(capsys) == "error: network must be nonempty"
    assert node_main(["init", "--data-dir", str(data_dir), "--listen", ""]) == 1
    assert _read_stderr(capsys) == "error: listen must be nonempty"
    assert node_main(["status", "--data-dir", str(data_dir)]) == 1
    assert _read_stderr(capsys) == "error: node is not initialized"

    assert node_main(["init", "--data-dir", str(data_dir), "--network", "testnet"]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]
    assert node_main(["init", "--data-dir", str(data_dir)]) == 1
    assert _read_stderr(capsys) == "error: node config already exists"

    assert node_main(["status", "--data-dir", str(data_dir)]) == 0
    status = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert status["network"] == "testnet"
    assert status["running"] is False
    assert status["pid"] is None
    assert status["started_at_ms"] is None
    assert status["peer_count"] == 0

    peers_path = next(path for path in data_dir.iterdir() if "peer" in path.name)
    for corrupt in ("[1", '{"a": 1}', "[1, 2]", '["ok", null]'):
        peers_path.write_text(corrupt, encoding="utf-8")
        assert node_main(["peers", "--data-dir", str(data_dir)]) == 1
        assert _read_stderr(capsys).startswith("error: peer file")
    peers_path.write_text('["/ip4/127.0.0.1/tcp/1"]', encoding="utf-8")
    assert node_main(["peers", "--data-dir", str(data_dir)]) == 0
    peers = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert peers["peer_count"] == 1
    assert peers["peers"] == ["/ip4/127.0.0.1/tcp/1"]
