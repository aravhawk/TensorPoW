"""File output for signed wallet transactions."""

import json
from pathlib import Path

import pytest

from tensorpow.cli.wallet import main
from tensorpow.state.utxo import TEMPLATE_PKH, UTXO, Outpoint
from tensorpow.tx import Transaction
from tensorpow.wallet import Wallet, utxos_to_json


@pytest.fixture
def send_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("TPW_TEST_PASSWORD", "pw")
    wallet = Wallet.recover("11" * 32)
    wallet_path = wallet.save(tmp_path / "wallet.json", "pw")
    utxo = UTXO(
        outpoint=Outpoint(bytes.fromhex("aa" * 32), 0),
        amount_matoms=100,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=wallet.pubkey_hash(),
        payload=wallet.pubkey_hash(),
    )
    utxos = tmp_path / "utxos.json"
    utxos.write_text(utxos_to_json((utxo,)), encoding="utf-8")
    return [
        "send",
        "--wallet",
        str(wallet_path),
        "--password-env",
        "TPW_TEST_PASSWORD",
        "--utxos",
        str(utxos),
        "--to",
        Wallet.recover("22" * 32).address,
        "--amount",
        "40",
    ]


@pytest.mark.parametrize("name", ["wallet.json", "utxos.json", "alias.hex"])
def test_send_preserves_existing_files(
    send_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    out = tmp_path / name
    if name == "alias.hex":
        out.symlink_to(tmp_path / "wallet.json")
    before = out.read_bytes()

    status = main([*send_args, "--out", str(out)])

    assert out.read_bytes() == before
    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(out) in captured.err


def test_send_writes_new_file_once(
    send_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "transactions" / "signed.hex"
    args = [*send_args, "--out", str(out)]
    assert main(args) == 0
    sent = json.loads(capsys.readouterr().out)
    assert out.read_text(encoding="utf-8") == sent["tx"] + "\n"
    assert Transaction.from_bytes(bytes.fromhex(sent["tx"])).tx_id().hex() == sent["tx_id"]

    assert main([*args, "--fee", "2"]) == 1
    assert out.read_text(encoding="utf-8") == sent["tx"] + "\n"
