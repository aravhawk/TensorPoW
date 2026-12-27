"""Genesis identity, FIPS 204 interoperability and consensus wire boundaries."""

from dataclasses import replace
from pathlib import Path

import pytest

from tensorpow.chain.blocks import Fruit, fruit_payload_size_bytes
from tensorpow.crypto.address import address_to_pubkey_hash
from tensorpow.crypto.hash import hash_bytes
from tensorpow.crypto.signatures import sign, verify
from tensorpow.genesis import (
    GENESIS_CHAIN_ID_TESTNET,
    GenesisError,
    GenesisInputs,
    build_genesis_artifact,
    founder_address,
    founder_pubkey_hash,
)
from tensorpow.limits import MAX_FRUIT_PAYLOAD_BYTES, TX_WITNESS_MAX_BYTES
from tensorpow.net.libp2p_node import MSG_TYPE_FRUIT, decode_wire_message, encode_wire_message
from tensorpow.state.utxo import TEMPLATE_HASHLOCK, TEMPLATE_PKH
from tensorpow.tx import Input, Output, Transaction, TxDecodeError, pubkey_hash, verify_template
from tensorpow.wallet import Wallet
from tests.adversarial._helpers import coinbase_tx, fruit, outpoint

pytestmark = pytest.mark.determinism


def test_genesis_identity_and_openssl_signature_vector() -> None:
    wallet = Wallet.from_seed(bytes(range(32)))
    assert wallet.address == "tsc1c6apz49ddwpn53n70aah0mx8msc9hvt7a3pa2cf3jcfsgxs7gjksgpegn7"
    assert founder_address(wallet.public_key) == wallet.address
    owner = founder_pubkey_hash(wallet.public_key)
    assert owner == address_to_pubkey_hash(wallet.address) == pubkey_hash(wallet.public_key)
    signature = bytes.fromhex((Path(__file__).parent / "vectors/ml_dsa_65.hex").read_text())
    assert verify(b"TensorPoW", signature, wallet.public_key)
    inputs = GenesisInputs.create(
        chain_id=GENESIS_CHAIN_ID_TESTNET,
        whitepaper_hash=bytes([1]) * 32,
        bitcoin_block_hash=bytes([2]) * 32,
        ethereum_block_hash=bytes([3]) * 32,
        founder_pubkey_hash=owner,
    )
    assert build_genesis_artifact(inputs).block_hash.hex() == (
        "399df61e19d3106818a591ac7196e1fcfea8e067af0aa2eaecfbdfccb8f02725"
    )
    with pytest.raises(GenesisError, match="era_marker"):
        replace(inputs, era_marker="tensorpow-2026")
    with pytest.raises(GenesisError):
        founder_pubkey_hash(bytes(32))


def test_maximum_hashlocked_multisig_is_spendable_and_relayable() -> None:
    wallets = [Wallet.from_seed(bytes([i]) * 32) for i in range(15)]
    preimage = bytes(520)
    payload = hash_bytes(preimage) + bytes((15, 15)) + b"".join(w.public_key for w in wallets)
    funding = Transaction.coinbase((Output(100, TEMPLATE_HASHLOCK, payload=payload),))
    assert Transaction.from_bytes(funding.to_bytes()) == funding
    unsigned = Transaction(
        0,
        1,
        0,
        0,
        (Input(outpoint(1)),),
        (Output(90, TEMPLATE_PKH, payload=wallets[0].owner_pubkey_hash),),
    )
    digest = unsigned.sighash(0, (100,))
    witness = (
        len(preimage).to_bytes(2, "little")
        + preimage
        + b"".join(sign(digest, w.private_key) for w in wallets)
    )
    assert len(witness) == TX_WITNESS_MAX_BYTES == 50157
    assert verify_template(TEMPLATE_HASHLOCK, payload, witness, digest)
    assert not verify_template(TEMPLATE_HASHLOCK, payload, witness[:-1], digest)
    signed = replace(unsigned, inputs=(Input(outpoint(1), witness=witness),))
    assert signed.tx_id() == unsigned.tx_id()
    assert signed.wtx_id() != unsigned.wtx_id()
    assert Transaction.from_bytes(signed.to_bytes()) == signed
    block = fruit(
        (coinbase_tx(2).to_bytes(), signed.to_bytes()),
        nonce=0,
        timestamp_ms=1,
        parent_selected=bytes(32),
    )
    wire = encode_wire_message(MSG_TYPE_FRUIT, block.serialize())
    assert Fruit.deserialize(decode_wire_message(wire).payload) == block
    for sig_type in (0, 2, 255):
        raw = bytearray(signed.to_bytes())
        raw[2] = sig_type
        with pytest.raises(TxDecodeError, match="signature type"):
            Transaction.from_bytes(bytes(raw))
    for mask in (0, 1, 3, 4):
        with pytest.raises(ValueError, match="sig_type_supported"):
            replace(block.header, sig_type_supported=mask)


def test_framed_fruit_physical_limit_is_inclusive() -> None:
    # 12 standard slots plus an opaque final witness exercise framing independently
    # of spend validation, including the exact serialized boundary.
    output = Output(1, TEMPLATE_PKH, payload=bytes(32))

    def transaction(index: int, size: int) -> bytes:
        return Transaction(
            0, 1, 0, 0, (Input(outpoint(index), witness=bytes(size)),), (output,)
        ).to_bytes()

    prefix = (coinbase_tx(1).to_bytes(), *(transaction(i, 5261) for i in range(12)))
    remaining = MAX_FRUIT_PAYLOAD_BYTES - fruit_payload_size_bytes((*prefix, transaction(12, 0)))
    exact = (*prefix, transaction(12, remaining))
    assert fruit_payload_size_bytes(exact) == MAX_FRUIT_PAYLOAD_BYTES
    block = fruit(exact, nonce=1, timestamp_ms=1, parent_selected=bytes(32))
    assert Fruit.deserialize(block.serialize()) == block
    with pytest.raises(ValueError, match="MAX_FRUIT_PAYLOAD_BYTES"):
        fruit(
            (*prefix, transaction(12, remaining + 1)),
            nonce=1,
            timestamp_ms=1,
            parent_selected=bytes(32),
        )
