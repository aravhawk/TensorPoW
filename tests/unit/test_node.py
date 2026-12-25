"""Tests for full-node orchestration."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

import tensorpow.consensus.rewards as rewards_module
import tensorpow.consensus.shard_policy as shard_policy_module
import tensorpow.node.node as node_module
from tensorpow.chain.blocks import (
    Anchor,
    FeeFloorEntry,
    Fruit,
    anchor_reward_root,
    fee_floor_set_root,
    fruit_set_root,
    parent_candidate_root,
    tx_merkle_root,
)
from tensorpow.chain.headers import PARENT_BITMAP_MAX_BYTES, AnchorHeader, FruitHeader
from tensorpow.consensus.anchor_daa import ANCHOR_INITIAL_TARGET_LE, AnchorRecord
from tensorpow.consensus.ghostdag import DYNAMIC_K_MIN
from tensorpow.consensus.rewards import (
    coinbase_maturity_height,
    fruit_coinbase_outpoint_tx_id,
    interval_subsidy_matoms,
    reward_pools,
)
from tensorpow.crypto.hash import HASH_LEN_BYTES, hash_bytes
from tensorpow.crypto.signatures import SIG_TYPE_ML_DSA_65_BIT
from tensorpow.genesis import GENESIS_CHAIN_ID_TESTNET, GenesisInputs, build_genesis_artifact
from tensorpow.mempool import ROOT_SHARD_ID, ShardTree, child_shard_ids
from tensorpow.node import TensorPowConfig, TensorPowNode, write_default_config
from tensorpow.pow.challenge import FORMAT_EPOCH, GENESIS_PARENT_HASH, pow_preimage
from tensorpow.pow.kernel import FRUIT_TARGET_LE
from tensorpow.pow.verify import verify_pow
from tensorpow.rpc.server import NodeRpcAdapter
from tensorpow.state.utxo import EMPTY_UTXO_ROOT, MAX_SUPPLY_MATOMS, TEMPLATE_PKH, UTXO, Outpoint
from tensorpow.storage import COLUMN_MEMPOOL
from tensorpow.tx.transaction import Output, Transaction
from tensorpow.wallet import Wallet


def test_config_round_trip_and_start_stop(tmp_path: Path) -> None:
    config_path = write_default_config(
        tmp_path,
        TensorPowConfig(
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            data_dir=tmp_path / "node",
            expected_genesis_hash=bytes.fromhex("11" * 32),
            rpc_port=19001,
            p2p_tcp_port=19002,
        ),
    )

    config = TensorPowConfig.from_toml(config_path)
    assert config.chain_id == GENESIS_CHAIN_ID_TESTNET
    assert config.expected_genesis_hash == bytes.fromhex("11" * 32)
    node = TensorPowNode(config)
    asyncio.run(node.start())
    assert node.running
    asyncio.run(node.stop())
    assert not node.running
    node.close()


def test_process_fruit_updates_utxo_and_rejects_bad_payloads(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    tx = _coinbase_tx(3)
    fruit = _fruit((tx.to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert node.process_anchor(genesis)
    accepted = node.process_fruit(fruit)
    anchored = node.process_anchor(anchor)

    assert accepted.accepted
    assert anchored.accepted
    assert accepted.object_hash == fruit.block_hash()
    assert node.get_block(fruit.block_hash()) == fruit.serialize()
    assert node.utxo_set.get(_coinbase_outpoint(fruit)) is not None
    assert node.process_fruit_bytes(fruit.serialize()[:-1]).reason == "malformed_fruit"

    bad_fruit = bytearray(fruit.serialize())
    bad_fruit[-1] ^= 0x01
    assert node.process_fruit_bytes(bytes(bad_fruit)).reason == "malformed_fruit"
    node.close()


def test_process_anchor_updates_shard_tree_fee_floor_and_syncs_peer(tmp_path: Path) -> None:
    first = _node(tmp_path / "first")
    second = _node(tmp_path / "second")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(4).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert first.process_anchor(genesis)
    assert first.process_fruit(fruit)
    assert first.process_anchor(anchor)
    second.sync_from(first)

    assert second.get_block(genesis.block_hash()) == genesis.serialize()
    assert second.get_block(fruit.block_hash()) == fruit.serialize()
    assert second.get_block(anchor.block_hash()) == anchor.serialize()
    assert second.shard_tree == ShardTree()
    assert second.store.fee_floor(ROOT_SHARD_ID) == 0
    assert second.status()["blocks"] == 3
    first.close()
    second.close()


def test_inbound_tx_rejects_coinbase_and_malformed_bytes(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")

    coinbase = _coinbase_tx(5)
    malformed, add_result = node.process_raw_tx(b"not-a-transaction")
    rejected, rejected_add = node.process_raw_tx(coinbase.to_bytes())

    assert not malformed.accepted
    assert malformed.reason == "malformed_tx"
    assert add_result is None
    assert not rejected.accepted
    assert rejected.reason == "coinbase_not_relayable"
    assert rejected_add is None
    node.close()


def test_invalid_anchor_is_rejected(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    anchor = _anchor(bytes.fromhex("01" * 32), parent_anchor=bytes.fromhex("02" * 32))
    corrupted = bytearray(anchor.serialize())
    corrupted[2 + 2 + HASH_LEN_BYTES] ^= 0x01

    assert node.process_anchor_bytes(bytes(corrupted)).reason == "malformed_anchor"
    node.close()


def test_anchor_dependencies_are_required(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(6).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert node.process_anchor(anchor).reason == "missing_anchor_parent"
    assert node.process_anchor(genesis)
    assert node.process_anchor(genesis).reason == "genesis_not_first"
    held = node.process_anchor(anchor)
    assert not held.accepted
    assert held.pending
    assert held.reason == "missing_covered_fruit"
    assert node.get_block(anchor.block_hash()) is None
    assert node.process_anchor(anchor).reason == "duplicate_pending_anchor"
    # The covered fruit's arrival connects the held anchor without redelivery.
    assert node.process_fruit(fruit)
    assert node.get_block(anchor.block_hash()) == anchor.serialize()
    assert node._pending_anchors == {}
    assert node.process_anchor(anchor).reason == "duplicate_anchor"
    node.close()


def test_expected_genesis_hash_is_enforced(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    wrong_genesis = build_genesis_artifact(
        GenesisInputs.create(
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            whitepaper_hash=bytes.fromhex("11" * 32),
            bitcoin_block_hash=bytes.fromhex("22" * 32),
            ethereum_block_hash=bytes.fromhex("33" * 32),
            founder_pubkey_hash=bytes.fromhex("44" * 32),
        )
    ).anchor
    node = TensorPowNode(
        TensorPowConfig(
            data_dir=tmp_path / "node",
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            expected_genesis_hash=genesis.block_hash(),
        ),
        pow_verifier=lambda _header, _target, _backend: True,
    )

    assert node.process_anchor(wrong_genesis).reason == "wrong_genesis"
    assert node.process_anchor(genesis)
    node.close()


def test_unpinned_genesis_hash_is_rejected(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    node = TensorPowNode(
        TensorPowConfig(data_dir=tmp_path / "node"),
        pow_verifier=lambda _header, _target, _backend: True,
    )

    assert node.process_anchor(genesis).reason == "missing_expected_genesis_hash"
    node.close()


def test_fruit_dependencies_pow_and_coinbase_limits_are_required(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(7).to_bytes(),), latest_anchor=genesis.block_hash())

    assert node.process_fruit(fruit).reason == "missing_latest_anchor"
    assert node.process_anchor(genesis)
    assert (
        node.process_fruit(_fruit((_coinbase_tx(8).to_bytes(),))).reason == "missing_latest_anchor"
    )

    bad_parent = _fruit(
        (_coinbase_tx(9).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=bytes.fromhex("ab" * 32),
    )
    assert node.process_fruit(bad_parent).reason == "missing_fruit_parent"

    too_large = Transaction.coinbase(
        (Output(MAX_SUPPLY_MATOMS, TEMPLATE_PKH, payload=bytes.fromhex("09" * 32)),)
    )
    too_large_fruit = _fruit((too_large.to_bytes(),), latest_anchor=genesis.block_hash())
    assert node.process_fruit(too_large_fruit).reason == "coinbase_too_large"
    node.close()


def test_one_pow_solution_cannot_be_replayed_with_padded_parent_bitmap(tmp_path: Path) -> None:
    """H-1 / repro R1: trailing zero bitmap bytes must not mint extra valid fruits."""

    genesis = _genesis_anchor()
    node = TensorPowNode(
        TensorPowConfig(
            data_dir=tmp_path / "node",
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            expected_genesis_hash=genesis.block_hash(),
        ),
        pow_backend="cpu",
    )
    try:
        assert node.process_anchor(genesis)
        root = _mine_fruit((_coinbase_tx(46).to_bytes(),), latest_anchor=genesis.block_hash())
        assert node.process_fruit(root).accepted
        mined = _mine_fruit(
            (_coinbase_tx(48).to_bytes(),),
            latest_anchor=genesis.block_hash(),
            parent_selected=root.block_hash(),
            timestamp_ms=2,
        )
        assert node.process_fruit(mined).accepted

        accepted_clones = 0
        for padding in (1, 2, 7, PARENT_BITMAP_MAX_BYTES):
            clone = _with_raw_parent_bitmap(mined, bytes(padding))
            assert clone != mined.serialize()
            if node.process_fruit_bytes(clone).accepted:
                accepted_clones += 1
        assert accepted_clones == 0
    finally:
        node.close()


def test_fruit_pow_preimage_binds_exact_parent_bitmap_bytes() -> None:
    base = _fruit((_coinbase_tx(47).to_bytes(),), parent_selected=bytes.fromhex("01" * 32))
    candidates = (bytes.fromhex("02" * 32),)
    selecting = FruitHeader(
        version=base.header.version,
        sig_type_supported=base.header.sig_type_supported,
        parent_selected=base.header.parent_selected,
        parent_bitmap=b"\x01",
        latest_anchor=base.header.latest_anchor,
        tx_merkle_root=base.header.tx_merkle_root,
        timestamp_ms=base.header.timestamp_ms,
        shard_id=base.header.shard_id,
        nonce=base.header.nonce,
    )

    assert pow_preimage(base.header.to_pow_header(candidates)) != pow_preimage(
        selecting.to_pow_header(candidates)
    )
    with pytest.raises(ValueError, match="minimally encoded"):
        FruitHeader(
            version=base.header.version,
            sig_type_supported=base.header.sig_type_supported,
            parent_selected=base.header.parent_selected,
            parent_bitmap=b"\x01\x00",
            latest_anchor=base.header.latest_anchor,
            tx_merkle_root=base.header.tx_merkle_root,
            timestamp_ms=base.header.timestamp_ms,
            shard_id=base.header.shard_id,
            nonce=base.header.nonce,
        )


def _mine_fruit(
    transactions: tuple[bytes, ...],
    *,
    latest_anchor: bytes,
    parent_selected: bytes = GENESIS_PARENT_HASH,
    timestamp_ms: int = 1,
) -> Fruit:
    for nonce in range(2_000):
        candidate = _fruit(
            transactions,
            latest_anchor=latest_anchor,
            parent_selected=parent_selected,
            timestamp_ms=timestamp_ms,
            nonce=nonce,
        )
        if verify_pow(candidate.header.to_pow_header(()), FRUIT_TARGET_LE, backend="cpu"):
            return candidate
    raise AssertionError("no fruit solution found in nonce budget")


def _with_raw_parent_bitmap(fruit: Fruit, bitmap: bytes) -> bytes:
    header = fruit.header
    header_bytes = b"".join(
        (
            header.version.to_bytes(2, "little"),
            header.sig_type_supported.to_bytes(2, "little"),
            header.parent_selected,
            len(bitmap).to_bytes(2, "little"),
            bitmap,
            header.latest_anchor,
            header.tx_merkle_root,
            header.timestamp_ms.to_bytes(8, "little"),
            header.shard_id.to_bytes(4, "little"),
            header.nonce.to_bytes(8, "little"),
        )
    )
    body = fruit.serialize()[2 + len(header.serialize()) :]
    return len(header_bytes).to_bytes(2, "little") + header_bytes + body


def test_pow_verifier_rejection_blocks_fruit_and_anchor(tmp_path: Path) -> None:
    genesis = _genesis_anchor()
    node = TensorPowNode(
        TensorPowConfig(
            data_dir=tmp_path / "node",
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            expected_genesis_hash=genesis.block_hash(),
        ),
        pow_verifier=lambda _header, _target, _backend: False,
    )
    fruit = _fruit((_coinbase_tx(10).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit).reason == "fruit_pow_invalid"
    node.close()

    accepting = _node(tmp_path / "accepting")
    try:
        assert accepting.process_anchor(genesis)
        assert accepting.process_fruit(fruit)
        rejecting_anchor = TensorPowNode(
            TensorPowConfig(
                data_dir=tmp_path / "rejecting-anchor",
                chain_id=GENESIS_CHAIN_ID_TESTNET,
                expected_genesis_hash=genesis.block_hash(),
            ),
            pow_verifier=lambda _header, _target, _backend: False,
        )
        try:
            rejecting_anchor.sync_from(accepting)
            assert rejecting_anchor.process_anchor(anchor).reason == "anchor_pow_invalid"
        finally:
            rejecting_anchor.close()
    finally:
        accepting.close()


def test_anchored_fee_floor_is_enforced_for_raw_transactions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shard_policy_module, "next_fee_floor", lambda _previous, _window: 100_000)
    node = _node(tmp_path / "node")
    wallet = Wallet.recover("11" * 32)
    recipient = Wallet.recover("22" * 32)
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(11).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        fee_floor_matoms_per_kb=100_000,
    )
    funded = UTXO(
        outpoint=Outpoint(bytes.fromhex("ee" * 32), 0),
        amount_matoms=10_000,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=wallet.pubkey_hash(),
        payload=wallet.pubkey_hash(),
    )
    low_fee_tx = wallet.create_signed_transaction(
        utxos=(funded,),
        recipient_address=recipient.address,
        amount_matoms=1_000,
        fee_matoms=1,
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    assert node.process_anchor(anchor)
    node.utxo_set.add(funded)
    result, mempool_result = node.process_raw_tx(low_fee_tx.to_bytes())

    assert result.reason == "below_fee_floor"
    assert mempool_result is not None
    assert mempool_result.reason == "below_fee_floor"
    node.close()


def test_anchor_cannot_commit_arbitrary_fee_floor(tmp_path: Path) -> None:
    """M-2 / repro R4: a u64::MAX floor would halt every transaction."""

    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(70).to_bytes(),), latest_anchor=genesis.block_hash())
    halting = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        fee_floor_matoms_per_kb=0xFFFFFFFFFFFFFFFF,
    )
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(fruit)
        assert node.process_anchor(halting).reason == "bad_fee_floor_entries"
        assert node.store.fee_floor(ROOT_SHARD_ID) == 0

        canonical = _canonical_anchor(
            node, (fruit.block_hash(),), parent_anchor=genesis.block_hash()
        )
        assert node.process_anchor(canonical).accepted
        assert node.store.fee_floor(ROOT_SHARD_ID) == 0
    finally:
        node.close()


def test_anchor_cannot_zero_a_fee_floor_earned_by_confirmed_fees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    node = _node(tmp_path / "node")
    payer = Wallet.recover("71" * 32)
    payee = Wallet.recover("72" * 32)
    genesis = _genesis_anchor()
    coinbase = Transaction.coinbase((Output(50_000, TEMPLATE_PKH, payload=payer.pubkey_hash()),))
    try:
        assert node.process_anchor(genesis)
        funding = _fruit((coinbase.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=71)
        assert node.process_fruit(funding)
        funding_anchor = _anchor(funding.block_hash(), parent_anchor=genesis.block_hash())
        assert node.process_anchor(funding_anchor)
        (funded,) = node.utxo_set.by_owner(payer.pubkey_hash())
        spend = payer.create_signed_transaction(
            utxos=(funded,),
            recipient_address=payee.address,
            amount_matoms=10_000,
            fee_matoms=20_000,
            current_height=funded.lockheight,
        )
        paying = _fruit(
            (_coinbase_tx(73).to_bytes(), spend.to_bytes()),
            latest_anchor=funding_anchor.block_hash(),
            parent_selected=funding.block_hash(),
            timestamp_ms=3,
            nonce=73,
        )
        assert node.process_fruit(paying).accepted
        template = node.anchor_template(funding_anchor.block_hash(), (paying.block_hash(),))
        (earned,) = template.fee_floor_entries
        assert earned.floor_matoms_per_kb > 0

        zeroed = _anchor(
            paying.block_hash(),
            parent_anchor=funding_anchor.block_hash(),
            fee_floor_matoms_per_kb=0,
            timestamp_ms=4,
            utxo_state_root=template.utxo_state_root,
        )
        assert node.process_anchor(zeroed).reason == "bad_fee_floor_entries"
        canonical = _canonical_anchor(
            node, (paying.block_hash(),), parent_anchor=funding_anchor.block_hash(), timestamp_ms=4
        )
        assert node.process_anchor(canonical).accepted
        assert node.store.fee_floor(ROOT_SHARD_ID) == earned.floor_matoms_per_kb
    finally:
        node.close()


def test_anchor_cannot_reshape_shard_tree_without_sustained_load(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(74).to_bytes(),), latest_anchor=genesis.block_hash())
    split_tree = ShardTree(child_shard_ids(ROOT_SHARD_ID))
    fee_entries = tuple(FeeFloorEntry(shard_id, 0) for shard_id in split_tree.leaf_shard_ids)
    covered = (fruit.block_hash(),)
    header = AnchorHeader(
        version=FORMAT_EPOCH,
        parent_anchor=genesis.block_hash(),
        fruit_set_root=fruit_set_root(covered),
        parent_candidate_root=parent_candidate_root(covered),
        shard_tree_state_root=split_tree.state_root(),
        fee_floor_set_root=fee_floor_set_root(fee_entries),
        anchor_reward_root=anchor_reward_root(()),
        timestamp_ms=2,
        nonce=3,
    )
    reshaping = Anchor(
        header=header,
        covered_fruit_hashes=covered,
        parent_candidate_hashes=covered,
        shard_tree_bytes=split_tree.serialize(),
        fee_floor_entries=fee_entries,
    )
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(fruit)
        assert node.process_anchor(reshaping).reason == "bad_shard_tree"
        assert node.shard_tree == ShardTree()
    finally:
        node.close()


def test_anchor_commits_parent_post_state_utxo_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-9: the UTXO root is committed in the PoW-bound anchor header and checked."""

    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    first = _fruit((_coinbase_tx(75).to_bytes(),), latest_anchor=genesis.block_hash())
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(first)
        first_anchor = _canonical_anchor(
            node, (first.block_hash(),), parent_anchor=genesis.block_hash()
        )
        assert first_anchor.header.utxo_state_root == EMPTY_UTXO_ROOT
        assert node.process_anchor(first_anchor)
        post_state_root = node.utxo_set.merkle_root()
        assert post_state_root != EMPTY_UTXO_ROOT

        second = _fruit(
            (_coinbase_tx(76).to_bytes(),),
            latest_anchor=first_anchor.block_hash(),
            parent_selected=first.block_hash(),
            timestamp_ms=3,
            nonce=76,
        )
        assert node.process_fruit(second)
        template = node.anchor_template(first_anchor.block_hash(), (second.block_hash(),))
        assert template.utxo_state_root == post_state_root

        lying = _anchor_many(
            (second.block_hash(),),
            parent_anchor=first_anchor.block_hash(),
            parent_candidate_hashes=template.parent_candidate_hashes,
            timestamp_ms=4,
            utxo_state_root=bytes([9]) * HASH_LEN_BYTES,
        )
        assert node.process_anchor(lying).reason == "bad_utxo_state_root"
        honest = _canonical_anchor(
            node, (second.block_hash(),), parent_anchor=first_anchor.block_hash(), timestamp_ms=4
        )
        assert node.process_anchor(honest).accepted
        assert pow_preimage(lying.header.to_pow_header()) != pow_preimage(
            honest.header.to_pow_header()
        )
    finally:
        node.close()


def test_genesis_anchor_must_commit_empty_utxo_root() -> None:
    genesis = _genesis_anchor()
    assert genesis.header.utxo_state_root == EMPTY_UTXO_ROOT
    forged_header = AnchorHeader(
        version=genesis.header.version,
        parent_anchor=genesis.header.parent_anchor,
        fruit_set_root=genesis.header.fruit_set_root,
        parent_candidate_root=genesis.header.parent_candidate_root,
        shard_tree_state_root=genesis.header.shard_tree_state_root,
        fee_floor_set_root=genesis.header.fee_floor_set_root,
        anchor_reward_root=genesis.header.anchor_reward_root,
        timestamp_ms=genesis.header.timestamp_ms,
        nonce=genesis.header.nonce,
        utxo_state_root=bytes([1]) * HASH_LEN_BYTES,
    )
    with pytest.raises(ValueError, match="empty UTXO root"):
        Anchor(
            header=forged_header,
            covered_fruit_hashes=(),
            parent_candidate_hashes=(),
            shard_tree_bytes=genesis.shard_tree_bytes,
            fee_floor_entries=genesis.fee_floor_entries,
            genesis_commitment=genesis.genesis_commitment,
        )


def test_anchor_reward_outputs_are_committed_and_claimed(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(14).to_bytes(),), latest_anchor=genesis.block_hash())
    reward_output = Output(1, TEMPLATE_PKH, payload=bytes.fromhex("14" * 32))
    anchor = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        anchor_reward_outputs=(reward_output,),
    )
    reward_outpoint = Outpoint(hash_bytes(b"anchorreward:" + anchor.block_hash()), 0)

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    assert node.process_anchor(anchor)
    assert node.utxo_set.get(reward_outpoint) is not None
    node.close()


def test_anchor_reward_overclaim_is_rejected(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(15).to_bytes(),), latest_anchor=genesis.block_hash())
    interval_subsidy = interval_subsidy_matoms(1)
    _fruit_pool, anchor_pool = reward_pools(
        fruit_count=1,
        interval_subsidy=interval_subsidy,
        anchor_target=ANCHOR_INITIAL_TARGET_LE,
    )
    reward_output = Output(anchor_pool + 1, TEMPLATE_PKH, payload=bytes.fromhex("15" * 32))
    anchor = _anchor(
        fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        anchor_reward_outputs=(reward_output,),
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    assert node.process_anchor(anchor).reason == "anchor_reward_too_large"
    node.close()


def test_identical_coinbases_get_distinct_fruit_bound_outpoints(tmp_path: Path) -> None:
    """H-2: identical coinbases no longer collide, so neither can grief the other."""

    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    coinbase = _coinbase_tx(16)
    first = _fruit(
        (coinbase.to_bytes(),),
        latest_anchor=genesis.block_hash(),
        timestamp_ms=1,
        nonce=16,
    )
    second = _fruit(
        (coinbase.to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=first.block_hash(),
        timestamp_ms=2,
        nonce=17,
    )
    anchor = _anchor_many(
        (first.block_hash(), second.block_hash()),
        parent_anchor=genesis.block_hash(),
        parent_candidate_hashes=(second.block_hash(),),
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(first)
    assert node.process_fruit(second)
    assert node.process_anchor(anchor).accepted
    assert _coinbase_outpoint(first) != _coinbase_outpoint(second)
    assert node.utxo_set.get(_coinbase_outpoint(first)) is not None
    assert node.utxo_set.get(_coinbase_outpoint(second)) is not None
    assert node.utxo_set.get(Outpoint(coinbase.tx_id(), 0)) is None
    node.close()


def test_spend_of_coinbase_cannot_be_replayed_after_identical_coinbase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H-2: a recreated identical coinbase must not revive an already-signed spend."""

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    node = _node(tmp_path / "node")
    miner = Wallet.recover("57" * 32)
    victim = Wallet.recover("58" * 32)
    genesis = _genesis_anchor()
    reused = Transaction.coinbase((Output(10_000, TEMPLATE_PKH, payload=miner.pubkey_hash()),))
    try:
        assert node.process_anchor(genesis)
        first = _fruit((reused.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=60)
        assert node.process_fruit(first)
        first_anchor = _anchor(first.block_hash(), parent_anchor=genesis.block_hash())
        assert node.process_anchor(first_anchor)

        (coinbase_utxo,) = node.utxo_set.by_owner(miner.pubkey_hash())
        spend = miner.create_signed_transaction(
            utxos=(coinbase_utxo,),
            recipient_address=victim.address,
            amount_matoms=9_000,
            fee_matoms=1_000,
            current_height=coinbase_utxo.lockheight,
        )
        spending = _fruit(
            (_coinbase_tx(61).to_bytes(), spend.to_bytes()),
            latest_anchor=first_anchor.block_hash(),
            parent_selected=first.block_hash(),
            timestamp_ms=3,
            nonce=61,
        )
        assert node.process_fruit(spending).accepted
        spending_anchor = _canonical_anchor(
            node, (spending.block_hash(),), parent_anchor=first_anchor.block_hash(), timestamp_ms=4
        )
        assert node.process_anchor(spending_anchor).accepted
        assert len(node.utxo_set.by_owner(victim.pubkey_hash())) == 1

        recreated = _fruit(
            (reused.to_bytes(),),
            latest_anchor=spending_anchor.block_hash(),
            parent_selected=spending.block_hash(),
            timestamp_ms=5,
            nonce=62,
        )
        assert node.process_fruit(recreated).accepted
        recreated_anchor = _canonical_anchor(
            node,
            (recreated.block_hash(),),
            parent_anchor=spending_anchor.block_hash(),
            timestamp_ms=6,
        )
        assert node.process_anchor(recreated_anchor).accepted

        replay = _fruit(
            (_coinbase_tx(63).to_bytes(), spend.to_bytes()),
            latest_anchor=recreated_anchor.block_hash(),
            parent_selected=recreated.block_hash(),
            timestamp_ms=7,
            nonce=63,
        )
        # The replayed spend is already confirmed on the named branch, so it is inert at
        # fruit admission exactly as at anchor application: the victim is paid once.
        assert node.process_fruit(replay).accepted
        replay_anchor = _canonical_anchor(
            node,
            (replay.block_hash(),),
            parent_anchor=recreated_anchor.block_hash(),
            timestamp_ms=8,
        )
        assert node.process_anchor(replay_anchor).accepted
        assert len(node.utxo_set.by_owner(victim.pubkey_hash())) == 1
    finally:
        node.close()


def test_coinbase_matures_at_covering_anchor_height(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 2)
    node = _node(tmp_path / "node")
    wallet = Wallet.recover("55" * 32)
    funder = Wallet.recover("77" * 32)
    recipient = Wallet.recover("66" * 32)
    genesis = _genesis_anchor()
    coinbase = Transaction.coinbase((Output(10_000, TEMPLATE_PKH, payload=wallet.pubkey_hash()),))

    assert node.process_anchor(genesis)
    parent_anchor = genesis.block_hash()
    parent_fruit = GENESIS_PARENT_HASH
    first_fruit = _fruit(
        (coinbase.to_bytes(),),
        latest_anchor=parent_anchor,
        parent_selected=parent_fruit,
        timestamp_ms=1_000,
        nonce=41,
    )
    first_anchor = _anchor(
        first_fruit.block_hash(),
        parent_anchor=parent_anchor,
        anchor_reward_outputs=(Output(10_000, TEMPLATE_PKH, payload=funder.pubkey_hash()),),
        timestamp_ms=1_500,
    )
    assert node.process_fruit(first_fruit).accepted
    assert node.process_anchor(first_anchor).accepted

    coinbase_outpoint = _coinbase_outpoint(first_fruit)
    coinbase_utxo = node.utxo_set.get(coinbase_outpoint)
    assert coinbase_utxo is not None
    assert coinbase_utxo.lockheight == coinbase_maturity_height(1)

    parent_anchor = first_anchor.block_hash()
    parent_fruit = first_fruit.block_hash()
    spend = wallet.create_signed_transaction(
        utxos=(coinbase_utxo,),
        recipient_address=recipient.address,
        amount_matoms=9_000,
        fee_matoms=1_000,
        current_height=coinbase_utxo.lockheight,
    )
    early_fruit = _fruit(
        (_coinbase_tx(101).to_bytes(), spend.to_bytes()),
        latest_anchor=parent_anchor,
        parent_selected=parent_fruit,
        timestamp_ms=2_000,
        nonce=101,
    )
    assert node.process_fruit(early_fruit).reason == "script_failed"

    funder_utxos = node.utxo_set.by_owner(funder.pubkey_hash())
    assert len(funder_utxos) == 1
    assert funder_utxos[0].lockheight == coinbase_maturity_height(1)
    filler_fruit = _fruit(
        (_coinbase_tx(102).to_bytes(),),
        latest_anchor=parent_anchor,
        parent_selected=parent_fruit,
        timestamp_ms=3_000,
        nonce=102,
    )
    assert node.process_fruit(filler_fruit).accepted
    filler_anchor = _canonical_anchor(
        node,
        (filler_fruit.block_hash(),),
        parent_anchor=parent_anchor,
        timestamp_ms=3_500,
    )
    assert node.process_anchor(filler_anchor).accepted
    parent_anchor = filler_anchor.block_hash()
    parent_fruit = filler_fruit.block_hash()

    boundary_fruit = _fruit(
        (_coinbase_tx(103).to_bytes(), spend.to_bytes()),
        latest_anchor=parent_anchor,
        parent_selected=parent_fruit,
        timestamp_ms=4_000,
        nonce=103,
    )
    assert node.process_fruit(boundary_fruit).accepted
    boundary_anchor = _canonical_anchor(
        node,
        (boundary_fruit.block_hash(),),
        parent_anchor=parent_anchor,
        timestamp_ms=4_500,
    )
    assert node.process_anchor(boundary_anchor).accepted
    assert node.utxo_set.get(coinbase_outpoint) is None
    node.close()


def test_fruit_inclusion_enforces_transaction_locks(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    wallet = Wallet.recover("55" * 32)
    recipient = Wallet.recover("66" * 32)
    genesis = _genesis_anchor()
    funded = UTXO(
        outpoint=Outpoint(bytes.fromhex("55" * 32), 0),
        amount_matoms=10_000,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=wallet.pubkey_hash(),
        payload=wallet.pubkey_hash(),
    )
    locked = wallet.create_signed_transaction(
        utxos=(funded,),
        recipient_address=recipient.address,
        amount_matoms=1_000,
        fee_matoms=100,
        locktime_ms=10_000,
    )
    fruit = _fruit(
        (_coinbase_tx(18).to_bytes(), locked.to_bytes()),
        latest_anchor=genesis.block_hash(),
        timestamp_ms=1,
        nonce=18,
    )

    assert node.process_anchor(genesis)
    node.store.put_utxo(funded)
    node.utxo_set.add(funded)
    assert node.process_fruit(fruit).reason == "tx_lock_unmatured"
    node.close()


def test_fruit_timestamps_reject_future_and_parent_time_regressions(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    future = _fruit(
        (_coinbase_tx(19).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        timestamp_ms=10**15,
        nonce=19,
    )
    parent = _fruit(
        (_coinbase_tx(20).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        timestamp_ms=10,
        nonce=20,
    )
    child = _fruit(
        (_coinbase_tx(21).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=parent.block_hash(),
        timestamp_ms=10,
        nonce=21,
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(future).reason == "fruit_time_too_new"
    assert node.process_fruit(parent)
    assert node.process_fruit(child).reason == "fruit_time_not_after_parent"
    node.close()


def test_anchor_timestamp_rejects_median_time_past_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node(tmp_path / "node")
    covered_fruit_hash = bytes.fromhex("77" * HASH_LEN_BYTES)
    history_hashes = tuple(index.to_bytes(HASH_LEN_BYTES, "little") for index in range(1, 12))
    timestamps = (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 1)
    history = tuple(
        AnchorRecord(
            anchor_hash=history_hashes[index],
            parent_anchor=GENESIS_PARENT_HASH if index == 0 else history_hashes[index - 1],
            timestamp_ms=timestamps[index],
            target=ANCHOR_INITIAL_TARGET_LE,
        )
        for index in range(len(history_hashes))
    )
    anchor = _anchor_many(
        (covered_fruit_hash,),
        parent_anchor=history[-1].anchor_hash,
        parent_candidate_hashes=(covered_fruit_hash,),
        timestamp_ms=2,
    )
    dummy_fruit = _fruit((_coinbase_tx(31).to_bytes(),), latest_anchor=history[-1].anchor_hash)

    monkeypatch.setattr(
        node,
        "_anchor_history",
        lambda _tip_hash, *, limit=None, include_pending=False: history,
    )
    monkeypatch.setattr(node, "_load_fruit", lambda _fruit_hash: dummy_fruit)

    assert node._validate_anchor_dependencies(anchor) == "anchor_time_too_old"
    node.close()


def test_anchor_parent_candidates_must_match_canonical_frontier(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(22).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor_many(
        (fruit.block_hash(),),
        parent_anchor=genesis.block_hash(),
        parent_candidate_hashes=(),
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    assert node.process_anchor(anchor).reason == "bad_parent_candidate_order"
    node.close()


def test_anchor_validity_does_not_depend_on_locally_held_extra_fruits(tmp_path: Path) -> None:
    """C-1 / repro R3: an anchor is valid or invalid identically on every node."""

    genesis = _genesis_anchor()
    shared = _fruit((_coinbase_tx(40).to_bytes(),), latest_anchor=genesis.block_hash())
    extra = _fruit(
        (_coinbase_tx(41).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=shared.block_hash(),
        timestamp_ms=2,
        nonce=41,
    )
    anchor = _anchor(shared.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=3)

    node_a = _node(tmp_path / "a")
    node_b = _node(tmp_path / "b")
    try:
        for node in (node_a, node_b):
            assert node.process_anchor(genesis)
            assert node.process_fruit(shared)
        assert node_b.process_fruit(extra)

        result_a = node_a.process_anchor(anchor)
        result_b = node_b.process_anchor(anchor)

        assert result_a.accepted, result_a.reason
        assert result_b.accepted, result_b.reason
        assert node_a.utxo_set.merkle_root() == node_b.utxo_set.merkle_root()
    finally:
        node_a.close()
        node_b.close()


def test_parent_candidates_are_frontier_of_covered_past_across_anchors(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    root = _fruit((_coinbase_tx(42).to_bytes(),), latest_anchor=genesis.block_hash())
    first_anchor = _anchor(root.block_hash(), parent_anchor=genesis.block_hash(), timestamp_ms=2)
    left = _fruit(
        (_coinbase_tx(43).to_bytes(),),
        latest_anchor=first_anchor.block_hash(),
        parent_selected=root.block_hash(),
        timestamp_ms=3,
        nonce=43,
    )
    right = _fruit(
        (_coinbase_tx(44).to_bytes(),),
        latest_anchor=first_anchor.block_hash(),
        parent_selected=root.block_hash(),
        timestamp_ms=4,
        nonce=44,
    )
    uncovered = _fruit(
        (_coinbase_tx(45).to_bytes(),),
        latest_anchor=first_anchor.block_hash(),
        parent_selected=left.block_hash(),
        timestamp_ms=5,
        nonce=45,
    )
    try:
        assert node.process_anchor(genesis)
        assert node.process_fruit(root)
        assert node.process_anchor(first_anchor)
        assert node.process_fruit(left)
        assert node.process_fruit(right)
        assert node.process_fruit(uncovered)

        template = node.anchor_template(
            first_anchor.block_hash(),
            (left.block_hash(), right.block_hash()),
        )
        assert set(template.parent_candidate_hashes) == {left.block_hash(), right.block_hash()}
        assert uncovered.block_hash() not in template.parent_candidate_hashes
        assert template.parent_candidate_hashes == tuple(sorted(template.parent_candidate_hashes))

        local_frontier_anchor = _anchor_many(
            (left.block_hash(), right.block_hash()),
            parent_anchor=first_anchor.block_hash(),
            parent_candidate_hashes=(uncovered.block_hash(), right.block_hash()),
            timestamp_ms=6,
        )
        assert node.process_anchor(local_frontier_anchor).reason == "bad_parent_candidate_order"

        second_anchor = _anchor_many(
            (left.block_hash(), right.block_hash()),
            parent_anchor=first_anchor.block_hash(),
            parent_candidate_hashes=template.parent_candidate_hashes,
            timestamp_ms=6,
            utxo_state_root=template.utxo_state_root,
        )
        assert node.process_anchor(second_anchor).accepted

        # Only ``right`` stays on the frontier once ``uncovered`` (child of ``left``) is covered.
        third = node.anchor_template(second_anchor.block_hash(), (uncovered.block_hash(),))
        assert set(third.parent_candidate_hashes) == {right.block_hash(), uncovered.block_hash()}
    finally:
        node.close()


def test_competing_anchor_height_comes_from_parent_chain(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    first_fruit = _fruit((_coinbase_tx(24).to_bytes(),), latest_anchor=genesis.block_hash())
    first_anchor = _anchor(first_fruit.block_hash(), parent_anchor=genesis.block_hash())
    sibling_fruit = _fruit(
        (_coinbase_tx(25).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=first_fruit.block_hash(),
        timestamp_ms=2,
        nonce=25,
    )
    sibling_anchor = _anchor(
        sibling_fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        timestamp_ms=3,
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(first_fruit)
    assert node.process_anchor(first_anchor)
    assert node.process_fruit(sibling_fruit)
    assert node.process_anchor(sibling_anchor)

    first_meta = node._anchor_meta(first_anchor.block_hash())
    sibling_meta = node._anchor_meta(sibling_anchor.block_hash())
    assert first_meta is not None
    assert sibling_meta is not None
    assert first_meta.height == 1
    assert sibling_meta.height == 1
    node.close()


def test_anchor_history_and_rebuild_use_stored_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(29).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    assert node.process_anchor(anchor)

    def fail_next_anchor_target(_history: object) -> bytes:
        raise AssertionError("next_anchor_target should not be called for stored metadata")

    monkeypatch.setattr(node_module, "next_anchor_target", fail_next_anchor_target)

    history = node._anchor_history(anchor.block_hash())
    branch_state = node._rebuild_anchor_branch_state(anchor.block_hash())
    anchor_meta = node._anchor_meta(anchor.block_hash())

    assert history is not None
    assert [record.anchor_hash for record in history] == [
        genesis.block_hash(),
        anchor.block_hash(),
    ]
    assert anchor_meta is not None
    assert history[-1].target == anchor_meta.target
    assert branch_state is not None
    assert branch_state.height == anchor_meta.height
    node.close()


def test_fruit_dag_cache_is_updated_incrementally(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    first = _fruit((_coinbase_tx(30).to_bytes(),), latest_anchor=genesis.block_hash())
    second = _fruit(
        (_coinbase_tx(31).to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=first.block_hash(),
        timestamp_ms=2,
        nonce=31,
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(first)
    first_dag = node._fruit_dag()
    cached_dag = node._fruit_dag()

    assert first_dag is not None
    assert cached_dag is first_dag

    assert node.process_fruit(second)
    refreshed_dag = node._fruit_dag()

    assert refreshed_dag is first_dag
    assert refreshed_dag.has_block(second.block_hash())
    node._invalidate_fruit_dag_cache()
    rebuilt = node._fruit_dag()
    assert rebuilt is not None
    assert rebuilt.ghostdag_metadata(DYNAMIC_K_MIN) == refreshed_dag.ghostdag_metadata(
        DYNAMIC_K_MIN
    )
    node.close()


def test_node_ghostdag_k_is_fixed_to_protocol_minimum(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")

    assert node._ghostdag_k() == DYNAMIC_K_MIN
    node.close()


def test_higher_work_side_branch_reorgs_active_utxo_state(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    old_coinbase = _coinbase_tx(26)
    old_fruit = _fruit((old_coinbase.to_bytes(),), latest_anchor=genesis.block_hash())
    old_anchor = _anchor(old_fruit.block_hash(), parent_anchor=genesis.block_hash())
    side_coinbase = _coinbase_tx(27)
    side_fruit = _fruit(
        (side_coinbase.to_bytes(),),
        latest_anchor=genesis.block_hash(),
        parent_selected=old_fruit.block_hash(),
        timestamp_ms=2,
        nonce=27,
    )
    side_anchor = _anchor(
        side_fruit.block_hash(),
        parent_anchor=genesis.block_hash(),
        timestamp_ms=3,
    )
    side_child_coinbase = _coinbase_tx(28)
    side_child_fruit = _fruit(
        (side_child_coinbase.to_bytes(),),
        latest_anchor=side_anchor.block_hash(),
        parent_selected=side_fruit.block_hash(),
        timestamp_ms=4,
        nonce=28,
    )

    assert node.process_anchor(genesis)
    assert node.process_fruit(old_fruit)
    assert node.process_anchor(old_anchor)
    assert node.utxo_set.get(_coinbase_outpoint(old_fruit)) is not None

    assert node.process_fruit(side_fruit)
    assert node.process_anchor(side_anchor)
    assert node.process_fruit(side_child_fruit)
    side_child_anchor = _canonical_anchor(
        node,
        (side_child_fruit.block_hash(),),
        parent_anchor=side_anchor.block_hash(),
        timestamp_ms=5,
    )
    assert node.process_anchor(side_child_anchor)

    assert node._anchor_height() == 2
    assert node.utxo_set.get(_coinbase_outpoint(old_fruit)) is None
    assert node.utxo_set.get(_coinbase_outpoint(side_fruit)) is not None
    assert node.utxo_set.get(_coinbase_outpoint(side_child_fruit)) is not None
    node.close()


def test_node_finality_comes_from_accepted_dag_and_anchors(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(23).to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert node.get_finality(fruit.block_hash())["seen"] is False
    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    assert node.process_anchor(anchor)

    finality = node.get_finality(fruit.block_hash())
    assert finality["seen"] is True
    assert finality["tier"] == "AnchorSecured"
    assert finality["anchor_depth"] == 1
    assert "AnchorSecured" in finality["satisfied_tiers"]
    node.close()


def test_sync_deletes_stale_state(tmp_path: Path) -> None:
    source = _node(tmp_path / "source")
    target = _node(tmp_path / "target")
    extra = UTXO(
        outpoint=Outpoint(bytes.fromhex("ef" * 32), 0),
        amount_matoms=10,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=bytes.fromhex("01" * 32),
        payload=bytes.fromhex("01" * 32),
    )
    try:
        target.store.put_utxo(extra)
        target.utxo_set.add(extra)

        target.sync_from(source)

        assert target.store.get_utxo(extra.outpoint) is None
        assert target.utxo_set.get(extra.outpoint) is None
    finally:
        source.close()
        target.close()


def test_fruit_persistence_failure_does_not_mutate_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    fruit = _fruit((_coinbase_tx(12).to_bytes(),), latest_anchor=genesis.block_hash())

    assert node.process_anchor(genesis)
    before_status = node.status()

    def fail_write(_batch: object) -> None:
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(node.store, "write_batch", fail_write)

    with pytest.raises(RuntimeError, match="simulated"):
        node.process_fruit(fruit)
    assert node.status() == before_status
    assert node.get_block(fruit.block_hash()) is None
    node.close()


def test_anchor_persistence_failure_does_not_mutate_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    tx = _coinbase_tx(13)
    fruit = _fruit((tx.to_bytes(),), latest_anchor=genesis.block_hash())
    anchor = _anchor(fruit.block_hash(), parent_anchor=genesis.block_hash())

    assert node.process_anchor(genesis)
    assert node.process_fruit(fruit)
    before_status = node.status()

    def fail_write(_batch: object) -> None:
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(node.store, "write_batch", fail_write)

    with pytest.raises(RuntimeError, match="simulated"):
        node.process_anchor(anchor)
    assert node.status() == before_status
    assert node.get_block(anchor.block_hash()) is None
    assert node.utxo_set.get(_coinbase_outpoint(fruit)) is None
    node.close()


def test_raw_tx_persistence_failure_does_not_mutate_mempool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node(tmp_path / "node")
    wallet = Wallet.recover("33" * 32)
    recipient = Wallet.recover("44" * 32)
    funded = UTXO(
        outpoint=Outpoint(bytes.fromhex("ed" * 32), 0),
        amount_matoms=10_000,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=wallet.pubkey_hash(),
        payload=wallet.pubkey_hash(),
    )
    spend = wallet.create_signed_transaction(
        utxos=(funded,),
        recipient_address=recipient.address,
        amount_matoms=1_000,
        fee_matoms=1,
    )
    node.utxo_set.add(funded)
    before_status = node.status()

    def fail_put(_tx: object) -> None:
        raise RuntimeError("simulated put failure")

    monkeypatch.setattr(node.store, "put_mempool_tx", fail_put)

    with pytest.raises(RuntimeError, match="simulated"):
        node.process_raw_tx(spend.to_bytes())
    assert node.status() == before_status
    assert node.get_tx(spend.tx_id()) is None
    node.close()


def test_rebuild_mempool_prunes_persisted_invalid_rows(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    wallet = Wallet.recover("33" * 32)
    recipient = Wallet.recover("44" * 32)
    funded = UTXO(
        outpoint=Outpoint(bytes.fromhex("fc" * 32), 0),
        amount_matoms=10_000,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=wallet.pubkey_hash(),
        payload=wallet.pubkey_hash(),
    )
    spend = wallet.create_signed_transaction(
        utxos=(funded,),
        recipient_address=recipient.address,
        amount_matoms=1_000,
        fee_matoms=1,
    )

    node.utxo_set.add(funded)
    accepted, add_result = node.process_raw_tx(spend.to_bytes())
    assert accepted.accepted
    assert add_result is not None and add_result.accepted
    assert node.store.get(COLUMN_MEMPOOL, spend.tx_id()) is not None

    node.utxo_set.remove(funded.outpoint)
    node.mempool = node._rebuild_mempool(node.store.mempool_txs())

    assert node.get_tx(spend.tx_id()) is None
    assert node.store.get(COLUMN_MEMPOOL, spend.tx_id()) is None
    node.close()


def _coinbase_outpoint(fruit: Fruit, index: int = 0) -> Outpoint:
    return Outpoint(fruit_coinbase_outpoint_tx_id(fruit.block_hash()), index)


def _coinbase_tx(seed: int) -> Transaction:
    return Transaction.coinbase(
        (
            Output(
                amount_matoms=seed,
                template_id=TEMPLATE_PKH,
                payload=bytes([seed]) * HASH_LEN_BYTES,
            ),
        )
    )


def _node(data_dir: Path) -> TensorPowNode:
    genesis = _genesis_anchor()
    return TensorPowNode(
        TensorPowConfig(
            data_dir=data_dir,
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            expected_genesis_hash=genesis.block_hash(),
        ),
        pow_verifier=lambda _header, _target, _backend: True,
    )


def _fruit(
    transactions: tuple[bytes, ...],
    *,
    latest_anchor: bytes = bytes(HASH_LEN_BYTES),
    parent_selected: bytes = bytes(HASH_LEN_BYTES),
    timestamp_ms: int = 1,
    nonce: int = 2,
) -> Fruit:
    header = FruitHeader(
        version=FORMAT_EPOCH,
        sig_type_supported=SIG_TYPE_ML_DSA_65_BIT,
        parent_selected=parent_selected,
        parent_bitmap=b"",
        latest_anchor=latest_anchor,
        tx_merkle_root=tx_merkle_root(transactions),
        timestamp_ms=timestamp_ms,
        shard_id=ROOT_SHARD_ID,
        nonce=nonce,
    )
    return Fruit(header=header, transactions=transactions)


def _anchor(
    covered_fruit_hash: bytes,
    *,
    parent_anchor: bytes,
    fee_floor_matoms_per_kb: int = 0,
    anchor_reward_outputs: tuple[Output, ...] = (),
    timestamp_ms: int = 2,
    utxo_state_root: bytes = EMPTY_UTXO_ROOT,
) -> Anchor:
    return _anchor_many(
        (covered_fruit_hash,),
        parent_anchor=parent_anchor,
        parent_candidate_hashes=(covered_fruit_hash,),
        fee_floor_matoms_per_kb=fee_floor_matoms_per_kb,
        anchor_reward_outputs=anchor_reward_outputs,
        timestamp_ms=timestamp_ms,
        utxo_state_root=utxo_state_root,
    )


def _anchor_many(
    covered_fruit_hashes: tuple[bytes, ...],
    *,
    parent_anchor: bytes,
    parent_candidate_hashes: tuple[bytes, ...],
    fee_floor_matoms_per_kb: int = 0,
    anchor_reward_outputs: tuple[Output, ...] = (),
    timestamp_ms: int = 2,
    utxo_state_root: bytes = EMPTY_UTXO_ROOT,
) -> Anchor:
    tree = ShardTree()
    fee_entries = (FeeFloorEntry(ROOT_SHARD_ID, fee_floor_matoms_per_kb),)
    covered = tuple(sorted(covered_fruit_hashes))
    header = AnchorHeader(
        version=FORMAT_EPOCH,
        parent_anchor=parent_anchor,
        fruit_set_root=fruit_set_root(covered),
        parent_candidate_root=parent_candidate_root(parent_candidate_hashes),
        shard_tree_state_root=tree.state_root(),
        fee_floor_set_root=fee_floor_set_root(fee_entries),
        anchor_reward_root=anchor_reward_root(anchor_reward_outputs),
        timestamp_ms=timestamp_ms,
        nonce=3,
        utxo_state_root=utxo_state_root,
    )
    return Anchor(
        header=header,
        covered_fruit_hashes=covered,
        parent_candidate_hashes=parent_candidate_hashes,
        shard_tree_bytes=tree.serialize(),
        fee_floor_entries=fee_entries,
        anchor_reward_outputs=anchor_reward_outputs,
    )


def _canonical_anchor(
    node: TensorPowNode,
    covered_fruit_hashes: tuple[bytes, ...],
    *,
    parent_anchor: bytes,
    anchor_reward_outputs: tuple[Output, ...] = (),
    timestamp_ms: int = 2,
) -> Anchor:
    template = node.anchor_template(parent_anchor, covered_fruit_hashes)
    header = AnchorHeader(
        version=FORMAT_EPOCH,
        parent_anchor=parent_anchor,
        fruit_set_root=fruit_set_root(template.covered_fruit_hashes),
        parent_candidate_root=parent_candidate_root(template.parent_candidate_hashes),
        shard_tree_state_root=ShardTree.deserialize(template.shard_tree_bytes).state_root(),
        fee_floor_set_root=fee_floor_set_root(template.fee_floor_entries),
        anchor_reward_root=anchor_reward_root(anchor_reward_outputs),
        timestamp_ms=timestamp_ms,
        nonce=3,
        utxo_state_root=template.utxo_state_root,
    )
    return Anchor(
        header=header,
        covered_fruit_hashes=template.covered_fruit_hashes,
        parent_candidate_hashes=template.parent_candidate_hashes,
        shard_tree_bytes=template.shard_tree_bytes,
        fee_floor_entries=template.fee_floor_entries,
        anchor_reward_outputs=anchor_reward_outputs,
    )


def _genesis_anchor() -> Anchor:
    return build_genesis_artifact(
        GenesisInputs.create(
            chain_id=GENESIS_CHAIN_ID_TESTNET,
            whitepaper_hash=bytes.fromhex("aa" * 32),
            bitcoin_block_hash=bytes.fromhex("bb" * 32),
            ethereum_block_hash=bytes.fromhex("cc" * 32),
            founder_pubkey_hash=bytes.fromhex("dd" * 32),
        )
    ).anchor


def test_peer_key_is_created_and_kept_owner_only(tmp_path: Path) -> None:
    """L-2: the libp2p private key is never world-readable."""

    import os
    import stat

    key_path = tmp_path / "keys" / "peer.key"
    previous_umask = os.umask(0o022)
    try:
        identity = node_module._load_or_create_identity(key_path)
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600

    key_path.chmod(0o644)
    reloaded = node_module._load_or_create_identity(key_path)
    assert reloaded.private_key_bytes == identity.private_key_bytes
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600


def test_anchor_reward_outputs_mature_like_coinbases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L-8: anchor rewards are not spendable before COINBASE_MATURITY_ANCHORS."""

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 2)
    node = _node(tmp_path / "node")
    miner = Wallet.recover("91" * 32)
    payee = Wallet.recover("92" * 32)
    genesis = _genesis_anchor()
    try:
        assert node.process_anchor(genesis)
        first = _fruit((_coinbase_tx(93).to_bytes(),), latest_anchor=genesis.block_hash())
        assert node.process_fruit(first)
        rewarded = _canonical_anchor(
            node,
            (first.block_hash(),),
            parent_anchor=genesis.block_hash(),
            anchor_reward_outputs=(Output(5_000, TEMPLATE_PKH, payload=miner.pubkey_hash()),),
        )
        assert node.process_anchor(rewarded)
        (reward,) = node.utxo_set.by_owner(miner.pubkey_hash())
        assert reward.lockheight == coinbase_maturity_height(1)

        spend = miner.create_signed_transaction(
            utxos=(reward,),
            recipient_address=payee.address,
            amount_matoms=4_000,
            fee_matoms=1_000,
            current_height=reward.lockheight,
        )
        early = _fruit(
            (_coinbase_tx(94).to_bytes(), spend.to_bytes()),
            latest_anchor=rewarded.block_hash(),
            parent_selected=first.block_hash(),
            timestamp_ms=3,
            nonce=94,
        )
        assert node.process_fruit(early).reason == "script_failed"
        assert node.process_raw_tx(spend.to_bytes())[0].reason == "script_failed"
    finally:
        node.close()


def test_mempool_admission_uses_the_next_covering_height_and_wall_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L-8: mempool admission no longer runs with height 0 and time 0 (fail-closed)."""

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    node = _node(tmp_path / "node")
    owner = Wallet.recover("95" * 32)
    payee = Wallet.recover("96" * 32)
    genesis = _genesis_anchor()
    coinbase = Transaction.coinbase((Output(20_000, TEMPLATE_PKH, payload=owner.pubkey_hash()),))
    try:
        assert node.process_anchor(genesis)
        funding = _fruit((coinbase.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=95)
        assert node.process_fruit(funding)
        assert node.process_anchor(
            _canonical_anchor(node, (funding.block_hash(),), parent_anchor=genesis.block_hash())
        )
        (matured,) = node.utxo_set.by_owner(owner.pubkey_hash())
        assert matured.lockheight == node._anchor_height() + 1

        spend = owner.create_signed_transaction(
            utxos=(matured,),
            recipient_address=payee.address,
            amount_matoms=10_000,
            fee_matoms=1_000,
            current_height=matured.lockheight,
            locktime_ms=1_000,
        )
        result, add_result = node.process_raw_tx(spend.to_bytes())
        assert result.accepted, result.reason
        assert add_result is not None and add_result.accepted
        assert node.get_tx(spend.tx_id()) is not None
    finally:
        node.close()


def test_data_dir_from_other_consensus_rules_is_refused(tmp_path: Path) -> None:
    from tensorpow.storage import COLUMN_BODIES, COLUMN_DAG, RocksDBStore

    fresh = _node(tmp_path / "fresh")
    fresh.close()
    reopened = _node(tmp_path / "fresh")
    reopened.close()

    legacy_store = RocksDBStore(tmp_path / "legacy" / "rocksdb")
    legacy_store.put(COLUMN_BODIES, bytes(32), b"old-format-body")
    legacy_store.close()
    with pytest.raises(node_module.IncompatibleDataDirError, match="unversioned"):
        _node(tmp_path / "legacy")

    other_store = RocksDBStore(tmp_path / "other" / "rocksdb")
    other_store.put(COLUMN_DAG, b"meta:consensus-rules-version", (1).to_bytes(8, "little"))
    other_store.close()
    with pytest.raises(node_module.IncompatibleDataDirError, match="rules 1"):
        _node(tmp_path / "other")


def test_fruit_spend_is_validated_against_its_named_latest_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spend invalid on the active tip but valid on the fruit's named branch is admitted.

    Fruit admission used to read the receiver's active UTXOs, so a competing branch's
    spend was rejected before its anchor could ever compete.
    """

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    payer = Wallet.recover("81" * 32)
    payee_active = Wallet.recover("82" * 32)
    payee_side = Wallet.recover("83" * 32)
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    try:
        assert node.process_anchor(genesis)
        funding = Transaction.coinbase((Output(10_000, TEMPLATE_PKH, payload=payer.pubkey_hash()),))
        f0 = _fruit((funding.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=90)
        assert node.process_fruit(f0)
        a1 = _canonical_anchor(
            node, (f0.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=2
        )
        assert node.process_anchor(a1)
        (coin,) = node.utxo_set.by_owner(payer.pubkey_hash())

        def spend_to(recipient: Wallet) -> Transaction:
            return payer.create_signed_transaction(
                utxos=(coin,),
                recipient_address=recipient.address,
                amount_matoms=9_000,
                fee_matoms=1_000,
                current_height=coin.lockheight,
            )

        # Active branch: a1 -> a2 (spends the coin to payee_active) -> a3.
        f1 = _fruit(
            (_coinbase_tx(91).to_bytes(), spend_to(payee_active).to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=3,
            nonce=91,
        )
        assert node.process_fruit(f1)
        a2 = _canonical_anchor(
            node, (f1.block_hash(),), parent_anchor=a1.block_hash(), timestamp_ms=4
        )
        assert node.process_anchor(a2)
        f2 = _fruit(
            (_coinbase_tx(92).to_bytes(),),
            latest_anchor=a2.block_hash(),
            parent_selected=f1.block_hash(),
            timestamp_ms=5,
            nonce=92,
        )
        assert node.process_fruit(f2)
        a3 = _canonical_anchor(
            node, (f2.block_hash(),), parent_anchor=a2.block_hash(), timestamp_ms=6
        )
        assert node.process_anchor(a3)

        # Competing branch from a1 that has not spent the coin.
        side = _fruit(
            (_coinbase_tx(93).to_bytes(),),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=7,
            nonce=93,
        )
        assert node.process_fruit(side)
        b2 = _canonical_anchor(
            node, (side.block_hash(),), parent_anchor=a1.block_hash(), timestamp_ms=8
        )
        assert node.process_anchor(b2)
        assert node.store.get(node_module.COLUMN_DAG, node_module.ANCHOR_TIP_KEY) == a3.block_hash()
        assert node.utxo_set.get(coin.outpoint) is None  # spent on the active tip

        double_spend = spend_to(payee_side)
        side_spend = _fruit(
            (_coinbase_tx(94).to_bytes(), double_spend.to_bytes()),
            latest_anchor=b2.block_hash(),
            parent_selected=side.block_hash(),
            timestamp_ms=9,
            nonce=94,
        )
        assert node.process_fruit(side_spend).accepted
        b3 = _canonical_anchor(
            node, (side_spend.block_hash(),), parent_anchor=b2.block_hash(), timestamp_ms=10
        )
        assert node.process_anchor(b3).accepted
        side_more = _fruit(
            (_coinbase_tx(95).to_bytes(),),
            latest_anchor=b3.block_hash(),
            parent_selected=side_spend.block_hash(),
            timestamp_ms=11,
            nonce=95,
        )
        assert node.process_fruit(side_more).accepted
        b4 = _canonical_anchor(
            node, (side_more.block_hash(),), parent_anchor=b3.block_hash(), timestamp_ms=12
        )
        assert node.process_anchor(b4).accepted

        # The side branch now has more work and becomes active with its own spend.
        assert node.store.get(node_module.COLUMN_DAG, node_module.ANCHOR_TIP_KEY) == b4.block_hash()
        assert len(node.utxo_set.by_owner(payee_side.pubkey_hash())) == 1
        assert node.utxo_set.by_owner(payee_active.pubkey_hash()) == ()
    finally:
        node.close()


def test_anchor_template_refuses_covered_sets_over_the_anchor_body_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    try:
        assert node.process_anchor(genesis)
        fruit = _fruit((_coinbase_tx(96).to_bytes(),), latest_anchor=genesis.block_hash(), nonce=96)
        assert node.process_fruit(fruit)
        template = node.anchor_template(genesis.block_hash(), (fruit.block_hash(),))
        size = node_module.anchor_body_size_bytes(
            covered_fruit_count=len(template.covered_fruit_hashes),
            parent_candidate_count=len(template.parent_candidate_hashes),
            shard_tree_len=len(template.shard_tree_bytes),
            fee_floor_count=len(template.fee_floor_entries),
        )
        assert (
            size
            == _canonical_anchor(
                node, (fruit.block_hash(),), parent_anchor=genesis.block_hash()
            ).body_size_bytes()
        )
        monkeypatch.setattr(node_module, "MAX_ANCHOR_BODY_BYTES", size - 1)
        with pytest.raises(ValueError, match="MAX_ANCHOR_BODY_BYTES"):
            node.anchor_template(genesis.block_hash(), (fruit.block_hash(),))
    finally:
        node.close()


@pytest.mark.parametrize(
    "leftover",
    ["utxo", "shard_tree", "mempool", "fee_floors", "headers", "dag"],
)
def test_unversioned_store_with_leftover_state_but_no_bodies_is_refused(
    tmp_path: Path,
    leftover: str,
) -> None:
    """An empty bodies column alone must not make an old store look fresh."""

    from tensorpow.storage import (
        COLUMN_DAG,
        COLUMN_FEE_FLOORS,
        COLUMN_HEADERS,
        COLUMN_SHARD_TREE,
        RocksDBStore,
    )

    stale_utxo = UTXO(
        outpoint=Outpoint(bytes.fromhex("44" * 32), 0),
        amount_matoms=5_000,
        template_id=TEMPLATE_PKH,
        owner_pubkey_hash=bytes(32),
        payload=bytes(32),
    )
    store = RocksDBStore(tmp_path / leftover / "rocksdb")
    if leftover == "utxo":
        store.put_utxo(stale_utxo)
    elif leftover == "shard_tree":
        store.put(COLUMN_SHARD_TREE, b"current", ShardTree().serialize())
    elif leftover == "mempool":
        store.put(COLUMN_MEMPOOL, bytes.fromhex("45" * 32), _coinbase_tx(97).to_bytes())
    elif leftover == "fee_floors":
        store.put(COLUMN_FEE_FLOORS, (0).to_bytes(4, "little"), (9).to_bytes(8, "little"))
    elif leftover == "headers":
        store.put(COLUMN_HEADERS, bytes(32), b"old-header")
    else:
        store.put(COLUMN_DAG, node_module.ANCHOR_TIP_KEY, bytes(32))
    store.close()

    with pytest.raises(node_module.IncompatibleDataDirError, match="unversioned"):
        _node(tmp_path / leftover)

    # Refusal must not stamp the store, so it stays refused on every later start.
    reopened = RocksDBStore(tmp_path / leftover / "rocksdb")
    try:
        assert reopened.get(COLUMN_DAG, node_module.CONSENSUS_RULES_VERSION_KEY) is None
    finally:
        reopened.close()


@pytest.mark.parametrize("leftover", ["utxo", "none"])
def test_store_stamped_with_previous_rules_version_is_refused_and_left_unstamped(
    tmp_path: Path,
    leftover: str,
) -> None:
    """Rules 3: a dir an earlier head stamped as rules 2 must not be loaded.

    The previous head of this branch stamped rules 2 even over leftover UTXOs, and rules 2
    also predates the anchor body size bound, so a rules-2 stamp says nothing about the
    data. Such dirs, empty or not, are refused and keep their rules-2 stamp.
    """

    from tensorpow.storage import COLUMN_DAG, RocksDBStore

    assert node_module.CONSENSUS_RULES_VERSION == 3
    previous = (2).to_bytes(8, "little")
    store = RocksDBStore(tmp_path / leftover / "rocksdb")
    store.put(COLUMN_DAG, node_module.CONSENSUS_RULES_VERSION_KEY, previous)
    if leftover == "utxo":
        # Leftover UTXOs with no bodies, exactly what the old stamping path accepted.
        store.put_utxo(
            UTXO(
                outpoint=Outpoint(bytes.fromhex("46" * 32), 0),
                amount_matoms=7_000,
                template_id=TEMPLATE_PKH,
                owner_pubkey_hash=bytes(32),
                payload=bytes(32),
            )
        )
    store.close()

    for _attempt in range(2):
        with pytest.raises(node_module.IncompatibleDataDirError, match="rules 2"):
            _node(tmp_path / leftover)

    reopened = RocksDBStore(tmp_path / leftover / "rocksdb")
    try:
        assert reopened.get(COLUMN_DAG, node_module.CONSENSUS_RULES_VERSION_KEY) == previous
        assert len(tuple(reopened.utxos())) == (1 if leftover == "utxo" else 0)
    finally:
        reopened.close()


def test_fresh_store_is_stamped_with_current_rules_version(tmp_path: Path) -> None:
    from tensorpow.storage import COLUMN_DAG, RocksDBStore

    _node(tmp_path / "fresh").close()
    store = RocksDBStore(tmp_path / "fresh" / "rocksdb")
    try:
        stamp = store.get(COLUMN_DAG, node_module.CONSENSUS_RULES_VERSION_KEY)
        assert stamp == (3).to_bytes(8, "little")
    finally:
        store.close()
    _node(tmp_path / "fresh").close()


def test_rpc_spendability_matches_mempool_admission(tmp_path: Path) -> None:
    node = _node(tmp_path / "node")
    try:
        before_ms = time.time_ns() // 1_000_000
        lock_height = node.current_height()
        assert lock_height == node._anchor_height() + 1
        assert node.current_time_ms() >= before_ms

        owner = b"\x07" * HASH_LEN_BYTES
        matured_at_next_anchor = UTXO(
            outpoint=Outpoint(b"\x01" * HASH_LEN_BYTES, 0),
            amount_matoms=100,
            template_id=TEMPLATE_PKH,
            owner_pubkey_hash=owner,
            lockheight=lock_height,
        )
        expired_time_lock = UTXO(
            outpoint=Outpoint(b"\x02" * HASH_LEN_BYTES, 0),
            amount_matoms=200,
            template_id=TEMPLATE_PKH,
            owner_pubkey_hash=owner,
            locktime_ms=before_ms,
        )
        still_immature = UTXO(
            outpoint=Outpoint(b"\x03" * HASH_LEN_BYTES, 0),
            amount_matoms=400,
            template_id=TEMPLATE_PKH,
            owner_pubkey_hash=owner,
            lockheight=lock_height + 1,
        )
        for utxo in (matured_at_next_anchor, expired_time_lock, still_immature):
            node.utxo_set.add(utxo)

        balance = NodeRpcAdapter(node).getbalance(owner, "addr")

        # sendrawtx (process_raw_tx) admits spends of the first two right now, so the
        # balance must count them; the third matures one anchor later.
        assert balance["balance_matoms"] == 300
        assert balance["utxo_count"] == 2
    finally:
        node.close()


@pytest.mark.parametrize("mode", ["same_tx_twice", "conflicting_spends"])
def test_fruit_rejects_intra_fruit_duplicate_or_double_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """One fruit may not carry the same spend twice or two spends of one outpoint.

    Anchor application treats later copies of a tx id as inert, so fruit admission is
    the place that must refuse an intra-fruit duplicate; a rejected fruit must leave no
    trace, so the honest single-spend fruit is still admitted afterwards.
    """

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    payer = Wallet.recover("91" * 32)
    payee_a = Wallet.recover("92" * 32)
    payee_b = Wallet.recover("93" * 32)
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    try:
        assert node.process_anchor(genesis)
        funding = Transaction.coinbase((Output(10_000, TEMPLATE_PKH, payload=payer.pubkey_hash()),))
        f0 = _fruit((funding.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=80)
        assert node.process_fruit(f0)
        a1 = _canonical_anchor(
            node, (f0.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=2
        )
        assert node.process_anchor(a1)
        (coin,) = node.utxo_set.by_owner(payer.pubkey_hash())

        def spend_to(recipient: Wallet) -> Transaction:
            return payer.create_signed_transaction(
                utxos=(coin,),
                recipient_address=recipient.address,
                amount_matoms=9_000,
                fee_matoms=1_000,
                current_height=coin.lockheight,
            )

        first = spend_to(payee_a)
        second = first if mode == "same_tx_twice" else spend_to(payee_b)
        assert (second.tx_id() == first.tx_id()) == (mode == "same_tx_twice")
        bad = _fruit(
            (_coinbase_tx(81).to_bytes(), first.to_bytes(), second.to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=3,
            nonce=81,
        )
        result = node.process_fruit(bad)
        assert not result.accepted
        # The first copy spends the coin in the fruit's overlay view; the second finds it gone.
        assert result.reason == "missing_input"
        assert node._load_fruit(bad.block_hash()) is None

        good = _fruit(
            (_coinbase_tx(82).to_bytes(), first.to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=3,
            nonce=82,
        )
        assert node.process_fruit(good).accepted
    finally:
        node.close()


def test_anchor_applies_only_one_of_two_concurrent_conflicting_spends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sibling fruits may each carry a different spend of the same coin.

    Each is valid against its named anchor, so both fruits are admitted; the covering
    anchor must apply exactly one spend and skip the conflicting one, never both.
    """

    monkeypatch.setattr(rewards_module, "COINBASE_MATURITY_ANCHORS", 1)
    payer = Wallet.recover("a1" * 32)
    payee_a = Wallet.recover("a2" * 32)
    payee_b = Wallet.recover("a3" * 32)
    node = _node(tmp_path / "node")
    genesis = _genesis_anchor()
    try:
        assert node.process_anchor(genesis)
        funding = Transaction.coinbase((Output(10_000, TEMPLATE_PKH, payload=payer.pubkey_hash()),))
        f0 = _fruit((funding.to_bytes(),), latest_anchor=genesis.block_hash(), nonce=70)
        assert node.process_fruit(f0)
        a1 = _canonical_anchor(
            node, (f0.block_hash(),), parent_anchor=genesis.block_hash(), timestamp_ms=2
        )
        assert node.process_anchor(a1)
        (coin,) = node.utxo_set.by_owner(payer.pubkey_hash())

        def spend_to(recipient: Wallet) -> Transaction:
            return payer.create_signed_transaction(
                utxos=(coin,),
                recipient_address=recipient.address,
                amount_matoms=9_000,
                fee_matoms=1_000,
                current_height=coin.lockheight,
            )

        spend_a, spend_b = spend_to(payee_a), spend_to(payee_b)
        assert spend_a.tx_id() != spend_b.tx_id()
        fruit_a = _fruit(
            (_coinbase_tx(71).to_bytes(), spend_a.to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=3,
            nonce=71,
        )
        fruit_b = _fruit(
            (_coinbase_tx(72).to_bytes(), spend_b.to_bytes()),
            latest_anchor=a1.block_hash(),
            parent_selected=f0.block_hash(),
            timestamp_ms=3,
            nonce=72,
        )
        assert node.process_fruit(fruit_a).accepted
        assert node.process_fruit(fruit_b).accepted

        a2 = _canonical_anchor(
            node,
            tuple(sorted((fruit_a.block_hash(), fruit_b.block_hash()))),
            parent_anchor=a1.block_hash(),
            timestamp_ms=4,
        )
        assert node.process_anchor(a2).accepted
        assert node.store.get(node_module.COLUMN_DAG, node_module.ANCHOR_TIP_KEY) == a2.block_hash()

        assert node.utxo_set.get(coin.outpoint) is None
        paid_a = node.utxo_set.by_owner(payee_a.pubkey_hash())
        paid_b = node.utxo_set.by_owner(payee_b.pubkey_hash())
        assert len(paid_a) + len(paid_b) == 1
        (paid,) = paid_a + paid_b
        assert paid.amount_matoms == 9_000
    finally:
        node.close()
