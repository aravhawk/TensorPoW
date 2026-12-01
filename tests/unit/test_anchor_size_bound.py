"""Consensus-valid anchors must always be relayable (PR #11 review, M-5 follow-up).

Gossip used to cap anchors at 2 MiB while consensus only capped the parent-candidate
count, so a valid anchor with many covered fruits could exceed the relay ceiling and be
dropped: nodes that already had it would fork from nodes that only saw gossip. One
bound, ``MAX_ANCHOR_BODY_BYTES``, now governs validation, templates and transport.
"""

from __future__ import annotations

import pytest

from tensorpow.chain.blocks import (
    MAX_ANCHOR_BODY_BYTES,
    Anchor,
    BlockDecodeError,
    FeeFloorEntry,
    anchor_body_size_bytes,
    anchor_reward_root,
    fee_floor_set_root,
    fruit_set_root,
    parent_candidate_root,
)
from tensorpow.chain.headers import AnchorHeader
from tensorpow.crypto.hash import HASH_LEN_BYTES
from tensorpow.mempool import ROOT_SHARD_ID, ShardTree
from tensorpow.net import MSG_TYPE_ANCHOR, encode_wire_message
from tensorpow.net.libp2p_node import (
    MAX_ANCHOR_WIRE_PAYLOAD_BYTES,
    MAX_GOSSIP_RPC_BYTES,
    WIRE_ENVELOPE_OVERHEAD_BYTES,
    WIRE_MAGIC,
    topic_anchors,
    validate_gossip_payload,
)
from tensorpow.pow.challenge import FORMAT_EPOCH

TREE_BYTES = ShardTree().serialize()
FEE_ENTRIES = (FeeFloorEntry(ROOT_SHARD_ID, 0),)


def _max_covered_count() -> int:
    fixed = anchor_body_size_bytes(
        covered_fruit_count=0,
        parent_candidate_count=0,
        shard_tree_len=len(TREE_BYTES),
        fee_floor_count=len(FEE_ENTRIES),
    )
    return (MAX_ANCHOR_BODY_BYTES - fixed) // HASH_LEN_BYTES


def _covered(count: int) -> tuple[bytes, ...]:
    return tuple((index + 1).to_bytes(HASH_LEN_BYTES, "big") for index in range(count))


def _anchor(covered: tuple[bytes, ...]) -> Anchor:
    header = AnchorHeader(
        version=FORMAT_EPOCH,
        parent_anchor=b"\x01" * HASH_LEN_BYTES,
        fruit_set_root=fruit_set_root(covered),
        parent_candidate_root=parent_candidate_root(()),
        shard_tree_state_root=ShardTree().state_root(),
        fee_floor_set_root=fee_floor_set_root(FEE_ENTRIES),
        anchor_reward_root=anchor_reward_root(()),
        timestamp_ms=1,
        nonce=1,
    )
    return Anchor(
        header=header,
        covered_fruit_hashes=covered,
        parent_candidate_hashes=(),
        shard_tree_bytes=TREE_BYTES,
        fee_floor_entries=FEE_ENTRIES,
    )


def test_relay_ceiling_is_the_consensus_anchor_bound() -> None:
    assert MAX_ANCHOR_WIRE_PAYLOAD_BYTES == MAX_ANCHOR_BODY_BYTES
    assert MAX_GOSSIP_RPC_BYTES > MAX_ANCHOR_BODY_BYTES + WIRE_ENVELOPE_OVERHEAD_BYTES


def test_max_size_valid_anchor_is_relayable_and_one_more_fruit_is_invalid() -> None:
    count = _max_covered_count()
    largest = _anchor(_covered(count))
    payload = largest.serialize()
    assert len(payload) == largest.body_size_bytes()
    assert MAX_ANCHOR_BODY_BYTES - HASH_LEN_BYTES < len(payload) <= MAX_ANCHOR_BODY_BYTES

    # Consensus decoding and the gossip/admission size check both accept it.
    assert Anchor.deserialize(payload) == largest
    wire = encode_wire_message(MSG_TYPE_ANCHOR, payload)
    assert len(wire) <= MAX_GOSSIP_RPC_BYTES
    assert validate_gossip_payload(topic_anchors(), wire)
    assert validate_gossip_payload(
        topic_anchors(),
        wire,
        payload_validator=lambda _peer, _type, data: Anchor.deserialize(data) is not None,
    )

    # One more covered fruit is invalid at the consensus/encoding layer itself...
    over = _covered(count + 1)
    with pytest.raises(ValueError, match="MAX_ANCHOR_BODY_BYTES"):
        _anchor(over)
    header_len = len(largest.header.serialize())
    count_offset = 2 + header_len
    oversized = b"".join(
        (
            payload[:count_offset],
            (count + 1).to_bytes(4, "little"),
            b"".join(over),
            payload[count_offset + 4 + count * HASH_LEN_BYTES :],
        )
    )
    assert len(oversized) == len(payload) + HASH_LEN_BYTES > MAX_ANCHOR_BODY_BYTES
    with pytest.raises(BlockDecodeError, match="MAX_ANCHOR_BODY_BYTES"):
        Anchor.deserialize(oversized)

    # ...and, consistently, is neither encodable nor relayable.
    with pytest.raises(ValueError):
        encode_wire_message(MSG_TYPE_ANCHOR, oversized)
    oversized_wire = b"".join(
        (
            WIRE_MAGIC,
            MSG_TYPE_ANCHOR.to_bytes(2, "little"),
            len(oversized).to_bytes(4, "little"),
            oversized,
            bytes(4),
        )
    )
    assert not validate_gossip_payload(topic_anchors(), oversized_wire)
