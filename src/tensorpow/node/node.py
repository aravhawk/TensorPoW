"""Full-node orchestration for TensorPoW."""

from __future__ import annotations

import asyncio
import os
import time
import tomllib
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Final, Protocol

from tensorpow.chain.blocks import (
    MAX_ANCHOR_BODY_BYTES,
    PARENT_CANDIDATE_MAX_COUNT,
    Anchor,
    BlockDecodeError,
    FeeFloorEntry,
    Fruit,
    anchor_body_size_bytes,
    fruit_payload_size_bytes,
)
from tensorpow.chain.headers import HeaderDecodeError
from tensorpow.consensus.anchor_daa import (
    ANCHOR_INITIAL_TARGET_LE,
    WTEMA_WINDOW_ANCHORS,
    AnchorRecord,
    anchor_work_weight,
    next_anchor_target,
)
from tensorpow.consensus.finality import (
    anchor_depth,
    blue_depth,
    finality_tier_from_depths,
    satisfied_finality_tiers,
)
from tensorpow.consensus.ghostdag import DYNAMIC_K_MIN, BlockDAG
from tensorpow.consensus.rewards import (
    anchor_reward_outpoint_tx_id,
    coinbase_maturity_height,
    fruit_coinbase_outpoint_tx_id,
    fruit_subsidy_assignments,
    interval_subsidy_matoms,
    reward_pools,
)
from tensorpow.consensus.shard_policy import (
    CoveredFruitStats,
    ShardPolicyState,
    next_shard_policy_state,
)
from tensorpow.crypto.hash import HASH_LEN_BYTES
from tensorpow.genesis import GENESIS_CHAIN_ID_MAINNET, GENESIS_CHAIN_ID_TESTNET
from tensorpow.mempool import (
    BYTES_PER_KB,
    Mempool,
    MempoolAddResult,
    ShardTree,
    burned_fee_matoms,
)
from tensorpow.net import MSG_TYPE_ANCHOR, MSG_TYPE_FRUIT, MSG_TYPE_TX, LibP2PNode, NodeIdentity
from tensorpow.node.admission import REASON_POW_VERIFIER_BUSY, AdmissionConfig, PeerAdmission
from tensorpow.pow.challenge import GENESIS_PARENT_HASH, PowHeader
from tensorpow.pow.kernel import FRUIT_TARGET_LE, Backend
from tensorpow.pow.verify import verify_pow
from tensorpow.state.utxo import MAX_SUPPLY_MATOMS, TEMPLATE_PKH, UTXO, Outpoint, UTXOSet
from tensorpow.storage import (
    COLUMN_BODIES,
    COLUMN_DAG,
    COLUMN_FEE_FLOORS,
    COLUMN_HEADERS,
    COLUMN_MEMPOOL,
    COLUMN_SHARD_TREE,
    COLUMN_UTXO,
    STORAGE_COLUMNS,
    STORAGE_META_KEY,
    BatchDelete,
    BatchPut,
    RocksDBStore,
    StorageBatch,
    atomic_state_batch,
)
from tensorpow.tx.script import ScriptError, check_locks, verify_utxo_spend
from tensorpow.tx.transaction import Output, Transaction, TxDecodeError

DEFAULT_CONFIG_NAME: Final[str] = "tensorpow.toml"
DEFAULT_DATA_DIR: Final[str] = "tensorpow-data"
DEFAULT_RPC_HOST: Final[str] = "127.0.0.1"
DEFAULT_RPC_PORT: Final[int] = 28332
DEFAULT_P2P_TCP_PORT: Final[int] = 28333
U16_MAX: Final[int] = 0xFFFF
U64_BYTES: Final[int] = 8
U64_MAX: Final[int] = 0xFFFFFFFFFFFFFFFF
FRUIT_META_PREFIX: Final[bytes] = b"fruitmeta:"
FRUIT_COINBASE_CLAIMED_PREFIX: Final[bytes] = b"fruitcoinbase:"
ANCHOR_HEIGHT_KEY: Final[bytes] = b"meta:anchor-height"
ANCHOR_TIP_KEY: Final[bytes] = b"meta:anchor-tip"
MINTED_SUPPLY_KEY: Final[bytes] = b"meta:minted-supply"
FRUIT_META_BYTES: Final[int] = U64_BYTES * 2
MAX_FUTURE_DRIFT_MS: Final[int] = 120_000
MEDIAN_TIME_PAST_WINDOW: Final[int] = 11
ANCHOR_HISTORY_LOOKBACK: Final[int] = max(WTEMA_WINDOW_ANCHORS + 1, MEDIAN_TIME_PAST_WINDOW)
ANCHOR_META_PREFIX: Final[bytes] = b"anchormeta:"
FRUIT_KIND_PREFIX: Final[bytes] = b"kind:fruit:"
ANCHOR_KIND_PREFIX: Final[bytes] = b"kind:anchor:"
KIND_INDEX_MARKER_KEY: Final[bytes] = b"meta:kind-index-v1"
BRANCH_STATE_CACHE_SIZE: Final[int] = 8
# Pre-launch consensus rules revision (see PROTOCOL_SPEC.md "Consensus changelog").
# A data dir written under different rules is refused instead of being reinterpreted.
CONSENSUS_RULES_VERSION: Final[int] = 3
CONSENSUS_RULES_VERSION_KEY: Final[bytes] = b"meta:consensus-rules-version"
# Pending-anchor buffer (node policy, not consensus). An anchor whose PoW and every
# check that does not need its covered fruits pass, but which names covered fruits not
# stored yet (directly, or through a held parent anchor), is held in memory and retried
# as those fruits arrive, so honest nodes converge whatever order fruits and anchors
# arrive in. The buffer holds at most MAX_PENDING_ANCHORS anchors totalling at most
# MAX_PENDING_ANCHOR_BYTES serialized bytes. When a new anchor does not fit, held anchors
# are evicted lowest cumulative work first, earliest-held first among equal work (never
# the new anchor's own held ancestors), together with their held descendants; the new
# anchor is refused instead if it has less work than every evictable entry.
MAX_PENDING_ANCHORS: Final[int] = 16
MAX_PENDING_ANCHOR_BYTES: Final[int] = 4 * MAX_ANCHOR_BODY_BYTES
REASON_ANCHOR_PENDING_FULL: Final[str] = "anchor_pending_buffer_full"
U256_BYTES: Final[int] = 32
ANCHOR_META_BYTES: Final[int] = U64_BYTES + HASH_LEN_BYTES + U256_BYTES

type PowVerifier = Callable[[PowHeader, bytes, Backend], bool]


@dataclass(frozen=True, slots=True)
class _FruitMeta:
    coinbase_claim_matoms: int
    tip_matoms: int


@dataclass(frozen=True, slots=True)
class _AnchorMeta:
    height: int
    target: bytes
    cumulative_work: int


@dataclass(slots=True)
class _PendingAnchor:
    """A PoW-verified anchor waiting for covered fruits (or a held parent anchor)."""

    anchor: Anchor
    meta: _AnchorMeta
    body_bytes: int
    sequence: int
    missing_fruits: set[bytes]
    # True once the fruit-independent parent-state checks (``utxo_state_root``, anchor
    # reward pool, already-claimed coinbases) passed against the connected parent.
    # False only while the parent itself is held.
    parent_state_checked: bool


@dataclass(slots=True)
class _AnchorBranchState:
    height: int
    policy: ShardPolicyState
    utxo_set: UTXOSet
    minted_supply: int
    claimed_fruits: dict[bytes, int]
    confirmed_tx_ids: set[bytes]
    covered_closure: set[bytes]
    frontier: set[bytes]

    @property
    def shard_tree(self) -> ShardTree:
        return self.policy.tree

    def copy(self) -> _AnchorBranchState:
        return _AnchorBranchState(
            height=self.height,
            policy=self.policy.copy(),
            utxo_set=self.utxo_set.copy(),
            minted_supply=self.minted_supply,
            claimed_fruits=dict(self.claimed_fruits),
            confirmed_tx_ids=set(self.confirmed_tx_ids),
            covered_closure=set(self.covered_closure),
            frontier=set(self.frontier),
        )

    @property
    def fee_floors(self) -> dict[int, int]:
        return self.policy.fee_floors


@dataclass(frozen=True, slots=True)
class _CoveredApplyResult:
    error: str | None
    effective_tips: dict[bytes, int]
    confirmed_tx_ids: tuple[bytes, ...]
    stats: tuple[CoveredFruitStats, ...]


@dataclass(frozen=True, slots=True)
class _AnchorTransition:
    error: str | None
    candidate_update: _ParentCandidateUpdate | None = None
    staged: UTXOSet | None = None
    applied: _CoveredApplyResult | None = None
    policy: ShardPolicyState | None = None


@dataclass(frozen=True, slots=True)
class AnchorTemplate:
    """Branch-derived anchor body fields a miner must commit for a covered fruit set."""

    parent_anchor: bytes
    height: int
    covered_fruit_hashes: tuple[bytes, ...]
    parent_candidate_hashes: tuple[bytes, ...]
    shard_tree_bytes: bytes
    fee_floor_entries: tuple[FeeFloorEntry, ...]
    utxo_state_root: bytes


@dataclass(frozen=True, slots=True)
class _ParentCandidateUpdate:
    closure_additions: frozenset[bytes]
    frontier: frozenset[bytes]
    candidates: tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class TensorPowConfig:
    """Node runtime configuration loaded from ``tensorpow.toml``."""

    data_dir: Path = Path(DEFAULT_DATA_DIR)
    enable_network: bool = False
    listen_host: str = DEFAULT_RPC_HOST
    p2p_tcp_port: int = DEFAULT_P2P_TCP_PORT
    rpc_host: str = DEFAULT_RPC_HOST
    rpc_port: int = DEFAULT_RPC_PORT
    peer_key_path: Path | None = None
    enable_mining: bool = False
    chain_id: str | None = None
    expected_genesis_hash: bytes | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        if self.peer_key_path is not None:
            object.__setattr__(self, "peer_key_path", Path(self.peer_key_path))
        _require_bool("enable_network", self.enable_network)
        _require_bool("enable_mining", self.enable_mining)
        _require_host("listen_host", self.listen_host)
        _require_host("rpc_host", self.rpc_host)
        _require_port("p2p_tcp_port", self.p2p_tcp_port)
        _require_port("rpc_port", self.rpc_port)
        if self.chain_id is not None and self.chain_id not in (
            GENESIS_CHAIN_ID_MAINNET,
            GENESIS_CHAIN_ID_TESTNET,
        ):
            raise ValueError("chain_id must be a TensorPoW mainnet or testnet chain id")
        if self.expected_genesis_hash is not None:
            _require_hash("expected_genesis_hash", self.expected_genesis_hash)

    @classmethod
    def from_toml(cls, path: str | Path) -> TensorPowConfig:
        """Load node configuration from a TOML file."""

        config_path = Path(path)
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        node = _require_table(raw, "node")
        network = raw.get("network", {})
        rpc = raw.get("rpc", {})
        mining = raw.get("mining", {})
        chain = raw.get("chain", {})
        if (
            not isinstance(network, dict)
            or not isinstance(rpc, dict)
            or not isinstance(mining, dict)
            or not isinstance(chain, dict)
        ):
            raise ValueError("network, rpc, mining, and chain sections must be TOML tables")
        peer_key = network.get("peer_key_path")
        return cls(
            data_dir=Path(_get_str(node, "data_dir", DEFAULT_DATA_DIR)),
            enable_network=_get_bool(network, "enable", False),
            listen_host=_get_str(network, "listen_host", DEFAULT_RPC_HOST),
            p2p_tcp_port=_get_int(network, "tcp_port", DEFAULT_P2P_TCP_PORT),
            rpc_host=_get_str(rpc, "host", DEFAULT_RPC_HOST),
            rpc_port=_get_int(rpc, "port", DEFAULT_RPC_PORT),
            peer_key_path=(
                None if peer_key is None else Path(_require_str("peer_key_path", peer_key))
            ),
            enable_mining=_get_bool(mining, "enable", False),
            chain_id=_get_optional_str(chain, "chain_id"),
            expected_genesis_hash=_get_optional_hash_hex(chain, "genesis_hash"),
        )

    def to_toml(self) -> str:
        """Return a deterministic TOML representation."""

        peer_key = (
            ""
            if self.peer_key_path is None
            else f'peer_key_path = "{self.peer_key_path.as_posix()}"\n'
        )
        chain_section = ""
        if self.chain_id is not None or self.expected_genesis_hash is not None:
            chain_lines = ["[chain]"]
            if self.chain_id is not None:
                chain_lines.append(f'chain_id = "{self.chain_id}"')
            if self.expected_genesis_hash is not None:
                chain_lines.append(f'genesis_hash = "{self.expected_genesis_hash.hex()}"')
            chain_section = "\n".join(chain_lines) + "\n\n"
        return (
            "[node]\n"
            f'data_dir = "{self.data_dir.as_posix()}"\n\n'
            f"{chain_section}"
            "[network]\n"
            f"enable = {str(self.enable_network).lower()}\n"
            f'listen_host = "{self.listen_host}"\n'
            f"tcp_port = {self.p2p_tcp_port}\n"
            f"{peer_key}\n"
            "[rpc]\n"
            f'host = "{self.rpc_host}"\n'
            f"port = {self.rpc_port}\n\n"
            "[mining]\n"
            f"enable = {str(self.enable_mining).lower()}\n"
        )


@dataclass(frozen=True, slots=True)
class NodeResult:
    """Result of node validation or processing."""

    accepted: bool
    reason: str | None = None
    object_hash: bytes | None = None
    pending: bool = False

    @classmethod
    def ok(cls, object_hash: bytes | None = None) -> NodeResult:
        return cls(accepted=True, object_hash=object_hash)

    @classmethod
    def reject(cls, reason: str) -> NodeResult:
        return cls(accepted=False, reason=reason)

    @classmethod
    def held(cls, reason: str, object_hash: bytes) -> NodeResult:
        """Not accepted yet: held until its missing dependencies arrive."""

        return cls(accepted=False, reason=reason, object_hash=object_hash, pending=True)

    def __bool__(self) -> bool:
        return self.accepted


class TensorPowNode:
    """Reference full-node coordinator."""

    def __init__(
        self,
        config: TensorPowConfig,
        *,
        pow_backend: Backend = "auto",
        pow_verifier: PowVerifier | None = None,
        admission: AdmissionConfig | None = None,
    ) -> None:
        if not isinstance(config, TensorPowConfig):
            raise TypeError("config must be TensorPowConfig")
        self.config = config
        self._pow_backend = pow_backend
        self._pow_verifier = _default_pow_verifier if pow_verifier is None else pow_verifier
        self.admission = PeerAdmission(admission)
        self._state_lock = RLock()
        self.store = RocksDBStore(config.data_dir / "rocksdb")
        try:
            _require_consensus_rules_version(self.store)
        except Exception:
            self.store.close()
            raise
        self.shard_tree = self.store.get_shard_tree() or ShardTree()
        self.utxo_set = UTXOSet(self.store.utxos())
        self.mempool = self._rebuild_mempool(self.store.mempool_txs())
        self.network_node: LibP2PNode | None = None
        self._fruit_dag_cache: BlockDAG | None = None
        self._branch_state_cache: OrderedDict[bytes, _AnchorBranchState] = OrderedDict()
        self._pending_anchors: dict[bytes, _PendingAnchor] = {}
        self._pending_by_fruit: dict[bytes, set[bytes]] = {}
        self._pending_anchor_bytes = 0
        self._pending_sequence = 0
        self._ensure_kind_index()
        self._running = False
        self._stop_event = asyncio.Event()

    @property
    def running(self) -> bool:
        """Return whether the node event loop is active."""

        return self._running

    async def start(self) -> None:
        """Start configured node subsystems."""

        if self._running:
            return
        if self.config.enable_network:
            identity = (
                _load_or_create_identity(self.config.peer_key_path)
                if self.config.peer_key_path is not None
                else NodeIdentity.generate()
            )
            self.network_node = LibP2PNode(
                identity=identity,
                listen_addrs=(f"/ip4/{self.config.listen_host}/tcp/{self.config.p2p_tcp_port}",),
                chain_id=self.config.chain_id or GENESIS_CHAIN_ID_MAINNET,
                payload_validator=self.gossip_precheck,
                admission=self.admission,
            )
            await self.network_node.start()
        self._running = True
        self._stop_event.clear()

    async def stop(self) -> None:
        """Gracefully stop node subsystems and flush storage."""

        if self.network_node is not None:
            await self.network_node.stop()
            self.network_node = None
        self.store.flush()
        self._stop_event.set()
        self._running = False

    async def run_forever(self) -> None:
        """Run until ``stop`` is called."""

        await self.start()
        await self._stop_event.wait()

    def close(self) -> None:
        """Close persistent storage for tests and short-lived commands."""

        self.store.close()

    def gossip_precheck(self, peer_id: str, message_type: int, payload: bytes) -> bool:
        """Cheap, lock-free gossip validator: banned peers and undecodable payloads fail.

        Full validation (including PoW, rate-limited per peer) happens when the payload
        is processed; this only stops obviously invalid messages from being forwarded.
        """

        if self.admission.is_banned(peer_id):
            return False
        decoders: dict[int, Callable[[bytes], object]] = {
            MSG_TYPE_FRUIT: Fruit.deserialize,
            MSG_TYPE_ANCHOR: Anchor.deserialize,
            MSG_TYPE_TX: Transaction.from_bytes,
        }
        decoder = decoders.get(message_type)
        if decoder is None:
            return True
        try:
            decoder(payload)
        except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError, TxDecodeError):
            return False
        return True

    def process_raw_tx(self, data: bytes) -> tuple[NodeResult, MempoolAddResult | None]:
        """Validate, admit, and persist one inbound transaction."""

        with self._state_lock:
            try:
                tx = Transaction.from_bytes(data)
            except (TypeError, ValueError, TxDecodeError):
                return NodeResult.reject("malformed_tx"), None
            if not tx.inputs:
                return NodeResult.reject("coinbase_not_relayable"), None
            add_result = self.mempool.add_tx(
                tx,
                utxo_view=self.utxo_set,
                current_time_ms=_now_ms(),
                current_height=self._mempool_lock_height(),
            )
            if not add_result.accepted:
                return NodeResult.reject(add_result.reason or "mempool_rejected"), add_result
            try:
                self.store.put_mempool_tx(tx)
            except BaseException:
                self.mempool.remove(tx.tx_id())
                raise
            return NodeResult.ok(tx.tx_id()), add_result

    def process_fruit_bytes(self, data: bytes, *, peer_id: str | None = None) -> NodeResult:
        """Decode, validate, apply, and persist one fruit."""

        banned = self.admission.check_peer(peer_id)
        if banned is not None:
            return NodeResult.reject(banned)
        try:
            fruit = Fruit.deserialize(data)
        except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError):
            self.admission.strike(peer_id)
            return NodeResult.reject("malformed_fruit")
        return self.process_fruit(fruit, peer_id=peer_id)

    def process_fruit(self, fruit: Fruit, *, peer_id: str | None = None) -> NodeResult:
        """Apply one validated fruit body to local state.

        Cheap structural and dependency checks run under the state lock; the PoW
        verification runs outside it, charged to ``peer_id`` and capped node-wide, so
        junk proofs cannot stall unrelated processing. State is re-validated under the
        lock before anything is applied.

        Fruit validity is a function of the fruit and the committed data it names only
        (its parents and the branch ending at its ``latest_anchor``), never of this
        node's active tip or of which other fruits and anchors arrived first. Two honest
        nodes that hold the fruit's dependencies therefore always agree on it, whatever
        order they received blocks in. Spends are validated against the post-state of
        the named latest anchor; the anchor that eventually covers the fruit re-applies
        them against its own branch.
        """

        if not isinstance(fruit, Fruit):
            raise TypeError("fruit must be Fruit")
        banned = self.admission.check_peer(peer_id)
        if banned is not None:
            return NodeResult.reject(banned)
        fruit_hash = fruit.block_hash()
        with self._state_lock:
            precheck_error, _txs, parent_candidates = self._fruit_precheck(fruit, fruit_hash)
        if precheck_error is not None:
            return NodeResult.reject(precheck_error)
        pow_error = self._admit_pow(
            peer_id,
            fruit.header.to_pow_header(parent_candidates),
            FRUIT_TARGET_LE,
            invalid_reason="fruit_pow_invalid",
        )
        if pow_error is not None:
            return NodeResult.reject(pow_error)

        with self._state_lock:
            precheck_error, txs, _parent_candidates = self._fruit_precheck(fruit, fruit_hash)
            if precheck_error is not None:
                return NodeResult.reject(precheck_error)

            # Branch state named by the fruit itself (read-only; never the active tip).
            named_state = self._branch_state_view(fruit.header.latest_anchor)
            if named_state is None:
                return NodeResult.reject("missing_latest_anchor")
            covering_anchor_height = named_state.height + 1
            fee_floor = named_state.fee_floors.get(fruit.header.shard_id, 0)
            validation_view = _OverlayUTXOView(named_state.utxo_set)
            tip_sum = 0
            for tx in txs[1:]:
                if tx.tx_id() in named_state.confirmed_tx_ids:
                    # Already applied on the named branch: inert here exactly as it is at
                    # anchor application (a transaction is applied at most once).
                    continue
                result, tip_matoms, _fee_matoms = _apply_spend_tx(
                    validation_view,
                    tx,
                    shard_tree=named_state.shard_tree,
                    required_shard_id=fruit.header.shard_id,
                    fee_floor_matoms_per_kb=fee_floor,
                    current_time_ms=fruit.header.timestamp_ms,
                    current_height=covering_anchor_height,
                )
                if result is not None:
                    return NodeResult.reject(result)
                tip_sum += tip_matoms
                for output_index, _output in enumerate(tx.outputs):
                    try:
                        validation_view.add(_utxo_from_output(tx, output_index))
                    except (KeyError, ValueError):
                        return NodeResult.reject("duplicate_tx_outpoint")

            try:
                coinbase_claim = _tx_output_sum(txs[0])
            except ValueError:
                return NodeResult.reject("coinbase_too_large")
            pre_anchor_subsidy_limit = interval_subsidy_matoms(
                covering_anchor_height,
                named_state.minted_supply,
            )
            if coinbase_claim > pre_anchor_subsidy_limit + tip_sum:
                return NodeResult.reject("coinbase_too_large")

            state_batch = atomic_state_batch(
                headers=((fruit_hash, fruit.header),),
                bodies=((fruit_hash, fruit),),
                utxo_puts=(),
                utxo_deletes=(),
                mempool_deletes=tuple(tx.tx_id() for tx in txs),
            )
            batch = StorageBatch(
                puts=(
                    *state_batch.puts,
                    BatchPut(
                        COLUMN_DAG,
                        _fruit_meta_key(fruit_hash),
                        _encode_fruit_meta(_FruitMeta(coinbase_claim, tip_sum)),
                    ),
                    BatchPut(COLUMN_DAG, FRUIT_KIND_PREFIX + fruit_hash, b""),
                ),
                deletes=state_batch.deletes,
            )
            self.store.write_batch(batch)
            self._add_fruit_to_dag_cache(fruit_hash, fruit)
            for confirmed in txs:
                self.mempool.remove(confirmed.tx_id())
            waiting = self._pending_by_fruit.pop(fruit_hash, None)
            if waiting:
                for pending_hash in waiting:
                    entry = self._pending_anchors.get(pending_hash)
                    if entry is not None:
                        entry.missing_fruits.discard(fruit_hash)
                self._retry_pending_anchors()
            return NodeResult.ok(fruit_hash)

    def _fruit_precheck(
        self,
        fruit: Fruit,
        fruit_hash: bytes,
    ) -> tuple[str | None, tuple[Transaction, ...], tuple[bytes, ...]]:
        if self.store.get_body_bytes(fruit_hash) is not None:
            return "duplicate_fruit", (), ()
        try:
            txs = tuple(Transaction.from_bytes(raw) for raw in fruit.transactions)
        except (TypeError, ValueError, TxDecodeError):
            return "malformed_fruit_tx", (), ()
        if not txs or txs[0].inputs:
            return "missing_coinbase", (), ()
        if any(not tx.inputs for tx in txs[1:]):
            return "extra_coinbase", (), ()
        dependency_error, parent_candidates = self._validate_fruit_dependencies(fruit)
        if dependency_error is not None:
            return dependency_error, (), ()
        return None, txs, parent_candidates

    def _admit_pow(
        self,
        peer_id: str | None,
        header: PowHeader,
        target: bytes,
        *,
        invalid_reason: str,
    ) -> str | None:
        """Verify PoW outside the state lock under per-peer and node-wide limits."""

        budget_error = self.admission.consume_pow_budget(peer_id)
        if budget_error is not None:
            return budget_error
        with self.admission.pow_slot(blocking=peer_id is None) as acquired:
            if not acquired:
                return REASON_POW_VERIFIER_BUSY
            if self._verify_pow(header, target):
                return None
        self.admission.ban(peer_id)
        return invalid_reason

    def process_anchor_bytes(self, data: bytes, *, peer_id: str | None = None) -> NodeResult:
        """Decode, validate, apply, and persist one anchor."""

        banned = self.admission.check_peer(peer_id)
        if banned is not None:
            return NodeResult.reject(banned)
        try:
            anchor = Anchor.deserialize(data)
        except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError):
            self.admission.strike(peer_id)
            return NodeResult.reject("malformed_anchor")
        return self.process_anchor(anchor, peer_id=peer_id)

    def process_anchor(self, anchor: Anchor, *, peer_id: str | None = None) -> NodeResult:
        """Apply one validated anchor body to local state.

        As for fruits, PoW is verified outside the state lock and charged to ``peer_id``.

        An anchor whose only unmet dependency is covered fruits this node has not stored
        yet (directly, or through a held parent anchor) is not rejected: once its PoW and
        every check that does not need those fruits pass (including ``utxo_state_root``,
        the anchor reward pool and already-claimed fruit coinbases against the parent's
        post-state whenever the parent is connected), it is held in
        a bounded pending buffer (see ``MAX_PENDING_ANCHORS``) and the result has
        ``pending`` set. An anchor that fails those checks never enters the buffer.
        Each accepted fruit retries the held anchors that were waiting for it, so the
        state a node reaches does not depend on whether a covered fruit arrived before or
        after the anchor covering it. Anchors failing any other check are rejected.
        """

        if not isinstance(anchor, Anchor):
            raise TypeError("anchor must be Anchor")
        banned = self.admission.check_peer(peer_id)
        if banned is not None:
            return NodeResult.reject(banned)
        anchor_hash = anchor.block_hash()
        is_genesis_anchor = anchor.genesis_commitment != bytes(HASH_LEN_BYTES)
        with self._state_lock:
            precheck_error, _missing = self._anchor_precheck(anchor, anchor_hash)
            pow_target = None
            if precheck_error is None and not is_genesis_anchor:
                _height, pow_target, _work = self._anchor_position(anchor, include_pending=True)
                if pow_target is None:
                    precheck_error = "missing_anchor_parent"
        if precheck_error is not None:
            return NodeResult.reject(precheck_error)
        if pow_target is not None:
            pow_error = self._admit_pow(
                peer_id,
                anchor.header.to_pow_header(),
                pow_target,
                invalid_reason="anchor_pow_invalid",
            )
            if pow_error is not None:
                return NodeResult.reject(pow_error)

        with self._state_lock:
            result = self._connect_or_hold_anchor(anchor, anchor_hash)
            if result.accepted:
                self._retry_pending_anchors()
            return result

    def _connect_or_hold_anchor(self, anchor: Anchor, anchor_hash: bytes) -> NodeResult:
        """Apply an anchor whose PoW is verified, or hold it for missing covered fruits.

        Caller holds the state lock. PoW is not re-checked here: the target is a pure
        function of the (immutable) parent branch, so a held anchor retried later meets
        the same target it was verified against.
        """

        precheck_error, missing_fruits = self._anchor_precheck(anchor, anchor_hash)
        if precheck_error is not None:
            return NodeResult.reject(precheck_error)
        try:
            next_tree = ShardTree.deserialize(anchor.shard_tree_bytes)
        except (TypeError, ValueError):
            return NodeResult.reject("bad_shard_tree")
        if tuple(entry.shard_id for entry in anchor.fee_floor_entries) != tuple(
            next_tree.leaf_shard_ids
        ):
            return NodeResult.reject("bad_fee_floor_entries")

        anchor_height, target, parent_cumulative_work = self._anchor_position(
            anchor, include_pending=True
        )
        if anchor_height is None or target is None or parent_cumulative_work is None:
            return NodeResult.reject("missing_anchor_parent")
        anchor_meta = _AnchorMeta(
            height=anchor_height,
            target=target,
            cumulative_work=parent_cumulative_work + anchor_work_weight(target),
        )
        parent_held = anchor.header.parent_anchor in self._pending_anchors
        if missing_fruits or parent_held:
            # Never hold an anchor that is already provably invalid: with the parent
            # connected, its post-state is known and the commitments to it can be
            # checked now, so a bad anchor cannot occupy (or evict from) the buffer.
            if not parent_held:
                parent_state_error = self._anchor_parent_state_error(anchor, anchor_meta)
                if parent_state_error is not None:
                    return NodeResult.reject(parent_state_error)
            return self._hold_pending_anchor(
                anchor,
                anchor_hash,
                anchor_meta,
                missing_fruits,
                parent_state_checked=not parent_held,
            )

        branch_state = self._rebuild_anchor_branch_state(anchor.header.parent_anchor)
        if branch_state is None:
            return NodeResult.reject("missing_anchor_parent")
        apply_result = self._apply_anchor_to_branch(
            anchor,
            anchor_hash=anchor_hash,
            anchor_height=anchor_height,
            anchor_target=target,
            state=branch_state,
        )
        if apply_result is not None:
            return NodeResult.reject(apply_result)

        best_tip = self._best_anchor_tip(extra=(anchor_hash, anchor_meta))
        puts = [
            BatchPut(COLUMN_HEADERS, anchor_hash, anchor.header.serialize()),
            BatchPut(COLUMN_BODIES, anchor_hash, anchor.serialize()),
            BatchPut(
                COLUMN_DAG,
                _anchor_meta_key(anchor_hash),
                _encode_anchor_meta(anchor_meta),
            ),
            BatchPut(COLUMN_DAG, ANCHOR_KIND_PREFIX + anchor_hash, b""),
        ]
        deletes: list[BatchDelete] = []
        if best_tip == anchor_hash:
            active_batch = self._active_chain_batch(anchor_hash, branch_state)
            puts.extend(active_batch.puts)
            deletes.extend(active_batch.deletes)

        self.store.write_batch(StorageBatch(puts=tuple(puts), deletes=tuple(deletes)))
        self._cache_branch_state(anchor_hash, branch_state)
        if best_tip == anchor_hash:
            self.shard_tree = branch_state.shard_tree
            self.utxo_set = branch_state.utxo_set
            self.mempool = self._rebuild_mempool(self.store.mempool_txs())
        return NodeResult.ok(anchor_hash)

    def _hold_pending_anchor(
        self,
        anchor: Anchor,
        anchor_hash: bytes,
        meta: _AnchorMeta,
        missing_fruits: frozenset[bytes],
        *,
        parent_state_checked: bool,
    ) -> NodeResult:
        """Hold a PoW-verified anchor in the bounded pending buffer, evicting if full.

        Callers have already run every check that does not need the missing covered
        fruits (including the parent-state checks when the parent is connected).
        """

        body_bytes = anchor.body_size_bytes()
        self._pending_sequence += 1
        entry = _PendingAnchor(
            anchor=anchor,
            meta=meta,
            body_bytes=body_bytes,
            sequence=self._pending_sequence,
            missing_fruits=set(missing_fruits),
            parent_state_checked=parent_state_checked,
        )
        protected = self._pending_ancestors(anchor.header.parent_anchor)
        # Eviction is all-or-nothing: a newcomer that ends up refused (it may need
        # several evictions and outrank only some of the victims) must leave the
        # buffer exactly as it found it.
        held_before = dict(self._pending_anchors)
        waiting_before = {
            fruit_hash: set(waiting) for fruit_hash, waiting in self._pending_by_fruit.items()
        }
        bytes_before = self._pending_anchor_bytes
        while (
            len(self._pending_anchors) + 1 > MAX_PENDING_ANCHORS
            or self._pending_anchor_bytes + body_bytes > MAX_PENDING_ANCHOR_BYTES
        ):
            victims = [
                (held.meta.cumulative_work, held.sequence, held_hash)
                for held_hash, held in self._pending_anchors.items()
                if held_hash not in protected
            ]
            refused = not victims
            if not refused:
                victim_work, _victim_sequence, victim_hash = min(victims)
                refused = meta.cumulative_work < victim_work
            if refused:
                self._pending_anchors.clear()
                self._pending_anchors.update(held_before)
                self._pending_by_fruit.clear()
                self._pending_by_fruit.update(waiting_before)
                self._pending_anchor_bytes = bytes_before
                return NodeResult.reject(REASON_ANCHOR_PENDING_FULL)
            self._drop_pending_anchor(victim_hash)

        self._pending_anchors[anchor_hash] = entry
        self._pending_anchor_bytes += body_bytes
        for fruit_hash in entry.missing_fruits:
            self._pending_by_fruit.setdefault(fruit_hash, set()).add(anchor_hash)
        return NodeResult.held("missing_covered_fruit", anchor_hash)

    def _anchor_parent_state_error(self, anchor: Anchor, meta: _AnchorMeta) -> str | None:
        """Run every check against the connected parent's post-state that needs no fruit.

        ``utxo_state_root`` commits to the parent's UTXO set; the anchor reward pool and
        the already-claimed fruit coinbases depend only on the parent's minted supply and
        claimed set plus this anchor's height, target and covered-fruit IDs. None of them
        depend on the covered fruit bodies, so they are checked before those arrive.
        Caller holds the state lock and has checked that the parent anchor is connected.
        """

        parent_state = self._branch_state_view(anchor.header.parent_anchor)
        if parent_state is None:
            return "missing_anchor_parent"
        if anchor.header.utxo_state_root != parent_state.utxo_set.merkle_root():
            return "bad_utxo_state_root"
        return _anchor_reward_claim_error(
            anchor,
            anchor_height=meta.height,
            anchor_target=meta.target,
            minted_supply=parent_state.minted_supply,
            claimed_fruits=parent_state.claimed_fruits,
        )

    def _pending_ancestors(self, anchor_hash: bytes) -> set[bytes]:
        ancestors: set[bytes] = set()
        current = anchor_hash
        while current in self._pending_anchors and current not in ancestors:
            ancestors.add(current)
            current = self._pending_anchors[current].anchor.header.parent_anchor
        return ancestors

    def _remove_pending_entry(self, anchor_hash: bytes) -> _PendingAnchor | None:
        entry = self._pending_anchors.pop(anchor_hash, None)
        if entry is None:
            return None
        self._pending_anchor_bytes -= entry.body_bytes
        for fruit_hash in entry.missing_fruits:
            waiting = self._pending_by_fruit.get(fruit_hash)
            if waiting is not None:
                waiting.discard(anchor_hash)
                if not waiting:
                    del self._pending_by_fruit[fruit_hash]
        return entry

    def _drop_pending_anchor(self, anchor_hash: bytes) -> None:
        """Remove a held anchor and every held anchor that descends from it."""

        doomed = [anchor_hash]
        while doomed:
            current = doomed.pop()
            self._remove_pending_entry(current)
            doomed.extend(
                held_hash
                for held_hash, held in self._pending_anchors.items()
                if held.anchor.header.parent_anchor == current
            )

    def _clear_pending_anchors(self) -> None:
        self._pending_anchors.clear()
        self._pending_by_fruit.clear()
        self._pending_anchor_bytes = 0

    def _retry_pending_anchors(self) -> None:
        """Connect held anchors whose covered fruits and parent anchor are now stored.

        Caller holds the state lock. Ready anchors are retried earliest-held first; a
        connected anchor may make its held children ready. A held anchor that fails
        full validation is dropped along with its held descendants.

        A held anchor whose parent was itself held when it arrived gets its
        parent-state checks as soon as that parent connects, even if it still waits for
        its own covered fruits, and is dropped (with its held descendants) if they fail.
        """

        while True:
            unchecked = next(
                (
                    held_hash
                    for held_hash, held in self._pending_anchors.items()
                    if not held.parent_state_checked
                    and held.anchor.header.parent_anchor not in self._pending_anchors
                ),
                None,
            )
            if unchecked is not None:
                held_entry = self._pending_anchors[unchecked]
                if self._anchor_parent_state_error(held_entry.anchor, held_entry.meta) is None:
                    held_entry.parent_state_checked = True
                else:
                    self._drop_pending_anchor(unchecked)
                continue
            ready = next(
                (
                    held_hash
                    for held_hash, held in self._pending_anchors.items()
                    if not held.missing_fruits
                    and held.anchor.header.parent_anchor not in self._pending_anchors
                ),
                None,
            )
            if ready is None:
                return
            entry = self._remove_pending_entry(ready)
            assert entry is not None
            result = self._connect_or_hold_anchor(entry.anchor, ready)
            if not result.accepted and not result.pending:
                self._drop_pending_anchor(ready)

    def _anchor_precheck(
        self,
        anchor: Anchor,
        anchor_hash: bytes,
    ) -> tuple[str | None, frozenset[bytes]]:
        """Cheap admission checks; returns (error, covered fruits not stored yet)."""

        if self.store.get_body_bytes(anchor_hash) is not None:
            if anchor.genesis_commitment != bytes(HASH_LEN_BYTES):
                return "genesis_not_first", frozenset()
            return "duplicate_anchor", frozenset()
        if anchor_hash in self._pending_anchors:
            return "duplicate_pending_anchor", frozenset()
        return self._check_anchor_dependencies(anchor, verify_pow=False, allow_pending=True)

    def _validate_anchor_dependencies(
        self,
        anchor: Anchor,
        *,
        verify_pow: bool = True,
    ) -> str | None:
        error, missing = self._check_anchor_dependencies(
            anchor, verify_pow=verify_pow, allow_pending=False
        )
        if error is None and missing:
            return "missing_covered_fruit"
        return error

    def _check_anchor_dependencies(
        self,
        anchor: Anchor,
        *,
        verify_pow: bool,
        allow_pending: bool,
    ) -> tuple[str | None, frozenset[bytes]]:
        """Check what can be checked from stored (and, if allowed, held) data.

        Returns (error, covered fruits not stored yet). With ``allow_pending`` the
        parent anchor may be a held anchor, and a parent candidate may be missing only
        if it is itself a missing covered fruit of this anchor or of a held ancestor.
        """

        none: frozenset[bytes] = frozenset()
        is_genesis_anchor = anchor.genesis_commitment != bytes(HASH_LEN_BYTES)
        if anchor.header.timestamp_ms > _now_ms() + MAX_FUTURE_DRIFT_MS:
            return "anchor_time_too_new", none
        if is_genesis_anchor:
            if next(self.store.items(COLUMN_BODIES), None) is not None:
                return "genesis_not_first", none
            if self.config.expected_genesis_hash is None:
                return "missing_expected_genesis_hash", none
            if anchor.block_hash() != self.config.expected_genesis_hash:
                return "wrong_genesis", none
            return None, none

        history = self._anchor_history(
            anchor.header.parent_anchor,
            limit=ANCHOR_HISTORY_LOOKBACK,
            include_pending=allow_pending,
        )
        if history is None:
            return "missing_anchor_parent", none
        if history and anchor.header.timestamp_ms <= history[-1].timestamp_ms:
            return "anchor_time_not_increasing", none
        anchor_mtp = _anchor_median_time_past(history)
        if anchor_mtp is not None and anchor.header.timestamp_ms <= anchor_mtp:
            return "anchor_time_too_old", none
        if verify_pow and not self._verify_pow(
            anchor.header.to_pow_header(), next_anchor_target(history)
        ):
            return "anchor_pow_invalid", none

        missing = frozenset(
            fruit_hash
            for fruit_hash in anchor.covered_fruit_hashes
            if self._load_fruit(fruit_hash) is None
        )
        if missing and not allow_pending:
            return "missing_covered_fruit", none
        deferred = set(missing)
        for held_hash in self._pending_ancestors(anchor.header.parent_anchor):
            deferred.update(self._pending_anchors[held_hash].missing_fruits)
        for parent_candidate_hash in anchor.parent_candidate_hashes:
            if parent_candidate_hash in deferred:
                continue
            if self._load_fruit(parent_candidate_hash) is None:
                return "missing_parent_candidate", none
        return None, missing

    def _validate_fruit_dependencies(self, fruit: Fruit) -> tuple[str | None, tuple[bytes, ...]]:
        if fruit.header.timestamp_ms > _now_ms() + MAX_FUTURE_DRIFT_MS:
            return "fruit_time_too_new", ()
        latest_anchor = self._load_anchor(fruit.header.latest_anchor)
        if latest_anchor is None:
            return "missing_latest_anchor", ()

        parent_candidates = latest_anchor.parent_candidate_hashes
        try:
            effective_parents = fruit.header.effective_parent_hashes(parent_candidates)
        except ValueError:
            return "bad_parent_bitmap", ()

        selected_parent = fruit.header.parent_selected
        if selected_parent == GENESIS_PARENT_HASH:
            # A first (root) fruit is valid only while the named anchor branch has covered
            # no fruit yet, i.e. commits an empty candidate list. This depends on committed
            # data only, so competing first fruits are judged identically by every node in
            # any receipt order; GHOSTDAG and the anchor chain then choose between them.
            if parent_candidates:
                return "genesis_fruit_parent_not_first", ()
        elif self._load_fruit(selected_parent) is None:
            return "missing_fruit_parent", ()

        for parent_hash in effective_parents[1:]:
            if self._load_fruit(parent_hash) is None:
                return "missing_fruit_parent", ()
        for parent_hash in effective_parents:
            if parent_hash == GENESIS_PARENT_HASH:
                continue
            parent = self._load_fruit(parent_hash)
            if parent is None:
                return "missing_fruit_parent", ()
            if fruit.header.timestamp_ms <= parent.header.timestamp_ms:
                return "fruit_time_not_after_parent", ()

        selected_chain_timestamps = self._fruit_selected_chain_timestamps(selected_parent)
        if selected_chain_timestamps and fruit.header.timestamp_ms <= _median_int(
            selected_chain_timestamps
        ):
            return "fruit_time_too_old", ()
        return None, parent_candidates

    def _verify_pow(self, header: PowHeader, target: bytes) -> bool:
        try:
            return self._pow_verifier(header, target, self._pow_backend)
        except (TypeError, ValueError, RuntimeError):
            return False

    def _anchor_position(
        self,
        anchor: Anchor,
        *,
        include_pending: bool = False,
    ) -> tuple[int | None, bytes | None, int | None]:
        is_genesis_anchor = anchor.genesis_commitment != bytes(HASH_LEN_BYTES)
        if is_genesis_anchor:
            return 0, ANCHOR_INITIAL_TARGET_LE, 0
        parent_meta = self._anchor_meta(anchor.header.parent_anchor)
        if parent_meta is None and include_pending:
            held_parent = self._pending_anchors.get(anchor.header.parent_anchor)
            parent_meta = None if held_parent is None else held_parent.meta
        if parent_meta is None:
            return None, None, None
        history = self._anchor_history(
            anchor.header.parent_anchor,
            limit=ANCHOR_HISTORY_LOOKBACK,
            include_pending=include_pending,
        )
        if history is None:
            return None, None, None
        return parent_meta.height + 1, next_anchor_target(history), parent_meta.cumulative_work

    def _anchor_history(
        self,
        tip_hash: bytes,
        *,
        limit: int | None = None,
        include_pending: bool = False,
    ) -> tuple[AnchorRecord, ...] | None:
        """Return up to ``limit`` anchor records ending at ``tip_hash``, oldest first.

        With ``include_pending`` the walk may pass through held (pending) anchors,
        whose metadata was derived when their PoW was verified.
        """

        if tip_hash == GENESIS_PARENT_HASH:
            return None
        chain: list[tuple[bytes, Anchor, _AnchorMeta | None]] = []
        seen: set[bytes] = set()
        current_hash = tip_hash
        while current_hash != GENESIS_PARENT_HASH:
            if current_hash in seen:
                return None
            seen.add(current_hash)
            anchor = self._load_anchor(current_hash)
            held_meta: _AnchorMeta | None = None
            if anchor is None and include_pending:
                held = self._pending_anchors.get(current_hash)
                if held is not None:
                    anchor, held_meta = held.anchor, held.meta
            if anchor is None:
                return None
            chain.append((current_hash, anchor, held_meta))
            if limit is not None and len(chain) >= limit:
                break
            current_hash = anchor.header.parent_anchor

        history: list[AnchorRecord] = []
        for anchor_hash, anchor, held_meta in reversed(chain):
            meta = held_meta if held_meta is not None else self._anchor_meta(anchor_hash)
            if meta is None:
                return None
            try:
                history.append(
                    AnchorRecord(
                        anchor_hash=anchor_hash,
                        parent_anchor=anchor.header.parent_anchor,
                        timestamp_ms=anchor.header.timestamp_ms,
                        target=meta.target,
                    )
                )
            except (TypeError, ValueError):
                return None
        return tuple(history)

    def _anchor_chain_hashes(self, tip_hash: bytes) -> tuple[bytes, ...] | None:
        if tip_hash == GENESIS_PARENT_HASH:
            return ()
        chain: list[bytes] = []
        seen: set[bytes] = set()
        current_hash = tip_hash
        while current_hash != GENESIS_PARENT_HASH:
            if current_hash in seen:
                return None
            seen.add(current_hash)
            anchor = self._load_anchor(current_hash)
            if anchor is None:
                return None
            chain.append(current_hash)
            current_hash = anchor.header.parent_anchor
        return tuple(reversed(chain))

    def _rebuild_anchor_branch_state(self, tip_hash: bytes) -> _AnchorBranchState | None:
        """Return a private copy of the post-state of ``tip_hash``.

        Walks back only to the nearest cached ancestor state (normally the parent is
        cached), so extending the active chain does not replay it from genesis.
        """

        pending: list[tuple[bytes, Anchor]] = []
        seen: set[bytes] = set()
        base: _AnchorBranchState | None = None
        current_hash = tip_hash
        while current_hash != GENESIS_PARENT_HASH:
            cached = self._branch_state_cache.get(current_hash)
            if cached is not None:
                self._branch_state_cache.move_to_end(current_hash)
                base = cached.copy()
                break
            if current_hash in seen:
                return None
            seen.add(current_hash)
            anchor = self._load_anchor(current_hash)
            if anchor is None:
                return None
            pending.append((current_hash, anchor))
            current_hash = anchor.header.parent_anchor

        state = _empty_anchor_branch_state() if base is None else base
        for anchor_hash, anchor in reversed(pending):
            meta = self._anchor_meta(anchor_hash)
            if meta is None:
                return None
            apply_result = self._apply_anchor_to_branch(
                anchor,
                anchor_hash=anchor_hash,
                anchor_height=meta.height,
                anchor_target=meta.target,
                state=state,
            )
            if apply_result is not None:
                return None
        if pending:
            self._cache_branch_state(tip_hash, state)
        return state

    def _branch_state_view(self, tip_hash: bytes) -> _AnchorBranchState | None:
        """Return the post-state of ``tip_hash`` for read-only use.

        Unlike ``_rebuild_anchor_branch_state`` this does not copy a cached state, so
        callers MUST NOT mutate the result (wrap its UTXO set in ``_OverlayUTXOView``).
        """

        cached = self._branch_state_cache.get(tip_hash)
        if cached is not None:
            self._branch_state_cache.move_to_end(tip_hash)
            return cached
        return self._rebuild_anchor_branch_state(tip_hash)

    def _cache_branch_state(self, anchor_hash: bytes, state: _AnchorBranchState) -> None:
        self._branch_state_cache[anchor_hash] = state.copy()
        self._branch_state_cache.move_to_end(anchor_hash)
        while len(self._branch_state_cache) > BRANCH_STATE_CACHE_SIZE:
            self._branch_state_cache.popitem(last=False)

    def _apply_anchor_to_branch(
        self,
        anchor: Anchor,
        *,
        anchor_hash: bytes,
        anchor_height: int,
        anchor_target: bytes,
        state: _AnchorBranchState,
    ) -> str | None:
        if anchor.genesis_commitment != bytes(HASH_LEN_BYTES):
            # Genesis contents are fixed by Anchor validation (root tree, zero floor).
            state.height = anchor_height
            state.policy = ShardPolicyState.genesis(
                ShardTree.deserialize(anchor.shard_tree_bytes),
                {entry.shard_id: entry.floor_matoms_per_kb for entry in anchor.fee_floor_entries},
            )
            return None

        transition = self._derive_anchor_transition(
            state,
            anchor.covered_fruit_hashes,
            anchor_height=anchor_height,
        )
        if transition.error is not None:
            return transition.error
        candidate_update = transition.candidate_update
        staged = transition.staged
        applied = transition.applied
        policy = transition.policy
        if candidate_update is None or staged is None or applied is None or policy is None:
            return "bad_anchor_transition"
        if anchor.parent_candidate_hashes != candidate_update.candidates:
            return "bad_parent_candidate_order"
        if anchor.header.utxo_state_root != state.utxo_set.merkle_root():
            return "bad_utxo_state_root"
        if anchor.shard_tree_bytes != policy.tree.serialize():
            return "bad_shard_tree"
        if anchor.fee_floor_entries != _fee_floor_entries(policy):
            return "bad_fee_floor_entries"

        claim_result, reward_utxos, minted_increment, claimed_fruits = self._claim_anchor_rewards(
            anchor,
            anchor_hash=anchor_hash,
            anchor_height=anchor_height,
            anchor_target=anchor_target,
            effective_tips=applied.effective_tips,
            staged=staged,
            minted_supply=state.minted_supply,
            claimed_fruits=state.claimed_fruits,
        )
        if claim_result is not None:
            return claim_result
        for utxo in reward_utxos:
            staged.add(utxo)

        state.height = anchor_height
        state.policy = policy
        state.utxo_set = staged
        state.minted_supply += minted_increment
        for fruit_hash in claimed_fruits:
            state.claimed_fruits[fruit_hash] = anchor_height
        state.confirmed_tx_ids.update(applied.confirmed_tx_ids)
        state.covered_closure.update(candidate_update.closure_additions)
        state.frontier = set(candidate_update.frontier)
        return None

    def _derive_anchor_transition(
        self,
        state: _AnchorBranchState,
        covered_fruit_hashes: tuple[bytes, ...],
        *,
        anchor_height: int,
    ) -> _AnchorTransition:
        """Apply covered fruits to a staged copy of ``state`` and derive commitments."""

        candidate_update = self._parent_candidate_update(state, covered_fruit_hashes)
        if candidate_update is None:
            return _AnchorTransition("bad_parent_candidate_order")
        staged = UTXOSet(state.utxo_set.utxos())
        applied = self._apply_anchor_fruits(
            covered_fruit_hashes,
            staged=staged,
            shard_tree=state.shard_tree,
            fee_floors=state.fee_floors,
            validation_anchor_height=anchor_height,
            confirmed_tx_ids=state.confirmed_tx_ids,
        )
        if applied.error is not None:
            return _AnchorTransition(applied.error)
        policy = next_shard_policy_state(state.policy, applied.stats)
        return _AnchorTransition(None, candidate_update, staged, applied, policy)

    def _active_chain_batch(self, tip_hash: bytes, state: _AnchorBranchState) -> StorageBatch:
        utxo_by_key = {utxo.outpoint_key(): utxo.to_bytes() for utxo in state.utxo_set.utxos()}
        fee_floor_by_key = {
            shard_id.to_bytes(4, "little"): floor.to_bytes(8, "little")
            for shard_id, floor in sorted(state.fee_floors.items())
        }
        claim_by_key = {
            _fruit_coinbase_claimed_key(fruit_hash): _u64(height)
            for fruit_hash, height in sorted(state.claimed_fruits.items())
        }

        existing_utxos = dict(self.store.items(COLUMN_UTXO))
        existing_fee_floor_keys = {key for key, _value in self.store.items(COLUMN_FEE_FLOORS)}
        existing_claims = dict(
            self.store.items_with_prefix(COLUMN_DAG, FRUIT_COINBASE_CLAIMED_PREFIX)
        )

        puts = [
            BatchPut(COLUMN_DAG, ANCHOR_HEIGHT_KEY, _u64(state.height)),
            BatchPut(COLUMN_DAG, ANCHOR_TIP_KEY, tip_hash),
            BatchPut(COLUMN_DAG, MINTED_SUPPLY_KEY, _u64(state.minted_supply)),
            BatchPut(COLUMN_SHARD_TREE, b"current", state.shard_tree.serialize()),
        ]
        puts.extend(
            BatchPut(COLUMN_UTXO, key, value)
            for key, value in utxo_by_key.items()
            if existing_utxos.get(key) != value
        )
        puts.extend(
            BatchPut(COLUMN_FEE_FLOORS, key, value) for key, value in fee_floor_by_key.items()
        )
        puts.extend(
            BatchPut(COLUMN_DAG, key, value)
            for key, value in claim_by_key.items()
            if existing_claims.get(key) != value
        )

        deletes = [
            BatchDelete(COLUMN_UTXO, key) for key in existing_utxos if key not in utxo_by_key
        ]
        deletes.extend(
            BatchDelete(COLUMN_FEE_FLOORS, key)
            for key in existing_fee_floor_keys
            if key not in fee_floor_by_key
        )
        deletes.extend(
            BatchDelete(COLUMN_DAG, key) for key in existing_claims if key not in claim_by_key
        )
        deletes.extend(BatchDelete(COLUMN_MEMPOOL, tx_id) for tx_id in state.confirmed_tx_ids)
        return StorageBatch(puts=tuple(puts), deletes=tuple(deletes))

    def _best_anchor_tip(self, *, extra: tuple[bytes, _AnchorMeta] | None = None) -> bytes | None:
        best_hash: bytes | None = None
        best_meta: _AnchorMeta | None = None
        extra_hash = None if extra is None else extra[0]
        extra_meta = None if extra is None else extra[1]
        for block_hash in self._stored_anchor_hashes():
            meta = extra_meta if block_hash == extra_hash else self._anchor_meta(block_hash)
            if meta is None:
                continue
            if _is_better_anchor_tip(block_hash, meta, best_hash, best_meta):
                best_hash = block_hash
                best_meta = meta
        if extra is not None and _is_better_anchor_tip(extra[0], extra[1], best_hash, best_meta):
            return extra[0]
        return best_hash

    def _fruit_selected_chain_timestamps(self, tip_hash: bytes) -> tuple[int, ...]:
        if tip_hash == GENESIS_PARENT_HASH:
            return ()
        timestamps: list[int] = []
        seen: set[bytes] = set()
        current_hash = tip_hash
        while current_hash != GENESIS_PARENT_HASH and len(timestamps) < MEDIAN_TIME_PAST_WINDOW:
            if current_hash in seen:
                return ()
            seen.add(current_hash)
            fruit = self._load_fruit(current_hash)
            if fruit is None:
                return ()
            timestamps.append(fruit.header.timestamp_ms)
            current_hash = fruit.header.parent_selected
        return tuple(timestamps)

    def _has_kind(self, prefix: bytes, block_hash: bytes) -> bool:
        """Return whether ``block_hash`` is tagged as this kind in the explicit index.

        Bodies of both kinds share COLUMN_BODIES; the index written in the same atomic
        batch as the body is the authority on which decoder applies (no trial parsing).
        """

        if not isinstance(block_hash, bytes) or len(block_hash) != HASH_LEN_BYTES:
            return False
        return self.store.get(COLUMN_DAG, prefix + block_hash) is not None

    def _stored_anchor_hashes(self) -> tuple[bytes, ...]:
        return tuple(
            key[len(ANCHOR_KIND_PREFIX) :]
            for key, _value in self.store.items_with_prefix(COLUMN_DAG, ANCHOR_KIND_PREFIX)
        )

    def _ensure_kind_index(self) -> None:
        """Build the fruit/anchor kind index once for stores written before it existed."""

        if self.store.get(COLUMN_DAG, KIND_INDEX_MARKER_KEY) is not None:
            return
        puts = [BatchPut(COLUMN_DAG, KIND_INDEX_MARKER_KEY, b"\x01")]
        for block_hash, body in self.store.items(COLUMN_BODIES):
            if _decode_fruit_body(body) is not None:
                puts.append(BatchPut(COLUMN_DAG, FRUIT_KIND_PREFIX + block_hash, b""))
            elif _decode_anchor_body(body) is not None:
                puts.append(BatchPut(COLUMN_DAG, ANCHOR_KIND_PREFIX + block_hash, b""))
        self.store.write_batch(StorageBatch(puts=tuple(puts), deletes=()))

    def _load_anchor(self, block_hash: bytes) -> Anchor | None:
        if block_hash == GENESIS_PARENT_HASH:
            return None
        if not self._has_kind(ANCHOR_KIND_PREFIX, block_hash):
            return None
        try:
            body = self.store.get_body_bytes(block_hash)
        except (TypeError, ValueError):
            return None
        if body is None:
            return None
        try:
            return Anchor.deserialize(body)
        except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError):
            return None

    def _load_fruit(self, block_hash: bytes) -> Fruit | None:
        if block_hash == GENESIS_PARENT_HASH:
            return None
        if not self._has_kind(FRUIT_KIND_PREFIX, block_hash):
            return None
        try:
            body = self.store.get_body_bytes(block_hash)
        except (TypeError, ValueError):
            return None
        if body is None:
            return None
        try:
            return Fruit.deserialize(body)
        except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError):
            return None

    def _apply_anchor_fruits(
        self,
        covered_fruit_hashes: tuple[bytes, ...],
        *,
        staged: UTXOSet,
        shard_tree: ShardTree,
        fee_floors: Mapping[int, int],
        validation_anchor_height: int,
        confirmed_tx_ids: set[bytes],
    ) -> _CoveredApplyResult:
        ordered_fruit_hashes = self._canonical_covered_fruit_order(covered_fruit_hashes)
        if ordered_fruit_hashes is None:
            return _CoveredApplyResult("bad_covered_fruit_order", {}, (), ())

        spent_outpoints: set[Outpoint] = set()
        effective_tips: dict[bytes, int] = {}
        covered_tx_ids: set[bytes] = set()
        skipped_tx_ids: set[bytes] = set()
        stats: list[CoveredFruitStats] = []
        for fruit_hash in ordered_fruit_hashes:
            fruit = self._load_fruit(fruit_hash)
            if fruit is None:
                return _CoveredApplyResult("missing_covered_fruit", {}, (), ())
            fee_floor = fee_floors.get(fruit.header.shard_id, 0)
            try:
                txs = tuple(Transaction.from_bytes(raw) for raw in fruit.transactions)
            except (TypeError, ValueError, TxDecodeError):
                return _CoveredApplyResult("malformed_fruit_tx", {}, (), ())
            fruit_fees = 0
            for tx in txs[1:]:
                tx_id = tx.tx_id()
                if tx_id in confirmed_tx_ids or tx_id in covered_tx_ids:
                    # A transaction is applied at most once per branch. Concurrent fruits may
                    # legitimately carry the same mempool transaction; later copies are inert.
                    continue
                covered_tx_ids.add(tx_id)
                if any(
                    input_.previous_outpoint in spent_outpoints
                    or input_.previous_outpoint.tx_id in skipped_tx_ids
                    for input_ in tx.inputs
                ):
                    skipped_tx_ids.add(tx_id)
                    continue
                result, tip_matoms, fee_matoms = _apply_spend_tx(
                    staged,
                    tx,
                    shard_tree=shard_tree,
                    required_shard_id=fruit.header.shard_id,
                    fee_floor_matoms_per_kb=fee_floor,
                    current_time_ms=fruit.header.timestamp_ms,
                    current_height=validation_anchor_height,
                )
                if result is not None:
                    return _CoveredApplyResult(result, {}, (), ())
                for input_ in tx.inputs:
                    spent_outpoints.add(input_.previous_outpoint)
                for output_index, _output in enumerate(tx.outputs):
                    try:
                        staged.add(_utxo_from_output(tx, output_index))
                    except (KeyError, ValueError):
                        return _CoveredApplyResult("duplicate_tx_outpoint", {}, (), ())
                effective_tips[fruit_hash] = effective_tips.get(fruit_hash, 0) + tip_matoms
                fruit_fees += fee_matoms
            stats.append(
                CoveredFruitStats(
                    shard_id=fruit.header.shard_id,
                    payload_bytes=fruit_payload_size_bytes(fruit.transactions),
                    fees_matoms=fruit_fees,
                )
            )

        return _CoveredApplyResult(
            None,
            effective_tips,
            tuple(sorted(covered_tx_ids)),
            tuple(stats),
        )

    def _canonical_covered_fruit_order(
        self,
        covered_fruit_hashes: tuple[bytes, ...],
    ) -> tuple[bytes, ...] | None:
        dag = self._fruit_dag()
        if dag is None:
            return None
        metadata = dag.ghostdag_metadata(self._ghostdag_k())
        covered = set(covered_fruit_hashes)
        if not covered.issubset(metadata):
            return None
        return tuple(
            sorted(
                covered,
                key=lambda fruit_hash: (
                    metadata[fruit_hash].blue_score,
                    dag.get_block(fruit_hash).timestamp_ms,
                    fruit_hash,
                ),
            )
        )

    def _parent_candidate_update(
        self,
        state: _AnchorBranchState,
        covered_fruit_hashes: Iterable[bytes],
    ) -> _ParentCandidateUpdate | None:
        """Derive the canonical parent-candidate list from committed branch data only.

        The candidate set is the frontier of the past-closure of every fruit covered by
        the anchor chain ending at this anchor. It depends only on the covered fruits,
        their (stored, PoW-checked) ancestry and the parent branch state, so every node
        that can validate the anchor derives the same list regardless of which other
        fruits it happens to hold.
        """

        dag = self._fruit_dag()
        if dag is None:
            return None
        closure = state.covered_closure
        additions: set[bytes] = set()
        stack = [fruit_hash for fruit_hash in covered_fruit_hashes if fruit_hash not in closure]
        while stack:
            fruit_hash = stack.pop()
            if fruit_hash in additions or fruit_hash in closure:
                continue
            if not dag.has_block(fruit_hash):
                return None
            additions.add(fruit_hash)
            stack.extend(
                parent
                for parent in dag.get_block(fruit_hash).parents
                if parent not in closure and parent not in additions
            )
        referenced: set[bytes] = set()
        for fruit_hash in additions:
            referenced.update(dag.get_block(fruit_hash).parents)
        frontier = (state.frontier | additions) - referenced
        if not frontier:
            return _ParentCandidateUpdate(frozenset(additions), frozenset(), ())
        metadata = dag.ghostdag_metadata(self._ghostdag_k())
        candidates = tuple(
            sorted(
                frontier,
                key=lambda fruit_hash: (-metadata[fruit_hash].blue_score, fruit_hash),
            )[:PARENT_CANDIDATE_MAX_COUNT]
        )
        return _ParentCandidateUpdate(frozenset(additions), frozenset(frontier), candidates)

    def anchor_template(
        self,
        parent_anchor: bytes,
        covered_fruit_hashes: Iterable[bytes],
    ) -> AnchorTemplate:
        """Return the branch-derived body fields for an anchor on ``parent_anchor``.

        Anchor miners use this to fill ``parent_candidate_hashes`` and the shard-tree and
        fee-floor commitments that consensus recomputes for the covered fruit set. A
        covered set whose anchor could not fit under ``MAX_ANCHOR_BODY_BYTES`` (the same
        bound consensus and gossip enforce) is refused; reward outputs must fit in the
        remaining budget.
        """

        with self._state_lock:
            _require_hash("parent_anchor", parent_anchor)
            covered = tuple(sorted(set(covered_fruit_hashes)))
            parent_meta = self._anchor_meta(parent_anchor)
            state = self._rebuild_anchor_branch_state(parent_anchor)
            if parent_meta is None or state is None:
                raise ValueError("parent_anchor is unknown or invalid")
            transition = self._derive_anchor_transition(
                state,
                covered,
                anchor_height=parent_meta.height + 1,
            )
            if (
                transition.error is not None
                or transition.candidate_update is None
                or transition.policy is None
            ):
                raise ValueError(f"covered fruits cannot be anchored: {transition.error}")
            shard_tree_bytes = transition.policy.tree.serialize()
            fee_floor_entries = _fee_floor_entries(transition.policy)
            body_size = anchor_body_size_bytes(
                covered_fruit_count=len(covered),
                parent_candidate_count=len(transition.candidate_update.candidates),
                shard_tree_len=len(shard_tree_bytes),
                fee_floor_count=len(fee_floor_entries),
            )
            if body_size > MAX_ANCHOR_BODY_BYTES:
                raise ValueError("covered fruit set exceeds MAX_ANCHOR_BODY_BYTES")
            return AnchorTemplate(
                parent_anchor=parent_anchor,
                height=parent_meta.height + 1,
                covered_fruit_hashes=covered,
                parent_candidate_hashes=transition.candidate_update.candidates,
                shard_tree_bytes=shard_tree_bytes,
                fee_floor_entries=fee_floor_entries,
                utxo_state_root=state.utxo_set.merkle_root(),
            )

    def _fruit_dag(self) -> BlockDAG | None:
        if self._fruit_dag_cache is not None:
            return self._fruit_dag_cache

        fruits: dict[bytes, Fruit] = {}
        for fruit_hash in self._stored_fruit_hashes():
            fruit = self._load_fruit(fruit_hash)
            if fruit is None:
                return None
            fruits[fruit_hash] = fruit

        dag = BlockDAG()
        visiting: set[bytes] = set()
        visited: set[bytes] = set()

        def add_fruit(fruit_hash: bytes) -> bool:
            if fruit_hash in visited:
                return True
            if fruit_hash in visiting:
                return False
            fruit = fruits.get(fruit_hash)
            if fruit is None:
                return False
            parents = self._fruit_parents_for_dag(fruit)
            if parents is None:
                return False
            visiting.add(fruit_hash)
            for parent_hash in parents:
                if not add_fruit(parent_hash):
                    visiting.remove(fruit_hash)
                    return False
            visiting.remove(fruit_hash)
            try:
                dag.add_fruit(
                    fruit_hash,
                    parents,
                    timestamp_ms=fruit.header.timestamp_ms,
                )
            except (KeyError, TypeError, ValueError):
                return False
            visited.add(fruit_hash)
            return True

        for fruit_hash in sorted(fruits, key=lambda item: (fruits[item].header.timestamp_ms, item)):
            if not add_fruit(fruit_hash):
                return None
        self._fruit_dag_cache = dag
        return dag

    def _invalidate_fruit_dag_cache(self) -> None:
        self._fruit_dag_cache = None

    def _add_fruit_to_dag_cache(self, fruit_hash: bytes, fruit: Fruit) -> None:
        dag = self._fruit_dag_cache
        if dag is None:
            return
        parents = self._fruit_parents_for_dag(fruit)
        if parents is None:
            self._invalidate_fruit_dag_cache()
            return
        try:
            dag.add_fruit(fruit_hash, parents, timestamp_ms=fruit.header.timestamp_ms)
        except (KeyError, TypeError, ValueError):
            self._invalidate_fruit_dag_cache()

    def _ghostdag_k(self) -> int:
        return DYNAMIC_K_MIN

    def _stored_fruit_hashes(self) -> tuple[bytes, ...]:
        return tuple(
            key[len(FRUIT_KIND_PREFIX) :]
            for key, _value in self.store.items_with_prefix(COLUMN_DAG, FRUIT_KIND_PREFIX)
        )

    def _best_fruit_tip(self, dag: BlockDAG) -> bytes | None:
        if len(dag) == 0:
            return None
        metadata = dag.ghostdag_metadata(self._ghostdag_k())
        return sorted(
            metadata,
            key=lambda fruit_hash: (
                -metadata[fruit_hash].blue_score,
                -dag.get_block(fruit_hash).timestamp_ms,
                fruit_hash,
            ),
        )[0]

    def _fruit_parents_for_dag(self, fruit: Fruit) -> tuple[bytes, ...] | None:
        latest_anchor = self._load_anchor(fruit.header.latest_anchor)
        if latest_anchor is None:
            return None
        try:
            parents = fruit.header.effective_parent_hashes(latest_anchor.parent_candidate_hashes)
        except ValueError:
            return None
        return tuple(parent_hash for parent_hash in parents if parent_hash != GENESIS_PARENT_HASH)

    def _claim_anchor_rewards(
        self,
        anchor: Anchor,
        *,
        anchor_hash: bytes,
        anchor_height: int,
        anchor_target: bytes,
        effective_tips: dict[bytes, int],
        staged: UTXOSet,
        minted_supply: int,
        claimed_fruits: Mapping[bytes, int],
    ) -> tuple[str | None, tuple[UTXO, ...], int, tuple[bytes, ...]]:
        if not anchor.covered_fruit_hashes:
            return None, (), 0, ()

        claim_error = _anchor_reward_claim_error(
            anchor,
            anchor_height=anchor_height,
            anchor_target=anchor_target,
            minted_supply=minted_supply,
            claimed_fruits=claimed_fruits,
        )
        if claim_error is not None:
            return claim_error, (), 0, ()
        interval_subsidy = interval_subsidy_matoms(anchor_height, minted_supply)
        anchor_reward_claim = _output_sum(anchor.anchor_reward_outputs)
        metas: dict[bytes, _FruitMeta] = {}
        coinbases: dict[bytes, Transaction] = {}
        reward_keys: dict[bytes, bytes] = {}
        for fruit_hash in anchor.covered_fruit_hashes:
            meta = self._fruit_meta(fruit_hash)
            if meta is None:
                return "missing_fruit_metadata", (), 0, ()
            fruit = self._load_fruit(fruit_hash)
            if fruit is None:
                return "missing_covered_fruit", (), 0, ()
            try:
                coinbase = Transaction.from_bytes(fruit.transactions[0])
            except (TypeError, ValueError, TxDecodeError):
                return "malformed_fruit_tx", (), 0, ()
            metas[fruit_hash] = meta
            coinbases[fruit_hash] = coinbase
            reward_keys[fruit_hash] = _coinbase_reward_key(coinbase)

        assignments = fruit_subsidy_assignments(
            reward_keys,
            interval_subsidy=interval_subsidy,
            anchor_target=anchor_target,
        )
        maturity_height = coinbase_maturity_height(anchor_height)
        reward_utxos: list[UTXO] = []
        seen_reward_outpoints: set[Outpoint] = set()
        newly_claimed: list[bytes] = []
        minted_increment = anchor_reward_claim
        for fruit_hash in anchor.covered_fruit_hashes:
            meta = metas[fruit_hash]
            realized_tip_matoms = effective_tips.get(fruit_hash, 0)
            allowed_claim = assignments[fruit_hash] + realized_tip_matoms
            if meta.coinbase_claim_matoms > allowed_claim:
                return "coinbase_too_large", (), 0, ()
            minted_increment += max(0, meta.coinbase_claim_matoms - realized_tip_matoms)
            coinbase = coinbases[fruit_hash]
            for output_index, _output in enumerate(coinbase.outputs):
                utxo = _utxo_from_output(
                    coinbase,
                    output_index,
                    min_lockheight=maturity_height,
                    outpoint_tx_id=fruit_coinbase_outpoint_tx_id(fruit_hash),
                )
                if utxo.outpoint in seen_reward_outpoints or staged.get(utxo.outpoint) is not None:
                    return "duplicate_coinbase_outpoint", (), 0, ()
                seen_reward_outpoints.add(utxo.outpoint)
                reward_utxos.append(utxo)
            newly_claimed.append(fruit_hash)

        for output_index, output in enumerate(anchor.anchor_reward_outputs):
            utxo = _utxo_from_anchor_output(
                anchor_hash,
                output_index,
                output,
                min_lockheight=maturity_height,
            )
            if utxo.outpoint in seen_reward_outpoints or staged.get(utxo.outpoint) is not None:
                return "duplicate_anchor_reward_outpoint", (), 0, ()
            seen_reward_outpoints.add(utxo.outpoint)
            reward_utxos.append(utxo)

        if minted_supply + minted_increment > MAX_SUPPLY_MATOMS:
            return "supply_cap_exceeded", (), 0, ()
        return None, tuple(reward_utxos), minted_increment, tuple(newly_claimed)

    def mempool_transactions(self) -> tuple[Transaction, ...]:
        """Return current mempool transactions in deterministic order."""

        with self._state_lock:
            return tuple(entry.tx for entry in self.mempool.entries())

    def _rebuild_mempool(self, transactions: Iterable[Transaction]) -> Mempool:
        mempool = Mempool(
            shard_tree=self.shard_tree,
            utxo_view=self.utxo_set,
            initial_fee_floors=self._stored_fee_floors(),
        )
        stale_tx_ids: list[bytes] = []
        for tx in transactions:
            result = mempool.add_tx(
                tx,
                utxo_view=self.utxo_set,
                current_time_ms=_now_ms(),
                current_height=self._mempool_lock_height(),
            )
            if not result.accepted:
                stale_tx_ids.append(tx.tx_id())
        for tx_id in stale_tx_ids:
            self.store.delete(COLUMN_MEMPOOL, tx_id)
        return mempool

    def _mempool_lock_height(self) -> int:
        """Height a pending tx is validated at: the next anchor that could cover it.

        Matches fruit validation (``covering_anchor_height``), so a matured coinbase or
        an expired lock is admitted to the mempool exactly when a fruit could include it.
        """

        return self._anchor_height() + 1

    def current_time_ms(self) -> int:
        """Wall-clock time that mempool admission checks ``locktime_ms`` against."""

        return _now_ms()

    def current_height(self) -> int:
        """Lock height that mempool admission checks ``lockheight`` against.

        This is the next anchor height (see ``_mempool_lock_height``), so RPC balance
        queries report an output as spendable exactly when ``sendrawtx`` accepts it.
        """

        return self._mempool_lock_height()

    def _stored_fee_floors(self) -> dict[int, int]:
        floors: dict[int, int] = {}
        for key, value in self.store.items(COLUMN_FEE_FLOORS):
            if len(key) != 4 or len(value) != U64_BYTES:
                continue
            floors[int.from_bytes(key, "little")] = int.from_bytes(value, "little")
        return floors

    def _fruit_meta(self, fruit_hash: bytes) -> _FruitMeta | None:
        return _decode_fruit_meta(self.store.get(COLUMN_DAG, _fruit_meta_key(fruit_hash)))

    def _anchor_meta(self, anchor_hash: bytes) -> _AnchorMeta | None:
        stored = _decode_anchor_meta(self.store.get(COLUMN_DAG, _anchor_meta_key(anchor_hash)))
        if stored is not None:
            return stored
        return self._derive_anchor_meta(anchor_hash)

    def _derive_anchor_meta(self, anchor_hash: bytes) -> _AnchorMeta | None:
        chain_hashes = self._anchor_chain_hashes(anchor_hash)
        if not chain_hashes:
            return None
        history: list[AnchorRecord] = []
        cumulative_work = 0
        for chain_hash in chain_hashes:
            anchor = self._load_anchor(chain_hash)
            if anchor is None:
                return None
            target = (
                ANCHOR_INITIAL_TARGET_LE
                if anchor.genesis_commitment != bytes(HASH_LEN_BYTES)
                else next_anchor_target(history)
            )
            try:
                record = AnchorRecord(
                    anchor_hash=chain_hash,
                    parent_anchor=anchor.header.parent_anchor,
                    timestamp_ms=anchor.header.timestamp_ms,
                    target=target,
                )
            except (TypeError, ValueError):
                return None
            history.append(record)
            cumulative_work += anchor_work_weight(record.target)
        return _AnchorMeta(
            height=len(history) - 1,
            target=history[-1].target,
            cumulative_work=cumulative_work,
        )

    def _anchor_height(self) -> int:
        return _decode_u64_or_zero(self.store.get(COLUMN_DAG, ANCHOR_HEIGHT_KEY))

    def sync_from(self, other: TensorPowNode) -> None:
        """Synchronize local storage from another node."""

        if not isinstance(other, TensorPowNode):
            raise TypeError("other must be TensorPowNode")
        if other is self:
            return
        first_lock, second_lock = (
            (self._state_lock, other._state_lock)
            if id(self) < id(other)
            else (other._state_lock, self._state_lock)
        )
        with first_lock, second_lock:
            puts: list[BatchPut] = []
            deletes: list[BatchDelete] = []
            for column in STORAGE_COLUMNS:
                source_items = dict(other.store.items(column))
                target_items = dict(self.store.items(column))
                puts.extend(BatchPut(column, key, value) for key, value in source_items.items())
                deletes.extend(
                    BatchDelete(column, key) for key in target_items if key not in source_items
                )
            self.store.write_batch(StorageBatch(puts=tuple(puts), deletes=tuple(deletes)))
            self._invalidate_fruit_dag_cache()
            self._branch_state_cache.clear()
            self._clear_pending_anchors()
            self._ensure_kind_index()
            self.shard_tree = self.store.get_shard_tree() or ShardTree()
            self.utxo_set = UTXOSet(self.store.utxos())
            self.mempool = self._rebuild_mempool(self.store.mempool_txs())

    def get_block(self, block_hash: bytes) -> bytes | None:
        """Return canonical block body bytes by hash."""

        with self._state_lock:
            return self.store.get_body_bytes(block_hash)

    def get_tx(self, tx_id: bytes) -> Transaction | None:
        """Return a mempool transaction by id, if present."""

        with self._state_lock:
            tx = self.mempool.get(tx_id)
            if tx is not None:
                return tx
            raw = self.store.get(COLUMN_MEMPOOL, tx_id)
            return None if raw is None else Transaction.from_bytes(raw)

    def get_finality(self, block_hash: bytes) -> dict[str, object]:
        """Return node-derived finality information for a known fruit block."""

        with self._state_lock:
            if not isinstance(block_hash, bytes) or len(block_hash) != HASH_LEN_BYTES:
                raise ValueError("block_hash must be 32 bytes")
            fruit = self._load_fruit(block_hash)
            if fruit is None:
                return _finality_result(block_hash, seen=False)

            dag = self._fruit_dag()
            if dag is None or not dag.has_block(block_hash):
                return _finality_result(block_hash, seen=True)
            tip = self._best_fruit_tip(dag)
            blue_depth_value = (
                0
                if tip is None
                else blue_depth(
                    dag,
                    block_hash,
                    tip,
                    self._ghostdag_k(),
                )
            )
            covering_height = _decode_optional_u64(
                self.store.get(COLUMN_DAG, _fruit_coinbase_claimed_key(block_hash))
            )
            anchor_depth_value = anchor_depth(covering_height, self._anchor_height())
            return _finality_result(
                block_hash,
                seen=True,
                blue_depth_value=blue_depth_value,
                anchor_depth_value=anchor_depth_value,
            )

    getfinality = get_finality

    def status(self) -> dict[str, int | bool | str]:
        """Return a compact node status object for CLI/RPC."""

        with self._state_lock:
            return {
                "blocks": sum(1 for _ in self.store.items(COLUMN_BODIES)),
                "mempool": len(self.mempool),
                "peers": 0 if self.network_node is None else 1,
                "running": self.running,
                "shard_leaves": len(self.shard_tree.leaf_shard_ids),
                "utxos": len(self.utxo_set),
            }


def write_default_config(path: str | Path, config: TensorPowConfig | None = None) -> Path:
    """Write a default ``tensorpow.toml`` file."""

    target = Path(path)
    if target.is_dir():
        target = target / DEFAULT_CONFIG_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    config = TensorPowConfig() if config is None else config
    target.write_text(config.to_toml(), encoding="utf-8")
    return target


class _MutableUTXOView(Protocol):
    def get(self, outpoint: Outpoint) -> UTXO | None: ...

    def add(self, utxo: UTXO) -> None: ...

    def remove(self, outpoint: Outpoint) -> UTXO: ...


class _OverlayUTXOView:
    """Copy-on-write view over a UTXO set for validating one fruit without cloning it."""

    def __init__(self, base: UTXOSet) -> None:
        self._base = base
        self._added: dict[Outpoint, UTXO] = {}
        self._removed: set[Outpoint] = set()

    def get(self, outpoint: Outpoint) -> UTXO | None:
        added = self._added.get(outpoint)
        if added is not None:
            return added
        if outpoint in self._removed:
            return None
        return self._base.get(outpoint)

    def add(self, utxo: UTXO) -> None:
        if self.get(utxo.outpoint) is not None:
            raise KeyError("outpoint already exists in UTXO view")
        self._added[utxo.outpoint] = utxo

    def remove(self, outpoint: Outpoint) -> UTXO:
        utxo = self.get(outpoint)
        if utxo is None:
            raise KeyError("outpoint is not present in UTXO view")
        if outpoint in self._added:
            del self._added[outpoint]
        if self._base.get(outpoint) is not None:
            self._removed.add(outpoint)
        return utxo


def _decode_fruit_body(body: bytes) -> Fruit | None:
    try:
        return Fruit.deserialize(body)
    except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError):
        return None


def _decode_anchor_body(body: bytes) -> Anchor | None:
    try:
        return Anchor.deserialize(body)
    except (TypeError, ValueError, BlockDecodeError, HeaderDecodeError):
        return None


def _apply_spend_tx(
    utxo_set: _MutableUTXOView,
    tx: Transaction,
    *,
    shard_tree: ShardTree,
    required_shard_id: int,
    fee_floor_matoms_per_kb: int,
    current_time_ms: int,
    current_height: int,
) -> tuple[str | None, int, int]:
    if shard_tree.route_tx(tx.tx_id()) != required_shard_id:
        return "wrong_shard", 0, 0
    try:
        check_locks(
            locktime_ms=tx.locktime_ms,
            lockheight=tx.lockheight,
            current_time_ms=current_time_ms,
            current_height=current_height,
        )
    except (TypeError, ValueError, ScriptError):
        return "tx_lock_unmatured", 0, 0
    seen: set[Outpoint] = set()
    spent: list[UTXO] = []
    for input_ in tx.inputs:
        outpoint = input_.previous_outpoint
        if outpoint in seen:
            return "duplicate_input", 0, 0
        seen.add(outpoint)
        utxo = utxo_set.get(outpoint)
        if utxo is None:
            return "missing_input", 0, 0
        spent.append(utxo)
    spent_amounts = tuple(utxo.amount_matoms for utxo in spent)
    for input_index, (input_, utxo) in enumerate(zip(tx.inputs, spent, strict=True)):
        if not verify_utxo_spend(
            utxo,
            input_.witness,
            tx.sighash(input_index, spent_amounts),
            sig_type=tx.sig_type,
            current_time_ms=current_time_ms,
            current_height=current_height,
        ):
            return "script_failed", 0, 0
    input_sum = sum(spent_amounts)
    output_sum = sum(output.amount_matoms for output in tx.outputs)
    if output_sum > input_sum:
        return "negative_fee", 0, 0
    fee_matoms = input_sum - output_sum
    tx_size_bytes = len(tx.to_bytes())
    if fee_matoms * BYTES_PER_KB // tx_size_bytes < fee_floor_matoms_per_kb:
        return "below_fee_floor", 0, 0
    burned = burned_fee_matoms(fee_floor_matoms_per_kb, tx_size_bytes)
    tip_matoms = max(0, fee_matoms - burned)
    for input_ in tx.inputs:
        utxo_set.remove(input_.previous_outpoint)
    return None, tip_matoms, fee_matoms


def _utxo_from_output(
    tx: Transaction,
    output_index: int,
    *,
    min_lockheight: int = 0,
    outpoint_tx_id: bytes | None = None,
) -> UTXO:
    output = tx.outputs[output_index]
    owner_pubkey_hash = output.payload[:32] if output.template_id == TEMPLATE_PKH else bytes(32)
    return UTXO(
        outpoint=Outpoint(tx.tx_id() if outpoint_tx_id is None else outpoint_tx_id, output_index),
        amount_matoms=output.amount_matoms,
        template_id=output.template_id,
        owner_pubkey_hash=owner_pubkey_hash,
        locktime_ms=output.locktime_ms,
        lockheight=max(output.lockheight, min_lockheight),
        payload=output.payload,
    )


def _utxo_from_anchor_output(
    anchor_hash: bytes,
    output_index: int,
    output: Output,
    *,
    min_lockheight: int = 0,
) -> UTXO:
    owner_pubkey_hash = output.payload[:32] if output.template_id == TEMPLATE_PKH else bytes(32)
    return UTXO(
        outpoint=Outpoint(anchor_reward_outpoint_tx_id(anchor_hash), output_index),
        amount_matoms=output.amount_matoms,
        template_id=output.template_id,
        owner_pubkey_hash=owner_pubkey_hash,
        locktime_ms=output.locktime_ms,
        lockheight=max(output.lockheight, min_lockheight),
        payload=output.payload,
    )


def _default_pow_verifier(header: PowHeader, target: bytes, backend: Backend) -> bool:
    return verify_pow(header, target, backend=backend)


def _anchor_reward_claim_error(
    anchor: Anchor,
    *,
    anchor_height: int,
    anchor_target: bytes,
    minted_supply: int,
    claimed_fruits: Mapping[bytes, int],
) -> str | None:
    """Reward checks that need only the parent post-state, never covered fruit bodies.

    The anchor pool is a function of the parent's minted supply, this anchor's height
    and target, and the covered-fruit *count*; the claimed set is keyed by covered-fruit
    ID. Full validation and the pre-hold check both use this one implementation.
    """

    if not anchor.covered_fruit_hashes:
        return None
    _fruit_pool, anchor_pool = reward_pools(
        fruit_count=len(anchor.covered_fruit_hashes),
        interval_subsidy=interval_subsidy_matoms(anchor_height, minted_supply),
        anchor_target=anchor_target,
    )
    try:
        anchor_reward_claim = _output_sum(anchor.anchor_reward_outputs)
    except ValueError:
        return "anchor_reward_too_large"
    if anchor_reward_claim > anchor_pool:
        return "anchor_reward_too_large"
    if any(fruit_hash in claimed_fruits for fruit_hash in anchor.covered_fruit_hashes):
        return "fruit_coinbase_already_claimed"
    return None


def _tx_output_sum(tx: Transaction) -> int:
    total = sum(output.amount_matoms for output in tx.outputs)
    if total > MAX_SUPPLY_MATOMS:
        raise ValueError("transaction output sum exceeds MAX_SUPPLY_MATOMS")
    return total


def _output_sum(outputs: tuple[Output, ...]) -> int:
    total = sum(output.amount_matoms for output in outputs)
    if total > MAX_SUPPLY_MATOMS:
        raise ValueError("output sum exceeds MAX_SUPPLY_MATOMS")
    return total


def _finality_result(
    block_hash: bytes,
    *,
    seen: bool,
    blue_depth_value: int = 0,
    anchor_depth_value: int = 0,
) -> dict[str, object]:
    tier = finality_tier_from_depths(blue_depth_value, anchor_depth_value, seen=seen)
    satisfied = sorted(
        finality.value
        for finality in satisfied_finality_tiers(
            blue_depth_value,
            anchor_depth_value,
            seen=seen,
        )
    )
    return {
        "block_hash": block_hash.hex(),
        "seen": seen,
        "tier": tier.value,
        "satisfied_tiers": satisfied,
        "blue_depth": blue_depth_value,
        "anchor_depth": anchor_depth_value,
    }


def _coinbase_reward_key(tx: Transaction) -> bytes:
    pkh_outputs = tuple(
        output.payload
        for output in tx.outputs
        if output.template_id == TEMPLATE_PKH and len(output.payload) == HASH_LEN_BYTES
    )
    return min(pkh_outputs) if pkh_outputs else tx.tx_id()


def _fruit_meta_key(fruit_hash: bytes) -> bytes:
    return FRUIT_META_PREFIX + fruit_hash


def _fruit_coinbase_claimed_key(fruit_hash: bytes) -> bytes:
    return FRUIT_COINBASE_CLAIMED_PREFIX + fruit_hash


def _anchor_meta_key(anchor_hash: bytes) -> bytes:
    return ANCHOR_META_PREFIX + anchor_hash


def _encode_fruit_meta(meta: _FruitMeta) -> bytes:
    return _u64(meta.coinbase_claim_matoms) + _u64(meta.tip_matoms)


def _decode_fruit_meta(value: bytes | None) -> _FruitMeta | None:
    if value is None:
        return None
    if len(value) != FRUIT_META_BYTES:
        return None
    return _FruitMeta(
        coinbase_claim_matoms=int.from_bytes(value[:U64_BYTES], "little"),
        tip_matoms=int.from_bytes(value[U64_BYTES:], "little"),
    )


def _encode_anchor_meta(meta: _AnchorMeta) -> bytes:
    if len(meta.target) != HASH_LEN_BYTES:
        raise ValueError("anchor target must be 32 bytes")
    return _u64(meta.height) + meta.target + _u256(meta.cumulative_work)


def _decode_anchor_meta(value: bytes | None) -> _AnchorMeta | None:
    if value is None:
        return None
    if len(value) != ANCHOR_META_BYTES:
        return None
    return _AnchorMeta(
        height=int.from_bytes(value[:U64_BYTES], "little"),
        target=value[U64_BYTES : U64_BYTES + HASH_LEN_BYTES],
        cumulative_work=int.from_bytes(value[U64_BYTES + HASH_LEN_BYTES :], "little"),
    )


def _fee_floor_entries(policy: ShardPolicyState) -> tuple[FeeFloorEntry, ...]:
    return tuple(FeeFloorEntry(shard_id, floor) for shard_id, floor in policy.floor_entries())


def _empty_anchor_branch_state() -> _AnchorBranchState:
    return _AnchorBranchState(
        height=0,
        policy=ShardPolicyState.genesis(ShardTree(), {}),
        utxo_set=UTXOSet(),
        minted_supply=0,
        claimed_fruits={},
        confirmed_tx_ids=set(),
        covered_closure=set(),
        frontier=set(),
    )


def _is_better_anchor_tip(
    candidate_hash: bytes,
    candidate_meta: _AnchorMeta,
    best_hash: bytes | None,
    best_meta: _AnchorMeta | None,
) -> bool:
    if best_hash is None or best_meta is None:
        return True
    if candidate_meta.cumulative_work != best_meta.cumulative_work:
        return candidate_meta.cumulative_work > best_meta.cumulative_work
    if candidate_meta.height != best_meta.height:
        return candidate_meta.height > best_meta.height
    return candidate_hash < best_hash


def _decode_u64_or_zero(value: bytes | None) -> int:
    if value is None:
        return 0
    if len(value) != U64_BYTES:
        return 0
    return int.from_bytes(value, "little")


def _decode_optional_u64(value: bytes | None) -> int | None:
    if value is None:
        return None
    if len(value) != U64_BYTES:
        return None
    return int.from_bytes(value, "little")


def _anchor_median_time_past(history: tuple[AnchorRecord, ...]) -> int | None:
    if not history:
        return None
    timestamps = tuple(record.timestamp_ms for record in history[-MEDIAN_TIME_PAST_WINDOW:])
    return _median_int(timestamps)


def _median_int(values: tuple[int, ...]) -> int:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _now_ms() -> int:
    return int(time.time() * 1000)


def _u64(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("value must be int")
    if not 0 <= value <= U64_MAX:
        raise ValueError("value outside uint64 range")
    return value.to_bytes(U64_BYTES, "little")


def _u256(value: int) -> bytes:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("value must be int")
    if not 0 <= value < (1 << (U256_BYTES * 8)):
        raise ValueError("value outside uint256 range")
    return value.to_bytes(U256_BYTES, "little")


def _load_or_create_identity(path: Path) -> NodeIdentity:
    """Load the libp2p private key, creating it 0600 (never world-readable) if absent."""

    if path.is_file():
        if path.stat().st_mode & 0o077:
            path.chmod(0o600)
        return NodeIdentity(path.read_bytes())
    identity = NodeIdentity.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(identity.private_key_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    return identity


class IncompatibleDataDirError(RuntimeError):
    """Raised when a data dir was written under different consensus rules."""


def _require_consensus_rules_version(store: RocksDBStore) -> None:
    """Stamp a fresh data dir with this rules revision; refuse anything else.

    An unversioned store is "fresh" only if it holds no state at all: every column is
    empty except the storage-format marker that ``RocksDBStore`` itself writes. Any
    leftover bodies, headers, UTXOs, shard tree, fee floors, mempool rows or DAG
    metadata were written under other rules and must not be loaded.

    A store stamped with any other revision is refused whatever it holds, and is left
    with its old stamp. In particular rules-2 stamps are not trusted: earlier builds
    stamped rules 2 over leftover state and before the anchor body size bound existed.
    """

    stored = store.get(COLUMN_DAG, CONSENSUS_RULES_VERSION_KEY)
    expected = _u64(CONSENSUS_RULES_VERSION)
    if stored == expected:
        return
    if stored is None and _store_is_fresh(store):
        store.put(COLUMN_DAG, CONSENSUS_RULES_VERSION_KEY, expected)
        return
    found = "unversioned" if stored is None else str(_decode_u64_or_zero(stored))
    raise IncompatibleDataDirError(
        f"data dir was written under consensus rules {found}, this node implements "
        f"{CONSENSUS_RULES_VERSION}; move it aside and resync"
    )


def _store_is_fresh(store: RocksDBStore) -> bool:
    for column in STORAGE_COLUMNS:
        for key, _value in store.items(column):
            if column == COLUMN_DAG and key == STORAGE_META_KEY:
                continue
            return False
    return True


def _require_table(raw: dict[str, object], name: str) -> dict[str, object]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} section must be a TOML table")
    return value


def _get_str(table: dict[str, object], name: str, default: str) -> str:
    value = table.get(name, default)
    return _require_str(name, value)


def _get_bool(table: dict[str, object], name: str, default: bool) -> bool:
    value = table.get(name, default)
    _require_bool(name, value)
    return bool(value)


def _get_int(table: dict[str, object], name: str, default: int) -> int:
    value = table.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be int")
    return value


def _get_optional_str(table: dict[str, object], name: str) -> str | None:
    value = table.get(name)
    if value is None:
        return None
    return _require_str(name, value)


def _get_optional_hash_hex(table: dict[str, object], name: str) -> bytes | None:
    value = table.get(name)
    if value is None:
        return None
    text = _require_str(name, value)
    if text == "" or text.strip() != text or text.lower() != text:
        raise ValueError(f"{name} must be canonical lowercase hex")
    try:
        decoded = bytes.fromhex(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be hex") from exc
    if decoded.hex() != text:
        raise ValueError(f"{name} must be canonical lowercase hex")
    _require_hash(name, decoded)
    return decoded


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str) or value == "":
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool")


def _require_host(name: str, value: str) -> None:
    _require_str(name, value)


def _require_port(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be int")
    if not 0 <= value <= U16_MAX:
        raise ValueError(f"{name} outside TCP port range")


def _require_hash(name: str, value: bytes) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes")
    if len(value) != HASH_LEN_BYTES:
        raise ValueError(f"{name} must be {HASH_LEN_BYTES} bytes")


__all__ = [
    "CONSENSUS_RULES_VERSION",
    "DEFAULT_CONFIG_NAME",
    "DEFAULT_DATA_DIR",
    "DEFAULT_P2P_TCP_PORT",
    "DEFAULT_RPC_HOST",
    "DEFAULT_RPC_PORT",
    "MAX_PENDING_ANCHORS",
    "MAX_PENDING_ANCHOR_BYTES",
    "REASON_ANCHOR_PENDING_FULL",
    "AnchorTemplate",
    "IncompatibleDataDirError",
    "NodeResult",
    "TensorPowConfig",
    "TensorPowNode",
    "write_default_config",
]
