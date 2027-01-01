"""Create or verify TensorPoW's Daytona GPU snapshot from a committed template."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daytona import Daytona, DaytonaV2Client
from daytona.v2 import Image, NotFoundError

DEFAULT_TEMPLATE = "daytona/snapshots/tensorpow-h100.json"
DAYTONA_MANAGED_GPU_SNAPSHOT = "daytona-gpu"


@dataclass(frozen=True)
class SnapshotSpec:
    name: str
    target: str | None
    image: str
    resources: dict[str, int | None]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        default=os.environ.get("DAYTONA_GPU_SNAPSHOT_TEMPLATE", DEFAULT_TEMPLATE),
        help="Path to the committed Daytona snapshot template.",
    )
    parser.add_argument(
        "--target",
        default=os.environ.get("DAYTONA_TARGET"),
        help="Daytona target/region override. Defaults to the template target.",
    )
    parser.add_argument(
        "--no-create",
        action="store_true",
        help="Only verify that the snapshot exists; do not create it.",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Wait for the V2 image to become ready.",
    )
    return parser.parse_args()


def load_spec(path: Path, target_override: str | None) -> SnapshotSpec:
    payload = json.loads(path.read_text(encoding="utf-8"))
    resources_payload = payload.get("resources", {})
    if not isinstance(resources_payload, dict):
        raise ValueError("resources must be an object")

    name = require_string(payload, "name")
    target = target_override or optional_string(payload, "target")
    image = require_string(payload, "image")
    gpu = resources_payload.get("gpu")
    if gpu != 1:
        raise ValueError("resources.gpu must be 1 for the TensorPoW CUDA CI snapshot")

    return SnapshotSpec(
        name=name,
        target=target,
        image=image,
        resources={
            "cpu": optional_int(resources_payload, "cpu"),
            "memory": optional_int(resources_payload, "memory"),
            "disk": optional_int(resources_payload, "disk"),
            "gpu": 1,
        },
    )


def require_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def optional_string(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be null or a non-empty string")
    if value in {"auto", "default"}:
        return None
    return value


def optional_int(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"resources.{key} must be a positive integer")
    return value


def ensure_snapshot(
    daytona: DaytonaV2Client, spec: SnapshotSpec, *, create: bool, activate: bool = False
) -> Image:
    # V2 stores the disk as a named image. Compute is selected at sandbox creation.
    try:
        image = daytona.images.get(spec.name, wait="ready" if activate else None, timeout=600)
    except NotFoundError as exc:
        if not create or spec.name == DAYTONA_MANAGED_GPU_SNAPSHOT:
            raise RuntimeError(f"Daytona V2 image {spec.name!r} does not exist") from exc
        image = daytona.images.pull(spec.image, name=spec.name, region=spec.target, timeout=600)
    if image.status != "ready":
        raise RuntimeError(f"Daytona image {spec.name!r} is {image.status}")
    return image


def main() -> int:
    args = parse_args()
    if not os.environ.get("DAYTONA_API_KEY"):
        raise ValueError("DAYTONA_API_KEY is required")

    spec = load_spec(Path(args.template), str(args.target) if args.target else None)
    snapshot = ensure_snapshot(
        Daytona().v2, spec, create=not args.no_create, activate=args.activate
    )

    target_label = spec.target or "organization default"
    print(f"Daytona GPU snapshot {snapshot.name!r} is configured for target {target_label!r}.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Daytona GPU snapshot setup failed: {exc}", file=sys.stderr)
        raise
