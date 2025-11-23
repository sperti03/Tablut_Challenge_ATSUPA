"""Convert JSONL self-play logs with moves into NPZ shards for policy+value training."""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np

from python_helpers.state_encoding import load_jsonl

BOARD_SIZE = 9
NUM_SQUARES = BOARD_SIZE * BOARD_SIZE


def move_to_action_idx(from_idx: int, to_idx: int) -> int:
    return from_idx * NUM_SQUARES + to_idx


def index_to_rc(idx: int) -> Tuple[int, int]:
    return divmod(idx, BOARD_SIZE)


def rc_to_index(row: int, col: int) -> int:
    return row * BOARD_SIZE + col


@dataclass
class Sample:
    tensor: np.ndarray
    value: float
    action_from: int
    action_to: int
    hash_hex: str | None
    ply: int | None


def read_samples(root: Path) -> List[Sample]:
    samples: List[Sample] = []
    seen_hashes: set[str] = set()
    for jsonl_path in sorted(root.rglob("*.jsonl")):
        for rec in load_jsonl(jsonl_path):
            if rec.action_from is None or rec.action_to is None:
                continue
            if rec.hash_hex and rec.hash_hex in seen_hashes:
                continue
            if rec.hash_hex:
                seen_hashes.add(rec.hash_hex)
            samples.append(
                Sample(
                    rec.tensor.astype(np.float32),
                    float(rec.value),
                    int(rec.action_from),
                    int(rec.action_to),
                    rec.hash_hex,
                    rec.ply,
                )
            )
    return samples


def iter_d4_transforms(tensor: np.ndarray) -> Iterable[Tuple[np.ndarray, int, bool]]:
    for k in range(4):
        yield np.rot90(tensor, k=k, axes=(1, 2)).copy(), k, False
    flipped = np.flip(tensor, axis=2)
    for k in range(4):
        yield np.rot90(flipped, k=k, axes=(1, 2)).copy(), k, True


def transform_index(idx: int, rotations: int, mirrored: bool) -> int:
    row, col = index_to_rc(idx)
    if mirrored:
        col = BOARD_SIZE - 1 - col
    for _ in range(rotations % 4):
        row, col = BOARD_SIZE - 1 - col, row
    return rc_to_index(row, col)


def augment_samples_d4(samples: List[Sample]) -> List[Sample]:
    augmented: List[Sample] = []
    for sample in samples:
        for tensor_aug, rotations, mirrored in iter_d4_transforms(sample.tensor):
            new_from = transform_index(sample.action_from, rotations, mirrored)
            new_to = transform_index(sample.action_to, rotations, mirrored)
            augmented.append(
                Sample(
                    tensor=tensor_aug,
                    value=sample.value,
                    action_from=new_from,
                    action_to=new_to,
                    hash_hex=sample.hash_hex,
                    ply=sample.ply,
                )
            )
    return augmented


def balance_samples(samples: List[Sample]) -> List[Sample]:
    buckets = {+1: [], 0: [], -1: []}
    for sample in samples:
        key = 0
        if sample.value > 0:
            key = +1
        elif sample.value < 0:
            key = -1
        buckets[key].append(sample)
    sizes = [len(bucket) for bucket in buckets.values() if bucket]
    if not sizes:
        return samples
    target = min(sizes)
    balanced: List[Sample] = []
    for bucket in buckets.values():
        if not bucket:
            continue
        random.shuffle(bucket)
        balanced.extend(bucket[:target])
    random.shuffle(balanced)
    removed = len(samples) - len(balanced)
    if removed:
        print(f"[INFO] balance_samples: removed {removed} entries (target size {target})")
    return balanced


def shard_and_save(samples: List[Sample], shard_size: int, policy_dim: int, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    total = len(samples)
    shard_index = 0
    for start in range(0, total, shard_size):
        batch = samples[start : start + shard_size]
        inputs = np.stack([s.tensor for s in batch]).astype(np.float32)
        policies = np.zeros((len(batch), policy_dim), dtype=np.float32)
        values = np.array([s.value for s in batch], dtype=np.float32)
        for row, sample in enumerate(batch):
            idx = move_to_action_idx(sample.action_from, sample.action_to)
            if idx >= policy_dim:
                raise ValueError(f"policy index {idx} exceeds configured policy_dim {policy_dim}")
            policies[row, idx] = 1.0
        shard_path = output / f"shard_{shard_index:04d}.npz"
        np.savez_compressed(shard_path, inputs=inputs, policy=policies, values=values)
        shard_index += 1
    meta = {
        "total_samples": total,
        "shard_size": shard_size,
        "num_shards": shard_index,
        "policy_dim": policy_dim,
    }
    meta_path = output / "meta.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert JSONL logs into policy+value training shards")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing JSONL files")
    parser.add_argument("--output", type=Path, required=True, help="Directory where NPZ shards will be written")
    parser.add_argument("--shard-size", type=int, default=16384)
    parser.add_argument("--policy-dim", type=int, default=NUM_SQUARES * NUM_SQUARES)
    parser.add_argument("--balance", action="store_true", help="Balance win/loss/draw buckets")
    parser.add_argument("--augment", action="store_true", help="Apply D4 board symmetries (x8)")
    args = parser.parse_args()

    samples = read_samples(args.input)
    if not samples:
        raise SystemExit("No samples with moves found in input directory")
    if args.balance:
        samples = balance_samples(samples)
    if args.augment:
        samples = augment_samples_d4(samples)
    random.shuffle(samples)
    shard_and_save(samples, args.shard_size, args.policy_dim, args.output)

if __name__ == "__main__":
    main()
