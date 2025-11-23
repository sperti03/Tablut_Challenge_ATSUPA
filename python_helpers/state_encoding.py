"""Shared board/state encoders between Python and Java."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Tuple

import numpy as np

BOARD_SIZE = 9
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

_CITADEL_ALG = [
    "a4", "a5", "a6", "b5",
    "d1", "e1", "f1", "e2",
    "i4", "i5", "i6", "h5",
    "d9", "e9", "f9", "e8",
]


def algebraic_to_rc(code: str) -> Tuple[int, int]:
    col = ord(code[0].lower()) - ord("a")
    row = int(code[1]) - 1
    return row, col


ESCAPE_PLANE = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
for r in (0, BOARD_SIZE - 1):
    ESCAPE_PLANE[r, :] = 1.0
for c in (0, BOARD_SIZE - 1):
    ESCAPE_PLANE[:, c] = 1.0

CAMP_PLANE = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
for alg in _CITADEL_ALG:
    r, c = algebraic_to_rc(alg)
    CAMP_PLANE[r, c] = 1.0
CAMP_PLANE[4, 4] = 1.0  # throne


def bitmask_to_plane(mask: int) -> np.ndarray:
    plane = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    for idx in range(NUM_CELLS):
        if (mask >> idx) & 1:
            r, c = divmod(idx, BOARD_SIZE)
            plane[r, c] = 1.0
    return plane


def encode_bitboards(
    white: int, black: int, king: int, white_to_move: bool
) -> np.ndarray:
    planes: List[np.ndarray] = [
        bitmask_to_plane(white),
        bitmask_to_plane(black),
        bitmask_to_plane(king),
        CAMP_PLANE.copy(),
        ESCAPE_PLANE.copy(),
        (
            np.ones((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
            if white_to_move
            else np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        ),
    ]
    stacked = np.stack(planes, axis=0)
    return stacked


@dataclass
class EncodedRecord:
    tensor: np.ndarray
    value: float
    hash_hex: str | None = None
    ply: int | None = None
    action_from: int | None = None
    action_to: int | None = None


def parse_mask(value: str | int) -> int:
    if isinstance(value, int):
        return value
    raw = value.strip().lower()
    if raw.startswith("0x"):
        raw = raw[2:]
    return int(raw, 16)


def decode_json_record(payload: Mapping[str, object]) -> EncodedRecord:
    white = parse_mask(payload["white"])
    black = parse_mask(payload["black"])
    king = parse_mask(payload["king"])
    turn = bool(payload.get("turn", 1))
    tensor = encode_bitboards(white, black, king, turn)
    result = float(payload.get("result", 0.0))
    action_from_raw = payload.get("from")
    action_to_raw = payload.get("to")
    action_from = int(action_from_raw) if action_from_raw is not None else None
    action_to = int(action_to_raw) if action_to_raw is not None else None
    return EncodedRecord(
        tensor=tensor,
        value=result,
        hash_hex=str(payload.get("hash")) if payload.get("hash") is not None else None,
        ply=int(payload.get("ply", 0)) if payload.get("ply") is not None else None,
        action_from=action_from,
        action_to=action_to,
    )


def load_jsonl(path: Path) -> Iterable[EncodedRecord]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            yield decode_json_record(payload)
