#!/usr/bin/env python3

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split


try:
    from python_helpers.state_encoding import load_jsonl
except Exception:
    import json
    def load_jsonl(path):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                yield rec



BOARD_SIZE = 9
NUM_SQUARES = BOARD_SIZE * BOARD_SIZE
INPUT_PLANES = 6


def rc_to_index(r: int, c: int) -> int:
    return r * BOARD_SIZE + c


def index_to_rc(idx: int) -> Tuple[int, int]:
    return (idx // BOARD_SIZE, idx % BOARD_SIZE)


def move_to_action_idx(from_idx: int, to_idx: int) -> int:
    """Encode from,to into single index"""
    return from_idx * NUM_SQUARES + to_idx


def action_idx_to_move(action_idx: int) -> Tuple[int, int]:
    """Decode action_idx -> (from_idx, to_idx)"""
    from_idx = action_idx // NUM_SQUARES
    to_idx = action_idx % NUM_SQUARES
    return from_idx, to_idx


# -------------------------
# Model components
# -------------------------
class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + x)
        return out


class TablutAZNet(nn.Module):
    """
    Shared trunk with two heads:
    - policy: raw logits (batch, policy_dim)
    - value: scalar in [-1,1] (batch, 1)
    """
    def __init__(self, channels: int = 128, blocks: int = 8, policy_dim: int = NUM_SQUARES * NUM_SQUARES) -> None:
        super().__init__()
        self.policy_dim = policy_dim

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_PLANES, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Residual trunk
        self.residuals = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        # Policy head
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, policy_dim)

        # Value head
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor):
        # x: (B,4,9,9)
        x = self.stem(x)
        x = self.residuals(x)

        p = self.policy_conv(x)           # (B,32,9,9)
        p = p.view(p.size(0), -1)         # (B, 32*9*9)
        logits = self.policy_fc(p)        # (B, policy_dim)

        v = self.value_conv(x)
        value = self.value_fc(v)          # (B,1)

        return logits, value


# -------------------------
# Dataset
# -------------------------
class NPZDataset(Dataset):

    def __init__(self, root: Path, policy_dim: int) -> None:
        self.inputs: List[torch.Tensor] = []
        self.policies: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        files = sorted(root.glob("shard_*.npz"))
        if not files:
            raise ValueError(f"No shards found in {root}")
        for shard in files:
            with np.load(shard) as npz:
                if "inputs" not in npz or "policy" not in npz:
                    raise ValueError(f"{shard} must contain 'inputs' and 'policy'")
                inputs = torch.from_numpy(npz["inputs"].astype(np.float32))
                if inputs.shape[1] != INPUT_PLANES:
                    raise ValueError(
                        f"inputs in {shard} expected {INPUT_PLANES} channels, found {inputs.shape[1]}"
                    )
                policy = torch.from_numpy(npz["policy"].astype(np.float32))
                if "values" in npz:
                    values = torch.from_numpy(npz["values"].astype(np.float32)).unsqueeze(1)
                elif "targets" in npz:
                    values = torch.from_numpy(npz["targets"].astype(np.float32)).unsqueeze(1)
                else:
                    raise ValueError(f"{shard} missing 'values' or 'targets' array")

                if inputs.shape[0] != policy.shape[0] or inputs.shape[0] != values.shape[0]:
                    raise ValueError(f"mismatched sample count in {shard}")

                if policy.ndim != 2 or policy.shape[1] != policy_dim:
                    raise ValueError(
                        f"policy vector in {shard} has shape {policy.shape}, expected (N,{policy_dim})"
                    )

                self.inputs.append(inputs)
                self.policies.append(policy)
                self.values.append(values)

        self._cache_inputs = torch.cat(self.inputs, dim=0)
        self._cache_policies = torch.cat(self.policies, dim=0)
        self._cache_values = torch.cat(self.values, dim=0)
        self.length = self._cache_inputs.shape[0]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        return (
            self._cache_inputs[idx],
            self._cache_policies[idx],
            self._cache_values[idx],
        )


# -------------------------
# Training config
# -------------------------
@dataclass
class TrainConfig:
    channels: int = 128
    blocks: int = 8
    lr: float = 2e-4
    weight_decay: float = 1e-4
    batch_size: int = 512
    epochs: int = 30
    val_split: float = 0.05
    policy_dim: int = NUM_SQUARES * NUM_SQUARES


# -------------------------
# Training loop
# -------------------------
def train_entry(args: argparse.Namespace) -> None:
    data_root = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_state: Optional[Dict[str, torch.Tensor]] = None
    resume_cfg: Optional[Dict[str, object]] = None
    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint {ckpt_path} does not exist")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model_state" not in ckpt:
            raise ValueError(f"Checkpoint {ckpt_path} is missing 'model_state'")
        resume_state = ckpt["model_state"]
        resume_cfg = ckpt.get("config") or {}
        val_loss = ckpt.get("val_loss")
        info = f"[INFO] Warm-starting from {ckpt_path}"
        if isinstance(val_loss, (float, int)):
            info += f" (val_loss={val_loss:.4f})"
        print(info)

    channels = args.channels
    blocks = args.blocks
    policy_dim = args.policy_dim

    if resume_cfg:
        if "channels" in resume_cfg and resume_cfg["channels"] != channels:
            print(f"[INFO] Overriding channels to {resume_cfg['channels']} to match resume checkpoint")
            channels = int(resume_cfg["channels"])
        if "blocks" in resume_cfg and resume_cfg["blocks"] != blocks:
            print(f"[INFO] Overriding blocks to {resume_cfg['blocks']} to match resume checkpoint")
            blocks = int(resume_cfg["blocks"])
        if "policy_dim" in resume_cfg and resume_cfg["policy_dim"] != policy_dim:
            print(f"[INFO] Overriding policy_dim to {resume_cfg['policy_dim']} to match resume checkpoint")
            policy_dim = int(resume_cfg["policy_dim"])

    config = TrainConfig(
        channels=channels,
        blocks=blocks,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        val_split=args.val_split,
        policy_dim=policy_dim,
    )

    dataset = NPZDataset(data_root, policy_dim=config.policy_dim)
    val_len = max(1, int(len(dataset) * config.val_split))
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = TablutAZNet(channels=config.channels, blocks=config.blocks, policy_dim=config.policy_dim).to(device)
    if resume_state:
        try:
            model.load_state_dict(resume_state)
        except RuntimeError as exc:
            raise RuntimeError(f"Failed to load resume checkpoint: {exc}") from exc
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    value_criterion = nn.SmoothL1Loss()
    log_softmax = nn.LogSoftmax(dim=1)

    best_loss = float("inf")
    checkpoint_path = out_dir / "best.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_policy_loss = 0.0
        running_value_loss = 0.0

        for inputs, target_policies, target_values in train_loader:
            inputs = inputs.to(device)
            target_policies = target_policies.to(device)
            target_values = target_values.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, values = model(inputs)  # logits: (B,policy_dim), values: (B,1)

            logp = log_softmax(logits)  # (B,policy_dim)
            policy_loss = -(target_policies * logp).sum(dim=1).mean()

            # Value loss
            value_loss = value_criterion(values, target_values)

            loss = policy_loss + value_loss
            loss.backward()
            optimizer.step()

            n = inputs.size(0)
            running_loss += loss.item() * n
            running_policy_loss += policy_loss.item() * n
            running_value_loss += value_loss.item() * n

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        train_policy_loss = running_policy_loss / len(train_loader.dataset)
        train_value_loss = running_value_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        val_policy_loss = 0.0
        val_value_loss = 0.0
        with torch.no_grad():
            for inputs, target_policies, target_values in val_loader:
                inputs = inputs.to(device)
                target_policies = target_policies.to(device)
                target_values = target_values.to(device)

                logits, values = model(inputs)
                logp = log_softmax(logits)
                policy_loss = -(target_policies * logp).sum(dim=1).mean()
                value_loss = value_criterion(values, target_values)
                loss = policy_loss + value_loss

                n = inputs.size(0)
                val_loss += loss.item() * n
                val_policy_loss += policy_loss.item() * n
                val_value_loss += value_loss.item() * n

        val_loss /= len(val_loader.dataset)
        val_policy_loss /= len(val_loader.dataset)
        val_value_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch}/{config.epochs} - train {train_loss:.4f} "
              f"(p {train_policy_loss:.4f} | v {train_value_loss:.4f}) - "
              f"val {val_loss:.4f} (p {val_policy_loss:.4f} | v {val_value_loss:.4f})")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(config),
                    "val_loss": best_loss,
                },
                checkpoint_path,
            )
            print(f"  Saved new checkpoint to {checkpoint_path}")


# -------------------------
# Export
# -------------------------
def export_entry(args: argparse.Namespace) -> None:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg_dict = ckpt.get("config") or {}
    # ensure policy_dim comes from user or checkpoint
    policy_dim = args.policy_dim or int(cfg_dict.get("policy_dim", NUM_SQUARES * NUM_SQUARES))
    cfg_dict = dict(cfg_dict)
    cfg_dict.pop("policy_dim", None)
    cfg_dict["policy_dim"] = policy_dim
    config = TrainConfig(**cfg_dict)
    model = TablutAZNet(channels=config.channels, blocks=config.blocks, policy_dim=config.policy_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.zeros(1, INPUT_PLANES, BOARD_SIZE, BOARD_SIZE, dtype=torch.float32)

    if args.torchscript:
        traced = torch.jit.trace(model, dummy)
        traced.save(args.torchscript)
        print(f"Saved TorchScript to {args.torchscript}")

    if args.onnx_model:
        torch.onnx.export(
            model,
            dummy,
            args.onnx_model,
            input_names=["state"],
            output_names=["policy", "value"],
            opset_version=17,
            dynamic_axes={"state": {0: "batch"}, "policy": {0: "batch"}, "value": {0: "batch"}},
        )
        print(f"Saved ONNX model to {args.onnx_model}")


# -------------------------
# Inference
# -------------------------
def infer_entry(args: argparse.Namespace) -> None:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt.get("config") or {}
    policy_dim = args.policy_dim or int(cfg.get("policy_dim", NUM_SQUARES * NUM_SQUARES))

    model = TablutAZNet(channels=cfg.get("channels", 128), blocks=cfg.get("blocks", 8), policy_dim=policy_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tensors = []
    for input_path in args.inputs:
        recs = list(load_jsonl(Path(input_path)))
        for rec in recs:
            if isinstance(rec, dict) and "tensor" in rec:
                arr = np.array(rec["tensor"], dtype=np.float32)
            else:
                arr = np.array(rec, dtype=np.float32)
            if arr.shape != (4, BOARD_SIZE, BOARD_SIZE):
                raise ValueError(f"Infer input has shape {arr.shape}, expected (4,9,9)")
            tensors.append(torch.from_numpy(arr).unsqueeze(0))
    if not tensors:
        raise ValueError("No positions supplied for inference")
    batch = torch.cat(tensors, dim=0)

    with torch.no_grad():
        logits, values = model(batch)
        probs = torch.softmax(logits, dim=1)

    for i in range(batch.size(0)):
        pv = probs[i].cpu().numpy()
        val = float(values[i].item())
        topk = min(12, pv.size)
        top_idx = np.argsort(pv)[-topk:][::-1]
        pretty = []
        for ai in top_idx:
            frm, to = action_idx_to_move(int(ai))
            frm_rc = index_to_rc(frm)
            to_rc = index_to_rc(to)
            pretty.append(f"{frm_rc}->{to_rc}:{pv[ai]:.4f}")
        print(f"pos {i}: value={val:+.4f}")
        print(" top moves (from->to:prob):", ", ".join(pretty))


# -------------------------
# CLI
# -------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="Tablut AlphaZero-style network (policy+value)")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train the network on NPZ shards")
    train_p.add_argument("--data", required=True, help="Directory with shard_*.npz files")
    train_p.add_argument("--out", required=True, help="Run output directory")
    train_p.add_argument("--channels", type=int, default=128)
    train_p.add_argument("--blocks", type=int, default=8)
    train_p.add_argument("--lr", type=float, default=2e-4)
    train_p.add_argument("--weight-decay", type=float, default=1e-4)
    train_p.add_argument("--batch-size", type=int, default=512)
    train_p.add_argument("--epochs", type=int, default=30)
    train_p.add_argument("--val-split", type=float, default=0.05)
    train_p.add_argument("--policy-dim", type=int, default=NUM_SQUARES * NUM_SQUARES, help="Number of actions (default 81*81)")
    train_p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA present")
    train_p.add_argument("--resume", help="Checkpoint to warm-start from")
    train_p.set_defaults(func=train_entry)

    export_p = sub.add_parser("export", help="Export checkpoint to TorchScript/ONNX")
    export_p.add_argument("--checkpoint", required=True)
    export_p.add_argument("--torchscript", help="Destination .ts file")
    export_p.add_argument("--onnx-model", help="Destination .onnx file")
    export_p.add_argument("--policy-dim", type=int, default=NUM_SQUARES * NUM_SQUARES)
    export_p.set_defaults(func=export_entry)

    infer_p = sub.add_parser("infer", help="Run inference on JSONL states")
    infer_p.add_argument("--checkpoint", required=True)
    infer_p.add_argument("--policy-dim", type=int, default=NUM_SQUARES * NUM_SQUARES)
    infer_p.add_argument("inputs", nargs="+", help="One or more JSONL files of states")
    infer_p.set_defaults(func=infer_entry)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
