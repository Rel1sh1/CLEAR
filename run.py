"""Train CLEAR or evaluate a local parameter-only checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data_loader import PROJECT_ROOT, add_data_paths, build_model, load_inputs
from src.eval import METRICS, evaluate, rebuild_memory
from src.train import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser("train")
    eval_cmd = commands.add_parser("eval")
    for cmd in (train_cmd, eval_cmd):
        add_data_paths(cmd)
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        cmd.add_argument("--batch-size", type=int, default=16)
        cmd.add_argument("--seed", type=int, default=42)
    train_cmd.add_argument("--lr", type=float, default=1e-4)
    train_cmd.add_argument("--epochs", type=int, default=60)
    train_cmd.add_argument("--patience", type=int, default=8)
    train_cmd.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "runs" / "best_causal.pt",
        help="Best model output file (default: runs/best_causal.pt)",
    )
    eval_cmd.add_argument(
        "--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best_causal.pt",
        help="Model weights (default: checkpoints/best_causal.pt)",
    )
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser())
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.command == "eval" and not args.checkpoint.is_file():
        parser.error("--checkpoint must point to an existing weights file.")
    if args.command == "train" and args.output.is_dir():
        parser.error("--output must include a file name.")
    if not (args.data / "records_final.pkl").is_file():
        parser.error("--data must point to the directory containing records_final.pkl.")
    if not all((args.cache / sub).is_dir() for sub in ("graphs", "causal")):
        parser.error("Missing graph cache. Run prepare.py with the same --data and --cache.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train, test, val, voc, ddi, smiles = load_inputs(args.data)
    model = build_model(args.cache, voc, ddi, smiles, torch.device(args.device))
    if args.command == "train":
        train_model(model, train, val, len(train) + len(test), ddi, args)
        return

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    rebuild_memory(model, train, args.batch_size)
    means, stds = evaluate(model, test, len(train), ddi, args.batch_size, bootstrap=True)
    for name, mean, std in zip(METRICS, means, stds):
        print(f"{name:10s} {mean:.6f} +/- {std:.6f}")


if __name__ == "__main__":
    main()
