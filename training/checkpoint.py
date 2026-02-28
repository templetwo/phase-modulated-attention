"""Checkpoint management with auto-resume.

Adapted from liminal-k-ssm/kssm/train_kssm_v2_efficient.py.
"""

import os
import json
import re
from pathlib import Path
from typing import Optional, Dict

import torch


class CheckpointManager:
    """Manages model checkpoints with auto-resume."""

    def __init__(self, output_dir: str, keep_last: int = 3):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last

    def get_latest_checkpoint(self) -> Optional[Path]:
        """Find the most recent checkpoint by step number."""
        checkpoints = list(self.output_dir.glob("checkpoint_*.pt"))
        if not checkpoints:
            return None

        def step_from_path(p):
            match = re.search(r"checkpoint_(\d+)\.pt", p.name)
            return int(match.group(1)) if match else 0

        checkpoints.sort(key=step_from_path)
        return checkpoints[-1]

    def save_checkpoint(
        self,
        model,
        optimizer,
        scheduler,
        step: int,
        config: dict,
        extra: Optional[dict] = None,
    ):
        """Save full training state."""
        state = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "step": step,
            "config": config,
        }
        if extra:
            state.update(extra)

        path = self.output_dir / f"checkpoint_{step}.pt"
        torch.save(state, path)
        print(f"  Saved checkpoint: {path}")

        # Cleanup old checkpoints
        self._cleanup()

    def load_checkpoint(
        self, model, optimizer=None, scheduler=None, path: Optional[str] = None
    ) -> int:
        """Load checkpoint. Returns step number."""
        if path is None:
            ckpt_path = self.get_latest_checkpoint()
            if ckpt_path is None:
                print("  No checkpoint found, starting fresh")
                return 0
        else:
            ckpt_path = Path(path)

        print(f"  Loading checkpoint: {ckpt_path}")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        model.load_state_dict(state["model_state"])

        if optimizer and "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])

        if scheduler and "scheduler_state" in state:
            scheduler.load_state_dict(state["scheduler_state"])

        step = state.get("step", 0)
        print(f"  Resumed from step {step}")
        return step

    def _cleanup(self):
        """Keep only the last N checkpoints."""
        checkpoints = sorted(
            self.output_dir.glob("checkpoint_*.pt"),
            key=lambda p: int(re.search(r"(\d+)", p.name).group(1)),
        )
        while len(checkpoints) > self.keep_last:
            old = checkpoints.pop(0)
            old.unlink()
            print(f"  Removed old checkpoint: {old}")
