import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.model.transformer import Seq2SeqTransformer


def build_noam_scheduler(
    optimizer: torch.optim.Optimizer, d_model: int, warmup_steps: int = 2000
) -> LambdaLR:
    """Vaswani et al. (2017) Section 5.3 Learning Rate Schedule."""
    def lr_lambda(step: int) -> float:
        step = max(step, 1)
        return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


class Trainer:
    def __init__(
        self,
        model: Seq2SeqTransformer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        checkpoint_dir: str = "/content/drive/MyDrive/nl2sql_checkpoints",
        warmup_steps: int = 1500,
        label_smoothing: float = 0.1,
        grad_clip: float = 1.0,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.grad_clip = grad_clip

        # Base lr=1.0 because Noam lambda computes the exact absolute learning rate
        self.optimizer = AdamW(
            self.model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01
        )
        self.scheduler = build_noam_scheduler(
            self.optimizer, d_model=model.config.d_model, warmup_steps=warmup_steps
        )
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=model.config.pad_token_id,
            label_smoothing=label_smoothing,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        self.global_step = 0
        self.best_val_loss = float("inf")

    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        state = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.model.config,
        }
        torch.save(state, self.checkpoint_dir / "latest.pt")
        if is_best:
            torch.save(state, self.checkpoint_dir / "best.pt")

    def resume_if_available(self) -> int:
        latest = self.checkpoint_dir / "latest.pt"
        if not latest.exists():
            return 0
        ckpt = torch.load(latest, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.global_step = ckpt["global_step"]
        self.best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from epoch {ckpt['epoch']} (step {self.global_step})")
        return ckpt["epoch"] + 1

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_tokens = 0
        start_time = time.perf_counter()

        for src_ids, tgt_ids in self.train_loader:
            src_ids = src_ids.to(self.device, non_blocking=True)
            tgt_ids = tgt_ids.to(self.device, non_blocking=True)

            # Teacher forcing: input is tgt[:-1], target is tgt[1:]
            tgt_in = tgt_ids[:, :-1]
            tgt_out = tgt_ids[:, 1:]

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = self.model(src_ids, tgt_in)
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1)
                )

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            non_pad = (tgt_out != self.model.config.pad_token_id).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad
            self.global_step += 1

        elapsed = time.perf_counter() - start_time
        return {
            "train_loss": total_loss / max(total_tokens, 1),
            "tokens_per_sec": total_tokens / max(elapsed, 1e-6),
            "lr": self.scheduler.get_last_lr()[0],
        }

    @torch.inference_mode()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        for src_ids, tgt_ids in self.val_loader:
            src_ids = src_ids.to(self.device, non_blocking=True)
            tgt_ids = tgt_ids.to(self.device, non_blocking=True)
            tgt_in = tgt_ids[:, :-1]
            tgt_out = tgt_ids[:, 1:]

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = self.model(src_ids, tgt_in)
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1)
                )

            non_pad = (tgt_out != self.model.config.pad_token_id).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad

        return total_loss / max(total_tokens, 1)