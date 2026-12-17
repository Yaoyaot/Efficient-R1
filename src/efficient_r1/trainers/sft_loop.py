"""Single-device SFT updates with one token denominator per accumulation window."""

from collections.abc import Iterator, Sequence
import math
import random

import torch
from torch import nn

from ..data.sft import IGNORE_INDEX, SFTExample, collate_sft
from .sft import sft_loss


def _validate(settings: dict) -> None:
    for name in ("epochs", "microbatch_size", "accumulation_steps"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("learning_rate", "weight_decay", "max_grad_norm"):
        value = settings[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        if name != "weight_decay" and value == 0:
            raise ValueError(f"{name} must be positive")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("Expected a uint32 seed")
    if settings["schedule"] != "linear":
        raise ValueError("Expected linear learning rate schedule")


class SFTLoop:
    """Run one model and one dataset. Each yielded record represents a completed update."""

    def __init__(self, model: nn.Module, examples: Sequence[SFTExample],
                 pad_token_id: int, settings: dict):
        _validate(settings)
        if not examples:
            raise ValueError("Empty training set")
        devices = {p.device for p in model.parameters()}
        if len(devices) != 1 or next(iter(devices)).type not in ("cpu", "cuda"):
            raise ValueError("Expected one CPU or CUDA device")
        self.device = devices.pop()
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA SFT requires BF16 support")
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params or any(p.dtype != torch.float32 for p in self.params):
            raise ValueError("Expected trainable FP32 parameters")
        self.model = model
        self.examples = examples
        self.pad_token_id = pad_token_id
        self.settings = dict(settings)
        self.microbatch_size = settings["microbatch_size"]
        self.window_size = self.microbatch_size * settings["accumulation_steps"]
        self.steps_per_epoch = math.ceil(len(examples) / self.window_size)
        self.total_steps = settings["epochs"] * self.steps_per_epoch
        self.completed_steps = 0
        self.supervised_tokens = 0
        self.last_question_ids: tuple[str, ...] = ()
        self.at_update_boundary = True
        self.optimizer = torch.optim.AdamW(self.params, lr=settings["learning_rate"],
                                           weight_decay=settings["weight_decay"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: max(0.0, 1.0 - step / self.total_steps))

    def _update(self, window: list[SFTExample]) -> dict:
        # Labels stay on CPU until each forward. Never retain multiple computation graphs.
        self.at_update_boundary = False
        total = sum(len(x.input_ids) - x.prompt_length for x in window)
        if total <= 0:
            raise ValueError("No supervised tokens in accumulation window")
        self.optimizer.zero_grad(set_to_none=True)
        accumulated = torch.zeros((), device=self.device, dtype=torch.float32)
        for start in range(0, len(window), self.microbatch_size):
            batch = collate_sft(window[start:start + self.microbatch_size], self.pad_token_id)
            count = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(input_ids=batch["input_ids"].to(self.device),
                                    attention_mask=batch["attention_mask"].to(self.device),
                                    use_cache=False).logits
            loss = sft_loss(logits, batch["labels"].to(self.device)) * (count / total)
            loss.backward()
            accumulated.add_(loss.detach())
            del logits, loss

        if not torch.isfinite(accumulated):
            raise FloatingPointError("Non-finite SFT window loss")
        if any(p.grad is None for p in self.params):
            raise RuntimeError("Trainable parameter disconnected from SFT loss")
        norm = nn.utils.clip_grad_norm_(self.params, self.settings["max_grad_norm"],
                                        error_if_nonfinite=True)
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        self.completed_steps += 1
        self.supervised_tokens += total
        self.at_update_boundary = True
        return {"step": self.completed_steps, "examples": len(window),
                "microbatches": math.ceil(len(window) / self.microbatch_size),
                "supervised_tokens": total, "loss": accumulated.item(),
                "grad_norm_before_clip": norm.item(), "lr": lr}

    def run(self) -> Iterator[dict]:
        """Shuffle within each epoch and flush the final short window at its actual size."""
        self.model.train()
        while self.completed_steps < self.total_steps:
            epoch, offset = divmod(self.completed_steps, self.steps_per_epoch)
            order = list(range(len(self.examples)))
            random.Random(self.settings["seed"] + epoch).shuffle(order)
            for start in range(offset * self.window_size, len(order), self.window_size):
                indices = order[start:start + self.window_size]
                window = [self.examples[i] for i in indices]
                record = self._update(window)
                self.last_question_ids = tuple(x.question_id for x in window)
                yield dict(record, epoch=epoch + 1)
