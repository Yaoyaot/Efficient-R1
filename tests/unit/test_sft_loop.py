"""Single-device SFT accumulation, optimizer state and failure semantics."""

from copy import deepcopy
import random
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from efficient_r1.data.sft import SFTExample, collate_sft
from efficient_r1.trainers.sft_loop import SFTLoop


SETTINGS = dict(seed=42, epochs=1, microbatch_size=2, accumulation_steps=2,
                learning_rate=0.001, weight_decay=0.01, max_grad_norm=1.0, schedule="linear")


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.linspace(-1., 1., 64).reshape(8, 8))
        self.frozen = nn.Parameter(torch.ones(8), requires_grad=False)
        self.seen = []

    def forward(self, input_ids, attention_mask, use_cache):
        assert self.training and torch.is_grad_enabled() and not use_cache
        assert input_ids.dtype == torch.long and input_ids.device == self.table.device
        assert torch.equal(attention_mask, input_ids.ne(0).long())
        self.seen.extend(input_ids[:, 0].tolist())
        return SimpleNamespace(logits=self.table[input_ids] + self.frozen)


def examples(n):
    return [SFTExample(str(i), (i + 1, 7) + (i + 1,) * (1 + i % 3) + (1,), 2)
            for i in range(n)]


@pytest.mark.parametrize("micro,accumulate", [(1, 4), (2, 2), (4, 1)])
def test_unequal_lengths_match_one_independent_full_batch(micro, accumulate):
    model = TinyLM().eval()
    reference = deepcopy(model).train()
    rows = examples(4)
    settings = dict(SETTINGS, microbatch_size=micro, accumulation_steps=accumulate, max_grad_norm=0.04)
    loop = SFTLoop(model, rows, 0, settings)
    step, = loop.run()

    batch = collate_sft(rows, 0)
    opt = torch.optim.AdamW([reference.table], lr=0.001, weight_decay=0.01)
    logits = reference(batch["input_ids"], batch["attention_mask"], False).logits
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 8), batch["labels"][:, 1:].reshape(-1))
    loss.backward()
    norm = nn.utils.clip_grad_norm_([reference.table], 0.04)
    opt.step()
    assert step["loss"] == pytest.approx(loss.item())
    assert step["supervised_tokens"] == 11
    assert step["grad_norm_before_clip"] == pytest.approx(norm.item())
    assert norm > 0.04
    torch.testing.assert_close(model.table.grad, reference.table.grad)
    torch.testing.assert_close(model.table, reference.table)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        torch.testing.assert_close(loop.optimizer.state[model.table][key], opt.state[reference.table][key])
    assert model.frozen.grad is None and model.frozen not in loop.optimizer.state
    assert torch.equal(model.frozen, torch.ones(8))


def test_tail_window_and_epoch_shuffle_are_reproducible():
    model = TinyLM()
    rng_before = random.getstate()
    loop = SFTLoop(model, examples(7), 0, dict(SETTINGS, epochs=2))
    records = list(loop.run())
    assert random.getstate() == rng_before
    assert [s["epoch"] for s in records] == [1, 1, 2, 2]
    assert [s["step"] for s in records] == [1, 2, 3, 4]
    assert [s["examples"] for s in records] == [4, 3, 4, 3]
    assert [s["microbatches"] for s in records] == [2, 2, 2, 2]
    assert [s["lr"] for s in records] == pytest.approx([0.001, 0.00075, 0.0005, 0.00025])
    assert loop.optimizer.param_groups[0]["lr"] == 0
    assert list(loop.run()) == []
    assert sorted(model.seen[:7]) == sorted(model.seen[7:]) == list(range(1, 8))
    assert model.seen[:7] != model.seen[7:]
    again = TinyLM()
    other = SFTLoop(again, examples(7), 0, dict(SETTINGS, epochs=2))
    first = next(other.run())
    assert [first, *other.run()] == records
    assert model.seen == again.seen
    torch.testing.assert_close(model.table, again.table)


def test_final_window_has_own_denominator_and_clean_gradients():
    rows = examples(5)
    loop = SFTLoop(TinyLM(), rows, 0, SETTINGS)
    iterator = loop.run()
    next(iterator)
    reference = deepcopy(loop.model)
    last = next(iterator)
    row = rows[loop.model.seen[-1] - 1]
    other = SFTLoop(reference, [row], 0, SETTINGS)
    expected, = other.run()
    assert last["examples"] == last["microbatches"] == 1
    assert last["supervised_tokens"] == len(row.input_ids) - row.prompt_length
    assert last["loss"] == pytest.approx(expected["loss"])
    torch.testing.assert_close(loop.model.table.grad, reference.table.grad)


@pytest.mark.parametrize("key,value", [
    ("accumulation_steps", 0), ("microbatch_size", True), ("epochs", -1),
    ("learning_rate", float("nan")), ("learning_rate", 0), ("weight_decay", -1.),
    ("max_grad_norm", float("inf")), ("seed", -1), ("schedule", "unknown"),
])
def test_bad_hyperparameters(key, value):
    with pytest.raises(ValueError):
        SFTLoop(TinyLM(), examples(1), 0, {**SETTINGS, key: value})


def test_empty_or_frozen_model_rejected():
    with pytest.raises(ValueError, match="Empty"):
        SFTLoop(TinyLM(), [], 0, SETTINGS)
    with pytest.raises(ValueError, match="trainable"):
        SFTLoop(TinyLM().requires_grad_(False), examples(2), 0, SETTINGS)


@pytest.mark.parametrize("failure", ["loss", "gradient", "disconnected"])
def test_failed_window_does_not_step_optimizer_or_scheduler(failure):
    model = TinyLM()
    if failure == "loss":
        def bad_output(module, inputs, output):
            if len(module.seen) > 2:
                output.logits = output.logits * float("nan")
        model.register_forward_hook(bad_output)
    elif failure == "gradient":
        model.table.register_hook(lambda g: g * float("inf"))
    else:
        model.unused = nn.Parameter(torch.ones(1))
    loop = SFTLoop(model, examples(4), 0, SETTINGS)
    before = model.table.detach().clone()
    with pytest.raises((FloatingPointError, RuntimeError), match="finite|disconnected"):
        list(loop.run())
    assert loop.completed_steps == 0 and not loop.optimizer.state
    assert loop.optimizer.param_groups[0]["lr"] == SETTINGS["learning_rate"]
    assert torch.equal(before, model.table)
