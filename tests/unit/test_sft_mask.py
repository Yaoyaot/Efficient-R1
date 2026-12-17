"""Offline examples for assistant boundaries, next-token alignment and gradients."""

import math

import pytest
import torch
import torch.nn.functional as F

from efficient_r1.data.sft import SFTExample, assistant_text, collate_sft, encode_sft
from efficient_r1.trainers.sft import sft_loss


COUNTDOWN = {"id": "c", "task": "countdown", "split": "train", "numbers": [2, 3, 4],
             "target": 14, "answer": "14", "prompt": "Reach 14. Answer: <expression>",
             "solution": "2*(3+4)", "metadata": {}, "difficulty_bin": "easy", "source_revision": "v1"}
GSM = {"id": "g", "task": "gsm8k", "split": "train", "answer": "5", "prompt": "Two plus three?",
       "solution": "Two plus three is five.", "difficulty_bin": "unrated", "source_revision": "v1",
       "metadata": {"source_split": "train", "source_row": 1, "question_truncated": False}}


class Chat:
    eos_token_id = 1
    pad_token_id = 1
    all_special_ids = [1, 2]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict, truncation):
        assert tokenize and not return_dict and not truncation
        assert messages[0] == {"role": "system", "content": "system"}
        assert messages[1]["role"] == "user"
        prefix = [2, 1] + list(map(ord, messages[1]["content"])) + [1, 2]
        if add_generation_prompt:
            assert len(messages) == 2
            return prefix
        assert len(messages) == 3 and messages[2]["role"] == "assistant"
        return prefix + list(map(ord, messages[2]["content"])) + [1, 10]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(map(chr, ids))


@pytest.mark.parametrize("row,expected", [
    (COUNTDOWN, "Answer: 2*(3+4)"), (GSM, "Two plus three is five.\nAnswer: 5"),
])
def test_exact_reference_prefix_and_terminator(row, expected):
    x = encode_sft(row, Chat(), "system", max_length=100)
    assert x.input_ids[:x.prompt_length] == (2, 1, *map(ord, row["prompt"]), 1, 2)
    assert x.input_ids[x.prompt_length:] == (*map(ord, expected), 1)
    assert encode_sft(row, Chat(), "system", max_length=len(x.input_ids)) == x
    with pytest.raises(ValueError, match="no truncation"):
        encode_sft(row, Chat(), "system", max_length=len(x.input_ids) - 1)


@pytest.mark.parametrize("split", ["val", "test", "ood"])
def test_only_train_labels(split):
    with pytest.raises(ValueError, match="only train"):
        assistant_text(dict(COUNTDOWN, split=split))


@pytest.mark.parametrize("row", [dict(GSM, solution=" "), dict(GSM, solution="Answer: 42"),
                                  dict(COUNTDOWN, solution="14"), dict(COUNTDOWN, solution="2+3+4")])
def test_invalid_reference(row):
    with pytest.raises(ValueError):
        encode_sft(row, Chat(), "system", max_length=100)


@pytest.mark.parametrize("problem", ["boundary", "missing", "duplicate", "suffix", "changed", "special"])
def test_template_drift_rejected(problem):
    class Broken(Chat):
        def apply_chat_template(self, messages, **kwargs):
            ids = super().apply_chat_template(messages, **kwargs)
            if kwargs["add_generation_prompt"]:
                return ids
            return {"boundary": ids[1:], "missing": ids[:-2], "duplicate": ids + [1],
                    "suffix": ids + [90], "changed": ids[:-3] + ids[-2:],
                    "special": ids}[problem]

    row = dict(GSM, solution="abc\x02") if problem == "special" else GSM
    with pytest.raises(ValueError):
        encode_sft(row, Broken(), "system", max_length=100)


def test_real_eos_and_pad_share_id():
    batch = collate_sft([SFTExample("a", (2, 1, 2, 3, 1), 3),
                         SFTExample("b", (2, 4, 1), 1)], pad_token_id=1)
    assert batch["input_ids"].tolist() == [[2, 1, 2, 3, 1], [2, 4, 1, 1, 1]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, -100, -100, 3, 1], [-100, 4, 1, -100, -100]]
    assert all(v.dtype == torch.long and v.device.type == "cpu" for v in batch.values())


@pytest.mark.parametrize("examples", [[], [SFTExample("a", (1,), 1)], [SFTExample("b", (1,), 0)]])
def test_empty_prompt_or_reply(examples):
    with pytest.raises(ValueError):
        collate_sft(examples, pad_token_id=1)


def test_hand_computed_loss_and_exact_logit_gradients():
    logits = torch.tensor([[[5., 1.], [0., 0.], [math.log(3), 0.], [2., 3.], [2., 1.]]],
                          requires_grad=True)
    labels = torch.tensor([[-100, -100, 0, 1, -100]])
    loss = sft_loss(logits, labels)
    assert loss.item() == pytest.approx(-(math.log(0.5) + math.log(0.25)) / 2)
    loss.backward()
    expected = torch.tensor([[[0., 0.], [-0.25, 0.25], [0.375, -0.375], [0., 0.], [0., 0.]]])
    torch.testing.assert_close(logits.grad, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_token_weighted_batch_matches_unpadded_loss_and_gradient(dtype):
    logits = torch.arange(30).reshape(2, 5, 3).to(dtype).requires_grad_()
    labels = torch.tensor([[-100, -100, 1, 0, 2], [-100, 0, 2, -100, -100]])
    loss = sft_loss(logits, labels)
    assert loss.dtype == torch.float32
    first = F.cross_entropy(logits[0, 1:4].float(), labels[0, 2:], reduction="sum")
    second = F.cross_entropy(logits[1, :2].float(), labels[1, 1:3], reduction="sum")
    reference = (first + second) / 5
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(reference, logits)[0])


@pytest.mark.parametrize("labels", [torch.tensor([[-100, -100], [-100, 1]]), torch.tensor([[1, 1]]),
                                    torch.zeros(2, 2), torch.zeros(2, 3, dtype=torch.long)])
def test_reject_missing_supervision_or_misaligned_targets(labels):
    with pytest.raises(ValueError):
        sft_loss(torch.zeros(labels.shape[0], 2, 3), labels)


def test_nonfinite_supervised_logits_fail():
    with pytest.raises(FloatingPointError):
        sft_loss(torch.full((1, 2, 3), float("nan")), torch.tensor([[-100, 1]]))


def test_tiny_qwen_agrees_on_one_shift_and_backpropagates(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, eos_token_id=1, pad_token_id=0,
        )).eval()
        batch = collate_sft([SFTExample("a", (2, 3, 4, 5, 1), 3),
                             SFTExample("b", (6, 7, 1), 1)], 0)
        outputs = model(**batch, use_cache=False)
        loss = sft_loss(outputs.logits, batch["labels"])
        torch.testing.assert_close(loss, outputs.loss)
        loss.backward()
        grad = model.get_input_embeddings().weight.grad
        assert torch.isfinite(grad).all() and grad[2].abs().sum() > 0
        assert grad[0].abs().sum() == 0
