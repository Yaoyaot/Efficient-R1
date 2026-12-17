import hashlib
import json
from pathlib import Path

import pytest
import torch

from efficient_r1.evaluation import evaluator
from efficient_r1.utils.config import load_config


@pytest.fixture
def config():
    result = load_config(Path(__file__).resolve().parents[2] / "configs/eval_m0.yaml")
    result["generation"]["max_new_tokens"] = 3
    return result


@pytest.fixture
def rows():
    return [{"task": "gsm8k", "id": f"q{i}", "prompt": f"question {i}", "answer": str(i),
             "solution": "PRIVATE", "split": "val", "difficulty_bin": "unrated",
             "source_revision": "fixture",
             "metadata": {"source_split": "train", "source_row": i, "question_truncated": False}}
            for i in (1, 2)]


class Tokenizer:
    padding_side = "left"
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert [x["role"] for x in messages] == ["system", "user"]
        assert messages[1]["content"] in ("question 1", "question 2")
        return messages[1]["content"]

    def __call__(self, text, *, add_special_tokens, truncation):
        assert not add_special_tokens and not truncation
        return {"input_ids": [8] if text == "question 1" else [8, 9]}

    def pad(self, batch, **kwargs):
        assert batch["input_ids"] == [[8], [8, 9]]
        return {"input_ids": torch.tensor([[0, 8], [8, 9]]),
                "attention_mask": torch.tensor([[0, 1], [1, 1]])}

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join({1: "Answer: 1", 2: "Answer: 2", 3: " "}.get(i, "?") for i in ids)


class FixedGeneration:
    device = torch.device("cpu")
    training = False

    def generate(self, input_ids, attention_mask, do_sample, num_return_sequences, **kwargs):
        assert torch.is_inference_mode_enabled()
        assert input_ids.dtype == attention_mask.dtype == torch.long
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        assert kwargs["eos_token_id"] == [0, 7]
        assert kwargs["top_p"] == kwargs["repetition_penalty"] == 1
        assert kwargs["top_k"] == 0 and kwargs["max_new_tokens"] == 3
        assert kwargs["temperature"] == (0.8 if do_sample else 1)
        assert num_return_sequences == (4 if do_sample else 1)
        if do_sample:
            tails = [[1, 7, 0], [2, 0, 0], [0, 0, 0], [3, 3, 3]] + [[2, 7, 0]] * 4
        else:
            tails = [[1, 7, 0], [1, 3, 3]]
        return torch.cat([input_ids.repeat_interleave(num_return_sequences, 0), torch.tensor(tails)], 1)


def test_left_padding_group_order_two_eos_and_real_length(rows, config):
    tokenizer = Tokenizer()
    prompts = evaluator.encode_prompts(rows, tokenizer, config)
    result = evaluator.evaluate_batch(rows, prompts, tokenizer, FixedGeneration(),
                                      config["generation"], {0, 7})
    first, second = result
    assert first["greedy"]["token_ids"] == [1, 7]
    assert first["greedy"]["completion"] == "Answer: 1"
    assert second["greedy"]["finish_reason"] == "length"
    assert second["greedy"]["reason"] == "wrong_value"
    assert [x["reason"] for x in first["samples"]] == ["correct", "wrong_value", "empty", "empty"]
    assert [x["generated_tokens"] for x in first["samples"]] == [2, 2, 1, 3]
    assert all(x["correctness"] for x in second["samples"])
    assert "PRIVATE" not in json.dumps(result)
    assert evaluator.summarize(result)["sampled"]["pass_at_1"] == 5/8


def test_reject_truncation_and_unexplained_short_output(rows, config):
    config["generation"]["max_prompt_tokens"] = 1
    with pytest.raises(ValueError, match="q2.*no truncation"):
        evaluator.encode_prompts(rows, Tokenizer(), config)
    with pytest.raises(ValueError, match="without EOS"):
        evaluator.score_tokens(rows[0], [1], Tokenizer(), {7}, 3)
    answer = evaluator.score_tokens(rows[0], [1, 3, 3], Tokenizer(), {7}, 3)
    assert answer["correctness"] and answer["finish_reason"] == "length"


@pytest.mark.parametrize("scope,expected", [("smoke", 2), ("full_val", 4)])
def test_saved_predictions_reproduce_summary(tmp_path, rows, config, scope, expected):
    config["scope"] = scope
    questions = rows + [dict(row, id=row["id"] + "b") for row in rows]
    tokenizer = Tokenizer()
    prompts = evaluator.encode_prompts(questions, tokenizer, config)
    stats = evaluator._evaluate_task(config, tmp_path, "gsm8k", questions, prompts,
                                     tokenizer, FixedGeneration(), {0, 7})
    raw = (tmp_path / "gsm8k.jsonl").read_bytes()
    predictions = [json.loads(line) for line in raw.splitlines()]
    assert stats["predictions_sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(predictions) == stats["questions"] == expected
    assert [x["id"] for x in predictions] == [x["id"] for x in questions[:expected]]
    for key, value in evaluator.summarize(predictions).items():
        assert stats[key] == value


def test_pinned_val_only(tmp_path, monkeypatch, config):
    calls = []
    for task in ("countdown", "gsm8k"):
        spec = config["data"][task]
        path = tmp_path / f"{task}.json"
        spec["manifest"] = str(path)
        path.write_text(json.dumps({"task": task, "splits": {"val": {"sha256": spec["val_sha256"]}}}))

    def read(path, split):
        calls.append((path.stem, split))
        return [{}] * 500

    monkeypatch.setattr(evaluator, "read_split", read)
    evaluator.validation_data(config)
    assert calls == [("countdown", "val"), ("gsm8k", "val")]
    config["data"]["countdown"]["val_sha256"] = "changed"
    with pytest.raises(ValueError, match="pinned"):
        evaluator.validation_data(config)


def test_smoke_does_not_publish_failed_run(tmp_path, monkeypatch, config):
    def fail(settings, directory, start):
        assert settings["scope"] == "smoke"
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(evaluator, "_run", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        evaluator.evaluate(config, tmp_path, smoke=True)
    run, = tmp_path.iterdir()
    assert "fixture failure" in (run / "error.txt").read_text()
    assert not (run / "summary.json").exists()


@pytest.mark.parametrize("key,value", [("samples", 3), ("batch_size", 0), ("temperature", 0.0),
                                        ("top_p", 0.9), ("top_k", 1)])
def test_invalid_generation_settings(config, key, value):
    config["generation"][key] = value
    with pytest.raises(ValueError):
        evaluator._check_protocol(config)


def test_tiny_qwen_cpu_generation_without_pretrained_assets(rows, config, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, eos_token_id=7, pad_token_id=0,
        )).eval()
        tokenizer = Tokenizer()
        prompts = evaluator.encode_prompts(rows, tokenizer, config)
        records = evaluator.evaluate_batch(rows, prompts, tokenizer, model, config["generation"], {7})
        assert evaluator.summarize(records)["questions"] == 2
        assert all(p.grad is None for p in model.parameters())
        for row in records:
            for output in [row["greedy"], *row["samples"]]:
                assert 1 <= output["generated_tokens"] <= 3
                assert (output["finish_reason"] == "eos") == (output["token_ids"][-1] == 7)
