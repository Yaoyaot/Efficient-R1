"""Single-turn SFT examples. Never expose reference solutions in the prompt."""

from dataclasses import dataclass

import torch

from .schema import rl_prompt
from ..rewards.verifier import verify


IGNORE_INDEX = -100


@dataclass(frozen=True)
class SFTExample:
    question_id: str
    input_ids: tuple[int, ...]
    prompt_length: int


def assistant_text(row: dict) -> str:
    """Use the actual R0 contract for both types of training targets."""
    if row["split"] != "train":
        raise ValueError(f"{row['id']}: only train rows can be SFT targets")
    solution = row.get("solution")
    if not isinstance(solution, str) or not solution.strip():
        raise ValueError(f"{row['id']}: missing reference solution")
    if row["task"] == "countdown":
        text = f"Answer: {solution}"
    else:
        text = f"{solution}\nAnswer: {row['answer']}"
    result = verify(row, text)
    if not result.correctness:
        raise ValueError(f"{row['id']}: invalid SFT target ({result.reason})")
    return text


def encode_sft(row: dict, tokenizer, system_prompt: str, *, max_length: int) -> SFTExample:
    """Check the token boundary against the full chat and retain exactly one reply EOS."""
    question = rl_prompt(row)
    text = assistant_text(row)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question["prompt"]}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=False, truncation=False)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": text}],
                                         tokenize=True, add_generation_prompt=False,
                                         return_dict=False, truncation=False)
    key = question["id"]
    if not prefix or full[:len(prefix)] != prefix:
        raise ValueError(f"{key}: chat template changed the prompt token boundary")
    reply = full[len(prefix):]
    eos = tokenizer.eos_token_id
    if eos is None or reply.count(eos) != 1:
        raise ValueError(f"{key}: expected one assistant EOS")
    stop = reply.index(eos)
    # The Qwen template appends a newline after the message terminator.
    content = tokenizer.decode(reply[:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    suffix = tokenizer.decode(reply[stop + 1:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not stop or content != text or suffix.strip():
        raise ValueError(f"{key}: template changed the reference or added content after EOS")
    if set(tokenizer.all_special_ids).intersection(reply[:stop]):
        raise ValueError(f"{key}: unexpected special token in assistant content")
    ids = tuple(full[:len(prefix) + stop + 1])
    if len(ids) > max_length:
        raise ValueError(f"{key}: sequence length {len(ids)} exceeds {max_length}, no truncation")
    return SFTExample(key, ids, len(prefix))


def collate_sft(examples: list[SFTExample], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad on CPU. Mask by position, since a pad ID can also be a real EOS."""
    if not examples or type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("Expected a nonempty batch and valid pad token ID")
    width = max(len(x.input_ids) for x in examples)
    inputs = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, IGNORE_INDEX)
    for i, example in enumerate(examples):
        start, end = example.prompt_length, len(example.input_ids)
        if not 0 < start < end:
            raise ValueError(f"{example.question_id}: expected a prompt and a target")
        inputs[i, :end] = torch.tensor(example.input_ids, dtype=torch.long)
        attention[i, :end] = 1
        labels[i, start:end] = inputs[i, start:end]
    return {"input_ids": inputs, "attention_mask": attention, "labels": labels}
