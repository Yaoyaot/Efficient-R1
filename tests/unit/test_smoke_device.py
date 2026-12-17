from pathlib import Path
import tempfile
import unittest

import torch

from scripts.smoke_device import check_local_forward, check_round_trip


class SmokeDeviceTest(unittest.TestCase):
    def test_bf16_product_survives_disk_round_trip(self):
        with tempfile.TemporaryDirectory() as scratch:
            checkpoint = Path(scratch) / "round_trip.pt"
            self.assertEqual(check_round_trip(torch.device("cpu"), checkpoint), [[3, 3], [3, 3]])
            tensor = torch.load(checkpoint, map_location="cpu", weights_only=True)["product"]
            self.assertEqual(tensor.dtype, torch.bfloat16)
            self.assertEqual(tuple(tensor.shape), (2, 2))

    def test_tiny_local_qwen_forward(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        with tempfile.TemporaryDirectory() as scratch:
            model_dir = Path(scratch)
            vocab = {"[UNK]": 0, "user": 1, "hello": 2, "assistant": 3}
            backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
            tokenizer.chat_template = "user {{ messages[0].content }}{% if add_generation_prompt %} assistant{% endif %}"
            tokenizer.save_pretrained(model_dir)
            config = Qwen2Config(vocab_size=4, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                Qwen2ForCausalLM(config).save_pretrained(model_dir, safe_serialization=True)
            forward = check_local_forward(model_dir, "hello", torch.device("cpu"))
            self.assertEqual(forward["input_shape"], [1, 3])
            self.assertEqual(forward["logits_shape"], [1, 3, 4])
            self.assertEqual(forward["weight_dtype"], "torch.bfloat16")
            self.assertTrue(forward["finite"])
