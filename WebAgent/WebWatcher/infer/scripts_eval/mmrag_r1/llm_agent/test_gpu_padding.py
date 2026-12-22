import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import generation


class GenerationPaddingTest(unittest.TestCase):
    def run_batch(self, width):
        tokenizer = Mock(pad_token_id=0)
        tokenizer.return_value = {"input_ids": torch.tensor([[3, 4, 5]])}
        config = SimpleNamespace(num_gpus=2, max_prompt_length=16, max_obs_length=16, max_start_length=16)
        actor = Mock()
        actor.generate_sequences.return_value = SimpleNamespace(batch={"responses": torch.tensor([[8], [9]])})
        with patch.object(generation, "Qwen_agent"):
            manager = generation.LLMGenerationManager(SimpleNamespace(tokenizer=tokenizer), actor, config)
        ids = torch.ones((1, width), dtype=torch.long)
        raw = np.empty(1, dtype=object)
        raw[0] = ids[0].tolist()
        batch = SimpleNamespace(
            batch={"input_ids": ids, "attention_mask": ids, "position_ids": torch.arange(width)[None]},
            non_tensor_batch={"raw_prompt_ids": raw},
        )
        with patch.object(generation, "DataProto") as proto:
            output = manager._generate_with_gpu_padding(batch)
        self.assertEqual(output.batch["responses"].tolist(), [[8]])
        tensors, metadata = proto.from_dict.call_args[0]
        self.assertEqual(tensors["input_ids"][0].tolist(), raw[0])
        return tensors, metadata["raw_prompt_ids"][1]

    def test_dummy_prompt_wider_than_batch(self):
        tensors, raw = self.run_batch(2)
        self.assertEqual(tensors["input_ids"][1].tolist(), [4, 5])
        self.assertEqual(raw, [4, 5])

    def test_dummy_prompt_uses_tokenizer_padding(self):
        tensors, raw = self.run_batch(5)
        self.assertEqual(tensors["input_ids"][1].tolist(), [0, 0, 3, 4, 5])
        self.assertEqual(tensors["attention_mask"][1].tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(tensors["position_ids"][1].tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(raw, [3, 4, 5])
