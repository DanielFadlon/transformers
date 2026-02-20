import unittest

from transformers import BertConfig, GPT2Config
from transformers.utils.model_size import estimate_model_size


class EstimateModelSizeTest(unittest.TestCase):
    def test_bert_base_returns_positive(self):
        config = BertConfig()
        result = estimate_model_size(config)
        self.assertGreater(result["total_params"], 0)
        self.assertGreater(result["memory_mb_fp32"], 0)
        self.assertGreater(result["memory_mb_fp16"], 0)

    def test_fp16_is_half_fp32(self):
        config = BertConfig()
        result = estimate_model_size(config)
        self.assertAlmostEqual(result["memory_mb_fp16"], result["memory_mb_fp32"] / 2, places=2)

    def test_gpt2_returns_positive(self):
        config = GPT2Config()
        result = estimate_model_size(config)
        self.assertGreater(result["total_params"], 0)

    def test_larger_hidden_size_means_more_params(self):
        small = estimate_model_size(BertConfig(hidden_size=256))
        large = estimate_model_size(BertConfig(hidden_size=1024))
        self.assertGreater(large["total_params"], small["total_params"])

    def test_more_layers_means_more_params(self):
        shallow = estimate_model_size(BertConfig(num_hidden_layers=2))
        deep = estimate_model_size(BertConfig(num_hidden_layers=24))
        self.assertGreater(deep["total_params"], shallow["total_params"])

    def test_result_keys(self):
        result = estimate_model_size(BertConfig())
        self.assertIn("total_params", result)
        self.assertIn("memory_mb_fp32", result)
        self.assertIn("memory_mb_fp16", result)
