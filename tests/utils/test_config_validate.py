import unittest

from transformers import BertConfig, LlamaConfig


class ConfigValidateTest(unittest.TestCase):
    def test_valid_config_returns_empty(self):
        config = BertConfig()
        warnings = config.validate()
        self.assertEqual(warnings, [])

    def test_hidden_size_not_divisible_by_heads(self):
        config = BertConfig(hidden_size=768, num_attention_heads=7)
        warnings = config.validate()
        self.assertTrue(any("num_attention_heads" in w for w in warnings))

    def test_vocab_size_zero(self):
        config = BertConfig(vocab_size=0)
        warnings = config.validate()
        self.assertTrue(any("vocab_size" in w for w in warnings))

    def test_vocab_size_negative(self):
        config = BertConfig(vocab_size=-1)
        warnings = config.validate()
        self.assertTrue(any("vocab_size" in w for w in warnings))

    def test_max_position_embeddings_zero(self):
        config = BertConfig(max_position_embeddings=0)
        warnings = config.validate()
        self.assertTrue(any("max_position_embeddings" in w for w in warnings))

    def test_llama_valid(self):
        config = LlamaConfig()
        warnings = config.validate()
        self.assertEqual(warnings, [])

    def test_llama_bad_heads(self):
        config = LlamaConfig(hidden_size=4096, num_attention_heads=13)
        warnings = config.validate()
        self.assertTrue(any("num_attention_heads" in w for w in warnings))

    def test_multiple_issues(self):
        config = BertConfig(vocab_size=-1, hidden_size=100, num_attention_heads=7, max_position_embeddings=0)
        warnings = config.validate()
        self.assertGreaterEqual(len(warnings), 3)
