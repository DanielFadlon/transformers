import unittest

from transformers import AutoTokenizer
from transformers.testing_utils import require_torch
from transformers.utils.tokenizer_stats import compute_tokenization_stats


class ComputeTokenizationStatsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-BertForMaskedLM")

    def test_basic_stats(self):
        texts = ["Hello world", "This is a test"]
        stats = compute_tokenization_stats(self.tokenizer, texts)
        self.assertGreater(stats["total_tokens"], 0)
        self.assertGreater(stats["avg_tokens_per_text"], 0)
        self.assertEqual(stats["min_tokens"], min(stats["min_tokens"], stats["max_tokens"]))

    def test_compression_ratio(self):
        texts = ["Hello world"]
        stats = compute_tokenization_stats(self.tokenizer, texts)
        self.assertGreater(stats["compression_ratio"], 0)

    def test_single_text(self):
        stats = compute_tokenization_stats(self.tokenizer, ["hi"])
        self.assertEqual(stats["min_tokens"], stats["max_tokens"])
        self.assertEqual(stats["avg_tokens_per_text"], stats["total_tokens"])

    def test_empty_list(self):
        stats = compute_tokenization_stats(self.tokenizer, [])
        self.assertEqual(stats["total_tokens"], 0)
        self.assertEqual(stats["avg_tokens_per_text"], 0)

    def test_result_keys(self):
        stats = compute_tokenization_stats(self.tokenizer, ["test"])
        expected_keys = {"total_tokens", "avg_tokens_per_text", "max_tokens", "min_tokens", "unk_token_count", "compression_ratio"}
        self.assertEqual(set(stats.keys()), expected_keys)
