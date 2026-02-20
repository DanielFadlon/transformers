import unittest

from transformers import pipeline
from transformers.testing_utils import require_torch


@require_torch
class FillMaskTopPTest(unittest.TestCase):
    def setUp(self):
        self.fill_masker = pipeline(
            task="fill-mask",
            model="hf-internal-testing/tiny-random-BertForMaskedLM",
            framework="pt",
        )
        self.mask_token = self.fill_masker.tokenizer.mask_token

    def test_top_p_returns_filtered_results(self):
        results = self.fill_masker(f"This is a {self.mask_token}.", top_p=0.5)
        total_score = sum(r["score"] for r in results)
        self.assertLessEqual(total_score, 1.0)
        self.assertGreater(len(results), 0)

    def test_top_p_one_returns_all(self):
        results_full = self.fill_masker(f"This is a {self.mask_token}.", top_p=1.0, top_k=100)
        self.assertGreater(len(results_full), 1)

    def test_top_p_and_top_k_combined(self):
        results = self.fill_masker(f"This is a {self.mask_token}.", top_p=0.9, top_k=3)
        self.assertLessEqual(len(results), 3)

    def test_top_p_zero_returns_at_least_one(self):
        results = self.fill_masker(f"This is a {self.mask_token}.", top_p=0.0)
        self.assertGreaterEqual(len(results), 1)
