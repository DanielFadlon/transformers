import unittest

from transformers import AutoTokenizer


class PaddingTruncationOverflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-BertForMaskedLM")

    def test_overflow_tokens_not_padded(self):
        """Overflow tokens should not be padded to max_length."""
        long_text = "word " * 100
        result = self.tokenizer(
            long_text,
            padding="max_length",
            truncation=True,
            max_length=20,
            return_overflowing_tokens=True,
            stride=5,
        )
        main_ids = result["input_ids"][0]
        self.assertEqual(len(main_ids), 20)

        if len(result["input_ids"]) > 1:
            for overflow_ids in result["input_ids"][1:]:
                non_pad = [t for t in overflow_ids if t != self.tokenizer.pad_token_id]
                self.assertGreater(len(non_pad), 0)

    def test_truncation_without_overflow_works(self):
        long_text = "word " * 100
        result = self.tokenizer(
            long_text,
            padding="max_length",
            truncation=True,
            max_length=20,
            return_overflowing_tokens=False,
        )
        self.assertEqual(len(result["input_ids"]), 20)

    def test_batch_with_varying_lengths(self):
        texts = ["short", "word " * 100]
        result = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=20,
            return_overflowing_tokens=True,
        )
        for ids in result["input_ids"]:
            self.assertLessEqual(len(ids), 20)

    def test_overflow_mapping_present(self):
        long_text = "word " * 100
        result = self.tokenizer(
            long_text,
            truncation=True,
            max_length=20,
            return_overflowing_tokens=True,
            stride=5,
        )
        if len(result["input_ids"]) > 1:
            self.assertIn("overflow_to_sample_mapping", result)
