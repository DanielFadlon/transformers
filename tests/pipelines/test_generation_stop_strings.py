import unittest

from transformers import pipeline
from transformers.testing_utils import require_torch


@require_torch
class TextGenerationStopStringsTest(unittest.TestCase):
    def setUp(self):
        self.generator = pipeline(
            task="text-generation",
            model="hf-internal-testing/tiny-random-GPT2LMHeadModel",
        )

    def test_stop_strings_accepted(self):
        result = self.generator("Once upon", stop_strings=["."], max_new_tokens=20)
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)

    def test_stop_strings_single_string(self):
        result = self.generator("Once upon", stop_strings=["the"], max_new_tokens=20)
        self.assertIsInstance(result, list)

    def test_stop_strings_multiple(self):
        result = self.generator("Once upon", stop_strings=[".", "!"], max_new_tokens=20)
        self.assertIsInstance(result, list)

    def test_without_stop_strings(self):
        result = self.generator("Once upon", max_new_tokens=5)
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
