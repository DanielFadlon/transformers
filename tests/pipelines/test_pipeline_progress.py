import unittest

from transformers import pipeline
from transformers.testing_utils import require_torch


@require_torch
class PipelineBatchProgressTest(unittest.TestCase):
    def test_show_progress_accepted(self):
        text_classifier = pipeline(
            task="text-classification",
            model="hf-internal-testing/tiny-random-distilbert",
            framework="pt",
        )
        results = text_classifier(["hello", "world"], show_progress=True)
        self.assertEqual(len(results), 2)

    def test_show_progress_false_works(self):
        text_classifier = pipeline(
            task="text-classification",
            model="hf-internal-testing/tiny-random-distilbert",
            framework="pt",
        )
        results = text_classifier(["hello", "world"], show_progress=False)
        self.assertEqual(len(results), 2)

    def test_show_progress_single_input(self):
        text_classifier = pipeline(
            task="text-classification",
            model="hf-internal-testing/tiny-random-distilbert",
            framework="pt",
        )
        result = text_classifier("hello", show_progress=True)
        self.assertIsInstance(result, (dict, list))
