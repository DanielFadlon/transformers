import unittest

from transformers import pipeline
from transformers.testing_utils import require_torch


@require_torch
class QANoAnswerTest(unittest.TestCase):
    def setUp(self):
        self.qa = pipeline(
            task="question-answering",
            model="hf-internal-testing/tiny-random-BertForQuestionAnswering",
        )

    def test_handle_impossible_answer_includes_empty(self):
        result = self.qa(
            question="What is the capital?",
            context="Some random context that might not have an answer.",
            handle_impossible_answer=True,
            top_k=50,
        )
        if isinstance(result, dict):
            result = [result]
        has_empty = any(r["answer"] == "" for r in result)
        self.assertTrue(has_empty, "Expected an empty-answer candidate when handle_impossible_answer=True")

    def test_without_impossible_answer_no_empty(self):
        result = self.qa(
            question="What is the capital?",
            context="The capital of France is Paris.",
            handle_impossible_answer=False,
            top_k=5,
        )
        for r in result:
            self.assertNotEqual(r["answer"], "")

    def test_handle_impossible_answer_has_score(self):
        result = self.qa(
            question="Unknown question?",
            context="Something.",
            handle_impossible_answer=True,
            top_k=3,
        )
        for r in result:
            self.assertIn("score", r)
            self.assertIsInstance(r["score"], float)

    def test_no_answer_threshold_filters(self):
        result = self.qa(
            question="What?",
            context="Context.",
            handle_impossible_answer=True,
            no_answer_threshold=0.5,
            top_k=5,
        )
        for r in result:
            self.assertGreaterEqual(r["score"], 0.5)
