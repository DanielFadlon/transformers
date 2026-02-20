import json
import unittest

from transformers.utils.list_models import list_registered_models


class ListModelsCommandTest(unittest.TestCase):
    def test_returns_non_empty(self):
        models = list_registered_models()
        self.assertGreater(len(models), 0)

    def test_each_entry_has_model_type_and_class(self):
        models = list_registered_models()
        for m in models:
            self.assertIn("model_type", m)
            self.assertIn("class_name", m)

    def test_filter_works(self):
        models = list_registered_models(pattern="bert")
        self.assertGreater(len(models), 0)
        for m in models:
            self.assertIn("bert", m["model_type"].lower())

    def test_filter_no_match(self):
        models = list_registered_models(pattern="zzz_nonexistent_model_zzz")
        self.assertEqual(len(models), 0)

    def test_json_serializable(self):
        models = list_registered_models()
        json_str = json.dumps(models)
        self.assertIsInstance(json_str, str)
