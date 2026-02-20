import unittest

from transformers import BertConfig
from transformers.utils.config_diff import diff_configs


class DiffConfigsTest(unittest.TestCase):
    def test_identical_configs_return_empty(self):
        a = BertConfig()
        b = BertConfig()
        result = diff_configs(a, b)
        self.assertEqual(result["added"], {})
        self.assertEqual(result["removed"], {})
        self.assertEqual(result["changed"], {})

    def test_changed_values_detected(self):
        a = BertConfig(hidden_size=768)
        b = BertConfig(hidden_size=1024)
        result = diff_configs(a, b)
        self.assertIn("hidden_size", result["changed"])
        self.assertEqual(result["changed"]["hidden_size"]["old"], 768)
        self.assertEqual(result["changed"]["hidden_size"]["new"], 1024)

    def test_added_attribute_detected(self):
        a = BertConfig()
        b = BertConfig()
        b.custom_new_attr = 42
        result = diff_configs(a, b)
        self.assertIn("custom_new_attr", result["added"])
        self.assertEqual(result["added"]["custom_new_attr"], 42)

    def test_removed_attribute_detected(self):
        a = BertConfig()
        a.custom_old_attr = "hello"
        b = BertConfig()
        result = diff_configs(a, b)
        self.assertIn("custom_old_attr", result["removed"])
        self.assertEqual(result["removed"]["custom_old_attr"], "hello")

    def test_private_attributes_ignored(self):
        a = BertConfig()
        b = BertConfig()
        a._private = "secret"
        b._other_private = "also_secret"
        result = diff_configs(a, b)
        self.assertNotIn("_private", result["removed"])
        self.assertNotIn("_other_private", result["added"])

    def test_multiple_changes(self):
        a = BertConfig(hidden_size=768, num_attention_heads=12, vocab_size=30522)
        b = BertConfig(hidden_size=512, num_attention_heads=8, vocab_size=30522)
        result = diff_configs(a, b)
        self.assertIn("hidden_size", result["changed"])
        self.assertIn("num_attention_heads", result["changed"])
        self.assertNotIn("vocab_size", result["changed"])
