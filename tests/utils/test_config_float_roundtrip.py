import json
import math
import tempfile
import unittest

from transformers import BertConfig
from transformers.configuration_utils import PreTrainedConfig


class ConfigFloatRoundtripTest(unittest.TestCase):
    def _roundtrip_via_file(self, config):
        """Save to dir and load back."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config.save_pretrained(tmp_dir)
            return config.__class__.from_pretrained(tmp_dir)

    def _roundtrip_via_json_string(self, config):
        """Encode -> json string -> decode."""
        config_dict = config.to_dict()
        encoded = PreTrainedConfig._encode_special_floats(config_dict)
        json_str = json.dumps(encoded)
        decoded = json.loads(json_str)
        return PreTrainedConfig._decode_special_floats(decoded)

    def test_positive_infinity_roundtrip(self):
        config = BertConfig()
        config.custom_float = float("inf")
        loaded = self._roundtrip_via_file(config)
        self.assertEqual(loaded.custom_float, float("inf"))

    def test_negative_infinity_roundtrip(self):
        config = BertConfig()
        config.custom_float = float("-inf")
        loaded = self._roundtrip_via_file(config)
        self.assertEqual(loaded.custom_float, float("-inf"))

    def test_nan_roundtrip(self):
        config = BertConfig()
        config.custom_float = float("nan")
        loaded = self._roundtrip_via_file(config)
        self.assertTrue(math.isnan(loaded.custom_float))

    def test_special_float_in_nested_list(self):
        config = BertConfig()
        config.custom_list = [1.0, float("inf"), float("-inf"), float("nan")]
        loaded = self._roundtrip_via_file(config)
        self.assertEqual(loaded.custom_list[0], 1.0)
        self.assertEqual(loaded.custom_list[1], float("inf"))
        self.assertEqual(loaded.custom_list[2], float("-inf"))
        self.assertTrue(math.isnan(loaded.custom_list[3]))

    def test_special_float_in_nested_dict(self):
        config = BertConfig()
        config.custom_dict = {"a": float("inf"), "b": float("-inf")}
        loaded = self._roundtrip_via_file(config)
        self.assertEqual(loaded.custom_dict["a"], float("inf"))
        self.assertEqual(loaded.custom_dict["b"], float("-inf"))

    def test_encode_decode_symmetry(self):
        config = BertConfig()
        config.custom_float = float("inf")
        config.neg_inf_val = float("-inf")
        config.nan_val = float("nan")
        decoded = self._roundtrip_via_json_string(config)
        self.assertEqual(decoded["custom_float"], float("inf"))
        self.assertEqual(decoded["neg_inf_val"], float("-inf"))
        self.assertTrue(math.isnan(decoded["nan_val"]))

    def test_diff_dict_roundtrip_with_special_floats(self):
        """to_json_string(use_diff=True) must also handle special floats."""
        config = BertConfig()
        config.custom_inf = float("inf")
        json_str = config.to_json_string(use_diff=True)
        parsed = json.loads(json_str)
        decoded = PreTrainedConfig._decode_special_floats(parsed)
        self.assertEqual(decoded["custom_inf"], float("inf"))

    def test_normal_floats_unaffected(self):
        config = BertConfig()
        config.learning_rate = 0.001
        loaded = self._roundtrip_via_file(config)
        self.assertAlmostEqual(loaded.learning_rate, 0.001)
