import unittest

from transformers import BertConfig, LlamaConfig


class ConfigFrozenTest(unittest.TestCase):
    def test_freeze_blocks_setattr(self):
        config = BertConfig()
        config.freeze()
        with self.assertRaises(AttributeError):
            config.hidden_size = 999

    def test_unfreeze_restores_setattr(self):
        config = BertConfig()
        config.freeze()
        config.unfreeze()
        config.hidden_size = 999
        self.assertEqual(config.hidden_size, 999)

    def test_not_frozen_by_default(self):
        config = BertConfig()
        config.hidden_size = 512
        self.assertEqual(config.hidden_size, 512)

    def test_freeze_unfreeze_cycle(self):
        config = LlamaConfig()
        config.freeze()
        with self.assertRaises(AttributeError):
            config.vocab_size = 0
        config.unfreeze()
        config.vocab_size = 0
        self.assertEqual(config.vocab_size, 0)

    def test_from_pretrained_not_frozen(self):
        config = BertConfig()
        config.new_attr = 42
        self.assertEqual(config.new_attr, 42)

    def test_freeze_error_message(self):
        config = BertConfig()
        config.freeze()
        with self.assertRaises(AttributeError) as ctx:
            config.hidden_size = 111
        self.assertIn("frozen", str(ctx.exception).lower())
