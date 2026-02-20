import logging
import os
import unittest
from unittest.mock import patch

from transformers.utils.logging import _get_default_logging_level


class GetDefaultLoggingLevelTest(unittest.TestCase):
    def test_unset_returns_default(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("TRANSFORMERS_VERBOSITY", None)
            level = _get_default_logging_level()
            self.assertEqual(level, logging.WARNING)

    def test_lowercase_info(self):
        with patch.dict(os.environ, {"TRANSFORMERS_VERBOSITY": "info"}):
            self.assertEqual(_get_default_logging_level(), logging.INFO)

    def test_uppercase_INFO(self):
        with patch.dict(os.environ, {"TRANSFORMERS_VERBOSITY": "INFO"}):
            self.assertEqual(_get_default_logging_level(), logging.INFO)

    def test_mixed_case_Debug(self):
        with patch.dict(os.environ, {"TRANSFORMERS_VERBOSITY": "Debug"}):
            self.assertEqual(_get_default_logging_level(), logging.DEBUG)

    def test_uppercase_WARNING(self):
        with patch.dict(os.environ, {"TRANSFORMERS_VERBOSITY": "WARNING"}):
            self.assertEqual(_get_default_logging_level(), logging.WARNING)

    def test_invalid_value_falls_back(self):
        with patch.dict(os.environ, {"TRANSFORMERS_VERBOSITY": "INVALID_LEVEL"}):
            level = _get_default_logging_level()
            self.assertEqual(level, logging.WARNING)
