import unittest

import numpy as np

from transformers.pipelines.text_classification import ClassificationFunction, apply_activation


class ApplyActivationTest(unittest.TestCase):
    def test_sigmoid(self):
        outputs = np.array([0.0, 1.0, -1.0])
        result = apply_activation(outputs, ClassificationFunction.SIGMOID)
        expected = 1.0 / (1.0 + np.exp(-outputs))
        np.testing.assert_allclose(result, expected)

    def test_softmax(self):
        outputs = np.array([1.0, 2.0, 3.0])
        result = apply_activation(outputs, ClassificationFunction.SOFTMAX)
        maxes = np.max(outputs, axis=-1, keepdims=True)
        shifted_exp = np.exp(outputs - maxes)
        expected = shifted_exp / shifted_exp.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(result, expected)

    def test_none_passthrough(self):
        outputs = np.array([5.0, -3.0])
        result = apply_activation(outputs, ClassificationFunction.NONE)
        np.testing.assert_array_equal(result, outputs)

    def test_invalid_raises(self):
        with self.assertRaises(ValueError):
            apply_activation(np.array([1.0]), "bogus")
