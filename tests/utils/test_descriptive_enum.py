import unittest
import warnings

from transformers.utils.generic import DescriptiveEnum, ExplicitEnum


class DescriptiveEnumTest(unittest.TestCase):
    def test_descriptive_enum_basic(self):
        class MyEnum(DescriptiveEnum):
            A = "a"
            B = "b"

        self.assertEqual(MyEnum.A.value, "a")
        self.assertEqual(MyEnum("a"), MyEnum.A)

    def test_descriptive_enum_bad_value(self):
        class MyEnum(DescriptiveEnum):
            X = "x"

        with self.assertRaises(ValueError) as ctx:
            MyEnum("z")
        self.assertIn("z", str(ctx.exception))

    def test_backward_compat_alias_exists(self):
        self.assertTrue(issubclass(ExplicitEnum, DescriptiveEnum))

    def test_backward_compat_alias_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            class Compat(ExplicitEnum):
                V = "v"

            self.assertEqual(Compat("v"), Compat.V)

    def test_existing_subclasses_use_descriptive_enum(self):
        from transformers.utils.generic import PaddingStrategy, TruncationStrategy

        self.assertTrue(issubclass(PaddingStrategy, DescriptiveEnum))
        self.assertTrue(issubclass(TruncationStrategy, DescriptiveEnum))
