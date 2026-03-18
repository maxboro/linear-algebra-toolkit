import unittest

from linear_algebra_toolkit.utils import zero_aware_division, vector_dot_product


class UtilsTests(unittest.TestCase):
    def test_zero_aware_division_returns_zero_for_zero_divisor(self):
        self.assertEqual(zero_aware_division(5, 0), 0)
        self.assertEqual(zero_aware_division(9, 3), 3)

    def test_vector_dot_product(self):
        self.assertEqual(vector_dot_product([1, 2, 3], [4, 5, 6]), 32)

        with self.assertRaises(RuntimeError):
            vector_dot_product([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
