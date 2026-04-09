import math
import unittest

from linear_algebra_toolkit import Matrix, Vector


class VectorTests(unittest.TestCase):
    def test_vector_constructor_validates_input(self):
        with self.assertRaises(TypeError):
            Vector((1, 2, 3))

        with self.assertRaises(ValueError):
            Vector([])

        with self.assertRaises(TypeError):
            Vector([1, "x"])

    def test_vector_shape_len_round_abs_and_matrix_views(self):
        vector = Vector([1.234, -2.345, 3.456])

        self.assertEqual(vector.shape, (3,))
        self.assertEqual(len(vector), 3)
        self.assertEqual(round(vector, 2), Vector([1.23, -2.35, 3.46]))
        self.assertEqual(abs(vector), Vector([1.234, 2.345, 3.456]))
        self.assertEqual(vector.as_row_matrix(), Matrix([[1.234, -2.345, 3.456]]))
        self.assertEqual(vector.as_col_matrix(), Matrix([[1.234], [-2.345], [3.456]]))

    def test_vector_add_and_subtract_vectors(self):
        left = Vector([1, 2, 3])
        right = Vector([4, 5, 6])

        self.assertEqual(left + right, Vector([5, 7, 9]))
        self.assertEqual(left - right, Vector([-3, -3, -3]))

    def test_vector_add_and_subtract_row_and_column_matrices(self):
        vector = Vector([1, 2, 3])
        row_matrix = Matrix([[4, 5, 6]])
        col_matrix = Matrix([[4], [5], [6]])

        self.assertEqual(vector + row_matrix, Matrix([[5, 7, 9]]))
        self.assertEqual(vector - row_matrix, Matrix([[-3, -3, -3]]))
        self.assertEqual(vector + col_matrix, Matrix([[5], [7], [9]]))
        self.assertEqual(vector - col_matrix, Matrix([[-3], [-3], [-3]]))

    def test_vector_add_rejects_invalid_operands(self):
        with self.assertRaises(RuntimeError):
            Vector([1, 2]) + Vector([1])

        with self.assertRaises(ValueError):
            Vector([1, 2]) + Matrix([[1, 2], [3, 4]])

        with self.assertRaises(TypeError):
            Vector([1, 2]) + 1

    def test_vector_multiply_and_divide(self):
        left = Vector([2, 4, 6])
        right = Vector([1, 2, 3])
        divisor = Vector([2, 0, 3])

        self.assertEqual(left * 2, Vector([4, 8, 12]))
        self.assertEqual(3 * right, Vector([3, 6, 9]))
        self.assertEqual(left * right, Vector([2, 8, 18]))
        self.assertEqual(left / 2, Vector([1.0, 2.0, 3.0]))
        self.assertEqual(left / divisor, Vector([1.0, 0, 2.0]))

        with self.assertRaises(TypeError):
            left * Matrix([[1, 2, 3]])

    def test_vector_dot_products_and_matrix_product(self):
        vector = Vector([5, 6])
        other_vector = Vector([1, 0])
        matrix = Matrix([[1, 2], [3, 4]])

        self.assertEqual(vector @ other_vector, 5)
        self.assertEqual(vector @ matrix, Vector([23, 34]))

    def test_vector_matmul_rejects_incompatible_shapes(self):
        with self.assertRaises(ValueError):
            Vector([1, 2]) @ Matrix([[1, 2, 3]])

        with self.assertRaises(TypeError):
            Vector([1, 2]) @ 1

    def test_vector_norms_and_normalized(self):
        vector = Vector([3, 4])
        normalized = vector.normalized

        self.assertEqual(vector.norm(), 5.0)
        self.assertEqual(vector.norm(mode="manhattan"), 7)
        self.assertEqual(vector.norm(mode="max"), 4)
        self.assertAlmostEqual(normalized.vector_elements[0], 0.6)
        self.assertAlmostEqual(normalized.vector_elements[1], 0.8)
        self.assertAlmostEqual(normalized.norm(), 1.0)

        with self.assertRaises(ValueError):
            vector.norm(mode="unknown")

        with self.assertRaises(ValueError):
            Vector([0, 0]).normalized

    def test_vector_orthogonal_check(self):
        vec1 = Vector([10, 0, 0])
        vec2 = Vector([0, 6, 1])
        is_orthogonal_to = vec1.is_orthogonal_to(vec2)
        self.assertTrue(is_orthogonal_to)
        is_orthonormal_to = vec1.is_orthonormal_to(vec2)
        self.assertFalse(is_orthonormal_to)


        vec1 = Vector([1, 0, 0])
        vec2 = Vector([0, 0, 1])
        is_orthogonal_to = vec1.is_orthogonal_to(vec2)
        self.assertTrue(is_orthogonal_to)
        is_orthonormal_to = vec1.is_orthonormal_to(vec2)
        self.assertTrue(is_orthonormal_to)


class MatrixTests(unittest.TestCase):
    def test_matrix_constructor_validates_shape(self):
        with self.assertRaises(TypeError):
            Matrix((1, 2))

        with self.assertRaises(ValueError):
            Matrix([])

        with self.assertRaises(TypeError):
            Matrix([1, 2])

        with self.assertRaises(ValueError):
            Matrix([[1, 2], []])

        with self.assertRaises(ValueError):
            Matrix([[1, 2], [3]])

    def test_matrix_shape_round_abs_transpose_and_flatten(self):
        matrix = Matrix([[1.234, -2.345], [-3.456, 4.567]])

        self.assertEqual(matrix.shape, (2, 2))
        self.assertEqual(round(matrix, 2), Matrix([[1.23, -2.35], [-3.46, 4.57]]))
        self.assertEqual(abs(matrix), Matrix([[1.234, 2.345], [3.456, 4.567]]))
        self.assertEqual(matrix.T, Matrix([[1.234, -3.456], [-2.345, 4.567]]))
        self.assertEqual(matrix.get_flatten_elements(), [1.234, -2.345, -3.456, 4.567])

    def test_matrix_add_and_subtract_matrices(self):
        left = Matrix([[1, 2], [3, 4]])
        right = Matrix([[5, 6], [7, 8]])

        self.assertEqual(left + right, Matrix([[6, 8], [10, 12]]))
        self.assertEqual(left - right, Matrix([[-4, -4], [-4, -4]]))

    def test_matrix_add_and_subtract_vectors(self):
        row_matrix = Matrix([[1, 2, 3]])
        col_matrix = Matrix([[1], [2], [3]])
        vector = Vector([4, 5, 6])

        self.assertEqual(row_matrix + vector, Matrix([[5, 7, 9]]))
        self.assertEqual(row_matrix - vector, Matrix([[-3, -3, -3]]))
        self.assertEqual(col_matrix + vector, Matrix([[5], [7], [9]]))
        self.assertEqual(col_matrix - vector, Matrix([[-3], [-3], [-3]]))

    def test_matrix_add_rejects_invalid_shapes(self):
        with self.assertRaises(RuntimeError):
            Matrix([[1, 2]]) + Matrix([[1], [2]])

        with self.assertRaises(ValueError):
            Matrix([[1, 2], [3, 4]]) + Vector([1, 2])

        with self.assertRaises(TypeError):
            Matrix([[1, 2]]) + 1

    def test_matrix_multiply_and_divide(self):
        left = Matrix([[2, 4], [6, 8]])
        right = Matrix([[1, 2], [3, 4]])
        divisor = Matrix([[2, 0], [3, 4]])

        self.assertEqual(left * 2, Matrix([[4, 8], [12, 16]]))
        self.assertEqual(3 * right, Matrix([[3, 6], [9, 12]]))
        self.assertEqual(left * right, Matrix([[2, 8], [18, 32]]))
        self.assertEqual(left / 2, Matrix([[1.0, 2.0], [3.0, 4.0]]))
        self.assertEqual(left / divisor, Matrix([[1.0, 0], [2.0, 2.0]]))

        with self.assertRaises(TypeError):
            left / Vector([1, 2])

    def test_matrix_products(self):
        left = Matrix([[1, 2], [3, 4]])
        right = Matrix([[5, 6], [7, 8]])
        vector = Vector([5, 6])

        self.assertEqual(left @ right, Matrix([[19, 22], [43, 50]]))
        self.assertEqual(left @ vector, Vector([17, 39]))

    def test_matrix_matmul_rejects_incompatible_shapes(self):
        with self.assertRaises(RuntimeError):
            Matrix([[1, 2]]) @ Matrix([[1, 2]])

        with self.assertRaises(ValueError):
            Matrix([[1, 2, 3]]) @ Vector([1, 2])

        with self.assertRaises(TypeError):
            Matrix([[1, 2]]) @ 1

    def test_matrix_row_and_column_access_return_copies(self):
        matrix = Matrix([[1, 2], [3, 4]])

        row = matrix.get_row_elements(0)
        column = matrix.get_col_elements(1)

        row[0] = 99
        column[0] = 88

        self.assertEqual(matrix, Matrix([[1, 2], [3, 4]]))

    def test_matrix_norm(self):
        matrix = Matrix([[1, 2], [3, 4]])

        self.assertAlmostEqual(matrix.norm(), math.sqrt(30))

    def test_matrix_identity_checks(self):
        identity = Matrix([[1, 0], [0, 1]])
        near_identity = Matrix([[0.9999999999999998, 0], [0, 1.0000000000000002]])
        non_identity = Matrix([[1, 0.1], [0, 1]])
        non_square = Matrix([[1, 0, 0], [0, 1, 0]])

        self.assertTrue(identity.is_identity())
        self.assertTrue(near_identity.is_identity())
        self.assertFalse(non_identity.is_identity())
        self.assertFalse(non_square.is_identity())

    def test_matrix_has_orthonormal_columns(self):
        scale = 1 / math.sqrt(2)
        orthonormal = Matrix([[scale, scale], [scale, -scale]])
        not_orthonormal = Matrix([[1, 0], [0, 2]])

        self.assertTrue(orthonormal.has_orthonormal_columns())
        self.assertFalse(not_orthonormal.has_orthonormal_columns())


if __name__ == "__main__":
    unittest.main()
