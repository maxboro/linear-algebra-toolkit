"""Core linear algebra objects used throughout the toolkit.

The module exposes lightweight ``Vector`` and ``Matrix`` classes designed for
educational use and implemented without third-party numerical libraries.
"""

import math
from abc import ABC, abstractmethod
from typing import Any, List

from .utils import zero_aware_division, vector_dot_product


class LAObject(ABC):
    """Base class for objects that support additive arithmetic."""

    @abstractmethod
    def additive_operation(self, other, sign):
        """Implement addition or subtraction against another object.

        Args:
            other: The value to combine with ``self``.
            sign: ``1`` for addition and ``-1`` for subtraction.
        """
        pass

    def __add__(self, other):
        return self.additive_operation(other, sign = 1)

    def __sub__(self, other):
        return self.additive_operation(other, sign = -1)


class Vector(LAObject):
    """One-dimensional numeric object with basic linear algebra operations.

    Vectors support:
    - addition and subtraction with vectors of the same length
    - addition and subtraction with ``1 x n`` or ``n x 1`` matrices
    - scalar and element-wise multiplication and division
    - dot products with vectors and multiplication by compatible matrices
    - common norms, normalization, and conversion to matrix form
    """

    def __init__(self, vector_elements: List[Any]):
        """Create a vector from a non-empty list of numeric values."""
        if not isinstance(vector_elements, list):
            raise TypeError("Should be a list")
        if len(vector_elements) == 0:
            raise ValueError("Empty vectors are not allowed")

        for element in vector_elements:
            if not isinstance(element, (int, float)):
                raise TypeError("Should be an int or float")

        self.n = len(vector_elements)
        self._vector_elements = vector_elements

    @property
    def vector_elements(self):
        """Return the stored vector elements."""
        return self._vector_elements

    def __repr__(self):
        return f"Vector({self.vector_elements}, n elements={self.n})"

    def _require_other_vector(self, other):
        if not isinstance(other, Vector):
            raise RuntimeError("Operation is possible only among Vectors")

    def _require_similar_shape(self, other):
        if self.n != other.n:
            raise RuntimeError(f"Need to be with similar shapes {self.n} != {other.n}")

    @staticmethod
    def _create_none_list(n):
        new_list = [None for _ in range(n)]
        return new_list

    @property
    def shape(self):
        """Return the vector shape as a one-item tuple."""
        return (self.n,)

    def __eq__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        return self.vector_elements == other.vector_elements

    def __ne__(self, other):
        if not isinstance(other, Vector):
            return NotImplemented
        return self.vector_elements != other.vector_elements

    def __round__(self, ndigits: int = None):
        result = self._create_none_list(self.n)
        for n_ind in range(self.n):
            result[n_ind] = round(self.vector_elements[n_ind], ndigits)
        return Vector(result)

    def additive_operation(self, other, sign):
        if isinstance(other, Vector):
            self._require_similar_shape(other)

            result = self._create_none_list(self.n)
            for n_ind in range(self.n):
                result[n_ind] = self.vector_elements[n_ind] + sign * other.vector_elements[n_ind]
            return Vector(result)
        elif isinstance(other, Matrix):
            if other.shape[0] == 1:
                return self.as_row_matrix() + sign * other
            elif other.shape[1] == 1:
                return self.as_col_matrix() + sign * other
            else:
                raise ValueError(f"Operation cannot be performed for shape of other {other.shape}, must be mx1, 1xn")
        else:
            raise TypeError("Other should be Vector or Matrix")

    def __mul__(self, other):
        result = self._create_none_list(self.n)
        if isinstance(other, (int, float)):
            for n_ind in range(self.n):
                result[n_ind] = self.vector_elements[n_ind] * other
        elif isinstance(other, Vector):
            # Hadamard product
            self._require_similar_shape(other)
            for n_ind in range(self.n):
                result[n_ind] = self.vector_elements[n_ind] * other.vector_elements[n_ind]
        else:
            raise TypeError("Not supported")
        return Vector(result)

    def __truediv__(self, other):
        result = self._create_none_list(self.n)
        if isinstance(other, (int, float)):
            for n_ind in range(self.n):
                result[n_ind] = zero_aware_division(self.vector_elements[n_ind], other)
        elif isinstance(other, Vector):
            # element wise
            self._require_similar_shape(other)
            for n_ind in range(self.n):
                result[n_ind] = zero_aware_division(self.vector_elements[n_ind], other.vector_elements[n_ind])
        else:
            raise TypeError("Not supported")
        return Vector(result)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __matmul__(self, other):
        if isinstance(other, Vector):
            return vector_dot_product(self.vector_elements, other.vector_elements)
        elif isinstance(other, Matrix):
            if self.n != other.m:
                raise ValueError(f"{self.n} != {other.m}")
            result_elements = []
            for ind in range(other.n):
                matrix_row_elements = other.get_col_elements(ind)
                row_dot_product = vector_dot_product(self.vector_elements, matrix_row_elements)
                result_elements.append(row_dot_product)
            return Vector(result_elements)
        else:
            raise TypeError("Other should be Matrix or Vector")

    def norm(self, mode="euclidean"):
        """Return the vector norm for the requested mode.

        Supported modes are ``"euclidean"``, ``"manhattan"``, and ``"max"``.
        """
        if mode == "euclidean":
            return math.sqrt(sum([x**2 for x in self.vector_elements]))
        elif mode == "manhattan":
            return sum([abs(x) for x in self.vector_elements])
        elif mode == "max":
            return max([abs(x) for x in self.vector_elements])
        else:
            raise ValueError("Mode can be 'euclidean' or 'manhattan' or 'max'")
            

    def __len__(self):
        return len(self.vector_elements)

    @property
    def normalized(self):
        """Return a copy scaled to have Euclidean norm equal to ``1``."""
        current_norm = self.norm(mode="euclidean")
        if current_norm == 0:
            raise ValueError("Cannot normalize zero vector")
        norm_coef = 1 / current_norm
        return self.__mul__(norm_coef)

    def __abs__(self):
        new_vector_elements = [abs(x) for x in self.vector_elements]
        return Vector(new_vector_elements)

    def as_row_matrix(self) -> "Matrix":
        """Return the vector as a ``1 x n`` matrix."""
        return Matrix([self.vector_elements.copy()])
    
    def as_col_matrix(self) -> "Matrix":
        """Return the vector as a ``n x 1`` matrix."""
        matrix_elements = [[element] for element in self.vector_elements]
        return Matrix(matrix_elements)

    def is_orthogonal_to(self, other) -> bool:
        if not isinstance(other, Vector):
            raise TypeError("Operation can be performed with other Vector")
        dot_product = self @ other
        return math.isclose(dot_product, 0, abs_tol=1e-9)

    def is_orthonormal_to(self, other) -> bool:
        if not isinstance(other, Vector):
            raise TypeError("Operation can be performed with other Vector")
        dot_product = self @ other
        self_is_1 = math.isclose(self.norm(), 1, rel_tol=1e-9, abs_tol=1e-12)
        other_is_1 = math.isclose(other.norm(), 1, rel_tol=1e-9, abs_tol=1e-12)
        both_are_unit_vectors = self_is_1 and other_is_1
        return math.isclose(dot_product, 0, abs_tol=1e-9) and both_are_unit_vectors

class Matrix(LAObject):
    """Two-dimensional numeric object with basic matrix operations.

    Matrices support:
    - addition and subtraction with matrices of the same shape
    - addition and subtraction with compatible row or column vectors
    - scalar and element-wise multiplication and division
    - matrix-matrix and matrix-vector multiplication
    - transpose, flattening, absolute value, and the Frobenius norm
    """

    def __init__(self, matrix_elements: List[List[Any]]):
        """Create a matrix from a non-empty rectangular list of rows."""
        if not isinstance(matrix_elements, list):
            raise TypeError("Should be a list")
        if len(matrix_elements) == 0:
            raise ValueError("Empty matrixes are not allowed")

        n = None
        for row in matrix_elements:
            if not isinstance(row, list):
                raise TypeError("Should be a list")
            if len(row) == 0:
                raise ValueError("Empty matrix are not allowed")
            for element in row:
                if not isinstance(element, (int, float)):
                    raise TypeError("Should be an int or float")
            if n is None:
                n = len(row)
            elif n != len(row):
                raise ValueError("incorrect shape")

        self.m = len(matrix_elements)
        self.n = n
        self._matrix_elements = matrix_elements

    @property
    def matrix_elements(self):
        """Return the stored matrix elements."""
        return self._matrix_elements

    def __repr__(self):
        return f"Matrix({self.matrix_elements}, shape={self.m}x{self.n})"

    def _require_other_matrix(self, other):
        if not isinstance(other, Matrix):
            raise RuntimeError("Operation is possible only among Matrixes")

    def _require_similar_shape(self, other):
        if self.shape != other.shape:
            raise RuntimeError(f"Need to be with similar shapes {self.shape} != {other.shape}")

    @staticmethod
    def _create_none_list(m, n):
        new_list = [[None for _ in range(n)] for _ in range(m)]
        return new_list

    @property
    def shape(self):
        """Return the matrix shape as ``(rows, columns)``."""
        return (self.m, self.n)

    def __eq__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.matrix_elements == other.matrix_elements

    def __ne__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self.matrix_elements != other.matrix_elements

    def __round__(self, ndigits: int = None):
        result = self._create_none_list(self.m, self.n)
        for m_ind in range(self.m):
            for n_ind in range(self.n):
                result[m_ind][n_ind] = round(self.matrix_elements[m_ind][n_ind], ndigits)
        return Matrix(result)
    
    def additive_operation(self, other, sign):
        if isinstance(other, Vector):
            return sign * other + self
        elif isinstance(other, Matrix):
            self._require_similar_shape(other)

            result = self._create_none_list(self.m, self.n)
            for m_ind in range(self.m):
                for n_ind in range(self.n):
                    result[m_ind][n_ind] = self.matrix_elements[m_ind][n_ind] + sign * other.matrix_elements[m_ind][n_ind]
            return Matrix(result)
        else:
            raise TypeError("Other should be Vector or Matrix")

    def __mul__(self, other):
        result = self._create_none_list(self.m, self.n)
        if isinstance(other, (int, float)):
            for m_ind in range(self.m):
                for n_ind in range(self.n):
                    result[m_ind][n_ind] = self.matrix_elements[m_ind][n_ind] * other
        elif isinstance(other, Matrix):
            # Hadamard product
            self._require_similar_shape(other)
            for m_ind in range(self.m):
                for n_ind in range(self.n):
                    result[m_ind][n_ind] = self.matrix_elements[m_ind][n_ind] * other.matrix_elements[m_ind][n_ind]
        else:
            raise TypeError("Not supported")
        return Matrix(result)

    def __truediv__(self, other):
        result = self._create_none_list(self.m, self.n)
        if isinstance(other, (int, float)):
            for m_ind in range(self.m):
                for n_ind in range(self.n):
                    result[m_ind][n_ind] = zero_aware_division(self.matrix_elements[m_ind][n_ind], other)
        elif isinstance(other, Matrix):
            self._require_similar_shape(other)
            for m_ind in range(self.m):
                for n_ind in range(self.n):
                    result[m_ind][n_ind] = zero_aware_division(self.matrix_elements[m_ind][n_ind], other.matrix_elements[m_ind][n_ind])
        else:
            raise TypeError("Not supported")
        return Matrix(result)

    def __rmul__(self, other):
        return self.__mul__(other)

    def get_row_elements(self, index: int) -> list:
        """Return a copy of the row at ``index``."""
        return self.matrix_elements[index].copy()

    def get_col_elements(self, index: int) -> list:
        """Return a copy of the column at ``index``."""
        col_elements = []
        for row in self.matrix_elements:
            col_elements.append(row[index])
        return col_elements

    def __matmul__(self, other):
        if isinstance(other, Matrix):
            if self.n != other.m:
                raise RuntimeError(f"Incompatible shape {self.n} != {other.m}")

            result = self._create_none_list(self.m, other.n)
            for m_ind in range(self.m):
                for n_ind in range(other.n):
                    self_row = self.get_row_elements(m_ind)
                    other_col = other.get_col_elements(n_ind)
                    dot_product = vector_dot_product(self_row, other_col)
                    result[m_ind][n_ind] = dot_product
            return Matrix(result)
        elif isinstance(other, Vector):
            if self.n != other.n:
                raise ValueError(f"{self.n} != {other.n}")
            result_elements = []
            for self_row in self.matrix_elements:
                row_dot_product = vector_dot_product(self_row, other.vector_elements)
                result_elements.append(row_dot_product)
            return Vector(result_elements)
        else:
            raise TypeError("Other should be Matrix or Vector")

    def get_flatten_elements(self) -> list:
        """Return the matrix elements flattened in row-major order."""
        elements = []
        for row in self.matrix_elements:
            for value in row:
                elements.append(value)
        return elements

    def norm(self):
        """Return the Frobenius norm of the matrix."""
        flatten = self.get_flatten_elements()
        result = math.sqrt(sum([x**2 for x in flatten]))
        return result

    @property
    def T(self):
        """Return the transpose of the matrix."""
        result = self._create_none_list(self.n, self.m)
        for m_ind in range(self.m):
            for n_ind in range(self.n):
                result[n_ind][m_ind] = self.matrix_elements[m_ind][n_ind]
        return Matrix(result)

    def __abs__(self):
        new_vector_elements = [[abs(x) for x in row] for row in self.matrix_elements]
        return Matrix(new_vector_elements)

    def is_squared(self) -> bool:
        return self.shape[0] == self.shape[1]

    def is_identity(self) -> bool:
        if not self.is_squared():
            return False

        side_size = self.shape[0]
        for n_row in range(side_size):
            for n_col in range(side_size):
                value = self.matrix_elements[n_row][n_col]
                if n_row == n_col and not math.isclose(value, 1, rel_tol=1e-9, abs_tol=1e-9):
                    return False
                elif n_row != n_col and not math.isclose(value, 0, abs_tol=1e-9):
                    return False
        return True

    def has_orthonormal_columns(self) -> bool:
        return (self.T @ self).is_identity()

    def is_orthogonal(self) -> bool:
        return self.has_orthonormal_columns() and self.is_squared()
