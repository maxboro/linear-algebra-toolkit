"""
python -m examples.matrix_has_orthonormal_columns
"""
from linear_algebra_toolkit import Matrix


mat1 = Matrix([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
])


print("mat1.has_orthonormal_columns", mat1.has_orthonormal_columns())

mat2 = Matrix([
    [1, 0, 0],
    [0, 1, 0.1],
    [0, 0, 1],
])


print("mat2.has_orthonormal_columns", mat2.has_orthonormal_columns())
