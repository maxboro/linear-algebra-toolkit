"""
python -m examples.matrix_dot_vector
"""
from linear_algebra_toolkit import Vector, Matrix

vec1 = Vector([2, 1, 0])
mat1 = Matrix([
    [1, -1, 2],
    [0, -3, 1],
])

print("mat1 @ vec1", mat1 @ vec1)
