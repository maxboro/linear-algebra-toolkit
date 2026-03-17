"""
python -m examples.vector_dot_matrix
"""
from linear_algebra_toolkit import Vector, Matrix

vec1 = Vector([5, 6])
mat1 = Matrix([[1, 2], [3, 4]])

print("vec1 @ mat1", vec1 @ mat1)
