"""
python -m examples.matrix_dot_vector
"""
from linear_algebra_toolkit import Vector, Matrix

vec1 = Vector([5, 6])
mat1 = Matrix([[1, 2], [3, 4]])

print(vec1)
print("mat1 @ vec1", mat1 @ vec1)
