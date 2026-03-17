"""
python -m examples.matrix_plus_vector
"""
from linear_algebra_toolkit import Vector, Matrix

vec1 = Vector([1, 2, 3])
mat1 = Matrix([[1, 2, 3]])
mat2 = Matrix([[1], [2], [3]])

print("mat1 + vec1", mat1 + vec1)
print("mat2 + vec1", mat2 + vec1)

print("mat1 - vec1", mat1 - vec1)
print("mat2 - vec1", mat2 - vec1)
