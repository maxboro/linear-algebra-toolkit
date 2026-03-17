"""
python -m examples.matrix_plus_matrix
"""
from linear_algebra_toolkit import Matrix


mat1 = Matrix([
    [1, 2, 3],
    [1, 2, 3]
])
mat2 = Matrix([
    [1, 0, 3],
    [1, 0, 3]
])

print("vec1 + mat1", mat1 + mat2)
print("vec1 + mat2", mat1 + mat2)

print("vec1 - mat1", mat1 - mat2)
print("vec1 - mat2", mat1 - mat2)

