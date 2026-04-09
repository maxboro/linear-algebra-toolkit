"""
python -m examples.matrix_is_identity
"""
from linear_algebra_toolkit import Matrix


mat1 = Matrix([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
])


print("mat1.is_identity", mat1.is_identity())

mat2 = Matrix([
    [1, 0, 0],
    [0, 1, 0.1],
    [0, 0, 1],
])


print("mat2.is_identity", mat2.is_identity())
