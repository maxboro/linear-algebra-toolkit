"""
python -m examples.vector_as_matrix
"""
from linear_algebra_toolkit import Vector, Matrix

vec1 = Vector([1, 2, 3])

print("vec1", vec1)
print("vec1 as_row_matrix", vec1.as_row_matrix())
print("vec1 as_col_matrix", vec1.as_col_matrix())
