"""
python -m examples.vector_is_orthonormal
"""
from linear_algebra_toolkit import Vector

vec1 = Vector([10, 0, 0])
vec2 = Vector([0, 6, 1])

print("vec1", vec1)
print("vec2", vec2)
print("vec1.is_orthogonal_to(vec2)", vec1.is_orthogonal_to(vec2))
print("vec1.is_orthonormal_to(vec2)", vec1.is_orthonormal_to(vec2))


vec1 = Vector([1, 0, 0])
vec2 = Vector([0, 0, 1])

print("\n\nvec1", vec1)
print("vec2", vec2)
print("vec1.is_orthogonal_to(vec2)", vec1.is_orthogonal_to(vec2))
print("vec1.is_orthonormal_to(vec2)", vec1.is_orthonormal_to(vec2))

