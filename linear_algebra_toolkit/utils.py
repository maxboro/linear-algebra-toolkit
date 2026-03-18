"""Utility helpers shared by the vector and matrix implementations."""

ZERO_DIVISION_TO_ZERO = True


def zero_aware_division(dividend, divisor):
    """Divide two numbers while handling zero divisors consistently.

    When ``ZERO_DIVISION_TO_ZERO`` is enabled, dividing by zero returns ``0``
    instead of raising ``ZeroDivisionError``.
    """
    if divisor == 0 and ZERO_DIVISION_TO_ZERO:
        return 0
    else:
        return dividend / divisor


def vector_dot_product(vec1: list, vec2: list):
    """Return the dot product of two equally sized numeric sequences."""
    if len(vec1) != len(vec2):
        raise RuntimeError(f"Vector len should be equal {len(vec1)} != {len(vec2)}")

    result = 0
    for ind in range(len(vec1)):
        result += vec1[ind] * vec2[ind]
    return result
