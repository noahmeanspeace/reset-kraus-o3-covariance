"""Rational enclosure of an algebraic symmetric matrix and a Sylvester test."""
from fractions import Fraction


def enclose(coeff, lo, hi):
    left = right = Fraction(0)
    for c in reversed(coeff):
        corners = (left*lo, left*hi, right*lo, right*hi)
        c = Fraction(c)
        left, right = min(corners)+c, max(corners)+c
    return left, right


def proves_positive(matrix, lo, hi):
    """Symmetry is checked separately. Bound the midpoint error in operator norm."""
    middle = []
    error = Fraction(0)
    for row in matrix:
        mid = []
        row_error = Fraction(0)
        for poly in row:
            a, b = enclose(poly, lo, hi)
            mid.append((a+b)/2)
            row_error += (b-a)/2
        error = max(error, row_error)
        middle.append(mid)
    d = len(middle)
    for i in range(d):
        middle[i][i] -= error
    # Schur complement pivots test positive definiteness over Q.
    for k in range(d):
        pivot = middle[k][k]
        if pivot <= 0:
            return False
        for i in range(k+1, d):
            for j in range(k+1, d):
                middle[i][j] -= middle[i][k] * middle[k][j] / pivot
    return True
