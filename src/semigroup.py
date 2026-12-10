"""Independent rank formula for the nilpotent shift and a single reset."""
def admissible_gap(gap, d):
    """Membership in <d-1,d>. The least possible coefficient of d is unique mod d-1."""
    if d < 2:
        raise ValueError("dimension must be at least two")
    return gap >= 0 and (gap % (d - 1)) * d <= gap


def reset_rank(d, length):
    """For length >= d the word without a reset vanishes identically."""
    if d < 2 or length < d:
        raise ValueError("formula requires length >= dimension >= 2")
    return sum(admissible_gap(length - 1 - i - j, d)
               for i in range(d) for j in range(d))
