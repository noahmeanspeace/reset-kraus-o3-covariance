from fractions import Fraction as Q
import pytest
from src.hte_enclosure import enclose_raw_covariance, dyadic_sign


def test_zero_temperature_parameter_and_no_denominator():
    raw = dict(Z=["1"], N_A=["0"], N_B=["0"], N_AB=["1/3"])
    assert enclose_raw_covariance(raw, 12, 0) == (Q(1,3), Q(1,3))
    assert enclose_raw_covariance(raw, 12, 1) is None
    assert dyadic_sign(raw, 12)["sign"] == 1
    with pytest.raises(ValueError):
        enclose_raw_covariance({**raw, "N_B":[]}, 12, 1)
