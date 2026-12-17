import pytest


def test_wyckoff_component_arithmetic():
    from scgen.expressions import evaluate_component

    values = {"x1": 0.125, "x11": 0.875}
    assert evaluate_component("1/2-2*x1+x11", values) == 1.125
    assert evaluate_component(" -x1+3/4 ", values) == 0.625
    with pytest.raises(ValueError):
        evaluate_component("abs(-1)", values)
