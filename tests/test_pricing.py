import pytest

from llmtrace.pricing import cost_of


def test_known_model_priced():
    # 1M input + 1M output on 'medium' = 3.00 + 15.00
    assert cost_of("medium", 1_000_000, 1_000_000) == 18.0


def test_unknown_model_is_free_not_error():
    assert cost_of("mystery-model", 1000, 1000) == 0.0


def test_cost_scales_linearly():
    a = cost_of("small", 100_000, 0)
    b = cost_of("small", 200_000, 0)
    assert abs(b - 2 * a) < 1e-9


def test_output_costs_more_than_input():
    assert cost_of("large", 0, 1000) > cost_of("large", 1000, 0)


def test_negative_tokens_rejected():
    with pytest.raises(ValueError):
        cost_of("small", -1, 0)
