import pandas as pd
import pytest

from execution.transactions_costs import CostConfig, TransactionalCostModel


@pytest.fixture
def straddle_row():
    return pd.Series({
        "c_bid": 2.00, "c_ask": 2.20,
        "p_bid": 1.80, "p_ask": 2.00,
    })


def test_option_open_cost_is_positive_and_scales_with_quantity(straddle_row):
    model = TransactionalCostModel()
    cost_1 = model.option_open_cost(straddle_row, quantity=1.0, side=1)
    cost_10 = model.option_open_cost(straddle_row, quantity=10.0, side=1)

    assert cost_1 > 0.0
    assert cost_10 > cost_1


def test_option_close_cost_charges_sec_fee_only_when_closing_long(straddle_row):
    model = TransactionalCostModel()
    long_close = model.option_close_cost(straddle_row, quantity=1.0, side=1)
    short_close = model.option_close_cost(straddle_row, quantity=1.0, side=-1)

    # Closing a long (selling to close) incurs the SEC fee; closing a short doesn't.
    assert long_close > short_close


def test_equity_cost_zero_for_zero_shares():
    model = TransactionalCostModel()
    assert model.equity_cost(shares=0, spot=500.0) == 0.0


def test_equity_cost_sale_incurs_more_fees_than_purchase_of_same_size():
    model = TransactionalCostModel()
    buy_cost = model.equity_cost(shares=100, spot=500.0)
    sell_cost = model.equity_cost(shares=-100, spot=500.0)

    # Sales additionally incur SEC + FINRA TAF fees, purchases don't.
    assert sell_cost > buy_cost


def test_half_spread_falls_back_when_bid_ask_missing():
    model = TransactionalCostModel(CostConfig(fallback_spread=0.10))
    row = pd.Series({"c_bid": float("nan"), "c_ask": float("nan")})
    assert model._calculate_half_spread(row, "c") == pytest.approx(0.05)
