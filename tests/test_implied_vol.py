import numpy as np
import pytest

from bs.pricing import bs_price
from bs.implied_vol import implied_vol


@pytest.mark.parametrize("true_vol,option_type", [
    (0.15, "call"),
    (0.20, "call"),
    (0.45, "call"),
    (0.20, "put"),
])
def test_implied_vol_round_trips_price(true_vol, option_type):
    S, K, T, r = 100.0, 100.0, 0.5, 0.03

    price = bs_price(S, K, T, r, true_vol, option_type)
    recovered_vol = implied_vol(
        np.array([price]), np.array([S]), np.array([K]), np.array([T]), r,
        np.array([option_type]),
    )

    assert float(recovered_vol[0]) == pytest.approx(true_vol, abs=1e-4)

    recovered_price = bs_price(S, K, T, r, float(recovered_vol[0]), option_type)
    assert float(recovered_price) == pytest.approx(price, abs=1e-4)


def test_implied_vol_nan_on_arbitrage_violation():
    # A "call" priced above spot is above the no-arbitrage upper bound (S).
    S, K, T, r = 100.0, 100.0, 0.5, 0.03
    bogus_price = np.array([S + 50.0])

    result = implied_vol(bogus_price, np.array([S]), np.array([K]), np.array([T]), r, np.array(["call"]))
    assert np.isnan(result[0])
