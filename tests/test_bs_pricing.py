import numpy as np
import pytest

from bs.pricing import bs_price
from bs.greeks import delta, gamma, vega


def test_put_call_parity():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    call = bs_price(S, K, T, r, sigma, "call")
    put = bs_price(S, K, T, r, sigma, "put")
    # C - P = S - K*exp(-rT)
    assert float(call - put) == pytest.approx(S - K * np.exp(-r * T), abs=1e-6)


def test_price_matches_known_value():
    # Standard textbook case: S=K=100, T=1, r=5%, sigma=20% -> call ~= 10.4506
    price = bs_price(100.0, 100.0, 1.0, 0.05, 0.2, "call")
    assert float(price) == pytest.approx(10.4506, abs=1e-3)


def test_zero_time_to_expiry_is_intrinsic_value():
    call = bs_price(110.0, 100.0, 0.0, 0.05, 0.2, "call")
    put = bs_price(90.0, 100.0, 0.0, 0.05, 0.2, "put")
    assert float(call) == pytest.approx(10.0)
    assert float(put) == pytest.approx(10.0)


def test_call_delta_bounds_and_put_call_relationship():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    call_delta = float(delta(S, K, T, r, sigma, "call"))
    put_delta = float(delta(S, K, T, r, sigma, "put"))

    assert 0.0 <= call_delta <= 1.0
    assert -1.0 <= put_delta <= 0.0
    # call_delta - put_delta == 1 always (put-call parity on delta)
    assert call_delta - put_delta == pytest.approx(1.0, abs=1e-6)


def test_gamma_and_vega_are_nonnegative_and_shared_across_call_put():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    g = float(gamma(S, K, T, r, sigma))
    v = float(vega(S, K, T, r, sigma))
    assert g > 0.0
    assert v > 0.0


def test_gamma_and_vega_zero_at_expiry():
    assert float(gamma(100.0, 100.0, 0.0, 0.05, 0.2)) == 0.0
    assert float(vega(100.0, 100.0, 0.0, 0.05, 0.2)) == 0.0
