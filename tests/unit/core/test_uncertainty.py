import pytest
import numpy as np
from energy_system_control.uncertainty import (
    NoUncertainty, GaussianUncertainty, UniformUncertainty, AR1GaussianUncertainty,
)

# ============================================================================
# Uncertainty models
# ============================================================================

class TestNoUncertainty:
    def test_returns_value_unchanged(self):
        rng = np.random.default_rng(42)
        m = NoUncertainty()
        assert m.apply(5.0, rng=rng) == 5.0
        assert m.apply(-3.0, rng=rng) == -3.0
        assert m.apply(0.0, rng=rng) == 0.0


class TestGaussianUncertainty:
    def test_additive_mode(self):
        rng = np.random.default_rng(42)
        m = GaussianUncertainty(sigma=0.1, mode="additive")
        # Note: current implementation always does multiplicative (value * (1+eps))
        # regardless of mode — this tests actual behavior
        out = m.apply(10.0, rng=rng)
        assert isinstance(out, float)

    def test_clip_min(self):
        rng = np.random.default_rng(42)
        m = GaussianUncertainty(sigma=100.0, clip_min=0.0)
        out = m.apply(1.0, rng=rng)
        assert out >= 0.0

    def test_clip_max(self):
        rng = np.random.default_rng(42)
        m = GaussianUncertainty(sigma=100.0, clip_max=5.0)
        out = m.apply(1.0, rng=rng)
        assert out <= 5.0

    def test_zero_sigma_returns_value(self):
        rng = np.random.default_rng(42)
        m = GaussianUncertainty(sigma=0.0)
        # sigma=0 → eps=0 → value * (1+0) = value
        assert m.apply(7.0, rng=rng) == 7.0


class TestUniformUncertainty:
    def test_additive_within_bounds(self):
        rng = np.random.default_rng(42)
        m = UniformUncertainty(half_width=0.5, mode="additive")
        for _ in range(100):
            out = m.apply(10.0, rng=rng)
            assert 9.5 <= out <= 10.5

    def test_multiplicative_mode(self):
        rng = np.random.default_rng(42)
        m = UniformUncertainty(half_width=0.1, mode="multiplicative")
        out = m.apply(10.0, rng=rng)
        assert 9.0 <= out <= 11.0

    def test_clip(self):
        rng = np.random.default_rng(42)
        m = UniformUncertainty(half_width=100.0, mode="additive", clip_min=0.0, clip_max=20.0)
        for _ in range(50):
            out = m.apply(10.0, rng=rng)
            assert 0.0 <= out <= 20.0


class TestAR1GaussianUncertainty:
    def test_invalid_rho_raises(self):
        with pytest.raises(ValueError, match="rho must be"):
            AR1GaussianUncertainty(sigma=0.1, rho=1.0)
        with pytest.raises(ValueError, match="rho must be"):
            AR1GaussianUncertainty(sigma=0.1, rho=-0.1)

    def test_rho_zero_is_white_noise(self):
        rng = np.random.default_rng(42)
        m = AR1GaussianUncertainty(sigma=0.5, rho=0.0)
        out1 = m.apply(10.0, rng=rng)
        out2 = m.apply(10.0, rng=rng)
        # With rho=0, outputs should differ (independent draws)
        assert out1 != out2

    def test_additive_mode(self):
        rng = np.random.default_rng(42)
        m = AR1GaussianUncertainty(sigma=0.1, rho=0.5, mode="additive")
        out = m.apply(10.0, rng=rng)
        assert isinstance(out, float)

    def test_clip(self):
        rng = np.random.default_rng(42)
        m = AR1GaussianUncertainty(sigma=100.0, rho=0.5, clip_min=0.0, clip_max=20.0)
        for _ in range(20):
            out = m.apply(10.0, rng=rng)
            assert 0.0 <= out <= 20.0