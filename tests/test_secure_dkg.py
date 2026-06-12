"""
tests/test_secure_dkg.py
========================
Unit tests for src/secure_dkg.py

Run from project root:
    python -m pytest tests/test_secure_dkg.py -v
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.primitives import (
    g, q, G1_IDENTITY,
    point_add, point_mul, point_eq,
    lagrange_coeffs, H1,
)
from src.secure_dkg import (
    run_secure_dkg,
    run_augmented_secure_dkg,
    SecureDKGParty,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def reconstruct_group_key(parties, t):
    """Lagrange-combine t parties' Y_i values to recover g^s."""
    subset = parties[:t]
    S      = [p.index for p in subset]
    lam    = lagrange_coeffs(S)
    result = G1_IDENTITY
    for p in subset:
        result = point_add(result, point_mul(p.Y_i, lam[p.index]))
    return result


def reconstruct_h_key(parties, t, h):
    """Lagrange-combine t parties' h_s_i values to recover h^s."""
    subset = parties[:t]
    S      = [p.index for p in subset]
    lam    = lagrange_coeffs(S)
    result = G1_IDENTITY
    for p in subset:
        result = point_add(result, point_mul(p.h_s_i, lam[p.index]))
    return result


# ===========================================================================
# Standard Secure DKG
# ===========================================================================

class TestSecureDKG:

    def test_all_parties_qualified(self):
        parties = run_secure_dkg(n=4, t=2)
        assert len(parties) == 4

    def test_secret_share_is_private(self):
        """s_i must not be accessible as a public attribute."""
        parties = run_secure_dkg(n=3, t=2)
        for p in parties:
            assert not hasattr(p, 's_i'), \
                f"Party {p.index} exposes s_i publicly — should be _s_i"

    def test_secret_share_is_set_internally(self):
        """_s_i should be set and in range after DKG completes."""
        parties = run_secure_dkg(n=3, t=2)
        for p in parties:
            assert p._s_i is not None
            assert 0 < p._s_i < q

    def test_group_key_agreement(self):
        """All qualified parties must compute the same group public key Y."""
        parties = run_secure_dkg(n=5, t=3)
        Y = parties[0].Y
        for p in parties[1:]:
            assert point_eq(p.Y, Y), f"Party {p.index} disagrees on Y"

    def test_verification_keys_consistent(self):
        """Y_i must equal g^{_s_i} for every party."""
        parties = run_secure_dkg(n=4, t=2)
        for p in parties:
            assert p.Y_i is not None
            assert point_eq(p.Y_i, point_mul(g, p._s_i))

    def test_threshold_reconstruction_t_of_n(self):
        """Any exactly-t subset of Y_i values should reconstruct g^s."""
        parties = run_secure_dkg(n=5, t=3)
        Y = parties[0].Y
        assert point_eq(reconstruct_group_key(parties, t=3), Y)

    def test_threshold_reconstruction_all_parties(self):
        """Using all n parties for reconstruction should also work."""
        parties = run_secure_dkg(n=4, t=2)
        Y   = parties[0].Y
        S   = [p.index for p in parties]
        lam = lagrange_coeffs(S)
        result = G1_IDENTITY
        for p in parties:
            result = point_add(result, point_mul(p.Y_i, lam[p.index]))
        assert point_eq(result, Y)

    def test_different_subsets_same_result(self):
        """Two different t-subsets must reconstruct the same g^s."""
        parties = run_secure_dkg(n=5, t=3)
        Y = parties[0].Y

        for idx_set in [[0,1,2], [1,3,4], [0,2,4]]:
            S   = [parties[i].index for i in idx_set]
            lam = lagrange_coeffs(S)
            rec = G1_IDENTITY
            for i in S:
                p = next(x for x in parties if x.index == i)
                rec = point_add(rec, point_mul(p.Y_i, lam[i]))
            assert point_eq(rec, Y), f"Reconstruction failed for subset {idx_set}"

    def test_t_minus_one_shares_insufficient(self):
        """t-1 shares must not reconstruct the correct g^s."""
        parties = run_secure_dkg(n=5, t=3)
        Y = parties[0].Y
        S   = [parties[i].index for i in [0, 1]]   # only 2, need 3
        lam = lagrange_coeffs(S)
        rec = G1_IDENTITY
        for i in S:
            p = next(x for x in parties if x.index == i)
            rec = point_add(rec, point_mul(p.Y_i, lam[i]))
        assert not point_eq(rec, Y)

    def test_each_run_produces_fresh_keys(self):
        """Two independent DKG runs must produce different group public keys."""
        p1 = run_secure_dkg(n=3, t=2)
        p2 = run_secure_dkg(n=3, t=2)
        assert not point_eq(p1[0].Y, p2[0].Y)

    @pytest.mark.parametrize("n,t", [(3,2), (5,3), (7,4), (10,5)])
    def test_various_thresholds(self, n, t):
        """Protocol should succeed for a range of (n, t) parameters."""
        parties = run_secure_dkg(n=n, t=t)
        assert len(parties) == n
        Y = parties[0].Y
        for p in parties[1:]:
            assert point_eq(p.Y, Y)


# ===========================================================================
# Augmented Secure DKG
# ===========================================================================

class TestAugmentedSecureDKG:

    @pytest.fixture
    def h(self):
        return H1(b"augmented-dkg-test-aux-point")

    def test_all_parties_qualified(self, h):
        parties = run_augmented_secure_dkg(n=4, t=2, h=h)
        assert len(parties) == 4

    def test_secret_share_is_private(self, h):
        """_s_i must not be a public attribute in augmented DKG either."""
        parties = run_augmented_secure_dkg(n=3, t=2, h=h)
        for p in parties:
            assert not hasattr(p, 's_i'), \
                f"Party {p.index} exposes s_i publicly"

    def test_h_group_key_agreement(self, h):
        """All parties must agree on hY = h^s."""
        parties = run_augmented_secure_dkg(n=4, t=2, h=h)
        hY = parties[0].hY
        for p in parties[1:]:
            assert point_eq(p.hY, hY)

    def test_standard_keys_also_set(self, h):
        """Augmented DKG must also produce the standard Y_i and Y."""
        parties = run_augmented_secure_dkg(n=4, t=2, h=h)
        Y = parties[0].Y
        for p in parties:
            assert p.Y_i is not None
            assert p.Y   is not None
            assert point_eq(p.Y, Y)

    def test_h_s_i_consistency(self, h):
        """h^{_s_i} must equal point_mul(h, _s_i) for every party."""
        parties = run_augmented_secure_dkg(n=4, t=2, h=h)
        for p in parties:
            assert point_eq(p.h_s_i, point_mul(h, p._s_i))

    def test_hy_consistency_with_y(self, h):
        """
        Both Y and hY encode the same distributed secret s —
        Lagrange reconstruction must work for both simultaneously.
        """
        parties = run_augmented_secure_dkg(n=5, t=3, h=h)
        assert point_eq(reconstruct_group_key(parties, t=3), parties[0].Y)
        assert point_eq(reconstruct_h_key(parties, t=3, h=h), parties[0].hY)

    def test_threshold_reconstruction_h_key(self, h):
        """Any t shares of h^{_s_i} should reconstruct hY = h^s."""
        parties = run_augmented_secure_dkg(n=5, t=3, h=h)
        assert point_eq(reconstruct_h_key(parties, t=3, h=h), parties[0].hY)

    def test_different_h_different_keys(self):
        """Two runs with different h values must produce different hY values."""
        h1 = H1(b"base-one")
        h2 = H1(b"base-two")
        p1 = run_augmented_secure_dkg(n=3, t=2, h=h1)
        p2 = run_augmented_secure_dkg(n=3, t=2, h=h2)
        assert not point_eq(p1[0].hY, p2[0].hY)

    @pytest.mark.parametrize("n,t", [(3,2), (5,3), (7,4)])
    def test_various_thresholds(self, n, t, h):
        """Augmented DKG should succeed across parameter ranges."""
        parties = run_augmented_secure_dkg(n=n, t=t, h=h)
        assert len(parties) == n
        Y  = parties[0].Y
        hY = parties[0].hY
        for p in parties[1:]:
            assert point_eq(p.Y,  Y)
            assert point_eq(p.hY, hY)