"""
Tests for src.frost_dkg — FROST Distributed Key Generation.

Mirrors the structure of test_secure_dkg.py for consistency.
"""

import pytest
from src.primitives import (
    g, q, G1_IDENTITY,
    point_add, point_mul, point_eq, point_to_bytes,
    lagrange_coeffs,
)
from src.frost_dkg import (
    FROSTDKGParty,
    Round1Broadcast,
    Round1Share,
    run_frost_dkg,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(params=[
    (3, 2),   # minimal threshold
    (5, 3),   # standard case
    (5, 5),   # t = n (all parties required)
    (7, 4),   # larger group
])
def dkg_parties(request):
    """Run FROST DKG for various (n, t) configurations."""
    n, t = request.param
    parties = run_frost_dkg(n, t)
    return n, t, parties


# ---------------------------------------------------------------------------
# Basic properties
# ---------------------------------------------------------------------------

class TestFROSTDKGBasic:
    """Basic correctness checks for FROST DKG."""

    def test_returns_correct_number_of_parties(self, dkg_parties):
        n, t, parties = dkg_parties
        assert len(parties) == n

    def test_all_parties_have_secret_share(self, dkg_parties):
        _, _, parties = dkg_parties
        for p in parties:
            assert p._s_i is not None
            assert 0 < p._s_i < q

    def test_all_parties_have_verification_share(self, dkg_parties):
        _, _, parties = dkg_parties
        for p in parties:
            assert p.Y_i is not None
            # Y_i = g^{s_i}
            expected = point_mul(g, p._s_i)
            assert point_eq(p.Y_i, expected)

    def test_all_parties_agree_on_group_key(self, dkg_parties):
        _, _, parties = dkg_parties
        Y_ref = parties[0].Y
        for p in parties[1:]:
            assert point_eq(p.Y, Y_ref)

    def test_group_key_is_not_identity(self, dkg_parties):
        _, _, parties = dkg_parties
        from src.primitives import _is_identity
        assert not _is_identity(parties[0].Y)


# ---------------------------------------------------------------------------
# Lagrange reconstruction
# ---------------------------------------------------------------------------

class TestLagrangeReconstruction:
    """Verify that the secret and public key can be reconstructed
    from any t-subset of shares via Lagrange interpolation."""

    def test_reconstruct_group_key_from_threshold_subset(self, dkg_parties):
        n, t, parties = dkg_parties
        # Use the first t parties
        subset = list(range(1, t + 1))
        coeffs = lagrange_coeffs(subset)

        Y_recon = G1_IDENTITY
        for idx in subset:
            p = parties[idx - 1]
            Y_recon = point_add(Y_recon, point_mul(p.Y_i, coeffs[idx]))

        assert point_eq(Y_recon, parties[0].Y)

    def test_reconstruct_group_key_from_last_t_parties(self, dkg_parties):
        n, t, parties = dkg_parties
        # Use the last t parties
        subset = list(range(n - t + 1, n + 1))
        coeffs = lagrange_coeffs(subset)

        Y_recon = G1_IDENTITY
        for idx in subset:
            p = parties[idx - 1]
            Y_recon = point_add(Y_recon, point_mul(p.Y_i, coeffs[idx]))

        assert point_eq(Y_recon, parties[0].Y)

    def test_reconstruct_secret_from_threshold_subset(self, dkg_parties):
        n, t, parties = dkg_parties
        subset = list(range(1, t + 1))
        coeffs = lagrange_coeffs(subset)

        # s = Σ λ_i · s_i  (mod q)
        s_recon = sum(coeffs[idx] * parties[idx - 1]._s_i for idx in subset) % q
        Y_from_s = point_mul(g, s_recon)
        assert point_eq(Y_from_s, parties[0].Y)

    def test_different_subsets_give_same_secret(self, dkg_parties):
        n, t, parties = dkg_parties
        if n < t + 1:
            pytest.skip("Need at least t+1 parties for two distinct subsets")

        subset_a = list(range(1, t + 1))
        subset_b = list(range(2, t + 2))

        coeffs_a = lagrange_coeffs(subset_a)
        coeffs_b = lagrange_coeffs(subset_b)

        s_a = sum(coeffs_a[i] * parties[i - 1]._s_i for i in subset_a) % q
        s_b = sum(coeffs_b[i] * parties[i - 1]._s_i for i in subset_b) % q

        assert s_a == s_b


# ---------------------------------------------------------------------------
# Public verification share cross-check
# ---------------------------------------------------------------------------

class TestPublicVerificationShare:
    """Verify that Y_i can be computed from public commitments alone."""

    def test_public_computation_matches(self, dkg_parties):
        n, t, parties = dkg_parties
        # Re-create broadcasts for the static method
        # We need the commitments; they're stored on each party
        broadcasts = [
            Round1Broadcast(
                index=p.index,
                commitments=p.commitments,
                R_i=G1_IDENTITY,  # not needed for this check
                mu_i=0,
            )
            for p in parties
        ]
        for p in parties:
            Y_i_pub = FROSTDKGParty.compute_public_verification_share(
                p.index, broadcasts
            )
            assert point_eq(p.Y_i, Y_i_pub), (
                f"Party {p.index}: public Y_i computation mismatch"
            )


# ---------------------------------------------------------------------------
# Schnorr PoK tests
# ---------------------------------------------------------------------------

class TestSchnorrPoK:
    """Test the Schnorr proof of knowledge in isolation."""

    def test_valid_proof_passes(self):
        """A correctly generated PoK should verify."""
        party = FROSTDKGParty(index=1, n=3, t=2)
        bcast = party.round1_generate()
        assert FROSTDKGParty.verify_proof_of_knowledge(bcast)

    def test_tampered_mu_fails(self):
        """Modifying μ should cause verification to fail."""
        party = FROSTDKGParty(index=1, n=3, t=2)
        bcast = party.round1_generate()
        bad_bcast = Round1Broadcast(
            index=bcast.index,
            commitments=bcast.commitments,
            R_i=bcast.R_i,
            mu_i=(bcast.mu_i + 1) % q,  # tamper
        )
        assert not FROSTDKGParty.verify_proof_of_knowledge(bad_bcast)

    def test_wrong_index_fails(self):
        """Using a different index in verification should fail
        (prevents rogue-key attacks via index manipulation)."""
        party = FROSTDKGParty(index=1, n=3, t=2)
        bcast = party.round1_generate()
        bad_bcast = Round1Broadcast(
            index=2,  # wrong index
            commitments=bcast.commitments,
            R_i=bcast.R_i,
            mu_i=bcast.mu_i,
        )
        assert not FROSTDKGParty.verify_proof_of_knowledge(bad_bcast)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases and error conditions."""

    def test_t_equals_1(self):
        """Degenerate case: t=1 means any single party can reconstruct."""
        parties = run_frost_dkg(n=3, t=1)
        # Each party's secret share IS the group secret
        # (since f_i(x) = a_{i,0} constant, s_j = Σ a_{i,0} for all j)
        # All s_i should be the same
        assert parties[0]._s_i == parties[1]._s_i == parties[2]._s_i

    def test_t_equals_n(self):
        """All parties required: t=n."""
        parties = run_frost_dkg(n=4, t=4)
        subset = [1, 2, 3, 4]
        coeffs = lagrange_coeffs(subset)
        s = sum(coeffs[i] * parties[i - 1]._s_i for i in subset) % q
        Y = point_mul(g, s)
        assert point_eq(Y, parties[0].Y)

    def test_invalid_threshold_raises(self):
        with pytest.raises(AssertionError):
            run_frost_dkg(n=3, t=0)
        with pytest.raises(AssertionError):
            run_frost_dkg(n=3, t=4)