"""
Tests for src.dvrf_wcp — DVRFwCP protocol.

Covers: correctness (verify passes), uniqueness (same α → same β),
consistency (different t-subsets → same γ), verification failure on
tampered data, and the full end-to-end pipeline.
"""

import pytest
from src.primitives import (
    g, q, G1_IDENTITY,
    point_add, point_mul, point_eq, point_to_bytes,
    H1, H3,
    lagrange_coeffs,
)
from src.dvrf_wcp import (
    dist_key_gen,
    partial_eval,
    eval_combine,
    partial_proof_gen,
    proof_combine,
    verify,
    run_dvrf_wcp,
    DVRFOutput,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_dvrf():
    """Run DVRFwCP with n=5, t=3 on a fixed message."""
    alpha = b"pytest-dvrf-wcp-alpha"
    output, parties = run_dvrf_wcp(n=5, t=3, alpha=alpha)
    return alpha, output, parties


@pytest.fixture
def minimal_dvrf():
    """Minimal case: n=3, t=2."""
    alpha = b"pytest-dvrf-wcp-minimal"
    output, parties = run_dvrf_wcp(n=3, t=2, alpha=alpha)
    return alpha, output, parties


# ---------------------------------------------------------------------------
# Correctness — Verify passes on honestly generated output
# ---------------------------------------------------------------------------

class TestCorrectness:
    """Paper property: Correctness — a correctly generated VRF value
    always passes Verify."""

    def test_verify_passes(self, small_dvrf):
        alpha, output, parties = small_dvrf
        assert verify(alpha, parties[0].Y, output)

    def test_verify_passes_minimal(self, minimal_dvrf):
        alpha, output, parties = minimal_dvrf
        assert verify(alpha, parties[0].Y, output)

    def test_beta_equals_h3_gamma(self, small_dvrf):
        """β must equal H3(γ)."""
        _, output, _ = small_dvrf
        assert output.beta == H3(point_to_bytes(output.gamma))

    def test_gamma_is_h_to_x(self, small_dvrf):
        """γ = h^x where h = H1(α) and x is the group secret."""
        alpha, output, parties = small_dvrf
        h = H1(alpha)
        # Reconstruct x from any t shares
        subset = [1, 2, 3]
        coeffs = lagrange_coeffs(subset)
        x = sum(coeffs[i] * parties[i - 1]._s_i for i in subset) % q
        gamma_expected = point_mul(h, x)
        assert point_eq(output.gamma, gamma_expected)


# ---------------------------------------------------------------------------
# Verification failure on tampered data
# ---------------------------------------------------------------------------

class TestVerifyRejectsTampering:
    """Verify must reject tampered outputs."""

    def test_wrong_alpha(self, small_dvrf):
        alpha, output, parties = small_dvrf
        assert not verify(b"wrong message", parties[0].Y, output)

    def test_wrong_c(self, small_dvrf):
        alpha, output, parties = small_dvrf
        tampered = DVRFOutput(
            beta=output.beta,
            gamma=output.gamma,
            c=(output.c + 1) % q,
            s=output.s,
        )
        assert not verify(alpha, parties[0].Y, tampered)

    def test_wrong_s(self, small_dvrf):
        alpha, output, parties = small_dvrf
        tampered = DVRFOutput(
            beta=output.beta,
            gamma=output.gamma,
            c=output.c,
            s=(output.s + 1) % q,
        )
        assert not verify(alpha, parties[0].Y, tampered)

    def test_wrong_gamma(self, small_dvrf):
        alpha, output, parties = small_dvrf
        bad_gamma = point_mul(g, 42)  # arbitrary wrong point
        tampered = DVRFOutput(
            beta=output.beta,
            gamma=bad_gamma,
            c=output.c,
            s=output.s,
        )
        assert not verify(alpha, parties[0].Y, tampered)

    def test_wrong_beta(self, small_dvrf):
        alpha, output, parties = small_dvrf
        tampered = DVRFOutput(
            beta=b"\x00" * 32,  # wrong beta
            gamma=output.gamma,
            c=output.c,
            s=output.s,
        )
        assert not verify(alpha, parties[0].Y, tampered)

    def test_wrong_public_key(self, small_dvrf):
        alpha, output, parties = small_dvrf
        wrong_y = point_mul(g, 12345)
        assert not verify(alpha, wrong_y, output)


# ---------------------------------------------------------------------------
# Consistency — same α, same key → same γ and β
# ---------------------------------------------------------------------------

class TestConsistency:
    """Paper property: Consistency — for a given α, any collection of
    correctly formed shares produces the same γ."""

    def test_partial_eval_consistency(self):
        """Different t-subsets of partial evaluations should yield the same γ."""
        n, t = 5, 3
        alpha = b"consistency-test"
        parties = dist_key_gen(n, t)

        # All parties compute partial evaluations
        all_evals = [partial_eval(alpha, p) for p in parties]

        # Combine using parties {1,2,3}
        gamma_a, _ = eval_combine(alpha, all_evals[:3], parties, t)

        # Combine using parties {3,4,5}
        gamma_b, _ = eval_combine(alpha, all_evals[2:], parties, t)

        assert point_eq(gamma_a, gamma_b), (
            "Different t-subsets produced different γ values"
        )


# ---------------------------------------------------------------------------
# Uniqueness — same α deterministically produces same β
# ---------------------------------------------------------------------------

class TestUniqueness:
    """Paper property: Uniqueness — for a given α, the output β is
    deterministic (given the same group secret key)."""

    def test_same_gamma_same_beta(self, small_dvrf):
        """If γ is the same, β = H3(γ) must be the same."""
        _, output, _ = small_dvrf
        beta_again = H3(point_to_bytes(output.gamma))
        assert output.beta == beta_again


# ---------------------------------------------------------------------------
# PartialEval in isolation
# ---------------------------------------------------------------------------

class TestPartialEval:
    """Test PartialEval independently."""

    def test_partial_eval_produces_valid_dleq(self):
        """Each partial evaluation should include a valid DLEQ proof."""
        from src.primitives import verify_dleq

        parties = dist_key_gen(3, 2)
        alpha = b"partial-eval-test"
        h = H1(alpha)

        for p in parties:
            pe = partial_eval(alpha, p)
            # γ_i = h^{x_i}
            assert point_eq(pe.gamma_i, point_mul(h, p._s_i))
            # π_i verifies
            assert verify_dleq(g, h, p.Y_i, pe.gamma_i, pe.pi_i)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_n_equals_t(self):
        """All parties required."""
        alpha = b"edge-n-eq-t"
        output, parties = run_dvrf_wcp(n=3, t=3, alpha=alpha)
        assert verify(alpha, parties[0].Y, output)

    def test_different_messages_different_beta(self):
        """Different α should (almost certainly) produce different β."""
        n, t = 3, 2
        out_a, _ = run_dvrf_wcp(n, t, alpha=b"message-A")
        out_b, _ = run_dvrf_wcp(n, t, alpha=b"message-B")
        # With overwhelming probability, different α → different β
        # (they use different DKG instances too, so definitely different)
        assert out_a.beta != out_b.beta

