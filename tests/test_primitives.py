"""
tests/test_primitives.py
========================
Unit tests for src/primitives.py

Run from the project root:
    python -m pytest tests/test_primitives.py -v
"""

import os
import random
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.primitives import (
    g, q, G1_IDENTITY,
    _is_identity,
    point_add, point_mul, point_neg, point_eq, normalize,
    point_to_bytes,
    H1, H2, H3,
    prove_dleq, verify_dleq,
    poly_eval, poly_commit, verify_share,
    lagrange_coeff, lagrange_coeffs,
)


# ===========================================================================
# Helpers
# ===========================================================================

def rand_scalar() -> int:
    """Draw a uniform random scalar in Z_q for use as test secrets and coefficients."""
    return int.from_bytes(os.urandom(32), "big") % q


def rand_point():
    """Return a random non-identity G1 point s·G, used wherever tests need arbitrary curve points."""
    return point_mul(g, rand_scalar())


# ===========================================================================
# Group arithmetic
# Tests the elliptic-curve "calculator" that everything else builds on.
# DVRF keygen, signing, and verification all express public keys and partial
# evaluations as G1 points (e.g. g^s, g^share). If addition, scalar mul, or
# equality checks are wrong here, every higher-level proof and VSS check fails.
# ===========================================================================

class TestGroupArithmetic:
    """
    Verify that BLS12-381 G1 operations satisfy the algebraic laws of a group.

    These are not DVRF-specific rules — they are the mathematical foundation.
    We check that our wrappers over py_ecc behave correctly: the generator is
    valid, 0·P and q·P give identity, addition is commutative/associative, negation
    cancels, and point_eq reliably distinguishes equal vs distinct points.
    """

    def test_generator_not_identity(self):
        """The standard generator g must not be the point at infinity."""
        assert not _is_identity(g)

    def test_scalar_mul_zero_is_identity(self):
        """Multiplying any point by scalar 0 must yield the identity element."""
        assert _is_identity(point_mul(g, 0))

    def test_scalar_mul_order_is_identity(self):
        """Multiplying g by the group order q must return to the identity (Lagrange's theorem)."""
        assert _is_identity(point_mul(g, q))

    def test_scalar_mul_linearity(self):
        """Scalar multiplication must distribute: (a+b)·G equals a·G + b·G."""
        a, b = rand_scalar(), rand_scalar()
        lhs = point_mul(g, (a + b) % q)
        rhs = point_add(point_mul(g, a), point_mul(g, b))
        assert point_eq(lhs, rhs)

    def test_add_commutativity(self):
        """Point addition must be commutative: P + Q equals Q + P."""
        P, Q = rand_point(), rand_point()
        assert point_eq(point_add(P, Q), point_add(Q, P))

    def test_add_associativity(self):
        """Point addition must be associative: (P + Q) + R equals P + (Q + R)."""
        P, Q, R = rand_point(), rand_point(), rand_point()
        lhs = point_add(point_add(P, Q), R)
        rhs = point_add(P, point_add(Q, R))
        assert point_eq(lhs, rhs)

    def test_negation_yields_identity(self):
        """Adding a point to its negation must produce the identity."""
        P = rand_point()
        assert _is_identity(point_add(P, point_neg(P)))

    def test_add_identity_left(self):
        """Identity + P must leave P unchanged (left identity)."""
        P = rand_point()
        assert point_eq(point_add(G1_IDENTITY, P), P)

    def test_add_identity_right(self):
        """P + identity must leave P unchanged (right identity)."""
        P = rand_point()
        assert point_eq(point_add(P, G1_IDENTITY), P)

    def test_double(self):
        """Doubling via scalar 2 must match adding g to itself: 2·G equals G + G."""
        assert point_eq(point_mul(g, 2), point_add(g, g))

    def test_point_eq_reflexive(self):
        """Every point must compare equal to itself."""
        P = rand_point()
        assert point_eq(P, P)

    def test_point_eq_distinct(self):
        """Two independent random scalars almost always produce distinct points on the curve."""
        P, Q = rand_point(), rand_point()
        # Probability of collision is 1/q ≈ 2^-255 — safe to assert False
        assert not point_eq(P, Q)

    def test_identity_eq_identity(self):
        """The identity element must compare equal to itself."""
        assert point_eq(G1_IDENTITY, G1_IDENTITY)

    def test_identity_neq_generator(self):
        """The identity must not compare equal to the generator g."""
        assert not point_eq(G1_IDENTITY, g)


# ===========================================================================
# Serialisation
# Tests how curve points are converted to a fixed wire format and back to
# readable (x, y) coordinates. H2 hashes point encodings inside DLEQ proofs,
# and parties must agree on byte representation when comparing transcripts.
# ===========================================================================

class TestSerialisation:
    """
    Check point_to_bytes and normalize produce consistent, protocol-ready output.

    DVRF transcripts hash serialized points (96-byte uncompressed G1). The identity
    must map to all-zero bytes so verifiers can spot it; distinct points must
    serialize differently; and normalize must expose affine (x, y) for debugging
    or cross-party comparison without changing the underlying point.
    """

    def test_point_to_bytes_length(self):
        """Uncompressed G1 encodings must always be exactly 96 bytes."""
        assert len(point_to_bytes(g)) == 96

    def test_identity_serialises_to_zeros(self):
        """The point at infinity must serialise as 96 zero bytes."""
        assert point_to_bytes(G1_IDENTITY) == b"\x00" * 96

    def test_distinct_points_distinct_bytes(self):
        """Different curve points must produce different byte encodings."""
        P = point_mul(g, 42)
        Q = point_mul(g, 43)
        assert point_to_bytes(P) != point_to_bytes(Q)

    def test_same_point_same_bytes(self):
        """Serialising the same point twice must yield identical bytes."""
        P = point_mul(g, 999)
        assert point_to_bytes(P) == point_to_bytes(P)

    def test_normalize_identity_is_none(self):
        """Normalising the identity has no affine coordinates and must return None."""
        assert normalize(G1_IDENTITY) is None

    def test_normalize_returns_affine_tuple(self):
        """A non-identity point must normalise to an (x, y) affine coordinate pair."""
        result = normalize(g)
        assert isinstance(result, tuple) and len(result) == 2


# ===========================================================================
# Hash functions
# Tests the three domain-separated hashes that drive the VRF: H1 picks random
# curve bases, H2 derives Fiat–Shamir challenges, H3 produces the VRF output β.
# ===========================================================================

class TestHashFunctions:
    """
    Validate H1, H2, and H3 — the random-oracle layer of the DVRF construction.

    H1(msg) → G1: maps an input (e.g. epoch tag) to a hash-to-curve point h.
    H2(*args) → Z_q: hashes protocol transcripts into challenge scalars (DLEQ).
    H3(*args) → bytes: produces the pseudorandom VRF output from evaluation data.
    All three must be deterministic, domain-separated, and collision-resistant.
    """

    # --- H1 ---
    def test_H1_returns_g1_point(self):
        """H1 must map a message to a non-identity point on G1."""
        P = H1(b"hello")
        assert not _is_identity(P)

    def test_H1_deterministic(self):
        """The same byte string must always hash to the same G1 point."""
        assert point_eq(H1(b"hello"), H1(b"hello"))

    def test_H1_different_inputs_different_outputs(self):
        """Different messages must (with overwhelming probability) hash to different points."""
        assert not point_eq(H1(b"hello"), H1(b"world"))

    def test_H1_requires_bytes(self):
        """H1 must reject non-bytes input with a TypeError."""
        with pytest.raises(TypeError):
            H1("not bytes")

    # --- H2 ---
    def test_H2_in_range(self):
        """H2 output must be a scalar strictly less than the group order q."""
        c = H2(b"test")
        assert 0 <= c < q

    def test_H2_deterministic(self):
        """H2 with the same argument sequence must always return the same scalar."""
        assert H2(b"a", b"b", b"c") == H2(b"a", b"b", b"c")

    def test_H2_different_inputs(self):
        """Different H2 inputs must produce different scalars (collision resistance)."""
        assert H2(b"x") != H2(b"y")

    def test_H2_order_matters(self):
        """H2 must be sensitive to argument order: H2(a, b) must differ from H2(b, a)."""
        assert H2(b"alpha", b"beta") != H2(b"beta", b"alpha")

    def test_H2_accepts_ints(self):
        """H2 must accept integer arguments mixed with bytes and still return a scalar in [0, q)."""
        c = H2(b"prefix", 12345)
        assert 0 <= c < q

    # --- H3 ---
    def test_H3_length(self):
        """H3 must always return a 32-byte digest (SHA-256 output size)."""
        assert len(H3(b"test")) == 32

    def test_H3_deterministic(self):
        """The same input must always yield the same 32-byte H3 output."""
        assert H3(b"a") == H3(b"a")

    def test_H3_different_inputs(self):
        """Different messages must produce different H3 digests."""
        assert H3(b"x") != H3(b"y")


# ===========================================================================
# DLEQ proof
# Tests Chaum–Pedersen proofs that two public keys share the same discrete log.
# In the DVRF, dealers must prove Y = g^s and γ = h^s use the same secret s
# without revealing s — this is what makes partial evaluations consistent.
# ===========================================================================

class TestDLEQ:
    """
    Exercise prove_dleq / verify_dleq — the NIZK that ties together two bases.

    Witness: secret s, bases g and h, public Y = g^s and γ = h^s.
    Honest proofs must verify; tampering with (c, z), Y, γ, or h must fail.
    Randomized proofs should differ each time (Fiat–Shamir uses fresh randomness).
    """

    def _make_witness(self):
        """Build a valid DLEQ witness: secret s, base h, public Y = g^s and gamma = h^s."""
        s       = rand_scalar()
        h       = H1(b"dleq-test-base")
        Y       = point_mul(g, s)
        gamma   = point_mul(h, s)
        return s, h, Y, gamma

    def test_valid_proof_verifies(self):
        """A honestly generated proof for a valid witness must pass verification."""
        s, h, Y, gamma = self._make_witness()
        proof = prove_dleq(g, h, Y, gamma, s)
        assert verify_dleq(g, h, Y, gamma, proof)

    def test_proof_is_non_deterministic(self):
        """Proving twice with fresh randomness must almost always yield different (c, z) pairs."""
        s, h, Y, gamma = self._make_witness()
        p1 = prove_dleq(g, h, Y, gamma, s)
        p2 = prove_dleq(g, h, Y, gamma, s)
        # Same c would be extraordinary; z will differ because r is random
        assert p1 != p2

    def test_wrong_z_rejected(self):
        """Tampering with the response z by +1 must cause verification to fail."""
        s, h, Y, gamma = self._make_witness()
        c, z = prove_dleq(g, h, Y, gamma, s)
        assert not verify_dleq(g, h, Y, gamma, (c, (z + 1) % q))

    def test_wrong_c_rejected(self):
        """Tampering with the challenge c must cause verification to fail."""
        s, h, Y, gamma = self._make_witness()
        c, z = prove_dleq(g, h, Y, gamma, s)
        assert not verify_dleq(g, h, Y, gamma, ((c + 1) % q, z))

    def test_wrong_Y_rejected(self):
        """A proof bound to Y = g^s must not verify if Y is replaced by g^s' for s' != s."""
        s, h, Y, gamma = self._make_witness()
        proof = prove_dleq(g, h, Y, gamma, s)
        Y_bad = point_mul(g, rand_scalar())
        assert not verify_dleq(g, h, Y_bad, gamma, proof)

    def test_wrong_gamma_rejected(self):
        """A proof bound to gamma = h^s must not verify if gamma is replaced by h^s'."""
        s, h, Y, gamma = self._make_witness()
        proof = prove_dleq(g, h, Y, gamma, s)
        gamma_bad = point_mul(h, rand_scalar())
        assert not verify_dleq(g, h, Y, gamma_bad, proof)

    def test_wrong_base_h_rejected(self):
        """A proof for base h must not verify when h is swapped for a different hash-to-G1 point."""
        s, h, Y, gamma = self._make_witness()
        proof = prove_dleq(g, h, Y, gamma, s)
        h_bad = H1(b"different-base")
        assert not verify_dleq(g, h_bad, Y, gamma, proof)

    def test_multiple_independent_proofs(self):
        """Five independent random witnesses must each produce a proof that verifies."""
        h = H1(b"multi-test")
        for _ in range(5):
            s = rand_scalar()
            Y     = point_mul(g, s)
            gamma = point_mul(h, s)
            proof = prove_dleq(g, h, Y, gamma, s)
            assert verify_dleq(g, h, Y, gamma, proof)


# ===========================================================================
# Polynomial utilities
# Tests Shamir secret sharing: a dealer splits a secret into polynomial shares
# and publishes Feldman commitments so each party can verify its share without
# learning the secret. This is the threshold backbone of distributed VRF keygen.
# ===========================================================================

class TestPolynomials:
    """
    Cover poly_eval, poly_commit, and verify_share — the VSS layer.

    A dealer picks f(x) = secret + a_1 x + ... with f(0) = secret, sends each
    party i the scalar share f(i), and broadcasts commitments g^{a_j}. Parties
    check g^{f(i)} against the commitments without seeing other parties' shares.
    """

    def test_poly_eval_constant(self):
        """A degree-0 polynomial f(x) = c must return c for every evaluation point x."""
        assert poly_eval([7], 0) == 7
        assert poly_eval([7], 5) == 7

    def test_poly_eval_linear(self):
        """For f(x) = 3 + 2x, evaluation at x = 4 must give 11."""
        assert poly_eval([3, 2], 4) == 11

    def test_poly_eval_quadratic(self):
        """For f(x) = 1 + 2x + 3x², evaluation at x = 2 must give 17."""
        assert poly_eval([1, 2, 3], 2) == 17

    def test_poly_eval_mod_q(self):
        """Polynomial evaluation must reduce all arithmetic modulo q."""
        val = poly_eval([q - 1, q - 1], 2)
        assert 0 <= val < q

    def test_poly_commit_length(self):
        """One G1 commitment must be produced per polynomial coefficient."""
        coeffs = [rand_scalar() for _ in range(3)]
        comms  = poly_commit(coeffs)
        assert len(comms) == 3

    def test_poly_commit_correctness(self):
        """Each commitment comms[j] must equal g raised to coeffs[j]."""
        coeffs = [rand_scalar() for _ in range(10)]
        comms = poly_commit(coeffs)
        for j, c in enumerate(coeffs):
            assert point_eq(comms[j], point_mul(g, c))

    def test_verify_share_valid(self):
        """Shares produced by poly_eval at party indices 1, 2, 3 must verify against the commitments."""
        coeffs = [rand_scalar(), rand_scalar()]
        comms  = poly_commit(coeffs)
        for i in range(20): # Test with 20 random indices
            i = rand_scalar() % 500 + 1 # Random index between 1 and 500
            # print(f"Testing index {i}")
            share = poly_eval(coeffs, i)
            assert verify_share(i, share, comms)

    def test_verify_share_invalid(self):
        """A share that is off by one modulo q must fail verify_share."""
        coeffs = [rand_scalar(), rand_scalar()]
        comms  = poly_commit(coeffs)
        for _ in range(20):
            i = rand_scalar() % 500 + 1
            bad_share = (poly_eval(coeffs, i) + 1) % q
            assert not verify_share(i, bad_share, comms)


# ===========================================================================
# Lagrange interpolation
# Tests recovery of the secret f(0) from a threshold-sized subset of shares.
# When t-of-n parties combine partial VRF evaluations, they use these λ weights
# to reconstruct the constant term without needing every party online.
# ===========================================================================

class TestLagrange:
    """
    Verify lagrange_coeff / lagrange_coeffs reconstruct Shamir secrets correctly.

    Given shares f(i) from a polynomial of degree t-1, any t distinct parties
    can compute f(0) via sum_i λ_{i,S}(0) · f(i). We test threshold-2 and
    threshold-3 cases, the degenerate 1-of-1 case, and that reconstruction
    works both in scalars and in the exponent (g^{f(0)}).
    """

    def test_single_party_threshold_one(self):
        """With only party 1, the Lagrange weight at x = 0 must be 1 so the lone share equals the secret."""
        c = rand_scalar()
        lam = lagrange_coeff(1, [1])
        assert (lam * c) % q == c

    def test_reconstruct_constant_term(self):
        """Any two shares of a linear polynomial (degree 1) must reconstruct f(0), the constant term."""
        secret = rand_scalar()
        a      = rand_scalar()
        coeffs = [secret, a]
        shares = {i: poly_eval(coeffs, i) for i in range(1, 6)}

        for S in [[1, 2], [2, 4], [1, 5], [3, 4], [1, 2, 3, 4, 5]]:
            lam = lagrange_coeffs(S)
            # print(f"Lagrange coefficients: {lam}")
            rec = sum(lam[i] * shares[i] for i in S) % q
            # print(f"Reconstructed secret: {rec} and secret: {secret}")
            assert rec == secret, f"Failed for S={S}"

    def test_reconstruct_degree_two(self):
        """Any three shares of a quadratic polynomial (threshold t = 3) must reconstruct the secret."""
        secret = rand_scalar()
        coeffs = [secret, rand_scalar(), rand_scalar()]
        shares = {i: poly_eval(coeffs, i) for i in range(1, 6)}

        for S in [[1, 2, 3], [2, 3, 5], [1, 4, 5]]:
            lam = lagrange_coeffs(S)
            rec = sum(lam[i] * shares[i] for i in S) % q
            assert rec == secret, f"Failed for S={S}"

    def test_reconstruct_degree_ten(self):
        """Any eleven shares of a degree-10 polynomial (threshold t = 11) must reconstruct the secret."""
        secret = rand_scalar()
        coeffs = [secret] + [rand_scalar() for _ in range(10)]
        shares = {i: poly_eval(coeffs, i) for i in range(1, 501)}

        for _ in range(5):
            S = sorted(random.sample(range(1, 501), 11))
            lam = lagrange_coeffs(S)
            rec = sum(lam[i] * shares[i] for i in S) % q
            assert rec == secret, f"Failed for S={S}"

    def test_coefficients_sum_to_one_in_exponent(self):
        """Lagrange reconstruction must agree in scalars and in G1: product of g^{share_i}^{λ_i} equals g^{secret}."""
        secret = rand_scalar()
        a      = rand_scalar()
        coeffs = [secret, a]
        shares = {i: poly_eval(coeffs, i) for i in [1, 2, 3]}
        S      = [1, 3]
        lam    = lagrange_coeffs(S)

        # Scalar check
        rec_scalar = sum(lam[i] * shares[i] for i in S) % q
        assert rec_scalar == secret

        # Group-level check: product of (g^share_i)^lambda_i == g^secret
        rec_point = G1_IDENTITY
        for i in S:
            rec_point = point_add(rec_point, point_mul(point_mul(g, shares[i]), lam[i]))
        assert point_eq(rec_point, point_mul(g, secret))

    def test_lagrange_coeff_not_zero(self):
        """Every Lagrange coefficient λ_{i,S} used in reconstruction must be non-zero mod q."""
        for S in [[1, 2], [1, 2, 3], [2, 4, 5]]:
            for i in S:
                assert lagrange_coeff(i, S) != 0
