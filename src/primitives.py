"""
primitives.py
=============
BLS12-381 G1 arithmetic, hashes, DLEQ proofs, Shamir polynomials, and Lagrange helpers for DVRF schemes.
Run a quick smoke test: python src/primitives.py   |   Full tests: python -m pytest tests/test_primitives.py -v

All group arithmetic lives in G1 (optimized projective coordinates).
Points are kept in projective form internally and only normalised when
they need to be serialised / compared across parties.

Public API
----------
  G1, g          - generator (projective)
  q              - group / scalar-field order
  G1_IDENTITY    - point at infinity

  point_add(P, Q)          -> G1 point
  point_mul(P, k)          -> G1 point
  point_neg(P)             -> G1 point
  point_eq(P, Q)           -> bool
  normalize(P)             -> (x, y) affine tuple  [or None for identity]
  point_to_bytes(P)        -> 96-byte uncompressed encoding

  H1(msg: bytes) -> G1     - hash-to-G1  (RFC 9380 / SSWU)
  H2(*args)      -> int    - hash-to-Zq  (SHA-256 mod q)
  H3(*args)      -> bytes  - hash-to-bitstring (SHA-256)

  prove_dleq(g, h, Y, gamma, s) -> (c, z)   - Chaum-Pedersen NIZK
  verify_dleq(g, h, Y, gamma, proof)        -> bool

  lagrange_coeff(i, S, q)  -> int   - lambda_i,S(0)  mod q
  lagrange_coeffs(S, q)    -> dict  - {i: lambda_i,S} for all i in S
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional, Sequence, Tuple

from py_ecc.bls.hash_to_curve import hash_to_G1 as _h2g1
from py_ecc.optimized_bls12_381 import (
    G1 as _G1_GEN,
    add as _add,
    multiply as _multiply,
    neg as _neg,
    normalize as _normalize,
    curve_order as _q,
    FQ as _FQ,
)

# ---------------------------------------------------------------------------
# Constants — g, q, and identity come from py_ecc's BLS12-381 implementation.
# ---------------------------------------------------------------------------

g: tuple = _G1_GEN
q: int   = _q

from py_ecc.optimized_bls12_381 import FQ as _FQ
G1_IDENTITY = (_FQ(1), _FQ(1), _FQ(0))

_DST_H1 = b"DVRF-BLS12381-SHA256-SSWU-RO-H1"
_DST_H2 = b"DVRF-BLS12381-H2-"
_DST_H3 = b"DVRF-BLS12381-H3-"

# ---------------------------------------------------------------------------
# Identity check
# ---------------------------------------------------------------------------

def _is_identity(P) -> bool:
    """Return True if P is the point at infinity (projective z-coordinate is zero)."""
    if P is None:
        return True
    try:
        return P[2] == _FQ(0)
    except Exception:
        return False

# ---------------------------------------------------------------------------
# Group arithmetic — thin wrappers over py_ecc BLS12-381 G1 operations.
# ---------------------------------------------------------------------------

def point_add(P, Q):
    """Add two G1 points in projective coordinates."""
    return _add(P, Q)

def point_mul(P, k: int):
    """Scalar-multiply P by k mod q; k = 0 yields the identity."""
    k = int(k) % q
    if k == 0:
        return G1_IDENTITY
    return _multiply(P, k)

def point_neg(P):
    """Return the additive inverse of P; identity maps to identity."""
    if _is_identity(P):
        return G1_IDENTITY
    return _neg(P)

def point_eq(P, Q) -> bool:
    """Compare two points for equality after normalising to affine coordinates."""
    pi = _is_identity(P)
    qi = _is_identity(Q)
    if pi and qi:
        return True
    if pi or qi:
        return False
    return _normalize(P) == _normalize(Q)

def normalize(P) -> Optional[Tuple]:
    """Convert P to affine (x, y), or None if P is the identity."""
    if _is_identity(P):
        return None
    return _normalize(P)

# ---------------------------------------------------------------------------
# Serialisation — 96-byte uncompressed G1 encodings for hashing and wire format.
# ---------------------------------------------------------------------------

def _fq_to_bytes(fq_elem) -> bytes:
    """Encode one BLS12-381 base-field element as 48 big-endian bytes."""
    return int(fq_elem).to_bytes(48, "big")

def _int_to_bytes(n: int) -> bytes:
    """Encode a scalar as 32 big-endian bytes for H2/H3 domain separation."""
    return int(n).to_bytes(32, "big")

def point_to_bytes(P) -> bytes:
    """Serialise P as 96 bytes (x || y); the identity is all zeros."""
    if _is_identity(P):
        return b"\x00" * 96
    x, y = _normalize(P)
    return _fq_to_bytes(x) + _fq_to_bytes(y)

# ---------------------------------------------------------------------------
# Hash functions — H1 maps to G1; H2 maps to Z_q; H3 maps to 32-byte strings.
# ---------------------------------------------------------------------------

def H1(msg: bytes) -> tuple:
    """Hash a message to a BLS12-381 G1 point via RFC 9380 SSWU (used for VRF bases)."""
    if not isinstance(msg, (bytes, bytearray)):
        raise TypeError("H1 expects bytes")
    return _h2g1(msg, _DST_H1, hashlib.sha256)

def H2(*args) -> int:
    """Hash arbitrary byte/int arguments to a scalar in [0, q) via SHA-256 (challenges, etc.)."""
    buf = bytearray(_DST_H2)
    for a in args:
        if isinstance(a, (bytes, bytearray)):
            buf += a
        elif isinstance(a, int):
            buf += _int_to_bytes(a % q)
        else:
            buf += str(a).encode()
    return int.from_bytes(hashlib.sha256(bytes(buf)).digest(), "big") % q

def H3(*args) -> bytes:
    """Hash arguments to a 32-byte digest; this is the VRF output beta in the protocols."""
    buf = bytearray(_DST_H3)
    for a in args:
        if isinstance(a, (bytes, bytearray)):
            buf += a
        elif isinstance(a, int):
            buf += _int_to_bytes(a % q)
        else:
            buf += str(a).encode()
    return hashlib.sha256(bytes(buf)).digest()

# ---------------------------------------------------------------------------
# Chaum-Pedersen DLEQ proof — proves Y = g^s and gamma = h^s share the same s.
# ---------------------------------------------------------------------------

def prove_dleq(g_base, h_base, x_pt, y_pt, k: int) -> Tuple[int, int]:
    """
    Chaum–Pedersen NIZK proof that k = log_g(x) = log_h(y).

    ProveEq_H(g, h, x, y; k):
        r ←$ Z_q, u = g^r, v = h^r
        c = H(g, h, x, y, u, v)
        s = r − k·c
        π = (c, s)
    """
    r = int.from_bytes(os.urandom(32), "big") % q
    if r == 0:
        r = 1
    u = point_mul(g_base, r)
    v = point_mul(h_base, r)
    c = H2(
        point_to_bytes(g_base), point_to_bytes(h_base),
        point_to_bytes(x_pt),   point_to_bytes(y_pt),
        point_to_bytes(u),      point_to_bytes(v),
    )
    s = (r - k * c) % q
    return (c, s)


def verify_dleq(g_base, h_base, x_pt, y_pt, proof: Tuple[int, int]) -> bool:
    """
    Verify a Chaum–Pedersen NIZK proof π = (c, s).

    VerifyEq_H(g, h, x, y, π):
        parse π = (c, s)
        ū = g^s · x^c
        v̄ = h^s · y^c
        accept iff c = H(g, h, x, y, ū, v̄)
    """
    c, s = proof
    u_bar = point_add(point_mul(g_base, s), point_mul(x_pt, c))
    v_bar = point_add(point_mul(h_base, s), point_mul(y_pt, c))
    c_check = H2(
        point_to_bytes(g_base), point_to_bytes(h_base),
        point_to_bytes(x_pt),   point_to_bytes(y_pt),
        point_to_bytes(u_bar),  point_to_bytes(v_bar),
    )
    return c_check == c

# ---------------------------------------------------------------------------
# Polynomial utilities — Shamir secret sharing and Feldman commitments on G1.
# ---------------------------------------------------------------------------

def poly_eval(coeffs: Sequence[int], x: int) -> int:
    """Evaluate f(x) = coeffs[0] + coeffs[1]*x + ... mod q using Horner's method."""
    result = 0
    for c in reversed(coeffs):
        result = (result * x + c) % q
    return result

def poly_commit(coeffs: Sequence[int]) -> list:
    """Feldman-commit each coefficient: return [g^coeffs[j]] for j = 0..len(coeffs)-1."""
    return [point_mul(g, c) for c in coeffs]

def verify_share(i: int, share: int, commitments: list) -> bool:
    """
    Verify party i's scalar share against Feldman commitments.
    Checks g^share == prod_k commitment[k]^(i^k).
    """
    lhs = point_mul(g, share)
    rhs = G1_IDENTITY
    for k, C in enumerate(commitments):
        rhs = point_add(rhs, point_mul(C, pow(i, k, q)))
    return point_eq(lhs, rhs)

# ---------------------------------------------------------------------------
# Lagrange interpolation — coefficients to reconstruct f(0) from a subset of shares.
# ---------------------------------------------------------------------------

def lagrange_coeff(i: int, S: Sequence[int]) -> int:
    """Compute lambda_{i,S}(0) mod q, the Lagrange weight for party i at evaluation point 0."""
    num = 1
    den = 1
    for j in S:
        if j == i:
            continue
        num = (num * (-j)) % q
        den = (den * (i - j)) % q
    return (num * pow(den, q - 2, q)) % q

def lagrange_coeffs(S: Sequence[int]) -> dict:
    """Return {i: lambda_{i,S}(0)} for every party index i in subset S."""
    return {i: lagrange_coeff(i, S) for i in S}

# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== primitives.py self-test ===")

    P = point_mul(g, 42)
    Q = point_mul(g, 58)
    assert point_eq(point_add(P, Q), point_mul(g, 100)), "point_add failed"
    assert _is_identity(point_add(P, point_neg(P))), "negation failed"
    print("[OK] group arithmetic")

    h_pt = H1(b"test message")
    assert not _is_identity(h_pt), "H1 returned identity"
    assert H2(b"a", b"b") == H2(b"a", b"b"), "H2 not deterministic"
    assert len(H3(b"x")) == 32, "H3 wrong length"
    print("[OK] hash functions")

    s_test     = int.from_bytes(os.urandom(32), "big") % q
    Y_test     = point_mul(g,    s_test)
    gamma_test = point_mul(h_pt, s_test)
    proof = prove_dleq(g, h_pt, Y_test, gamma_test, s_test)
    assert verify_dleq(g, h_pt, Y_test, gamma_test, proof), "DLEQ verify failed"
    bad = (proof[0], (proof[1] + 1) % q)
    assert not verify_dleq(g, h_pt, Y_test, gamma_test, bad), "DLEQ accepted bad proof"
    print("[OK] DLEQ prove/verify")

    coeffs = [3, 2]   # f(x) = 3 + 2x  =>  f(0) = 3
    shares = {i: poly_eval(coeffs, i) for i in [1, 2, 3]}
    lam    = lagrange_coeffs([1, 2])
    rec    = sum(lam[i] * shares[i] for i in [1, 2]) % q
    assert rec == 3, f"Lagrange failed: got {rec}"
    print("[OK] Lagrange interpolation")

    comms = poly_commit(coeffs)
    for i in [1, 2, 3]:
        assert verify_share(i, shares[i], comms), f"Feldman VSS failed at i={i}"
    print("[OK] Feldman VSS")

    print("\nAll primitives OK.")
