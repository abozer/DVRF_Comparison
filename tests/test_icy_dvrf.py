"""
Tests for src/icy_dvrf.py - Icy-DVRF protocol.

Run: python -m pytest tests/test_icy_dvrf.py -v
"""

import pytest

from src.primitives import (
    g, q, G1_IDENTITY,
    point_add, point_mul, point_neg, point_eq, point_to_bytes,
    H1, H2, H3, lagrange_coeffs,
)
from src.icy_dvrf import (
    IcyDVRFParty, CommitmentPair,
    PartialEvaluation, PartialProof, DVRFOutput,
    dist_key_gen, preprocess,
    partial_eval_round, partial_proof_gen_round, combine, verify,
    run_icy_dvrf, _encode_prover_list,
)


# ---------------------------------------------------------------------------
# DistKeyGen + Preprocess
# ---------------------------------------------------------------------------

def test_dist_key_gen_shapes():
    parties = dist_key_gen(n=5, t=3)
    assert len(parties) == 5
    Y = parties[0].Y
    for p in parties:
        assert p.index in range(1, 6)
        assert not point_eq(p.Y_i, G1_IDENTITY)
        assert point_eq(p.Y, Y)            # all agree on group public key


def test_dist_key_gen_threshold_reconstruction():
    # Y ?= prod_{i in S} Y_i^{lambda_i} for any size-t subset
    parties = dist_key_gen(n=5, t=3)
    Y = parties[0].Y
    S = [1, 2, 3]
    lam = lagrange_coeffs(S)
    pmap = {p.index: p for p in parties}
    rec = G1_IDENTITY
    for i in S:
        rec = point_add(rec, point_mul(pmap[i].Y_i, lam[i]))
    assert point_eq(rec, Y)


def test_preprocess_pool_sizes():
    parties = dist_key_gen(n=4, t=2)
    published = preprocess(parties, Omega=5)
    assert set(published.keys()) == {1, 2, 3, 4}
    for idx, L in published.items():
        assert len(L) == 5
        for cp in L:
            assert isinstance(cp, CommitmentPair)
            assert not point_eq(cp.D, G1_IDENTITY)
            assert not point_eq(cp.E, G1_IDENTITY)
    # private nonce pools match the published commitment count
    for p in parties:
        assert len(p._nonces) == 5
        # commitments are consistent with the private nonces: D=g^d, E=g^e
        for (d, e), cp in zip(p._nonces, p.commitments):
            assert point_eq(point_mul(g, d), cp.D)
            assert point_eq(point_mul(g, e), cp.E)


# ---------------------------------------------------------------------------
# PartialEval
# ---------------------------------------------------------------------------

def test_partial_eval_dleq_and_aux():
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    alpha = b"hello"
    B = [1, 2, 3]
    pes = partial_eval_round(alpha, j=1, B=B, parties=parties)
    h = H1(alpha)
    pmap = {p.index: p for p in parties}
    for idx in B:
        pe = pes[idx]
        # DLEQ proof verifies against the party's public key
        from src.primitives import verify_dleq
        assert verify_dleq(g, h, pmap[idx].Y_i, pe.gamma_i, pe.pi_i)
        # gamma_i = h^{s_i}
        assert point_eq(pe.gamma_i, point_mul(h, pmap[idx]._s_i))
        # aux commitments are h-base versions of the same nonces
        d, e = pmap[idx]._nonces[0]
        assert point_eq(pe.D_bar_i, point_mul(h, d))
        assert point_eq(pe.E_bar_i, point_mul(h, e))


def test_partial_eval_rejects_non_member():
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    pmap = {p.index: p for p in parties}
    # party 4 is not in B -> must raise
    with pytest.raises(ValueError):
        pmap[4].partial_eval(b"x", j=1, B=[1, 2, 3])


def test_partial_eval_rejects_bad_index():
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    pmap = {p.index: p for p in parties}
    with pytest.raises(ValueError):
        pmap[1].partial_eval(b"x", j=2, B=[1, 2, 3])  # only 1 nonce pair


# ---------------------------------------------------------------------------
# Full protocol end-to-end
# ---------------------------------------------------------------------------

def test_end_to_end_verifies():
    out, parties = run_icy_dvrf(n=5, t=3, alpha=b"abc", Omega=2, j=1)
    assert verify(b"abc", parties[0].Y, out)
    assert len(out.beta) == 32


def test_end_to_end_various_params():
    for n, t in [(2, 2), (3, 2), (5, 3), (7, 4), (6, 6)]:
        out, parties = run_icy_dvrf(n=n, t=t, alpha=b"params", Omega=1, j=1)
        assert verify(b"params", parties[0].Y, out), f"failed for n={n}, t={t}"


def test_tampered_proof_rejected():
    out, parties = run_icy_dvrf(n=5, t=3, alpha=b"abc", Omega=1, j=1)
    Y = parties[0].Y
    bad_z = DVRFOutput(out.beta, out.gamma, out.c, (out.z + 1) % q)
    assert not verify(b"abc", Y, bad_z)
    bad_c = DVRFOutput(out.beta, out.gamma, (out.c + 1) % q, out.z)
    assert not verify(b"abc", Y, bad_c)
    bad_beta = DVRFOutput(b"\x00" * 32, out.gamma, out.c, out.z)
    assert not verify(b"abc", Y, bad_beta)
    bad_gamma = DVRFOutput(out.beta, point_mul(g, 12345), out.c, out.z)
    assert not verify(b"abc", Y, bad_gamma)


def test_wrong_message_rejected():
    out, parties = run_icy_dvrf(n=5, t=3, alpha=b"right", Omega=1, j=1)
    assert not verify(b"wrong", parties[0].Y, out)


def test_wrong_public_key_rejected():
    out, parties = run_icy_dvrf(n=5, t=3, alpha=b"abc", Omega=1, j=1)
    assert not verify(b"abc", point_mul(g, 999), out)


# ---------------------------------------------------------------------------
# Consistency / uniqueness: same alpha -> same beta across prover subsets
# ---------------------------------------------------------------------------

def test_consistency_across_subsets():
    # One key setup, two DIFFERENT prover subsets must yield the same beta.
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=3)
    alpha = b"consistency"
    Y = parties[0].Y

    def run_with_set(S, j):
        B = list(S)
        pes = partial_eval_round(alpha, j, B, parties)
        pps, _ = partial_proof_gen_round(alpha, j, B, S, parties, pes,
                                         {p.index: p.commitments for p in parties})
        return combine(alpha, B, S, j, Y, parties, pes, pps,
                       {p.index: p.commitments for p in parties})

    out_a = run_with_set([1, 2, 3], j=1)
    out_b = run_with_set([2, 4, 5], j=2)   # different subset, different nonce idx

    assert verify(alpha, Y, out_a)
    assert verify(alpha, Y, out_b)
    # gamma = h^s is independent of the subset -> beta must match
    assert point_eq(out_a.gamma, out_b.gamma)
    assert out_a.beta == out_b.beta


def test_different_alpha_different_beta():
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=2)
    Y = parties[0].Y
    S = [1, 2, 3]
    B = list(S)
    cm = {p.index: p.commitments for p in parties}

    pes1 = partial_eval_round(b"alpha-1", 1, B, parties)
    pps1, _ = partial_proof_gen_round(b"alpha-1", 1, B, S, parties, pes1, cm)
    o1 = combine(b"alpha-1", B, S, 1, Y, parties, pes1, pps1, cm)

    pes2 = partial_eval_round(b"alpha-2", 2, B, parties)
    pps2, _ = partial_proof_gen_round(b"alpha-2", 2, B, S, parties, pes2, cm)
    o2 = combine(b"alpha-2", B, S, 2, Y, parties, pes2, pps2, cm)

    assert o1.beta != o2.beta


# ---------------------------------------------------------------------------
# Abort-and-identify: a corrupted partial proof is caught and reported
# ---------------------------------------------------------------------------

def test_combine_identifies_bad_response():
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    alpha = b"abort-test"
    Y = parties[0].Y
    S = [1, 2, 3]
    B = list(S)
    cm = {p.index: p.commitments for p in parties}

    pes = partial_eval_round(alpha, 1, B, parties)
    pps, _ = partial_proof_gen_round(alpha, 1, B, S, parties, pes, cm)

    # Corrupt party 2's response z
    corrupted = []
    for pp in pps:
        if pp.index == 2:
            corrupted.append(PartialProof(index=2, c=pp.c, z_i=(pp.z_i + 1) % q))
        else:
            corrupted.append(pp)

    with pytest.raises(ValueError) as exc:
        combine(alpha, B, S, 1, Y, parties, pes, corrupted, cm)
    assert "2" in str(exc.value)   # the misbehaving prover is named


def test_combine_identifies_mismatched_challenge():
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    alpha = b"chal-test"
    Y = parties[0].Y
    S = [1, 2, 3]
    B = list(S)
    cm = {p.index: p.commitments for p in parties}

    pes = partial_eval_round(alpha, 1, B, parties)
    pps, _ = partial_proof_gen_round(alpha, 1, B, S, parties, pes, cm)

    corrupted = []
    for pp in pps:
        if pp.index == 3:
            corrupted.append(PartialProof(index=3, c=(pp.c + 1) % q, z_i=pp.z_i))
        else:
            corrupted.append(pp)

    with pytest.raises(ValueError):
        combine(alpha, B, S, 1, Y, parties, pes, corrupted, cm)


# ---------------------------------------------------------------------------
# Internal correctness identities (the FROST binding math)
# ---------------------------------------------------------------------------

def test_R_equals_g_to_k_and_Rbar_equals_h_to_k():
    # Reconstruct R, R-bar from public data and check R = g^k, R-bar = h^k
    # where k = sum_l (d_l + rho_l * e_l).
    parties = dist_key_gen(n=4, t=2)
    preprocess(parties, Omega=1)
    alpha = b"binding"
    h = H1(alpha)
    S = [1, 3]
    B = list(S)
    B_bytes = _encode_prover_list(B)
    pmap = {p.index: p for p in parties}

    pes = partial_eval_round(alpha, 1, B, parties)

    rho = {l: H2(l.to_bytes(4, "big"), alpha, B_bytes) for l in S}
    # secret k from the actual nonces
    k = 0
    for l in S:
        d, e = pmap[l]._nonces[0]
        k = (k + d + rho[l] * e) % q

    # public R, R-bar
    R = G1_IDENTITY
    R_bar = G1_IDENTITY
    for l in S:
        cp = pmap[l].commitments[0]
        R = point_add(R, point_add(cp.D, point_mul(cp.E, rho[l])))
        Db, Eb = pes[l].D_bar_i, pes[l].E_bar_i
        R_bar = point_add(R_bar, point_add(Db, point_mul(Eb, rho[l])))

    assert point_eq(R, point_mul(g, k))
    assert point_eq(R_bar, point_mul(h, k))


def test_verify_T_equals_R():
    # After a real run, T = g^z * Y^{-c} must equal R = g^k used in the challenge.
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    alpha = b"T-equals-R"
    Y = parties[0].Y
    S = [1, 2, 3]
    B = list(S)
    cm = {p.index: p.commitments for p in parties}
    B_bytes = _encode_prover_list(B)
    pmap = {p.index: p for p in parties}

    pes = partial_eval_round(alpha, 1, B, parties)
    # capture nonces BEFORE they are zeroed in partial_proof_gen
    rho = {l: H2(l.to_bytes(4, "big"), alpha, B_bytes) for l in S}
    k = sum((pmap[l]._nonces[0][0] + rho[l] * pmap[l]._nonces[0][1]) for l in S) % q

    pps, _ = partial_proof_gen_round(alpha, 1, B, S, parties, pes, cm)
    out = combine(alpha, B, S, 1, Y, parties, pes, pps, cm)

    T = point_add(point_mul(g, out.z), point_mul(point_neg(Y), out.c))
    assert point_eq(T, point_mul(g, k))


def test_nonce_consumed_after_proof_gen():
    # The single-use nonce pair is zeroed after PartialProofGen.
    parties = dist_key_gen(n=3, t=2)
    preprocess(parties, Omega=1)
    alpha = b"consume"
    S = [1, 2]
    B = list(S)
    cm = {p.index: p.commitments for p in parties}
    pes = partial_eval_round(alpha, 1, B, parties)
    partial_proof_gen_round(alpha, 1, B, S, parties, pes, cm)
    pmap = {p.index: p for p in parties}
    for l in S:
        assert pmap[l]._nonces[0] == (0, 0)


# ---------------------------------------------------------------------------
# Larger prover set: t < theta <= n (use more than t provers)
# ---------------------------------------------------------------------------

def test_larger_prover_set():
    # Use a prover set S of size theta = 4 with threshold t = 3.
    parties = dist_key_gen(n=5, t=3)
    preprocess(parties, Omega=1)
    alpha = b"theta-gt-t"
    Y = parties[0].Y
    S = [1, 2, 3, 4]          # theta = 4 > t = 3
    B = list(S)
    cm = {p.index: p.commitments for p in parties}
    pes = partial_eval_round(alpha, 1, B, parties)
    pps, _ = partial_proof_gen_round(alpha, 1, B, S, parties, pes, cm)
    out = combine(alpha, B, S, 1, Y, parties, pes, pps, cm)
    assert verify(alpha, Y, out)
