"""
Icy-DVRF - Distributed Verifiable Random Function based on FROST signatures.

Implements the six algorithms from:
  "Icy-DVRF: A Distributed Verifiable Random Function based on FROST signatures"
  Agirtas, Ozer, Saygi, Yayla -  https://eprint.iacr.org/2026/969, Section III-A.

Protocol flow:
  1. DistKeyGen     - one-time setup via FROST DKG (run_frost_dkg)
  2. Preprocess     - each party generates Omega nonce pairs (d_{i,j}, e_{i,j})
                      and publishes commitments (D_{i,j}, E_{i,j}) = (g^{d_{i,j}}, g^{e_{i,j}})
  3. PartialEval    - h = H1(alpha); gamma_i = h^{s_i} with DLEQ proof;
                      auxiliary h-base commitments D-bar_i = h^{d_{i,j}}, E-bar_i = h^{e_{i,j}}
  4. PartialProofGen- FROST-style binding: rho_l = H2(l, alpha, B); k_i = d_i + rho_i*e_i;
                      group commitments R = prod D_l*E_l^{rho_l} = g^k,
                      R-bar = prod D-bar_l*E-bar_l^{rho_l} = h^k;
                      gamma = prod gamma_l^{lambda_l}; c = H2(g,h,Y,gamma,R,R-bar,alpha);
                      response z_i = k_i + lambda_i*s_i*c
  5. Combine        - recompute R_l, R-bar_l, R, R-bar, gamma, c; verify each c, each
                      DLEQ proof, and g^{z_l} ?= R_l*Y_l^{c*lambda_l},
                      h^{z_l} ?= R-bar_l*gamma_l^{c*lambda_l}; then z = sum z_l,
                      beta = H3(gamma), pi = (gamma, c, z)
  6. Verify         - T = g^z*Y^{-c}; h = H1(alpha); T-bar = h^z*gamma^{-c};
                      check c ?= H2(g,h,Y,gamma,T,T-bar,alpha) and beta ?= H3(gamma)

Difference from DVRFwCP: replaces the Augmented Secure-DKG ephemeral nonce
generation with FROST-style preprocessing (nonce pairs generated ahead of time,
bound via rho_l). This reduces interaction from 2 rounds to 1 round and
communication from O(n^2 t) to O(t).

Proof size: constant - 1 G element (gamma) + 2 Z_q elements (c, z).
Interactions: 1 round (beyond the one-time DistKeyGen).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

from src.primitives import (
    g, q, G1_IDENTITY,
    point_add, point_mul, point_neg, point_eq,
    point_to_bytes, _is_identity,
    H1, H2, H3,
    prove_dleq, verify_dleq,
    lagrange_coeff, lagrange_coeffs,
)
from src.frost_dkg import run_frost_dkg, FROSTDKGParty

# Type alias for curve points (projective triples from py_ecc)
Point = tuple


# ---------------------------------------------------------------------------
# Helper: canonical serialisation of the ordered prover list B
# ---------------------------------------------------------------------------

def _encode_prover_list(B: List[int]) -> bytes:
    """Serialise the ordered prover list B as concatenated 4-byte indices.

    Used as a hash input for the binding values rho_l = H2(l, alpha, B).
    Canonical encoding keeps the random-oracle input unambiguous and binds
    every participant's response to the exact ordered set of provers, exactly
    as FROST binds a signature to its participant set.
    """
    return b"".join(int(i).to_bytes(4, "big") for i in B)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CommitmentPair:
    """A single public nonce-commitment pair (D_{i,j}, E_{i,j}) from Preprocess.

    Fields
    ------
    D : Point - g^{d_{i,j}}
    E : Point - g^{e_{i,j}}
    """
    D: Point
    E: Point


@dataclass(frozen=True)
class PartialEvaluation:
    """Output of PartialEval for party i (Icy-DVRF).

    Fields
    ------
    index : int     - 1-based party identifier
    gamma_i : Point - partial evaluation gamma_i = h^{s_i}
    pi_i : tuple    - DLEQ proof pi_i = (c, z) proving log_g(Y_i) = log_h(gamma_i)
    D_bar_i : Point - auxiliary h-base commitment h^{d_{i,j}}
    E_bar_i : Point - auxiliary h-base commitment h^{e_{i,j}}
    """
    index: int
    gamma_i: Point
    pi_i: tuple        # (c: int, z: int) from prove_dleq
    D_bar_i: Point
    E_bar_i: Point


@dataclass(frozen=True)
class PartialProof:
    """Output of PartialProofGen for party i (Icy-DVRF).

    Fields
    ------
    index : int - 1-based party identifier
    c : int     - group challenge (same for all provers in this round)
    z_i : int   - partial response z_i = k_i + lambda_i*s_i*c mod q (additive form)
    """
    index: int
    c: int
    z_i: int


@dataclass(frozen=True)
class DVRFOutput:
    """Final Icy-DVRF output: value beta and proof pi = (gamma, c, z).

    Fields
    ------
    beta : bytes  - VRF output value beta = H3(gamma), 32 bytes
    gamma : Point - intermediate evaluation gamma = h^s
    c : int       - group challenge
    z : int       - aggregated response
    """
    beta: bytes
    gamma: Point
    c: int
    z: int


# ---------------------------------------------------------------------------
# IcyDVRFParty - wraps a FROSTDKGParty and adds the Preprocess nonce pool
# ---------------------------------------------------------------------------

class IcyDVRFParty:
    """A single Icy-DVRF participant.

    Wraps a finalized FROSTDKGParty (holding the long-lived key material
    _s_i, Y_i, Y) and augments it with the FROST-style preprocessing pool:
    a list of single-use nonce pairs generated ahead of time.

    Privacy convention (same as the DKG parties):
      - _s_i      : long-lived secret signing share (private; lives on dkg)
      - _nonces   : list of (d_{i,j}, e_{i,j}) single-use nonce pairs (private)
      - index, Y_i, Y, commitments : public attributes
    """

    def __init__(self, dkg_party: FROSTDKGParty) -> None:
        self._dkg = dkg_party              # finalized FROST DKG party

        # --- public attributes mirrored from the DKG party ---
        self.index: int = dkg_party.index  # 1-based party identifier
        self.Y_i: Point = dkg_party.Y_i    # g^{s_i} : public verification share
        self.Y: Point = dkg_party.Y        # group public key

        # --- private nonce pool from Preprocess ---
        self._nonces: List[Tuple[int, int]] = []        # [(d_{i,j}, e_{i,j})]
        # --- public commitment list from Preprocess ---
        self.commitments: List[CommitmentPair] = []      # [(D_{i,j}, E_{i,j})]

    # -- expose the long-lived secret only through the same private channel --
    @property
    def _s_i(self) -> int:
        """Long-lived secret share s_i (private; read only inside the protocol)."""
        return self._dkg._s_i

    # -----------------------------------------------------------------------
    # Preprocess
    # -----------------------------------------------------------------------

    def preprocess(self, Omega: int) -> Tuple[int, List[CommitmentPair]]:
        """Generate Omega single-use nonce pairs and their public commitments.

        Paper reference (Icy-DVRF Preprocess):
          Create empty list L_i. For 1 <= j <= Omega:
            a) Sample (d_{i,j}, e_{i,j}) <-$ Z*_q x Z*_q
            b) Derive (D_{i,j}, E_{i,j}) = (g^{d_{i,j}}, g^{e_{i,j}})
            c) Append (D_{i,j}, E_{i,j}) to L_i; store the nonces for later use
          Publish (i, L_i) to a predetermined location.

        The private nonces are appended to self._nonces; the public commitment
        list is both stored on self.commitments and returned for publication.
        """
        assert Omega >= 1, "Omega must be at least 1"

        self._nonces = []
        self.commitments = []
        for _ in range(Omega):
            # a) single-use nonces in Z*_q (nonzero)
            d = secrets.randbelow(q - 1) + 1
            e = secrets.randbelow(q - 1) + 1
            self._nonces.append((d, e))

            # b) public commitment shares (g^d, g^e)
            self.commitments.append(CommitmentPair(D=point_mul(g, d),
                                                    E=point_mul(g, e)))

        # c) publish (i, L_i)
        return self.index, list(self.commitments)

    # -----------------------------------------------------------------------
    # PartialEval
    # -----------------------------------------------------------------------

    def partial_eval(self, alpha: bytes, j: int, B: List[int]) -> PartialEvaluation:
        """Compute the partial evaluation, its DLEQ proof, and the h-base
        auxiliary commitments for single-use index j.

        Paper reference (Icy-DVRF PartialEval, step 3):
          a) h <- H1(alpha) in G \\ {1}
          b) gamma_i = h^{s_i}
          c) pi_i <- ProveEq_{H2}(g, h, Y_i, gamma_i; s_i)
          d) D-bar_i = h^{d_{i,j}},  E-bar_i = h^{e_{i,j}}
          e) Output (gamma_i, pi_i, D-bar_i, E-bar_i)

        The single-use index j selects the nonce pair from this party's pool;
        it is the same j the combiner sent in its request, enabling the
        counter-based synchronisation described in the paper.

        Parameters
        ----------
        alpha : bytes        - the input message
        j     : int          - 1-based single-use index into the nonce pool
        B     : list[int]    - ordered prover list (validated, not used in eval)
        """
        # b) Each P_i checks if B is valid and alpha is acceptable, else abort.
        if self.index not in B:
            raise ValueError(f"Party {self.index} is not in the prover list B={B}")

        # Select this round's nonce pair (1-based index j, as in the paper).
        if not (1 <= j <= len(self._nonces)):
            raise ValueError(
                f"Party {self.index}: nonce index j={j} out of range "
                f"(have {len(self._nonces)} pairs); run preprocess first"
            )
        d_ij, e_ij = self._nonces[j - 1]

        # a) h = H1(alpha)
        h = H1(alpha)

        # b) gamma_i = h^{s_i} : partial evaluation
        gamma_i = point_mul(h, self._s_i)

        # c) pi_i = ProveEq(g, h, Y_i, gamma_i; s_i) : proves log_g(Y_i)=log_h(gamma_i)
        pi_i = prove_dleq(g, h, self.Y_i, gamma_i, self._s_i)

        # d) auxiliary h-base commitments for the bound nonces
        D_bar_i = point_mul(h, d_ij)   # h^{d_{i,j}}
        E_bar_i = point_mul(h, e_ij)   # h^{e_{i,j}}

        return PartialEvaluation(
            index=self.index,
            gamma_i=gamma_i,
            pi_i=pi_i,
            D_bar_i=D_bar_i,
            E_bar_i=E_bar_i,
        )

    # -----------------------------------------------------------------------
    # PartialProofGen
    # -----------------------------------------------------------------------

    def partial_proof_gen(
        self,
        alpha: bytes,
        j: int,
        B: List[int],
        S: List[int],
        gamma: Point,
        commitments_by_party: Dict[int, CommitmentPair],
        h_aux_by_party: Dict[int, Tuple[Point, Point]],
    ) -> PartialProof:
        """Produce this party's partial DVRF proof (z_i, c).

        Paper reference (Icy-DVRF PartialProofGen):
          1. rho_l = H2(l, alpha, B) for all l in S
          2. k_i = d_i + rho_i*e_i
          3. R     = prod_{l in S} D_l*(E_l)^{rho_l} = g^k
             R-bar = prod_{l in S} D-bar_l*(E-bar_l)^{rho_l} = h^k
          4. gamma = prod_{l in S} gamma_l^{lambda_l}   (already supplied)
          5. c = H2(g, h, Y, gamma, R, R-bar, alpha)
          6. z_i = k_i + lambda_i*s_i*c   (additive form)
          7. Securely delete d_i, e_i; broadcast (z_i, c)

        Parameters
        ----------
        alpha : bytes                          - input message
        j     : int                            - single-use nonce index
        B     : list[int]                      - ordered prover list
        S     : list[int]                      - the prover set (subset used)
        gamma : Point                          - combined evaluation (from the
                                                 published gamma_l; see combine)
        commitments_by_party : {l: CommitmentPair}  - public (D_l, E_l) for l in S
        h_aux_by_party : {l: (D-bar_l, E-bar_l)}     - h-base aux commitments for l in S
        """
        h = H1(alpha)
        B_bytes = _encode_prover_list(B)

        # 1. binding values rho_l = H2(l, alpha, B) for all l in S
        rho = {l: H2(l.to_bytes(4, "big"), alpha, B_bytes) for l in S}

        # 2. this party's bound nonce k_i = d_i + rho_i*e_i
        d_i, e_i = self._nonces[j - 1]
        k_i = (d_i + rho[self.index] * e_i) % q

        # 3. group commitments R = g^k and R-bar = h^k over the whole set S
        R = G1_IDENTITY
        R_bar = G1_IDENTITY
        for l in S:
            cm = commitments_by_party[l]
            # D_l * (E_l)^{rho_l}
            R = point_add(R, point_add(cm.D, point_mul(cm.E, rho[l])))
            # D-bar_l * (E-bar_l)^{rho_l}
            Db, Eb = h_aux_by_party[l]
            R_bar = point_add(R_bar, point_add(Db, point_mul(Eb, rho[l])))

        # 5. group challenge c = H2(g, h, Y, gamma, R, R-bar, alpha)
        c = H2(
            point_to_bytes(g),
            point_to_bytes(h),
            point_to_bytes(self.Y),
            point_to_bytes(gamma),
            point_to_bytes(R),
            point_to_bytes(R_bar),
            alpha,
        )

        # 6. response z_i = k_i + lambda_i*s_i*c. Only the secret term carries
        #    the Lagrange weight lambda_i; the nonce term k_i does not, so that
        #    sum_l z_l interpolates F_3(0) = k + c*s (see paper Section IV-A).
        lam_i = lagrange_coeff(self.index, S)
        z_i = (k_i + lam_i * self._s_i * c) % q

        # 7. securely delete this round's nonce pair so it is never reused
        self._nonces[j - 1] = (0, 0)

        return PartialProof(index=self.index, c=c, z_i=z_i)


# ---------------------------------------------------------------------------
# 1. DistKeyGen
# ---------------------------------------------------------------------------

def dist_key_gen(n: int, t: int) -> List[IcyDVRFParty]:
    """Run the one-time distributed key generation via FROST DKG.

    Paper reference (Icy-DVRF Definition 3 / Section III-A, DistKeyGen):
      Outputs partial secret-public key pairs {(s_i, Y_i)} and a group
      public key Y. Icy-DVRF uses the FROST DKG (Feldman-VSS + Schnorr PoK)
      rather than the Secure-DKG used by DVRFwCP.

    Returns
    -------
    parties : list[IcyDVRFParty]
        Each wraps a finalized FROSTDKGParty with _s_i, Y_i, Y populated.
    """
    dkg_parties = run_frost_dkg(n, t)
    return [IcyDVRFParty(p) for p in dkg_parties]


# ---------------------------------------------------------------------------
# 2. Preprocess
# ---------------------------------------------------------------------------

def preprocess(
    parties: List[IcyDVRFParty],
    Omega: int,
) -> Dict[int, List[CommitmentPair]]:
    """Run the Preprocess phase for every party.

    Paper reference (Icy-DVRF Preprocess):
      Each P_i generates Omega nonce pairs (d_{i,j}, e_{i,j}) and publishes
      the commitment list L_i = {(D_{i,j}, E_{i,j})}_{j=1}^{Omega}.

    Returns
    -------
    published : {party_index: [CommitmentPair, ...]}
        The public commitment lists, as they would appear at the predetermined
        publication location. Private nonces remain inside each party object.
    """
    published: Dict[int, List[CommitmentPair]] = {}
    for party in parties:
        idx, L_i = party.preprocess(Omega)
        published[idx] = L_i
    return published


# ---------------------------------------------------------------------------
# 3. PartialEval (driver over the selected prover set)
# ---------------------------------------------------------------------------

def partial_eval_round(
    alpha: bytes,
    j: int,
    B: List[int],
    parties: List[IcyDVRFParty],
) -> Dict[int, PartialEvaluation]:
    """Collect PartialEval outputs from every prover in the ordered list B.

    Paper reference (Icy-DVRF PartialEval):
      The combiner sends (alpha, j, B) to each P_i, i in S; each returns
      (gamma_i, pi_i, D-bar_i, E-bar_i).

    Returns
    -------
    {party_index: PartialEvaluation}
    """
    party_map = {p.index: p for p in parties}
    out: Dict[int, PartialEvaluation] = {}
    for idx in B:
        out[idx] = party_map[idx].partial_eval(alpha, j, B)
    return out


# ---------------------------------------------------------------------------
# 4. PartialProofGen (driver over the prover set)
# ---------------------------------------------------------------------------

def partial_proof_gen_round(
    alpha: bytes,
    j: int,
    B: List[int],
    S: List[int],
    parties: List[IcyDVRFParty],
    partial_evals: Dict[int, PartialEvaluation],
    published_commitments: Dict[int, List[CommitmentPair]],
) -> Tuple[List[PartialProof], Point]:
    """Drive PartialProofGen for every prover in S and return their (z_i, c).

    Each prover locally recomputes the same gamma = prod_{l in S} gamma_l^{lambda_l}
    from the published partial evaluations, so the gamma used in the challenge is
    identical across provers. We compute it once here and pass it in.

    Returns
    -------
    partial_proofs : list[PartialProof]
    gamma : Point  - the combined intermediate evaluation used in the challenge
    """
    party_map = {p.index: p for p in parties}

    # gamma = prod_{l in S} gamma_l^{lambda_l} (from the published gamma_l)
    coeffs = lagrange_coeffs(S)
    gamma = G1_IDENTITY
    for l in S:
        gamma = point_add(gamma, point_mul(partial_evals[l].gamma_i, coeffs[l]))

    # (D_l, E_l) for l in S, selecting nonce index j from each published list
    commitments_by_party = {
        l: published_commitments[l][j - 1] for l in S
    }
    # (D-bar_l, E-bar_l) for l in S, from each party's PartialEval output
    h_aux_by_party = {
        l: (partial_evals[l].D_bar_i, partial_evals[l].E_bar_i) for l in S
    }

    partial_proofs: List[PartialProof] = []
    for l in S:
        pp = party_map[l].partial_proof_gen(
            alpha=alpha,
            j=j,
            B=B,
            S=S,
            gamma=gamma,
            commitments_by_party=commitments_by_party,
            h_aux_by_party=h_aux_by_party,
        )
        partial_proofs.append(pp)

    return partial_proofs, gamma


# ---------------------------------------------------------------------------
# 5. Combine
# ---------------------------------------------------------------------------

def combine(
    alpha: bytes,
    B: List[int],
    S: List[int],
    j: int,
    Y: Point,
    parties: List[IcyDVRFParty],
    partial_evals: Dict[int, PartialEvaluation],
    partial_proofs: List[PartialProof],
    published_commitments: Dict[int, List[CommitmentPair]],
) -> DVRFOutput:
    """Verify all partial proofs and aggregate them into the final output.

    Paper reference (Icy-DVRF Combine):
      For l in S, the combiner computes:
        a) rho_l = H2(l, alpha, B)
        b) R_l = D_l*(E_l)^{rho_l}
        c) R-bar_l = D-bar_l*(E-bar_l)^{rho_l}
        d) R = prod R_l
        e) R-bar = prod R-bar_l
        f) gamma = prod gamma_l^{lambda_l}
        g) c = H2(g, h, Y, gamma, R, R-bar, alpha)
      Then it verifies:
        a) each received c matches the c computed in (g)
        b) each DLEQ proof: VerifyEq(g, h, Y_l, gamma_l, pi_l) = 1
        c) each response:  g^{z_l} ?= R_l*Y_l^{c*lambda_l}
                           h^{z_l} ?= R-bar_l*gamma_l^{c*lambda_l}
      If at least t members of S are not qualified, abort. Otherwise:
        z = sum_{l in S} z_l;  beta = H3(gamma);  pi = (gamma, c, z).

    Parameters
    ----------
    alpha : bytes
    B : list[int]                                - ordered prover list
    S : list[int]                                - the prover set
    j : int                                      - single-use nonce index
    Y : Point                                    - group public key
    parties : list[IcyDVRFParty]                 - for Y_l verification keys
    partial_evals : {l: PartialEvaluation}       - published gamma_l, pi_l, aux
    partial_proofs : list[PartialProof]          - the (z_l, c) shares
    published_commitments : {l: [CommitmentPair]} - public (D_l, E_l) lists

    Returns
    -------
    DVRFOutput
    """
    h = H1(alpha)
    B_bytes = _encode_prover_list(B)
    party_map = {p.index: p for p in parties}

    t = parties[0]._dkg.t  # threshold from the DKG parameters

    # 1(a). binding values rho_l = H2(l, alpha, B)
    rho = {l: H2(l.to_bytes(4, "big"), alpha, B_bytes) for l in S}

    # 1(b,c). per-party group commitments R_l = D_l*(E_l)^{rho_l},
    #         R-bar_l = D-bar_l*(E-bar_l)^{rho_l}
    R_l: Dict[int, Point] = {}
    R_bar_l: Dict[int, Point] = {}
    for l in S:
        D_l, E_l = published_commitments[l][j - 1].D, published_commitments[l][j - 1].E
        R_l[l] = point_add(D_l, point_mul(E_l, rho[l]))
        Db, Eb = partial_evals[l].D_bar_i, partial_evals[l].E_bar_i
        R_bar_l[l] = point_add(Db, point_mul(Eb, rho[l]))

    # 1(d,e). aggregate group commitments R = g^k, R-bar = h^k
    R = G1_IDENTITY
    R_bar = G1_IDENTITY
    for l in S:
        R = point_add(R, R_l[l])
        R_bar = point_add(R_bar, R_bar_l[l])

    # 1(f). gamma = prod_{l in S} gamma_l^{lambda_l}
    coeffs = lagrange_coeffs(S)
    gamma = G1_IDENTITY
    for l in S:
        gamma = point_add(gamma, point_mul(partial_evals[l].gamma_i, coeffs[l]))

    # 1(g). group challenge c
    c = H2(
        point_to_bytes(g),
        point_to_bytes(h),
        point_to_bytes(Y),
        point_to_bytes(gamma),
        point_to_bytes(R),
        point_to_bytes(R_bar),
        alpha,
    )

    # 2. verification of every prover's contribution
    proof_map = {pp.index: pp for pp in partial_proofs}
    qualified: List[int] = []
    misbehaving: List[int] = []

    for l in S:
        pp = proof_map.get(l)
        if pp is None:
            misbehaving.append(l)
            continue

        # 2(a). the c each prover used must match the combiner's c
        if pp.c != c:
            misbehaving.append(l)
            continue

        # 2(b). partial evaluation DLEQ proof must verify
        pe = partial_evals[l]
        Y_l = party_map[l].Y_i
        if not verify_dleq(g, h, Y_l, pe.gamma_i, pe.pi_i):
            misbehaving.append(l)
            continue

        # 2(c). response checks (note lambda_l weights only the key term):
        #   g^{z_l} ?= R_l * Y_l^{c*lambda_l}
        #   h^{z_l} ?= R-bar_l * gamma_l^{c*lambda_l}
        lam_l = coeffs[l]
        cl = (c * lam_l) % q

        lhs_g = point_mul(g, pp.z_i)
        rhs_g = point_add(R_l[l], point_mul(Y_l, cl))
        if not point_eq(lhs_g, rhs_g):
            misbehaving.append(l)
            continue

        lhs_h = point_mul(h, pp.z_i)
        rhs_h = point_add(R_bar_l[l], point_mul(pe.gamma_i, cl))
        if not point_eq(lhs_h, rhs_h):
            misbehaving.append(l)
            continue

        qualified.append(l)

    # Abort condition (paper): if at least t members of S are NOT qualified,
    # i.e. fewer than (|S| - t) ... in practice we need t valid contributions
    # from the chosen set S to interpolate. We require all of S to be valid
    # (abort-and-identify model): any misbehaving prover is identified and the
    # session aborts so it can be retried without them.
    if misbehaving:
        raise ValueError(
            f"Combine: misbehaving provers identified and reported: {misbehaving}. "
            f"Aborting session (abort-and-identify)."
        )
    if len(qualified) < t:
        raise ValueError(
            f"Combine: only {len(qualified)} qualified provers, need at least {t}"
        )

    # 3. group response z = sum_{l in S} z_l (plain sum; Lagrange weights are
    #    already baked into each z_l's secret term)
    z = sum(proof_map[l].z_i for l in S) % q

    # 4. VRF value beta = H3(gamma); proof pi = (gamma, c, z)
    beta = H3(point_to_bytes(gamma))

    return DVRFOutput(beta=beta, gamma=gamma, c=c, z=z)


# ---------------------------------------------------------------------------
# 6. Verify
# ---------------------------------------------------------------------------

def verify(alpha: bytes, Y: Point, output: DVRFOutput) -> bool:
    """Verify an Icy-DVRF output.

    Paper reference (Icy-DVRF Verify):
      1. T = g^z * Y^{-c}
      2. h = H1(alpha), T-bar = h^z * gamma^{-c}
      3. Check c ?= H2(g, h, Y, gamma, T, T-bar, alpha) and beta ?= H3(gamma)

    Parameters
    ----------
    alpha : bytes - the input message
    Y : Point     - group public key
    output : DVRFOutput - (beta, gamma, c, z)

    Returns
    -------
    bool - True if verification passes
    """
    # 1. T = g^z * Y^{-c}
    T = point_add(point_mul(g, output.z), point_mul(point_neg(Y), output.c))

    # 2. h = H1(alpha), T-bar = h^z * gamma^{-c}
    h = H1(alpha)
    T_bar = point_add(
        point_mul(h, output.z),
        point_mul(point_neg(output.gamma), output.c),
    )

    # 3a. c ?= H2(g, h, Y, gamma, T, T-bar, alpha)
    c_check = H2(
        point_to_bytes(g),
        point_to_bytes(h),
        point_to_bytes(Y),
        point_to_bytes(output.gamma),
        point_to_bytes(T),
        point_to_bytes(T_bar),
        alpha,
    )
    if c_check != output.c:
        return False

    # 3b. beta ?= H3(gamma)
    if H3(point_to_bytes(output.gamma)) != output.beta:
        return False

    return True


# ---------------------------------------------------------------------------
# End-to-end convenience function
# ---------------------------------------------------------------------------

def run_icy_dvrf(
    n: int,
    t: int,
    alpha: bytes,
    Omega: int = 1,
    j: int = 1,
    S: Optional[List[int]] = None,
) -> Tuple[DVRFOutput, List[IcyDVRFParty]]:
    """Run the full Icy-DVRF protocol end-to-end.

    Parameters
    ----------
    n : int        - number of parties
    t : int        - threshold
    alpha : bytes  - input message
    Omega : int    - number of nonce pairs generated per party in Preprocess
    j : int        - single-use nonce index to consume this round (1-based)
    S : list[int]  - prover set (defaults to the first t parties {1,...,t})

    Returns
    -------
    output : DVRFOutput - the final VRF value and proof
    parties : list[IcyDVRFParty]
    """
    # 1. DistKeyGen (FROST)
    parties = dist_key_gen(n, t)

    # 2. Preprocess
    published = preprocess(parties, Omega)

    # Prover set S and ordered prover list B
    if S is None:
        S = list(range(1, t + 1))
    B = list(S)  # ordered prover list = the chosen set, in order

    # 3. PartialEval over B
    partial_evals = partial_eval_round(alpha, j, B, parties)

    # 4. PartialProofGen over S
    partial_proofs, _gamma = partial_proof_gen_round(
        alpha, j, B, S, parties, partial_evals, published
    )

    # 5. Combine
    Y = parties[0].Y
    output = combine(
        alpha, B, S, j, Y, parties,
        partial_evals, partial_proofs, published,
    )

    # 6. Sanity: verify our own output
    assert verify(alpha, Y, output), "Self-verification failed!"

    return output, parties


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running Icy-DVRF self-test (n=5, t=3)...")

    alpha = b"test message for Icy-DVRF"
    result, parties = run_icy_dvrf(n=5, t=3, alpha=alpha, Omega=2, j=1)

    print(f"  beta = {result.beta.hex()}")
    print(f"  c = {result.c}")
    print(f"  z = {result.z}")

    Y = parties[0].Y
    ok = verify(alpha, Y, result)
    print(f"  Verify: {'PASS' if ok else 'FAIL'}")
    assert ok

    # A tampered proof must fail.
    bad = DVRFOutput(beta=result.beta, gamma=result.gamma,
                     c=result.c, z=(result.z + 1) % q)
    assert not verify(alpha, Y, bad), "Verify accepted a tampered z!"
    print("  [OK] tampered proof rejected")

    # Wrong message must fail.
    assert not verify(b"different message", Y, result), \
        "Verify accepted the proof under the wrong message!"
    print("  [OK] wrong-message proof rejected")

    print("\nIcy-DVRF self-test passed.\n")
