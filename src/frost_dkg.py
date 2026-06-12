"""
FROST Distributed Key Generation (Komlo & Goldberg, as used in Icy-DVRF).

Implements the DistKeyGen algorithm from:
  "Icy-DVRF: A Distributed Verifiable Random Function based on FROST signatures"
  Ağırtaş, Özer, Saygı, Yayla — https://eprint.iacr.org/2026/969, Section III-A.

Differences from Secure-DKG (used by DVRFwCP):
  - Feldman-VSS only (single generator g, no second generator ḡ)
  - Schnorr proof-of-knowledge of a_{i,0} to prevent rogue-key attacks
  - No augmented variant needed; Icy-DVRF uses Preprocess phase instead

Output per party: (_s_i, Y_i, Y) — same shape as Secure-DKG parties.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import List, Tuple

from src.primitives import (
    g, q,
    point_add, point_mul, point_eq, point_to_bytes,
    _is_identity, G1_IDENTITY,
    H2,
    poly_eval, poly_commit, verify_share,
    lagrange_coeff, lagrange_coeffs,
)

# Type alias for curve points (projective triples from py_ecc)
Point = tuple


# ---------------------------------------------------------------------------
# Message types — what travels between parties
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Round1Broadcast:
    """Public broadcast from party i in Round 1.

    Fields
    ------
    index : int               — 1-based party identifier
    commitments : list[Point]  — [ϕ_{i,0}, ..., ϕ_{i,t-1}] = [g^{a_{i,j}}]
    R_i : Point                — Schnorr nonce commitment g^k
    mu_i : int                 — Schnorr response μ_i = k - a_{i,0} · c_i
    """
    index: int
    commitments: list  # list[Point]
    R_i: Point
    mu_i: int


@dataclass(frozen=True)
class Round1Share:
    """Private share from dealer i to recipient j in Round 2.

    Fields
    ------
    dealer : int   — index of the sending party
    recipient : int — index of the receiving party
    value : int     — f_i(j) mod q
    """
    dealer: int
    recipient: int
    value: int


# ---------------------------------------------------------------------------
# Context string for Schnorr proof-of-knowledge (prevents replay attacks)
# ---------------------------------------------------------------------------

_FROST_DKG_CONTEXT = b"DVRF-FROST-DKG-BLS12381-PoK"


# ---------------------------------------------------------------------------
# FROSTDKGParty
# ---------------------------------------------------------------------------

class FROSTDKGParty:
    """A single participant in the FROST distributed key generation.

    Privacy convention (same as SecureDKGParty):
      - _s_i        : long-lived secret share (private)
      - _coeffs     : polynomial coefficients (private, deleted after Round 2)
      - _shares_in  : shares received from other dealers (private)
      - _shares_out : shares computed for others (private)
      - index, Y_i, Y : public attributes
    """

    def __init__(self, index: int, n: int, t: int) -> None:
        self.index = index       # 1-based party identifier
        self.n = n               # total number of parties
        self.t = t               # threshold

        # --- private state (set during protocol) ---
        self._coeffs: list[int] | None = None      # [a_{i,0}, ..., a_{i,t-1}]
        self._shares_out: list[Round1Share] = []    # shares we send
        self._shares_in: dict[int, int] = {}        # dealer -> f_dealer(self.index)
        self._s_i: int | None = None                # long-lived secret share

        # --- public state (set during protocol) ---
        self.commitments: list[Point] = []           # [ϕ_{i,0}, ..., ϕ_{i,t-1}]
        self.Y_i: Point | None = None                # g^{s_i} : public verification share
        self.Y: Point | None = None                  # group public key

    # -----------------------------------------------------------------------
    # Round 1 — polynomial, commitments, Schnorr PoK
    # -----------------------------------------------------------------------

    def round1_generate(self) -> Round1Broadcast:
        """Generate polynomial, Feldman commitments, and Schnorr PoK.

        Paper reference (Icy-DVRF DistKeyGen Round 1, steps 1-4):
          1) Sample t coefficients a_{i,0},...,a_{i,t-1} ∈ Z_q
          2) Schnorr PoK of a_{i,0}: k ←$ Z_q, R_i = g^k,
             c_i = H2(i, Φ, g^{a_{i,0}}, R_i), μ_i = k − a_{i,0}·c_i
          3) Commitments ϕ_{i,j} = g^{a_{i,j}}
          4) Broadcast (C⃗_i, σ_i)
        """
        i = self.index

        # Step 1: sample random polynomial coefficients
        self._coeffs = [secrets.randbelow(q - 1) + 1 for _ in range(self.t)]
        # a_{i,0} is the secret contribution z_i

        # Step 3: Feldman commitments ϕ_{i,j} = g^{a_{i,j}}
        self.commitments = [point_mul(g, a) for a in self._coeffs]

        # Step 2: Schnorr proof of knowledge of a_{i,0}
        k = secrets.randbelow(q - 1) + 1
        R_i = point_mul(g, k)

        # c_i = H2(i, Φ, ϕ_{i,0}, R_i)
        # We encode: index ‖ context ‖ ϕ_{i,0} ‖ R_i
        c_i = H2(
            i.to_bytes(4, "big"),
            _FROST_DKG_CONTEXT,
            point_to_bytes(self.commitments[0]),
            point_to_bytes(R_i),
        )

        # μ_i = k − a_{i,0} · c_i  (mod q)
        mu_i = (k - self._coeffs[0] * c_i) % q

        return Round1Broadcast(
            index=i,
            commitments=list(self.commitments),
            R_i=R_i,
            mu_i=mu_i,
        )

    # -----------------------------------------------------------------------
    # Round 1 — verify other parties' broadcasts
    # -----------------------------------------------------------------------

    @staticmethod
    def verify_proof_of_knowledge(bcast: Round1Broadcast) -> bool:
        """Verify Schnorr PoK σ_ℓ = (R_ℓ, μ_ℓ).

        Paper reference (Icy-DVRF DistKeyGen Round 1, step 5):
          Check R_ℓ ?= g^{μ_ℓ} · ϕ_{ℓ,0}^{c_ℓ}
          where c_ℓ = H2(ℓ, Φ, ϕ_{ℓ,0}, R_ℓ)
        """
        ell = bcast.index
        phi_0 = bcast.commitments[0]
        R_ell = bcast.R_i
        mu_ell = bcast.mu_i

        # Recompute the challenge
        c_ell = H2(
            ell.to_bytes(4, "big"),
            _FROST_DKG_CONTEXT,
            point_to_bytes(phi_0),
            point_to_bytes(R_ell),
        )

        # Check: R_ℓ ?= g^{μ_ℓ} · ϕ_{ℓ,0}^{c_ℓ}
        lhs = R_ell
        rhs = point_add(
            point_mul(g, mu_ell),
            point_mul(phi_0, c_ell),
        )
        return point_eq(lhs, rhs)

    # -----------------------------------------------------------------------
    # Round 2 — compute and send secret shares
    # -----------------------------------------------------------------------

    def round2_generate_shares(self) -> list[Round1Share]:
        """Evaluate polynomial at each other party's index to produce shares.

        Paper reference (Icy-DVRF DistKeyGen Round 2, step 1):
          Each P_i securely sends (ℓ, f_i(ℓ)) to each P_ℓ.
          P_i keeps (i, f_i(i)) for themselves.
        """
        assert self._coeffs is not None, "Must call round1_generate first"

        shares = []
        for j in range(1, self.n + 1):
            val = poly_eval(self._coeffs, j)
            share = Round1Share(dealer=self.index, recipient=j, value=val)
            shares.append(share)
            if j == self.index:
                # Keep own share
                self._shares_in[self.index] = val

        self._shares_out = shares
        return shares

    # -----------------------------------------------------------------------
    # Round 2 — receive and verify a share from another dealer
    # -----------------------------------------------------------------------

    def round2_receive_share(
        self,
        share: Round1Share,
        dealer_commitments: list[Point],
    ) -> bool:
        """Verify and store a share from another dealer.

        Paper reference (Icy-DVRF DistKeyGen Round 2, step 2):
          g^{f_ℓ(i)} ?= ∏_{k=0}^{t-1} (ϕ_{ℓ,k})^{i^k mod q}

        This is exactly Feldman-VSS share verification (verify_share from primitives).
        """
        assert share.recipient == self.index, (
            f"Share addressed to {share.recipient}, but I am {self.index}"
        )

        #verify_share(recipient_index, share_value, commitments) -> bool
        ok = verify_share(self.index, share.value, dealer_commitments)
        if ok:
            self._shares_in[share.dealer] = share.value
        return ok

    # -----------------------------------------------------------------------
    # Round 2 — finalize: compute long-lived secret share and public keys
    # -----------------------------------------------------------------------

    def finalize(self, all_broadcasts: list[Round1Broadcast]) -> None:
        """Compute the long-lived secret share s_i, verification share Y_i,
        and group public key Y.

        Paper reference (Icy-DVRF DistKeyGen Round 2, steps 3-4):
          3) s_i = Σ_{ℓ=1}^{n} f_ℓ(i)
          4) Y_i = g^{s_i},  Y = ∏_{j=1}^{n} ϕ_{j,0}
        """
        assert len(self._shares_in) == self.n, (
            f"Party {self.index}: expected {self.n} shares, got {len(self._shares_in)}"
        )

        # Step 3: s_i = Σ f_ℓ(i) for all dealers ℓ
        self._s_i = sum(self._shares_in.values()) % q

        # Step 4a: Y_i = g^{s_i}
        self.Y_i = point_mul(g, self._s_i)

        # Step 4b: Y = ∏_{j=1}^{n} ϕ_{j,0}
        #   (product of all parties' constant-term commitments)
        Y = G1_IDENTITY
        for bcast in sorted(all_broadcasts, key=lambda b: b.index):
            Y = point_add(Y, bcast.commitments[0])
        self.Y = Y

        # Clean up private polynomial coefficients
        self._coeffs = None

    # -----------------------------------------------------------------------
    # Alternate Y_i computation from public data only (for cross-checking)
    # -----------------------------------------------------------------------

    @staticmethod
    def compute_public_verification_share(
        party_index: int,
        all_broadcasts: list[Round1Broadcast],
    ) -> Point:
        """Compute Y_i from public commitments only (no secret data needed).

        Paper reference (Icy-DVRF DistKeyGen Round 2, step 4):
          Y_i = ∏_{j=1}^{n} ∏_{k=0}^{t-1} (ϕ_{j,k})^{i^k mod q}

        Any participant can verify any other's Y_i this way.
        """
        i = party_index
        result = G1_IDENTITY
        for bcast in all_broadcasts:
            # ∏_{k=0}^{t-1} (ϕ_{j,k})^{i^k mod q}
            for k, phi_jk in enumerate(bcast.commitments):
                exp = pow(i, k, q)
                result = point_add(result, point_mul(phi_jk, exp))
        return result


# ---------------------------------------------------------------------------
# Coordinator: run the full FROST DKG (simulated, no real networking)
# ---------------------------------------------------------------------------

def run_frost_dkg(
    n: int,
    t: int,
) -> list[FROSTDKGParty]:
    """Simulate the complete FROST DKG protocol for n parties, threshold t.

    Uses the coordinator-as-postman pattern: the coordinator routes messages
    between party objects but never inspects private data.

    Returns a list of n FROSTDKGParty objects, each holding:
      - _s_i  : secret share (private)
      - Y_i   : public verification share
      - Y     : group public key
    """
    assert 1 <= t <= n, f"Need 1 ≤ t ≤ n, got t={t}, n={n}"

    # --- Create parties ---
    parties = [FROSTDKGParty(index=i, n=n, t=t) for i in range(1, n + 1)]

    # =======================================================================
    # Round 1: each party generates polynomial, commitments, Schnorr PoK
    # =======================================================================
    broadcasts: list[Round1Broadcast] = []
    for party in parties:
        bcast = party.round1_generate()
        broadcasts.append(bcast)

    # --- Verify all proofs of knowledge ---
    for bcast in broadcasts:
        ok = FROSTDKGParty.verify_proof_of_knowledge(bcast)
        if not ok:
            raise ValueError(
                f"Schnorr PoK verification failed for party {bcast.index}"
            )

    # =======================================================================
    # Round 2: each party sends secret shares to every other party
    # =======================================================================
    # Collect all shares: dict[recipient_index] -> list[Round1Share]
    mailbox: dict[int, list[Round1Share]] = {p.index: [] for p in parties}

    for party in parties:
        shares = party.round2_generate_shares()
        for share in shares:
            if share.recipient != party.index:
                # Route to recipient's mailbox (private channel)
                mailbox[share.recipient].append(share)

    # --- Each party receives and verifies shares ---
    # Build a lookup: dealer_index -> commitments
    commitments_by_dealer = {b.index: b.commitments for b in broadcasts}

    for party in parties:
        for share in mailbox[party.index]:
            ok = party.round2_receive_share(
                share,
                commitments_by_dealer[share.dealer],
            )
            if not ok:
                raise ValueError(
                    f"Share verification failed: dealer={share.dealer}, "
                    f"recipient={party.index}"
                )

    # =======================================================================
    # Finalize: compute s_i, Y_i, Y
    # =======================================================================
    for party in parties:
        party.finalize(broadcasts)

    # --- Sanity checks ---
    # All parties must agree on the group public key Y
    Y_ref = parties[0].Y
    for party in parties[1:]:
        assert point_eq(party.Y, Y_ref), (
            f"Party {party.index} has different Y than party 1"
        )

    # Each party's Y_i must match the publicly computable version
    for party in parties:
        Y_i_pub = FROSTDKGParty.compute_public_verification_share(
            party.index, broadcasts
        )
        assert point_eq(party.Y_i, Y_i_pub), (
            f"Party {party.index}: Y_i mismatch between secret and public computation"
        )

    return parties


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running FROST DKG self-test (n=5, t=3)...")
    _parties = run_frost_dkg(n=5, t=3)

    print(f"  Group public key Y = {_parties[0].Y}")
    for p in _parties:
        print(f"  Party {p.index}: Y_i = {p.Y_i}")

    # Verify Lagrange reconstruction: Y ?= ∏ Y_i^{λ_i}
    # Pick any t=3 parties, e.g. {1, 2, 3}
    from src.primitives import lagrange_coeffs as _lc
    subset = [1, 2, 3]
    coeffs = _lc(subset)
    Y_recon = G1_IDENTITY
    for idx in subset:
        party = _parties[idx - 1]
        Y_recon = point_add(Y_recon, point_mul(party.Y_i, coeffs[idx]))
    assert point_eq(Y_recon, _parties[0].Y), "Lagrange reconstruction of Y failed!"
    print("  ✓ Lagrange reconstruction of Y from t=3 shares matches.")

    # Verify secret-share reconstruction: s = Σ λ_i · s_i
    s_recon = sum(coeffs[idx] * _parties[idx - 1]._s_i for idx in subset) % q
    Y_from_s = point_mul(g, s_recon)
    assert point_eq(Y_from_s, _parties[0].Y), "Secret reconstruction failed!"
    print("  ✓ Secret share reconstruction matches group public key.")

    print("FROST DKG self-test passed.\n")
