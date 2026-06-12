"""
src/secure_dkg.py
=================
Phase 2a — Secure Distributed Key Generation (Gennaro et al.)
Used by DVRFwCP as its key generation backbone.

Two protocols are implemented here:

  SecureDKG          — standard version, produces (_s_i, Y_i, Y)
  AugmentedSecureDKG — extends SecureDKG by also committing shares
                       relative to an auxiliary point h, producing
                       (_s_i, Y_i, Y, h_s_i, hY) needed by DVRFwCP's
                       PartialProofGen to create the shared challenge
                       without an extra round of interaction.

Privacy conventions:
  _s_i      — single underscore = private by convention, never read
               this from outside the party object
  _coeffs   — polynomial coefficients, strictly internal
  _shares_* — raw share values, strictly internal

Public attributes (safe to read from outside):
  index, n, t, Y_i, Y, hY, h_s_i
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.primitives import (
    g, q, G1_IDENTITY,
    point_add, point_mul, point_eq,
    point_to_bytes,
    poly_eval, poly_commit, verify_share,
    lagrange_coeffs, H1,
)


# ---------------------------------------------------------------------------
# Data structures for inter-party messages
# ---------------------------------------------------------------------------

@dataclass
class Round1Broadcast:
    """
    What each party broadcasts publicly in Round 1.
    Contains Feldman commitments so others can verify shares later.
    """
    sender:      int    # 1-based index of the sending party
    commitments: list   # [g^a_{i,0}, g^a_{i,1}, ..., g^a_{i,t-1}]


@dataclass
class Round1Share:
    """
    Secret share sent privately from one party to another.
    In a real network this would be encrypted to the recipient's public key.
    """
    sender:    int   # who sent it
    recipient: int   # who should receive it
    share:     int   # f_i(recipient) mod q — PRIVATE, route to recipient only


@dataclass
class AugRound2Broadcast:
    """
    Extra broadcast in Augmented DKG Round 2.
    h-commitments B_{i,k} = h^{a_{i,k}} let others verify that the same
    polynomial coefficients were used in both g-base and h-base commitments.
    """
    sender:        int    # 1-based index of the sending party
    h_commitments: list   # [h^a_{i,0}, h^a_{i,1}, ..., h^a_{i,t-1}]


# ---------------------------------------------------------------------------
# Party class
# ---------------------------------------------------------------------------

class SecureDKGParty:
    """
    Represents one participant in the Secure DKG protocol.
    Holds all private state and produces/consumes protocol messages.

    Public attributes (safe to read from outside):
        index   — 1-based participant index
        Y_i     — g^{s_i}, public verification key
        Y       — group public key g^s
        h_s_i   — h^{s_i}, augmented verification key (augmented DKG only)
        hY      — h^s, augmented group public key (augmented DKG only)

    Private attributes (never read from outside):
        _s_i    — secret share, the core private value
        _coeffs — polynomial coefficients
    """

    def __init__(self, index: int, n: int, t: int):
        # index is 1-based to match paper notation P_1 ... P_n
        self.index = index
        self.n     = n
        self.t     = t

        # --- Public outputs, set after protocol completes ---
        self.Y_i:   Optional[tuple] = None   # g^{_s_i} : our verification key
        self.Y:     Optional[tuple] = None   # g^s : group public key
        self.h_s_i: Optional[tuple] = None   # h^{_s_i} : augmented key (aug. only)
        self.hY:    Optional[tuple] = None   # h^s : augmented group key (aug. only)

        # --- Private state, never exposed outside this object ---
        self._s_i:          Optional[int]       = None  # our secret share
        self._coeffs:       List[int]           = []    # polynomial coefficients
        self._shares_out:   Dict[int, int]      = {}    # shares we send out
        self._shares_in:    Dict[int, int]      = {}    # shares we received
        self._commitments:  Dict[int, list]     = {}    # g-commitments from all
        self._h_commitments: Dict[int, list]    = {}    # h-commitments (aug. only)
        self._qualified:    List[int]           = []    # parties that passed checks

    # -----------------------------------------------------------------------
    # Public interface — what the coordinator is allowed to call
    # -----------------------------------------------------------------------

    def get_verification_key(self) -> Optional[tuple]:
        """Return Y_i = g^{s_i} — safe to share publicly."""
        return self.Y_i

    def get_group_key(self) -> Optional[tuple]:
        """Return Y = g^s — safe to share publicly."""
        return self.Y

    def eval_at(self, x: int) -> int:
        """
        Return f_i(x) for sending as a private share to party x.
        Only the coordinator should call this, and only to route to
        the correct recipient — never to read another party's secret.
        """
        return self._shares_out[x]

    # -----------------------------------------------------------------------
    # Round 1 — generate polynomial, shares, and Feldman commitments
    # -----------------------------------------------------------------------

    def round1_generate(self) -> Tuple[Round1Broadcast, List[Round1Share]]:
        """
        Each party picks a random degree-(t-1) polynomial f_i(x) with
        secret a_{i,0} = f_i(0), computes a share f_i(j) for every
        other party j, and broadcasts Feldman commitments g^{a_{i,k}}.
        """
        # Sample t random coefficients — a_{i,0} is our contribution to
        # the distributed secret and must never leave this object
        self._coeffs = [
            int.from_bytes(os.urandom(32), "big") % q
            for _ in range(self.t)
        ]

        # f_i(j) for every participant j including ourselves
        for j in range(1, self.n + 1):
            self._shares_out[j] = poly_eval(self._coeffs, j)

        # C_{i,k} = g^{a_{i,k}} : Feldman commitments let others verify
        # their share without revealing the actual coefficients
        commitments = poly_commit(self._coeffs)
        self._commitments[self.index] = commitments

        broadcast = Round1Broadcast(
            sender=self.index,
            commitments=commitments,
        )

        # Build private shares for all other parties
        shares = [
            Round1Share(
                sender=self.index,
                recipient=j,
                share=self._shares_out[j],
            )
            for j in range(1, self.n + 1)
            if j != self.index
        ]

        # Store our own share locally — no need to send to ourselves
        self._shares_in[self.index] = self._shares_out[self.index]

        return broadcast, shares

    def round1_receive_broadcast(self, broadcast: Round1Broadcast):
        """Store the Feldman commitment vector from another party."""
        self._commitments[broadcast.sender] = broadcast.commitments

    def round1_receive_share(self, share: Round1Share) -> bool:
        """
        Verify the received share against the sender's Feldman commitments.
        Check: g^{f_i(j)} == product_k( C_{i,k}^{j^k} )
        This works because C_{i,k} = g^{a_{i,k}}, so RHS = g^{f_i(j)}.
        Returns False if invalid — sender is cheating.
        """
        sender = share.sender
        if sender not in self._commitments:
            return False

        valid = verify_share(self.index, share.share, self._commitments[sender])
        if valid:
            # Only store the share if it passed verification
            self._shares_in[sender] = share.share
        return valid

    # -----------------------------------------------------------------------
    # Round 2 — combine qualified shares into long-lived secret
    # -----------------------------------------------------------------------

    def round2_compute_keys(self, qualified: List[int]):
        """
        Sum shares from all qualified parties to get _s_i, then compute
        the group public key Y by multiplying constant-term commitments.

        _s_i = sum_{j in Q} f_j(i)   mod q
        Y    = product_{j in Q} g^{a_{j,0}}  =  g^s
        """
        self._qualified = qualified

        # _s_i is the sum of all verified shares we received — kept private
        self._s_i = sum(self._shares_in[j] for j in qualified) % q

        # Y_i = g^{_s_i} : public verification key, safe to publish
        self.Y_i = point_mul(g, self._s_i)

        # Y = product of each party's g^{a_{j,0}} = g^{sum of secrets} = g^s
        self.Y = G1_IDENTITY
        for j in qualified:
            self.Y = point_add(self.Y, self._commitments[j][0])

    # -----------------------------------------------------------------------
    # Augmented Round 2 — additionally commit shares relative to h
    # -----------------------------------------------------------------------

    def aug_round2_generate(self, h: tuple) -> AugRound2Broadcast:
        """
        Broadcast B_{i,k} = h^{a_{i,k}} for k=0..t-1.
        Mirrors the Feldman commitments but in base h, allowing others
        to verify that logg(C_{i,k}) == logh(B_{i,k}) — same coefficients.
        """
        # h^{a_{i,k}} : same polynomial coefficients, different base
        h_commitments = [point_mul(h, c) for c in self._coeffs]
        self._h_commitments[self.index] = h_commitments
        return AugRound2Broadcast(
            sender=self.index,
            h_commitments=h_commitments,
        )

    def aug_round2_receive(self, broadcast: AugRound2Broadcast, h: tuple) -> bool:
        """
        Verify h-commitments: check h^{f_j(i)} == product_k B_{j,k}^{i^k}.
        Same Feldman check as Round 1 but with base h — catches any party
        that used different coefficients for their g and h commitments.
        """
        sender = broadcast.sender
        share  = self._shares_in.get(sender)
        if share is None:
            return False

        # lhs = h^{f_j(i)},  rhs = product_k (h^{a_{j,k}})^{i^k}
        lhs = point_mul(h, share)
        rhs = G1_IDENTITY
        for k, B in enumerate(broadcast.h_commitments):
            rhs = point_add(rhs, point_mul(B, pow(self.index, k, q)))

        if point_eq(lhs, rhs):
            self._h_commitments[sender] = broadcast.h_commitments
            return True
        return False

    def aug_round2_compute_keys(self, h: tuple, qualified: List[int]):
        """
        Compute h^{_s_i} and augmented group public key hY = h^s.
        Used in DVRFwCP's PartialProofGen to build the shared NIZK challenge.
        """
        # h^{_s_i} : augmented verification share in base h
        self.h_s_i = point_mul(h, self._s_i)

        # hY = product_{j in Q} h^{a_{j,0}} = h^s
        self.hY = G1_IDENTITY
        for j in qualified:
            self.hY = point_add(self.hY, self._h_commitments[j][0])


# ---------------------------------------------------------------------------
# Coordinator — runs the full protocol between all party objects
# ---------------------------------------------------------------------------

def run_secure_dkg(n: int, t: int) -> List[SecureDKGParty]:
    """
    Simulate the full Secure DKG protocol among n parties with threshold t.
    Returns qualified parties with Y_i and Y populated.
    _s_i is set internally but should not be read directly from outside.
    """
    assert 1 <= t <= n, "Threshold t must satisfy 1 <= t <= n"

    parties = [SecureDKGParty(index=i+1, n=n, t=t) for i in range(n)]

    # --- Round 1: generate polynomials, collect broadcasts and shares ---
    all_broadcasts = []
    all_shares: Dict[int, List[Round1Share]] = {p.index: [] for p in parties}

    for party in parties:
        broadcast, shares = party.round1_generate()
        all_broadcasts.append(broadcast)
        # Route each private share only to its intended recipient
        for share in shares:
            all_shares[share.recipient].append(share)

    # Deliver public broadcasts to every other party
    for party in parties:
        for broadcast in all_broadcasts:
            if broadcast.sender != party.index:
                party.round1_receive_broadcast(broadcast)

    # --- Verify shares, collect complaints against dishonest parties ---
    complaint_counts: Dict[int, int] = {p.index: 0 for p in parties}

    for party in parties:
        for share in all_shares[party.index]:
            valid = party.round1_receive_share(share)
            if not valid:
                # In a real protocol this complaint would be broadcast publicly
                complaint_counts[share.sender] += 1

    # Qualified = parties that received fewer than t complaints
    qualified = [
        p.index for p in parties
        if complaint_counts[p.index] < t
    ]

    # --- Round 2: compute secret shares and group public key ---
    for party in parties:
        if party.index in qualified:
            party.round2_compute_keys(qualified)

    # All honest parties must agree on the same Y — assert as sanity check
    Ys = [p.Y for p in parties if p.index in qualified]
    assert all(point_eq(Ys[0], Y) for Y in Ys), \
        "DKG failed: parties disagree on group public key"

    return [p for p in parties if p.index in qualified]


def run_augmented_secure_dkg(
    n: int,
    t: int,
    h: tuple,
) -> List[SecureDKGParty]:
    """
    Simulate the Augmented Secure DKG protocol.
    Extends run_secure_dkg with h-commitments needed by DVRFwCP.
    Returns qualified parties with Y_i, Y, h_s_i, hY all populated.
    """
    assert 1 <= t <= n, "Threshold t must satisfy 1 <= t <= n"

    parties = [SecureDKGParty(index=i+1, n=n, t=t) for i in range(n)]

    # --- Round 1: identical to standard Secure DKG ---
    all_broadcasts = []
    all_shares: Dict[int, List[Round1Share]] = {p.index: [] for p in parties}

    for party in parties:
        broadcast, shares = party.round1_generate()
        all_broadcasts.append(broadcast)
        for share in shares:
            all_shares[share.recipient].append(share)

    for party in parties:
        for broadcast in all_broadcasts:
            if broadcast.sender != party.index:
                party.round1_receive_broadcast(broadcast)

    complaint_counts: Dict[int, int] = {p.index: 0 for p in parties}
    for party in parties:
        for share in all_shares[party.index]:
            valid = party.round1_receive_share(share)
            if not valid:
                complaint_counts[share.sender] += 1

    qualified = [
        p.index for p in parties
        if complaint_counts[p.index] < t
    ]

    for party in parties:
        if party.index in qualified:
            party.round2_compute_keys(qualified)

    # --- Augmented Round 2: broadcast and verify h-commitments ---
    aug_broadcasts = []
    for party in parties:
        if party.index in qualified:
            aug_broadcasts.append(party.aug_round2_generate(h))

    aug_complaint_counts: Dict[int, int] = {p.index: 0 for p in parties}
    for party in parties:
        if party.index not in qualified:
            continue
        for aug_bc in aug_broadcasts:
            if aug_bc.sender == party.index:
                continue
            valid = party.aug_round2_receive(aug_bc, h)
            if not valid:
                aug_complaint_counts[aug_bc.sender] += 1

    # Remove any parties that also fail the augmented verification
    qualified = [
        idx for idx in qualified
        if aug_complaint_counts[idx] < t
    ]

    # Compute h^{_s_i} and hY for each remaining qualified party
    for party in parties:
        if party.index in qualified:
            party.aug_round2_compute_keys(h, qualified)

    # All parties must agree on hY = h^s
    hYs = [p.hY for p in parties if p.index in qualified]
    assert all(point_eq(hYs[0], hY) for hY in hYs), \
        "Augmented DKG failed: parties disagree on h^s"

    return [p for p in parties if p.index in qualified]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== secure_dkg.py self-test ===")

    # --- Standard Secure DKG ---
    parties = run_secure_dkg(n=5, t=3)
    assert len(parties) == 5

    Y = parties[0].Y
    assert all(point_eq(p.Y, Y) for p in parties)
    print("[OK] Secure DKG — group public key agreement (n=5, t=3)")

    # Verify _s_i is not directly accessible as a public attribute
    assert not hasattr(parties[0], 's_i'), \
        "s_i should be private (_s_i), not public"
    print("[OK] Secure DKG — s_i is private")

    # Threshold reconstruction at group level using Y_i = g^{_s_i}
    S   = [p.index for p in parties[:3]]
    lam = lagrange_coeffs(S)
    rec = G1_IDENTITY
    for p in parties[:3]:
        rec = point_add(rec, point_mul(p.Y_i, lam[p.index]))
    assert point_eq(rec, Y)
    print("[OK] Secure DKG — threshold reconstruction (t=3 of 5)")

    # --- Augmented Secure DKG ---
    h           = H1(b"augmented-dkg-test")
    aug_parties = run_augmented_secure_dkg(n=4, t=2, h=h)
    assert len(aug_parties) == 4

    hY = aug_parties[0].hY
    assert all(point_eq(p.hY, hY) for p in aug_parties)
    print("[OK] Augmented DKG — h^s agreement (n=4, t=2)")

    # h_s_i must equal point_mul(h, _s_i) — verify via public h_s_i only
    for p in aug_parties:
        assert point_eq(p.h_s_i, point_mul(h, p._s_i)), \
            f"h^s_i mismatch for party {p.index}"
    print("[OK] Augmented DKG — h^s_i consistency")

    print("\nAll Secure DKG tests OK.")