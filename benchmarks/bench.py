"""
benchmarks/bench.py
===================
Head-to-head benchmark of Icy-DVRF vs DVRFwCP.

Measures, per protocol phase:
  1. Wall-clock TIMINGS   - mean / median / stdev over N iterations, with a
                            tunable artificial network delay injected per
                            interaction round (FlexiRand-style, Kate et al.
                            Section 8 / Table 3, but with --network-delay-ms
                            configurable rather than hardcoded at 120 ms).
  2. OPERATION COUNTS     - exact tally of group exponentiations (point_mul),
                            group multiplications (point_add), and hash calls
                            (H1 -> G, H2 -> Z_q, H3 -> bitstring) per phase,
                            obtained by transparently wrapping the primitives
                            that each protocol module imported. The real
                            protocol code is what runs and what is counted;
                            nothing is reimplemented here.

Network model
-------------
Single-process simulation. There is no real socket I/O; instead each
protocol phase is annotated with how many sequential *interaction rounds* it
costs, and we add (rounds x delay) to that phase's wall-clock time. This
cleanly separates compute cost (real, measured) from communication cost
(modelled, tunable) and is what makes the delay sweep meaningful: Icy-DVRF
spends TWO interactive request rounds (PartialEval, PartialProofGen) where
DVRFwCP spends THREE (PartialEval plus a 2-round Augmented Secure-DKG inside
PartialProofGen). Preprocess is offline and costs no request round. Each
+1 ms/round of delay therefore widens the absolute latency gap by
(wCP_rounds - Icy_rounds) ms; whether the speedup *ratio* grows depends on
how large compute is relative to that round difference.

The round attribution per phase (beyond the one-time DistKeyGen, which both
pay once and which we report separately):

  Phase             Icy-DVRF rounds   DVRFwCP rounds
  Preprocess              0 (offline)       -          (publish ahead of time)
  PartialEval             1                 1          (broadcast gamma_i,...)
  EvalCombine             -                 0          (local to combiner)
  PartialProofGen         1                 2          (Icy: broadcast z_i;
                                                        wCP: Aug-DKG = 2 rounds)
  Combine/ProofCombine    0                 0          (local to combiner)
  Verify                  0                 0          (local / on-chain)
  -------------------------------------------------------
  Per-request total       2                 3

These match Table I of the Icy-DVRF paper: "Interactions: 1 round" vs
"2 round" counts the intermediate proof-generation interaction only
(Icy's single PartialProofGen broadcast vs wCP's 2-round Augmented DKG);
adding the shared PartialEval broadcast gives the 2-vs-3 totals above.
DistKeyGen is excluded from both as a one-time setup.

Usage
-----
  python -m benchmarks.bench                         # defaults
  python -m benchmarks.bench --iters 20 --network-delay-ms 120
  python -m benchmarks.bench --committees 8,16,32 --threshold-frac 0.5
  python -m benchmarks.bench --delay-sweep 0,20,60,120,250 --n 16 --t 8
  python -m benchmarks.bench --json results.json      # also dump raw numbers

All op-count formulas from Table I of the Icy-DVRF paper are reported
alongside the measured counts for cross-checking. Mismatches are shown as
informational deltas; per request, the PartialProofGen/Combine rows are
reported only (never asserted as failures), since the paper's formulas fold
in book-keeping that an executable single-process simulation accounts for
differently.
"""

from __future__ import annotations

import argparse
import json
import datetime
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

# ===========================================================================
# Progress tracker
# ===========================================================================

class Progress:
    """Tracks benchmark progress and prints heartbeat lines every 30 seconds.

    The total work is expressed as a number of *iterations* across both
    protocols.  Each call to tick() records that one full iteration of one
    protocol just completed and prints a status line if 30 seconds have
    elapsed since the last one (or if force=True).

    Output format (to stderr so it does not pollute captured stdout):
      [  42s elapsed |  58s ETA |  42%]  Icy-DVRF iter 5/10
    """

    HEARTBEAT_S: float = 30.0

    def __init__(self, total_iters: int, label: str = "") -> None:
        self.total = total_iters      # total iterations across both protocols
        self.done = 0                 # iterations completed so far
        self.label = label
        self._start = time.perf_counter()
        # Subtract HEARTBEAT_S so the very first tick prints immediately.
        self._last_print = self._start - self.HEARTBEAT_S

    def tick(self, current_label: str = "", force: bool = False) -> None:
        """Record one completed iteration; maybe print a heartbeat line."""
        self.done += 1
        now = time.perf_counter()
        if force or (now - self._last_print) >= self.HEARTBEAT_S:
            self._print_status(current_label, now)
            self._last_print = now

    def _print_status(self, current_label: str, now: float) -> None:
        elapsed = now - self._start
        pct = (self.done / self.total * 100) if self.total > 0 else 0.0
        if self.done > 0:
            rate = elapsed / self.done          # seconds per iteration
            remaining = rate * (self.total - self.done)
            eta_str = f"{remaining:5.0f}s ETA"
        else:
            eta_str = "  ETA unknown"
        tag = f"  {current_label}" if current_label else ""
        print(
            f"  [{elapsed:5.0f}s elapsed | {eta_str} | {pct:4.1f}%]{tag}",
            file=sys.stderr, flush=True,
        )

    def finish(self, total_elapsed_s: float) -> None:
        """Print a final done line with the wall-clock total."""
        print(
            f"  [done — {total_elapsed_s:.1f}s total wall-clock, "
            f"{self.total} iterations across both protocols]",
            file=sys.stderr, flush=True,
        )


# The two protocols under test and the shared primitive module.
from src import primitives
from src import icy_dvrf
from src import dvrf_wcp


# ===========================================================================
# Operation counter
# ===========================================================================

@dataclass
class OpCounts:
    """Tally of primitive operations within a measured region."""
    exp: int = 0      # point_mul  : group exponentiations
    mul: int = 0      # point_add  : group multiplications
    h1: int = 0       # H1         : hash-to-G1
    h2: int = 0       # H2         : hash-to-Z_q
    h3: int = 0       # H3         : hash-to-bitstring

    def __add__(self, other: "OpCounts") -> "OpCounts":
        return OpCounts(
            self.exp + other.exp, self.mul + other.mul,
            self.h1 + other.h1, self.h2 + other.h2, self.h3 + other.h3,
        )

    @property
    def hashes(self) -> int:
        return self.h1 + self.h2 + self.h3


# Modules whose imported primitive names we wrap. Each protocol module did
# `from src.primitives import point_mul, point_add, H1, H2, H3, ...`, binding
# those functions into its OWN namespace. We rebind the names on each module
# so we count exactly that module's calls. frost_dkg / secure_dkg are wrapped
# too so DistKeyGen costs are attributed correctly.
_WRAPPED_MODULES = [icy_dvrf, dvrf_wcp, primitives]
try:
    from src import frost_dkg, secure_dkg
    _WRAPPED_MODULES += [frost_dkg, secure_dkg]
except Exception:  # pragma: no cover
    pass

# Original references, captured once.
_ORIG = {
    "point_mul": primitives.point_mul,
    "point_add": primitives.point_add,
    "H1": primitives.H1,
    "H2": primitives.H2,
    "H3": primitives.H3,
}


class _Counter:
    """Active op tally; primitive wrappers increment the live instance."""
    active: Optional[OpCounts] = None


def _make_wrapper(name: str, fn: Callable, field_name: str) -> Callable:
    def wrapper(*args, **kwargs):
        c = _Counter.active
        if c is not None:
            setattr(c, field_name, getattr(c, field_name) + 1)
        return fn(*args, **kwargs)
    wrapper.__name__ = getattr(fn, "__name__", name)
    return wrapper


def _install_counting_primitives() -> None:
    """Rebind primitive names to counting wrappers on every wrapped module."""
    wrappers = {
        "point_mul": _make_wrapper("point_mul", _ORIG["point_mul"], "exp"),
        "point_add": _make_wrapper("point_add", _ORIG["point_add"], "mul"),
        "H1": _make_wrapper("H1", _ORIG["H1"], "h1"),
        "H2": _make_wrapper("H2", _ORIG["H2"], "h2"),
        "H3": _make_wrapper("H3", _ORIG["H3"], "h3"),
    }
    for mod in _WRAPPED_MODULES:
        for name, wrapped in wrappers.items():
            if hasattr(mod, name):
                setattr(mod, name, wrapped)


def _restore_primitives() -> None:
    """Restore the original primitive bindings on every wrapped module."""
    for mod in _WRAPPED_MODULES:
        for name, orig in _ORIG.items():
            if hasattr(mod, name):
                setattr(mod, name, orig)


@contextmanager
def count_ops(into: OpCounts):
    """Count primitive ops performed inside the block, accumulating into `into`."""
    prev = _Counter.active
    _Counter.active = into
    try:
        yield into
    finally:
        _Counter.active = prev


# ===========================================================================
# Timing helper
# ===========================================================================

def _time_once(fn: Callable) -> Tuple[float, object]:
    """Run fn() once, return (elapsed_seconds, return_value)."""
    t0 = time.perf_counter()
    result = fn()
    t1 = time.perf_counter()
    return (t1 - t0), result


@dataclass
class PhaseStat:
    """Aggregated measurements for one phase across iterations."""
    name: str
    rounds: int                       # interaction rounds this phase costs
    times_ms: List[float] = field(default_factory=list)  # compute-only, per iter
    ops: OpCounts = field(default_factory=OpCounts)       # from a single iter

    def compute_mean_ms(self) -> float:
        return statistics.mean(self.times_ms) if self.times_ms else 0.0

    def compute_median_ms(self) -> float:
        return statistics.median(self.times_ms) if self.times_ms else 0.0

    def compute_stdev_ms(self) -> float:
        return statistics.stdev(self.times_ms) if len(self.times_ms) > 1 else 0.0

    def total_mean_ms(self, delay_ms: float) -> float:
        """Compute time + modelled network cost (rounds x per-round delay)."""
        return self.compute_mean_ms() + self.rounds * delay_ms


# ===========================================================================
# Per-phase runners — call the REAL driver functions, phase by phase
# ===========================================================================

ALPHA = b"benchmark input message for DVRF head-to-head"

# Each published CommitmentPair is (D, E) = two G1 points.
# On BLS12-381 an uncompressed G1 point is 96 bytes (48-byte x + 48-byte y).
# Compressed would be 48 bytes; we use uncompressed (as point_to_bytes does).
_G1_POINT_BYTES = 96
_COMMITMENT_PAIR_BYTES = 2 * _G1_POINT_BYTES   # 192 bytes per (D, E) pair

def _preprocess_size_bytes(n: int, Omega: int) -> int:
    """Bytes occupied by the full published commitment list across all n parties.

    Each party publishes Omega CommitmentPairs; each pair is 2 uncompressed
    G1 points = 192 bytes.  Total = n * Omega * 192.
    """
    return n * Omega * _COMMITMENT_PAIR_BYTES

def _fmt_bytes(b: int) -> str:
    """Human-readable byte count."""
    if b < 1024:
        return f"{b} B"
    elif b < 1024 ** 2:
        return f"{b / 1024:.1f} KB"
    else:
        return f"{b / 1024**2:.2f} MB"


# ---------------------------------------------------------------------------
# Communication cost accounting
# ---------------------------------------------------------------------------
#
# Sizes on BLS12-381 (uncompressed G1 as used by point_to_bytes):
#   G1 point : 96 bytes  (48-byte x + 48-byte y)
#   Zq scalar: 32 bytes  (256-bit field element)
#
# Icy-DVRF PartialEval (Round 1 of 2, per prover to combiner):
#   gamma_i : 1 G1 = 96 B
#   pi_i    : 2 Zq = 64 B   (the DLEQ proof (c, z))
#   D_bar_i : 1 G1 = 96 B
#   E_bar_i : 1 G1 = 96 B
#   Per party: 3G + 2Zq = 352 B    Total: theta x 352 B
#
# Icy-DVRF PartialProofGen (Round 2 of 2, per prover to combiner):
#   z_i : 1 Zq = 32 B
#   c   : 1 Zq = 32 B
#   Per party: 2Zq = 64 B           Total: theta x 64 B
#
# DVRFwCP PartialEval (Round 1 of 3, per prover to combiner):
#   gamma_i : 1 G1 = 96 B
#   pi_i    : 2 Zq = 64 B
#   Per party: 1G + 2Zq = 160 B    Total: n x 160 B
#
# DVRFwCP PartialProofGen (Rounds 2+3, Augmented Secure-DKG among theta parties):
#   DKG Round 1 public broadcast per party:
#     g-Feldman commits : t x 96 B
#     h-Feldman commits : t x 96 B  => 2t G1
#   DKG Round 1 private shares (peer-to-peer):
#     (theta-1) x 32 B per party    => the O(theta^2) term
#   DKG Round 2 augmented broadcast:
#     h-commits : t x 96 B          => t G1
#   Partial proof share to combiner:
#     c, s_i : 2 x 32 B             => 2 Zq
#   Per party: 3t*96 + (theta-1)*32 + 64 = 288t + 32*theta + 32 B
#   Total: theta x (288t + 32*theta + 32) B  -- O(theta^2 * t)

_G1_B = 96    # bytes per uncompressed G1 point
_ZQ_B = 32    # bytes per Zq scalar


def _comm_icy(theta: int) -> dict:
    """Per-party and total bytes for Icy-DVRF post-setup rounds."""
    pe_per  = 3 * _G1_B + 2 * _ZQ_B   # 352 B
    ppg_per = 2 * _ZQ_B                # 64 B
    return {
        "PartialEval": {
            "formula":     f"3G + 2Zq = {pe_per} B/party",
            "per_party_B": pe_per,
            "total_B":     theta * pe_per,
            "note":        f"{theta} parties x {pe_per} B",
        },
        "PartialProofGen": {
            "formula":     f"2Zq = {ppg_per} B/party",
            "per_party_B": ppg_per,
            "total_B":     theta * ppg_per,
            "note":        f"{theta} parties x {ppg_per} B",
        },
        "total_B": theta * pe_per + theta * ppg_per,
    }


def _comm_wcp(n: int, t: int, theta: int) -> dict:
    """Per-party and total bytes for DVRFwCP post-setup rounds."""
    # PartialEval: n parties, 1G + 2Zq each
    pe_per = 1 * _G1_B + 2 * _ZQ_B    # 160 B
    pe_tot = n * pe_per

    # PartialProofGen: Augmented Secure-DKG among theta parties
    ppg_pub_per   = 3 * t * _G1_B                  # 3t G1 commitments
    ppg_priv_per  = (theta - 1) * _ZQ_B            # peer-to-peer scalar shares
    ppg_proof_per = 2 * _ZQ_B                      # (c, s_i) to combiner
    ppg_per       = ppg_pub_per + ppg_priv_per + ppg_proof_per
    ppg_tot       = theta * ppg_per

    return {
        "PartialEval": {
            "formula":     f"1G + 2Zq = {pe_per} B/party",
            "per_party_B": pe_per,
            "total_B":     pe_tot,
            "note":        f"{n} parties x {pe_per} B",
        },
        "PartialProofGen": {
            "formula":     (f"3t*G + (theta-1)*Zq + 2Zq "
                            f"= {ppg_pub_per}+{ppg_priv_per}+{ppg_proof_per}"
                            f" = {ppg_per} B/party"),
            "per_party_B": ppg_per,
            "total_B":     ppg_tot,
            "breakdown": {
                "public_commits_B":  theta * ppg_pub_per,
                "private_shares_B":  theta * ppg_priv_per,
                "proof_shares_B":    theta * ppg_proof_per,
            },
            "note": f"{theta} parties x {ppg_per} B  (O(theta^2 t) total)",
        },
        "total_B": pe_tot + ppg_tot,
    }


def _print_comm_block(n: int, t: int, theta: int) -> None:
    """Print the post-setup inter-party communication cost table."""
    icy = _comm_icy(theta)
    wcp = _comm_wcp(n, t, theta)

    print(f"\n  {chr(8212)*68}")
    print(f"  POST-SETUP COMMUNICATION COST  (theta={theta} provers, n={n}, t={t})")
    print(f"  {chr(8212)*68}")
    print(f"  Data exchanged between parties after setup is complete,")
    print(f"  up to but not including Combine / ProofCombine.")
    print()

    W = 22
    print(f"    {'Round':<20} {'Icy-DVRF':>{W}} {'DVRFwCP':>{W}}")
    print(f"    {'':<20} {'(Table II: 3G+2Zq / 2Zq)':>{W}} {'(Table II: 1G+2Zq / 2tG+2Zq)':>{W}}")
    print(f"    {chr(8212)*66}")

    for phase in ("PartialEval", "PartialProofGen"):
        ic = icy[phase]
        wc = wcp[phase]
        print(f"    {phase:<20} {_fmt_bytes(ic['total_B']):>{W}} {_fmt_bytes(wc['total_B']):>{W}}")
        print(f"      {'per party':<18} {_fmt_bytes(ic['per_party_B']):>{W}} {_fmt_bytes(wc['per_party_B']):>{W}}")
        print(f"      {'formula (Icy)':<18} {ic['formula']}")
        print(f"      {'formula (wCP)':<18} {wc['formula']}")
        if "breakdown" in wc:
            bd = wc["breakdown"]
            print(f"      {'breakdown (wCP)':<18} "
                  f"pub commits {_fmt_bytes(bd['public_commits_B'])}, "
                  f"priv shares {_fmt_bytes(bd['private_shares_B'])}, "
                  f"proof shares {_fmt_bytes(bd['proof_shares_B'])}")
        print()

    print(f"    {'TOTAL':<20} {_fmt_bytes(icy['total_B']):>{W}} {_fmt_bytes(wcp['total_B']):>{W}}")
    if icy["total_B"] > 0:
        ratio = wcp["total_B"] / icy["total_B"]
        print(f"\n    DVRFwCP sends {ratio:.1f}x more data than Icy-DVRF across both rounds.")
        print(f"    The gap is driven by PartialProofGen: DVRFwCP runs Augmented")
        print(f"    Secure-DKG (O(theta^2 t) bytes) vs Icy-DVRF broadcasting one")
        print(f"    scalar pair per party (O(theta) bytes).")


def _run_icy_phases(n: int, t: int, iters: int, Omega: int = 1, j: int = 1,
                    progress: Optional["Progress"] = None,
                    ) -> Dict[str, PhaseStat]:
    """Measure each Icy-DVRF phase `iters` times; capture op-counts once."""
    S = list(range(1, t + 1))
    B = list(S)

    phases = {
        "DistKeyGen":      PhaseStat("DistKeyGen", rounds=2),   # FROST DKG: 2 rounds (one-time)
        # Preprocess is performed OFFLINE, ahead of and decoupled from any
        # request ("participants can generate and publish nonces at their
        # convenience" - Icy-DVRF paper). It therefore costs ZERO per-request
        # interactive rounds; its compute is reported but excluded from
        # request latency, exactly as the paper frames its advantage.
        "Preprocess":      PhaseStat("Preprocess", rounds=0),
        "PartialEval":     PhaseStat("PartialEval", rounds=1),
        "PartialProofGen": PhaseStat("PartialProofGen", rounds=1),
        "Combine":         PhaseStat("Combine", rounds=0),
        "Verify":          PhaseStat("Verify", rounds=0),
    }

    iter_totals_ms: List[float] = []  # sum of all-phase compute per iteration

    for it in range(iters):
        capture = (it == 0)  # count ops on the first iteration only
        _iter_start = time.perf_counter()

        # --- DistKeyGen ---
        def f_dkg():
            return icy_dvrf.dist_key_gen(n, t)
        if capture:
            with count_ops(phases["DistKeyGen"].ops):
                dt, parties = _time_once(f_dkg)
        else:
            dt, parties = _time_once(f_dkg)
        phases["DistKeyGen"].times_ms.append(dt * 1e3)

        # --- Preprocess ---
        def f_pre():
            return icy_dvrf.preprocess(parties, Omega)
        if capture:
            with count_ops(phases["Preprocess"].ops):
                dt, published = _time_once(f_pre)
        else:
            dt, published = _time_once(f_pre)
        phases["Preprocess"].times_ms.append(dt * 1e3)

        # --- PartialEval ---
        def f_pe():
            return icy_dvrf.partial_eval_round(ALPHA, j, B, parties)
        if capture:
            with count_ops(phases["PartialEval"].ops):
                dt, partial_evals = _time_once(f_pe)
        else:
            dt, partial_evals = _time_once(f_pe)
        phases["PartialEval"].times_ms.append(dt * 1e3)

        # --- PartialProofGen ---
        def f_ppg():
            return icy_dvrf.partial_proof_gen_round(
                ALPHA, j, B, S, parties, partial_evals, published)
        if capture:
            with count_ops(phases["PartialProofGen"].ops):
                dt, (partial_proofs, _gamma) = _time_once(f_ppg)
        else:
            dt, (partial_proofs, _gamma) = _time_once(f_ppg)
        phases["PartialProofGen"].times_ms.append(dt * 1e3)

        # --- Combine ---
        Y = parties[0].Y
        def f_comb():
            return icy_dvrf.combine(ALPHA, B, S, j, Y, parties,
                                    partial_evals, partial_proofs, published)
        if capture:
            with count_ops(phases["Combine"].ops):
                dt, output = _time_once(f_comb)
        else:
            dt, output = _time_once(f_comb)
        phases["Combine"].times_ms.append(dt * 1e3)

        # --- Verify ---
        def f_ver():
            return icy_dvrf.verify(ALPHA, Y, output)
        if capture:
            with count_ops(phases["Verify"].ops):
                dt, ok = _time_once(f_ver)
        else:
            dt, ok = _time_once(f_ver)
        phases["Verify"].times_ms.append(dt * 1e3)
        assert ok, "Icy-DVRF self-verify failed during benchmark"

        # Record per-iteration totals.
        # "full"      = all phases including DKG + Preprocess
        # "post_setup"= only the phases that run per request
        iter_ms = (time.perf_counter() - _iter_start) * 1e3
        iter_totals_ms.append(iter_ms)
        post_setup_ms = (
            phases["PartialEval"].times_ms[-1]
            + phases["PartialProofGen"].times_ms[-1]
            + phases["Combine"].times_ms[-1]
            + phases["Verify"].times_ms[-1]
        )
        if "_iter_post_setup_ms" not in phases:
            phases["_iter_post_setup_ms"] = []           # type: ignore[assignment]
        phases["_iter_post_setup_ms"].append(post_setup_ms)  # type: ignore[index]
        if progress is not None:
            progress.tick(
                f"Icy-DVRF iter {it + 1}/{iters}  "
                f"(full {iter_ms:.0f} ms | post-setup {post_setup_ms:.0f} ms)"
            )

    # Attach per-iteration totals to the phases dict as a special entry so
    # the caller can print them.
    phases["_iter_totals_ms"] = iter_totals_ms   # type: ignore[assignment]
    return phases


def _run_wcp_phases(n: int, t: int, iters: int,
                    progress: Optional["Progress"] = None,
                    ) -> Dict[str, PhaseStat]:
    """Measure each DVRFwCP phase `iters` times; capture op-counts once."""
    phases = {
        "DistKeyGen":      PhaseStat("DistKeyGen", rounds=1),   # Secure-DKG: 1 round (one-time)
        "PartialEval":     PhaseStat("PartialEval", rounds=1),
        "EvalCombine":     PhaseStat("EvalCombine", rounds=0),
        "PartialProofGen": PhaseStat("PartialProofGen", rounds=2),  # Augmented Secure-DKG
        "ProofCombine":    PhaseStat("ProofCombine", rounds=0),
        "Verify":          PhaseStat("Verify", rounds=0),
    }

    iter_totals_ms: List[float] = []

    for it in range(iters):
        capture = (it == 0)
        _iter_start = time.perf_counter()

        # --- DistKeyGen ---
        def f_dkg():
            return dvrf_wcp.dist_key_gen(n, t)
        if capture:
            with count_ops(phases["DistKeyGen"].ops):
                dt, parties = _time_once(f_dkg)
        else:
            dt, parties = _time_once(f_dkg)
        phases["DistKeyGen"].times_ms.append(dt * 1e3)

        # --- PartialEval (all n parties) ---
        def f_pe():
            return [dvrf_wcp.partial_eval(ALPHA, p) for p in parties]
        if capture:
            with count_ops(phases["PartialEval"].ops):
                dt, partial_evals = _time_once(f_pe)
        else:
            dt, partial_evals = _time_once(f_pe)
        phases["PartialEval"].times_ms.append(dt * 1e3)

        # --- EvalCombine ---
        def f_ec():
            return dvrf_wcp.eval_combine(ALPHA, partial_evals, parties, t)
        if capture:
            with count_ops(phases["EvalCombine"].ops):
                dt, (gamma, qualified) = _time_once(f_ec)
        else:
            dt, (gamma, qualified) = _time_once(f_ec)
        phases["EvalCombine"].times_ms.append(dt * 1e3)

        # --- PartialProofGen (runs Augmented Secure-DKG) ---
        def f_ppg():
            return dvrf_wcp.partial_proof_gen(ALPHA, gamma, parties, qualified, t)
        if capture:
            with count_ops(phases["PartialProofGen"].ops):
                dt, (partial_proofs, eph_parties) = _time_once(f_ppg)
        else:
            dt, (partial_proofs, eph_parties) = _time_once(f_ppg)
        phases["PartialProofGen"].times_ms.append(dt * 1e3)

        # --- ProofCombine ---
        def f_pc():
            return dvrf_wcp.proof_combine(ALPHA, gamma, partial_proofs,
                                          parties, eph_parties, qualified, t)
        if capture:
            with count_ops(phases["ProofCombine"].ops):
                dt, output = _time_once(f_pc)
        else:
            dt, output = _time_once(f_pc)
        phases["ProofCombine"].times_ms.append(dt * 1e3)

        # --- Verify ---
        Y = parties[0].Y
        def f_ver():
            return dvrf_wcp.verify(ALPHA, Y, output)
        if capture:
            with count_ops(phases["Verify"].ops):
                dt, ok = _time_once(f_ver)
        else:
            dt, ok = _time_once(f_ver)
        phases["Verify"].times_ms.append(dt * 1e3)
        assert ok, "DVRFwCP self-verify failed during benchmark"

        iter_ms = (time.perf_counter() - _iter_start) * 1e3
        iter_totals_ms.append(iter_ms)
        post_setup_ms = (
            phases["PartialEval"].times_ms[-1]
            + phases["EvalCombine"].times_ms[-1]
            + phases["PartialProofGen"].times_ms[-1]
            + phases["ProofCombine"].times_ms[-1]
            + phases["Verify"].times_ms[-1]
        )
        if "_iter_post_setup_ms" not in phases:
            phases["_iter_post_setup_ms"] = []           # type: ignore[assignment]
        phases["_iter_post_setup_ms"].append(post_setup_ms)  # type: ignore[index]
        if progress is not None:
            progress.tick(
                f"DVRFwCP iter {it + 1}/{iters}  "
                f"(full {iter_ms:.0f} ms | post-setup {post_setup_ms:.0f} ms)"
            )

    phases["_iter_totals_ms"] = iter_totals_ms   # type: ignore[assignment]
    return phases


# ===========================================================================
# Table I formulas (Icy-DVRF paper) - for informational cross-check only
# ===========================================================================

def _icy_formulas(n: int, t: int, Omega: int) -> Dict[str, str]:
    return {
        "DistKeyGen":      f"{n*t + 3*n - 1} exp, {n*t + n - t - 1} mul, {n} hash->Zq",
        "Preprocess":      f"{2*Omega} exp",
        "PartialEval":     "5 exp, 1 hash->G, 1 hash->Zq   (per party)",
        "PartialProofGen": f"{3*t} exp, {3*t - 3} mul, 1 hash->Zq",
        "Combine":         f"{9*t} exp, {8*t - 3} mul, 1 hash->bits, {t + 2} hash->Zq",
        "Verify":          "4 exp, 2 mul, 1 hash->G, 2 hash->Zq, 1 hash->bits",
    }


def _wcp_formulas(n: int, t: int) -> Dict[str, str]:
    return {
        "DistKeyGen":      f"{2*n*t + 3*n + 2*t} exp, {2*n*t + t - 1} mul",
        "PartialEval":     "3 exp, 1 hash->G, 1 hash->Zq   (per party)",
        "EvalCombine":     f"{5*t} exp, {3*t - 1} mul, 1 hash->Zq",
        "PartialProofGen": f"{3*n*t + 4*n + 3*t} exp, {3*n*t + t - 2} mul, 1 hash->Zq",
        "ProofCombine":    f"{6*t} exp, {2*t} mul, 1 hash->bits",
        "Verify":          "4 exp, 2 mul, 1 hash->G, 2 hash->Zq, 1 hash->bits",
    }


# ===========================================================================
# Reporting
# ===========================================================================

def _fmt_ops(o: OpCounts) -> str:
    parts = []
    if o.exp: parts.append(f"{o.exp} exp")
    if o.mul: parts.append(f"{o.mul} mul")
    if o.h1:  parts.append(f"{o.h1} H1")
    if o.h2:  parts.append(f"{o.h2} H2")
    if o.h3:  parts.append(f"{o.h3} H3")
    return ", ".join(parts) if parts else "-"


def _print_protocol_block(title: str, phases: Dict[str, PhaseStat],
                          formulas: Dict[str, str], delay_ms: float) -> None:
    print(f"\n  {title}")
    print(f"  {'-' * (len(title))}")
    header = f"    {'Phase':<17}{'rounds':>7}{'compute ms':>13}{'+net ms':>11}   measured ops"
    print(header)
    print("    " + "-" * (len(header) - 4))
    for name, ps in phases.items():
        if name.startswith("_"):
            continue
        comp = ps.compute_mean_ms()
        tot = ps.total_mean_ms(delay_ms)
        print(f"    {name:<17}{ps.rounds:>7}{comp:>13.3f}{tot:>11.1f}   {_fmt_ops(ps.ops)}")
    # formula cross-check
    print(f"\n    Table I formula reference (informational):")
    for name, ps in phases.items():
        if name.startswith("_"):
            continue
        f = formulas.get(name, "-")
        print(f"      {name:<17} {f}")


def _summary_totals(phases: Dict[str, PhaseStat], delay_ms: float,
                    offline: Tuple[str, ...] = ("DistKeyGen", "Preprocess"),
                    ) -> Tuple[float, float, int, OpCounts]:
    """Return per-request (compute_ms, total_ms_with_net, rounds, summed ops).

    Phases named in `offline` are excluded: DistKeyGen is one-time setup and
    Preprocess is performed ahead of time, decoupled from the request.
    """
    comp = 0.0
    tot = 0.0
    rounds = 0
    ops = OpCounts()
    for name, ps in phases.items():
        if name.startswith("_") or name in offline:
            continue
        comp += ps.compute_mean_ms()
        tot += ps.total_mean_ms(delay_ms)
        rounds += ps.rounds
        ops = ops + ps.ops
    return comp, tot, rounds, ops


# ===========================================================================
# Main scenarios
# ===========================================================================

def run_headtohead(n: int, t: int, iters: int, delay_ms: float,
                   Omega: int = 1, quiet: bool = False,
                   suppress_progress: bool = False) -> dict:
    """Run both protocols at one (n, t) and print the per-phase comparison."""
    bench_start = time.perf_counter()
    if not suppress_progress:
        prog: Optional[Progress] = Progress(total_iters=iters * 2)
        print(f"  Running {iters} iterations x 2 protocols "
              f"({iters * 2} total) — heartbeat every 30 s ...",
              file=sys.stderr, flush=True)
    else:
        prog = None

    _install_counting_primitives()
    try:
        icy = _run_icy_phases(n, t, iters, Omega=Omega, progress=prog)
        wcp = _run_wcp_phases(n, t, iters, progress=prog)
    finally:
        _restore_primitives()

    bench_elapsed = time.perf_counter() - bench_start
    if prog is not None:
        prog.finish(bench_elapsed)

    if not quiet:
        print(f"\n{'='*72}")
        print(f"  HEAD-TO-HEAD  n={n}, t={t}, iters={iters}, "
              f"network-delay={delay_ms:g} ms/round, Omega={Omega}")
        print(f"{'='*72}")
        _print_protocol_block("Icy-DVRF", icy, _icy_formulas(n, t, Omega), delay_ms)
        _print_protocol_block("DVRFwCP", wcp, _wcp_formulas(n, t), delay_ms)

        # ---------------------------------------------------------------
        # Per-iteration run time table (two flavours per protocol)
        # ---------------------------------------------------------------
        icy_full   = icy.get("_iter_totals_ms", [])
        icy_post   = icy.get("_iter_post_setup_ms", [])
        wcp_full   = wcp.get("_iter_totals_ms", [])
        wcp_post   = wcp.get("_iter_post_setup_ms", [])

        if icy_full or wcp_full:
            print(f"\n  Per-iteration run time  (compute only, ms)")
            print(f"  {'─'*74}")
            print(f"    {'':>4}  "
                  f"{'── Icy-DVRF ──────────────':^28}  "
                  f"{'── DVRFwCP ──────────────':^28}")
            print(f"    {'iter':>4}  "
                  f"{'full (all phases)':>20}  {'post-setup':>16}  "
                  f"{'full (all phases)':>20}  {'post-setup':>16}")
            print(f"    " + "─" * 78)
            max_it = max(len(icy_full), len(wcp_full))
            for k in range(max_it):
                def _v(lst, k): return f"{lst[k]:>20.1f}" if k < len(lst) else f"{'n/a':>20}"
                def _vp(lst, k): return f"{lst[k]:>16.1f}" if k < len(lst) else f"{'n/a':>16}"
                print(f"    {k+1:>4}  {_v(icy_full,k)}  {_vp(icy_post,k)}  "
                      f"{_v(wcp_full,k)}  {_vp(wcp_post,k)}")
            # mean row
            def _mean_fmt(lst, w):
                return f"{statistics.mean(lst):{w}.1f}" if lst else f"{'n/a':>{w}}"
            print(f"    {'mean':>4}  "
                  f"{_mean_fmt(icy_full,20)}  {_mean_fmt(icy_post,16)}  "
                  f"{_mean_fmt(wcp_full,20)}  {_mean_fmt(wcp_post,16)}")
            print(f"\n    'full' includes DistKeyGen + Preprocess (setup phases).")
            print(f"    'post-setup' is what you pay per request after setup is done.")
        print(f"\n  Total wall-clock: {bench_elapsed:.1f}s")

        # ---------------------------------------------------------------
        # Preprocess: time, space, and amortised cost
        # ---------------------------------------------------------------
        pre_ms   = icy["Preprocess"].compute_mean_ms()
        pre_size = _preprocess_size_bytes(n, Omega)
        amort_ms = pre_ms / Omega          # per-request share of Preprocess
        print(f"\n  {'─'*68}")
        print(f"  Icy-DVRF Preprocess (Omega={Omega})")
        print(f"  {'─'*68}")
        print(f"    Wall-clock (mean)  : {pre_ms:.2f} ms  "
              f"({_fmt_ops(icy['Preprocess'].ops)})")
        print(f"    Storage footprint  : {_fmt_bytes(pre_size)}  "
              f"({n} parties × {Omega} pairs × {_COMMITMENT_PAIR_BYTES} B/pair)")
        print(f"    Amortised per req  : {amort_ms:.3f} ms/request  "
              f"(batch of {Omega} requests shares this cost)")
        print(f"    Note: DVRFwCP has no Preprocess; its PartialProofGen")
        print(f"    runs Augmented Secure-DKG freshly each request instead.")

        # Communication cost block
        _print_comm_block(n, t, t)   # theta = t (prover set = first t parties)

        # Totals excluding one-time DistKeyGen and offline Preprocess.
        ic_comp, ic_tot, ic_rounds, ic_ops = _summary_totals(icy, delay_ms)
        wc_comp, wc_tot, wc_rounds, wc_ops = _summary_totals(wcp, delay_ms)
        print(f"\n  {'='*68}")
        print(f"  PER-REQUEST TOTALS (excl. one-time DistKeyGen & offline Preprocess)")
        print(f"  {'-'*68}")
        print(f"    {'':<14}{'rounds':>8}{'compute ms':>14}{'total ms':>12}"
              f"{'exp':>8}{'mul':>8}")
        print(f"    {'Icy-DVRF':<14}{ic_rounds:>8}{ic_comp:>14.3f}{ic_tot:>12.1f}"
              f"{ic_ops.exp:>8}{ic_ops.mul:>8}")
        print(f"    {'DVRFwCP':<14}{wc_rounds:>8}{wc_comp:>14.3f}{wc_tot:>12.1f}"
              f"{wc_ops.exp:>8}{wc_ops.mul:>8}")

        if wc_tot > 0:
            speedup = wc_tot / ic_tot if ic_tot > 0 else float("inf")
            print(f"\n    Icy-DVRF per-request latency is {speedup:.2f}x "
                  f"{'faster' if speedup>=1 else 'slower'} than DVRFwCP "
                  f"at {delay_ms:g} ms/round "
                  f"(Icy {ic_rounds} request rounds vs wCP {wc_rounds}).")

    def pack(phases):
        d = {
            name: {
                "rounds": ps.rounds,
                "compute_ms_mean": ps.compute_mean_ms(),
                "compute_ms_median": ps.compute_median_ms(),
                "compute_ms_stdev": ps.compute_stdev_ms(),
                "total_ms_with_net": ps.total_mean_ms(delay_ms),
                "ops": asdict(ps.ops),
            } for name, ps in phases.items() if not name.startswith("_")
        }
        d["_iter_totals_ms"]      = phases.get("_iter_totals_ms", [])
        d["_iter_post_setup_ms"]  = phases.get("_iter_post_setup_ms", [])
        d["_bench_elapsed_s"]     = bench_elapsed
        return d

    comm = {
        "icy": _comm_icy(t),
        "wcp": _comm_wcp(n, t, t),
    }
    return {"n": n, "t": t, "iters": iters, "delay_ms": delay_ms,
            "Omega": Omega, "icy": pack(icy), "wcp": pack(wcp),
            "comm_cost": comm}


def run_committee_sweep(committees: List[int], thr_frac: float, iters: int,
                        delay_ms: float, Omega: int = 1) -> List[dict]:
    """Scaling vs committee size (FlexiRand Table 2/3 analog)."""
    print(f"\n{'#'*72}")
    print(f"#  COMMITTEE-SIZE SWEEP  (threshold = ceil({thr_frac:g} * n))")
    print(f"#  iters={iters}, network-delay={delay_ms:g} ms/round")
    print(f"{'#'*72}")
    rows = []
    results = []
    for n in committees:
        import math
        t = max(1, math.ceil(thr_frac * n))
        res = run_headtohead(n, t, iters, delay_ms, Omega=Omega, quiet=True, suppress_progress=True)
        results.append(res)
        icy = res["icy"]; wcp = res["wcp"]
        _OFF = ("DistKeyGen", "Preprocess")
        def tot(p):  # per-request total (exclude offline phases)
            return sum(v["total_ms_with_net"] for k, v in p.items()
                       if not k.startswith("_") and k not in _OFF)
        def comp(p):
            return sum(v["compute_ms_mean"] for k, v in p.items()
                       if not k.startswith("_") and k not in _OFF)
        rows.append((n, t, comp(icy), tot(icy), comp(wcp), tot(wcp)))

    print(f"\n  {'n':>4}{'t':>5} | {'Icy compute':>13}{'Icy total':>11} | "
          f"{'wCP compute':>13}{'wCP total':>11} | {'total speedup':>14}")
    print("  " + "-" * 80)
    for (n, t, ic, it, wc, wt) in rows:
        sp = wt / it if it > 0 else float("inf")
        print(f"  {n:>4}{t:>5} | {ic:>11.2f}ms{it:>9.1f}ms | "
              f"{wc:>11.2f}ms{wt:>9.1f}ms | {sp:>13.2f}x")
    print("\n  (compute = measured CPU only; total = compute + rounds x delay)")
    return results


def run_omega_sweep(omegas: List[int], n: int, t: int, iters: int,
                    delay_ms: float) -> List[dict]:
    """Show how Preprocess cost and storage scale with Omega (batch size).

    Measures Icy-DVRF at each Omega value; DVRFwCP is unaffected by Omega
    so it is measured once and shown as a reference column.
    Reports:
      - Preprocess wall-clock (absolute and amortised per request)
      - Published commitment storage
      - Post-setup per-request latency (should be constant — sanity check)
    """
    import math
    print(f"\n{'#'*72}")
    print(f"#  OMEGA (PREPROCESS BATCH SIZE) SWEEP  n={n}, t={t}, iters={iters}")
    print(f"#  network-delay={delay_ms:g} ms/round")
    print(f"{'#'*72}")

    # Measure DVRFwCP once (Omega has no effect on it).
    base_wcp = run_headtohead(n, t, iters, delay_ms, Omega=1, quiet=True, suppress_progress=True)
    wcp_post = base_wcp["wcp"].get("_iter_post_setup_ms", [])
    wcp_mean = statistics.mean(wcp_post) if wcp_post else 0.0

    print(f"\n  DVRFwCP post-setup mean: {wcp_mean:.2f} ms  (reference, Omega-independent)")
    print(f"\n  {'Omega':>7}  {'pre ms':>10}  {'amort ms/req':>14}  "
          f"{'storage':>12}  {'post-setup ms':>14}  {'speedup vs wCP':>16}")
    print(f"  " + "─" * 82)

    out = []
    for omega in omegas:
        res = run_headtohead(n, t, iters, delay_ms, Omega=omega, quiet=True, suppress_progress=True)
        icy = res["icy"]
        pre_ms   = icy["Preprocess"]["compute_ms_mean"]
        amort_ms = pre_ms / omega
        size_b   = _preprocess_size_bytes(n, omega)
        post_lst = icy.get("_iter_post_setup_ms", [])
        post_ms  = statistics.mean(post_lst) if post_lst else 0.0
        sp = wcp_mean / post_ms if post_ms > 0 else float("inf")
        print(f"  {omega:>7}  {pre_ms:>10.2f}  {amort_ms:>14.3f}  "
              f"{_fmt_bytes(size_b):>12}  {post_ms:>14.2f}  {sp:>15.2f}x")
        out.append({
            "Omega": omega, "preprocess_ms": pre_ms,
            "amortised_ms_per_req": amort_ms,
            "storage_bytes": size_b, "post_setup_ms": post_ms,
            "speedup_vs_wcp": sp,
        })
    print(f"\n  'amort ms/req' = Preprocess ms / Omega  (cost shared across batch).")
    print(f"  'post-setup ms' should be roughly constant — Omega only affects")
    print(f"  which nonce pair index j is used, not the per-request crypto cost.")
    return out


def run_delay_sweep(delays: List[float], n: int, t: int, iters: int,
                    Omega: int = 1) -> List[dict]:
    """Network-delay sensitivity at fixed (n, t)."""
    print(f"\n{'#'*72}")
    print(f"#  NETWORK-DELAY SWEEP  n={n}, t={t}, iters={iters}")
    print(f"{'#'*72}", flush=True)
    # Measure compute once (delay-independent), then re-derive totals per delay.
    # Print a progress line before and after the silent inner call so the user
    # knows work is happening despite the suppressed heartbeat.
    _ds_start = time.perf_counter()
    print(f"  [measuring base compute for delay sweep — {iters} iters x 2 protocols ...]",
          file=sys.stderr, flush=True)
    base = run_headtohead(n, t, iters, delay_ms=0.0, Omega=Omega, quiet=True)
    _ds_elapsed = time.perf_counter() - _ds_start
    print(f"  [base compute done in {_ds_elapsed:.1f}s — building delay table ...]",
          file=sys.stderr, flush=True)
    icy = base["icy"]; wcp = base["wcp"]

    def rounds(p):
        return sum(v["rounds"] for k, v in p.items()
                   if not k.startswith("_") and k not in ("DistKeyGen", "Preprocess"))
    def comp(p):
        return sum(v["compute_ms_mean"] for k, v in p.items()
                   if not k.startswith("_") and k not in ("DistKeyGen", "Preprocess"))

    icy_rounds, icy_comp = rounds(icy), comp(icy)
    wcp_rounds, wcp_comp = rounds(wcp), comp(wcp)

    print(f"\n  Per-request interactive rounds (excl. DistKeyGen): "
          f"Icy-DVRF={icy_rounds}, DVRFwCP={wcp_rounds}")
    print(f"\n  {'delay ms/round':>15} | {'Icy total ms':>14}{'wCP total ms':>14} | "
          f"{'speedup':>9}")
    print("  " + "-" * 62)
    out = []
    base_gap = None
    for d in delays:
        it = icy_comp + icy_rounds * d
        wt = wcp_comp + wcp_rounds * d
        sp = wt / it if it > 0 else float("inf")
        gap = wt - it
        if base_gap is None:
            base_gap = gap
        print(f"  {d:>15g} | {it:>14.1f}{wt:>14.1f} | {sp:>8.2f}x")
        out.append({"delay_ms": d, "icy_total_ms": it, "wcp_total_ms": wt,
                    "speedup": sp, "abs_gap_ms": gap})
    round_diff = wcp_rounds - icy_rounds
    print(f"\n  DVRFwCP runs {round_diff} more interactive round(s) per request than")
    print(f"  Icy-DVRF, so each +1 ms/round of delay widens the absolute latency")
    print(f"  gap by {round_diff} ms. Whether the *ratio* grows or shrinks depends on")
    print(f"  how large per-protocol compute is relative to that round difference;")
    print(f"  at this (n, t) compute dominates, so the ratio is roughly flat while")
    print(f"  the absolute gap still grows.")
    return out


# ===========================================================================
# CLI
# ===========================================================================

def _parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Head-to-head benchmark: Icy-DVRF vs DVRFwCP "
                    "(timings + operation counts).")
    p.add_argument("--n", type=int, default=7, help="number of parties (default 7)")
    p.add_argument("--t", type=int, default=4, help="threshold (default 4)")
    p.add_argument("--iters", type=int, default=10,
                   help="timing iterations per phase (default 10)")
    p.add_argument("--network-delay-ms", type=float, default=120.0,
                   help="artificial per-round network delay in ms "
                        "(default 120, matching FlexiRand)")
    p.add_argument("--omega", type=int, default=1,
                   help="Icy-DVRF Preprocess batch size Omega (default 1)")
    p.add_argument("--committees", type=str, default=None,
                   help="comma list of n values for a committee-size sweep, "
                        "e.g. 8,16,32,64")
    p.add_argument("--threshold-frac", type=float, default=0.5,
                   help="threshold as a fraction of n in committee sweep "
                        "(default 0.5)")
    p.add_argument("--delay-sweep", type=str, default=None,
                   help="comma list of per-round delays (ms) to sweep at fixed "
                        "(n,t), e.g. 0,20,60,120,250")
    p.add_argument("--omega-sweep", type=str, default=None,
                   help="comma list of Omega values to sweep at fixed (n,t), "
                        "e.g. 1,10,50,100,500  — shows how Preprocess cost "
                        "and storage scale with batch size")
    p.add_argument("--json", type=str, default=None,
                   help="write raw results to this JSON path")
    args = p.parse_args(argv)

    if args.t > args.n:
        p.error(f"threshold t={args.t} cannot exceed n={args.n}")

    # Timestamp recorded at program initiation — used in the JSON filename.
    _run_ts = datetime.datetime.now()
    _ts_str = _run_ts.strftime("%Y%m%d_%H%M%S")

    print("Icy-DVRF vs DVRFwCP — benchmark harness")
    print(f"  curve: BLS12-381 G1 (py_ecc), single-process simulation")
    print(f"  network model: compute + (interaction_rounds x "
          f"{args.network_delay_ms:g} ms)")

    collected: dict = {"config": vars(args), "runs": []}

    # Always run the primary head-to-head at (n, t).
    res = run_headtohead(args.n, args.t, args.iters,
                         args.network_delay_ms, Omega=args.omega)
    collected["runs"].append(res)

    if args.committees:
        committees = _parse_int_list(args.committees)
        sweep = run_committee_sweep(committees, args.threshold_frac,
                                    args.iters, args.network_delay_ms,
                                    Omega=args.omega)
        collected["committee_sweep"] = sweep

    if args.delay_sweep:
        delays = _parse_float_list(args.delay_sweep)
        dsweep = run_delay_sweep(delays, args.n, args.t, args.iters,
                                 Omega=args.omega)
        collected["delay_sweep"] = dsweep

    if args.omega_sweep:
        omegas = _parse_int_list(args.omega_sweep)
        osweep = run_omega_sweep(omegas, args.n, args.t, args.iters,
                                 args.network_delay_ms)
        collected["omega_sweep"] = osweep

    if args.json:
        # Insert the run timestamp before the file extension so the filename
        # is always unique and self-documenting, e.g.
        #   results.json  ->  results_20250525_143022.json
        _base, _ext = args.json.rsplit(".", 1) if "." in args.json else (args.json, "json")
        _json_path = f"{_base}_{_ts_str}.{_ext}"
        with open(_json_path, "w") as fh:
            json.dump(collected, fh, indent=2, default=str)
        print(f"\nRaw results written to {_json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
