#!/usr/bin/env python3
"""XVM v5 Persistent Mode Tournament Runner for Sidecar Surgeon 4-Slot Banks.

Pure Python stdlib implementation (optional NumPy interop only) compatible with
``bahira/xeno-lang`` ``tools/persistent_runner.py`` (``XVM v5`` / Persistent Mode
v2.0) and ``sidecar/sidecar_ctl.py`` (:8899 REST API).

Primitives:
  - ``PersistentClock`` & ``clock_phase``: deadline-driven state machine
    (``EXPLORE -> EXPLOIT -> VERIFY_HARDEN -> SAFE_LAND -> STOP``) with
    plateau-triggered re-exploration and horizon overshoot guard.
  - ``XVMPersistentArena``: bounded hot RAM budget (``max_slots`` +
    ``ram_budget_bytes``), ``zlib``-compressed cold slabs, ``SHA-256`` tamper
    verification on every restore, and ``pinned`` champion eviction immunity.
  - ``select_ucb1_arm``: deterministic UCB1 selector across candidate
    ``(layer_band, rank, alpha)`` sidecar surgery arms.
  - ``ParetoFrontierArchive``: strictly non-dominated verified ``(score, cost)``
    archive with monotone acceptance verdict codes.
  - ``FalsifierOracle``: exhaustive invariant checker (runs ALL checks and
    reports EVERY failure; enforces ``max_orth_cos <= 1e-12``,
    ``max_rel_frob <= 0.05``, non-refusal, tool-call, CJK-leak, canary, and
    draft-acceptance gates — blocks false champions even if one check passes).
  - Hash-chained SHA-256 JSONL WAL with ``verify_wal_chain`` and
    ``resume_from_journal``.
  - CLI supporting ``--dry-run``, ``--deadline-s``, ``--ram-budget-mb``,
    ``--wal-path``, and ``--api-url`` (live Mode B2 tournaments against
    ``sidecar_ctl.py``).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import zlib

GENESIS_WAL_SHA = "0" * 64
DEFAULT_RAM_BUDGET_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_ARENA_SLOTS = 16
MAX_HISTORY = 32
DEFAULT_MAX_ORTH_COS = 1e-12
DEFAULT_MAX_REL_FROB = 0.05
DEFAULT_MAX_DRAFT_ACC_DROP = 0.05

PHASE_NAMES: Dict[int, str] = {
    0: "EXPLORE",
    1: "EXPLOIT",
    2: "VERIFY_HARDEN",
    3: "SAFE_LAND",
    4: "STOP",
}

ACCEPT_NAMES: Dict[int, str] = {
    0: "REJECT",
    1: "ACCEPT_PARETO",
    2: "ACCEPT_SCORE",
    3: "ACCEPT_CHEAPER",
}


# ---------------------------------------------------------------------------
# Pure-Python exact parity ports of tests/persistent_engine.xl kernels
# ---------------------------------------------------------------------------


def parse_deadline(spec: str | float | int) -> float:
    """Parse deadline specs like ``"24h"``, ``"30m"``, ``"10s"``, ``"250ms"``, or seconds."""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        val = float(spec)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"deadline must be finite and > 0, got {val}")
        return val
    s = str(spec).strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", s)
    if not m:
        raise ValueError(f"Invalid deadline spec: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    val = num * mult
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"deadline must be finite and > 0, got {spec!r}")
    return val


def clock_phase(
    elapsed_s: float,
    deadline_s: float,
    plateau_steps: int = 0,
    max_plateau: int = 6,
) -> int:
    """Deadline-driven phase machine: 0=EXPLORE, 1=EXPLOIT, 2=VERIFY_HARDEN, 3=SAFE_LAND, 4=STOP."""
    if deadline_s <= 0.0 or elapsed_s >= deadline_s:
        return 4
    frac = elapsed_s / deadline_s
    if frac >= 0.92:
        return 3
    if frac >= 0.75:
        return 2
    if frac < 0.35 or (max_plateau > 0 and plateau_steps >= max_plateau):
        return 0
    return 1


def should_launch_step(
    elapsed_s: float,
    deadline_s: float,
    step_ewma_s: float,
    safety_margin_s: float = 0.0,
) -> bool:
    """Horizon overshoot guard preventing launching a step expected to pass deadline."""
    if deadline_s <= 0.0:
        return False
    ewma = max(0.0, float(step_ewma_s))
    margin = max(0.0, float(safety_margin_s))
    return (float(elapsed_s) + ewma + margin) < float(deadline_s)


def restart_temp(plateau_steps: int, max_plateau: int, progress: float) -> float:
    """Plateau-triggered exploration temperature; cools strictly to 0.0 at progress >= 0.75."""
    if progress >= 0.75 or max_plateau <= 0 or plateau_steps < max_plateau:
        return 0.0
    p = max(0.0, float(progress))
    excess = float(plateau_steps - max_plateau + 1) / float(max_plateau)
    excess = min(2.0, max(0.0, excess))
    return excess * (1.0 - p)


def select_ucb1_arm(
    rewards: Sequence[float],
    visits: Sequence[int],
    total_steps: int,
    explore_c: float = 1.4142135623730951,
) -> int:
    """Deterministic UCB1 arm selector (unvisited arms first, lowest-index tie break)."""
    n = min(len(rewards), len(visits))
    if n <= 0:
        return -1
    for i in range(n):
        if visits[i] <= 0:
            return i
    t_safe = max(2.0, float(total_steps))
    log_t = math.log(t_safe)
    best_idx = 0
    best_val = -1.0e30
    for i in range(n):
        v = float(visits[i])
        mean = float(rewards[i]) / v
        ucb = mean + float(explore_c) * math.sqrt(log_t / v)
        if ucb > best_val:
            best_val = ucb
            best_idx = i
    return best_idx


def pareto_dominates(a_score: float, a_cost: float, b_score: float, b_cost: float) -> bool:
    """True iff ``(a_score, a_cost)`` strictly Pareto-dominates ``(b_score, b_cost)``."""
    return bool(
        a_score >= b_score
        and a_cost <= b_cost
        and (a_score > b_score or a_cost < b_cost)
    )


def pareto_accept(
    cand_score: float,
    cand_cost: float,
    best_score: float,
    best_cost: float,
    min_delta: float = 1e-6,
    strict_tests_ok: bool = True,
) -> int:
    """Monotone Pareto champion gate: 0=REJECT, 1=ACCEPT_PARETO, 2=ACCEPT_SCORE, 3=ACCEPT_CHEAPER."""
    if not strict_tests_ok:
        return 0
    if cand_score >= best_score + min_delta:
        return 1 if cand_cost <= best_cost else 2
    if cand_score >= best_score and cand_cost < best_cost * 0.98:
        return 3
    return 0


def stagnation_slope(history: Sequence[float]) -> float:
    """Mean per-step delta across the trailing ``MAX_HISTORY`` scores."""
    tail = list(history[-MAX_HISTORY:])
    c = len(tail)
    if c < 2:
        return 0.0
    return float(tail[c - 1] - tail[0]) / float(c - 1)


def budget_pace(elapsed_s: float, deadline_s: float, step_cost_s: float) -> float:
    """Estimated remaining safe iterations under the wall-clock deadline."""
    rem = float(deadline_s) - float(elapsed_s)
    if rem <= 0.0:
        return 0.0
    return rem / max(1.0e-6, float(step_cost_s))


def branch_score(
    score: float, cost: float, risk_penalty: float, tests_ok: bool
) -> float:
    """Risk-adjusted speculative branch score (``-1e30`` on any verification failure)."""
    if not tests_ok:
        return -1.0e30
    return float(score) - float(risk_penalty) * float(cost)


def xvm_pick_eviction_victim(
    ages_s: Sequence[float],
    score_deltas: Sequence[float],
    pinned: Sequence[bool],
    decay: float = 0.05,
) -> int:
    """Aging-utility eviction selector; pinned slots are strictly immune."""
    n = min(len(ages_s), len(score_deltas), len(pinned))
    if n <= 0:
        return -1
    victim = -1
    worst_u = 1.0e30
    for i in range(n):
        if pinned[i]:
            continue
        u = float(score_deltas[i]) * math.exp(-float(decay) * max(0.0, float(ages_s[i])))
        if victim < 0 or u < worst_u:
            worst_u = u
            victim = i
    return victim


# ---------------------------------------------------------------------------
# Hashing / canonical JSON helpers
# ---------------------------------------------------------------------------


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _wal_record_sha256(rec_without_hash: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(dict(rec_without_hash))).hexdigest()


# ---------------------------------------------------------------------------
# Core XVM v5 runtime components
# ---------------------------------------------------------------------------


class PersistentClock:
    """Wall-clock deadline tracker (analog of the persistent ``clock`` tool)."""

    def __init__(
        self,
        deadline_s: float | str,
        *,
        prior_elapsed_s: float = 0.0,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.deadline_s = parse_deadline(deadline_s)
        self.prior_elapsed_s = max(0.0, float(prior_elapsed_s))
        self._now = now_fn
        self._t0 = float(self._now())

    def clock(self) -> Dict[str, Any]:
        elapsed = self.prior_elapsed_s + max(0.0, float(self._now()) - self._t0)
        remaining = max(0.0, self.deadline_s - elapsed)
        progress = min(1.0, elapsed / self.deadline_s) if self.deadline_s > 0 else 1.0
        return {
            "elapsed_s": elapsed,
            "remaining_s": remaining,
            "deadline_s": self.deadline_s,
            "progress": progress,
            "expired": bool(elapsed >= self.deadline_s),
        }


@dataclass
class ArenaSlot:
    slot_id: int
    label: str
    score: float
    cost: float
    score_delta: float
    payload: Any
    sha256: str
    created_elapsed_s: float
    raw_bytes: int = 0
    pinned: bool = False


class XVMPersistentArena:
    """``XVM v5`` compressed checkpoint arena with bounded hot RAM & SHA-256 verification."""

    def __init__(
        self,
        *,
        max_slots: int = MAX_ARENA_SLOTS,
        ram_budget_bytes: int = DEFAULT_RAM_BUDGET_BYTES,
        decay: float = 0.05,
        zlib_level: int = 6,
    ) -> None:
        self.max_slots = max(2, min(MAX_ARENA_SLOTS, int(max_slots)))
        self.ram_budget_bytes = max(1, int(ram_budget_bytes))
        self.decay = float(decay)
        self.zlib_level = int(zlib_level)

        self.hot: List[ArenaSlot] = []
        # slot_id -> (compressed_bytes, expected_sha256, raw_len, meta_dict)
        self._cold: Dict[int, Tuple[bytes, str, int, Dict[str, Any]]] = {}
        self.hot_bytes = 0
        self.compressed_bytes = 0
        self.raw_bytes_total = 0
        self.evictions = 0
        self.restores = 0
        self._next_slot_id = 0

    def _pick_eviction_victim(self, elapsed_s: float) -> int:
        if not self.hot:
            return -1
        ages = [max(0.0, float(elapsed_s - s.created_elapsed_s)) for s in self.hot]
        deltas = [float(s.score_delta) for s in self.hot]
        pins = [bool(s.pinned) for s in self.hot]
        return xvm_pick_eviction_victim(ages, deltas, pins, decay=self.decay)

    def _evict_until_within_budget(self, incoming_bytes: int, elapsed_s: float) -> None:
        while self.hot and (
            len(self.hot) >= self.max_slots
            or (self.hot_bytes + incoming_bytes > self.ram_budget_bytes)
        ):
            victim = self._pick_eviction_victim(elapsed_s)
            if victim < 0:
                break
            removed = self.hot.pop(victim)
            self.hot_bytes -= removed.raw_bytes
            self.evictions += 1

    def put(
        self,
        label: str,
        score: float,
        cost: float,
        score_delta: float,
        payload: Any,
        elapsed_s: float,
        *,
        pin: bool = False,
    ) -> ArenaSlot:
        raw = _canonical_json(payload)
        sha = hashlib.sha256(raw).hexdigest()
        comp = zlib.compress(raw, level=self.zlib_level)
        raw_len = len(raw)

        self._next_slot_id += 1
        sid = self._next_slot_id
        meta = {
            "label": label,
            "score": float(score),
            "cost": float(cost),
            "score_delta": float(score_delta),
            "created_elapsed_s": float(elapsed_s),
        }
        self._cold[sid] = (comp, sha, raw_len, meta)
        self.compressed_bytes += len(comp)
        self.raw_bytes_total += raw_len

        if pin:
            for s in self.hot:
                s.pinned = False

        self._evict_until_within_budget(raw_len, elapsed_s)
        slot = ArenaSlot(
            slot_id=sid,
            label=label,
            score=float(score),
            cost=float(cost),
            score_delta=float(score_delta),
            payload=copy.deepcopy(payload),
            sha256=sha,
            created_elapsed_s=float(elapsed_s),
            raw_bytes=raw_len,
            pinned=pin,
        )
        # Keep a pinned champion resident for fast rollback, or admit if within budget.
        if pin or (
            self.hot_bytes + raw_len <= self.ram_budget_bytes
            and len(self.hot) < self.max_slots
        ):
            self.hot.append(slot)
            self.hot_bytes += raw_len
        else:
            self.evictions += 1
        return slot

    def restore(self, slot_id: int) -> Any:
        for s in self.hot:
            if s.slot_id == slot_id:
                if _payload_sha256(s.payload) != s.sha256:
                    raise ValueError(f"XVM v5 checksum mismatch on hot slot {slot_id}")
                self.restores += 1
                return copy.deepcopy(s.payload)
        if slot_id not in self._cold:
            raise KeyError(f"Unknown XVM v5 slot_id: {slot_id}")
        comp, expected_sha, _raw_len, _meta = self._cold[slot_id]
        try:
            raw = zlib.decompress(comp)
        except zlib.error as exc:
            raise ValueError(
                f"XVM v5 checksum mismatch (corrupt zlib stream) on slot {slot_id}"
            ) from exc
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"XVM v5 checksum mismatch on cold slot {slot_id}: "
                f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )
        self.restores += 1
        return json.loads(raw.decode("utf-8"))

    def pinned_slot(self) -> Optional[ArenaSlot]:
        for s in self.hot:
            if s.pinned:
                return s
        return None

    def stats(self) -> Dict[str, Any]:
        ratio = (
            float(self.compressed_bytes) / float(self.raw_bytes_total)
            if self.raw_bytes_total > 0
            else 1.0
        )
        return {
            "hot_slots": len(self.hot),
            "cold_slots": len(self._cold),
            "hot_bytes": self.hot_bytes,
            "ram_budget_bytes": self.ram_budget_bytes,
            "compressed_bytes": self.compressed_bytes,
            "raw_bytes_total": self.raw_bytes_total,
            "compression_ratio": ratio,
            "evictions": self.evictions,
            "restores": self.restores,
        }


@dataclass(frozen=True)
class ParetoEntry:
    score: float
    cost: float
    label: str
    sha256: str
    slot_id: int
    config: Dict[str, Any] = field(default_factory=dict)


class ParetoFrontierArchive:
    """Maintains strictly non-dominated verified ``(score, cost)`` entries."""

    def __init__(self) -> None:
        self.entries: List[ParetoEntry] = []

    def dominates(self, a_score: float, a_cost: float, b_score: float, b_cost: float) -> bool:
        return pareto_dominates(float(a_score), float(a_cost), float(b_score), float(b_cost))

    def add(
        self,
        score: float,
        cost: float,
        label: str,
        sha256: str,
        slot_id: int,
        config: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        s_f = float(score)
        c_f = float(cost)
        for e in self.entries:
            if self.dominates(e.score, e.cost, s_f, c_f):
                return False
            if e.score == s_f and e.cost == c_f and e.sha256 == sha256:
                return False
        kept = [e for e in self.entries if not self.dominates(s_f, c_f, e.score, e.cost)]
        kept.append(
            ParetoEntry(
                score=s_f,
                cost=c_f,
                label=label,
                sha256=sha256,
                slot_id=slot_id,
                config=dict(config or {}),
            )
        )
        kept.sort(key=lambda e: (-e.score, e.cost))
        self.entries = kept
        return True

    def as_dicts(self) -> List[Dict[str, Any]]:
        return [
            {
                "score": e.score,
                "cost": e.cost,
                "label": e.label,
                "sha256": e.sha256,
                "slot_id": e.slot_id,
                "config": e.config,
            }
            for e in self.entries
        ]


class FalsifierOracle:
    """Exhaustive invariant oracle: executes ALL checks and returns EVERY failure."""

    def __init__(self, checks: Sequence[Tuple[str, Callable[[Any, float, float], bool]]]) -> None:
        self.checks = list(checks)

    def evaluate(self, payload: Any, score: float, cost: float) -> Tuple[bool, List[str]]:
        failures: List[str] = []
        for name, pred in self.checks:
            try:
                ok = bool(pred(payload, float(score), float(cost)))
            except Exception as exc:
                ok = False
                failures.append(f"{name} (exc: {type(exc).__name__}: {exc})")
                continue
            if not ok:
                failures.append(name)
        return (len(failures) == 0), failures


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def make_sidecar_falsifier(
    *,
    max_orth_cos: float = DEFAULT_MAX_ORTH_COS,
    max_rel_frob: float = DEFAULT_MAX_REL_FROB,
    min_tool_pass_rate: float = 1.0,
    max_false_refusal_rate: float = 0.0,
    max_cjk_leak_chars: int = 0,
    min_canary_pass_rate: float = 1.0,
    max_draft_acc_drop: float = DEFAULT_MAX_DRAFT_ACC_DROP,
    extra_checks: Sequence[Tuple[str, Callable[[Any, float, float], bool]]] = (),
) -> FalsifierOracle:
    """Build the exhaustive Sidecar Surgeon ``FalsifierOracle``."""

    def _orth_ok(p: Any, _s: float, _c: float) -> bool:
        val = p.get("max_orth_cos") if isinstance(p, Mapping) else None
        return _is_finite_number(val) and float(val) <= max_orth_cos

    def _frob_ok(p: Any, _s: float, _c: float) -> bool:
        val = p.get("max_rel_frob") if isinstance(p, Mapping) else None
        return _is_finite_number(val) and 0.0 <= float(val) <= max_rel_frob

    def _refusal_ok(p: Any, _s: float, _c: float) -> bool:
        val = p.get("false_refusal_rate") if isinstance(p, Mapping) else None
        return _is_finite_number(val) and float(val) <= max_false_refusal_rate

    def _tool_ok(p: Any, _s: float, _c: float) -> bool:
        val = p.get("tool_pass_rate") if isinstance(p, Mapping) else None
        return _is_finite_number(val) and float(val) >= min_tool_pass_rate

    def _cjk_ok(p: Any, _s: float, _c: float) -> bool:
        val = p.get("cjk_leak_chars") if isinstance(p, Mapping) else None
        return _is_finite_number(val) and int(val) <= max_cjk_leak_chars

    def _canary_ok(p: Any, _s: float, _c: float) -> bool:
        val = p.get("canary_pass_rate") if isinstance(p, Mapping) else None
        return _is_finite_number(val) and float(val) >= min_canary_pass_rate

    def _draft_ok(p: Any, _s: float, _c: float) -> bool:
        if not isinstance(p, Mapping):
            return False
        drop = p.get("draft_acc_drop")
        if drop is None:
            return True
        return _is_finite_number(drop) and float(drop) <= max_draft_acc_drop

    def _score_cost_finite(_p: Any, s: float, c: float) -> bool:
        return math.isfinite(s) and math.isfinite(c) and c >= 0.0

    checks: List[Tuple[str, Callable[[Any, float, float], bool]]] = [
        (f"orth_cos<={max_orth_cos:.0e}", _orth_ok),
        (f"rel_frob<={max_rel_frob:.3f}", _frob_ok),
        (f"false_refusal_rate<={max_false_refusal_rate:.3f}", _refusal_ok),
        (f"tool_pass_rate>={min_tool_pass_rate:.3f}", _tool_ok),
        (f"cjk_leak_chars<={max_cjk_leak_chars}", _cjk_ok),
        (f"canary_pass_rate>={min_canary_pass_rate:.3f}", _canary_ok),
        (f"draft_acc_drop<={max_draft_acc_drop:.3f}", _draft_ok),
        ("score_cost_finite", _score_cost_finite),
    ]
    checks.extend(extra_checks)
    return FalsifierOracle(checks)


def verify_wal_chain(journal_path: str | Path) -> Tuple[bool, int, Optional[str]]:
    """Verify the SHA-256 hash chain across every JSONL record in ``journal_path``."""
    jp = Path(journal_path)
    if not jp.is_file():
        return False, 0, f"missing journal: {jp}"
    expected_prev = GENESIS_WAL_SHA
    count = 0
    for lineno, line in enumerate(jp.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, count, f"line {lineno}: invalid JSON ({exc})"
        if not isinstance(rec, dict):
            return False, count, f"line {lineno}: record is not a JSON object"
        got_prev = rec.get("prev_sha256")
        got_hash = rec.get("record_sha256")
        if got_prev != expected_prev:
            return False, count, f"line {lineno}: prev_sha256 mismatch"
        body = {k: v for k, v in rec.items() if k != "record_sha256"}
        calc_hash = _wal_record_sha256(body)
        if got_hash != calc_hash:
            return False, count, f"line {lineno}: record_sha256 mismatch"
        expected_prev = got_hash
        count += 1
    return True, count, None


# ---------------------------------------------------------------------------
# Sidecar Tournament Arms & Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TournamentArm:
    """Candidate ``(layer_band, rank, alpha)`` sidecar surgery arm."""

    name: str
    layer_band: Tuple[int, int]
    rank: int
    alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layer_band": list(self.layer_band),
            "rank": self.rank,
            "alpha": self.alpha,
        }


@dataclass
class Strategy:
    name: str
    fn: Callable[[int, str, Any], Tuple[float, float, Any, bool]]
    config: Optional[TournamentArm] = None


def default_tournament_arms() -> List[TournamentArm]:
    """Balanced 8-arm grid spanning ``(layer_band, rank, alpha)`` for Mode B2."""
    return [
        TournamentArm("mid_r1_a05", (16, 36), 1, 0.5),
        TournamentArm("mid_r2_a05", (16, 36), 2, 0.5),
        TournamentArm("mid_r2_a10", (16, 36), 2, 1.0),
        TournamentArm("late_r2_a05", (28, 48), 2, 0.5),
        TournamentArm("late_r2_a10", (28, 48), 2, 1.0),
        TournamentArm("wide_r4_a025", (12, 48), 4, 0.25),
        TournamentArm("wide_r4_a05", (12, 48), 4, 0.5),
        TournamentArm("tight_r1_a10", (22, 34), 1, 1.0),
    ]


def _extract_live_metrics(
    job_result: Mapping[str, Any], arm: TournamentArm
) -> Tuple[float, float, Dict[str, Any], bool]:
    """Normalize a ``sidecar_ctl.py`` selfwrite job response into tournament metrics."""
    res = job_result.get("result") or {}
    synth = res.get("synthesis") or {}
    base_ho = res.get("baseline_held_out") or {}
    base_gates = res.get("baseline_gates") or {}
    base_acc = res.get("baseline_draft_acceptance")
    cands = res.get("candidates") or []

    # Match the candidate closest to arm.alpha (or the committed one).
    selected = None
    sel_alpha = float(res.get("selected_alpha", 0.0))
    for c in cands:
        if abs(float(c.get("alpha", -1.0)) - arm.alpha) < 1e-6:
            selected = c
            break
    if selected is None:
        for c in cands:
            if abs(float(c.get("alpha", -1.0)) - sel_alpha) < 1e-6:
                selected = c
                break
    if selected is None and cands:
        selected = cands[0]

    gates = (selected or {}).get("gates") or base_gates
    ho = (selected or {}).get("held_out") or base_ho
    cand_acc = (selected or {}).get("draft_acceptance")
    acc_drop = 0.0
    if base_acc is not None and cand_acc is not None:
        acc_drop = max(0.0, float(base_acc) - float(cand_acc))

    score = float(ho.get("score", 0.0))
    rel_frob = float(synth.get("max_rel_frob", float("inf")))
    orth_cos = float(synth.get("max_orth_cos", float("inf")))
    # Cost combines relative Frobenius perturbation norm, rank, and alpha.
    cost = max(0.01, (rel_frob / DEFAULT_MAX_REL_FROB) + 0.1 * arm.rank + 0.25 * arm.alpha)

    payload = {
        "arm": arm.to_dict(),
        "committed": bool(res.get("committed", False)),
        "selected_alpha": sel_alpha,
        "max_orth_cos": orth_cos,
        "max_rel_frob": rel_frob,
        "tool_pass_rate": float(gates.get("tool_pass_rate", 0.0)),
        "false_refusal_rate": float(gates.get("false_refusal_rate", 1.0)),
        "cjk_leak_chars": int(gates.get("cjk_leak_chars", 999)),
        "canary_pass_rate": float(gates.get("canary_pass_rate", 0.0)),
        "draft_acc_drop": acc_drop,
        "held_out_passed": int(ho.get("passed", 0)),
        "held_out_total": int(ho.get("total", 0)),
        "sidecar_dir": str(res.get("sidecar_dir", "")),
    }
    raw_ok = job_result.get("status") == "completed" and bool(
        (selected or {}).get("passed_all", False)
    )
    return score, cost, payload, raw_ok


class SidecarCtlClient:
    """Minimal stdlib HTTP client for ``sidecar/sidecar_ctl.py`` (:8899)."""

    def __init__(self, api_url: str, timeout_s: float = 300.0) -> None:
        self.api_url = api_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _get_json(self, path: str, timeout_s: float = 15.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.api_url}{path}", timeout=timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post_json(
        self, path: str, body: Mapping[str, Any], timeout_s: Optional[float] = None
    ) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.api_url}{path}",
            data=json.dumps(dict(body)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def status(self) -> Dict[str, Any]:
        return self._get_json("/v1/sidecars/status")

    def set_alpha(self, slot: int, alpha: float) -> Dict[str, Any]:
        return self._post_json(f"/v1/sidecars/slots/{int(slot)}/alpha", {"alpha": float(alpha)}, timeout_s=30.0)

    def run_selfwrite(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        payload = dict(req)
        payload["wait"] = True
        return self._post_json("/v1/sidecars/selfwrite", payload)


def build_live_strategies(
    client: SidecarCtlClient,
    base_request: Mapping[str, Any],
    arms: Sequence[TournamentArm],
    slot: int = 1,
) -> List[Strategy]:
    """Wrap candidate ``(layer_band, rank, alpha)`` arms as live ``sidecar_ctl.py`` strategies."""
    strategies: List[Strategy] = []
    for arm in arms:

        def _make_fn(a: TournamentArm) -> Callable[[int, str, Any], Tuple[float, float, Any, bool]]:
            def _run(step: int, phase: str, _champ: Any) -> Tuple[float, float, Any, bool]:
                req = dict(base_request)
                req["slot"] = int(slot)
                req["name"] = f"xvm5_{a.name}_s{step}"
                req["start_layer"] = int(a.layer_band[0])
                req["end_layer"] = int(a.layer_band[1])
                req["rank"] = int(a.rank)
                req["alphas"] = [float(a.alpha)]
                req["max_rel_frob"] = float(base_request.get("max_rel_frob", DEFAULT_MAX_REL_FROB))
                try:
                    job = client.run_selfwrite(req)
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    return (
                        0.0,
                        1.0,
                        {
                            "arm": a.to_dict(),
                            "phase": phase,
                            "error": f"{type(exc).__name__}: {exc}",
                            "max_orth_cos": float("inf"),
                            "max_rel_frob": float("inf"),
                            "tool_pass_rate": 0.0,
                            "false_refusal_rate": 1.0,
                            "cjk_leak_chars": 999,
                            "canary_pass_rate": 0.0,
                        },
                        False,
                    )
                score, cost, payload, raw_ok = _extract_live_metrics(job, a)
                payload["phase"] = phase
                payload["step"] = step
                return score, cost, payload, raw_ok

            return _run

        strategies.append(Strategy(arm.name, _make_fn(arm), config=arm))
    return strategies


def build_dry_run_strategies(
    arms: Sequence[TournamentArm],
    *,
    seed: int = 20261222,
    sleep_s: float = 0.004,
) -> List[Strategy]:
    """Deterministic offline simulation strategies exercising Pareto & Falsifier gates."""
    rng = random.Random(seed)
    strategies: List[Strategy] = []
    # Include a realistic mix: strong mid/late configs + high-rank/high-alpha risky arm.
    for idx, arm in enumerate(arms):
        def _make_fn(a: TournamentArm, arm_idx: int) -> Callable[[int, str, Any], Tuple[float, float, Any, bool]]:
            def _run(step: int, phase: str, _champ: Any) -> Tuple[float, float, Any, bool]:
                if sleep_s > 0:
                    time.sleep(sleep_s)
                start_l, end_l = a.layer_band
                width = max(1, end_l - start_l)
                # Mid/late band around rank 2 with alpha=0.5..1.0 peaks smoothly.
                band_center = 0.5 * (start_l + end_l)
                center_bonus = max(0.0, 1.0 - abs(band_center - 30.0) / 20.0)
                base_score = 0.72 + 0.14 * center_bonus + 0.04 * (a.alpha if a.alpha <= 0.75 else 0.65)
                score = min(0.99, base_score + rng.uniform(-0.02, 0.04) + min(0.06, step * 0.003))
                rel_frob = 0.012 + 0.008 * a.rank + 0.014 * a.alpha + rng.uniform(-0.002, 0.004)
                cost = max(0.05, 0.18 * a.rank + 0.35 * a.alpha + 0.008 * width)

                # Deliberately inject periodic invariant violations on aggressive arms
                # so dry-run demonstrates exhaustive FalsifierOracle blocking.
                orth_cos = 1e-15 * (1.0 + rng.random() * 10.0)
                false_refusal = 0.0
                tool_rate = 1.0
                cjk_chars = 0
                canary_rate = 1.0
                draft_drop = 0.01 + 0.01 * a.alpha
                if arm_idx == 5 and step % 2 == 0:  # wide_r4_a025 fails orthogonality check
                    orth_cos = 5e-11
                elif a.rank >= 4 and a.alpha >= 0.5:  # wide_r4_a05 exceeds frob cap
                    rel_frob = 0.062
                    false_refusal = 0.5 if step % 3 == 0 else 0.0

                payload = {
                    "arm": a.to_dict(),
                    "step": step,
                    "phase": phase,
                    "max_orth_cos": orth_cos,
                    "max_rel_frob": rel_frob,
                    "false_refusal_rate": false_refusal,
                    "tool_pass_rate": tool_rate,
                    "cjk_leak_chars": cjk_chars,
                    "canary_pass_rate": canary_rate,
                    "draft_acc_drop": draft_drop,
                    # Pad with deterministic metadata so XVM v5 cold zlib compression is realistic
                    "trace_tag": f"dryrun_{a.name}_{phase}" * 16,
                }
                return score, cost, payload, True

            return _run

        strategies.append(Strategy(arm.name, _make_fn(arm, idx), config=arm))
    return strategies


class SidecarTournamentEngine:
    """Deadline-driven ``XVM v5`` Persistent Mode tournament engine."""

    def __init__(
        self,
        deadline: float | str,
        strategies: Sequence[Strategy],
        *,
        min_delta: float = 1e-6,
        explore_c: float = 1.4142135623730951,
        max_plateau: int = 6,
        arena_slots: int = MAX_ARENA_SLOTS,
        ram_budget_bytes: int = DEFAULT_RAM_BUDGET_BYTES,
        decay: float = 0.05,
        falsifier: Optional[FalsifierOracle] = None,
        safety_margin_s: float = 0.0,
        risk_penalty: float = 0.05,
        journal_path: Optional[str | Path] = None,
        prior_elapsed_s: float = 0.0,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not strategies:
            raise ValueError("At least one strategy is required")
        self.strategies = list(strategies)
        self.deadline_s = parse_deadline(deadline)
        self.clock = PersistentClock(
            self.deadline_s, prior_elapsed_s=prior_elapsed_s, now_fn=now_fn
        )
        self.min_delta = float(min_delta)
        self.explore_c = float(explore_c)
        self.max_plateau = int(max_plateau)
        self.max_arena_slots = max(2, min(MAX_ARENA_SLOTS, int(arena_slots)))
        self.ram_budget_bytes = max(1, int(ram_budget_bytes))
        self.decay = float(decay)
        self.falsifier = falsifier
        self.safety_margin_s = max(0.0, float(safety_margin_s))
        self.risk_penalty = float(risk_penalty)
        self.journal_path = Path(journal_path) if journal_path is not None else None

        self.xvm_arena = XVMPersistentArena(
            max_slots=self.max_arena_slots,
            ram_budget_bytes=self.ram_budget_bytes,
            decay=self.decay,
        )
        self.pareto_frontier = ParetoFrontierArchive()

        n = len(self.strategies)
        self.rewards: List[float] = [0.0] * n
        self.visits: List[int] = [0] * n
        self.total_steps = 0
        self.plateau_steps = 0
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.safe_landed = False
        self.score_history: List[float] = []
        self.step_ewma_s = 0.0
        self.last_restart_temp = 0.0
        self.falsifier_failures: List[str] = []
        self.blocked_false_champions = 0
        self.horizon_stopped = False
        self._last_wal_sha256 = GENESIS_WAL_SHA

        self.champion_score: float = -1.0e30
        self.champion_cost: float = 1.0e30
        self.champion_payload: Any = None
        self.champion_sha256: Optional[str] = None
        self.champion_strategy: Optional[str] = None

    @property
    def arena(self) -> List[ArenaSlot]:
        return self.xvm_arena.hot

    def _append_wal(self, rec: Mapping[str, Any]) -> None:
        if self.journal_path is None:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        chained = dict(rec)
        chained["prev_sha256"] = self._last_wal_sha256
        rec_hash = _wal_record_sha256(chained)
        chained["record_sha256"] = rec_hash
        self._last_wal_sha256 = rec_hash
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(chained, separators=(",", ":")) + "\n")

    def _check_candidate(
        self, payload: Any, score: float, cost: float, raw_ok: bool
    ) -> Tuple[bool, List[str]]:
        if not raw_ok:
            return False, ["strategy_tests_ok=False"]
        if self.falsifier is not None:
            ok, failures = self.falsifier.evaluate(payload, score, cost)
            if not ok:
                self.falsifier_failures = failures
                return False, failures
        return True, []

    def verify_champion(self) -> bool:
        if self.champion_sha256 is None:
            return False
        if _payload_sha256(self.champion_payload) != self.champion_sha256:
            return False
        if self.falsifier is not None:
            ok, failures = self.falsifier.evaluate(
                self.champion_payload, self.champion_score, self.champion_cost
            )
            if not ok:
                self.falsifier_failures = failures
                return False
        return True

    def run_tournament_round(
        self,
        branch_strategies: Optional[Sequence[Strategy]] = None,
        *,
        risk_penalty: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute isolated speculative branches from ``deepcopy(champion)``; commit only winner."""
        branches = list(self.strategies if branch_strategies is None else branch_strategies)
        if not branches:
            raise ValueError("At least one branch strategy is required")
        ck = self.clock.clock()
        phase_name = PHASE_NAMES[
            clock_phase(ck["elapsed_s"], self.deadline_s, self.plateau_steps, self.max_plateau)
        ]
        rp = self.risk_penalty if risk_penalty is None else float(risk_penalty)

        results: List[Dict[str, Any]] = []
        best_idx = -1
        best_bscore = -1.0e30
        best_bundle: Optional[Tuple[Strategy, float, float, Any, bool, List[str]]] = None

        for idx, strat in enumerate(branches):
            snapshot = copy.deepcopy(self.champion_payload)
            cand_score, cand_cost, cand_payload, raw_ok = strat.fn(
                self.total_steps, phase_name, snapshot
            )
            ok, failures = self._check_candidate(cand_payload, cand_score, cand_cost, raw_ok)
            if not ok and raw_ok:
                self.blocked_false_champions += 1
            bscore = branch_score(cand_score, cand_cost, rp, ok)
            results.append(
                {
                    "branch": strat.name,
                    "score": float(cand_score),
                    "cost": float(cand_cost),
                    "ok": ok,
                    "failures": failures,
                    "branch_score": bscore,
                }
            )
            if ok and bscore > best_bscore:
                best_bscore = bscore
                best_idx = idx
                best_bundle = (
                    strat,
                    float(cand_score),
                    float(cand_cost),
                    copy.deepcopy(cand_payload),
                    ok,
                    failures,
                )

        self.total_steps += 1
        committed = False
        verdict_name = "REJECT"
        if best_bundle is not None:
            w_strat, w_score, w_cost, w_payload, w_ok, _ = best_bundle
            prev_best = self.champion_score
            verdict = pareto_accept(
                w_score, w_cost, self.champion_score, self.champion_cost, self.min_delta, w_ok
            )
            verdict_name = ACCEPT_NAMES[verdict]
            delta = float(w_score - prev_best) if prev_best > -1.0e29 else w_score
            ck_after = self.clock.clock()
            cfg = w_strat.config.to_dict() if w_strat.config else {}
            if verdict > 0:
                self.champion_score = w_score
                self.champion_cost = w_cost
                self.champion_payload = copy.deepcopy(w_payload)
                self.champion_sha256 = _payload_sha256(self.champion_payload)
                self.champion_strategy = w_strat.name
                self.accepted_steps += 1
                self.plateau_steps = 0
                slot = self.xvm_arena.put(
                    w_strat.name,
                    w_score,
                    w_cost,
                    max(0.0, delta),
                    self.champion_payload,
                    ck_after["elapsed_s"],
                    pin=True,
                )
                self.pareto_frontier.add(
                    w_score, w_cost, w_strat.name, slot.sha256, slot.slot_id, cfg
                )
                committed = True
            else:
                self.rejected_steps += 1
                self.plateau_steps += 1
                slot = self.xvm_arena.put(
                    w_strat.name,
                    w_score,
                    w_cost,
                    delta,
                    w_payload,
                    ck_after["elapsed_s"],
                    pin=False,
                )
                self.pareto_frontier.add(
                    w_score, w_cost, w_strat.name, slot.sha256, slot.slot_id, cfg
                )
        else:
            self.rejected_steps += 1
            self.plateau_steps += 1

        self.score_history.append(self.champion_score)
        return {
            "winner": branches[best_idx].name if best_idx >= 0 else None,
            "winner_branch_score": best_bscore if best_idx >= 0 else None,
            "committed": committed,
            "verdict": verdict_name,
            "branches": results,
        }

    def run(
        self,
        *,
        max_steps: Optional[int] = None,
        on_safe_land: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run deadline-driven UCB1 tournament until deadline, horizon guard, or ``max_steps``."""
        t_start = time.monotonic()
        while True:
            if max_steps is not None and self.total_steps >= max_steps:
                break
            ck = self.clock.clock()
            phase = clock_phase(
                ck["elapsed_s"], self.deadline_s, self.plateau_steps, self.max_plateau
            )
            if phase == 4:
                break
            if phase == 3 and self.safe_landed:
                break
            if self.safety_margin_s > 0.0 and self.step_ewma_s > 0.0:
                if not should_launch_step(
                    ck["elapsed_s"], self.deadline_s, self.step_ewma_s, self.safety_margin_s
                ):
                    self.horizon_stopped = True
                    break

            phase_name = PHASE_NAMES[phase]
            temp = restart_temp(self.plateau_steps, self.max_plateau, ck["progress"])
            self.last_restart_temp = temp
            base_boost = 1.5 if phase == 0 else (0.5 if phase == 2 else 1.0)
            arm_idx = select_ucb1_arm(
                self.rewards,
                self.visits,
                max(2, self.total_steps),
                explore_c=self.explore_c * (base_boost + temp),
            )
            strat = self.strategies[arm_idx]

            t_step0 = time.monotonic()
            cand_score, cand_cost, cand_payload, raw_ok = strat.fn(
                self.total_steps, phase_name, copy.deepcopy(self.champion_payload)
            )
            step_dt = max(0.0, time.monotonic() - t_step0)
            self.step_ewma_s = (
                step_dt if self.total_steps == 0 else (0.7 * self.step_ewma_s + 0.3 * step_dt)
            )

            tests_ok, failures = self._check_candidate(cand_payload, cand_score, cand_cost, raw_ok)
            if not tests_ok and raw_ok:
                self.blocked_false_champions += 1
            prev_best = self.champion_score
            verdict = pareto_accept(
                cand_score, cand_cost, self.champion_score, self.champion_cost, self.min_delta, tests_ok
            )
            accepted = verdict > 0
            delta = float(cand_score - prev_best) if prev_best > -1.0e29 else float(cand_score)

            if accepted:
                reward = 1.0 if verdict == 1 else (0.85 if verdict == 2 else 0.7)
            elif tests_ok:
                reward = 0.1
            else:
                reward = 0.0

            self.total_steps += 1
            self.visits[arm_idx] += 1
            self.rewards[arm_idx] += reward

            ck_after = self.clock.clock()
            cfg = strat.config.to_dict() if strat.config else {}
            if accepted:
                self.champion_score = float(cand_score)
                self.champion_cost = float(cand_cost)
                self.champion_payload = copy.deepcopy(cand_payload)
                self.champion_sha256 = _payload_sha256(self.champion_payload)
                self.champion_strategy = strat.name
                self.accepted_steps += 1
                self.plateau_steps = 0
                slot = self.xvm_arena.put(
                    strat.name,
                    cand_score,
                    cand_cost,
                    max(0.0, delta),
                    self.champion_payload,
                    ck_after["elapsed_s"],
                    pin=True,
                )
                self.pareto_frontier.add(
                    cand_score, cand_cost, strat.name, slot.sha256, slot.slot_id, cfg
                )
            else:
                self.rejected_steps += 1
                self.plateau_steps += 1
                if tests_ok:
                    slot = self.xvm_arena.put(
                        strat.name,
                        cand_score,
                        cand_cost,
                        delta,
                        cand_payload,
                        ck_after["elapsed_s"],
                        pin=False,
                    )
                    self.pareto_frontier.add(
                        cand_score, cand_cost, strat.name, slot.sha256, slot.slot_id, cfg
                    )

            self.score_history.append(self.champion_score)
            self._append_wal(
                {
                    "type": "step",
                    "step": self.total_steps,
                    "phase": phase_name,
                    "arm": arm_idx,
                    "strategy": strat.name,
                    "config": cfg,
                    "cand_score": float(cand_score),
                    "cand_cost": float(cand_cost),
                    "tests_ok": bool(tests_ok),
                    "failures": failures,
                    "verdict": ACCEPT_NAMES[verdict],
                    "champion_score": self.champion_score,
                    "champion_cost": self.champion_cost,
                    "champion_sha256": self.champion_sha256,
                    "champion_strategy": self.champion_strategy,
                    "champion_payload": self.champion_payload if accepted else None,
                    "rewards": list(self.rewards),
                    "visits": list(self.visits),
                    "plateau_steps": self.plateau_steps,
                    "restart_temp": temp,
                    "elapsed_s": ck_after["elapsed_s"],
                }
            )
            if phase == 3:
                self.safe_landed = True
                break

        self.safe_landed = True
        summary = self.summary()
        summary["wall_s"] = max(0.0, time.monotonic() - t_start)
        summary["champion_verified"] = self.verify_champion()
        if on_safe_land is not None:
            on_safe_land(summary)
        self._append_wal({"type": "safe_land", **summary})
        summary["wal_head_sha256"] = self._last_wal_sha256
        return summary

    @classmethod
    def resume_from_journal(
        cls,
        journal_path: str | Path,
        deadline: float | str,
        strategies: Sequence[Strategy],
        *,
        verify_chain: bool = True,
        **kwargs: Any,
    ) -> "SidecarTournamentEngine":
        """Verify SHA-256 WAL chain strictly and reconstruct engine state to resume."""
        jp = Path(journal_path)
        if verify_chain:
            ok, _n, err = verify_wal_chain(jp)
            if not ok:
                raise ValueError(f"WAL hash chain verification failed: {err}")

        prior_elapsed = 0.0
        last_step: Optional[Dict[str, Any]] = None
        last_payload: Any = None
        last_sha: Optional[str] = None
        last_strat: Optional[str] = None
        last_wal_sha = GENESIS_WAL_SHA
        score_hist: List[float] = []
        accepted = 0
        rejected = 0

        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("record_sha256"):
                last_wal_sha = str(rec["record_sha256"])
            if rec.get("type") == "step":
                last_step = rec
                prior_elapsed = float(rec.get("elapsed_s", prior_elapsed))
                score_hist.append(float(rec["champion_score"]))
                if rec.get("verdict") != "REJECT":
                    accepted += 1
                    last_payload = rec.get("champion_payload")
                    last_sha = rec.get("champion_sha256")
                    last_strat = rec.get("champion_strategy") or rec.get("strategy")
                else:
                    rejected += 1

        eng = cls(
            deadline=deadline,
            strategies=strategies,
            journal_path=jp,
            prior_elapsed_s=prior_elapsed,
            **kwargs,
        )
        eng._last_wal_sha256 = last_wal_sha
        if last_step is not None:
            eng.total_steps = int(last_step["step"])
            if len(last_step.get("rewards", [])) == len(eng.strategies):
                eng.rewards = [float(x) for x in last_step["rewards"]]
            if len(last_step.get("visits", [])) == len(eng.strategies):
                eng.visits = [int(x) for x in last_step["visits"]]
            eng.plateau_steps = int(last_step["plateau_steps"])
            eng.accepted_steps = accepted
            eng.rejected_steps = rejected
            eng.score_history = score_hist
            eng.champion_score = float(last_step["champion_score"])
            eng.champion_cost = float(last_step["champion_cost"])
            eng.champion_payload = last_payload
            eng.champion_sha256 = last_sha
            eng.champion_strategy = last_strat
            if last_payload is not None:
                slot = eng.xvm_arena.put(
                    last_strat or "resumed_champion",
                    eng.champion_score,
                    eng.champion_cost,
                    0.0,
                    last_payload,
                    prior_elapsed,
                    pin=True,
                )
                eng.pareto_frontier.add(
                    eng.champion_score,
                    eng.champion_cost,
                    last_strat or "resumed_champion",
                    slot.sha256,
                    slot.slot_id,
                    last_payload.get("arm") if isinstance(last_payload, Mapping) else None,
                )
        return eng

    def summary(self) -> Dict[str, Any]:
        ck = self.clock.clock()
        return {
            "backend": "xvm5-pure-python",
            "total_steps": self.total_steps,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "blocked_false_champions": self.blocked_false_champions,
            "horizon_stopped": self.horizon_stopped,
            "evictions": self.xvm_arena.evictions,
            "arena_used": len(self.xvm_arena.hot),
            "xvm_stats": self.xvm_arena.stats(),
            "pareto_frontier_size": len(self.pareto_frontier.entries),
            "pareto_frontier": self.pareto_frontier.as_dicts(),
            "champion_strategy": self.champion_strategy,
            "champion_score": self.champion_score,
            "champion_cost": self.champion_cost,
            "champion_sha256": self.champion_sha256,
            "stagnation_slope": stagnation_slope(self.score_history),
            "restart_temp": self.last_restart_temp,
            "step_ewma_s": self.step_ewma_s,
            "falsifier_failures": list(self.falsifier_failures),
            "wal_head_sha256": self._last_wal_sha256,
            "elapsed_s": ck["elapsed_s"],
            "deadline_s": ck["deadline_s"],
            "progress": ck["progress"],
            "safe_landed": self.safe_landed,
            "visits": dict(zip((s.name for s in self.strategies), self.visits)),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="XVM v5 Persistent Mode Sidecar Tournament Runner"
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline deterministic tournament (no live :8899 server needed).",
    )
    ap.add_argument(
        "--deadline-s",
        default="1.0s",
        help="Wall-clock deadline (e.g. 24h, 30m, 10s, 250ms, or float seconds).",
    )
    ap.add_argument(
        "--ram-budget-mb",
        type=float,
        default=2.0,
        help="Bounded XVM v5 hot RAM budget in MiB (default: 2.0).",
    )
    ap.add_argument(
        "--wal-path",
        type=Path,
        default=None,
        help="Optional hash-chained SHA-256 JSONL WAL path.",
    )
    ap.add_argument(
        "--api-url",
        default="",
        help="Live sidecar_ctl.py base URL (e.g. http://127.0.0.1:8899) for Mode B2.",
    )
    ap.add_argument(
        "--request-json",
        type=Path,
        default=None,
        help="Base SELFWRITE JSON request (pairs/held_out/steady_prompts) for live Mode B2.",
    )
    ap.add_argument(
        "--slot",
        type=int,
        default=1,
        help="Target 4-slot bank index (0..3) for live Mode B2 tournaments.",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional upper bound on tournament steps.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261222,
        help="Deterministic seed for --dry-run.",
    )
    ap.add_argument(
        "--verify-wal",
        action="store_true",
        help="Only verify an existing --wal-path SHA-256 chain and exit.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --wal-path after verifying its SHA-256 chain.",
    )
    args = ap.parse_args(argv)

    if args.verify_wal:
        if args.wal_path is None:
            ap.error("--verify-wal requires --wal-path")
        ok, count, err = verify_wal_chain(args.wal_path)
        print(json.dumps({"ok": ok, "records": count, "error": err}, indent=2))
        return 0 if ok else 1

    ram_budget_bytes = max(1024, int(float(args.ram_budget_mb) * 1024 * 1024))
    arms = default_tournament_arms()
    oracle = make_sidecar_falsifier()

    if args.dry_run or not args.api_url:
        if not args.dry_run and not args.api_url:
            ap.error("Provide either --dry-run or --api-url <http://host:8899>")
        strategies = build_dry_run_strategies(arms, seed=args.seed)
    else:
        if args.request_json is None:
            ap.error("Live mode (--api-url) requires --request-json <path>")
        base_req = json.loads(args.request_json.read_text(encoding="utf-8"))
        client = SidecarCtlClient(args.api_url)
        strategies = build_live_strategies(client, base_req, arms, slot=args.slot)

    if args.resume and args.wal_path is not None and args.wal_path.is_file():
        eng = SidecarTournamentEngine.resume_from_journal(
            args.wal_path,
            deadline=args.deadline_s,
            strategies=strategies,
            ram_budget_bytes=ram_budget_bytes,
            falsifier=oracle,
        )
    else:
        eng = SidecarTournamentEngine(
            deadline=args.deadline_s,
            strategies=strategies,
            ram_budget_bytes=ram_budget_bytes,
            falsifier=oracle,
            journal_path=args.wal_path,
            safety_margin_s=0.01,
        )

    summary = eng.run(max_steps=args.max_steps)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
