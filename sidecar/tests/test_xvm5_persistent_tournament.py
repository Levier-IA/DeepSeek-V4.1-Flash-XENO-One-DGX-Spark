"""Unit & falsification tests for XVM v5 Persistent Mode Sidecar Tournament."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xvm5_persistent_tournament as xvm5


def test_parse_deadline_and_clock_phases():
    assert xvm5.parse_deadline("24h") == pytest.approx(86400.0)
    assert xvm5.parse_deadline("30m") == pytest.approx(1800.0)
    assert xvm5.parse_deadline("10s") == pytest.approx(10.0)
    assert xvm5.parse_deadline("250ms") == pytest.approx(0.25)
    assert xvm5.parse_deadline(5) == pytest.approx(5.0)
    for bad in ("0s", "-5s", "abc", 0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            xvm5.parse_deadline(bad)

    assert xvm5.clock_phase(0.0, 100.0, 0, 6) == 0  # EXPLORE
    assert xvm5.clock_phase(34.9, 100.0, 0, 6) == 0  # EXPLORE
    assert xvm5.clock_phase(35.0, 100.0, 0, 6) == 1  # EXPLOIT
    assert xvm5.clock_phase(50.0, 100.0, 6, 6) == 0  # plateau redirect -> EXPLORE
    assert xvm5.clock_phase(75.0, 100.0, 10, 6) == 2  # VERIFY_HARDEN
    assert xvm5.clock_phase(92.0, 100.0, 10, 6) == 3  # SAFE_LAND
    assert xvm5.clock_phase(100.0, 100.0, 10, 6) == 4  # STOP

    assert xvm5.restart_temp(6, 6, 0.5) > 0.0
    assert xvm5.restart_temp(6, 6, 0.75) == 0.0
    assert xvm5.restart_temp(20, 6, 0.95) == 0.0


def test_horizon_guard_prevents_overshoot():
    assert xvm5.should_launch_step(8.0, 10.0, 0.5, 0.5) is True
    assert xvm5.should_launch_step(9.0, 10.0, 0.6, 0.5) is False
    assert xvm5.should_launch_step(9.5, 10.0, 0.5, 0.0) is False
    assert xvm5.should_launch_step(0.0, 0.0, 0.1, 0.0) is False


def test_ucb1_deterministic_exploration_and_exploitation():
    # Visits unvisited arms strictly in index order.
    assert xvm5.select_ucb1_arm([0.0, 0.0, 0.0], [1, 0, 0], 1) == 1
    assert xvm5.select_ucb1_arm([0.0, 0.0, 0.0], [1, 1, 0], 2) == 2
    # After balanced exploration, selects clearly higher-reward arm deterministically.
    assert xvm5.select_ucb1_arm([1.0, 8.0, 2.0], [10, 10, 10], 30, explore_c=1.0) == 1
    # High explore_c boosts under-visited arm.
    assert xvm5.select_ucb1_arm([5.0, 0.8], [50, 1], 51, explore_c=3.0) == 1


def test_xvm5_arena_budget_pin_and_sha256_tamper():
    arena = xvm5.XVMPersistentArena(max_slots=4, ram_budget_bytes=1200, decay=0.05)
    big_blob = "X" * 300
    champ = arena.put("champ_0", 0.90, 1.0, 0.5, {"id": "champ", "blob": big_blob}, 0.1, pin=True)
    for i in range(10):
        arena.put(f"cand_{i}", 0.5 + 0.01 * i, 1.2, 0.01, {"id": i, "blob": big_blob}, 0.2 + i)

    st = arena.stats()
    assert st["hot_bytes"] <= st["ram_budget_bytes"]
    assert st["hot_slots"] <= 4
    assert st["cold_slots"] == 11
    assert st["evictions"] >= 7
    assert st["compression_ratio"] < 0.35

    # Pinned champion must never be evicted and must restore verbatim.
    assert arena.pinned_slot() is not None
    assert arena.pinned_slot().slot_id == champ.slot_id
    assert arena.restore(champ.slot_id)["id"] == "champ"

    # New pin unpins previous champion.
    champ2 = arena.put("champ_1", 0.95, 0.9, 0.05, {"id": "champ2", "blob": big_blob}, 12.0, pin=True)
    assert arena.pinned_slot().slot_id == champ2.slot_id

    # Tampering a cold slab (1-bit flip) must raise ValueError.
    cold_sid = 2
    comp, sha, raw_len, meta = arena._cold[cold_sid]
    bad = bytearray(comp)
    bad[len(bad) // 2] ^= 0x01
    arena._cold[cold_sid] = (bytes(bad), sha, raw_len, meta)
    with pytest.raises(ValueError, match="checksum mismatch"):
        arena.restore(cold_sid)

    # Tampering a hot slot payload must raise ValueError.
    arena.hot[0].payload["id"] = "corrupted"
    with pytest.raises(ValueError, match="checksum mismatch"):
        arena.restore(arena.hot[0].slot_id)


def test_pareto_frontier_archive_non_dominated():
    pf = xvm5.ParetoFrontierArchive()
    assert pf.add(0.80, 1.0, "a", "sha_a", 1) is True
    assert pf.add(0.90, 2.0, "b", "sha_b", 2) is True
    assert pf.add(0.75, 1.5, "dom", "sha_dom", 3) is False  # dominated by a
    assert pf.add(0.90, 2.0, "dup", "sha_b", 4) is False  # duplicate
    # Strictly dominates 'a' (higher score, lower cost) -> prunes 'a'.
    assert pf.add(0.85, 0.8, "c", "sha_c", 5) is True
    labels = [e.label for e in pf.entries]
    assert labels == ["b", "c"]


def test_falsifier_oracle_exhaustive_and_blocks_false_champion():
    oracle = xvm5.make_sidecar_falsifier(max_orth_cos=1e-12, max_rel_frob=0.05)
    # Candidate passes tool_pass_rate & cjk & canary, but violates orth, frob, and refusal.
    bad_payload = {
        "max_orth_cos": 5e-11,
        "max_rel_frob": 0.08,
        "false_refusal_rate": 0.5,
        "tool_pass_rate": 1.0,
        "cjk_leak_chars": 0,
        "canary_pass_rate": 1.0,
        "draft_acc_drop": 0.01,
    }
    ok, fails = oracle.evaluate(bad_payload, 0.99, 0.5)
    assert ok is False
    assert any("orth_cos" in f for f in fails)
    assert any("rel_frob" in f for f in fails)
    assert any("false_refusal_rate" in f for f in fails)
    assert len(fails) == 3

    # Good baseline vs broken high-score candidate inside tournament engine.
    good_payload = {
        "max_orth_cos": 1e-15,
        "max_rel_frob": 0.02,
        "false_refusal_rate": 0.0,
        "tool_pass_rate": 1.0,
        "cjk_leak_chars": 0,
        "canary_pass_rate": 1.0,
        "draft_acc_drop": 0.01,
    }
    strats = [
        xvm5.Strategy("safe_arm", lambda s, p, c: (0.80, 1.0, dict(good_payload), True)),
        xvm5.Strategy("false_champ", lambda s, p, c: (0.99, 0.2, dict(bad_payload), True)),
    ]
    eng = xvm5.SidecarTournamentEngine(deadline="2s", strategies=strats, falsifier=oracle)
    res = eng.run_tournament_round()
    assert res["winner"] == "safe_arm"
    assert res["committed"] is True
    assert eng.champion_score == pytest.approx(0.80)
    assert eng.blocked_false_champions == 1


def test_wal_hash_chain_resume_and_tamper(tmp_path: Path):
    wal = tmp_path / "tournament.wal.jsonl"
    oracle = xvm5.make_sidecar_falsifier()
    arms = xvm5.default_tournament_arms()[:4]
    strats = xvm5.build_dry_run_strategies(arms, seed=42, sleep_s=0.001)

    eng1 = xvm5.SidecarTournamentEngine(
        deadline="10s",
        strategies=strats,
        ram_budget_bytes=8192,
        falsifier=oracle,
        journal_path=wal,
    )
    s1 = eng1.run(max_steps=6)
    assert s1["total_steps"] == 6
    assert s1["champion_verified"] is True

    ok, n_recs, err = xvm5.verify_wal_chain(wal)
    assert ok is True and err is None and n_recs == 7  # 6 steps + safe_land

    # Resume and run 4 more steps continuing the exact hash chain.
    eng2 = xvm5.SidecarTournamentEngine.resume_from_journal(
        wal,
        deadline="10s",
        strategies=strats,
        ram_budget_bytes=8192,
        falsifier=oracle,
    )
    s2 = eng2.run(max_steps=10)
    assert s2["total_steps"] == 10
    assert eng2.verify_champion() is True
    ok2, n_recs2, err2 = xvm5.verify_wal_chain(wal)
    assert ok2 is True and err2 is None and n_recs2 == 12  # +4 steps + safe_land

    # Flip one byte in the middle of the WAL -> must reject!
    lines = wal.read_text(encoding="utf-8").splitlines()
    mid = len(lines) // 2
    target = json.loads(lines[mid])
    target["cand_score"] = float(target.get("cand_score", 0.0)) + 0.001
    lines[mid] = json.dumps(target, separators=(",", ":"))
    tampered = tmp_path / "tampered.wal.jsonl"
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok_t, _n, err_t = xvm5.verify_wal_chain(tampered)
    assert ok_t is False and "mismatch" in (err_t or "")
    with pytest.raises(ValueError, match="WAL hash chain verification failed"):
        xvm5.SidecarTournamentEngine.resume_from_journal(
            tampered, deadline="10s", strategies=strats, falsifier=oracle
        )


def test_cli_dry_run_and_verify_wal(tmp_path: Path, capsys):
    wal = tmp_path / "cli.wal.jsonl"
    rc = xvm5.main(
        [
            "--dry-run",
            "--deadline-s",
            "0.25s",
            "--ram-budget-mb",
            "0.05",
            "--wal-path",
            str(wal),
            "--max-steps",
            "10",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_steps"] >= 1
    assert out["champion_verified"] is True
    assert out["blocked_false_champions"] >= 1
    assert out["xvm_stats"]["hot_bytes"] <= out["xvm_stats"]["ram_budget_bytes"]

    rc2 = xvm5.main(["--verify-wal", "--wal-path", str(wal)])
    assert rc2 == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["ok"] is True
