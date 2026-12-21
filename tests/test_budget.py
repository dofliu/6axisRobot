"""T602 RL 運算預算縮放：分段協定、排程與 checkpoint（sixaxis/budget.py）。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sixaxis import budget as B


def test_default_budgets_match_ledger():
    """1× 預算取整自 T207 最終模型訓練步數平均（PLAN §7.1），誤差 < 0.3 %；段長 < 1×。"""
    for task, t in B.TASKS.items():
        assert abs(t["B1"] - t["ledger"]) / t["ledger"] < 0.003
        cfg = B.config(task)
        assert B.budget_points(cfg) == [m * t["B1"] for m in (1, 2, 4, 8)]
        assert t["R"] < t["B1"]


def test_session_bounds_cover_budget():
    for task in B.TASKS:
        cfg = B.config(task)
        bounds = B.session_bounds(cfg)
        assert bounds[0][0] == 0 and bounds[-1][1] == 8 * cfg["B1"]
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
        assert all(0 < t1 - t0 <= cfg["R"] for t0, t1 in bounds)
    assert len(B.session_bounds(B.config("randplace"))) == 16  # 8 × 276 000 = 16 × 138 000
    assert len(B.session_bounds(B.config("place"))) == 12  # 1 264 000 = 11 × 112 000 + 32 000
    assert B.session_bounds(B.config("place"))[-1] == (1_232_000, 1_264_000)


def test_chain_names_roundtrip():
    assert [c.name for c in B.CHAINS] == ["rand_s0", "rand_s1", "rand_s2", "place_s0", "place_s1", "place_s2"]
    for c in B.CHAINS:
        assert B.Chain.parse(c.name) == c


def test_plan_slots_longest_remaining_first():
    rem = {"rand_s0": 16, "rand_s1": 16, "rand_s2": 16, "place_s0": 12, "place_s1": 12, "place_s2": 12}
    assert B.plan_slots(rem, 4) == ["rand_s0", "rand_s1", "rand_s2", "place_s0"]
    assert B.plan_slots({"a": 0, "b": 2, "c": 1}, 4) == ["b", "c"]
    # 下界 max(最長鏈, ⌈總段數 / 核數⌉) = max(16, 21) 達到
    assert B.project_runs(rem, 4) == 21
    assert B.project_runs({"a": 5, "b": 1}, 4) == 5
    assert B.project_runs({"a": 0}, 4) == 0


def test_project_runs_matches_lower_bound():
    """最長剩餘優先在單位工時鏈上達到下界 max(max r_i, ⌈Σ r_i / n⌉)（隨機案例）。"""
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = {f"c{i}": int(x) for i, x in enumerate(rng.integers(0, 12, size=rng.integers(1, 8)))}
        n = int(rng.integers(1, 5))
        lb = max(max(r.values()), -(-sum(r.values()) // n))
        assert B.project_runs(r, n) == lb


SMALL = dict(B1=150, R=200, mults=[1, 2], eval_freq=100, eval_seeds=[5000], demo_episodes=1)


@pytest.mark.slow
def test_session_chain_checkpoints_and_snapshots(tmp_path):
    """兩段（200 + 100 步）：步數接續、預算點快照、只存權重的 checkpoint、快照重現評估值、
    組態不同時拒絕接續。"""
    import torch

    from sixaxis.rltrain import evaluate

    r0 = B.run_session("place", 0, tmp_path, verbose=False, **SMALL)
    assert (r0["k"], r0["t0"], r0["t1"]) == (0, 0, 200)
    ck = torch.load(tmp_path / "place_s0_ckpt.pt", weights_only=True)
    assert set(ck) == {"actor", "critic", "log_ent_coef", "num_timesteps", "session"}
    assert ck["num_timesteps"] == 200
    assert (tmp_path / "place_s0_b1_last.pt").exists() and not (tmp_path / "place_s0_b2_last.pt").exists()
    with pytest.raises(ValueError):
        B.run_session("place", 0, tmp_path, verbose=False, **{**SMALL, "R": 100})
    r1 = B.run_session("place", 0, tmp_path, verbose=False, **SMALL)
    assert (r1["k"], r1["t0"], r1["t1"]) == (1, 200, 300)
    assert B.run_session("place", 0, tmp_path, verbose=False, **SMALL) == {"name": "place_s0", "done": True}

    log = json.loads((tmp_path / "place_s0_log.json").read_text())
    assert [c["timesteps"] for c in log["curve"]] == [100, 150, 200, 300]
    assert [s["sigma"] for s in log["sessions"]] == [0, 100]
    assert set(log["budgets"]) == {"1", "2"}
    assert log["budgets"]["1"]["timesteps"] == 150 and log["budgets"]["2"]["timesteps"] == 300
    # best≤B 為 B 以前評估最佳（字典序）
    for m, t in ((1, 150), (2, 300)):
        upto = [c for c in log["curve"] if c["timesteps"] <= t]
        want = max(upto, key=lambda c: (c["success_rate"], c["return_mean"]))
        assert log["budgets"][str(m)]["best"]["timesteps"] == want["timesteps"]
    # 快照讀回後在同一評估集得到相同評估值（確定性策略）
    env = B.make_env("place")
    for m in (1, 2):
        for kind in ("last", "best"):
            model = B.load_actor(B.snapshot_path(tmp_path, "place_s0", m, kind), "place", env=env)
            got = evaluate(model, env, [5000])["return_mean"]
            assert got == log["budgets"][str(m)][kind]["return_mean"]
    env.close()
    st = B.status(B.Chain("place", 0), tmp_path, **SMALL)
    got = (st["sessions_done"], st["remaining"], st["timesteps"], st["budgets_reached"])
    assert got == (2, 0, 300, [1, 2])


@pytest.mark.slow
def test_first_session_equals_rltrain_from_scratch(tmp_path):
    """第 0 段與 rltrain.train(demo_episodes) 從頭訓練逐位元相同（同種子、同超參數、同示範）。"""
    import torch

    from sixaxis.rltrain import load, train

    train(algo="sac", task="place", action_mode="place", total_timesteps=250, wall_budget_s=1e9,
          eval_freq=10_000, eval_seeds=[5000], seed=1, name="ref", models_dir=tmp_path / "a", demo_episodes=1)
    ref = load(tmp_path / "a" / "ref_last.zip", "sac")
    B.run_session("place", 1, tmp_path / "b", verbose=False, B1=250, R=250, mults=[1], eval_freq=10_000,
                  eval_seeds=[5000], demo_episodes=1)
    ck = torch.load(tmp_path / "b" / "place_s1_ckpt.pt", weights_only=True)
    for part in ("actor", "critic"):
        sd = getattr(ref.policy, part).state_dict()
        assert all(torch.equal(sd[k], ck[part][k]) for k in sd)
    assert torch.equal(ref.log_ent_coef.detach(), ck["log_ent_coef"])


@pytest.mark.slow
def test_resume_resets_target_and_optimizer(tmp_path):
    """第 1 段開始：權重＝上一段 checkpoint、critic_target＝critic、Adam 動差為空、回放緩衝只有示範。"""
    import torch

    B.run_session("place", 2, tmp_path, verbose=False, **{**SMALL, "R": 150})
    ck = torch.load(tmp_path / "place_s2_ckpt.pt", weights_only=True)
    env = B.make_env("place")
    model, _ = B._new_model("place", env, 102, {})
    B.load_weights(model, ck)
    tgt, cr = model.policy.critic_target.state_dict(), model.policy.critic.state_dict()
    assert all(torch.equal(tgt[k], cr[k]) and torch.equal(cr[k], ck["critic"][k]) for k in cr)
    assert all(torch.equal(model.policy.actor.state_dict()[k], ck["actor"][k]) for k in ck["actor"])
    assert not model.actor.optimizer.state and not model.critic.optimizer.state
    assert float(model.log_ent_coef) == float(ck["log_ent_coef"])
    env.close()


@pytest.mark.model
def test_eval_actor_reproduces_t207a():
    """預算點評估管線＝T207a：舊 1× 模型只取 actor 權重經 `eval_actor` 評估，與 T207a JSON 的逐回合紀錄
    （成功、週期、精度、能耗、力矩使用率；牆鐘欄位除外）完全相同。RL 取放回合對 numpy 版本敏感（CLAUDE.md），
    T207a 為 numpy 2.4.6。"""
    from pathlib import Path

    if np.__version__ != "2.4.6":
        pytest.skip(f"T207a 報告為 numpy 2.4.6（目前 {np.__version__}）")
    ref = json.loads((Path(__file__).resolve().parents[1] / "docs/test-reports/data/2026-12-02_T207a.json")
                     .read_text())["results"]["randplace"]["sac_rand_demo_s2"]
    seeds = [1000, 1001, 1002, 1003]
    got = B.eval_actor(B.old_actor("randplace", 2), "randplace", seeds)
    want = {r["seed"]: r for r in ref}
    assert {want[s]["success"] for s in seeds} == {True, False}  # 成功與失敗回合都涵蓋
    for g in got:
        w = want[g["seed"]]
        assert {k: v for k, v in g.items() if k not in B.TIMING_KEYS} == \
               {k: v for k, v in w.items() if k not in B.TIMING_KEYS}
