"""T207c 成本量測（sixaxis.cost）的單元測試。"""

import gymnasium as gym
import numpy as np
import pytest

from sixaxis import cost


def test_sloc_ignores_blank_comment_and_docstring():
    src = '''
def f(x):
    """多行
    docstring"""
    # 純註解
    y = (x +
         1)  # 行尾註解

    return y
'''
    # 計入：def 行、y = ( 兩行、return → 4
    assert cost.sloc_text(src) == 4


def test_sloc_of_real_objects_positive_and_class_le_module():
    from sixaxis import rlplace

    n_cls = cost.sloc(rlplace.ScriptedPlacePolicy)
    assert 20 < n_cls < cost.sloc(rlplace)


def test_code_inventory_rl_includes_demo_policy():
    inv = cost.code_inventory()
    for t in ("place", "randplace"):
        # 有示範的 RL 開發量包含整個腳本策略 → 必不小於傳統方法專屬碼
        assert inv[t]["rl_total"] >= inv[t]["trad_total"] + sum(inv[t]["rl_infra"].values())
    assert inv["obstplace"]["trad"]["planning (T110)"] > 0


def _log(task, curve, ts, wall, best, demo=None):
    lg = {"task": task, "algo": "sac", "seed": 0, "timesteps": ts, "wall_s": wall,
          "curve": [{"timesteps": a, "wall_s": b, "success_rate": c} for a, b, c in curve], "best": best}
    if demo:
        lg["demo"] = demo
    return lg


def test_first_reach_and_ledger_aggregation():
    a = _log("place", [(10, 100.0, 0.2), (20, 200.0, 0.6), (30, 300.0, 0.95)], 30, 310.0,
             {"success_rate": 0.95, "timesteps": 30}, {"transitions": 160, "wall_s": 50.0})
    b = _log("place", [(10, 90.0, 0.0)], 10, 90.0, {"success_rate": 0.0, "timesteps": 10})
    assert cost.first_reach(a["curve"], 0.5) == {"timesteps": 20, "wall_s": 200.0}
    assert cost.first_reach(a["curve"], 0.9)["timesteps"] == 30
    assert cost.first_reach(b["curve"], 0.5) is None
    L = cost.training_ledger({"x": a, "y": b}, final={"place": ["x"]})["place"]
    assert L["all"]["n_runs"] == 2 and L["final"]["n_runs"] == 1
    assert L["all"]["timesteps"] == 40 and L["all"]["demo_transitions"] == 160
    assert L["all"]["core_h"] == pytest.approx((310 + 50 + 90) / 3600)
    assert L["final"]["core_h"] == pytest.approx(360 / 3600)
    assert L["runs"]["x"]["steps_per_s"] == pytest.approx(30 / 310)


def test_ledger_on_repo_logs_matches_files():
    logs = cost.load_logs()
    L = cost.training_ledger(logs)
    n = sum(len(v["runs"]) for v in L.values())
    assert n == len(logs)  # 每個 log 都歸到某一任務
    for t, names in cost.FINAL.items():
        assert set(names) <= set(L[t]["runs"])
        assert L[t]["final"]["core_h"] <= L[t]["all"]["core_h"] + 1e-12


def test_dev_sessions_parsing():
    md = "\n".join([
        "## 2026-11-25｜T204 place（第一輪）",
        "## 2026-11-26｜T204 place（最終）",
        "## 2026-11-26（18:37）｜QA T204 抽查",
        "## 2026-11-30｜T206a 環境",
        "## 2026-11-30｜T206b 訓練",
        "## 2026-11-01｜T003 動畫以新外觀重新渲染",
        "- T204 內文不算",
    ])
    assert cost.dev_sessions(md, ["T204"]) == 2
    assert cost.dev_sessions(md, ["T206a"]) == 1
    assert cost.dev_sessions(md, ["T206a", "T206b"]) == 2
    assert cost.dev_sessions(md, ["T206"]) == 0  # 不把 T206a 當作 T206
    assert cost.dev_sessions(md, ["T003"]) == 0


def test_effective_throughput_and_break_even_consistent():
    dt = 0.05
    res = [{"success": True, "t_cycle": 2.0, "steps": 160}, {"success": False, "t_cycle": None, "steps": 160},
           {"success": True, "t_cycle": 4.0, "steps": 160}]
    # 佔用時間 2 + 8 + 4 = 14 s、2 件 → 3600·2/14
    assert cost.effective_throughput(res, dt) == pytest.approx(3600 * 2 / 14)
    t_fast, t_fail, R_ref = 1.5, 8.0, 1 / 4.0
    p = cost.break_even_success(t_fast, R_ref, t_fail)
    R = p / (p * t_fast + (1 - p) * t_fail)
    assert R == pytest.approx(R_ref)
    assert 0 < p < 1
    # 週期與參考相同時需要 100 %
    assert cost.break_even_success(4.0, R_ref, t_fail) == pytest.approx(1.0)


def test_policy_footprint_counts_actor_layers(tmp_path):
    from stable_baselines3 import SAC

    env = gym.make("Pendulum-v1")  # obs 3、act 1
    m = SAC("MlpPolicy", env, policy_kwargs={"net_arch": [8, 8]}, verbose=0, seed=0)
    path = tmp_path / "m.zip"
    m.save(path)
    f = cost.policy_footprint(path)
    # actor：3→8→8，mu 8→1，log_std 8→1
    assert f["actor_macs"] == 3 * 8 + 8 * 8 + 8 + 8
    assert f["params_actor"] == f["actor_macs"] + 8 + 8 + 1 + 1
    n_torch = sum(int(np.prod(p.shape)) for p in m.policy.actor.parameters())
    assert f["params_actor"] == n_torch
    assert f["params_all"] > f["params_actor"] and f["zip_bytes"] == path.stat().st_size


def test_hybrid_throughput():
    p = [{"seed": 0, "success": True, "t_cycle": 1.0, "steps": 100},
         {"seed": 1, "success": False, "t_cycle": None, "steps": 160}]
    f = [{"seed": 0, "success": True, "t_cycle": 4.0, "steps": 160},
         {"seed": 1, "success": True, "t_cycle": 4.0, "steps": 160}]
    h = cost.hybrid_throughput(p, f, 0.05)
    # 1 + (8 + 4) = 13 s、2 件
    assert h["success"] == 1.0 and h["n_fallback"] == 1
    assert h["throughput_h"] == pytest.approx(3600 * 2 / 13)
    h2 = cost.hybrid_throughput(p, f, 0.05, detect_s=2.0)
    assert h2["throughput_h"] == pytest.approx(3600 * 2 / 7)
    with pytest.raises(AssertionError):
        cost.hybrid_throughput(p[::-1], f)
