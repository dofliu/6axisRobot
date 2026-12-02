"""T207a 統一比較框架 `sixaxis.compare` 的測試：能耗積分的物理正確性（功–能定理）、統計工具、
包裝不改變回合結果。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import compare as C
from sixaxis.rlenv import PlannerPolicy, ReachEnv, run_episode


def potential(env) -> float:
    """手臂各連桿重力位能 Σ m_j g z_cj（PyBullet 連桿質心世界座標）。"""
    U = 0.0
    for j in range(pb.getNumJoints(env.body, physicsClientId=env.cid)):
        m = pb.getDynamicsInfo(env.body, j, physicsClientId=env.cid)[0]
        z = pb.getLinkState(env.body, j, computeForwardKinematics=1, physicsClientId=env.cid)[0][2]
        U += m * 9.81 * z
    return U


def kinetic(env) -> float:
    T = 0.0
    for j in range(pb.getNumJoints(env.body, physicsClientId=env.cid)):
        m, _, I_loc, *_ = pb.getDynamicsInfo(env.body, j, physicsClientId=env.cid)
        st = pb.getLinkState(env.body, j, computeLinkVelocity=1, computeForwardKinematics=1,
                             physicsClientId=env.cid)
        v, w = np.array(st[6]), np.array(st[7])
        R = np.array(pb.getMatrixFromQuaternion(st[1])).reshape(3, 3)
        T += 0.5 * m * v @ v + 0.5 * w @ (R @ np.diag(I_loc) @ R.T) @ w
    return T


def test_energy_meter_work_energy_theorem():
    """有號功 W = Σ τ·q̇ Δt 應等於 ΔT + ΔU_g（無阻尼剛體鏈）；|W| ≤ E ≤ E_joint。"""
    env = ReachEnv(action_mode="joint")
    pol = PlannerPolicy(env)
    obs, _ = env.reset(seed=1003)
    pol.reset()
    meter = C.EnergyMeter(env)
    U0, T0 = potential(env), kinetic(env)
    for _ in range(30):
        obs, *_ = env.step(pol(obs))
    dU, dT = potential(env) - U0, kinetic(env) - T0
    meter.detach()
    assert abs(dU) > 1.0  # 確實有升降
    # 矩形法（Δt = 2 ms）積分誤差：容許 2 % 或 0.05 J
    assert meter.W == pytest.approx(dU + dT, rel=0.02, abs=0.05)
    assert meter.E >= abs(meter.W) - 1e-9
    assert meter.E_joint >= meter.E - 1e-9
    env.close()


def test_wrapper_does_not_change_episode():
    """能耗/計時包裝不改變回合（同種子結果逐位元一致），且週期時間/精度對應原指標。"""
    env = ReachEnv(action_mode="joint")
    pol = PlannerPolicy(env)
    r0 = run_episode(env, pol, 1000)
    r1 = C.run_compare_episode("reach", env, pol, 1000)
    assert r1["success"] == r0["success"] and r1["t_cycle"] == r0["t_success"]
    assert r1["acc_mm"] == pytest.approx(1e3 * r0["d_final"])
    assert r1["tau_max"] == pytest.approx(r0["tau_ratio"])
    assert r1["E_cycle"] is not None and 0 < r1["E_cycle"] <= r1["E_ep"] + 1e-12
    assert r1["tau_max_cycle"] <= r1["tau_max"] + 1e-12
    assert r1["ms_mean"] > 0 and r1["compute_s"] > 0
    # 包裝已卸除：之後的回合再跑一次也一致
    r2 = run_episode(env, pol, 1000)
    assert r2["t_success"] == r0["t_success"] and r2["d_final"] == r0["d_final"]
    env.close()


def test_obst_energy_close_to_t206a_approx():
    """逐子步積分與 T206a（每控制週期最後子步 × 50 ms）近似在規劃基準的平順運動下相近（±25 %）。"""
    env, pol = C.make("obstplace", "via")
    r = C.run_compare_episode("obstplace", env, pol, 1001)
    assert r["E_ep"] > 0
    assert r["E_ep_t206a"] == pytest.approx(r["E_ep"], rel=0.25)
    env.close()


def test_mcnemar_exact():
    a = [True] * 10 + [False] * 6
    b = [True] * 16
    m = C.mcnemar_exact(a, b)
    assert (m["n10"], m["n01"]) == (0, 6)
    assert m["p"] == pytest.approx(2 * 0.5**6)
    assert C.mcnemar_exact([True, False], [True, False])["p"] == 1.0


def _fake(seed, ok, t, E, acc=1.0, tau=0.3):
    return {"seed": seed, "success": ok, "collision": False, "t_cycle": t if ok else None, "acc_mm": acc,
            "tau_max": tau, "tau_max_cycle": tau if ok else None, "E_cycle": E if ok else None,
            "E_joint_cycle": E if ok else None, "E_ep": E, "ms_mean": 0.1, "ms_max": 0.2, "compute_s": 0.01,
            "wall_s": 0.1}


def test_summarize_and_paired():
    rng = np.random.default_rng(0)
    trad = [_fake(s, True, 2.0 + 0.1 * rng.random(), 10.0) for s in range(40)]
    rl = [_fake(s, s % 4 != 0, 1.5 + 0.1 * rng.random(), 12.0) for s in range(40)]
    S = C.summarize(rl)
    assert S["k"] == 30 and S["success_rate"] == 0.75
    assert S["wilson"][0] < 0.75 < S["wilson"][1]
    assert S["t_cycle_mean"] == pytest.approx(np.mean([r["t_cycle"] for r in rl if r["success"]]))
    P = C.paired_stats(trad, rl)
    assert P["n_both"] == 30 and P["mcnemar"]["n10"] == 10 and P["mcnemar"]["n01"] == 0
    assert P["t_cycle"]["diff_mean"] < -0.3 and P["t_cycle"]["p_t"] < 1e-6
    assert P["E_cycle"]["ratio_of_means"] == pytest.approx(1.2)
    assert np.isnan(P["E_cycle"]["p_t"])  # 差值全相同 → t 檢定無定義
    # 但 Wilcoxon 仍有定義：30 個同號非零差值 → 極顯著（QA 2026-12-02 回歸）
    assert P["E_cycle"]["p_wilcoxon"] < 1e-6
    # 差值全為 0 → 兩種檢定皆不做
    same = [_fake(s, True, 2.0, 10.0) for s in range(10)]
    Z = C.paired_stats(same, same)
    assert np.isnan(Z["E_cycle"]["p_t"]) and np.isnan(Z["E_cycle"]["p_wilcoxon"])
    assert Z["E_cycle"]["diff_mean"] == 0.0


def test_make_all_traditional_baselines():
    for task in C.TASKS:
        env, pol = C.make(task, C.TRAD[task])
        assert callable(pol)
        if hasattr(pol, "close"):
            pol.close()
        env.close()
