"""T208c 恢復策略：理論函式、障礙物故障、標稱逐位元等同 T204 FSM、
各恢復路徑（重抓/等待/重新規劃/重放/退路/升級）。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import faults as F
from sixaxis import recovery as R
from sixaxis.rlplace import PlaceEnv, ScriptedPlacePolicy


@pytest.fixture(scope="module")
def env():
    e = PlaceEnv(max_steps=R.MAX_STEPS)
    yield e
    e.close()


def kinds(r):
    return [ev["kind"] for ev in r["events"]]


def test_theory():
    # 閉合在故障前 → 不失敗；永久故障 → 失敗；故障結束 + 閉合時間 晚於判定時刻 → 失敗
    assert not R.close_fails(0.9, 1.0, 2.0, 0.25, 0.006)
    assert R.close_fails(1.0, 1.0, None, 0.25, 0.006)
    assert R.close_fails(1.0, 1.0, 1.3, 0.25, 0.006)
    assert not R.close_fails(1.0, 1.0, 1.2, 0.25, 0.006)
    assert R.raises_needed(0.05, 0.08, 0.06) == 0
    assert R.raises_needed(0.10, 0.08, 0.06) == 1
    assert R.raises_needed(0.16, 0.08, 0.06) == 2
    assert R.impact_speed(0.085) == pytest.approx(np.sqrt(2 * 9.81 * 0.085))


def test_obstacle_fault_midpoint_and_cleanup(env):
    n0 = pb.getNumBodies(physicsClientId=env.cid)
    inj = F.FaultInjector(env, [F.FaultSpec("obstacle", level=0.12)])
    try:
        env.reset(seed=1003)
        xy0, g = env.obj_xy0.copy(), env.goal.copy()
        assert len(inj.obstacles) == 1
        p, _ = pb.getBasePositionAndOrientation(inj.obstacles[0], physicsClientId=env.cid)
        np.testing.assert_allclose(p[:2], 0.5 * (xy0 + g[:2]), atol=1e-9)
        aabb = pb.getAABB(inj.obstacles[0], physicsClientId=env.cid)
        assert aabb[1][2] - aabb[0][2] == pytest.approx(0.12, abs=1e-3)
        env.reset(seed=1003)  # 重設時舊障礙物移除、重建一個
        assert len(inj.obstacles) == 1
        assert pb.getNumBodies(physicsClientId=env.cid) == n0 + 1
    finally:
        inj.close()
    assert pb.getNumBodies(physicsClientId=env.cid) == n0
    env.reset(seed=1003)  # 情境不受故障影響
    np.testing.assert_array_equal(env.obj_xy0, xy0)
    np.testing.assert_array_equal(env.goal, g)


def test_nominal_identical_to_t204_fsm(env):
    a = R.run_recovery_episode(env, ScriptedPlacePolicy(env), 1000, record=True)
    b = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env), 1000, record=True)
    c = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env, recover=False), 1000, record=True)
    np.testing.assert_array_equal(a["log"]["q"], b["log"]["q"])
    np.testing.assert_array_equal(a["log"]["q"], c["log"]["q"])
    assert a["success"] and b["success"]
    assert kinds(b) == ["verified"] and not b["escalated"]
    # 標稱持握時追蹤誤差 < 碰撞門檻的 60 %（速度步階暫態峰值 Δq̇/(e ω_n)）
    assert b["trk_max"] < 0.6 * R.RecoveryConfig().e_col


def test_no_close_regrasp_matches_window_model(env):
    spec = [F.FaultSpec("gripper", mode="no_close", duration=1.0)]
    plain = R.run_recovery_episode(env, ScriptedPlacePolicy(env), 1001, spec)
    assert not plain["success"]
    r = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env), 1001, spec)
    assert r["success"] and not r["escalated"]
    st = r["faults"][0]
    cfg = R.RecoveryConfig()
    T_chk = (cfg.n_check - 1) * env.dt_c
    pred = [R.close_fails(tc, st["t_fire"], st["t_end"], T_chk, 0.006) for tc in r["t_closes"]]
    assert kinds(r).count("no_close") == sum(pred) >= 1
    assert not pred[-1]  # 最後一次閉合在故障窗外


def test_slip_permanent_escalates(env):
    r = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env), 1002, R.scenarios()["slip_perm"])
    assert not r["success"] and r["escalated"]
    assert r["reason"].endswith("max_grasp")
    assert len(r["t_closes"]) == R.RecoveryConfig().N_grasp
    assert env.grip_cmd == 0  # 手中無物件 → 張爪上升停住


def test_no_open_waits_instead_of_dropping(env):
    spec = [F.FaultSpec("gripper", mode="no_open", duration=1.0)]
    plain = R.run_recovery_episode(env, ScriptedPlacePolicy(env), 1004, spec)
    r = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env), 1004, spec)
    assert max(plain["h_release"]) > 0.03  # T301：夾著物件退離後才掉下
    assert r["success"] and max(r["h_release"]) < 0.01
    assert kinds(r)[:2] == ["no_open", "opened"]


def test_obstacle_replan_raises(env):
    h = 0.12
    spec = [F.FaultSpec("obstacle", level=h)]
    r = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env), 1008, spec)
    assert r["success"]
    assert kinds(r).count("collision") == R.raises_needed(h, 0.08, R.RecoveryConfig().dh)


def test_bump_replace(env):
    spec = [F.FaultSpec("move", level=0.04, trigger="released")]
    plain = R.run_recovery_episode(env, ScriptedPlacePolicy(env), 1006, spec)
    r = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env), 1006, spec)
    assert not plain["success"]
    assert r["success"] and kinds(r) == ["misplaced", "verified"]


class _Idle:
    """不動的「RL」：觸發逾時退路。"""

    def reset(self):
        pass

    def __call__(self, obs):
        return np.zeros(4)


def test_fallback_timeout_takeover(env):
    pol = R.FallbackPolicy(env, _Idle())
    r = R.run_recovery_episode(env, pol, 1007)
    assert r["fallback"] and r["trigger"] == "timeout"
    assert r["t_fallback"] == pytest.approx(R.RecoveryConfig().T_rl)
    assert r["success"] and kinds(r)[-1] == "verified"


def test_escalate_keeps_object_in_hand(env):
    cfg = R.RecoveryConfig(N_replan=0)
    spec = [F.FaultSpec("obstacle", level=0.12)]
    r = R.run_recovery_episode(env, R.RecoveryPlacePolicy(env, cfg), 1008, spec)
    assert r["escalated"] and r["reason"] == "collision:max_replan"
    assert env.grip_cmd > 0 and env.last["grasped"]  # 安全停止時不在空中放掉物件
    assert not r["h_release"]


def test_fallback_no_open_waits_in_place(env):
    """主策略放不開（no_open）→ 退路原地等待張開，不把卡在指間的物件帶走再掉下（修正前高 51 cm 落下）。"""
    spec = [F.FaultSpec("gripper", mode="no_open", duration=1.5)]
    plain = R.run_recovery_episode(env, ScriptedPlacePolicy(env), 1004, spec)
    pol = R.FallbackPolicy(env, ScriptedPlacePolicy(env))
    r = R.run_recovery_episode(env, pol, 1004, spec)
    assert max(plain["h_release"]) > 0.05
    assert r["fallback"] and r["trigger"] == "no_open"
    # 主策略在判定窗（0.2 s）內已開始退離 → 最多帶起 ≈ 2 cm 才停住等待
    assert r["success"] and max(r["h_release"]) < 0.025
    assert "opened" in kinds(r)
