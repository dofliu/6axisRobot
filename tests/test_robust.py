"""T207b 擾動注入（sixaxis/robust.py）與 PickEnv 控制延遲的測試。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import robust as R
from sixaxis.rlplace import PlaceEnv, ScriptedPlacePolicy, run_place_episode

SEED = 1000


@pytest.fixture(scope="module")
def env():
    e = PlaceEnv()
    yield e
    e.close()


def _fresh(env, kind, level):
    """在共用 env 上安裝擾動；回傳 (pert, 還原函式)。"""
    p = R.Perturbation(env, kind, level)

    def undo():
        for k in ("reset", "step", "_obs"):
            env.__dict__.pop(k, None)
        env.cmd_delay = 0
        env.kp, env.kd = 25.0**2, 50.0

    return p, undo


def test_nominal_levels_install_nothing_and_match_plain_run(env):
    pol = ScriptedPlacePolicy(env)
    base = run_place_episode(env, pol, SEED)
    for kind in R.LEVELS:
        p, undo = _fresh(env, kind, R.NOMINAL[kind])
        assert not p.active and "reset" not in env.__dict__ and env.cmd_delay == 0
        undo()
    r = R.run_robust_episode("place", env, pol, SEED, "push", 0.0, R.Perturbation(env, "push", 0.0))
    assert r["success"] == base["success"] and r["t_cycle"] == base["t_success"]
    assert r["acc_mm"] == pytest.approx(1e3 * base["e_xy_final"], abs=0)


def test_command_delay_holds_setpoint_for_D_substeps(env):
    """延遲 50 ms = 25 子步 = 一整個決策步：第一步內環只看到初始設定點 (q0, 0)，手臂應停在 q0；
    無延遲時同一動作使手臂移動。"""
    a = np.array([1.0, 0.0, 0.0, -1.0])
    out = {}
    for d in (0, 25):
        env.cmd_delay = d
        env.reset(seed=SEED)
        q0, _ = env.pbr.get_state()
        env.step(a)
        q1, _ = env.pbr.get_state()
        out[d] = float(np.max(np.abs(q1 - q0)))
        assert len(env._cmd_buf) == d
    env.cmd_delay = 0
    assert out[25] < 1e-3 < out[0]


def test_push_moves_object_once_without_changing_scenario(env):
    pol = ScriptedPlacePolicy(env)
    env.reset(seed=SEED)
    goal0, obj0 = env.goal.copy(), env.obj_xy0.copy()
    p, undo = _fresh(env, "push", 0.04)
    try:
        moved = []
        orig = env.step

        def spy(a):
            before = env.last["po"].copy()
            out = orig(a)
            moved.append(np.linalg.norm(env.last["po"][:2] - before[:2]))
            return out

        env.step = spy
        run_place_episode(env, pol, SEED)
        env.step = p.step
        assert p.stats["pushed"] and p.stats["t_push"] > 0
        assert np.allclose(env.goal, goal0) and np.allclose(env.obj_xy0, obj0)
        assert np.linalg.norm(p.stats["push_vec"]) == pytest.approx(0.04, abs=1e-9)
        assert sum(m > 0.03 for m in moved) == 1  # 只瞬移一次
    finally:
        undo()


def test_obs_noise_reaches_both_policy_types_and_success_uses_truth(env):
    p, undo = _fresh(env, "obs_noise", 0.01)
    try:
        obs, _ = env.reset(seed=SEED)
        true = env.last["po"]
        assert np.linalg.norm(obs[6:9] - true) > 1e-4  # RL 觀測的物件位置含雜訊
        seen = {}

        class Peek:
            def reset(self):
                pass

            def __call__(self, o):
                seen["po"] = env.last["po"].copy()
                return np.zeros(4)

        pol = p.wrap_policy(Peek())
        pol(obs)
        assert np.allclose(seen["po"], obs[6:9], atol=1e-6)  # 腳本看到與 RL 相同的雜訊位置
        assert env.last["po"] is true  # 呼叫後還原真值
        o2, _ = env.reset(seed=SEED)
        assert np.allclose(o2, obs)  # 同種子雜訊可重現
    finally:
        undo()


def test_mass_friction_servo_parameters_applied(env):
    for kind, lv in (("mass", 2.0), ("friction", 0.1), ("wn", 8.0)):
        p, undo = _fresh(env, kind, lv)
        try:
            env.reset(seed=SEED)
            info = pb.getDynamicsInfo(env.obj, -1, physicsClientId=env.cid)
            if kind == "mass":
                assert info[0] == pytest.approx(2.0)
                assert info[2][2] == pytest.approx(2.0 * (0.05**2 + 0.05**2) / 12, rel=1e-6)
            elif kind == "friction":
                assert info[1] == pytest.approx(0.1)
            else:
                assert env.kp == pytest.approx(64.0) and env.kd == pytest.approx(16.0)
        finally:
            undo()


def test_friction_below_coulomb_limit_drops_part(env):
    """μ_min = m g/(2F) = 0.2·9.81/80 = 0.0245：μ = 0.02 低於門檻，腳本取放無法把物件抬起（不成功），
    μ = 0.04（1.6 倍裕度）則成功。"""
    assert R.mu_min(0.2, 40.0) == pytest.approx(0.0245, abs=1e-4)
    pol = ScriptedPlacePolicy(env)
    res = {}
    for mu in (0.02, 0.04):
        p, undo = _fresh(env, "friction", mu)
        try:
            res[mu] = run_place_episode(env, pol, SEED)
        finally:
            undo()
    assert not res[0.02]["success"] and res[0.04]["success"]


def test_velocity_step_error_formula():
    """e(t) = Δu t e^{−ω t} 的峰值與數值積分一致。"""
    wn, du, dt = 10.0, 0.5, 1e-5
    e = ed = 0.0
    ed = du  # q̈_d = Δu δ(t) → ė(0+) = Δu
    peak = 0.0
    for _ in range(int(1.0 / dt)):
        edd = -2 * wn * ed - wn**2 * e
        ed += edd * dt
        e += ed * dt
        peak = max(peak, e)
    assert R.velocity_step_error(du, wn) == pytest.approx(peak, rel=1e-3)
