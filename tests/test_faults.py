"""T301 故障注入平台：每種故障可重現（同種子逐位元相同）、不改情境、效果符合物理預測。"""

import numpy as np
import pytest

from sixaxis import faults as F
from sixaxis.rlplace import PlaceEnv, ScriptedPlacePolicy, run_place_episode


@pytest.fixture(scope="module")
def env():
    e = PlaceEnv()
    yield e
    e.close()


def _run(env, specs, seed, record=False):
    inj = F.FaultInjector(env, specs)
    try:
        pol = inj.wrap_policy(ScriptedPlacePolicy(env))
        r = run_place_episode(env, pol, seed, record=record)
        return r, inj.stats(), env.goal.copy(), env.obj_xy0.copy()
    finally:
        inj.close()


def test_spec_validation():
    with pytest.raises(ValueError):
        F.FaultSpec("teleport")
    with pytest.raises(ValueError):
        F.FaultSpec("move", trigger="never")
    with pytest.raises(ValueError):
        F.FaultSpec("gripper", mode="melt")
    assert F.FaultSpec("gripper", mode="no_open").trigger == "open_cmd"
    assert F.FaultSpec("gripper", mode="drop").trigger == "lifted"
    assert set(F.catalogue()) >= {"none", "move", "slip", "noise", "delay", "torque", "grip_no_close"}


def test_theory_helpers():
    assert F.slip_force_min(0.2, 0.8) == pytest.approx(0.2 * 9.81 / 1.6)
    assert F.ramp_lag(0.5, 0.04) == pytest.approx(0.02)
    from sixaxis.robot import SixAxisRobot

    r = SixAxisRobot()
    m = F.derate_margin(r, np.zeros(6), 0.3)
    assert m.shape == (6,) and np.all(m > 0)  # 零位姿：降額 30 % 仍可支撐自重


def test_no_fault_and_uninstall_bitwise(env):
    """無故障不安裝 hook；安裝後 close() 還原 → 與原環境逐位元相同。"""
    seed = 1003
    base = run_place_episode(env, ScriptedPlacePolicy(env), seed, record=True)
    r0, _, _, _ = _run(env, [], seed, record=True)
    _run(env, F.catalogue()["slip"], seed)  # 安裝後還原
    after = run_place_episode(env, ScriptedPlacePolicy(env), seed, record=True)
    for r in (r0, after):
        assert np.array_equal(r["log"]["obj"], base["log"]["obj"])
        assert np.array_equal(r["log"]["q"], base["log"]["q"])
    assert "reset" not in env.__dict__ and "close" not in env.g.__dict__
    assert np.array_equal(env.robot.tau_max, np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0]))


@pytest.mark.parametrize("name", ["move", "slip", "noise", "delay", "torque", "grip_no_close", "grip_no_open",
                                  "grip_drop"])
def test_reproducible_and_scenario_unchanged(env, name):
    specs = F.catalogue()[name]
    seed = 1010
    a, sa, ga, oa = _run(env, specs, seed, record=True)
    b, sb, gb, ob = _run(env, specs, seed, record=True)
    assert sa == sb and sa[0]["fired"]
    assert np.array_equal(a["log"]["obj"], b["log"]["obj"]) and np.array_equal(a["log"]["q"], b["log"]["q"])
    _, _, g0, o0 = _run(env, [], seed)
    assert np.array_equal(ga, g0) and np.array_equal(oa, o0)  # 故障不消耗 env.np_random


def test_level_sampling_per_seed(env):
    specs = [F.FaultSpec("delay", level=(0.02, 0.06)), F.FaultSpec("move", level=(0.02, 0.06))]
    inj = F.FaultInjector(env, specs)
    try:
        lv = []
        for sd in (1, 2, 3):
            env.reset(seed=sd)
            lv.append([s["level"] for s in inj.stats()])
            assert all(0.02 <= x <= 0.06 for x in lv[-1])
            assert env.cmd_delay == int(round(lv[-1][0] / env.dt))
        assert len({tuple(x) for x in lv}) == 3
        rng = np.random.default_rng([2, 301, 0])  # 第 0 個故障的亂數流
        assert lv[1][0] == pytest.approx(rng.uniform(0.02, 0.06))
    finally:
        inj.close()


def test_move_displaces_object(env):
    specs = [F.FaultSpec("move", level=0.04)]
    r, st, _, _ = _run(env, specs, 1020, record=True)
    s = st[0]
    assert s["fired"] and np.linalg.norm(s["vec"]) == pytest.approx(0.04, abs=1e-9)
    assert s["t_fire"] > 0.5  # 最後下降段，不是回合開始
    k = int(round(s["t_fire"] / env.dt_c))  # log 第 k−1 列＝觸發該步移動前、第 k 列＝移動後
    jump = np.linalg.norm(r["log"]["obj"][k, :2] - r["log"]["obj"][k - 1, :2])
    assert jump == pytest.approx(0.04, abs=2e-3)


def test_slip_coulomb_boundary(env):
    """F_low < F_min = m g/(2μ) ≈ 1.23 N → 滑落失敗；F_low 明顯大於 F_min → 仍成功。"""
    fmin = F.slip_force_min(env.part.mass, env.part.friction)
    assert fmin == pytest.approx(1.226, abs=0.01)
    lo, st, _, _ = _run(env, [F.FaultSpec("slip", level=0.4)], 1030)
    hi, _, _, _ = _run(env, [F.FaultSpec("slip", level=4.0)], 1030)
    nom, _, _, _ = _run(env, [], 1030)
    assert st[0]["fired"] and nom["success"]
    assert not lo["success"] and hi["success"]


def test_noise_window_statistics(env):
    sig, t_on, dur = 0.01, 1.0, 2.0
    inj = F.FaultInjector(env, [F.FaultSpec("noise", level=sig, t_on=t_on, duration=dur)])
    try:
        obs, _ = env.reset(seed=1040)
        pol = inj.wrap_policy(ScriptedPlacePolicy(env))
        pol.reset()
        err_in, err_out = [], []
        for _ in range(env.max_steps):
            t = env.k * env.dt_c
            obs, *_ = env.step(pol(obs))
            dev = obs[6:9] - env.last["po"].astype(np.float32)
            (err_in if t_on <= t < t_on + dur else err_out).append(dev)
        err_in, err_out = np.array(err_in), np.array(err_out)
        assert len(err_in) == int(dur / env.dt_c)
        assert np.max(np.abs(err_out)) < 1e-6
        assert np.std(err_in) == pytest.approx(sig, rel=0.2)
        st = inj.stats()[0]
        assert st["t_fire"] == pytest.approx(t_on) and st["t_end"] == pytest.approx(t_on + dur)
    finally:
        inj.close()


def test_delay_ramp_lag(env):
    """斜坡設定點經純延遲 T_d：穩態落後 ≈ q̇_d T_d（無延遲 ≈ 0）。"""
    lags = {}
    for d in (0.0, 0.04):
        inj = F.FaultInjector(env, [F.FaultSpec("delay", level=d)] if d > 0 else [])
        try:
            env.reset(seed=1050)
            for _ in range(15):
                env.step(np.array([0.0, 0.4, 0.0, -1.0]))
            q_prev = env.q_ref.copy()
            env.step(np.array([0.0, 0.4, 0.0, -1.0]))
            u = (env.q_ref - q_prev) / env.dt_c
            q, _ = env.pbr.get_state()
            lags[d] = (env.q_ref - q, u)
        finally:
            inj.close()
    e0, _ = lags[0.0]
    e4, u = lags[0.04]
    i = int(np.argmax(np.abs(u)))
    assert abs(e0[i]) < 0.1 * abs(F.ramp_lag(u[i], 0.04))
    assert e4[i] == pytest.approx(F.ramp_lag(u[i], 0.04), rel=0.15)


def test_torque_derate_and_restore(env):
    inj = F.FaultInjector(env, [F.FaultSpec("torque", level=0.3, trigger="time", t_on=1.0, duration=1.0)])
    try:
        tau0 = env.robot.tau_max.copy()
        obs, _ = env.reset(seed=1060)
        pol = ScriptedPlacePolicy(env)
        pol.reset()
        seen = []
        for _ in range(60):
            obs, *_ = env.step(pol(obs))
            seen.append(env.robot.tau_max[0] / tau0[0])
        assert seen[10] == 1.0 and seen[25] == pytest.approx(0.7) and seen[45] == 1.0
    finally:
        inj.close()


def test_gripper_faults(env):
    # no_close 1 s：閉合指令後 1 s 內指不動，之後重新套用閉合
    inj = F.FaultInjector(env, [F.FaultSpec("gripper", mode="no_close", duration=1.0)])
    try:
        obs, _ = env.reset(seed=1070)
        pol = ScriptedPlacePolicy(env)
        pol.reset()
        s_hist = []
        for _ in range(env.max_steps):
            obs, *_ = env.step(pol(obs))
            st = inj.stats()[0]
            s_hist.append((env.k * env.dt_c, float(np.mean(env.g.finger_pos())), st["t_fire"]))
        t_fire = inj.stats()[0]["t_fire"]
        during = [s for t, s, _ in s_hist if t_fire < t <= t_fire + 0.95]
        after = [s for t, s, _ in s_hist if t_fire + 1.3 < t <= t_fire + 1.6]
        assert t_fire is not None and max(during) < 1e-3 and min(after) > 0.01
    finally:
        inj.close()
    # no_open 永久：放不下 → 失敗；drop：抬升後失電張開 → 物件掉落、失敗
    r, st, _, _ = _run(env, [F.FaultSpec("gripper", mode="no_open")], 1070)
    assert st[0]["fired"] and not r["success"]
    r, st, _, _ = _run(env, [F.FaultSpec("gripper", mode="drop")], 1070)
    assert st[0]["fired"] and not r["success"]


def test_combined_faults_fire_independently(env):
    specs = [F.FaultSpec("delay", level=0.03), F.FaultSpec("noise", level=0.005, t_on=0.5, duration=0.5),
             F.FaultSpec("torque", level=0.3)]
    r, st, _, _ = _run(env, specs, 1080)
    assert all(s["fired"] for s in st)
    assert st[1]["t_end"] == pytest.approx(1.0)
