"""T303 動力學失配（sixaxis/mismatch.py）的測試：受控體 ≠ 控制器模型、理論與量測一致、可重現與還原。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import mismatch as X
from sixaxis.rlrand import RandPlaceEnv, ScriptedRandPlacePolicy

SEED = 1000


@pytest.fixture(scope="module")
def env():
    e = RandPlaceEnv(dr=False)
    yield e
    e.close()


def _episode(env, cond):
    pol = ScriptedRandPlacePolicy(env)
    return X.run_mismatch_episode("randplace", env, pol, SEED, cond)


def _same(a, b):
    for k in ("success", "t_cycle", "acc_mm", "E_cycle", "tau_max", "steps"):
        assert a[k] == b[k], k


def test_nominal_installs_nothing_and_condition_close_restores(env):
    """標稱值不安裝 hook（逐位元同 T207b）；安裝延遲＋頻寬＋縮放後 close，再跑標稱與先前逐位元相同。"""
    base = _episode(env, X.Condition(env, {}))
    for kind in X.LEVELS:
        c = X.Condition(env, {kind: X.NOMINAL[kind]})
        assert all(not p.active for p in c.parts)
        assert env.id_body == env.body and "reset" not in env.__dict__
        c.close()
    c = X.Condition(env, {"link_scale": 2.0, "wn": 12.0, "delay": 0.02})
    assert env.id_cid != env.cid and env.cmd_delay == 10
    _episode(env, c)
    c.close()
    assert env.id_body == env.body and env.id_cid == env.cid and env.cmd_delay == 0
    for lk in range(pb.getNumJoints(env.body, physicsClientId=env.cid)):
        assert pb.getDynamicsInfo(env.body, lk, physicsClientId=env.cid)[0] > 0
    _same(_episode(env, X.Condition(env, {})), base)


def test_unit_scale_with_separate_model_client_matches_exact_model(env):
    """s = 1 強制安裝（逆動力學改由另一個 client 的同一份 URDF 計算）：與模型精確（同 client）結果一致，
    證明換 client 本身不引入誤差。"""
    base = _episode(env, X.Condition(env, {}))
    dm = X.DynMismatch(env, "link_scale", 1.0, force=True)
    try:
        r = X.run_mismatch_episode("randplace", env, ScriptedRandPlacePolicy(env), SEED, X.Condition(env, {}))
    finally:
        dm.close()
    assert r["success"] == base["success"] and r["steps"] == base["steps"]
    assert r["acc_mm"] == pytest.approx(base["acc_mm"], abs=1e-6)
    assert r["E_cycle"] == pytest.approx(base["E_cycle"], rel=1e-9)


@pytest.mark.parametrize("s,wn", [(0.8, 25.0), (3.0, 25.0), (2.0, 12.0)])
def test_gravity_sag_matches_closed_form(env, s, wn):
    """均勻縮放 s：靜止設定點的穩態誤差 q_ref − q = (s − 1) M̂⁻¹ĝ/ω_n²（線性參數化推導，模組說明 1）。
    若受控體縮放未生效或控制器也用了縮放後的模型，誤差會是 0，測試失敗。"""
    dm = X.DynMismatch(env, "link_scale", s, force=True)
    try:
        env.reset(seed=SEED)
        env.kp, env.kd = wn**2, 2 * wn
        env.joint_cmd = lambda v: np.zeros(6)
        for _ in range(60):
            env.step(np.array([0, 0, 0, -1.0, 0]))
        q, _ = env.pbr.get_state()
        M, g = X.model_terms(env, q, env.g.finger_pos())
        pred = X.gravity_sag(M, g, s, wn)
        meas = env.q_ref - q
    finally:
        env.__dict__.pop("joint_cmd", None)
        env.kp, env.kd = 25.0**2, 50.0
        dm.close()
    assert np.max(np.abs(pred)) > 5e-3  # 下垂量本身夠大，比較才有意義
    np.testing.assert_allclose(meas, pred, atol=2e-5 + 1e-3 * np.max(np.abs(pred)))


def test_ramp_response_matches_scaled_second_order_model(env):
    """關節 1（重力不隨 q1 變）斜坡 0.05 rad：PyBullet 響應 vs 一自由度 s q̈ = K_p e + K_d ė；
    s = 3 時 ζ' = 1/√3，超越量由 12.9 %（s = 1，速度前饋造成）增為 25.5 %。"""
    out = {}
    for s in (1.0, 3.0):
        dm = X.DynMismatch(env, "link_scale", s, force=True)
        cmd = {"u": np.zeros(6)}
        env.joint_cmd = lambda v: cmd["u"]
        trace = []
        try:
            env.reset(seed=SEED)
            for _ in range(30):
                env.step(np.array([0, 0, 0, -1.0, 0]))
            q1 = env.pbr.get_state()[0][0]
            env.substep_cb = lambda e: trace.append(e.pbr.get_state()[0][0] - q1)
            cmd["u"] = np.array([0.05 / env.dt_c, 0, 0, 0, 0, 0])
            env.step(np.array([0, 0, 0, -1.0, 0]))
            cmd["u"] = np.zeros(6)
            for _ in range(15):
                env.step(np.array([0, 0, 0, -1.0, 0]))
        finally:
            env.substep_cb = None
            env.__dict__.pop("joint_cmd", None)
            dm.close()
        sim = np.asarray(trace)
        th = X.ramp_response(0.05, s=s, T=len(sim) * env.dt)
        assert np.max(np.abs(sim - th)) < 2e-4  # < 0.4 % of the ramp
        out[s] = sim.max() / 0.05 - 1
    assert out[1.0] == pytest.approx(0.129, abs=0.005)
    assert out[3.0] == pytest.approx(0.255, abs=0.005)


def test_link_rand_reproducible_bounded_and_scenario_unchanged(env):
    """逐連桿 ±a：因子在 [1 − a, 1 + a]、同種子相同、不同種子不同；情境（物件/目標/初始角）與標稱相同。"""
    env.reset(seed=SEED)
    po0, goal0 = env.last["po"].copy(), env.goal.copy()
    dm = X.DynMismatch(env, "link_rand", 0.2)
    try:
        env.reset(seed=SEED)
        f1 = dict(dm.factors)
        assert np.allclose(env.last["po"], po0) and np.allclose(env.goal, goal0)
        v = np.array(list(f1.values()))
        assert v.shape == (10, 2) and np.all((v >= 0.8) & (v <= 1.2)) and np.ptp(v) > 0.05
        m1 = pb.getDynamicsInfo(env.body, 1, physicsClientId=env.cid)[0]
        assert m1 == pytest.approx(dm.nom[1][0] * f1[1][0])
        env.reset(seed=SEED + 1)
        assert dm.factors != f1
        env.reset(seed=SEED)
        assert dm.factors == f1
    finally:
        dm.close()
    assert pb.getDynamicsInfo(env.body, 1, physicsClientId=env.cid)[0] == pytest.approx(dm.nom[1][0])


def test_clip_counter_and_structural_bound(env):
    """s = 2.5、ω_n = 8 遠超結構性邊界 s* ≈ 1.5：外迴路設定點被夾在 q ± e_max（clip_frac > 0）且失敗；
    標稱回合不觸發夾限。clip_boundary 與 gravity_sag 一致：s* 處 max|e_ss| = e_max。"""
    r0 = _episode(env, X.Condition(env, {}))
    assert r0["success"] and r0["clip_frac"] == 0.0
    c = X.Condition(env, {"link_scale": 2.5, "wn": 8.0})
    try:
        r = _episode(env, c)
        env.reset(seed=SEED)
        q, _ = env.pbr.get_state()
        M, g = X.model_terms(env, q)
    finally:
        c.close()
    assert not r["success"] and r["clip_frac"] > 0.1 and r["e_ref_max"] == pytest.approx(0.3, abs=1e-6)
    s_star = X.clip_boundary(M, g, 8.0)
    assert 1.3 < s_star < 1.7
    assert np.max(np.abs(X.gravity_sag(M, g, s_star, 8.0))) == pytest.approx(0.3)


def test_outer_loop_surrogate_theory():
    """一自由度取樣資料代理：無延遲時 ρ < 1；延遲失穩邊界接近連續時間 π/(2K_p) − Δt_c/2（差 < 5 %）；
    ρ 隨延遲（超過 0.1 s 後）與頻寬下降而增加；ω_n 大時趨近理想一階 1 − K_p Δt_c（ω_n 過大則 2 ms
    半隱式 Euler 內環本身失穩，故只取 200）。"""
    r0 = X.spectral_radius()
    assert r0 < 1
    td = X.boundary("delay", 0.0, 0.6)
    assert td == pytest.approx(np.pi / 8 - 0.025, rel=0.05)
    rd = [X.spectral_radius(delay=d) for d in (0.1, 0.15, 0.2, 0.3)]
    assert np.all(np.diff(rd) > 0) and rd[-1] < 1 < X.spectral_radius(delay=0.4)
    rw = [X.spectral_radius(wn=w) for w in (25.0, 8.0, 3.0, 2.0)]
    assert np.all(np.diff(rw) > 0) and rw[-1] < 1
    # 內環理想時 ρ → 1 − K_pΔt_c
    assert X.spectral_radius(wn=200.0) == pytest.approx(1 - 4.0 * 0.05, abs=0.005)
    assert X.settle_steps(0.8) == pytest.approx(np.log(0.06) / np.log(0.8))
    assert X.settle_steps(1.0) == float("inf")
    p = X.inner_params(3.0, 25.0)
    assert p["zeta"] == pytest.approx(1 / np.sqrt(3)) and p["overshoot"] == pytest.approx(0.1085, abs=1e-3)
