"""F011b：RL 環境的指令加速度限制（`acc_max`）、每軸位置誤差夾限、鬆爪接觸修正，以及 F011b 訓練設定。"""

import numpy as np
import pytest

from sixaxis import drivetrain as DT
from sixaxis.rlplace import PlaceEnv, ScriptedPlacePolicy, run_place_episode


def _roll(env, seed=7000, n=40, k=0):
    """固定亂數動作；回傳逐步 (q_ref, 觀測, 獎勵)。"""
    rng = np.random.default_rng(k)
    env.reset(seed=seed)
    out = []
    for _ in range(n):
        o, r, term, trunc, info = env.step(rng.uniform(-1, 1, 4))
        out.append(np.concatenate([env.q_ref, o, [r, info["tau_ratio"]]]))
        if term or trunc:
            break
    return np.array(out)


@pytest.fixture(scope="module")
def train_env():
    env = PlaceEnv(**DT.TRAIN_KW)
    yield env
    env.close()


def test_defaults_bit_identical():
    """純量 e_max 與 6 個相同值等價；預設沒有加速度限制、沒有鬆爪修正。"""
    a, b = PlaceEnv(), PlaceEnv(e_max=[0.30] * 6)
    try:
        assert a.acc_max is None and a.g.release_fix is None
        assert np.array_equal(_roll(a), _roll(b))
    finally:
        a.close()
        b.close()


def test_ramp_limits_and_continuity(train_env):
    """每控制步的速度改變 ≤ acc_max Δt（沒被夾住的軸），Δu 方向不變；設定點位置與積分一致。"""
    env, rng = train_env, np.random.default_rng(1)
    env.reset(seed=1)
    lim, dt = env.acc_max * env.dt_c, env.dt_c
    for blocked in (False, True):
        for _ in range(200):
            env.u_ref = rng.uniform(-1.0, 1.0, 6)
            env.q_ref = np.asarray(env.q_home, float).copy()
            u, u_old = rng.uniform(-1.5, 1.5, 6), env.u_ref.copy()
            q_new, u0, a = env._ramp(u, env.q_ref.copy(), np.zeros(6) if blocked else u_old)
            f = min(1.0, float(np.min(lim / np.abs(u - u_old))))
            free = np.abs(env.q_ref + (u_old + 0.5 * f * (u - u_old)) * dt - q_new) < 1e-12
            du = env.u_ref - u_old
            assert np.allclose(du[free], f * (u - u_old)[free])
            assert np.all(np.abs(du[free]) <= lim[free] * (1 + 1e-9))
            assert np.allclose(env.q_ref + u0 * dt + 0.5 * a * dt**2, q_new, atol=1e-14)
            if blocked:  # 手臂不動時設定點最多領先 e_max
                assert np.all(np.abs(q_new - env.q_ref) <= env.e_max + 1e-12)
            else:  # 跟得上時夾限不作用
                assert free.all()


def test_ramp_reaches_command(train_env):
    """手臂跟得上時，指令固定後幾個控制步內到達、之後等速；速度高於 e_max/Δt 也不受夾限影響。"""
    env = train_env
    env.reset(seed=2)
    u = np.array([1.0, -0.8, 0.6, 0.5, -0.4, 0.3])
    assert np.any(np.abs(u) * env.dt_c > env.e_max)
    n = int(np.ceil(np.max(np.abs(u) / (env.acc_max * env.dt_c))))
    for _ in range(n):
        env.q_ref, _, a = env._ramp(u, env.q_ref, env.u_ref)
    assert np.allclose(env.u_ref, u)
    _, u0, a = env._ramp(u, env.q_ref, env.u_ref)
    assert np.allclose(a, 0) and np.allclose(u0, u)


def test_random_actions_do_not_saturate(train_env):
    """最激烈的亂數動作：只加轉子與手指限速時力矩飽和；加上 F011b 的限制後不飽和。"""
    full = PlaceEnv(rotor=1.0, finger_vmax=DT.V_FINGER)
    try:
        sat = np.mean([np.mean(_roll(full, k=k)[:, -1] >= 1.0) for k in range(3)])
    finally:
        full.close()
    new = [_roll(train_env, k=k)[:, -1] for k in range(3)]
    assert sat > 0.3
    assert max(x.max() for x in new) < 1.0


def test_scripted_and_release_fix(train_env):
    """腳本基準在訓練環境仍能完成；鬆爪修正已安裝且重設後設定點速度歸零。"""
    assert train_env.g.release_fix is not None
    pol = ScriptedPlacePolicy(train_env)
    r = [run_place_episode(train_env, pol, s) for s in (7000, 7001, 7002)]
    assert all(x["success"] for x in r)
    train_env.reset(seed=3)
    assert np.all(train_env.u_ref == 0)


def test_acc_max_validation():
    with pytest.raises(ValueError):
        PlaceEnv(acc_max=0.0)


def test_train_settings_have_basis():
    """ACC_TRAIN 約為工作區內可用加速度的一半；同時全軸加速時力矩 ≤ 0.8 × 額定；E_TRAIN 對應同一加速度。"""
    import sys

    sys.path.insert(0, "scripts")
    import f011b_report as F

    m = F.limits(n=60, seed=5)
    assert max(m["ratio"]) < 0.56 and m["worst_tau_ratio"] < 0.80
    assert np.allclose(np.array(DT.E_TRAIN) * 25.0**2, DT.ACC_TRAIN, rtol=0.01)
    assert DT.TRAIN_KW["rotor"] == 1.0 and DT.TRAIN_KW["finger_vmax"] == 0.15


def _report():
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "docs/test-reports/data/2026-12-31_F011b.json"
    return json.loads(p.read_text())


def test_report_criteria_recomputed():
    """T1–T3 由報告 JSON 的逐回合資料重算；修正後環境＋指令限制的所有回合都沒有超限。"""
    M = _report()
    R, G = M["rows"], M["groups"]
    rate = {k: np.mean([r["success"] for r in v]) for k, v in R.items()}
    new = np.mean([rate[f"train/new_last_s{s}"] for s in range(3)])
    old = np.mean([rate[f"base/old_last_s{s}"] for s in range(3)])
    assert np.isclose(new - old, M["T1"]["d_test"]) and M["T1"]["d_test"] < -0.10 and not M["T1"]["hold"]
    tr = [r for k, v in R.items() if k.startswith("train/") for r in v]
    assert len(tr) == 21 * 200 and not any(r["over"] or r["peak"] > 180.0 for r in tr)
    assert M["T2"]["hold"] and M["T2"]["over"]["k"] == 0

    def thr(k):  # 有效產能（T207c 定義）
        t = sum(r["t_cycle"] if r["success"] else 0.05 * r["steps"] for r in R[k])
        return 3600.0 * sum(r["success"] for r in R[k]) / t

    assert all(np.isclose(thr(k), G[k]["rate"]) for k in R)
    best = max(thr(k) for k in R if k.startswith("train/new_")) / thr("train/scripted")
    assert np.isclose(best, M["T3"]["rate"]["new"]["ratio"]) and best < 1 and not M["T3"]["hold"]


@pytest.mark.model
def test_new_model_reproduces_report():
    """models/f011b 的段末模型在訓練環境逐回合重現報告（numpy 2.4.6）。"""
    import sys

    sys.path.insert(0, "scripts")
    import f011b_report as F

    env = PlaceEnv(**DT.TRAIN_KW)
    try:
        pol = F._policy(env, "new_last_s2")
        for r in _report()["rows"]["train/new_last_s2"][:6]:
            e = run_place_episode(env, pol, r["seed"])
            assert (e["success"], e["steps"]) == (r["success"], r["steps"])
    finally:
        env.close()
