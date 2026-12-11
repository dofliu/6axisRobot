"""T306a：速度與分離監控（SSM）安全層。"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pybullet as pb
import pytest

from sixaxis import ssm
from sixaxis.commands import Executor
from sixaxis.graspsim import GraspScene
from sixaxis.robot import SixAxisRobot


# ---------------------------------------------------------------------- 公式
def test_protective_distance_and_speed_limit():
    c = ssm.SSMConfig()
    assert c.T_r == pytest.approx(0.10)
    assert ssm.protective_distance(0.0, c) == pytest.approx(c.S0)
    # S_p(v) = v_h(T_r + v/a) + v T_r + v²/2a + C + Z（手算一點）
    v = 1.0
    hand = 1.6 * (0.1 + v / c.a_s) + v * 0.1 + v * v / (2 * c.a_s) + 0.208 + 0.05 + 0.02
    assert ssm.protective_distance(v, c) == pytest.approx(hand)
    # v_limit 是 S_p 的反函數、單調、S < S0 為 0
    assert ssm.v_limit(c.S0 - 1e-6, c) == 0.0
    prev = 0.0
    for S in np.linspace(c.S0 + 1e-3, 3.0, 40):
        vl = ssm.v_limit(S, c)
        assert ssm.protective_distance(vl, c) == pytest.approx(S, abs=1e-9)
        assert vl > prev
        prev = vl
    f = ssm.static_fields(c)
    assert f["R_stop"] == pytest.approx(ssm.protective_distance(c.v_max, c))
    assert f["R_prot"] < f["R_warn"]
    st = ssm.stop_model(1.2, c)
    assert st["T_s"] == pytest.approx(1.2 / c.a_s) and st["S_s"] == pytest.approx(1.44 / (2 * c.a_s))


# ---------------------------------------------------------------------- 速度上界
def test_twists_match_finite_difference():
    r = SixAxisRobot()
    rng = np.random.default_rng(3)
    for _ in range(10):
        q, qd = rng.uniform(-3, 3, 6), rng.uniform(-2, 2, 6)
        V, W, F = ssm.group_twists(r, q, qd)
        h = 1e-7
        F2 = r.link_frames(q + h * qd)
        for g in range(6):
            np.testing.assert_allclose((F2[g][:3, 3] - F[g][:3, 3]) / h, V[g], atol=2e-5)
            dR = F2[g][:3, :3] @ F[g][:3, :3].T
            w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * h)
            np.testing.assert_allclose(w, W[g], atol=2e-5)


def test_envelope_and_speed_bound_vs_pybullet(tmp_path):
    """包絡角點（參考姿態量得、剛性附著）在任意姿態下包住 PyBullet 連桿 AABB；
    速度上界 ≥ 角點實際速度 ≥ PyBullet 連桿質心速度。"""
    s = GraspScene(workcell=True, urdf_path=tmp_path / "a.urdf")
    try:
        geom = ssm.link_geometry(s.sim, s.r)
        rho = [float(np.max(np.linalg.norm(g, axis=1))) for g in geom]
        rng = np.random.default_rng(7)
        for _ in range(15):
            q, qd = rng.uniform(-3, 3, 6), rng.uniform(-2, 2, 6)
            s.sim.set_state(q, qd)
            pb.performCollisionDetection(physicsClientId=s.cid)  # 更新 AABB
            F = s.r.link_frames(q)
            for g, links in enumerate(ssm.GROUPS):
                P = F[g][:3, 3] + geom[g] @ F[g][:3, :3].T
                for lk in links:
                    lo, hi = (np.array(v) for v in pb.getAABB(s.sim.id, lk, physicsClientId=s.cid))
                    assert np.all(lo >= P.min(0) - 1e-6) and np.all(hi <= P.max(0) + 1e-6)
            vb = ssm.speed_bound(s.r, q, qd, rho)
            vc = ssm.corner_speed(s.r, q, qd, geom)
            assert vb >= vc - 1e-9
            for lk in range(6):
                ls = pb.getLinkState(s.sim.id, lk, computeLinkVelocity=1, physicsClientId=s.cid)
                assert np.linalg.norm(ls[6]) <= vb + 1e-9
    finally:
        s.close()


# ---------------------------------------------------------------------- 人員與感測
def test_human_path_and_tracker():
    p = ssm.visit_path((1.0, 0.0), (3.0, 0.0), 1.0, 2.0, t0=0.5)
    assert p.t_end == pytest.approx(0.5 + 2.0 + 2.0 + 2.0)
    np.testing.assert_allclose(p.pos(0.0), [3, 0])
    np.testing.assert_allclose(p.pos(1.5), [2, 0])
    np.testing.assert_allclose(p.pos(3.5), [1, 0])
    np.testing.assert_allclose(p.vel(1.0), [-1, 0])
    np.testing.assert_allclose(p.vel(3.0), [0, 0])
    c = ssm.SSMConfig()
    trk = ssm.Tracker(c, seed=1)
    for k in range(200):
        trk.scan(k * c.T_scan, [(0.0, 0.0)])
    assert trk.read(0.0) is None  # 延遲 T_lat 之前無量測
    m = trk.read(c.T_lat)
    assert m is not None and m[1] == 0.0
    E = np.array([q[2][0] for q in trk.queue])
    assert np.all(np.abs(E) <= 3 * c.sigma_d + 1e-12)
    assert 0.5 * c.sigma_d < np.std(E) < 1.2 * c.sigma_d


# ---------------------------------------------------------------------- 速度覆寫
def _trace(override: bool, tmp_path):
    s = GraspScene(workcell=True, urdf_path=tmp_path / f"o{int(override)}.urdf")
    ex = Executor(s)
    lay = ssm.SSMLayer(s, ex, (), "none") if override else None
    rep = ex.run([{"cmd": "move_l", "tcp": [0.45, 0.0, 0.27], "T": 0.6},
                  {"cmd": "move_j", "tcp": [0.10, 0.40, 0.27]}])
    q = np.array(s.rec["q"])
    s.close()
    return rep, q, lay


def test_override_alpha_one_reproduces_nominal(tmp_path):
    rep0, q0, _ = _trace(False, tmp_path)
    rep1, q1, lay = _trace(True, tmp_path)
    assert rep0.ok and rep1.ok
    assert q0.shape == q1.shape
    # 原播放取 t = k·dt（最後一步可能略超過 T），覆寫版 τ 累加 α·dt 並截在 T：差異只在段尾一步、量級 1e-7 rad
    assert np.max(np.abs(q0 - q1)) < 1e-6
    assert np.median(np.abs(q0 - q1)) < 1e-12
    assert lay.t_alpha0 == 0.0 and lay.t_reduced == 0.0


def test_stop_performance_within_model():
    c = ssm.SSMConfig(v_max=0.95)
    r = ssm.stop_test(2.84, c)  # 第一次搬運的 move_j（carry）加速段後半（v ≈ 0.57 m/s）
    ev = r["event"]
    assert r["ok"] and ev is not None and ev["v0"] > 0.3
    assert ev["T_stop"] <= ev["pred_T"] + c.T_cyc + 1e-9
    assert ev["disp"] <= ev["pred_S"] + 0.002
    assert r["tau_ratio"] < 1.0


# ---------------------------------------------------------------------- 安全性質
@pytest.mark.slow
@pytest.mark.parametrize("policy", ["ssm", "zone"])
def test_intrusion_keeps_separation(policy):
    """1.6 m/s 筆直闖入（假設上限）：運動中真值分離距離 ≥ C（保證：C + Z_d + Z_r − 感測誤差 ≥ C）。"""
    c = ssm.SSMConfig(v_max=0.95)
    out = ssm.run_bench(policy, "in0", v_h=1.6, t0=0.0, n=2, cfg=c)
    assert out["ok"]
    assert out["n_contact_moving"] == 0
    assert out["min_S_moving"] >= c.C
    assert out["n_stops"] >= 1
    assert out["min_S"] < 0.05  # 人員走到 0.30 m（穿過家具）：靜止的手臂與人員重疊不算危害


@pytest.mark.slow
def test_no_monitoring_contacts():
    out = ssm.run_bench("none", "in0", v_h=1.6, t0=0.0, n=2, cfg=ssm.SSMConfig(v_max=0.95))
    assert out["n_contact_moving"] > 0 and out["min_S_moving"] <= 0.0


@pytest.mark.slow
def test_zone_reduced_speed_respected():
    c = ssm.SSMConfig(v_max=0.95)
    out = ssm.run_bench("zone", "near", v_h=1.2, t0=0.0, n=2, cfg=c, keep_log=True)
    L = out["log"]
    f = out["fields"]
    sel = [k for k in range(len(L["t"])) if f["R_prot"] <= L["S_est"][k] < f["R_warn"]
           and abs(L["alpha"][k] - L["target"][k]) < 1e-9 and L["vbar"][k] > 0]
    assert len(sel) > 50
    assert max(L["v"][k] for k in sel) <= c.v_red * 1.05


def test_detach_restores():
    b = ssm.SSMBench("none", ())
    try:
        pre = b.layer._wc_pre
        b.layer.detach()
        assert b.ex.override is None and b.s.wc.pre_step == pre
    finally:
        b.close()


def test_config_window_covers_stop():
    c = ssm.SSMConfig()
    assert c.W >= c.T_r + ssm.stop_model(c.v_max, c)["T_s"]
    c2 = replace(c, a_s=1.0)
    assert c2.W > c.W
    assert math.isclose(ssm.v_limit(c.S0 + 1.0, c), ssm.v_limit(c.S0 + 1.0, replace(c, Z_r=c.Z_r)))
