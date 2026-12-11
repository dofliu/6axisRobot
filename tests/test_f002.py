"""F002：指尖預觸防護下降＋閉合前指間檢查（`sixaxis/pretouch.py`、`TaskCell._pick_bench`）。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis.graspsim import WN
from sixaxis.gripper import FINGER_LINKS, PAD_L, PAD_T, PAD_Z0
from sixaxis.guard import GuardCell, GuardConfig, run_guard_cell
from sixaxis.ordercell import run_order
from sixaxis.pretouch import (
    JAW_N,
    PAD_W,
    PT_INSET,
    PT_NX,
    PT_NY,
    PT_ORIGIN,
    PreTouch,
    jaw_verdict,
    latency_bounds,
    push_trial,
    stop_distance,
    stop_travel_discrete,
)
from sixaxis.taskcell import CellConfig, TaskCell

XS = np.linspace(-PAD_W / 2 + PT_INSET, PAD_W / 2 - PT_INSET, PT_NX)


def _cyl_profile(xc, ey, r=0.025, half_open=0.040):
    """圓柱（軸鉛直、中心在夾爪座標 (x_c, e_y)）對兩指墊內面各欄的距離（解析式），3 列相同。"""
    out = []
    for s in (1, -1):
        p = []
        for x in XS:
            dx = x - xc
            p.append(np.inf if abs(dx) >= r else half_open - (s * ey + np.sqrt(r * r - dx * dx)))
        out.append(p)
    return np.repeat(np.array(out)[:, :, None], 3, axis=2)


def test_flags_default():
    assert CellConfig().pretouch is True
    import inspect

    assert inspect.signature(run_guard_cell).parameters["f002"].default is True
    assert inspect.signature(run_order).parameters["f002"].default is True


def test_jaw_verdict_analytic_profiles():
    """(1) 中線命中、(2) 閉合方向偏心、(3) 曲面切點：以圓柱/平面解析輪廓檢查判據與門檻位置。"""
    assert jaw_verdict(_cyl_profile(0.0, 0.0))["ok"]
    assert jaw_verdict(_cyl_profile(0.005, 0.004))["ok"]
    # 閉合方向偏心 10 mm > 8 mm
    v = jaw_verdict(_cyl_profile(0.0, 0.010))
    assert not v["ok"] and v["why"] == "jaw_offset" and v["e_y_mm"] == pytest.approx(10.0, abs=1e-6)
    # 切點在指墊邊外（T208d seed 4 推移後的幾何：沿指墊寬 18 mm）
    v = jaw_verdict(_cyl_profile(0.018, 0.0))
    assert not v["ok"] and v["why"] == "jaw_edge"
    # 拒絕邊界約在切點 x_c ≈ 9–10 mm（指墊半寬 10 mm）
    oks = [jaw_verdict(_cyl_profile(xc, 0.0))["ok"] for xc in (0.0, 0.004, 0.008, 0.009, 0.010, 0.012, 0.016)]
    assert oks == [True, True, True, True, False, False, False]
    # 物件沒有跨過指墊中線
    d = np.full((2, PT_NX, 3), np.inf)
    assert jaw_verdict(d)["why"] == "jaw_absent"
    # 平面（方塊面）只覆蓋指墊一半、偏航 3°：平坦 → 不受切點判據限制
    flat = np.full((2, PT_NX, 3), np.inf)
    for i in range(2):
        for k, x in enumerate(XS):
            if x >= -0.001:
                flat[i, k, :] = 0.012 + np.tan(np.radians(3)) * x
    assert jaw_verdict(flat)["ok"]


def test_pretouch_ray_geometry():
    """光束起點落在指墊下緣面內（下方 PT_ORIGIN）、方向＝工具 z；朝內光束起點在內面外側、方向指向中線。"""
    c = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0))
    try:
        sen = c.pt_sensor
        P, D = sen.rays()
        assert P.shape == (2 * PT_NX * PT_NY, 3)
        n = PT_NX * PT_NY
        for k, lk in enumerate(FINGER_LINKS):
            s = pb.getLinkState(c.s.sim.id, lk, computeForwardKinematics=1, physicsClientId=c.s.cid)
            R = np.array(pb.getMatrixFromQuaternion(s[5])).reshape(3, 3)
            loc = (P[k * n:(k + 1) * n] - np.asarray(s[4])) @ R
            assert np.all(np.abs(loc[:, 0]) <= PAD_W / 2 + 1e-9)
            assert np.all(np.abs(loc[:, 1]) <= PAD_T / 2 + 1e-9)
            assert np.allclose(loc[:, 2], PAD_Z0 + PAD_L + PT_ORIGIN)
            assert np.allclose(D[k * n:(k + 1) * n], R[:, 2])
        # 工具朝下：光束朝 −z
        assert np.allclose(D[:, 2], -1.0, atol=1e-6)
        Pj, Dj = sen.jaw_rays()
        mid = np.mean(Pj, axis=0)
        # 兩指朝內光束方向相反，且由起點指向兩指中線
        assert np.allclose(Dj[0], -Dj[-1])
        assert np.all(np.einsum("ij,ij->i", mid - Pj, Dj) > 0)
        d = sen.read(noise=False)
        assert d.shape == (2 * n,)
    finally:
        c.close()


def test_stop_model_helpers():
    lo, hi = latency_bounds()
    assert lo == pytest.approx(0.005) and hi == pytest.approx(0.009)
    assert stop_distance(0.5, WN, 0.0) == pytest.approx(0.5 / 60.0)
    # 停止行程：連續解 v/ω_n；離散（1 ms 零階保持＋半隱式 Euler）在 dt → 0 時收斂到連續解
    d = stop_travel_discrete(1.0, WN)
    assert d == pytest.approx(1.0 / WN, rel=0.05)
    fine = stop_travel_discrete(1.0, WN, dt=1e-5, n=100000)
    assert fine == pytest.approx(1.0 / WN, rel=0.005)


@pytest.mark.slow
def test_push_under_pad_stops_before_contact():
    """控制情境：下降中指墊下緣離圓柱頂 30 mm 時，圓柱被推到指墊正下方（沿閉合軸 45 mm）。
    預觸：在接觸前停止（無接觸力、圓柱直立）、延遲在取樣＋去彈跳範圍內、超越量與 v/(e ω_n) 相符；
    無預觸（F001 行為）：指墊落在圓柱上並把它壓倒。"""
    new = push_trial("green", h=0.03, push=(0.0, 0.045), pretouch=True)
    assert new["fired"] and new["aborted"] and new["stage"] == "descent"
    assert not new["contact"] and new["f_max"] == 0.0
    assert new["tilt_deg"] < 1.0 and new["gap_true_mm"] > 10.0
    lo, hi = latency_bounds()
    assert lo - 1e-9 <= new["latency"] <= hi + 1e-3
    assert new["travel_mm"] == pytest.approx(new["travel_pred_mm"], rel=0.1)
    # 離散時間（1 ms 零階保持＋半隱式 Euler）停止行程與量測相符到 3 %
    assert new["travel_mm"] == pytest.approx(1e3 * stop_travel_discrete(new["v_stop"], WN), rel=0.03)
    # 停止的峰值力矩在額定內（設定點取前方 q̇/ω_n，峰值減速度 ω_n|q̇|）
    assert new["stop_tau_ratio"] < 1.0
    old = push_trial("green", h=0.03, push=(0.0, 0.045), pretouch=False)
    assert old["fired"] and not old["aborted"]
    assert old["contact"] and old["tilt_deg"] > 45.0


@pytest.mark.slow
def test_jaw_check_rejects_offcenter_cylinder():
    """控制情境：T208d move seed 4 的推移幾何（沿指墊寬 18 mm、沿閉合軸 13 mm，圓柱不在指墊正下方）。
    下降預觸看不到（不在指墊下），閉合前指間檢查拒絕 → 不閉合、圓柱不被推倒；舊行為閉合時把圓柱推倒。"""
    new = push_trial("green", h=0.05, push=(0.018, 0.013), pretouch=True)
    assert new["aborted"] and new["stage"] in ("jaw_offset", "jaw_edge")
    assert not new["contact"] and new["tilt_deg"] < 1.0
    old = push_trial("green", h=0.05, push=(0.018, 0.013), pretouch=False)
    assert not old["ok"] and old["tilt_deg"] > 5.0


@pytest.mark.slow
def test_nominal_pick_bitwise_identical():
    """沒有推移時，預觸只讀感測（含指間取樣，不額外推進模擬）：一次取料的物理軌跡與時間逐位元相同。"""
    res = []
    for pt in (False, True):
        c = TaskCell(ccfg=CellConfig(policy="bt", seed=2, T_m=15.0, pretouch=pt))
        try:
            c._camera()
            det = next(d for d in c.dets if d.cls in ("green", "blue") and c._grasp_psi(d) is not None)
            it = c._item({"assoc": c._assoc(c.dets)}, det)
            ok, psi = c._pick_bench(det, it)
            pos = pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)
            res.append((ok, psi, c.t, tuple(c.s.sim.get_state()[0]), pos))
            if pt:
                log = c.pretouch_log[-1]
                assert not log["stopped"] and log["jaw"]["ok"] and log["n_jaw"] == JAW_N
                assert log["c_min_mm"] > 8.0
        finally:
            c.close()
    assert res[0] == res[1]


def test_abort_bookkeeping_and_guard_alarm():
    """預觸中止不計入 fails；超過 PT_MAX_ABORT 次才轉為一次失敗。GuardCell 記 pretouch 警報。"""
    c = GuardCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0), gcfg=GuardConfig(guard=True))
    try:
        it = c.items[0]
        for k in range(3):
            c._aborted = True
            c._pick_failed(it)
            assert c._aborted is False
        assert it.aborts == 3 and it.fails == 1
        kinds = [a["kind"] for a in c.alarms]
        assert kinds.count("pretouch") == 3 and kinds.count("pick_fail") == 1
        c._pick_failed(it)  # 非中止 → 一般失敗
        assert it.fails == 2
    finally:
        c.close()


def test_pretouch_off_installs_no_hook():
    c = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, pretouch=False))
    try:
        assert not hasattr(c, "pt_sensor")
        assert c.s.wc.pre_step.__name__ != "_pre_pretouch"
    finally:
        c.close()


def test_pretouch_sensor_noise_stream_is_private():
    """測距雜訊用自己的亂數串流（[seed, 2002]），同種子可重現。"""
    a = PreTouch(0, 0, np.random.default_rng([1, 2002]))
    b = PreTouch(0, 0, np.random.default_rng([1, 2002]))
    assert np.array_equal(a.rng.standard_normal(5), b.rng.standard_normal(5))


def test_jaw_check_rejects_object_out_of_jaw():
    """同 test_f001::test_grip_miss_opens_in_place 的情境（紅方塊沿指墊寬方向移出 6 cm）：
    F002 在閉合前以指間檢查拒絕（jaw_absent）→ 不閉合、不計失敗、回到 Z_CLEAR、記錄被中止的 ψ。"""
    from sixaxis.robot import rotz
    from sixaxis.sorting import Z_CLEAR, grasp_candidates

    c = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0))
    try:
        bb: dict = {}
        c.observe(bb)
        det = next(d for d in bb["dets"] if d.cls == "red")
        it = c._item(bb, det)
        g = grasp_candidates(det, [(o.poly, o.top) for o in c.dets if o is not det])[0]
        cid = c.s.cid
        pos, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        d = 0.06 * rotz(g.psi)[:2, 0]
        xy = [pos[0] + d[0], pos[1] + d[1], pos[2]]
        pb.resetBasePositionAndOrientation(it.body, xy, q, physicsClientId=cid)
        ok, _ = c._pick_bench(det, it)
        log = c.pretouch_log[-1]
        assert not ok and c._aborted and log["stage"] == "jaw_absent"
        assert c.pick_release == []  # 沒有閉合
        assert c.tcp()[2] == pytest.approx(Z_CLEAR, abs=2e-3)
        assert it.bad_psi and it.bad_psi[-1][2] == pytest.approx(g.psi)
        c._pick_failed(it)
        assert it.fails == 0 and it.aborts == 1
    finally:
        c.close()
