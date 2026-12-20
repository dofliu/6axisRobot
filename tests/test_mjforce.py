"""T601b2：T109 倒角滑入力比與 T108 力控觸地超越量的跨引擎（自寫接觸模型／PyBullet vs MuJoCo）比較。

檢驗的性質（報告 docs/test-reports/2026-12-21_T601b2.md 的主張）：
* MuJoCo 倒角台與 T109 同幾何/質量/RCC：扇形片中線上的面恰在理想半徑與 45° 倒角；
  penalty 版重現 T109 數值；
* 硬接觸（solref 1 ms）時 MuJoCo 的力比＝Coulomb (1+μ)/(1−μ)（兩種摩擦錐）；
  預設軟接觸偏離且機制可量測：金字塔錐摩擦未飽和（η < 1 → 力比偏小）、
  橢圓錐摩擦飽和但接觸弧展開（φ_rms > 1° → 力比偏大）；
* 觸地：`touchdown_seq` 在 PyBullet 上與 `FinishCell.finish()` 觸地段逐位元相同；
  只換手臂引擎（Winkler 外力）超越量相同；
* 一維彈簧模型（delay 0）與 T108 `predict_touchdown` 逐位元相同；
  MuJoCo 原生接觸的負值 solref 語意（K = −solref₀/d_max²）、靜態剛性 K d²/((1−d)Â)、
  solimp 阻抗函數與 MuJoCo 內部一致；軟約束一維模型（無擬合）預測原生接觸的超越量，彈簧模型不能。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sixaxis import mjforce as MF
from sixaxis.finishing import FinishParams, ForceParams, PadModel, Surface, line_on, predict_touchdown
from sixaxis.insertion import chamfer_ratio

ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = ROOT / "docs" / "test-reports" / "data" / "2026-12-21_T601b2.json"
T109_JSON = ROOT / "docs" / "test-reports" / "data" / "2026-11-18_T109_metrics.json"
C_SURF = (0.45, 0.0, 0.15)


def test_sector_geometry_and_peg_model():
    V = MF.sector_vertices(0)
    # 第 0 片中線（y = 0）上：孔壁面 x = R、倒角面 45°、頂面 z = 0
    wall = V[[0, 1, 5, 6]]  # 兩個方位上的 (R, −depth)、(R, −w_c)
    mid = wall.mean(0)
    assert mid[0] == pytest.approx(MF.HOLE.R, abs=1e-12)
    p0, p1 = (V[1] + V[6]) / 2, (V[2] + V[7]) / 2  # 中線上的倒角下緣 → 上緣（兩方位頂點的中點）
    d = p1 - p0
    assert np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))) == pytest.approx(45.0, abs=1e-9)
    assert V[:, 2].max() == 0.0
    b = MF.MJChamferBench(0.8e-3, 0.3)
    m = b.m
    assert m.body_mass[b.bid] == pytest.approx(MF.PEG.mass)
    assert np.allclose(m.body_inertia[b.bid], (MF.PEG.I_xx, MF.PEG.I_xx, MF.PEG.I_zz))
    assert m.body_ipos[b.bid][2] == pytest.approx(MF.PEG.h_com)
    assert m.geom_friction[b.peg_geom][0] == pytest.approx(0.3)
    assert m.ngeom == MF.N_SEC + 1
    # 起始：準靜態下垂、未接觸
    assert b.depth() == pytest.approx(-MF.CH_Z0 + MF.PEG.mass * 9.81 / MF.RCC.K_ax, abs=1e-9)
    assert b.d.ncon == 0


@pytest.mark.slow
def test_penalty_bench_reproduces_t109():
    ref = {round(c["e_mm"], 3): c for c in json.loads(T109_JSON.read_text(encoding="utf-8"))["chamfer"]}[0.8]
    r = MF.chamfer_penalty(0.8e-3, 0.3)
    for k in ("F_lat_peak", "F_ax_peak", "ratio_med"):
        assert r[k] == pytest.approx(ref[k], rel=1e-9), k


@pytest.mark.slow
def test_mj_stiff_contact_matches_coulomb():
    """solref 1 ms（穿透 ≈ 0、摩擦飽和）：兩種摩擦錐的滑動段力比＝(1+μ)/(1−μ)，誤差 < 0.3 %。"""
    for c, mu in (("ell_tc1", 0.3), ("pyr_tc1", 0.3), ("ell_tc1", 0.5)):
        r = MF.chamfer_mj(0.8e-3, mu, c)
        assert r["ratio_med"] == pytest.approx(chamfer_ratio(mu), rel=3e-3), (c, mu)
        assert r["slide_eta"] > 0.99
        assert r["slide_phi_rms_deg"] < 1.0


@pytest.mark.slow
def test_mj_default_soft_contact_deviation_mechanisms():
    """預設 solref 0.02 s：金字塔錐 η < 0.95 → 力比偏小、與 (1+ημ)/(1−ημ) 一致；
    橢圓錐 η ≈ 1 但接觸弧展開 → 力比偏大。"""
    pyr = MF.chamfer_mj(0.8e-3, 0.3, "pyr")
    ell = MF.chamfer_mj(0.8e-3, 0.3, "ell")
    a = chamfer_ratio(0.3)
    assert pyr["ratio_med"] < a * 0.97
    assert pyr["slide_eta"] < 0.95
    me = 0.3 * pyr["slide_eta"]
    assert pyr["slide_ratio_contact"] == pytest.approx((1 + me) / (1 - me), rel=0.01)
    assert ell["ratio_med"] > a * 1.02
    assert ell["slide_eta"] > 0.99
    assert ell["slide_phi_rms_deg"] > 1.0


def test_predict_1d_spring_equals_t108():
    for ke in (1e4, 2e5, 2e6):
        a = predict_touchdown(ke, 2.0, 600.0, 20.0, 0.01, lam=4.93)
        b = MF.predict_touchdown_1d("spring", 4.93, 2.0, 600.0, 20.0, 0.01, k_e=ke)
        assert a == b


def test_impedance_matches_mujoco():
    """solimp 阻抗函數：MuJoCo efc_KBIP 的阻抗＝`impedance(穿透)`；R＝(1−d)/d·Â。"""
    c = MF.MJFinishCell(PadModel(k_e=5e4), contact="mj_def").add_surface(Surface(C_SURF, size=(0.16, 0.10)))
    for depth in (1e-4, 3e-4, 7e-4):
        from sixaxis.finishing import tool_rot

        Tt = np.eye(4)
        Tt[:3, :3] = tool_rot(c.surf)
        Tt[:3, 3] = c.surf.c - c.surf.n * depth
        c.set_state(c.r.ik(Tt @ c.T_tcp_inv, MF.Q_SEED)[0])
        sp = c.soft_params()
        assert sp["imp"] == pytest.approx(MF.impedance(depth), rel=1e-9)
        assert sp["R"] == pytest.approx((1 - sp["imp"]) / sp["imp"] * sp["A_hat"], rel=1e-12)
        assert sp["K"] == pytest.approx(1 / (0.95**2 * 0.02**2), rel=1e-12)
        assert sp["B"] == pytest.approx(2 / (0.95 * 0.02), rel=1e-12)


def test_matched_stiffness_readback():
    """負值 solref：MuJoCo 取 K = −solref₀/d_max²；靜態剛性 K d²/((1−d)Â) = k_e。"""
    for contact, d0 in (("mj_m90", 0.9), ("mj_m01", 0.01)):
        ke = 2e5
        c = MF.MJFinishCell(PadModel(k_e=ke), contact=contact).add_surface(Surface(C_SURF, size=(0.16, 0.10)))
        c._probe_diag()
        sp = c.soft_params()
        assert sp["imp"] == pytest.approx(d0)
        assert sp["K"] == pytest.approx(c.soft["K_target"], rel=1e-12)
        assert sp["B"] == 0.0
        assert MF.static_stiffness(sp["K"], sp["A_hat"], sp["imp"]) == pytest.approx(ke, rel=1e-12)


def test_pb_finish_cell_private_urdf():
    c = MF.pb_finish_cell()
    try:
        assert Path(c._td.name).exists()
        assert c.T_tcp[2, 3] == pytest.approx(0.195)
    finally:
        c.close()


@pytest.mark.slow
def test_touchdown_seq_equals_finish_on_pybullet():
    """同一指令序列：PyBullet 上 touchdown_seq 的觸地段力序列與 FinishCell.finish() 逐位元相同。"""
    out = []
    for use_seq in (True, False):
        c = MF.pb_finish_cell(pad=PadModel(k_e=2e5))
        s = Surface(C_SURF, size=(0.16, 0.10))
        c.add_surface(s)
        prm = FinishParams(force=ForceParams())
        if use_seq:
            r = MF.touchdown_seq(c, line_on(s, -0.02, 0.02, 0.0), prm)
            out.append(np.array(c.frec["Fn"][r["fl0"]:r["fl1"]]))
        else:
            c.finish(line_on(s, -0.02, 0.02, 0.0), prm)
            ph = np.array(c.frec["phase"])
            out.append(np.array(c.frec["Fn"])[ph == "land"])
        c.close()
    assert len(out[0]) == len(out[1]) > 100
    assert np.array_equal(out[0], out[1])


@pytest.mark.slow
def test_arm_engine_independent_and_soft_model():
    """只換手臂引擎（Winkler 外力）超越量差 < 0.1 個百分點；原生接觸 d = 0.9 偏離彈簧模型 > 5 個百分點，
    而軟約束一維模型（讀 K、B、Â，1 ms 感測延遲）誤差 < 1.5 個百分點。"""
    ke = 5e4
    os_ = {}
    for contact in ("pb_w", "mj_w"):
        c = MF.make_finish_cell(contact, pad=PadModel(k_e=ke))
        s = Surface(C_SURF, size=(0.16, 0.10))
        c.add_surface(s)
        prm = FinishParams(force=ForceParams())
        os_[contact] = MF.touchdown_seq(c, line_on(s, -0.02, 0.02, 0.0), prm)["sim_os"]
        c.close()
    assert abs(os_["pb_w"] - os_["mj_w"]) < 1e-3
    c = MF.MJFinishCell(PadModel(k_e=ke), contact="mj_m90")
    s = Surface(C_SURF, size=(0.16, 0.10))
    c.add_surface(s)
    r = MF.touchdown_seq(c, line_on(s, -0.02, 0.02, 0.0), FinishParams(force=ForceParams(sigma_F=0.0)))
    sp = c.soft_params()
    lam = c.normal_mass(r["q0n"], s.n)
    kw = dict(lam=lam, M=2.0, D=600.0, F_d=20.0, v_app=0.01)
    ps = MF.predict_touchdown_1d("soft", K=sp["K"], B=sp["B"], A_hat=sp["A_hat"], solimp=tuple(sp["solimp"]),
                                 delay=1e-3, **kw)
    pk = MF.predict_touchdown_1d("spring", k_e=ke, **kw)
    assert abs(r["sim_os"] - pk["overshoot"]) > 0.05
    assert abs(r["sim_os"] - ps["overshoot"]) < 0.015


@pytest.mark.skipif(not REPORT_JSON.exists(), reason="報告 JSON 尚未產生")
def test_report_json_claims():
    M = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    S = M["summary"]
    assert S["t109_repro"]["max_abs_diff"] == 0.0
    for c in ("ell_tc1", "pyr_tc1"):
        assert S["cham"][c]["max_abs_ratio_err_pct"] < 0.5
    assert S["cham"]["penalty"]["max_abs_ratio_err_pct"] < 0.6
    assert S["cham"]["pyr"]["ratio_err_pct_e08"] < -3
    assert S["cham"]["ell"]["ratio_err_pct_e08"] > 2
    assert S["touch_cmp"]["mjw_vs_pbw_max_pp"] < 0.5
    assert S["touch_cmp"]["pbw_vs_t108_max_pp"] < 1e-9
