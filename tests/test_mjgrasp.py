"""T601b1：T005 夾持力轉折與 F003 鬆爪鎖死的跨引擎（PyBullet vs MuJoCo）比較。

檢驗的性質（報告 docs/test-reports/2026-12-20_T601b1.md 的主張）：
* MuJoCo 場景與 T005 夾爪同尺寸/質量/摩擦；`build_mjcf` 的插入點預設不改變輸出；
* 兩引擎執行同一指令序列：`hold_slip`/`release_seq` 在 PyBullet 上與原 `static_slip`/`release_trial`
  逐位元相同；
* 靜態夾持力轉折與 Coulomb 解析 F_min = mg/(2μ) = 1.226 N 一致（MuJoCo 1.2 N 掉落、1.3 N 夾住）；
* MuJoCo 夾得住時仍以等速蠕滑，速度＝m g / Σ(B/R)(u·ẑ)²（無擬合）；impratio 使其等比縮小；
  金字塔錐只在 F ≥ 2F_min 時成立；noslip（橢圓錐）消除蠕滑；
* 動態快速抬升的轉折含解析 m(g+a)/(2μ) = 1.68 N；
* F003 鬆爪鎖死只在 PyBullet 出現：MuJoCo 每步由幾何重建接觸，持物轉 180° 後法向仍貼合指墊內面、張開正常。
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sixaxis import mjgrasp as MG
from sixaxis.contactfix import bench_spec
from sixaxis.graspsim import run_pick_lift
from sixaxis.gripper import CUBE, FINGER_MASS, PAD_L, PAD_T, PAD_W, PALM_MASS, S_MAX, f_min
from sixaxis.mjsim import MJCF_PATH, build_mjcf

ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = ROOT / "docs" / "test-reports" / "data" / "2026-12-20_T601b1.json"
FMIN = f_min(CUBE.mass, MG.MU)


def test_build_mjcf_hooks_default_unchanged():
    assert build_mjcf(meshdir="meshes") == MJCF_PATH.read_text(encoding="utf-8")


def test_grasp_model_matches_t005_gripper():
    s = MG.MJGraspScene(CUBE)
    m = s.m
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
    assert m.body_mass[bid("gripper_base")] == pytest.approx(PALM_MASS)
    assert m.body_mass[bid("finger_l")] == pytest.approx(FINGER_MASS)
    assert m.body_mass[bid("obj")] == pytest.approx(CUBE.mass)
    assert np.allclose(m.body_inertia[bid("obj")], CUBE.mass * 2 * 0.05**2 / 12)
    assert np.allclose(m.geom_size[gid("pad_l")], (PAD_W / 2, PAD_T / 2, PAD_L / 2))
    for g in ("pad_l", "pad_r", "obj", "table"):
        assert m.geom_friction[gid(g)][0] == pytest.approx(MG.MU)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")
    assert np.allclose(m.jnt_range[j], (0.0, S_MAX))
    # 物件與台面相接、TCP 在物件中心
    assert s.g.obj_pose()[0][2] == pytest.approx(s.z_grasp)
    assert np.allclose(s.g.tcp_pos(), s.g.obj_pose()[0], atol=1e-9)


def test_mj_static_threshold_matches_coulomb():
    """解析 F_min = 1.226 N：1.2 N 掉落（> 20 mm）、1.3 N 夾住（三種錐/阻抗設定皆同）。"""
    for c in ("pyr", "ell", "ell10"):
        lo = MG.hold_slip(MG.MJGraspScene(CUBE, contact=c), 1.2)
        hi = MG.hold_slip(MG.MJGraspScene(CUBE, contact=c), 1.3)
        assert lo["slip_mm"] > 20.0, c
        assert hi["slip_mm"] < 20.0, c
    assert 1.2 < FMIN < 1.3


def test_creep_prediction_elliptic_and_impratio():
    """橢圓錐：實測等速蠕滑＝預測（< 2 %），impratio 10 使其變為 1/10（< 3 %）。"""
    out = {}
    for c in ("ell", "ell10"):
        s = MG.MJGraspScene(CUBE, contact=c)
        r = MG.hold_slip(s, 3.0)
        p = s.creep_prediction()
        assert r["v_late_mm_s"] == pytest.approx(p["v_pred_mm_s"], rel=0.02)
        out[c] = r["v_late_mm_s"]
    assert out["ell"] > 1.0  # 夾持力 2.4 F_min 仍每秒蠕滑 > 1 mm（PyBullet 1 s 下滑 < 1e-6 mm）
    assert out["ell10"] / out["ell"] == pytest.approx(0.1, rel=0.03)


def test_creep_pyramidal_regime_and_noslip():
    """金字塔錐：F ≥ 2F_min 時預測成立；F < 2F_min 反向邊被夾到 0，實測比預測大 > 30 %。
    noslip（橢圓錐）消除蠕滑。"""
    s = MG.MJGraspScene(CUBE, contact="pyr")
    r = MG.hold_slip(s, 3.0)
    assert r["v_late_mm_s"] == pytest.approx(s.creep_prediction()["v_pred_mm_s"], rel=0.02)
    s = MG.MJGraspScene(CUBE, contact="pyr")
    r = MG.hold_slip(s, 1.6)
    assert r["v_late_mm_s"] > 1.3 * s.creep_prediction()["v_pred_mm_s"]
    r = MG.hold_slip(MG.MJGraspScene(CUBE, contact="ell_ns"), 2.0)
    assert abs(r["v_late_mm_s"]) < 0.05
    assert abs(r["slip_mm"]) < 0.05


def test_mj_dynamic_lift_threshold():
    """快速抬升 0.5 s（a_peak 3.61 m/s²）：解析 1.68 N；ell10 在 1.6 N 失敗、1.7 N 夾住（T005 判準）。"""
    _, m16 = run_pick_lift(CUBE, force=1.6, T_lift=0.5, scene=MG.MJGraspScene(CUBE, contact="ell10"))
    _, m17 = run_pick_lift(CUBE, force=1.7, T_lift=0.5, scene=MG.MJGraspScene(CUBE, contact="ell10"))
    fa = f_min(CUBE.mass, MG.MU, m17["a_peak_ms2"])
    assert 1.6 < fa < 1.7
    assert not m16["held"] and m17["held"]


def test_mj_no_release_lock():
    """F003 鎖死最常見的條件（藍柱 60 mm 面、偏角 0.8°、Δψ = 180°）在 MuJoCo 不鎖死、無反向法向點。"""
    for c in ("pyr", "ell"):
        r = MG.release_seq(MG.MJGraspScene(bench_spec("block60"), contact=c), 180.0, yaw_off_deg=0.8)
        assert not r["locked"], c
        assert r["n_stale"] == 0 and r["max_angle_deg"] < 5.0
        assert r["stroke_open_mm"] < 0.5 and r["obj_dxy_mm"] < 1.0


@pytest.mark.slow
def test_pb_sequences_equal_originals():
    """兩引擎共用序列在 PyBullet 上與原 T005/F003 函式逐位元相同（序列等價的證明），且重現 F003 鎖死。"""
    from sixaxis.contactfix import release_trial
    from sixaxis.graspsim import static_slip

    a = static_slip(CUBE, 1.3)
    s = MG.pb_scene(CUBE)
    try:
        b = MG.hold_slip(s, 1.3)
    finally:
        s.close()
    assert b["slip_mm"] == a * 1e3
    o = release_trial("block60", 180.0, yaw_off_deg=0.8)
    s = MG.pb_scene(bench_spec("block60"))
    try:
        n = MG.release_seq(s, 180.0, yaw_off_deg=0.8)
    finally:
        s.close()
    for k in ("locked", "n_stale", "n_pad_pts", "both_pads", "stroke_open_mm", "obj_shift_mm",
              "max_angle_deg", "stroke_hold_mm"):
        assert n[k] == o[k], k
    assert o["locked"] and n["max_angle_deg"] > 170.0


@pytest.mark.skipif(not REPORT_JSON.exists(), reason="報告 JSON 尚未產生")
def test_report_json_consistent():
    M = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    S = M["summary"]
    for e, v in S["threshold_N"].items():
        assert 1.2 <= v <= 1.3, e
    f3 = S["f003"]
    assert f3["pb"]["locked"] > 0 and f3["mj:pyr"]["locked"] == 0 and f3["mj:ell"]["locked"] == 0
    assert f3["mj:pyr"]["stale"] == 0 and f3["mj:ell"]["stale"] == 0
    assert S["creep_err_max_pct"]["ell (all F)"] < 2.0
    # 重算一列（MuJoCo 決定性）
    r = [x for x in M["rows"] if x["set"] == "stat" and x["engine"] == "mj:ell" and x["F"] == 2.0][0]
    again = MG.hold_slip(MG.MJGraspScene(CUBE, contact="ell"), 2.0)["slip_mm"]
    assert again == pytest.approx(r["slip_mm"], abs=1e-9)
