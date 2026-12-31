"""F013：抓取檢查納入指墊閉合掃過的區域；接觸中止後退離；相機被手臂擋住時不清點。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sixaxis import scene as S
from sixaxis.deadlock import analyse, graspable
from sixaxis.shift import BELT_FP, ShiftConfig
from sixaxis.shiftfault import belt_cell
from sixaxis.sorting import (
    CLASSES,
    GRIP_MARGIN,
    PAD_BOTTOM,
    PAD_RECTS,
    ROUND_T,
    SWEEP_DZ,
    ZONE,
    Detection,
    grasp_candidates,
    gripper_polys,
    jaw_sweep,
    poly_dist,
)
from sixaxis.taskcell import CellConfig

REPORT = Path(__file__).resolve().parents[1] / "docs/test-reports/data/2026-12-31_F013.json"
X_FRONT = S.STOP_X - 0.019 - 0.025  # ZPA 停止位置的 50 mm 方塊中心 x


def red(d_mm: float, side: int = 1, yaw: float = 0.0):
    """紅色方塊，邊緣離護欄內面 d_mm。"""
    y = S.BELT_Y1 - 0.025 - d_mm * 1e-3 if side > 0 else S.BELT_Y0 + 0.025 + d_mm * 1e-3
    return Detection("red", np.array([X_FRONT, y]), yaw, 0.05, 0.05, 0.05, 1.0, 1000, np.zeros(3))


# ---------------------------------------------------------------------- 幾何
def test_jaw_sweep_contains_open_pads_and_reaches_the_part():
    for psi in (0.0, 0.4, np.pi / 2):
        xy = np.array([0.4, 0.45])
        pads, _ = gripper_polys(xy, psi)
        sw = jaw_sweep(xy, psi, 0.05)
        gy = np.array([np.sin(psi), -np.cos(psi)])
        for p, w in zip(pads, sw, strict=True):
            assert poly_dist(p, w) == 0.0
            b = (w - xy) @ gy
            assert np.isclose(np.abs(b).min(), 0.025) and np.isclose(np.abs(b).max(), abs(PAD_RECTS[0][1][1]))


@pytest.mark.parametrize("side", [1, -1])
def test_grasp_straddling_the_rail_is_rejected(side):
    """離護欄 < 1 mm：舊檢查放行（指墊整支落在護欄外側、離護欄 ≥ 4 mm），閉合會夾到護欄 → 新檢查否決。
    1–28 mm 兩者都否決（指墊會壓到護欄）；≥ 30 mm 兩者相同且可抓。"""
    for d in (0.0, 0.3, 0.6, 0.9):
        assert graspable(red(d, side), [], BELT_FP)
        assert not graspable(red(d, side), [], BELT_FP, sweep=True)
        r = red(d, side)
        assert analyse([r], [], BELT_FP, True).status[id(r)] == "static"
    for d in (1.5, 5.0, 15.0, 27.0):
        assert not any(graspable(red(d, side), [], BELT_FP, sweep=f) for f in (False, True))
    for d in (30.0, 45.0, 75.0):
        a, b = (grasp_candidates(red(d, side), BELT_FP, sweep=s) for s in (False, True))
        assert a and [g.psi for g in a] == [g.psi for g in b]


@pytest.mark.parametrize("side", [1, -1])
def test_cylinder_grasp_passing_over_the_rail_is_kept(side):
    """綠圓柱（高 60 mm）夾取時指墊下緣高出護欄 3 mm，閉合時由護欄上方通過：新檢查不可排除
    （第一版垂直方向沿用 4 mm 餘裕，把這種可行的夾取也否決了）。"""
    sp = CLASSES["green"].spec
    r, h = sp.size
    y = S.BELT_Y1 - r - 3e-4 if side > 0 else S.BELT_Y0 + r + 3e-4
    d = Detection("green", np.array([X_FRONT, y]), 0.0, 2 * r, 2 * r, h, ROUND_T - 0.1, 1000, np.zeros(3))
    a, b = (grasp_candidates(d, BELT_FP, sweep=s) for s in (False, True))
    assert a and [g.psi for g in a] == [g.psi for g in b]
    assert SWEEP_DZ < a[0].z + PAD_BOTTOM - (S.BENCH_TOP + 0.02) < GRIP_MARGIN


def test_sweep_only_removes_candidates():
    """隨機散置（彼此不重疊、間隙 ≥ 5 mm）的場景：納入掃掠後的候選是原候選的子集，而且順序不變。"""
    rng = np.random.default_rng(13)
    x0, x1, y0, y1 = ZONE
    n = 0
    for _ in range(3):
        ds: list = []
        while len(ds) < 4:
            c = ("red", "blue", "green")[int(rng.integers(3))]
            sp = CLASSES[c].spec
            w, l, h = sp.size if sp.shape == "box" else (2 * sp.size[0], 2 * sp.size[0], sp.size[1])
            d = Detection(c, np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)]),
                          float(rng.uniform(-np.pi, np.pi)), w, l, h,
                          1.0 if sp.shape == "box" else ROUND_T - 0.1, 1000, np.zeros(3))
            if all(poly_dist(d.poly, o.poly) > 0.005 for o in ds):
                ds.append(d)
        for d in ds:
            oth = [(o.poly, o.top) for o in ds if o is not d]
            a, b = ([g.psi for g in grasp_candidates(d, oth, sweep=s)] for s in (False, True))
            assert [p for p in a if p in b] == b
            n += 1
    assert n == 12


def test_flag_defaults():
    assert CellConfig().contact_fix is True and ShiftConfig().contact_fix is True


# ---------------------------------------------------------------------- 恢復
def _bench(cls="red", d_mm=0.3, T=13.0, **kw):
    h = {"red": 0.025, "blue": 0.030}[cls]
    y = S.BELT_Y1 - h - d_mm * 1e-3
    x = S.STOP_X - 0.019 - (0.025 if cls == "red" else 0.020)
    return belt_cell([(cls, (x, y), 0.0)], T_shift=T, rrt_time=0.3, **kw)


@pytest.mark.slow
def test_rail_pinch_old_vs_retreat_vs_fix():
    """舊行為：抬升碰護欄 → 手臂停在低處 → 誤報遺失。只有退離（抓取檢查仍為舊版）：接觸一次、放回原處、
    手臂回到搬運高度、沒有誤報。
    全部修正：不選這個抓取，沒有接觸。"""
    out = {}
    for mode in ("old", "retreat", "fix"):
        c = _bench(contact_fix=mode != "old")
        if mode == "retreat":
            c._geo_cands = lambda det, c=c: grasp_candidates(det, c._grasp_others(det))
        try:
            c.run()
            out[mode] = ([x.get("error") for x in c.motion_log if x.get("error")],
                         [o["why"] for o in c.operator], [a["kind"] for a in c.alarms], float(c.tcp()[2]),
                         len(c.s.wc.parts), c.s.wc.arm_collisions())
        finally:
            c.close()
    assert out["old"][0] == ["COLLISION"] and "part_lost" in out["old"][1]
    err, calls, alarms, z, _, hit = out["retreat"]
    assert err == ["COLLISION"] and calls == [] and alarms == ["contact", "pick_fail"]
    assert z > 0.25 and not hit
    assert out["fix"][0] == [] and out["fix"][1] == [] and out["fix"][2] == []
    assert out["fix"][4] == out["retreat"][4]  # 沒有零件被移除


@pytest.mark.slow
@pytest.mark.parametrize("tag", ["lift", "bin_down", "bin_up"])
def test_forced_contact(tag):
    """強制回報一次接觸。lift（夾著、離抓取高度近）：降回去才張爪、退離、重抓成功。bin_down（夾著、高處）：
    不放開物件，升級 contact_stuck。bin_up（已放進料箱）：退離視同完成上升，零件照常記帳、不誤報遺失。"""
    c = belt_cell([("blue", (S.STOP_X - 0.039, 0.45), 0.0)], T_shift=24.0, rrt_time=0.3)
    real, run_one, st = c.s.wc.arm_collisions, c.ex.run_one, {"id": None, "n": 0, "done": False}

    def one(i, cmd):
        st["id"], st["n"] = cmd.get("id"), 0
        return run_one(i, cmd)

    def col(margin=0.0):
        if not st["done"] and st["id"] == tag and c._cur_skill == "sort":
            st["n"] += 1
            if st["n"] == (3 if tag == "lift" else 1):
                st["done"] = True
                st["z"] = float(c.tcp()[2])
                return ["forced"]
        return real(margin)

    class Called(Exception):
        pass

    def call(why, **info):  # 只看升級當下（不模擬 90 s 的人員處置）
        raise Called(why, info["mode"], bool(c.ex.holding), c.s.g.obj == c.items[0].body)

    c.ex.run_one, c.s.wc.arm_collisions = one, col
    try:
        if tag == "bin_down":
            c._call_operator = call
            with pytest.raises(Called) as e:
                c.run()
            assert e.value.args == ("contact_stuck", "holding_high", True, True)
            return
        m = c.run()
        assert st["done"]
        assert c.operator == [] and m["sorted"] == 1 and st["z"] > 0.15 and m["scrapped"] == 0
        assert [a["kind"] for a in c.alarms] == ["contact"]
        kinds = ["relocate", "contact_retreat"] if tag == "lift" else ["contact_retreat"]
        assert [r["kind"] for r in c.recoveries] == kinds
    finally:
        c.close()


def test_recount_waits_while_the_camera_is_blocked():
    """手臂擋住相機時的影像不能用來清點（保留待清點項目、要求重拍）；看得見之後照常判定。"""
    c = _bench(T=5.0)
    try:
        c._camera()
        it = c.items[0]
        c.dets = []
        c._recount = [(it, tuple(it.xy0))]
        it.seen = True
        c._cam_blocked, c._dirty = True, False
        assert c._check_recount() is False and c._recount and c._dirty and c.operator == []
        c._cam_blocked = False
        c._check_recount()
        assert [o["why"] for o in c.operator] == ["part_lost"] and c._recount == []
    finally:
        c.close()


@pytest.mark.slow
def test_shift_without_events_is_bit_identical():
    """沒有接觸事件的班次（種子 1 前 45 s）：開關兩者逐位元相同。"""
    from sixaxis.shiftfault import FaultConfig, run_fault_shift

    a, b = (run_fault_shift(ShiftConfig(seed=1, T_a=15.0, T_shift=45.0, contact_fix=f),
                            FaultConfig(rate_h=20.0)) for f in (False, True))
    for k in ("skill_log", "alarms", "fin_times", "exchanges", "t_end", "series"):
        assert a[k] == b[k], k
