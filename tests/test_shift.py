"""T305a 班次工作站：到達過程、棧板幾何、產能模型、零壓力累積輸送帶、機器人區域互鎖、短班次 KPI。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis import scene as S
from sixaxis.gripper import PAD_T, PAD_W, W0
from sixaxis.shift import (
    PALLET_C,
    PALLET_HALF,
    PALLET_N,
    PALLET_ORDER,
    ZPA_GAP,
    ShiftCell,
    ShiftConfig,
    arrival_schedule,
    pallet_slot,
    run_shift,
    throughput_model,
)
from sixaxis.sorting import poly_dist, rect_poly
from sixaxis.tending import PART_A


def test_arrival_schedule_reproducible_common_numbers_and_mix():
    a = arrival_schedule(3, 1800, 24.0)
    assert a == arrival_schedule(3, 1800, 24.0)
    b = arrival_schedule(3, 1800, 15.0)
    n = min(len(a), len(b))
    assert len(b) > len(a)
    # 不同 T_a 共用同一類別/位置序列（共同亂數）
    assert [x["cls"] for x in a[:n]] == [x["cls"] for x in b[:n]]
    assert [x["dy"] for x in a[:n]] == [x["dy"] for x in b[:n]]
    gaps = np.diff([x["t"] for x in a])
    assert gaps.min() >= 12.0 - 1e-9 and gaps.max() <= 36.0 + 1e-9
    assert 0 <= a[0]["t"] <= 24.0
    # 長序列的類別頻率 ≈ 設定比例；等間隔 j = 0
    long = arrival_schedule(0, 1e5, 10.0)
    for cls, p in (("red", 0.4), ("blue", 0.3), ("green", 0.3)):
        f = np.mean([x["cls"] == cls for x in long])
        assert abs(f - p) < 0.03
    eq = arrival_schedule(1, 100, 10.0, jitter=0.0)
    assert np.allclose(np.diff([x["t"] for x in eq]), 10.0)


def test_pallet_slots_geometry_and_pad_clearance():
    slots = [pallet_slot(k) for k in range(PALLET_N)]
    xy = np.array([s[0] for s in slots])
    zf = np.array([s[1] for s in slots])
    assert len({(round(x, 4), round(y, 4), round(z, 4)) for (x, y), z in slots}) == PALLET_N
    assert np.allclose(xy[4:], xy[:4]) and np.allclose(zf[4:] - zf[:4], PART_A)
    h = PART_A / 2
    for (x, y), _ in slots:  # 件在棧板內
        assert abs(x - PALLET_C[0]) + h <= PALLET_HALF[0] + 1e-9
        assert abs(y - PALLET_C[1]) + h <= PALLET_HALF[1] + 1e-9
    # ψ = 90°：兩指沿 x 閉合，指墊（張開）在 x = ±(W0 ± PAD_T/2)、y ± PAD_W/2。
    # 依放置順序，指墊不得碰到同層已放置的件（餘裕 ≥ 10 mm）
    for k in range(4):
        (x, y), _ = slots[k]
        pads = [rect_poly((x + s * W0, y), 0.0, PAD_T / 2, PAD_W / 2) for s in (-1, 1)]
        for j in range(k):
            (xj, yj), _ = slots[j]
            cube = rect_poly((xj, yj), 0.0, h, h)
            assert min(poly_dist(p, cube) for p in pads) >= 0.010
    # 遠離料盤（y < −0.084）與治具（y > 0.09）
    assert xy[:, 1].min() - h - PAD_W / 2 > -0.084 and xy[:, 1].max() + h < 0.09
    assert PALLET_ORDER[0][0] == 1  # 每層由遠而近


def test_throughput_model_bottleneck_regimes():
    t_arm = {"load": 6.0, "unload": 9.0, "sort": 9.0, "refill": 6.0}
    mix = (("red", 0.4), ("blue", 0.3), ("green", 0.3))
    a = throughput_model(24.0, mix, 48.0, t_arm, 1500.0)
    assert a["bottleneck"] == "arrivals" and np.isclose(a["X_r"], 0.4 / 24.0)
    assert np.isclose(a["rho_arm"], 0.4 / 24 * 21.0 + 0.6 / 24 * 9.0)
    assert np.isclose(a["lam_in"], 1 / 24.0) and np.isclose(a["X_s"], 0.6 / 24.0)
    b = throughput_model(15.0, mix, 48.0, t_arm, 1500.0)
    assert b["bottleneck"] == "machine" and np.isclose(b["X_r"], 1 / 48.0)
    # 機台受限：先進先出入料被紅色件堵住 → 入料率 = X_r/p_r、分類產出隨之受限
    assert np.isclose(b["lam_in"], 1 / 48.0 / 0.4) and np.isclose(b["X_s"], b["lam_in"] * 0.6)
    assert b["rho_eff"] < b["rho_arm"]
    # 以實際到達序列的紅色到達率代入
    assert np.isclose(throughput_model(24.0, mix, 48.0, t_arm, 1500.0, lam_r=0.02)["X_r"], 0.02)
    c = throughput_model(5.0, (("red", 0.2), ("blue", 0.8)), 100.0, {**t_arm, "sort": 20.0}, 1500.0)
    assert c["rho_arm"] > 1 and c["X_s"] < 0.8 / 5.0


def _vel(c, b):
    return float(np.linalg.norm(pb.getBaseVelocity(b, physicsClientId=c.s.cid)[0]))


def _observe(c):
    bb: dict = {}
    c._dirty = True
    c.observe(bb)
    return bb


@pytest.fixture(scope="module")
def belt_cell():
    c = ShiftCell(scfg=ShiftConfig(seed=1, T_a=4.0, T_shift=60.0))
    yield c
    c.close()


@pytest.mark.slow
def test_zpa_accumulates_without_line_pressure_and_camera_sees_only_stopped(belt_cell):
    c = belt_cell
    c.s.step(25000)
    bx = c._belt_boxes()
    assert len(bx) >= 4
    items = [it for it in c.items if it.body in bx]
    # 全部停止、彼此無接觸（零壓力）；第一件在擋料板前停住：AABB 間隙 = ZPA_GAP − 減速距離 v²/(2μg)（≈ 1 mm）
    # − PLC 掃描延遲 v·5 ms（0.5 mm）
    assert all(_vel(c, it.body) < 1e-3 for it in items)
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            assert not pb.getContactPoints(a.body, b.body, physicsClientId=c.s.cid)
    front = max(bx.values(), key=lambda v: v[1][0])
    v = S.BELT_SPEED
    stop = ZPA_GAP - v**2 / (2 * S.BELT_MU * 9.81) - v * 0.005
    assert S.STOP_X - front[1][0] == pytest.approx(stop, abs=0.001)
    stopper = c.s.wc.bodies["stopper"]
    assert all(not pb.getContactPoints(it.body, stopper, physicsClientId=c.s.cid) for it in items)
    bb = _observe(c)
    assert not bb["acc"] and c._dirty  # 第一張影像：尚無前一張可確認靜止 → 不可抓、下一次重拍
    c.s.step(200)
    bb = _observe(c)
    full = [it for it in items if bx[it.body][0][0] > c.cam.roi[0] + 0.005]  # 整件在 ROI 內
    assert len(full) >= 2
    assert len(bb["acc"]) >= len(full)
    assert bb["acc"] <= {id(d) for d in bb["dets"]}
    # 擋料板處的件被移走 → 後方各件開始前進：移動中拍的影像不得判為可抓
    first = max(items, key=lambda it: bx[it.body][1][0])
    first.done = True
    c._despawn(first.body)
    c.s.step(300)
    moving = [it for it in items if it is not first and _vel(c, it.body) > 0.05]
    assert moving
    _observe(c)
    c.s.step(150)
    bb = _observe(c)
    assert len(bb["acc"]) == 0
    assert bb["dets"] and not c._still(bb["dets"])  # 全列前移中：與 0.15 s 前的位置差 > STILL_TOL
    c.s.step(4000)
    _observe(c)
    c.s.step(200)
    bb = _observe(c)
    assert len(bb["acc"]) == len(bb["dets"]) > 0


def test_robot_zone_interlock_stops_belt():
    c = ShiftCell(scfg=ShiftConfig(seed=2, T_a=3.0, T_shift=60.0))
    try:
        assert c.goto_tcp((0.33, 0.45, 0.30), "over_belt")
        assert not c.belt_interlock
        c.s.step(2500)
        mov = [b for b in c._belt_boxes() if _vel(c, b) > 0.05]
        assert mov  # 手臂在互鎖高度之上：帶照常運轉
        assert c.lin((0.33, 0.45, 0.20), "into_zone")
        c.s.step(300)
        assert c.belt_interlock
        assert all(_vel(c, b) < 1e-3 for b in c._belt_boxes())
        assert c.lin((0.33, 0.45, 0.30), "leave")
        c.s.step(300)
        assert not c.belt_interlock and c.t_interlock > 0.0
    finally:
        c.close()


@pytest.mark.slow
def test_short_shift_kpis_conserve_parts_and_little_identity():
    m = run_shift(ShiftConfig(seed=4, T_shift=150.0, T_a=20.0))
    assert m["tree_status"] == "SUCCESS" and m["t_end"] >= 150.0
    assert m["output"] >= 3 and m["finished"] >= 1
    assert not m["alarms"] and not m["operator"] and not m["errors"]
    # 進入 = 完成 + 在製品
    assert m["n_initial"] + m["n_arrived"] == m["output"] + m["wip_end"]
    # 有限時窗：∫N dt 由逐件區間與事件掃描兩種算法一致
    assert m["little"]["area"] == pytest.approx(m["little"]["area_events"], rel=1e-9, abs=1e-6)
    assert all(v > 0 for vs in m["flow"].values() for v in vs)
    assert m["pallet_err_xy_max"] < 2.0 and m["pallet_tilt_max"] < 1.0
    assert m["torque_util"] < 1.0


@pytest.mark.slow
def test_backlogged_arrivals_enter_one_at_a_time_without_overlap():
    """到達比輸送帶消化快（T_a = 1 s）：入口被佔時延後、一次只放入一件；不得重疊生成（曾把零件彈飛）。"""
    c = ShiftCell(scfg=ShiftConfig(seed=5, T_a=1.0, T_shift=60.0))
    try:
        c.s.step(30000)
        cid = c.s.cid
        backlog = sum(1 for a in c.schedule[c.arr_i:] if c.t0 + a["t"] <= c.t)
        assert backlog >= 10 and c.arr_i <= 6
        # 帶滿、積壓 ≥ 10 件時移走入口處那一件 → 入口一次空出：積壓件須逐件進入（不可在同一位置連續生成）
        n0 = c.arr_i
        xs = {it.body: pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0][0] for it in c.items}
        last = min(c.items, key=lambda it: xs[it.body])
        last.done = True
        c._despawn(last.body)
        c.items.remove(last)
        c.s.step(6000)
        assert c.arr_i == n0 + 1
        for it in c.items:
            p, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
            R = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
            assert S.BELT_Y0 < p[1] < S.BELT_Y1 and S.BELT_X0 < p[0] < S.STOP_X
            assert S.BENCH_TOP < p[2] < S.BENCH_TOP + 0.04
            assert R[2, 2] > np.cos(np.radians(2.0))  # 直立
        for i, a in enumerate(c.items):
            for b in c.items[i + 1:]:
                assert not pb.getContactPoints(a.body, b.body, physicsClientId=cid)
    finally:
        c.close()
