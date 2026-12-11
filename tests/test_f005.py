"""F005：T208d 推移注入器落點的靜態體間隙檢查（`injectgeom`、`_displace`、`f005=` 旗標）。"""

import numpy as np
import pybullet as pb
import pytest

from sixaxis.gripper import CUBE
from sixaxis.guard import CellFaultInjector, GuardCell, GuardConfig, run_guard_cell, scenarios
from sixaxis.injectgeom import N_CYL, poly_sdist, static_clearance, vertices
from sixaxis.planning import Box
from sixaxis.sorting import BLOCK_S, CYL_S
from sixaxis.taskcell import CellConfig

# = scene.fix_back（x 0.475–0.485、y 0.09–0.19、z 0.10–0.13）
FIX = Box((0.48, 0.14, 0.115), (0.005, 0.05, 0.015), "fix_back")


def _sq(cx, cy, h=0.5):
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


@pytest.mark.slow
def test_poly_sdist_cases():
    """分離（面對面、頂點對頂點）、相交（最小平移距離）與暴力取樣比較。"""
    assert poly_sdist(_sq(0, 0), _sq(3, 0)) == pytest.approx(2.0)
    assert poly_sdist(_sq(0, 0), _sq(2, 2)) == pytest.approx(np.sqrt(2.0))  # 頂點–頂點
    assert poly_sdist(_sq(0, 0), _sq(0.75, 0.0)) == pytest.approx(-0.25)
    assert poly_sdist(_sq(0, 0), _sq(0.0, 0.0)) == pytest.approx(-1.0)
    rng = np.random.default_rng(0)
    for _ in range(40):  # 隨機旋轉方塊 vs 矩形：分離時與邊界密取樣的最短距離一致
        a, c = rng.uniform(0, np.pi), rng.uniform(-3, 3, 2)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        A = (_sq(0, 0) @ R.T) + c
        B = _sq(0, 0, 0.7)
        d = poly_sdist(A, B)
        t = np.linspace(0, 1, 400)[:, None]
        ea = np.vstack([A[k] + t * (A[(k + 1) % 4] - A[k]) for k in range(4)])
        eb = np.vstack([B[k] + t * (B[(k + 1) % 4] - B[k]) for k in range(4)])
        brute = np.min(np.linalg.norm(ea[:, None] - eb[None], axis=2))
        if d > 0:
            assert d == pytest.approx(brute, abs=5e-3)
        else:
            assert brute < 5e-3


def test_clearance_matches_pybullet_and_rounding_law():
    """解析（尖角）vs PyBullet getClosestPoints：軸對齊面對面相等；方塊轉 ψ、頂點朝擋板時差值＝
    碰撞邊界圓角 m(|cos ψ| + |sin ψ| − 1)，m = 1 mm（判定偏保守）；圓柱面對面差＝外切多邊形偏差。"""
    cid = pb.connect(pb.DIRECT)
    try:
        wall = pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_BOX, halfExtents=list(FIX.half),
                                                             physicsClientId=cid), -1, list(FIX.center),
                                  physicsClientId=cid)
        cube = pb.createMultiBody(0.2, pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.025] * 3,
                                                               physicsClientId=cid), -1, [0, 0, 0.125],
                                  physicsClientId=cid)
        for yd in (0.0, 15.0, 45.0):
            for g in (0.010, -0.005):
                y = np.radians(yd)
                q = [0, 0, np.sin(y / 2), np.cos(y / 2)]
                p = [0.475 - g - 0.025 * (abs(np.cos(y)) + abs(np.sin(y))), 0.14, 0.125]
                pb.resetBasePositionAndOrientation(cube, p, q, physicsClientId=cid)
                d_pb = min(x[8] for x in pb.getClosestPoints(cube, wall, 0.05, physicsClientId=cid))
                d_an, nm = static_clearance(CUBE, p, q, [FIX])
                assert nm == "fix_back" and d_an == pytest.approx(g, abs=1e-9)
                assert d_pb - d_an == pytest.approx(1e-3 * (abs(np.cos(y)) + abs(np.sin(y)) - 1.0), abs=2e-5)
        cyl = pb.createMultiBody(0.15, pb.createCollisionShape(pb.GEOM_CYLINDER, radius=0.025, height=0.06,
                                                               physicsClientId=cid), -1, [0, 0, 0.131],
                                 physicsClientId=cid)
        p = [0.475 - 0.01 - 0.025, 0.14, 0.131]
        pb.resetBasePositionAndOrientation(cyl, p, [0, 0, 0, 1], physicsClientId=cid)
        d_pb = min(x[8] for x in pb.getClosestPoints(cyl, wall, 0.05, physicsClientId=cid))
        d_an = static_clearance(CYL_S, p, [0, 0, 0, 1], [FIX])[0]
        bias = 0.025 * (1 / np.cos(np.pi / N_CYL) - 1)
        assert d_pb - d_an == pytest.approx(bias, abs=2e-5) and d_an < d_pb
    finally:
        pb.disconnect(cid)


def test_vertical_overlap_rules():
    """靜置在台面上不算重疊（工作台以名稱排除＋鉛直重疊 ≤ 1 mm）；高於擋板頂的物件不算；
    傾倒物件用投影外包（保守）。"""
    bench = Box((0.45, 0.0, 0.05), (0.17, 0.29, 0.05), "bench")
    shelf = Box((0.45, 0.0, 0.05), (0.17, 0.29, 0.05), "shelf")  # 同一塊、不同名：靜置接觸（重疊 0）仍不計
    p = (0.45, 0.0, 0.10 + 0.025)
    assert static_clearance(CUBE, p, [0, 0, 0, 1], [bench])[0] == np.inf
    assert static_clearance(CUBE, p, [0, 0, 0, 1], [shelf])[0] == np.inf
    above = (0.48, 0.14, 0.13 + 0.025 + 0.002)  # 底面高於擋板頂 2 mm、俯視完全重疊
    assert static_clearance(CUBE, above, [0, 0, 0, 1], [FIX])[0] == np.inf
    q = [np.sin(np.pi / 4), 0, 0, np.cos(np.pi / 4)]  # 長方柱繞 x 轉 90°（側躺）：俯視 y 向長 80 mm
    V = vertices(BLOCK_S, (0.48, 0.04, 0.13), q)
    assert np.ptp(V[:, 1]) == pytest.approx(0.07) and np.ptp(V[:, 2]) == pytest.approx(0.06)
    assert static_clearance(BLOCK_S, (0.48, 0.04, 0.13), q, [FIX])[0] == pytest.approx(0.09 - 0.075)


def _old_loop(cands):
    """T208d～F004 `_displace` 迴圈（逐字）。"""
    best, best_m = None, -np.inf
    for xy, ph, j, inside, m in cands:
        score = m if inside else m - 1.0
        if inside and m >= 0.075:
            best = (xy, ph)
            break
        if score > best_m:
            best, best_m = (xy, ph), score
    return best


def test_legacy_target_equals_old_rule():
    rng = np.random.default_rng(5)
    for _ in range(2000):
        cands = [(rng.uniform(0, 1, 2), float(j), j, bool(rng.random() < 0.6), float(rng.uniform(0.0, 0.12)))
                 for j in range(6)]
        jl = CellFaultInjector._legacy_target(cands)
        old = _old_loop(cands)
        assert cands[jl][1] == old[1] and np.array_equal(cands[jl][0], old[0])


def _cell(seed=1, static=True):
    return GuardCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=1.0),
                     gcfg=GuardConfig(guard=True), inject=tuple(scenarios(seed)["move"]),
                     inject_static=static)


def _setup(c, start):
    """紅方塊放到 start（yaw 0），其他物件移到遠處（只改位姿、不推進模擬：落點規則只讀中心距）。"""
    cid = c.s.cid
    it = next(x for x in c.items if x.cls == "red")
    pb.resetBasePositionAndOrientation(it.body, [start[0], start[1], 0.1251], [0, 0, 0, 1],
                                      physicsClientId=cid)
    k = 0
    for o in c.items:
        if o is it:
            continue
        z = pb.getBasePositionAndOrientation(o.body, physicsClientId=cid)[0][2]
        pb.resetBasePositionAndOrientation(o.body, [0.0, 0.6 + 0.1 * k, z], [0, 0, 0, 1], physicsClientId=cid)
        k += 1
    return it, c.inj.states[0]


@pytest.mark.parametrize("static", [True, False])
def test_displace_rejects_fixture_overlap_only(static):
    """候選 j = 0（+x 40 mm）留在 ZONE 內縮內、與鄰物 ≥ 75 mm，但與治具後擋板重疊 10 mm：
    舊注入器（static=False）照用；F005 改用下一個合格且不重疊的方向（j = 3，−x）。不推進模擬。"""
    c = _cell(static=static)
    try:
        it, s = _setup(c, (0.44, 0.075))
        s.level, s.phi = 0.04, 0.0
        t0, n0 = c.t, pb.getNumBodies(physicsClientId=c.s.cid)
        info = c.inj._displace(it, s)
        assert c.t == t0 and pb.getNumBodies(physicsClientId=c.s.cid) == n0
        assert info["legacy_dir"] == 0 and info["legacy_clear_mm"] == pytest.approx(-10.0, abs=1e-6)
        assert info["legacy_body"] == "fix_back"
        p = pb.getBasePositionAndOrientation(it.body, physicsClientId=c.s.cid)[0]
        if static:
            assert info["rule"] == "accept" and info["dir_try"] == 3 and info["static_clear_mm"] > 0
            assert p[0] == pytest.approx(0.40) and p[1] == pytest.approx(0.075)
        else:
            assert info["rule"] == "legacy" and info["static_clear_mm"] == pytest.approx(-10.0, abs=1e-6)
            assert p[0] == pytest.approx(0.48)
    finally:
        c.close()


def test_displace_keeps_legacy_when_clear():
    """舊規則落點不重疊 → F005 原樣採用（rule = legacy、落點逐位元相同）。"""
    out = []
    for static in (True, False):
        c = _cell(static=static)
        try:
            it, s = _setup(c, (0.44, 0.02))
            s.level, s.phi = 0.04, np.pi
            out.append(c.inj._displace(it, s))
        finally:
            c.close()
    assert out[0]["rule"] == out[1]["rule"] == "legacy"
    assert out[0]["to"] == out[1]["to"] == out[0]["legacy_to"]


def test_displace_shrinks_when_all_directions_blocked():
    """以 4 面圍欄（物件外緣外 10 mm）取代靜態體：6 個方向推 40 mm 全部重疊 → 各方向找仍不重疊的最大推移距離
    （0.5 mm 步長），取最大者。方向 θ 上可推 min(10/|cos θ|, 10/|sin θ|) mm：
    θ = 0.3 + 2π/3（137.2°）時 13.6 mm → 13.5。"""
    c = _cell()
    try:
        it, s = _setup(c, (0.46, 0.03))
        s.level, s.phi = 0.04, 0.3
        w = 0.025 + 0.010 + 0.005
        c.inj._sboxes = [Box((0.46 + w, 0.03, 0.115), (0.005, 0.1, 0.015), "e"),
                         Box((0.46 - w, 0.03, 0.115), (0.005, 0.1, 0.015), "w"),
                         Box((0.46, 0.03 + w, 0.115), (0.1, 0.005, 0.015), "n"),
                         Box((0.46, 0.03 - w, 0.115), (0.1, 0.005, 0.015), "s")]
        th = [0.3 + k * np.pi / 3 for k in range(6)]
        lim = [min(0.010 / abs(np.cos(t)), 0.010 / abs(np.sin(t))) for t in th]
        info = c.inj._displace(it, s)
        assert info["rule"] == "shrink" and info["dir_try"] == int(np.argmax(lim)) == 2
        assert info["d_eff"] == pytest.approx(np.floor(max(lim) / 0.0005) * 0.0005)
        assert 0.0 <= info["static_clear_mm"] < 0.5
        d = np.hypot(info["to"][0] - info["from"][0], info["to"][1] - info["from"][1])
        assert d == pytest.approx(info["d_eff"], abs=1e-12)
    finally:
        c.close()


def test_displace_blocked_keeps_object_in_place():
    """所有方向連 0.5 mm 都不能推（圍欄貼著物件外緣）→ blocked：物件不動。"""
    c = _cell()
    try:
        it, s = _setup(c, (0.46, 0.03))
        s.level, s.phi = 0.03, 0.0
        w = 0.025 + 0.0002 + 0.005
        c.inj._sboxes = [Box((0.46 + w, 0.03, 0.115), (0.005, 0.1, 0.015), "e"),
                         Box((0.46 - w, 0.03, 0.115), (0.005, 0.1, 0.015), "w"),
                         Box((0.46, 0.03 + w, 0.115), (0.1, 0.005, 0.015), "n"),
                         Box((0.46, 0.03 - w, 0.115), (0.1, 0.005, 0.015), "s")]
        info = c.inj._displace(it, s)
        assert info["rule"] == "blocked" and info["d_eff"] == 0.0 and info["to"] == info["from"]
    finally:
        c.close()


@pytest.mark.slow
def test_seed61_landing_now_clear():
    """QA 2026-12-09 新保留種子 61：舊注入器把紅方塊瞬移進治具後擋板（−18.2 mm）；F005 換到不重疊落點，
    f005=False 仍為舊落點（F003/F004 報告與測試的重現路徑）。"""
    new = run_guard_cell(61, "move", guard=True, t_limit=9.0)
    old = run_guard_cell(61, "move", guard=True, t_limit=9.0, f005=False)
    fn, fo = new["faults"][0], old["faults"][0]
    assert fn["fired"] and fo["fired"] and fn["from"] == fo["from"] and fn["d"] == fo["d"]
    assert fo["legacy_clear_mm"] == pytest.approx(-18.21, abs=0.01) and fo["to"] == fo["legacy_to"]
    assert fo["static_body"] == "fix_back" and fo["rule"] == "legacy"
    assert fn["legacy_to"] == fo["to"] and fn["rule"] != "legacy" and fn["static_clear_mm"] >= 0.0
    x, y = fn["to"]
    assert 0.355 <= x <= 0.565 and -0.035 <= y <= 0.08  # 替代落點留在取料區（ZONE 內縮 35 mm）
    assert fn["items_clear_mm"] is None or fn["items_clear_mm"] >= 0.0


@pytest.mark.slow
def test_nonoverlap_episode_bitwise_identical():
    """舊落點不重疊的回合（seed 1，nth 1）：f005 開/關逐位元相同（技能序列、完工時間、注入落點）。"""
    a = run_guard_cell(1, "move", guard=True, t_limit=30.0)
    b = run_guard_cell(1, "move", guard=True, t_limit=30.0, f005=False)
    assert a["faults"][0]["rule"] == b["faults"][0]["rule"] == "legacy"
    assert a["faults"][0]["to"] == b["faults"][0]["to"]
    assert a["skills"] == b["skills"] and a["makespan"] == b["makespan"] and a["final"] == b["final"]
