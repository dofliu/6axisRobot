"""F006：俯視相機前景連通區的合併判別與分割
（`sixaxis/segment.py`、`OverheadCamera.segment`、`seg_fix`/`f006` 旗標）。"""

import numpy as np
import pytest

from sixaxis import segment as SG
from sixaxis.shift import ShiftConfig
from sixaxis.sorting import CLASSES, OverheadCamera, rect_poly
from sixaxis.taskcell import CellConfig

PX = 0.00066  # 取料區相機桌面像素 [m]


def test_flags_default():
    assert CellConfig().seg_fix is True and ShiftConfig().seg_fix is True
    assert OverheadCamera().segment is False  # T111 SortCell 等其他使用者不變


# ---------------------------------------------------------------------- 純影像幾何
def _grid(n=120):
    v, u = np.mgrid[0:n, 0:n]
    return np.stack([u * PX, v * PX], axis=-1)


def test_flat_cores_two_heights_and_slope():
    G = _grid()
    M = np.zeros(G.shape[:2], bool)
    Z = np.zeros(G.shape[:2])
    M[10:60, 10:110] = True  # 頂面 150 mm
    Z[10:60, 10:110] = 0.15
    M[62:110, 10:110] = True  # 頂面 170 mm，中間 2 px 為側面（陡）
    Z[62:110, 10:110] = 0.17
    M[60:62, 10:110] = True
    Z[60:62, 10:110] = np.array([0.155, 0.165])[:, None]
    cores = SG.flat_cores(M, Z)
    assert len(cores) == 2
    assert sorted(round(z, 4) for _c, z in cores) == [0.15, 0.17]
    # 單一水平面 → 1 個核心；30° 斜面（3×3 鄰域極差 2·0.66 mm·tan 30° = 0.76 mm > 0.5 mm）→ 0 個
    M1 = np.zeros_like(M)
    M1[10:100, 10:100] = True
    assert len(SG.flat_cores(M1, np.where(M1, 0.15, 0.0))) == 1
    Zs = 0.15 + G[..., 0] * np.tan(np.radians(30))
    assert SG.flat_cores(M1, np.where(M1, Zs, 0.0)) == []


def test_flat_cores_split_by_arm_is_one_top():
    """手臂細長部分橫過一個頂面（該處不是前景）把頂面切成兩塊：經手臂像素相連且同高 → 一個核心；
    不同高度的兩塊（兩件）不因手臂相鄰而合併。"""
    M = np.zeros((120, 120), bool)
    Z = np.zeros((120, 120))
    M[10:110, 10:110] = True
    Z[10:110, 10:110] = 0.16
    robot = np.zeros_like(M)
    robot[55:60, :] = True  # 手臂橫過
    M[55:60, :] = False
    assert len(SG.flat_cores(M, Z)) == 2  # 不給手臂遮罩：被切成兩塊
    cores = SG.flat_cores(M, Z, robot)
    assert len(cores) == 1 and abs(cores[0][1] - 0.16) < 1e-12
    Z2 = Z.copy()
    Z2[60:110, 10:110] = 0.17  # 下半塊高 10 mm（另一件）
    assert len(SG.flat_cores(M, Z2, robot)) == 2


def test_halfplane_dist_rect():
    P = rect_poly((0.0, 0.0), 0.3, 0.02, 0.03)
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.08, 0.08, (2000, 2))
    d = SG.halfplane_dist(P, q)
    R = np.array([[np.cos(0.3), np.sin(0.3)], [-np.sin(0.3), np.cos(0.3)]])
    loc = q @ R.T  # 物件座標
    ex = np.maximum(np.abs(loc) - [0.02, 0.03], 0.0)
    true = np.hypot(ex[:, 0], ex[:, 1])
    inside = (np.abs(loc[:, 0]) <= 0.02) & (np.abs(loc[:, 1]) <= 0.03)
    assert np.all(d[inside] <= 1e-12) and np.all(d[~inside] > 0)
    assert np.all(d[~inside] <= true[~inside] + 1e-12)  # 斜接外擴：不大於真實距離
    side = (~inside) & ((np.abs(loc[:, 0]) <= 0.02) | (np.abs(loc[:, 1]) <= 0.03))
    assert np.allclose(d[side], true[side], atol=1e-12)  # 邊的正前方＝真實距離


def test_oversize_rules():
    red, green, blue = CLASSES["red"].spec, CLASSES["green"].spec, CLASSES["blue"].spec
    assert SG._oversize(0.05, 0.005, red)  # 兩個紅方塊並排：面積 2 倍
    assert not SG._oversize(0.05, 0.0025, red)  # 單一直立紅方塊
    assert not SG._oversize(0.0601, 0.04 * 0.07, blue)  # 側躺藍柱（40 × 70 面朝上、高 60 mm，仍在高度容差內）
    assert not SG._oversize(0.0499, 0.027 * 0.06, green)  # 側躺圓柱頂帶
    assert not SG._oversize(0.07, 0.01, red)  # 高度不符


def test_split2_two_touching_squares():
    G = _grid(200)
    top = np.zeros(G.shape[:2], bool)
    n = int(round(0.05 / PX))
    top[20:20 + n, 20:20 + 2 * n] = True  # 兩個 50 mm 方塊沿 x 貼合
    halves = SG._split2(top, G, CLASSES["red"].spec)
    assert halves is not None and len(halves) == 2
    for h in halves:
        _c, _a, w, ll, _ar = SG.rect_full(G[h])
        assert abs(w - 0.05) < 0.002 and abs(ll - 0.05) < 0.002
    # 一個 50 × 75 的長方形不是兩個方塊 → 不二分
    top2 = np.zeros_like(top)
    top2[20:20 + n, 20:20 + int(1.5 * n)] = True
    assert SG._split2(top2, G, CLASSES["red"].spec) is None


# ---------------------------------------------------------------------- 受控試驗台（渲染）
@pytest.fixture(scope="module")
def bench():
    b = SG.PairBench()
    yield b
    b.close()


def _place_pair(bench, ca, ya, cb, yb, phi, gap, c):
    bench.clear()
    r = SG.pair_offset(ca, ya, cb, yb, phi, gap)
    bxy = np.asarray(c) + r * np.array([np.cos(phi), np.sin(phi)])
    a = bench.place(ca, c, ya)
    b = bench.place(cb, bxy, yb)
    return (a, np.asarray(c)), (b, bxy)


def _detect(bench, cam):
    C = bench.cams[cam]
    img = C.capture(bench.s.cid)
    o0, o1 = {}, {}
    old = C.detect_image(*img, None, 150, o0, segment=False)
    new = C.detect_image(*img, None, 150, o1, segment=True)
    return old, new, o0, o1


def _found(dets, cls, xy, tol=0.004):
    return [d for d in dets if d.cls == cls and d.consistent and d.source != "unknown"
            and np.hypot(*(d.xy - xy)) < tol]


def _key(x):
    return (x.cls, x.w, x.l, x.yaw, x.height, x.n_px, x.consistent)


def _same(a, b) -> bool:
    return len(a) == len(b) and all(_key(x) == _key(y) and np.array_equal(x.xy, y.xy)
                                    and np.array_equal(x.chroma, y.chroma) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("cam,ca,cb,gap,c", [
    ("bench", "red", "blue", 0.001, (0.44, 0.02)),     # 紅方塊藏在藍長方柱旁（T305b 情境的類別）
    ("bench", "green", "blue", 0.002, (0.45, 0.03)),   # T304 P7 s61：藍柱貼著綠柱 2.09 mm
    ("belt", "blue", "red", 0.0024, (0.44, 0.45)),     # T305b λ_f = 20 seed 1：輸送帶末端 2.43 mm
    ("bench", "blue", "blue", 0.0012, (0.46, 0.01)),   # 同類別、同高度（T208d 92：1.23 mm）
])
def test_merged_pair_is_split(bench, cam, ca, cb, gap, c):
    """8 個方向：舊偵測合併（兩件同一連通區）者新偵測須各找到一件；未合併者新舊逐位元相同；
    至少 2 個方向合併。"""
    n_merged = 0
    for phi in np.arange(8) * np.pi / 4 + 0.1:
        (a, axy), (b, bxy) = _place_pair(bench, ca, 0.3, cb, -0.4, phi, gap, c)
        C = bench.cams[cam]
        img = C.capture(bench.s.cid)
        o0, o1 = {}, {}
        old = C.detect_image(*img, None, 150, o0, segment=False)
        new = C.detect_image(*img, None, 150, o1, segment=True)
        seg = img[2] & ((1 << 24) - 1)
        lab = o0["labels"]
        merged = np.bincount(lab[seg == a]).argmax() == np.bincount(lab[seg == b]).argmax()
        if not merged:
            assert _same(old, new) and o1["segment"] == []
            continue
        n_merged += 1
        assert len(old) == 1
        fa, fb = _found(new, ca, axy), _found(new, cb, bxy)
        assert len(fa) == 1 and len(fb) == 1, phi
        assert {fa[0].source, fb[0].source} <= {"split", "split2"}
        assert o1["segment"][0]["reason"] in ("cores", "oversize")
    assert n_merged >= 2


def test_same_class_touching_split2(bench):
    (a, axy), (b, bxy) = _place_pair(bench, "green", 0.0, "green", 0.0, 0.2, 0.0, (0.45, 0.02))
    old, new, _o0, o1 = _detect(bench, "bench")
    assert len(old) == 1 and not _found(old, "green", axy) and not _found(old, "green", bxy)
    assert len(_found(new, "green", axy, 0.005)) == 1 and len(_found(new, "green", bxy, 0.005)) == 1
    assert [d.source for d in new] == ["split2", "split2"] and o1["segment"][0]["reason"] == "oversize"


def test_isolated_and_tipped_parts_unchanged(bench):
    """單一零件（直立、側躺圓柱、側躺長方柱、傾斜 5°）：合併判別不觸發，偵測與舊版逐位元相同。"""
    import pybullet as pb

    poses = [("red", None), ("blue", None), ("green", None),
             ("green", pb.getQuaternionFromEuler((np.pi / 2, 0, 0.7))),
             ("blue", pb.getQuaternionFromEuler((np.pi / 2, 0, -0.4))),
             ("blue", pb.getQuaternionFromEuler((0, np.pi / 2, 0.2))),
             ("red", pb.getQuaternionFromAxisAngle((0.6, 0.8, 0.0), np.radians(5.0)))]
    for cam, c in (("bench", (0.46, 0.02)), ("belt", (0.43, 0.45))):
        for cls, q in poses:
            bench.clear()
            from sixaxis.injectgeom import vertices

            qq = (0, 0, np.sin(0.15), np.cos(0.15)) if q is None else q
            V = vertices(CLASSES[cls].spec, (c[0], c[1], 0.0), qq)
            bench.place(cls, c, 0.0, quat=qq, z=0.10 - float(V[:, 2].min()))
            old, new, _o0, o1 = _detect(bench, cam)
            assert o1["segment"] == [], (cam, cls, q)
            assert len(old) == len(new) == 1
            a, b = old[0], new[0]
            assert (a.cls, a.w, a.l, a.yaw, a.height, a.n_px, a.consistent) == (
                b.cls, b.w, b.l, b.yaw, b.height, b.n_px, b.consistent)
            assert np.array_equal(a.xy, b.xy) and np.array_equal(a.chroma, b.chroma) and b.source == "cc"


def test_tipped_neighbor_becomes_obstacle(bench):
    """側躺圓柱（無水平頂面）貼著直立藍柱：舊偵測只有藍柱；新偵測藍柱位置正確，圓柱區域被另一個偵測覆蓋
    （未知障礙或自身偵測），不會被當成可抓的一致零件。"""
    import pybullet as pb

    from sixaxis.injectgeom import hull2, vertices
    from sixaxis.sorting import _overlap

    bench.clear()
    qc = pb.getQuaternionFromEuler((np.pi / 2, 0, 0.0))  # 圓柱軸沿 y
    c = np.array([0.44, 0.02])
    bench.place("green", c, 0.0, quat=qc, z=0.10 + 0.025)
    bxy = c + np.array([0.025 + 0.02 + 0.001, 0.0])  # 圓柱 x 半寬 25 mm、藍柱 x 半寬 20 mm、間隙 1 mm
    bench.place("blue", bxy, 0.0)
    old, new, _o0, o1 = _detect(bench, "bench")
    assert len(old) == 1 and _found(new, "blue", bxy)
    fp = hull2(vertices(CLASSES["green"].spec, (c[0], c[1], 0.125), qc)[:, :2])
    cov = [d for d in new if not _found([d], "blue", bxy) and _overlap(np.asarray(d.poly), fp)]
    assert cov and not any(d.consistent for d in cov)
    print(o1["segment"], [(d.cls, d.source, d.consistent) for d in new])


def test_tilted_single_not_flagged(bench):
    """傾斜 10° 的單一零件（舊偵測仍判一致：頂面帶只是高側一條）：
    平滑相連的頂面屬於同一零件 → 不觸發 residual。"""
    import pybullet as pb

    from sixaxis.injectgeom import vertices

    for cls in ("red", "blue", "green"):
        for ax in (0.0, 1.2, 2.5):
            bench.clear()
            q = pb.getQuaternionFromAxisAngle((float(np.cos(ax)), float(np.sin(ax)), 0.0), np.radians(10.0))
            c = (0.46, 0.02)
            V = vertices(CLASSES[cls].spec, (c[0], c[1], 0.0), q)
            bench.place(cls, c, 0.0, quat=q, z=0.10 - float(V[:, 2].min()))
            old, new, _o0, o1 = _detect(bench, "bench")
            assert o1["segment"] == [] and _same(old, new), (cls, ax)


def test_leaning_neighbor_core_below_top(bench):
    """傾斜 20° 的藍柱（最高表面非水平）貼著直立紅方塊：舊偵測只描述最高的傾斜面（紅方塊被藏住）；
    唯一的水平核心（紅方塊頂面）低於連通區頂面帶 → cores 判別：紅方塊被找到，傾斜藍柱為未知障礙（不可抓）。"""
    import pybullet as pb

    from sixaxis.injectgeom import hull2, vertices
    from sixaxis.sorting import _overlap

    bench.clear()
    q = pb.getQuaternionFromAxisAngle((1.0, 0.0, 0.0), np.radians(20.0))
    c = np.array([0.44, 0.02])
    V = vertices(CLASSES["blue"].spec, (c[0], c[1], 0.0), q)
    zb = 0.10 - float(V[:, 2].min())
    bench.place("blue", c, 0.0, quat=q, z=zb)
    fpb = hull2(vertices(CLASSES["blue"].spec, (c[0], c[1], zb), q)[:, :2])
    rxy = np.array([fpb[:, 0].min() - 0.025 - 0.001, c[1]])  # 傾斜藍柱 −x 側、俯視輪廓間隙 1 mm
    bench.place("red", rxy, 0.0)
    old, new, o0, o1 = _detect(bench, "bench")
    assert len(old) == 1 and not _found(old, "red", rxy)
    assert len(_found(new, "red", rxy)) == 1
    assert o1["segment"][0]["reason"] == "cores" and o1["segment"][0]["cores"] == 1
    cov = [d for d in new if d.source == "unknown" and _overlap(np.asarray(d.poly), fpb)]
    assert cov and not any(d.consistent and d.cls == "blue" for d in new)


@pytest.mark.slow
def test_cell_flag_plumbing():
    """CellConfig.seg_fix → 取料區相機 segment；ShiftConfig.seg_fix → 輸送帶末端相機。"""
    from sixaxis.guard import GuardCell
    from sixaxis.shift import ShiftCell

    for flag in (True, False):
        c = GuardCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=1.0, seg_fix=flag))
        try:
            assert c.cam.segment is flag
        finally:
            c.close()
        s = ShiftCell(scfg=ShiftConfig(seed=1, T_shift=1.0, seg_fix=flag))
        try:
            assert s.cam.segment is flag and s.ccfg.seg_fix is flag
        finally:
            s.close()


@pytest.mark.slow
def test_t304_p7_s61_scene_split():
    """F005 唯一變差回合（T304 P7 s61）：推移把藍柱推到綠柱旁 2.09 mm（8.06 s，該次分類預觸停止）。
    推移後第一張未遮擋影像：舊偵測（同一張影像）綠柱被藏住；F006 兩件各一個一致偵測（位置誤差 < 2 mm）。
    之後 F006 先分類綠柱（舊偵測下不可見）→ 藍柱的抓取不再被擋
    （F005 報告中此回合以 pretouch_blocked 升級）。"""
    import pybullet as pb

    from sixaxis.guard import CellFault, GuardConfig
    from sixaxis.ordercell import OrderCell

    cfg = CellConfig(policy="bt", seed=61, T_m=15.0, n_tray=3, t_limit=8.5)
    c = OrderCell(ccfg=cfg, gcfg=GuardConfig(guard=True), inject=(CellFault("move", nth=1),),
                  program="Sort all objects while machining 4 parts")
    cam = c.cam
    det0, seen = cam.detect, {}

    def detect(cid, robot_id=None, min_px=150, out=None):
        o = {} if out is None else out
        img = cam.capture(cid)
        dets = cam.detect_image(*img, robot_id, min_px, o)
        if c.t > 8.1 and o["occluded_px"] <= 50 and "old" not in seen:
            pos = [(it.cls, np.array(pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0][:2]))
                   for it in c.items if not it.done]
            seen.update(t=c.t, old=cam.detect_image(*img, robot_id, min_px, {}, segment=False), new=dets,
                        seg=o["segment"], pos=pos)
        return dets

    try:
        assert cam.segment is True
        cam.detect = detect
        m = c.run()
        f = next(x for x in c.inj.stats() if x.get("fired"))
        assert f["cls"] == "blue" and abs(f["items_clear_mm"] - 2.09) < 0.05
        assert "old" in seen
        to = np.array(f["to"])
        near = {k: v for k, v in seen["pos"] if k in ("blue", "green") and np.hypot(*(v - to)) < 0.08}
        assert set(near) == {"blue", "green"}
        assert not _found(seen["old"], "green", near["green"], 0.002)  # 舊：綠柱被藏住
        for cls, xy in near.items():
            assert len(_found(seen["new"], cls, xy, 0.002)) == 1
        assert any(x["reason"] == "cores" for x in seen["seg"])
        sk = [(x["action"], x["ok"]) for x in m["skills"]]
        assert sk[:3] == [("load", True), ("sort", False), ("sort", True)]
    finally:
        cam.detect = det0
        c.close()
