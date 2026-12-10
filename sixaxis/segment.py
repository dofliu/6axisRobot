"""F006 感知分層：俯視相機前景連通區的合併判別與分割（`OverheadCamera.segment=True`）。

問題（F004 §7、F005 §5.5）：`OverheadCamera.detect` 以「高出背景 6 mm」的前景做 8-連通標記，
一個連通區＝一個偵測，頂面＝z ≥ z_98% − 4 mm。兩件俯視輪廓間隙 ≲ 3 mm 時
（透視下較高件的側面或間隙底部仍高於前景門檻）兩件連成一塊，頂面只框到較高的那件，
另一件從偵測清單消失 → 抓取 2.5D 檢查看不到它（預觸停止、`pretouch_blocked` 需人員）。

模型與判據（只用 RGB-D 影像；不讀模擬真值）：
1. **水平頂面核心**（plateau）：零件直立時頂面是水平面，深度反投影高度在面內為常數；側面（鉛直面）在俯視影像中
   相鄰像素高度差很大（側面投影寬度 ≈ h·tan θ，θ 為視線離鉛直角；取料區 ROI 內 θ ≤ 12°，每像素高度差
   ≥ 0.66 mm / tan 12° ≈ 3 mm）。局部平坦＝3×3 鄰域高度極差 ≤ `SEG_FLAT`（0.5 mm；桌面像素 0.66–0.79 mm
   → 斜率 ≤ 0.38，約 21°），4-連通標記，像素數 ≥ `SEG_CORE_PX` 且高度標準差 ≤ `SEG_CORE_STD` 者
   為一個頂面核心。
   同一剛體不可能有兩個核心：長方體/圓柱相鄰兩面夾 90°，兩面同時與水平夾角 < 21° 不可能
   （例外：手臂橫過頂面把它切開 → 見第 5 點）。
   不同高度的兩件（紅 50、綠 60、藍 70 mm）之間必有台階（核心被高度差 ≥ 10 mm 的像素帶隔開）；
   同高度兩件只要間隙內有一個像素取樣點（TinyRenderer 每像素取樣一點、無反鋸齒），
   該點看到間隙下方 → 核心分開。
2. **合併判別**（任一成立才進入分割；否則回傳 None，偵測與舊版逐位元相同）：
   * cores：連通區含 ≥ 2 個頂面核心，或唯一的核心低於連通區頂面帶（z_98% − 4 mm）——單一零件不會有低於自身
     最高表面的水平面（本專案零件皆為凸體），最高處屬於另一件傾斜/倒下的零件；
   * oversize：只有 ≤ 1 個核心、頂面高度與色度類別相符，但頂面凸包面積 > `SEG_AREA`（1.5）× 類別頂面面積——
     單一零件任何靜置姿態的頂面面積比 ≤ 1.17（透視不放大頂面），同類別兩件貼合（間隙 < 1 px）≈ 2；
   * residual：≤ 1 個核心、舊偵測一致，但連通區有 ≥ min_px 像素落在偵測俯視輪廓（及與頂面帶平滑相連之表面的
     凸包，見 `_smooth_dist`）外擴 `SEG_EXPLAIN` 之外、
     且最遠超出 ≥ `SEG_RES_FAR`（25 mm；直立零件的側面像素反投影 xy 落在本身輪廓上，傾斜 θ 者超出 h·sin θ；
     超出者屬於另一個沒有水平頂面的物體，例如倒下的零件）。
3. **分割**：每個核心以同高度帶（|z − z_c| ≤ 4 mm，同舊版頂面定義）向外長 `SEG_GROW` 像素補回邊緣 → 頂面像素；
   位置＝頂面 xy 質心、尺寸/方位＝頂面最小外接矩形（與舊版相同）。
   連通區每個像素歸屬到「俯視輪廓半平面距離」最小的零件
   （≤ `SEG_EXPLAIN` 才算已解釋；側面像素反投影落在輪廓上）
   → 色度與像素數只取歸屬像素（類別＝色度最近）。
   oversize 頂面嘗試二分（主軸方向 2-means；兩半的外接矩形都須與類別頂面尺寸相符 `SEG_FIT`，否則不採用）。
4. **未解釋區域**：不屬於任何零件的像素（8-連通、≥ min_px）→ 「含未知零件」障礙偵測（`source="unknown"`、
   `consistent=False`：不會被選為抓取目標，但列入其他物件的抓取 2.5D 檢查與規劃障礙；俯視輪廓＝該區所有點的
   最小外接矩形，高度＝98 百分位）。無法二分的 oversize 頂面亦轉為未知障礙。

5. **手臂遮擋**：ROI 內手臂像素 > `OCCL_PX`（50）的影像不分割（T111/T208a 起所有使用者都會丟棄該影像、退到觀測
   姿態重拍；回合重跑中手臂橫過綠圓柱頂面曾把一個頂面切成兩個核心）；≤ 50 px 時，經同一片手臂像素（外擴 2 px）
   相連且同高的核心視為同一頂面（`flat_cores(robot=)`）。

逐位元保證：segment=False 或連通區未觸發合併判別時，`detect` 的輸出與 F005 以前完全相同
（同一段程式計算舊偵測；本模組只在判別成立時取代該連通區的偵測）。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from . import scene as S
from .robot import wrap_pi

SEG_FLAT = 0.0005  # 局部平坦：3×3 鄰域高度極差上限 [m]
SEG_CORE_PX = 400  # 頂面核心最少像素（紅方塊頂面 ≈ 5800 px@0.66 mm、≈ 4000 px@0.79 mm）
SEG_CORE_STD = 0.0015  # 核心高度標準差上限 [m]（水平面）
SEG_BAND = 0.004  # 頂面帶（同舊版 top = z ≥ z98 − 4 mm）
SEG_GROW = 2  # 核心外長像素數（補回被平坦判據剔除的頂面邊緣 1–2 px）
SEG_EXPLAIN = 0.003  # 像素反投影 xy 在偵測輪廓外擴 3 mm 內＝已解釋（側面）
SEG_RES_FAR = 0.025  # residual 判別：未解釋區域最遠須超出輪廓 25 mm——傾斜 θ 的單一零件側面超出 h·sin θ
# （藍 70 mm、θ = 10° 時 12 mm；受控掃描以 10 mm 門檻在傾斜 5–10° 的單件誤觸發 12/48），
# 被藏住的鄰件超出 ≥ 其最小尺寸 40–50 mm
SEG_SMOOTH = 0.002  # residual 判別：與頂面帶平滑相連（3×3 高度極差 ≤ 2 mm）的表面屬於同一零件
SEG_AREA = 1.5  # oversize：頂面凸包面積 > 1.5 × 類別頂面面積
SEG_FIT = 0.004  # 二分驗證：兩半外接矩形與類別頂面尺寸差 ≤ 4 mm


def spec_top(spec) -> tuple[float, float]:
    """類別頂面尺寸（短邊, 長邊）[m]。"""
    if spec.shape == "box":
        a, b = spec.size[0], spec.size[1]
    else:
        a = b = 2 * spec.size[0]
    return (min(a, b), max(a, b))


def rect_full(xy) -> tuple[np.ndarray, float, float, float, float]:
    """最小面積外接矩形（旋轉卡尺，同 `sorting.min_area_rect`）另回傳矩形中心：
    (中心, 角度 a, w, l, 凸包面積)。"""
    hull = ConvexHull(xy)
    H = xy[hull.vertices]
    best = None
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]
        a = np.arctan2(e[1], e[0])
        u = np.array([np.cos(a), np.sin(a)])
        v = np.array([-u[1], u[0]])
        pu, pv = H @ u, H @ v
        w, l = pu.max() - pu.min(), pv.max() - pv.min()
        if best is None or w * l < best[1] * best[2]:
            c = u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
            best = (float(a), float(w), float(l), c)
    a, w, l, c = best
    return c, a, w, l, float(hull.volume)


def halfplane_dist(poly, xy) -> np.ndarray:
    """點到凸多邊形的「最大半平面距離」（內部 ≤ 0；外部 ≤ 真實距離、角落處為斜接外擴）。"""
    poly = np.asarray(poly, float)
    c = poly.mean(axis=0)
    out = np.full(len(xy), -np.inf)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = np.array([e[1], -e[0]]) / max(np.hypot(*e), 1e-12)
        if np.dot(c - a, n) > 0:
            n = -n
        out = np.maximum(out, (xy - a) @ n)
    return out


def top_area(spec) -> float:
    """類別頂面面積 [m²]。"""
    if spec.shape == "box":
        return float(spec.size[0] * spec.size[1])
    return float(np.pi * spec.size[0] ** 2)


def _oversize(h, area, spec) -> bool:
    """頂面不可能是單一零件：高度與類別相符（|Δh| < 10 mm，同一致性判據）
    且頂面凸包面積 > `SEG_AREA` × 類別頂面。
    不要求形狀一致（同類兩件貼合的聯集外接矩形常被判成「圓」）。單一零件任何靜置姿態的頂面面積比上限：
    紅方塊 1.0、藍長方柱側躺（40 × 70 面朝上、高 60 mm）1.17、綠圓柱側躺頂帶（27 × 60 mm）0.83 → 不會觸發；
    同類別兩件貼合 ≈ 2.0。（曾另用「一致偵測的外接矩形邊長超過類別頂面 8 mm」：側躺藍柱高 60 mm 與藍類別差
    9.9 mm 仍被判一致、長邊 70 > 68 mm 而誤觸發，已移除。）"""
    if abs(h - spec.height) >= 0.01:
        return False
    return area > SEG_AREA * top_area(spec)


def flat_cores(M, Z, robot=None) -> list[tuple[np.ndarray, float]]:
    """水平頂面核心：[(mask, 中位高度)]（M、Z 為連通區外接框內的遮罩與高度）。
    robot：手臂自我遮罩（同框）。手臂細長部分橫過頂面會把一個頂面切成兩塊：被同一片手臂像素（外擴 2 px）
    連起來、且高度差 ≤ `SEG_BAND` 的核心視為同一個頂面（不當成兩件）。"""
    Zf = np.where(M, Z, -1.0)  # 連通區外視為極低 → 邊界像素不平坦
    rng = ndimage.maximum_filter(Zf, size=3) - ndimage.minimum_filter(Zf, size=3)
    flat = M & (rng <= SEG_FLAT)
    lab, n = ndimage.label(flat)
    if n == 0:
        return []
    sizes = ndimage.sum(flat, lab, np.arange(1, n + 1))
    cores = []
    for i in np.nonzero(sizes >= SEG_CORE_PX)[0]:
        c = lab == i + 1
        zc = Z[c]
        if float(zc.std()) <= SEG_CORE_STD:
            cores.append((c, float(np.median(zc))))
    if robot is not None and len(cores) >= 2 and robot.any():
        R = ndimage.binary_dilation(robot, structure=np.ones((3, 3), bool), iterations=2)
        K = R.copy()
        for c, _z in cores:
            K |= c
        kl, _ = ndimage.label(K, structure=np.ones((3, 3)))
        merged: list = []
        for c, z in cores:
            k = int(np.bincount(kl[c]).argmax())
            hit = next((g for g in merged if g[0] == k and abs(g[2] - z) <= SEG_BAND), None)
            if hit is None:
                merged.append([k, c.copy(), z])
            else:
                hit[1] |= c
                hit[2] = float(np.median(Z[hit[1]]))
        cores = [(c, z) for _k, c, z in merged]
    return cores


def _smooth_dist(M, Z, P2) -> np.ndarray:
    """連通區像素到「與頂面帶平滑相連的表面」俯視凸包的半平面距離（residual 判別用）。
    平滑＝3×3 鄰域高度極差 ≤ `SEG_SMOOTH`（斜率 ≤ 1.5、約 56°）；傾斜的單一零件頂面是一個平面，整面與頂面帶
    平滑相連（受控掃描中傾斜 10° 的方塊頂面帶只是高側一條，其餘頂面曾被當成未解釋區域）；
    被藏住的鄰件與主零件頂面之間隔著主零件的鉛直側面（每像素高度差 ≥ 數 mm）或間隙，不會平滑相連。"""
    Zf = np.where(M, Z, -1.0)
    rng = ndimage.maximum_filter(Zf, size=3) - ndimage.minimum_filter(Zf, size=3)
    smooth = M & (rng <= SEG_SMOOTH)
    zt = np.percentile(Z[M], 98)
    top0 = M & (Z >= zt - SEG_BAND)
    lab, _n = ndimage.label(smooth, structure=np.ones((3, 3)))
    ids = np.unique(lab[top0 & smooth])
    S = top0 | np.isin(lab, ids[ids > 0])
    pts = P2[S]
    if len(pts) < 3:
        return np.full(int(M.sum()), np.inf)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:  # 共線等退化情形：不擴大解釋範圍
        return np.full(int(M.sum()), np.inf)
    return halfplane_dist(hull, P2[M])


def _grow(core, M, Z, zc) -> np.ndarray:
    band = M & (np.abs(Z - zc) <= SEG_BAND)
    return band & ndimage.binary_dilation(core, structure=np.ones((3, 3), bool), iterations=SEG_GROW)


def _split2(top, P2, spec) -> list[np.ndarray] | None:
    """oversize 頂面二分：主軸方向初始化的 2-means（xy），兩半外接矩形須與類別頂面相符。"""
    idx = np.argwhere(top)
    xy = P2[top]
    if len(xy) < 2 * SEG_CORE_PX:
        return None
    mu = xy.mean(axis=0)
    U = np.linalg.svd(xy - mu, full_matrices=False)[2]
    s = (xy - mu) @ U[0]
    lab = s > 0
    for _ in range(20):
        if lab.all() or not lab.any():
            return None
        c0, c1 = xy[~lab].mean(axis=0), xy[lab].mean(axis=0)
        new = np.sum((xy - c1) ** 2, axis=1) < np.sum((xy - c0) ** 2, axis=1)
        if np.array_equal(new, lab):
            break
        lab = new
    want = spec_top(spec)
    halves = []
    for k in (False, True):
        sel = lab == k
        if sel.sum() < SEG_CORE_PX:
            return None
        _c, _a, w, l, _area = rect_full(xy[sel])
        got = (min(w, l), max(w, l))
        if abs(got[0] - want[0]) > SEG_FIT or abs(got[1] - want[1]) > SEG_FIT:
            return None
        m = np.zeros_like(top)
        m[tuple(idx[sel].T)] = True
        halves.append(m)
    return halves


def segment_component(m, P, rgb, d0, min_px: int, classes: dict, make_det, round_t: float,
                      info: list | None = None, robot=None):
    """單一前景連通區的合併判別與分割；未觸發判別回傳 None（呼叫端保留舊偵測 d0）。

    m：連通區遮罩（全影像）；P：反投影點；rgb；d0：舊版偵測（None＝頂面點太少，不處理）；
    make_det(cls, xy, yaw, w, l, height, roundness, n_px, chroma) → Detection；classes：CLASSES。
    """
    if d0 is None:
        return None
    ys, xs = np.nonzero(m)
    H, W = m.shape
    sl = (slice(max(ys.min() - 2, 0), min(ys.max() + 3, H)),
          slice(max(xs.min() - 2, 0), min(xs.max() + 3, W)))
    M, Ps, RGB = m[sl], P[sl], rgb[sl]
    Z, P2 = Ps[..., 2], Ps[..., :2]
    cores = flat_cores(M, Z, None if robot is None else robot[sl])
    reason = None
    far_mm = None
    tops = []
    z98 = float(np.percentile(Z[M], 98))
    if len(cores) >= 2 or (len(cores) == 1 and cores[0][1] < z98 - SEG_BAND):
        # 唯一的水平核心低於連通區頂面帶：最高的表面不是水平頂面（傾斜/倒下的零件），核心屬於另一件
        reason = "cores"
        tops = [_grow(c, M, Z, zc) for c, zc in cores]
    else:
        spec = classes[d0.cls].spec
        if _oversize(d0.height, d0.roundness * d0.w * d0.l, spec):
            reason = "oversize"
        elif d0.consistent:
            dist = np.minimum(halfplane_dist(d0.poly, P2[M]), _smooth_dist(M, Z, P2))
            far = dist > SEG_EXPLAIN
            far_mm = float(dist.max()) * 1e3
            if far.sum() >= min_px and far_mm >= SEG_RES_FAR * 1e3:
                reason = "residual"
        if reason is not None:
            zt = np.percentile(Z[M], 98)
            tops = [M & (Z >= zt - SEG_BAND)]  # 與舊版頂面相同
    if reason is None:
        return None
    # --- 每個頂面 → 幾何（類別待歸屬像素決定）
    geo = []  # (top mask, xy, yaw, w, l, height, roundness, spec 供 oversize 判斷)
    for t in tops:
        pts = Ps[t]
        if len(pts) < 10:
            continue
        zt = np.percentile(pts[:, 2], 98)
        _c, a, w, l, area = rect_full(pts[:, :2])
        geo.append([t, pts[:, :2].mean(axis=0), wrap_pi(a), w, l, float(zt - S.BENCH_TOP), area / (w * l)])
    # oversize 頂面：嘗試二分；不成立 → 不列為零件（像素留給未知障礙）
    parts = []
    split_n = 0
    for g in geo:
        t, xy, yaw, w, l, h, rd = g
        ch = RGB[t].mean(axis=0)
        ch = ch / ch.sum()
        cls = min(classes, key=lambda c: np.linalg.norm(classes[c].chroma - ch))
        if _oversize(h, rd * w * l, classes[cls].spec):
            halves = _split2(t, P2, classes[cls].spec)
            if halves is None:
                continue
            split_n += 1
            for hm in halves:
                pts = Ps[hm]
                zt = np.percentile(pts[:, 2], 98)
                _c, a, w2, l2, area = rect_full(pts[:, :2])
                parts.append([hm, pts[:, :2].mean(axis=0), wrap_pi(a), w2, l2, float(zt - S.BENCH_TOP),
                              area / (w2 * l2), "split2"])
        else:
            parts.append([*g, "split" if reason == "cores" else reason])
    # --- 像素歸屬（俯視輪廓半平面距離最小者；≤ SEG_EXPLAIN 才算已解釋）
    q = P2[M]
    owner = np.full(len(q), -1)
    if parts:
        D = []
        for p in parts:
            _t, xy, yaw, w, l, h, rd, _src = p
            poly = _poly(xy, yaw, w, l, rd, round_t)
            D.append(halfplane_dist(poly, q))
        D = np.array(D)
        k = np.argmin(D, axis=0)
        ok = D[k, np.arange(len(q))] <= SEG_EXPLAIN
        owner[ok] = k[ok]
        for i, p in enumerate(parts):  # 頂面像素一律屬於自己
            owner[p[0][M]] = i
    rgbq = RGB[M]
    dets = []
    for i, p in enumerate(parts):
        _t, xy, yaw, w, l, h, rd, src = p
        sel = owner == i
        ch = rgbq[sel].mean(axis=0)
        ch = ch / ch.sum()
        cls = min(classes, key=lambda c: np.linalg.norm(classes[c].chroma - ch))
        d = make_det(cls, xy, yaw, w, l, h, rd, int(sel.sum()), ch)
        spec = classes[cls].spec
        d.consistent = bool(abs(d.height - spec.height) < 0.01 and ((d.roundness < round_t)
                                                                     == (spec.shape == "cylinder")))
        d.source = src
        dets.append(d)
    # --- 未解釋區域 → 含未知零件的障礙
    res = np.zeros_like(M)
    res[M] = owner < 0
    lab, n = ndimage.label(res, structure=np.ones((3, 3)))
    n_unknown = 0
    for k in range(1, n + 1):
        b = lab == k
        if b.sum() < min_px:
            continue
        pts = Ps[b]
        zt = np.percentile(pts[:, 2], 98)
        c, a, w, l, area = rect_full(pts[:, :2])
        ch = RGB[b].mean(axis=0)
        ch = ch / ch.sum()
        cls = min(classes, key=lambda c_: np.linalg.norm(classes[c_].chroma - ch))
        d = make_det(cls, c, wrap_pi(a), w, l, float(zt - S.BENCH_TOP), area / (w * l), int(b.sum()), ch)
        d.consistent = False
        d.source = "unknown"
        dets.append(d)
        n_unknown += 1
    if info is not None:
        info.append({"reason": reason, "cores": len(cores), "far_mm": far_mm, "n_px": int(M.sum()),
                     "parts": len(parts),
                     "split2": split_n, "unknown": n_unknown, "cls": [d.cls for d in dets],
                     "src": [d.source for d in dets]})
    return dets


def _poly(xy, yaw, w, l, rd, round_t):
    from .sorting import circle_poly, rect_poly

    if rd < round_t:
        return circle_poly(xy, max(w, l) / 2)
    return rect_poly(xy, yaw, w / 2, l / 2)


# ---------------------------------------------------------------------- 受控合併試驗台
class PairBench:
    """受控合併試驗：T006 工作站（`GraspScene(workcell=True)`，手臂在相機視野外）
    ＋取料區相機（T208a/T208d/T304）與輸送帶末端相機（T305，`shift.BELT_CAM_*`）。
    零件以 `Gripper.spawn` 擺放在指定位姿，不推進模擬
    （間隙為精確幾何值）；真值只用於量測（分割影像的 body id、零件位姿）。私有暫存 URDF，可平行。"""

    def __init__(self):
        import tempfile
        from pathlib import Path

        from .graspsim import GraspScene
        from .gripper import CUBE
        from .shift import BELT_CAM_EYE, BELT_CAM_FOV, BELT_CAM_SIZE, BELT_CAM_TARGET, BELT_ROI
        from .sorting import OverheadCamera, home_q

        self._td = tempfile.TemporaryDirectory()
        self.s = GraspScene(CUBE, workcell=True, urdf_path=Path(self._td.name) / "arm_gripper.urdf")
        s = self.s
        import pybullet as pb

        pb.removeBody(s.obj, physicsClientId=s.cid)
        s.wc.parts.clear()
        q0 = home_q()
        s.sim.set_state(q0)
        self.cams = {"bench": OverheadCamera(),
                     "belt": OverheadCamera(eye=BELT_CAM_EYE, target=BELT_CAM_TARGET, fov=BELT_CAM_FOV,
                                            size=BELT_CAM_SIZE, roi=BELT_ROI, roi_margin=0.0)}
        for c in self.cams.values():
            c.calibrate(s.cid)
        self.bodies: list[int] = []

    def close(self):
        self.clear()
        self.s.close()
        self._td.cleanup()

    def clear(self):
        import pybullet as pb

        for b in self.bodies:
            pb.removeBody(b, physicsClientId=self.s.cid)
        self.bodies = []

    def place(self, cls: str, xy, yaw: float, quat=None, z: float | None = None) -> int:
        """直立（預設）或指定姿態 quat/中心高度 z 擺放一件。"""
        from .sorting import CLASSES

        sp = CLASSES[cls].spec
        z = S.BENCH_TOP + sp.height / 2 if z is None else z
        q = [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)] if quat is None else list(quat)
        b = self.s.g.spawn(sp, [float(xy[0]), float(xy[1]), z], q)
        self.bodies.append(b)
        return b


def pair_offset(cls_a: str, yaw_a: float, cls_b: str, yaw_b: float, phi: float, gap: float) -> float:
    """B 中心沿方向 φ 離 A 中心的距離 r，使兩件直立俯視輪廓有號距離 = gap
    （`injectgeom.poly_sdist`，二分）。"""
    from .injectgeom import hull2, poly_sdist, vertices
    from .sorting import CLASSES

    def fp(cls, xy, yaw):
        sp = CLASSES[cls].spec
        V = vertices(sp, (xy[0], xy[1], 0.0), (0, 0, np.sin(yaw / 2), np.cos(yaw / 2)))
        return hull2(V[:, :2])

    A = fp(cls_a, (0.0, 0.0), yaw_a)
    u = np.array([np.cos(phi), np.sin(phi)])
    lo, hi = 0.0, 0.2
    for _ in range(32):  # 區間 0.2–0.25 m / 2³² < 1e-10 m
        r = (lo + hi) / 2
        if poly_sdist(A, fp(cls_b, r * u, yaw_b)) < gap:
            lo = r
        else:
            hi = r
    return (lo + hi) / 2
