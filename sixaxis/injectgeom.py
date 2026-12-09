"""F005：故障注入落點與靜態場景體的間隙（純幾何，不推進模擬、不改任何 body 狀態）。

T208d 的取料前推移注入器（`guard.CellFaultInjector._displace`）以 `resetBasePositionAndOrientation` 瞬移物件。
若落點與靜態體（治具後擋板 `fix_back` 等）重疊，下一個物理步的接觸求解會以穿透深度為依據把物件彈出
（PyBullet 的 split-impulse／ERP 穿透恢復，QA 2026-12-09 量到 0.5–1.5 m/s），這是注入器本身造成的假象，
不是「物件被人或外力推移」的故障。本模組只負責判定「候選落點是否與靜態體重疊」與有號間隙。

模型
* 物件為凸體（長方體或圓柱），姿態 R、中心 p。以頂點集合（圓柱取上下兩圓的外切正 N 邊形頂點，
  外切 → 只會高估輪廓 r(1/cos(π/N) − 1)，N = 64、r = 25 mm 時 0.03 mm，判定偏保守）表示：
  * 鉛直範圍 [z_lo, z_hi] = 頂點 z 的極值；
  * 俯視輪廓 = 頂點 xy 投影的凸包（凸體投影仍為凸集，等於投影點集的凸包）。
* 靜態體為軸對齊長方體（T006 工作站以 `Workcell._box` 建立、皆無旋轉；尺寸由 `planning.boxes_from_bodies`
  讀 PyBullet 碰撞形狀）。
* 判定：鉛直重疊 > `Z_TOL`（1 mm，排除放在其上的支撐面；工作台本身另以名稱排除）且俯視有號距離 < 0 → 重疊。
  直立物件（R 的 z 軸與世界 z 平行）時「棱柱 × 軸對齊長方體」的相交等價於「鉛直區間相交且俯視多邊形相交」，
  判定為精確；傾倒物件時投影凸包是物件的外包，判定偏保守（只會多排除）。
* 俯視有號距離（兩凸多邊形）：分離軸定理（SAT，Ericson《Real-Time Collision Detection》§4.4、§5.2）——
  候選軸＝兩多邊形各邊法向；任一軸分離 → 不相交，距離＝頂點到對方邊的最短距離（凸多邊形間最近點必落在
  某頂點–邊對上）；全部軸重疊 → 相交，有號距離＝−min 軸上重疊量（最小平移距離，凸多邊形時在邊法向上取得）。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

Z_TOL = 1e-3  # 鉛直重疊小於此值視為支撐接觸（物件靜置在其頂面上）[m]
N_CYL = 64  # 圓柱輪廓外切多邊形邊數


def _rot(quat) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def vertices(spec, pos, quat) -> np.ndarray:
    """物件（`gripper.ObjectSpec`：box size=(x, y, z) 全長；cylinder size=(r, h)）在 (pos, quat) 的頂點。"""
    R = _rot(quat)
    if spec.shape == "box":
        h = np.asarray(spec.size, float) / 2
        sg = (-1, 1)
        loc = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in sg for sy in sg for sz in sg])
    else:
        r, hz = float(spec.size[0]) / np.cos(np.pi / N_CYL), float(spec.size[1]) / 2
        th = 2 * np.pi * np.arange(N_CYL) / N_CYL
        ring = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
        loc = np.vstack([np.hstack([ring, np.full((N_CYL, 1), sz * hz)]) for sz in (-1, 1)])
    return loc @ R.T + np.asarray(pos, float)


def hull2(P) -> np.ndarray:
    """2D 點集凸包頂點（逆時針）。"""
    P = np.asarray(P, float)
    return P[ConvexHull(P).vertices]


def _normals(A: np.ndarray) -> np.ndarray:
    e = np.roll(A, -1, axis=0) - A
    n = np.stack([e[:, 1], -e[:, 0]], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _pt_seg(p, a, b) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-30), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def poly_sdist(A, B) -> float:
    """兩凸多邊形（頂點逆時針）的有號距離：> 0 分離距離、≤ 0 為 −穿透深度（最小平移距離）。"""
    A, B = np.asarray(A, float), np.asarray(B, float)
    best = -np.inf
    for n in np.vstack([_normals(A), _normals(B)]):
        pa, pb_ = A @ n, B @ n
        best = max(best, float(pb_.min() - pa.max()), float(pa.min() - pb_.max()))
    if best <= 0.0:
        return best
    d = np.inf
    for P, Q in ((A, B), (B, A)):
        for p in P:
            for k in range(len(Q)):
                d = min(d, _pt_seg(p, Q[k], Q[(k + 1) % len(Q)]))
    return float(d)


def box_rect(box) -> np.ndarray:
    """軸對齊 `planning.Box` 的俯視矩形（逆時針）。"""
    cx, cy = box.center[0], box.center[1]
    hx, hy = box.half[0], box.half[1]
    return np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])


def static_clearance(spec, pos, quat, boxes, skip=("bench",)) -> tuple[float, str | None]:
    """物件在 (pos, quat) 與靜態方塊集合的最小俯視有號間隙 [m] 與對應方塊名稱（只計鉛直重疊 > Z_TOL 者；
    無任何鉛直重疊的方塊 → (inf, None)）。"""
    V = vertices(spec, pos, quat)
    zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max())
    A = hull2(V[:, :2])
    best, name = np.inf, None
    for b in boxes:
        if b.name in skip:
            continue
        if abs(getattr(b, "yaw", 0.0)) > 1e-12:
            raise ValueError("static_clearance 只處理軸對齊方塊")
        bz0, bz1 = b.center[2] - b.half[2], b.center[2] + b.half[2]
        if min(zhi, bz1) - max(zlo, bz0) <= Z_TOL:
            continue
        d = poly_sdist(A, box_rect(b))
        if d < best:
            best, name = d, b.name
    return float(best), name


__all__ = ["N_CYL", "Z_TOL", "box_rect", "hull2", "poly_sdist", "static_clearance", "vertices"]
