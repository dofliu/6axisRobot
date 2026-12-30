"""T606 SSM 的方向性機器人位移：以「朝向人員的速度」取代 T306a 不分方向的速度上界。

ISO/TS 15066 §5.5.4.2.3 的 S_r = ∫ v_r dt、S_s = ∫ v_s dt 中，v_r、v_s 是機器人**朝向人員**的速度
（directed speed；Marvel & Norcross 2017, Robot. Comput.-Integr. Manuf. 44:144–155）。
T306a 用任一幾何點的速度上界（不分方向）代替，較保守。本模組提供兩種做法：

* `dirn`（字面做法，**不安全**，只供反例）：取當下最近點速度在「機器人最近點 → 人員」方向的分量 u，
  代入 T306a 的 S_p(v)：u ≤ 0（切向或遠離）時不限速，否則 α = v_lim(S)/u。缺陷有二：
  (1) 停止時間由實際速度決定（T_s = αv̄/a_s），不是由方向分量決定——手臂遠離人員時仍需要時間停下，
      人員在這段時間內走近；
  (2) 只看當下的最近點，看不到停止路徑上其他連桿或轉向後的靠近。
* `dir`（沿路徑驗證）：手臂沿已知路徑運動（`Executor` 只縮放時間、路徑不變），
  所以停止過程中各時刻的位置可以預先算出。

`dir` 的條件
------------
決策時刻的路徑參數 τ、候選倍率 α。最壞情況的時間線：量測在 T_scan + T_lat 之前取得 →
本週期（T_cyc）以 α 前進 → 下一週期起以 T306a 停止律全力減速。減速到剩餘倍率 β（0 ≤ β ≤ α）時

    路徑前進  x(α, β) = α T_cyc + (α² − β²) v̄ / (2 a_s)
    距量測時刻 t(α, β) = T_r + (α − β) v̄ / a_s              （T_r = T_scan + T_lat + T_cyc）

令 D(x) ＝ 手臂位於路徑點 τ + x 時與**量測到的**人員位置的距離。人員速度 ≤ v_h，
距離函數對人員位置是 1-Lipschitz，所以真實分離距離

    S_true ≥ D(x) − v_h t − (Z_d + Z_r)

Safe(α) ⇔ 對所有 β ∈ [0, α]：D(x(α, β)) − v_h t(α, β) ≥ C + Z_d + Z_r。
目標 α* = sup{α : Safe(α') 對所有 α' ∈ [0, α] 成立}（不存在時 α* = 0）。

**性質 1（安全）**：人員速度 ≤ v_h、量測誤差 ≤ Z_d、機器人位置誤差 ≤ Z_r 時，機器人運動中 S_true ≥ C。
證明（對控制週期歸納）：週期 k 開始時 α ≤ α*_k，則本週期 α ≤ α*_k，
Safe 保證「再走一個週期後全力停止」全程 S_true ≥ C。下一週期若 α ≤ α*_{k+1}，同理；
否則手臂以停止律減速，軌跡就是上一個 Safe 保證過的停止軌跡，直到 α ≤ α*_{k+1}
（由當時最新量測重新保證）或靜止。
每段運動由靜止開始（rest-to-rest，α 可直接取 α*），歸納基礎成立。
（週期內 α 的上升量 ≤ a_up T_cyc / v̄，造成的路徑差 ≤ a_up T_cyc²/2 = 0.05 mm，併入 Z_r。）
前提的檢查：T306a `Tracker` 的雜訊是逐軸截斷 3σ = 45 mm，平面誤差最大 45√2 = 63.6 mm > Z_d
（超過 50 mm 的機率 0.19 %）；但追蹤誤差實測 ≤ 4.1 mrad（末端約 4 mm），
兩者合計 ≤ 68 mm < Z_d + Z_r = 70 mm，所以性質 1 的合計餘裕仍成立。

**性質 2（同一狀態下不比 T306a 慢）**：D(x) ≥ S − v̄ x。
代入 β = 0 得 S − v̄(α T_cyc + α² v̄/2a_s) ≥ S_0 + v_h α v̄/a_s，
這是 T306a 條件 S ≥ S_0 + v_h αv̄/a_s + αv̄ T_r + (αv̄)²/2a_s 的弱化（T_cyc ≤ T_r）。所以 α*_dir ≥ α*_ssm。

**性質 3（下限不變）**：β = α → 0 時 t = T_r，仍要求 S ≥ S_0 = v_h T_r + C + Z_d + Z_r——
方向性不能讓手臂在 S < S_0 時啟動，即使是往遠離人員的方向。

D(x) 的下界 `Outline`：各連桿碰撞外形（圓柱取外切正 12 邊稜柱、方塊）與夾爪＋持握件的凸包投影到水平面，
人員膠囊以同半徑的無限長鉛直圓柱代替（包含膠囊）→ 點到投影多邊形的距離 − R_H ≤ 真實距離。
再與 S − v̄ x（T306a 的界）取較大者。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import pybullet as pb
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .gripper import T_TCP, gripper_xml
from .robot import SixAxisRobot
from .ssm import R_H, SSMConfig, group_twists, v_limit
from .urdf import build_urdf

N_GON = 12  # 圓柱外切稜柱邊數（半徑放大 1/cos(π/12) = 1.035）
N_ALPHA = 41  # α 格點數（間距 0.025）


# ====================================================================== 連桿外形
def _origin(el) -> np.ndarray:
    T = np.eye(4)
    o = el.find("origin")
    if o is not None:
        T[:3, 3] = [float(x) for x in o.get("xyz", "0 0 0").split()]
        T[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in o.get("rpy", "0 0 0").split()]).as_matrix()
    return T


def _corners(half) -> np.ndarray:
    return np.array([[sx * half[0], sy * half[1], sz * half[2]]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def _geom_points(g) -> np.ndarray:
    if g.tag == "box":
        return _corners([float(x) / 2 for x in g.get("size").split()])
    r, h = float(g.get("radius")), float(g.get("length")) / 2
    a = 2 * np.pi * np.arange(N_GON) / N_GON
    rr = r / math.cos(math.pi / N_GON)
    ring = np.stack([rr * np.cos(a), rr * np.sin(a)], 1)
    return np.vstack([np.column_stack([ring, np.full(N_GON, z)]) for z in (-h, h)])


def _hull_edges(P: np.ndarray) -> np.ndarray:
    """凸多面體的稜線（略去共面三角化的對角線）→ (E, 2, 3)。投影凸包的邊必為某條稜線的投影。"""
    H = ConvexHull(P)
    nrm: dict = {}
    for tri, eq in zip(H.simplices, H.equations, strict=True):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            nrm.setdefault(tuple(sorted((int(tri[i]), int(tri[j])))), []).append(eq[:3])
    return np.array([[P[i], P[j]] for (i, j), n in sorted(nrm.items()) if n[0] @ n[-1] < 1 - 1e-9])


@lru_cache(maxsize=4)
def arm_edges(part_half: tuple = (0.025, 0.025, 0.025)) -> tuple[np.ndarray, np.ndarray]:
    """(稜線端點 (E, 2, 3)，座標系索引 (E,))：索引 0…5＝L_1…L_6、
    6＝法蘭（夾爪＋TCP 處持握件的凸包，指取兩端行程）。"""
    robot = SixAxisRobot()
    root = ET.fromstring(build_urdf(robot).replace("</robot>", gripper_xml() + "</robot>"))
    links = {e.get("name"): e for e in root.findall("link")}
    E, idx = [], []
    for g in range(6):
        for c in links[f"link{g + 1}"].findall("collision"):
            T = _origin(c)
            ed = _hull_edges(_geom_points(c.find("geometry")[0]) @ T[:3, :3].T + T[:3, 3])
            E.append(ed)
            idx += [g] * len(ed)
    pts = []
    for j in root.findall("joint"):
        ch, par = j.find("child").get("link"), j.find("parent").get("link")
        if ch not in ("gripper_base", "finger_l", "finger_r"):
            continue
        T0 = _origin(j)
        ax = j.find("axis")
        lim = j.find("limit")
        shifts = [np.zeros(3)]
        if j.get("type") == "prismatic":
            a = np.array([float(x) for x in ax.get("xyz").split()])
            shifts = [a * float(lim.get(k)) for k in ("lower", "upper")]
        base = _origin(next(k for k in root.findall("joint") if k.find("child").get("link") == par)) \
            if par != "flange" else np.eye(4)
        for d in shifts:
            for c in links[ch].findall("collision"):
                Tc = _origin(c)
                p = _geom_points(c.find("geometry")[0]) @ Tc[:3, :3].T + Tc[:3, 3]
                p = (p + d) @ T0[:3, :3].T + T0[:3, 3]
                pts.append(p @ base[:3, :3].T + base[:3, 3])
    pts.append(_corners(part_half) @ T_TCP[:3, :3].T + T_TCP[:3, 3])
    ed = _hull_edges(np.vstack(pts))
    E.append(ed)
    idx += [6] * len(ed)
    return np.concatenate(E), np.array(idx)


def frames_batch(robot, q) -> np.ndarray:
    """`robot.link_frames` 的向量化版本：(K, 6) → (K, 7, 4, 4)。"""
    q = np.atleast_2d(np.asarray(q, float))
    K = len(q)
    out = np.empty((K, 7, 4, 4))
    T = np.broadcast_to(np.eye(4), (K, 4, 4))
    for i in range(6):
        F = np.eye(4)
        F[:3, :3], F[:3, 3] = robot.RF[i], robot.pF[i]
        Rz = np.zeros((K, 4, 4))
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c, -s, s, c
        Rz[:, 2, 2] = Rz[:, 3, 3] = 1.0
        T = T @ F @ Rz
        out[:, i] = T
    F = np.eye(4)
    F[:3, :3], F[:3, 3] = robot.RF[6], robot.pF[6]
    out[:, 6] = T @ F
    return out


class Outline:
    """一段路徑（K 個姿態）的手臂水平投影稜線；
    `distance(xy, k0, k1)`＝各姿態與人員（鉛直圓柱、半徑 R_H）距離的下界（已接觸時為負值，不是穿透深度）。"""

    def __init__(self, robot, q, part_half=(0.025, 0.025, 0.025), links=None):
        E, g = arm_edges(tuple(part_half))
        if links is not None:  # 只取部分座標系（分析用：例如不含 L_1）
            m = np.isin(g, list(links))
            E, g = E[m], g[m]
        F = frames_batch(robot, q)
        R, o = F[:, :, :2, :3][:, g], F[:, :, :2, 3][:, g]
        A = np.einsum("keij,ej->kei", R, E[:, 0]) + o
        B = np.einsum("keij,ej->kei", R, E[:, 1]) + o
        self.A, self.d = A, B - A
        self.dd = np.maximum((self.d**2).sum(-1), 1e-18)
        self.g = g
        self.K = len(A)

    def distance(self, xy, k0: int = 0, k1: int | None = None, by_link: bool = False) -> np.ndarray:
        s = slice(k0, k1)
        w = self.A[s] - np.asarray(xy, float)
        d = self.d[s]
        u = np.clip(-(w[..., 0] * d[..., 0] + w[..., 1] * d[..., 1]) / self.dd[s], 0.0, 1.0)
        dx, dy = w[..., 0] + u * d[..., 0], w[..., 1] + u * d[..., 1]
        r = np.sqrt(dx * dx + dy * dy) - R_H
        if by_link:
            return np.stack([r[:, self.g == j].min(1) if np.any(self.g == j) else np.full(len(r), np.inf)
                             for j in range(7)], 1)
        return r.min(1)


# ====================================================================== 條件與目標倍率
class PlanGrid:
    """Safe(α) 的 (α, β) 格點（β ≤ α）。"""

    def __init__(self, cfg: SSMConfig, n: int = N_ALPHA):
        self.cfg = cfg
        self.a = np.linspace(0.0, 1.0, n)
        i, j = np.tril_indices(n)
        self.start = np.concatenate([[0], np.cumsum(np.arange(1, n + 1))])[:-1]
        self.x1 = self.a[i] * cfg.T_cyc  # x = x1 + x2 v̄
        self.x2 = (self.a[i] ** 2 - self.a[j] ** 2) / (2 * cfg.a_s)
        self.t2 = (self.a[i] - self.a[j]) / cfg.a_s  # t = T_r + t2 v̄

    def alpha(self, S: float, vbar: float, x=None, D=None) -> float:
        """目標倍率 α*。(x, D)＝路徑上距離下界的取樣（None＝只用不分方向的界 S − v̄ x）。"""
        c = self.cfg
        if S < c.S0:
            return 0.0
        xs = self.x1 + self.x2 * vbar
        lb = S - vbar * xs
        if D is not None:
            lb = np.maximum(lb, np.interp(xs, x, D))
        ok = lb - c.v_h * (c.T_r + self.t2 * vbar) >= c.C + c.Z_d + c.Z_r - 1e-12
        row = np.logical_and.reduceat(ok, self.start)
        bad = np.flatnonzero(~row)
        if len(bad) == 0:
            return 1.0
        return 0.0 if bad[0] == 0 else float(self.a[bad[0] - 1])


def directed_limit(S: float, cfg: SSMConfig, s: float) -> float:
    """等速直線近似下的速度上限（分析用）：機器人以速度 v 運動並等減速停止，
    朝向人員的分量為 s·v（s = 1 正對、0 切向、−1 正離）。
    s ≥ 0：S ≥ S_0 + v_h v/a_s + s (v T_cyc + v²/2a_s)；s < 0 時最壞時刻在減速途中，以數值求。"""
    if S < cfg.S0:
        return 0.0
    vs = np.linspace(0.0, 6.0, 6001)
    b = np.linspace(0.0, 1.0, 201)[:, None]  # 剩餘速度比 β/α
    x = vs * cfg.T_cyc + vs**2 * (1 - b**2) / (2 * cfg.a_s)
    t = cfg.T_r + vs * (1 - b) / cfg.a_s
    ok = np.all(S - s * x - cfg.v_h * t >= cfg.C + cfg.Z_d + cfg.Z_r - 1e-12, axis=0)
    bad = np.flatnonzero(~ok)
    return float(vs[-1] if len(bad) == 0 else vs[max(bad[0] - 1, 0)])


class DirectedModel:
    """掛在 `SSMLayer` 上的方向性目標倍率（policy `dir`／`dirn`）。只在 `Executor` 運動段內使用。"""

    def __init__(self, layer, part_half=None):
        self.L = layer
        self.grid = PlanGrid(layer.cfg)
        self.part_half = tuple(part_half) if part_half is not None else (0.025, 0.025, 0.025)
        self.out = None
        self.cache: dict = {}
        self.n_eval = 0

    def begin(self, traj, T: float):
        P = self.L.prof
        n = len(P.v)
        self.ts = np.linspace(0.0, T, n)
        q, qd, _ = traj(self.ts)
        self.q, self.qd = np.atleast_2d(np.asarray(q)), np.atleast_2d(np.asarray(qd))
        self.out = Outline(self.L.r, self.q, self.part_half) if self.L.policy == "dir" else None
        self.cache = {}

    def end(self):
        self.out = None
        self.cache = {}

    def _vbar_plan(self) -> float:
        """計畫用的 v̄：減速可能從下一週期才開始，凍結值取自當時的前瞻窗 → 取目前起 3 個取樣的最大值。"""
        P = self.L.prof
        k = P.index(self.L.tau)
        return float(P.vw[k:k + 3].max())

    def target(self, key, near: list) -> float:
        """near ＝ [(人員索引, 量測位置 xy, 分離距離 S, 最近點 (link, p_robot, p_human) 或 None)]；
        key ＝量測時刻（快取用）。"""
        if not near:
            return 1.0
        L, c = self.L, self.L.cfg
        vb = max(L.prof.vbar(L.tau), 1e-6)
        if L.policy == "dirn":
            return min(self._naive(S, cp) for _, _, S, cp in near)
        vp = max(self._vbar_plan(), 1e-6)
        a = 1.0
        for k, xy, S, _ in near:
            if S < c.S0:
                return 0.0
            iso = min(1.0, v_limit(S, c) / vb)
            if iso < 1.0 and iso < a:
                x, D = self._profile(key, k, xy)
                iso = max(iso, self.grid.alpha(S, vp, x, D))
            a = min(a, iso)
        return a

    def _profile(self, key, k, xy):
        """路徑距離下界 D(τ + x)，x ≥ 0（超過路徑終點者停在終點）。每次新量測重算一次。"""
        L, c = self.L, self.L.cfg
        P = L.prof
        i0 = P.index(L.tau)
        m = int(math.ceil((c.T_cyc + self._vbar_plan() / (2 * c.a_s)) / P.dt)) + 3  # ≥ α = 1 的停止路徑長
        ent = self.cache.get(k)
        if ent is None or ent[0] != key or i0 + m > ent[2] or i0 < ent[1]:
            k1 = min(self.out.K, i0 + m + 8)
            D = self.out.distance(xy, i0, k1)
            self.n_eval += 1
            ent = (key, i0, i0 + m + 8, D)
            self.cache[k] = ent
        return self.ts[ent[1]:ent[1] + len(ent[3])] - L.tau, ent[3]

    def _naive(self, S: float, cp) -> float:
        c = self.L.cfg
        if S <= c.S0:
            return 0.0
        link, pr, ph = cp
        i = self.L.prof.index(self.L.tau)
        V, W, F = group_twists(self.L.r, self.q[i], self.qd[i])
        g = min(int(link), 5)
        v = V[g] + np.cross(W[g], np.asarray(pr) - F[g][:3, 3])
        n = np.asarray(ph) - np.asarray(pr)
        u = float(v @ n) / max(float(np.linalg.norm(n)), 1e-9)
        return 1.0 if u <= 1e-6 else min(1.0, v_limit(S, c) / u)


def closest(cid: int, arm: int, human: int, extra=(), search: float = 4.0):
    """同 `ssm.separation`，另回傳最近點 (連桿索引, 機器人側點, 人員側點)；持握件視為 L6 群。"""
    d, cp = search, None
    for c in pb.getClosestPoints(arm, human, search, physicsClientId=cid):
        if c[3] >= 0 and c[8] < d:
            d, cp = c[8], (c[3], c[5], c[6])
    for b in extra:
        for c in pb.getClosestPoints(b, human, search, physicsClientId=cid):
            if c[8] < d:
                d, cp = c[8], (5, c[5], c[6])
    return float(d), cp


# ====================================================================== 運動學證偽試驗（不含物理）
def nearest_point(out: Outline, xy, k: int) -> np.ndarray:
    """第 k 個姿態的投影稜線上離 xy 最近的點。"""
    w, d = out.A[k] - np.asarray(xy, float), out.d[k]
    u = np.clip(-(w * d).sum(-1) / out.dd[k], 0.0, 1.0)
    p = w + u[:, None] * d
    return np.asarray(xy, float) + p[int(np.argmin((p * p).sum(-1)))]


class KinCase:
    """證偽試驗一例：手臂沿一段 rest-to-rest 關節路徑，人員由 h0 出發。沒有物理：手臂精確追蹤 q(τ)，
    分離距離取 `Outline`（真值與控制器同一幾何），所以只檢驗控制律本身的邏輯。

    human：'chase'（每週期以 v_h 走向手臂當下最近點）、'line'（以 v_h 直線走向基座）、'still'。
    noise：'worst'＝量測位置比真值遠 Z_d（使控制器高估距離）、'none'。"""

    def __init__(self, robot, traj, T, rho, cfg: SSMConfig, part_half=(0.025, 0.025, 0.025)):
        from .ssm import SpeedProfile

        self.cfg, self.T = cfg, T
        self.prof = SpeedProfile(traj, T, robot, rho, cfg.W)
        self.ts = np.linspace(0.0, T, len(self.prof.v))
        self.out = Outline(robot, np.atleast_2d(np.asarray(traj(self.ts)[0])), part_half)
        self.grid = PlanGrid(cfg)

    def D(self, xy, tau):
        """精確位置 τ 的距離（相鄰取樣線性內插）。"""
        i = min(int(tau / self.prof.dt), len(self.ts) - 2)
        a, b = self.out.distance(xy, i, i + 2)
        w = tau / self.prof.dt - i
        return float((1 - w) * a + w * b)

    def target(self, policy, S, h, tau):
        c, P = self.cfg, self.prof
        if S < c.S0:
            return 0.0
        vb = max(P.vbar(tau), 1e-6)
        iso = min(1.0, v_limit(S, c) / vb)
        if policy == "ssm":
            return iso
        k = P.index(tau)
        if policy == "dirn":
            k1 = min(k + 1, len(self.ts) - 1)
            a = self.out.distance(h, k, k1 + 1)
            u = (a[0] - a[-1]) / P.dt if k1 > k else 0.0
            return 1.0 if u <= 1e-6 else min(1.0, v_limit(S, c) / u)
        vp = max(float(P.vw[k:k + 3].max()), 1e-6)
        if policy == "tight":  # 不分方向，但不重複計入 T_r 內的機器人位移（消融）
            return max(iso, self.grid.alpha(S, vp))
        m = int(math.ceil((c.T_cyc + vp / (2 * c.a_s)) / P.dt)) + 3
        D = self.out.distance(h, k, k + m)
        return max(iso, self.grid.alpha(S, vp, self.ts[k:k + m] - tau, D))

    def run(self, policy: str, h0, human: str = "chase", v_h: float | None = None, noise: str = "worst",
            scan_phase: float = 0.0, t_max: float = 12.0, keep: bool = False) -> dict:
        c = self.cfg
        v_h = c.v_h if v_h is None else v_h
        h = np.asarray(h0, float).copy()
        tau = 0.0
        t = 0.0
        dt = 1e-3
        n_c, n_s = int(round(c.T_cyc / dt)), int(round(c.T_scan / dt))
        n_l = int(round(c.T_lat / dt))

        def meas(h, tau):
            if noise == "none":
                return h.copy()
            p = nearest_point(self.out, h, self.prof.index(tau))
            d = h - p
            return h + c.Z_d * d / max(np.linalg.norm(d), 1e-9)

        queue = []
        latest = meas(h, 0.0)  # 起始：已有一筆量測（人員此前靜止）
        S = self.D(latest, 0.0)
        alpha = self.target(policy, S, latest, 0.0)
        tgt, brake = alpha, None
        out = {"min_S": np.inf, "t_min": None, "log": []}
        k = 0
        ph = int(round(scan_phase / dt))
        while t < t_max and tau < self.T - 1e-12:
            if (k + ph) % n_s == 0:
                queue.append((k + n_l, meas(h, tau)))
            if k % n_c == 0:
                while queue and queue[0][0] <= k:
                    latest = queue.pop(0)[1]
                S = self.D(latest, tau)
                tgt = self.target(policy, S, latest, tau)
                St = self.D(h, tau)
                v = alpha * self.prof.vnom(tau)
                if v > 0.01 and St < out["min_S"]:
                    out.update(min_S=St, t_min=t, tau_min=tau, v_min=v)
                if keep:
                    out["log"].append((t, tau, St, S, alpha, tgt, v, *h))
                if human == "chase":
                    d = nearest_point(self.out, h, self.prof.index(tau)) - h
                    r = np.linalg.norm(d)
                    step = d / max(r, 1e-9) * min(v_h * c.T_cyc, max(r, 0.0))
                elif human == "line":
                    r = np.linalg.norm(h)
                    step = -h / max(r, 1e-9) * min(v_h * c.T_cyc, r)
                else:
                    step = np.zeros(2)
            h = h + step / n_c
            vb = max(self.prof.vbar(tau), 1e-3)
            d = tgt - alpha
            if d < 0:
                brake = vb if brake is None else brake
                d = max(d, -c.a_s / min(vb, brake) * dt)
            else:
                brake = None
                d = min(d, c.a_up / vb * dt)
            alpha = min(1.0, max(0.0, alpha + d))
            tau = min(tau + alpha * dt, self.T)
            k += 1
            t = k * dt
            if alpha <= 0.0 and tgt <= 0.0 and human != "still" and self.D(h, tau) < 0.05:
                break
        out.update(t_end=t, tau_end=tau, done=tau >= self.T - 1e-9)
        return out

    def replay(self, policy: str, paths, t0: float, rng=None, alpha0: float = 1.0) -> dict:
        """重播：同一段路徑由絕對時刻 t0 開始，人員依固定路徑 `paths`（pos(t) 可呼叫物件）移動，
        感測同 `Tracker`（每 T_scan 取樣、延遲 T_lat、逐軸截斷高斯雜訊）→ 完成時間與 ∫(1 − α)dt。"""
        c, dt = self.cfg, 1e-3
        n_c, n_s, n_l = (int(round(x / dt)) for x in (c.T_cyc, c.T_scan, c.T_lat))
        rng = rng or np.random.default_rng(0)

        def meas(t):
            e = np.clip(rng.normal(0.0, c.sigma_d, (len(paths), 2)), -3 * c.sigma_d, 3 * c.sigma_d)
            return [np.asarray(p(t), float) + x for p, x in zip(paths, e, strict=True)]

        def decide(H, tau):
            return min((self.target(policy, self.D(h, tau), h, tau) for h in H), default=1.0)

        latest, queue = meas(t0 - c.T_lat), []
        tgt = decide(latest, 0.0)
        alpha, brake, tau, k, lost, lost0 = min(alpha0, tgt), None, 0.0, 0, 0.0, 0.0
        S = 9.0
        while tau < self.T - 1e-12 and k < 200000:
            if k % n_s == 0:
                queue.append((k + n_l, meas(t0 + k * dt)))
            if k % n_c == 0:
                while queue and queue[0][0] <= k:
                    latest = queue.pop(0)[1]
                S = min((self.D(h, tau) for h in latest), default=9.0)
                tgt = decide(latest, tau)
            vb = max(self.prof.vbar(tau), 1e-3)
            d = tgt - alpha
            if d < 0:
                brake = vb if brake is None else brake
                d = max(d, -c.a_s / min(vb, brake) * dt)
            else:
                brake = None
                d = min(d, c.a_up / vb * dt)
            alpha = min(1.0, max(0.0, alpha + d))
            tau = min(tau + alpha * dt, self.T)
            lost += (1.0 - alpha) * dt
            lost0 += (1.0 - alpha) * dt * (S < c.S0)
            k += 1
        return {"T": k * dt, "lost": lost, "lost_S0": lost0, "alpha": alpha}
