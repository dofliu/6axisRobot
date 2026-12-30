"""T306 人機協作安全——a：速度與分離監控（SSM）安全層與受控試驗台。

依據與模型
----------
* **保護分離距離**（ISO/TS 15066:2016 §5.5.4.2.3 式 (1)）：
  S_p(t0) = S_h + S_r + S_s + C + Z_d + Z_r，
  S_h = ∫_{t0}^{t0+T_r+T_s} v_h dt（人員在反應＋停止時間內朝機器人的位移）、
  S_r = ∫_{t0}^{t0+T_r} v_r dt（機器人在反應時間內的位移）、S_s = 機器人停止距離、
  C = 侵入距離（ISO 13855）、Z_d / Z_r = 人員偵測 / 機器人位置不確定度。
  定速人員、機器人等減速 a_s 的近似（ISO/TS 15066 §5.5.4.2.3 注；Marvel & Norcross 2017,
  Robot. Comput.-Integr. Manuf. 44:144–155 式 (2)–(7)）：
      T_s = v_r / a_s，S_s = v_r² / (2 a_s)，
      S_p(v_r) = v_h (T_r + v_r/a_s) + v_r T_r + v_r²/(2 a_s) + C + Z_d + Z_r。
* **速度上限**：S_p(v_r) ≤ S 為 v_r 的二次不等式，取正根
      v_lim(S) = a_s [ −(T_r + v_h/a_s) + √((T_r + v_h/a_s)² + 2 (S − S_0)/a_s) ]，
      S_0 = v_h T_r + C + Z_d + Z_r；
  S < S_0 時 v_lim = 0（即使機器人靜止也不得啟動）。
* 參數：v_h = 1.6 m/s（ISO 13855 §6 K = 1600 mm/s，無人員速度量測時的步行速度）；
  C = 8 (d − 14) mm（ISO 13855 式 (4)，偵測能力 d ≤ 40 mm；取 3D 感測 d = 40 mm → 208 mm）：
  本模型的人員只有軀幹膠囊，
  手/臂伸入由 C 涵蓋；Z_d = 50 mm（感測雜訊 σ = 15 mm、截斷 3σ = 45 mm）；
  Z_r = 20 mm（追蹤誤差 ≤ 1 mm＋角點包絡外的速度上界取樣誤差）；
  T_r = T_scan + T_lat + T_cyc = 40 + 50 + 10 ms（掃描週期＋輸出延遲＋控制週期，資訊最大年齡）。
  以上為假設值（標準未給定值者）。
* **速度覆寫（減速/停止機制）**：`commands.Executor` 以路徑參數 τ̇ = α ∈ [0, 1] 播放軌跡
  （q(τ)、q̇ = q'α、q̈ = q''α² + q'α̇；路徑不變——T110 規劃的無碰撞路徑在減速/停止/再啟動時仍成立）。
  停止律：機器人速度上界 v = α·v̄_W 以 a_s 等減速，α̇ = −a_s / v̄_W（v̄_W 為前瞻窗內的標稱速度上界最大值）→
  T_s ≤ v/a_s、停止距離 ≤ v²/(2 a_s)（窗長 W ≥ T_r + v_max/a_s 時，停止期間路徑前進 ≤ W，v̄_W 不增）。
  加速：α̇ ≤ a_up / v̄_W。
* **機器人速度 v_r**：任一幾何點速度上界。剛體點 p 的速度 v_p = v_o + ω × (p − o) → |v_p| ≤ |v_o| + |ω| ρ；
  連桿群 g（L1…L5 各自；L6＋法蘭＋夾爪＋持握件為一群）取原點 o_g、
  ρ_g ＝ 碰撞形狀 AABB 角點（在參考姿態量得後剛性附著於 L_g）
  離 o_g 的最大距離；ω_g = Σ_{j≤g} z_j q̇_j、v_{o_g} = Σ_{j≤g} q̇_j z_j × (o_g − o_j)
  （L_j 的 z 軸＝關節 j 軸）。
  比 ISO 的「朝向人員的速度分量」保守（不分方向）。
* **分離距離 S**：人員膠囊與機器人可動連桿（不含固定底座）＋持握件的最近距離（PyBullet getClosestPoints）。
  控制器用感測位置上的「影子膠囊」；真值用真實人員位置（評估用，只讀）。
* 策略：`none`（不監控）、`stop`（固定保護區：S < R_stop = S_p(v_max) → 保護停止）、
  `zone`（警告區 S < R_warn = S_p(v_max) → 降速 v ≤ v_red = 250 mm/s（ISO 10218-1 §5.6 降速值）；
  保護區 S < R_prot = S_p(v_red) → 停止）、
  `ssm`（連續：α = min(1, v_lim(S)/v̄_W)）、`trigger`（停止性能試驗：t ≥ t_trig 起目標 0）；
  T606 另有 `dir`（沿路徑驗證的方向性位移）與 `dirn`（最近點速度分量，不安全、只供反例），
  見 `sixaxis/ssmdir.py`。

人員膠囊（半徑 R_H = 0.25 m、身高 1.80 m）只是運動學體：碰撞群組/遮罩為 0，不與任何物體產生接觸力
（`none` 策略下手臂會「穿過」人員，以分離距離 ≤ 0 記為接觸）。人員路徑為折線＋定速＋停留。

T306b（班次整合：人員實際走入工作站、介入不全線停止）見 `sixaxis/ssmshift.py`。
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as pb

from .commands import Executor
from .graspsim import GraspScene, tool_pose
from .gripper import CUBE, T_TCP
from .scene import BENCH_TOP, PICK_XY

R_H, H_H = 0.25, 1.80  # 人員膠囊半徑、身高 [m]
HUMAN_RGBA = (0.95, 0.45, 0.10, 1.0)  # 安全背心橘
HEAD_RGBA = (0.93, 0.78, 0.65, 1.0)
GROUPS = ((0,), (1,), (2,), (3,), (4,), (5, 6, 7, 8, 9))  # PyBullet 連桿索引 → 連桿群（L6＋法蘭＋夾爪）
V_MOVING = 0.01  # 機器人速度上界 > 此值視為運動中 [m/s]
POLICIES = ("none", "stop", "zone", "ssm")
DIR_POLICIES = ("dir", "dirn")  # T606：方向性位移（`sixaxis/ssmdir.py`）


# ====================================================================== 參數與公式
@dataclass
class SSMConfig:
    v_h: float = 1.6  # 人員速度 [m/s]（ISO 13855 K）
    T_scan: float = 0.04  # 感測掃描週期 [s]
    T_lat: float = 0.05  # 感測輸出延遲 [s]
    T_cyc: float = 0.01  # 安全控制週期 [s]
    a_s: float = 2.0  # 停止減速度（速度上界）[m/s²]
    a_up: float = 1.0  # 再加速度 [m/s²]
    C: float = 0.208  # 侵入距離 [m]（ISO 13855：8 (d − 14) mm，d = 40 mm）
    Z_d: float = 0.05  # 人員位置不確定度 [m]
    Z_r: float = 0.02  # 機器人位置不確定度 [m]
    sigma_d: float = 0.015  # 感測雜訊標準差 [m]（截斷於 3σ）
    v_red: float = 0.25  # 降速 [m/s]（ISO 10218-1 §5.6）
    v_max: float = 1.5  # 固定保護區設計用的機器人最大速度上界 [m/s]（試驗台以標稱循環校正）
    W_extra: float = 0.05  # 前瞻窗額外餘裕 [s]

    @property
    def T_r(self) -> float:
        return self.T_scan + self.T_lat + self.T_cyc

    @property
    def S0(self) -> float:
        """靜止機器人仍須保持的距離 v_h T_r + C + Z_d + Z_r。"""
        return self.v_h * self.T_r + self.C + self.Z_d + self.Z_r

    @property
    def W(self) -> float:
        """前瞻窗長（路徑時間）≥ 反應時間＋最長停止時間。"""
        return self.T_r + self.v_max / self.a_s + self.W_extra


def protective_distance(v_r: float, cfg: SSMConfig) -> float:
    """ISO/TS 15066 保護分離距離（定速人員、等減速停止）。"""
    v = max(float(v_r), 0.0)
    return cfg.v_h * (cfg.T_r + v / cfg.a_s) + v * cfg.T_r + v * v / (2 * cfg.a_s) + cfg.C + cfg.Z_d + cfg.Z_r


def v_limit(S: float, cfg: SSMConfig) -> float:
    """分離距離 S 下允許的機器人速度上界（S_p(v) ≤ S 的最大 v）。"""
    if S <= cfg.S0:
        return 0.0
    b = cfg.T_r + cfg.v_h / cfg.a_s
    return cfg.a_s * (-b + math.sqrt(b * b + 2.0 * (S - cfg.S0) / cfg.a_s))


def stop_model(v: float, cfg: SSMConfig) -> dict:
    """停止時間/距離上界（自減速開始起算）與含反應時間者。"""
    v = max(float(v), 0.0)
    return {"T_s": v / cfg.a_s, "S_s": v * v / (2 * cfg.a_s), "T_tot": cfg.T_r + v / cfg.a_s,
            "S_tot": v * cfg.T_r + v * v / (2 * cfg.a_s)}


def static_fields(cfg: SSMConfig) -> dict:
    """固定保護區（ISO 13855 式 S = K T + C 的 SSM 版：以最大速度上界設計）。"""
    return {"R_stop": protective_distance(cfg.v_max, cfg), "R_warn": protective_distance(cfg.v_max, cfg),
            "R_prot": protective_distance(cfg.v_red, cfg)}


# ====================================================================== 機器人幾何與速度上界
def link_geometry(sim, robot, q=None, part_half=tuple(np.asarray(CUBE.size) / 2)) -> list[np.ndarray]:
    """各連桿群剛性附著的包絡角點（L_g 座標）：PyBullet 碰撞形狀 AABB（參考姿態、世界座標軸對齊）的 8 個角點
    轉到 L_g；L6 群另加 TCP 處持握件（預設 50 mm 方塊）的角點。AABB 包含該連桿幾何 → 角點凸包亦然，
    剛性附著後在任何姿態仍包含（手指沿行程向內移動仍在張開時的 AABB 內）。"""
    cid = sim.cid
    q = sim.get_state()[0] if q is None else np.asarray(q, float)
    F = robot.link_frames(q)
    out = []
    for g, links in enumerate(GROUPS):
        R, o = F[g][:3, :3], F[g][:3, 3]
        pts = []
        for lk in links:
            lo, hi = (np.array(v) for v in pb.getAABB(sim.id, lk, physicsClientId=cid))
            for c in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).T.reshape(-1, 3):
                pts.append(R.T @ (np.where(c, hi, lo) - o))
        if g == 5:
            Tf = F[6] @ T_TCP
            for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
                p = Tf[:3, 3] + Tf[:3, :3] @ (s * np.asarray(part_half))
                pts.append(R.T @ (p - o))
        out.append(np.array(pts))
    return out


def _cross(a, b):
    """逐列外積（小陣列時比 np.cross 快一個數量級）。"""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def group_twists(robot, q, qd) -> tuple[np.ndarray, np.ndarray, list]:
    """各連桿群原點速度 v_{o_g}、角速度 ω_g 與座標系（解析：旋轉關節串聯）。
    ω_g = Σ_{j≤g} q̇_j z_j；v_{o_g} = Σ_{j≤g} q̇_j z_j × (o_g − o_j) = ω_g × o_g − Σ_{j≤g} q̇_j (z_j × o_j)。"""
    F = robot.link_frames(q)
    Z = np.array([F[j][:3, 2] for j in range(6)])
    O = np.array([F[j][:3, 3] for j in range(6)])
    qd = np.asarray(qd, float)[:, None]
    W = np.cumsum(Z * qd, axis=0)
    V = _cross(W, O) - np.cumsum(qd * _cross(Z, O), axis=0)
    return V, W, F


def speed_bound(robot, q, qd, rho) -> float:
    """任一幾何點速度上界 max_g (|v_o_g| + |ω_g| ρ_g)。"""
    V, W, _ = group_twists(robot, q, qd)
    return float(np.max(np.sqrt((V * V).sum(1)) + np.sqrt((W * W).sum(1)) * np.asarray(rho)))


def corner_speed(robot, q, qd, geom) -> float:
    """包絡角點的實際最大速度（v_o + ω × R c；驗證上界用）。"""
    V, W, F = group_twists(robot, q, qd)
    best = 0.0
    for g in range(6):
        r = geom[g] @ F[g][:3, :3].T
        v = V[g] + _cross(np.broadcast_to(W[g], r.shape), r)
        best = max(best, float(np.max(np.linalg.norm(v, axis=1))))
    return best


class SpeedProfile:
    """一段軌跡的標稱速度上界 v_nom(τ)（α = 1）與前瞻窗最大值 v̄_W(τ) = max_{[τ − δ, τ + W]} v_nom。"""

    def __init__(self, traj, T: float, robot, rho, W: float, dt: float = 0.01):
        n = max(2, int(math.ceil(T / dt)) + 1)
        ts = np.linspace(0.0, T, n)
        q, qd, _ = traj(ts)
        q, qd = np.atleast_2d(np.asarray(q)), np.atleast_2d(np.asarray(qd))
        self.dt = ts[1] - ts[0]
        self.v = np.array([speed_bound(robot, q[k], qd[k], rho) for k in range(n)])
        m = int(math.ceil(W / self.dt)) + 1
        self.vw = np.array([self.v[max(0, k - 1): k + m + 1].max() for k in range(n)])
        self.T = T

    def index(self, tau: float) -> int:
        return min(int(tau / self.dt), len(self.v) - 1)

    def vnom(self, tau: float) -> float:
        return float(self.v[self.index(tau)])

    def vbar(self, tau: float) -> float:
        return float(self.vw[self.index(tau)])


# ====================================================================== 人員
@dataclass
class HumanPath:
    """折線路徑：legs ＝ ("walk", (x, y), v) 或 ("dwell", T)；t0 前站在起點。"""

    start: tuple
    legs: list
    t0: float = 0.0
    name: str = "H"
    segs: list = field(default_factory=list, init=False)

    def __post_init__(self):
        t, p = float(self.t0), np.asarray(self.start, float)
        for leg in self.legs:
            if leg[0] == "walk":
                p1 = np.asarray(leg[1], float)
                T = float(np.linalg.norm(p1 - p)) / float(leg[2])
            else:
                p1, T = p, float(leg[1])
            self.segs.append((t, t + T, p, p1))
            t, p = t + T, p1

    @property
    def t_end(self) -> float:
        return self.segs[-1][1] if self.segs else self.t0

    def pos(self, t: float) -> np.ndarray:
        if not self.segs or t <= self.segs[0][0]:
            return np.asarray(self.start, float)
        for ta, tb, pa, pb_ in self.segs:
            if t <= tb:
                u = 0.0 if tb <= ta else (t - ta) / (tb - ta)
                return pa + u * (pb_ - pa)
        return self.segs[-1][3]

    def vel(self, t: float) -> np.ndarray:
        for ta, tb, pa, pb_ in self.segs:
            if ta < t <= tb and tb > ta:
                return (pb_ - pa) / (tb - ta)
        return np.zeros(2)


def _capsule(cid, xy, visible: bool, rgba=HUMAN_RGBA):
    col = pb.createCollisionShape(pb.GEOM_CAPSULE, radius=R_H, height=H_H - 2 * R_H, physicsClientId=cid)
    vis = -1
    if visible:  # 視覺用圓柱（TinyRenderer 的膠囊網格會出現斑點）；碰撞/距離仍是膠囊
        vis = pb.createVisualShape(pb.GEOM_CYLINDER, radius=R_H, length=H_H - R_H, rgbaColor=rgba,
                                   physicsClientId=cid)
    b = pb.createMultiBody(0, col, vis, [float(xy[0]), float(xy[1]), H_H / 2], physicsClientId=cid)
    pb.setCollisionFilterGroupMask(b, -1, 0, 0, physicsClientId=cid)  # 純運動學：不產生接觸力
    return b


class HumanBody:
    def __init__(self, cid: int, path: HumanPath, visible: bool = True):
        self.cid, self.path = cid, path
        self.body = _capsule(cid, path.start, visible)
        self.head = None
        if visible:
            vs = pb.createVisualShape(pb.GEOM_SPHERE, radius=0.11, rgbaColor=HEAD_RGBA, physicsClientId=cid)
            self.head = pb.createMultiBody(0, -1, vs, [*map(float, path.start), H_H + 0.08],
                                           physicsClientId=cid)

    def set(self, t: float):
        p = self.path.pos(t)
        pb.resetBasePositionAndOrientation(self.body, [float(p[0]), float(p[1]), H_H / 2], [0, 0, 0, 1],
                                           physicsClientId=self.cid)
        if self.head is not None:
            pb.resetBasePositionAndOrientation(self.head, [float(p[0]), float(p[1]), H_H + 0.08],
                                               [0, 0, 0, 1],
                                               physicsClientId=self.cid)


class Tracker:
    """人員位置感測（例：3D 感測/雷射掃描器的人員追蹤輸出）：每 T_scan 取樣一次真值位置＋截斷高斯雜訊，
    T_lat 後才可用。亂數 default_rng([seed, 306])。"""

    def __init__(self, cfg: SSMConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng([seed, 306])
        self.queue: list = []
        self.latest: list | None = None
        self.n_scan = 0

    def scan(self, t: float, xys: list):
        c = self.cfg
        meas = []
        for xy in xys:
            e = np.clip(self.rng.normal(0.0, c.sigma_d, 2), -3 * c.sigma_d, 3 * c.sigma_d)
            meas.append(np.asarray(xy, float) + e)
        self.queue.append((t + c.T_lat, t, meas))
        self.n_scan += 1

    def read(self, t: float):
        while self.queue and self.queue[0][0] <= t + 1e-9:
            self.latest = self.queue.pop(0)
        return self.latest


# ====================================================================== 安全層
def separation(cid: int, arm: int, human: int, extra=(), search: float = 4.0) -> float:
    """人員膠囊與機器人可動連桿（索引 ≥ 0，不含固定底座）＋額外物體（持握件）的最近距離 [m]。"""
    d = search
    for c in pb.getClosestPoints(arm, human, search, physicsClientId=cid):
        if c[3] >= 0:
            d = min(d, c[8])
    for b in extra:
        for c in pb.getClosestPoints(b, human, search, physicsClientId=cid):
            d = min(d, c[8])
    return float(d)


class SSMLayer:
    """安裝在 GraspScene（含 Workcell）與 Executor 上的速度與分離監控層。

    每個物理子步（`wc.pre_step` 包裝）：移動人員 → 每 T_scan 感測 → 每 T_cyc 以最新可用量測放置影子膠囊、
    算 S_est 與目標 α* → α 依停止律/加速律趨近 α*；Executor 以 α 縮放路徑參數。
    真值（評估、只讀）：人員真實位置的分離距離 S、機器人實際速度上界，逐控制週期記錄；
    S < 0.4 m 時逐子步更新最小值。"""

    def __init__(self, scene: GraspScene, ex: Executor, humans=(), policy: str = "ssm",
                 cfg: SSMConfig | None = None, seed: int = 0, held=None, visible: bool = True,
                 t_trig: float | None = None, trig_target: float = 0.0, t_release: float | None = None,
                 part_half=None):
        if policy not in (*POLICIES, *DIR_POLICIES, "trigger"):
            raise ValueError(policy)
        self.s, self.ex = scene, ex
        self.cfg = cfg or SSMConfig()
        self.policy = policy
        self.t_trig, self.trig_target, self.t_release = t_trig, trig_target, t_release
        self.fields = static_fields(self.cfg)
        self.r = scene.r
        # 持握件包絡（預設 50 mm 方塊；T306b 班次以各類別最大外形 `part_half` 取代）
        self.geom = link_geometry(scene.sim, scene.r) if part_half is None else \
            link_geometry(scene.sim, scene.r, part_half=tuple(part_half))
        self.rho = [float(np.max(np.linalg.norm(g, axis=1))) for g in self.geom]
        self.dm = None  # T606 方向性模型（policy dir/dirn）
        if policy in DIR_POLICIES:
            from .ssmdir import DirectedModel

            self.dm = DirectedModel(self, part_half)
        cid = scene.cid
        self.humans = [HumanBody(cid, p, visible) for p in humans]
        self.ghosts = [_capsule(cid, p.start, False) for p in humans]
        self.trk = Tracker(self.cfg, seed)
        self.held = held or (lambda: None)
        self.alpha, self.alpha_dot, self.target = 1.0, 0.0, 1.0
        self.tau, self.prof = 0.0, None
        self._vb_brake = None
        self.S_est = 4.0
        self._next_scan = 0.0
        self._next_ctrl = 0.0
        self._k = 0
        keys = ("t", "S", "S_est", "alpha", "target", "v", "vbar", "Sp", "hx", "hy", "moving")
        self.log = {k: [] for k in keys}
        self.min_S, self.min_S_moving, self.t_min_moving = np.inf, np.inf, None
        self.n_contact_moving = 0
        self.t_motion = self.t_alpha0 = self.t_reduced = 0.0
        self.n_stops = 0
        self.events: list[dict] = []  # 停止事件（目標由 > 0 變 0）
        self._ev = None
        self._prev_target = 1.0
        self.v_seen = 0.0
        if ex is not None:
            ex.override = self
        self._wc_pre = scene.wc.pre_step
        scene.wc.pre_step = self._pre
        self._last_S = 4.0
        for h in self.humans:
            h.set(scene.t)

    def detach(self):
        self.s.wc.pre_step = self._wc_pre
        if self.ex is not None:
            self.ex.override = None

    # --- Executor 介面
    def begin_motion(self, traj, T):
        self.prof = SpeedProfile(traj, T, self.r, self.rho, self.cfg.W)
        self.v_seen = max(self.v_seen, float(self.prof.v.max()))
        self.tau = 0.0
        if self.dm is not None:
            self.dm.begin(traj, T)
        self._control(self.s.t)
        self.alpha = min(self.alpha, self.target)  # τ = 0 為靜止點（rest-to-rest），α 可瞬間降低

    def end_motion(self):
        self.prof = None
        if self.dm is not None:
            self.dm.end()

    # --- 決策
    def _vbar(self) -> float:
        return self.prof.vbar(self.tau) if self.prof is not None else 0.0

    def _target(self, t: float, S: float, vbar: float) -> float:
        c, f = self.cfg, self.fields
        vb = max(vbar, 1e-6)
        if self.policy == "none":
            return 1.0
        if self.policy == "trigger":
            on = (self.t_trig is not None and t >= self.t_trig
                  and (self.t_release is None or t < self.t_release))
            return self.trig_target if on else 1.0
        if self.policy == "stop":
            return 0.0 if S < f["R_stop"] else 1.0
        if self.policy == "zone":
            if S < f["R_prot"]:
                return 0.0
            return min(1.0, c.v_red / vb) if S < f["R_warn"] else 1.0
        return min(1.0, v_limit(S, c) / vb)

    def _control(self, t: float):
        m = self.trk.read(t)
        if m is not None and self.ghosts:
            for g, xy in zip(self.ghosts, m[2], strict=True):
                pb.resetBasePositionAndOrientation(g, [float(xy[0]), float(xy[1]), H_H / 2], [0, 0, 0, 1],
                                                   physicsClientId=self.s.cid)
            extra = [b for b in (self.held(),) if b is not None]
            if self.dm is not None and self.prof is not None:
                self._directed(m, [(k, xy, self.ghosts[k]) for k, xy in enumerate(m[2])], self.s.cid,
                               self.s.sim.id, extra)
                return
            self.S_est = min(separation(self.s.cid, self.s.sim.id, g, extra) for g in self.ghosts)
        elif not self.ghosts:
            self.S_est = 4.0
        self.target = self._target(t, self.S_est, self._vbar())

    def _directed(self, m, near, cid, arm, extra):
        """T606：逐人員的分離距離與方向性目標倍率（影子膠囊已就位；取各人員的最小值）。"""
        from .ssmdir import closest

        rows = [(k, xy, *closest(cid, arm, g, extra)) for k, xy, g in near]
        self.S_est = min((r[2] for r in rows), default=4.0)
        self.target = self.dm.target(m[1], rows)

    # --- 每子步
    def _move_humans(self, t: float):
        """人員依路徑移動（T306b `CrewLayer` 覆寫：動態派遣/停放）。"""
        for h in self.humans:
            h.set(t)

    def _pre(self):
        self._wc_pre()
        s, c = self.s, self.cfg
        dt = s.dt
        t = s.t + dt  # 本子步結束時刻
        self._move_humans(t)
        if self.humans and t >= self._next_scan - 1e-9:
            self.trk.scan(t, [h.path.pos(t) for h in self.humans])
            self._next_scan += c.T_scan
        ctrl = t >= self._next_ctrl - 1e-9
        if ctrl:
            self._next_ctrl += c.T_cyc
            self._control(t)
        # α 動態：停止律 α̇ = −a_s / v̄_b、加速律 α̇ ≤ a_up / v̄_W。
        # 減速中 v̄_b = min(v̄_W(τ), v̄_W(τ_0))（τ_0＝開始減速時）：
        # 前瞻窗隨 τ 前移可能納入停止路徑之外的較高速度，
        # 凍結在開始時的值才保證 T_s ≤ α_0 v̄_W(τ_0)/a_s、停止距離 ≤ (α_0 v̄_W(τ_0))²/(2 a_s)
        # （停止期間路徑前進 ≤ α_0² v̄/(2 a_s) ≤ v_max/(2 a_s) < W，路徑上 v_nom ≤ v̄_W(τ_0)）
        vb = max(self._vbar(), 1e-3)
        d = self.target - self.alpha
        if d < 0:
            if self._vb_brake is None:
                self._vb_brake = vb
            vb = min(vb, self._vb_brake)
            d = max(d, -c.a_s / vb * dt)
        else:
            self._vb_brake = None
            d = min(d, c.a_up / vb * dt)
        self.alpha = min(1.0, max(0.0, self.alpha + d))
        self.alpha_dot = d / dt
        # 統計
        if self.prof is not None:
            self.t_motion += dt
            if self.alpha <= 1e-9:
                self.t_alpha0 += dt
            elif self.alpha < 0.999:
                self.t_reduced += dt
        if self.target <= 0.0 < self._prev_target:
            self.n_stops += 1
        self._prev_target = self.target
        self._truth(t, ctrl)

    def _truth(self, t: float, ctrl: bool):
        """真值（只讀）：分離距離、實際速度上界、停止事件。控制週期取樣；S < 0.4 m 或停止事件進行中逐子步。"""
        if not (ctrl or self._last_S < 0.4 or self._ev is not None):
            return
        s = self.s
        S = 4.0
        if self.humans:
            extra = [b for b in (self.held(),) if b is not None]
            S = min(separation(s.cid, s.sim.id, h.body, extra) for h in self.humans)
        self._last_S = S
        q, qd = s.sim.get_state()
        v = speed_bound(self.r, q, qd, self.rho)
        moving = v > V_MOVING
        self.min_S = min(self.min_S, S)
        if moving and S < self.min_S_moving:
            self.min_S_moving, self.t_min_moving = S, t
        if moving and S <= 0.0:
            self.n_contact_moving += 1
        # 停止事件：目標降為 0 且機器人運動中 → 記錄觸發時刻、速度與 S；速度上界 < V_MOVING 時記錄靜止時刻與 S
        if self._ev is None and self.target <= 0.0 and moving and self.policy != "none":
            vw = self.alpha * self._vbar()
            self._ev = {"t_trig": t, "v0": v, "vW0": vw, "S0": S, "S_est0": self.S_est, "q0": q.copy(),
                        "pred_T": stop_model(vw, self.cfg)["T_s"], "pred_S": stop_model(vw, self.cfg)["S_s"]}
        if self._ev is not None:
            if self.target > 0.0:
                self._ev["resumed"] = True
                self.events.append(self._finish_ev(t, S, q))
                self._ev = None
            elif not moving:
                self.events.append(self._finish_ev(t, S, q))
                self._ev = None
        if ctrl:
            self._log(t, S, v, moving)

    def _finish_ev(self, t, S, q) -> dict:
        ev = self._ev
        disp = 0.0
        F0, F1 = self.r.link_frames(ev["q0"]), self.r.link_frames(q)
        for g in range(6):
            p0 = F0[g][:3, 3] + self.geom[g] @ F0[g][:3, :3].T
            p1 = F1[g][:3, 3] + self.geom[g] @ F1[g][:3, :3].T
            disp = max(disp, float(np.max(np.linalg.norm(p1 - p0, axis=1))))
        out = {k: v for k, v in ev.items() if k != "q0"}
        out.update(t_still=t, T_stop=t - ev["t_trig"], S_still=S, disp=disp)
        return out

    def _log(self, t, S, v, moving=False):
        L = self.log
        hp = self.humans[0].path.pos(t) if self.humans else (np.nan, np.nan)
        vb = self._vbar()
        for k, x in (("t", t), ("S", S), ("S_est", self.S_est), ("alpha", self.alpha),
                     ("target", self.target),
                     ("v", v), ("vbar", vb), ("Sp", protective_distance(self.alpha * vb, self.cfg)),
                     ("hx", float(hp[0])), ("hy", float(hp[1])), ("moving", bool(moving))):
            L[k].append(x)

    def metrics(self) -> dict:
        return {"policy": self.policy, "min_S": float(self.min_S), "min_S_moving": float(self.min_S_moving),
                "t_min_moving": self.t_min_moving, "n_contact_moving": int(self.n_contact_moving),
                "t_motion": self.t_motion, "t_alpha0": self.t_alpha0, "t_reduced": self.t_reduced,
                "n_stops": self.n_stops, "events": self.events, "v_seen": self.v_seen,
                "fields": self.fields, "rho": self.rho}


# ====================================================================== 受控試驗台：取放循環
SIDE_C = (-0.25, 0.40)  # 側台（第二個放置點）中心
SIDE_HALF = (0.10, 0.10)
A_XY = PICK_XY  # 工作台取放點
Z_UP = 0.27  # 搬運高度（TCP）
V_LIN = 0.5  # 直線段峰值速度 [m/s]（同 tending.V_LIN）
Z_PLACE = BENCH_TOP + CUBE.size[2] / 2 + 0.001


class SSMBench:
    """T006 工作站＋側台：手臂把 50 mm 方塊在工作台 A 與側台 B 之間來回搬運（T007 指令程式），
    同時人員沿指定路徑走入工作區；安全層策略 policy。"""

    def __init__(self, policy: str = "ssm", humans=(), cfg: SSMConfig | None = None, seed: int = 0,
                 render: bool = False, frame_cb=None, cb_every: int = 25, t_trig=None,
                 trig_target: float = 0.0,
                 t_release=None):
        self._td = tempfile.TemporaryDirectory()
        self.s = GraspScene(CUBE, workcell=True, render=render, urdf_path=Path(self._td.name) / "arm.urdf")
        s = self.s
        s.wc._box("side", (SIDE_C[0], SIDE_C[1], BENCH_TOP / 2), (*SIDE_HALF, BENCH_TOP / 2),
                  (0.55, 0.57, 0.62, 1), friction=1.0)
        self.ex = Executor(s, frame_cb=frame_cb, cb_every=cb_every)
        self.layer = SSMLayer(s, self.ex, humans, policy, cfg, seed,
                              held=lambda: s.g.obj if self.ex.holding else None, visible=True,
                              t_trig=t_trig, trig_target=trig_target, t_release=t_release)
        self.at = "A"
        q0 = s.sim.get_state()[0]
        self.q_up = {k: s.r.ik(tool_pose([xy[0], xy[1], Z_UP]), q0)[0]
                     for k, xy in (("A", A_XY), ("B", SIDE_C))}
        self.t_done: list[float] = []
        self.errors: list = []

    def close(self):
        self.s.close()
        self._td.cleanup()

    def program(self, src, dst) -> list[dict]:
        """一次搬運的 T007 指令：直線段 T = 1.875 L / V_LIN
        （五次多項式峰速 V_LIN = 0.5 m/s，同 T112 `TendCell.lin`），
        搬運段 move_j 到固定的上方關節解（同一 IK 分支，來回路徑相同）。"""
        up = lambda xy: [float(xy[0]), float(xy[1]), Z_UP]  # noqa: E731
        dn = lambda xy: [float(xy[0]), float(xy[1]), Z_PLACE]  # noqa: E731
        T = max(1.875 * (Z_UP - Z_PLACE) / V_LIN, 0.3)
        q_dst = self.q_up["B" if dst is SIDE_C else "A"]
        return [{"cmd": "move_l", "tcp": dn(src), "T": T, "id": "down_src"},
                {"cmd": "grip", "force": 40, "id": "grip"},
                {"cmd": "move_l", "tcp": up(src), "T": T, "id": "up_src"},
                {"cmd": "move_j", "q": [float(x) for x in q_dst], "id": "carry"},
                {"cmd": "move_l", "tcp": dn(dst), "T": T, "id": "down_dst"},
                {"cmd": "release", "id": "release"},
                {"cmd": "move_l", "tcp": up(dst), "T": T, "id": "up_dst"}]

    def start(self):
        """由 GraspScene 初始姿態（夾爪套在 A 的方塊上）上升到搬運高度。"""
        T = max(1.875 * (Z_UP - Z_PLACE) / V_LIN, 0.3)
        rep = self.ex.run([{"cmd": "move_l", "tcp": [A_XY[0], A_XY[1], Z_UP], "T": T, "id": "init"}])
        if not rep.ok:
            self.errors.append(rep.error.as_dict())
        return rep.ok

    def transfer(self) -> bool:
        src, dst = (A_XY, SIDE_C) if self.at == "A" else (SIDE_C, A_XY)
        rep = self.ex.run(self.program(src, dst))
        if not rep.ok:
            self.errors.append(rep.error.as_dict())
            return False
        self.at = "B" if self.at == "A" else "A"
        self.t_done.append(self.s.t)
        return True

    def run(self, n: int, T_max: float | None = None) -> dict:
        ok = self.start()
        while ok and len(self.t_done) < n and (T_max is None or self.s.t < T_max):
            ok = self.transfer()
        return {"ok": ok and len(self.t_done) >= n, "t_done": list(self.t_done), "t_end": self.s.t,
                "errors": self.errors, **self.layer.metrics()}


# ====================================================================== 情境
def visit_path(stand, start, v: float, dwell: float, t0: float = 0.0, name: str = "H") -> HumanPath:
    """由 start 走到 stand、停留 dwell、走回 start。"""
    legs = [("walk", tuple(stand), v), ("dwell", dwell), ("walk", tuple(start), v)]
    return HumanPath(tuple(start), legs, t0, name)


def intrude_path(theta: float, v: float, r0: float = 3.0, r1: float = 0.30, dwell: float = 2.0,
                 t0: float = 0.0
                 ) -> HumanPath:
    """最壞情況：由距基座 r0、方位 θ 筆直走向基座到 r1（穿過家具，只測控制器），停留後退回。"""
    u = np.array([math.cos(theta), math.sin(theta)])
    return visit_path(tuple(r1 * u), tuple(r0 * u), v, dwell, t0, f"in{math.degrees(theta):.0f}")


SCENARIOS = {
    # 共用工作點：人員在工作台遠端（x > 0.62）作業（例：換棧板/取成品），手臂每次搬運都要到 A
    "A_visit": lambda v, t0: visit_path((0.92, 0.0), (3.0, 0.0), v, 12.0, t0, "A_visit"),
    # 共用工作點：人員在側台旁作業（側台角 (−0.35, 0.50) 外 ≈ 0.3 m）
    "B_visit": lambda v, t0: visit_path((-0.62, 0.66), (-3.0, 2.0), v, 12.0, t0, "B_visit"),
    # 相鄰工位：人員在離基座 1.2 m 的鄰近工位作業 12 s（不進入手臂工作點）
    "near": lambda v, t0: visit_path((0.95, -0.75), (3.0, -2.0), v, 12.0, t0, "near"),
    # 路過（離基座 1.3 m 直線）
    "pass": lambda v, t0: HumanPath((-3.0, 1.3), [("walk", (3.0, 1.3), v)], t0, "pass"),
}


def run_bench(policy: str, scenario: str | None, v_h: float = 1.2, t0: float = 0.0, n: int = 6, seed: int = 0,
              cfg: SSMConfig | None = None, T_max: float = 120.0, keep_log: bool = False) -> dict:
    """試驗台一回合：完成 n 次搬運所需時間與安全指標。
    scenario 可為 SCENARIOS 名稱、'in<deg>'（intrude）或 None。"""
    humans = []
    if scenario is not None:
        if scenario.startswith("in"):
            humans = [intrude_path(math.radians(float(scenario[2:])), v_h, t0=t0)]
        else:
            humans = [SCENARIOS[scenario](v_h, t0)]
    b = SSMBench(policy, humans, cfg, seed)
    try:
        out = b.run(n, T_max)
        out.update(scenario=scenario, v_h=v_h, t0=t0, seed=seed, n=n)
        if keep_log:
            out["log"] = {k: list(map(float, v)) for k, v in b.layer.log.items()}
        return out
    finally:
        b.close()


def stop_test(t_trig: float, cfg: SSMConfig | None = None, hold: float = 1.0, n: int = 1) -> dict:
    """停止性能試驗（ISO 10218-1 附錄 B 型）：標稱取放循環中於 t_trig 下達保護停止（α* = 0），hold 秒後解除；
    量測停止時間（觸發 → 速度上界 < V_MOVING）、任一包絡角點位移、
    停止期間最大力矩使用率 |τ_i|/τ_max,i 與追蹤誤差。"""
    cfg = cfg or SSMConfig()
    b = SSMBench("trigger", (), cfg, t_trig=t_trig, t_release=t_trig + hold)
    s = b.s
    orig = s._arm_torque
    st = {"tau": 0.0, "err": 0.0}

    def rec():
        tau = orig()
        if t_trig <= s.t <= t_trig + hold:
            st["tau"] = max(st["tau"], float(np.max(np.abs(tau) / s.r.tau_max)))
            st["err"] = max(st["err"], float(np.max(np.abs(s._q_cmd - s.sim.get_state()[0]))))
        return tau

    s._arm_torque = rec
    try:
        out = b.run(n)
        ev = out["events"][0] if out["events"] else None
        return {"t_trig": t_trig, "a_s": cfg.a_s, "ok": out["ok"], "event": ev, "tau_ratio": st["tau"],
                "err_rad": st["err"], "t_end": out["t_end"]}
    finally:
        b.close()
