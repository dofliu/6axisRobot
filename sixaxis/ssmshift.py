"""T306 人機協作安全——b：班次整合（人員實際走入工作站＋T306a SSM 安全層）。

T305 班次中的人員作業原本只是計時器（換箱 T_bin_swap、換棧板 T_pallet_swap，期間該料箱/棧板不可用，
手臂照常工作）或全線保護停止（T305b/F007 人員介入：手臂停在原處 D = t_response + Σ t_fix 後才由人員處置）。
本模組改為：

1. **人員實際走入工作站**（`HumanJob`）：每件人員作業派遣一名人員（T306a 運動學膠囊 R 0.25 m、身高 1.8 m），
   由安全防護空間外的待命點（`ACCESS[..].home`，距基座 4 m）以 v_walk 直線走到作業站位、停留作業、
   走回並離開。站位（`ACCESS`）設在家具外：膠囊俯視圓離所有靜態方塊 ≥ 50 mm、在輸送帶末端相機視錐外
   （不遮擋相機，測試以渲染驗證）；
   直線路線全程同樣淨空（`route_clearance`）。
   * 換箱/換棧板：料箱滿（同 T305a）即派遣；人員在 T_swap 內完成「走入＋更換」（停留 = T_swap − 走入時間），
     更換完成時刻與 T305a/T305b 相同（`ShiftCell._service` 不變），之後走出。
   * 人員介入（任何 T208d/F004/F007 升級呼叫）：T305b 的 D 不變——人員於 t_call + t_response 抵達站位
     （反應時間含步行，走入在抵達前 T_walk 開始）、停留 Σ t_fix、於 t_call + D 完成處置
     （T305b `_operator_fix`，在處置時刻後第一個行為樹 tick 套用）、走出。站位依原因：
     夾爪故障/卡件＝離 TCP 最近的站位；機台封鎖/機台內遺失＝機台側；料盤遺失＝棧板側；
     其餘（取料失敗、預觸排除、抓取死結、帶上遺失）＝輸送帶末端。
     **手臂不做全線保護停止**：其他可做的工作照常（行為樹不變），只有夾爪故障/卡件時手臂無法工作而原地等待
     （`do_await`）；
     處置後若重置了夾爪，手臂才退到門外等待點（同 T305b）。
     同一次介入在人員出發前的新呼叫併入（停留延長其 t_fix）；出發後的新呼叫另派一人。
2. **安全層**（`CrewLayer(SSMLayer)`）：人員池（不足時動態增加），未派遣者停放在地面下遠處
   （不參與距離計算與渲染）；
   每個控制週期只以「感測位置在 4.5 m 內」的影子膠囊計算估計分離距離 S_est；策略 stop/zone/ssm 以 T306a 的
   `Executor.override` 路徑一致時間縮放減速/停止；`none`＝只觀測（不安裝覆寫：手臂運動與 T305b 逐位元相同，
   只量真值分離距離與接觸）。
   真值（只讀）：每名人員的分離距離（PyBullet 最近點）、運動中最小分離距離、接觸（≤ 0）、
   機器人因安全層損失的時間 ∫(1 − α) dt（路徑參數 τ̇ = α → 實際歷時 − 標稱歷時，逐人員作業歸因）。
3. 不經 Executor 的運動：預觸停止（F002，設定點前移至靜止的減速段）、等待/持握（靜止）與夾爪開合（行程小）
   不經覆寫；
   這些段落機器人不會加速，安全性由停止條件本身保證（減速至靜止）。

參數（假設值）：v_walk 1.2 m/s（步行；SSM 設計仍用 v_h = 1.6 m/s）；SSM 參數同 T306a（`SSMConfig`），
固定保護區設計速度 v_max 由班次標稱運動校正（`scripts/t306b_report.py --calib`）。
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as pb

from . import bt
from .gripper import CUBE, write_arm_with_gripper
from .shift import PALLET_C
from .shiftfault import ShiftFaultCell, window_downtime
from .ssm import (
    H_H,
    HEAD_RGBA,
    HUMAN_RGBA,
    R_H,
    V_MOVING,
    HumanBody,
    HumanPath,
    SSMConfig,
    SSMLayer,
    _capsule,
    protective_distance,
    separation,
    speed_bound,
    stop_model,
)
from .taskcell import BINS, WAIT_DT
from .tending import VX, VY

V_WALK = 1.2  # 人員步行速度 [m/s]（作業路徑；SSM 設計值 v_h = 1.6 m/s 另計）
NEAR_R = 4.5  # 感測位置離基座 < NEAR_R 的人員才計算分離距離（停放點在 10 m 外）
# 持握件包絡（L6 群剛性附著角點）：涵蓋紅 50 mm 方塊、藍 40×60×70 長方柱（中心在 TCP 下 18 mm）、
# 綠 φ50×60 圓柱的任意抓取角：水平半寬 0.04 ≥ 藍半對角 0.036、向下 0.055 ≥ 18 + 35 mm
PART_HALF = (0.04, 0.04, 0.055)
# T606：避開人員站位的等待姿態（`CrewConfig.wait_pose = "clear"`）。
# 以隨機搜尋選出（`scripts/t606_report.py --pose`）：上臂以後的連桿離 5 個站位都 ≥ 0.44 m
# （> S₀ = 0.438 m；門外點 P_OUT 為 0.24–0.70 m）、不在輸送帶末端相機視野內、
# 到門外點／輸送帶／料盤的直線關節路徑都保證無碰撞的姿態中，離門外點移動時間最短者（1.6 s）
Q_CLEAR = (0.857, -1.438, -0.665, -0.261, 1.853, -2.058)
R_L1 = 0.06  # 肩部外殼（軸 1，圓柱）半徑 [m]：與人員的距離只由人員位置決定，與姿態無關


@dataclass(frozen=True)
class Access:
    """人員作業站位：stand＝停留點、home＝防護空間外待命點（直線路線）、serves＝服務的設備中心（選站位用）。
    待命點距基座 4 m：班次中機器人速度上界達 ≈ 1.6 m/s，固定保護區 R_stop = S_p(v_max) ≈ 2.5 m，
    人員在待命點時與手臂（伸展 ≲ 0.95 m）的距離 ≥ 4 − 0.25 − 0.95 = 2.8 m > R_stop（不觸發停止）。"""

    stand: tuple
    home: tuple
    serves: tuple


ACCESS = {
    # 工作台東側（棧板 x ≤ 0.55、工作台邊 x = 0.62）：膠囊邊緣離台 50 mm
    "pallet": Access((0.92, 0.01), (4.0, 0.01), PALLET_C),
    # 輸送帶末端外（帶/擋料板 x ≤ 0.55；離工作台角 (0.62, 0.29) 0.314 m）
    "belt": Access((0.87, 0.48), (4.0, 0.48), (0.45, 0.45)),
    # 料箱 A 北側（料箱架 y ≤ 0.52；離輸送帶護欄角 (0.15, 0.56) 0.334 m）
    "binA": Access((-0.06, 0.82), (-0.06, 4.0), BINS["binA"]),
    # 料箱 B 西側（料箱架 x ≥ −0.355）
    "binB": Access((-0.66, 0.30), (-4.0, 0.30), BINS["binB"]),
    # 加工機東側（操作側；機殼 x ≤ 0.86）
    "machine": Access((1.16, -0.60), (4.0, -0.60), (VX, VY)),
}
SWAP_ACCESS = {"binA": "binA", "binB": "binB", "pallet": "pallet"}
# T606：手臂在門外等待點時，人員站在各站位的分離距離 [m]（人員與可動連桿的 PyBullet 最近距離；測試驗證）
WAIT_S = {"pallet": 0.429, "belt": 0.626, "binA": 0.472, "binB": 0.243, "machine": 0.703}


def walk_time(acc: Access, v: float = V_WALK) -> float:
    return float(np.hypot(acc.stand[0] - acc.home[0], acc.stand[1] - acc.home[1])) / v


def moved(acc: Access, d: float) -> Access:
    """站位沿原直線路線往待命點方向外移 d [m]（T607：加長滑軌／拉出式料架取放）；d = 0 回傳原物件。"""
    if d == 0.0:
        return acc
    a, b = np.asarray(acc.stand, float), np.asarray(acc.home, float)
    L = float(np.linalg.norm(b - a))
    if not 0.0 < d < L:
        raise ValueError(f"站位外移 {d} m 超出路線長 {L:.2f} m")
    return Access(tuple(float(v) for v in a + (b - a) * (d / L)), acc.home, acc.serves)


def job_path(acc: Access, t_appear: float, dwell: float, v: float = V_WALK, name: str = "H") -> HumanPath:
    """待命點 → 站位（v）→ 停留 dwell → 待命點。"""
    return HumanPath(tuple(acc.home), [("walk", tuple(acc.stand), v), ("dwell", max(float(dwell), 0.0)),
                                       ("walk", tuple(acc.home), v)], float(t_appear), name)


def footprint_clearance(xy, boxes, r: float = 0.25) -> tuple[float, str]:
    """半徑 r 的俯視圓（人員膠囊）與靜態方塊俯視矩形的最小間隙 [m]（負＝重疊）與最近者名稱。
    人員高 1.8 m，所有家具的鉛直範圍都與其重疊，故只比俯視。"""
    best, nm = np.inf, ""
    for b in boxes:
        dx = max(abs(xy[0] - b.center[0]) - b.half[0], 0.0)
        dy = max(abs(xy[1] - b.center[1]) - b.half[1], 0.0)
        inside = abs(xy[0] - b.center[0]) <= b.half[0] and abs(xy[1] - b.center[1]) <= b.half[1]
        d = (-1.0 if inside else math.hypot(dx, dy)) - r
        if d < best:
            best, nm = d, b.name
    return float(best), nm


def route_clearance(acc: Access, boxes, r: float = 0.25, step: float = 0.01) -> float:
    """待命點 → 站位直線上（每 10 mm）的最小俯視間隙。"""
    a, b = np.asarray(acc.home, float), np.asarray(acc.stand, float)
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return min(footprint_clearance(a + (b - a) * u, boxes, r)[0] for u in np.linspace(0.0, 1.0, n))


def park_xy(k: int) -> tuple:
    return (10.0 + 2.0 * k, 10.0)


# ====================================================================== 人員作業
@dataclass
class HumanJob:
    kind: str  # binA / binB / pallet / intervene
    access: str
    t_appear: float  # 出現在待命點（開始走入）
    t_arrive: float  # 抵達站位
    t_done: float  # 作業完成（換箱完成 / 處置時刻）
    v: float = V_WALK
    t_call: float = 0.0  # 介入：派遣時刻（= T305b 介入開始；D 自此起算）
    calls: list = field(default_factory=list)
    causes: list = field(default_factory=list)
    slot: int | None = None
    fixed: bool = False
    gone: bool = False
    min_S: float = math.inf  # 真值分離距離（全部時間）
    min_S_moving: float = math.inf  # 機器人運動中
    t_lost: float = 0.0  # 人員在場期間機器人損失的時間 ∫(1 − α) dt
    t_alpha0: float = 0.0  # 人員在場期間運動中 α = 0 的時間
    t_lost_S0: float = 0.0  # t_lost 中 S_est < S₀（任何運動都不允許）的部分
    t_lost_L1: float = 0.0  # t_lost 中連肩部外殼（與姿態無關）都 < S₀ 的部分
    n_contact_moving: int = 0
    stand_off: float = 0.0  # T607：站位外移 [m]

    @property
    def acc(self) -> Access:
        return moved(ACCESS[self.access], self.stand_off)

    @property
    def t_gone(self) -> float:
        return self.t_done + walk_time(self.acc, self.v)

    def path(self, name: str = "H") -> HumanPath:
        return job_path(self.acc, self.t_appear, self.t_done - self.t_arrive, self.v, name)

    def as_dict(self, t0: float = 0.0) -> dict:
        return {"kind": self.kind, "access": self.access, "t_appear": self.t_appear - t0,
                "t_arrive": self.t_arrive - t0, "t_done": self.t_done - t0, "t_gone": self.t_gone - t0,
                "causes": list(self.causes), "slot": self.slot, "fixed": self.fixed,
                "min_S": float(self.min_S), "min_S_moving": float(self.min_S_moving),
                "t_lost": self.t_lost, "t_alpha0": self.t_alpha0, "n_contact_moving": self.n_contact_moving,
                "t_lost_S0": self.t_lost_S0, "t_lost_L1": self.t_lost_L1}


# ====================================================================== 安全層（動態人員）
class CrewLayer(SSMLayer):
    """T306a `SSMLayer` 的動態人員版。

    * **安全監控的世界模型與物理模擬分開**（另一個 DIRECT client，`wcid`）：手臂（同一 URDF）的關節角
      每次計算前由物理模擬的關節編碼器值鏡像、持握件以其類別幾何的代理體鏡像位姿、人員膠囊與影子膠囊
      都只在此世界中——等同實際安全控制器以自己的運動學模型＋感測資料計算距離。物理模擬只被讀取
      （關節狀態、持握件位姿），不新增任何物體：實測在物理世界新增 8 個無碰撞遮罩的膠囊即改變接觸求解順序
      （班次 27.4 s 處技能結束時刻差 0.05 s）。所以 policy = 'none'（ex = None，不覆寫 Executor）時
      手臂運動與 T305b 逐位元相同（測試驗證）。
    * 人員池槽位 k 的路徑在派遣時指定、作業結束（回到待命點）後停放；池不足時動態增加。
    * visible=True 時另在物理世界放無碰撞形狀的視覺副本（動畫/相機視錐測試用；
      會改變物體 id 與求解順序，評估不用）。"""

    def __init__(self, scene, ex, policy: str, cfg: SSMConfig, seed: int, held, held_spec, n_pool: int = 4,
                 visible: bool = False):
        self.visible = visible
        self.jobs: list = [None] * n_pool  # 槽位 → 進行中的 HumanJob
        self.pending: list[HumanJob] = []  # 已派遣、尚未出現
        self.done_jobs: list[HumanJob] = []
        self.t_lost = self.t_lost_S0 = self.t_lost_L1 = 0.0
        self.r_near = math.inf  # 最近量測人員離基座軸的水平距離
        self.v_obs = 0.0  # 真值速度上界最大值（控制週期取樣）
        self.n_grow = 0
        self.held_spec = held_spec
        super().__init__(scene, ex, (), policy, cfg, seed, held=held, visible=False, part_half=PART_HALF)
        # 安全監控世界
        self._td = tempfile.TemporaryDirectory()
        self.wcid = pb.connect(pb.DIRECT)
        path = write_arm_with_gripper(scene.r, Path(self._td.name) / "safety_arm.urdf")
        self.warm = pb.loadURDF(str(path), useFixedBase=True, physicsClientId=self.wcid)
        self.nj = pb.getNumJoints(self.warm, physicsClientId=self.wcid)
        self._proxy: dict = {}
        self._proxy_on = None
        self._t_sync = -1.0
        self._t_brake = None
        self.vis: list = []
        for _ in range(n_pool):
            self._add_human()

    def close(self):
        if pb.isConnected(self.wcid):
            pb.disconnect(self.wcid)
        self._td.cleanup()

    # --- 槽位
    def _add_human(self) -> int:
        k = len(self.humans)
        p = HumanPath(park_xy(k), [], 0.0, f"H{k}")
        self.humans.append(HumanBody(self.wcid, p, False))
        self.ghosts.append(_capsule(self.wcid, p.start, False))
        if self.visible:
            cid = self.s.cid
            vb = pb.createVisualShape(pb.GEOM_CYLINDER, radius=R_H, length=H_H - R_H, rgbaColor=HUMAN_RGBA,
                                      physicsClientId=cid)
            vh = pb.createVisualShape(pb.GEOM_SPHERE, radius=0.11, rgbaColor=HEAD_RGBA, physicsClientId=cid)
            self.vis.append((pb.createMultiBody(0, -1, vb, [0, 0, -10], physicsClientId=cid),
                             pb.createMultiBody(0, -1, vh, [0, 0, -10], physicsClientId=cid)))
        if self.jobs and len(self.jobs) < len(self.humans):
            self.jobs.append(None)
        self._park(k)
        return k

    def place(self, k: int, xy, z: float = H_H / 2):
        """人員 k 放在 xy（安全世界膠囊＋物理世界視覺副本）；z < 0 為停放。"""
        x, y = float(xy[0]), float(xy[1])
        h = self.humans[k]
        pb.resetBasePositionAndOrientation(h.body, [x, y, z], [0, 0, 0, 1], physicsClientId=self.wcid)
        if self.vis:
            b, hd = self.vis[k]
            zz = z if z > 0 else -10.0
            pb.resetBasePositionAndOrientation(b, [x, y, zz], [0, 0, 0, 1], physicsClientId=self.s.cid)
            pb.resetBasePositionAndOrientation(hd, [x, y, (H_H + 0.08) if z > 0 else -10.0], [0, 0, 0, 1],
                                               physicsClientId=self.s.cid)

    def _park(self, k: int):
        self.humans[k].path = HumanPath(park_xy(k), [], 0.0, f"H{k}")
        self.place(k, park_xy(k), -10.0)
        pb.resetBasePositionAndOrientation(self.ghosts[k], [*park_xy(k), -10.0], [0, 0, 0, 1],
                                           physicsClientId=self.wcid)

    def _slot(self) -> int:
        for k, j in enumerate(self.jobs):
            if j is None:
                return k
        self.n_grow += 1
        return self._add_human()

    def dispatch(self, job: HumanJob):
        self.pending.append(job)
        self._move_humans(self.s.t)

    def _move_humans(self, t: float):
        if self.pending:
            for j in [j for j in self.pending if t >= j.t_appear - 1e-9]:
                self.pending.remove(j)
                k = self._slot()
                j.slot = k
                self.jobs[k] = j
                self.humans[k].path = j.path(f"H{k}")
        for k, j in enumerate(self.jobs):
            if j is None:
                continue
            if t >= j.t_gone - 1e-9:
                j.gone = True
                self.jobs[k] = None
                self.done_jobs.append(j)
                self._park(k)
            else:
                self.place(k, self.humans[k].path.pos(t))

    def active(self) -> list:
        return [(k, j) for k, j in enumerate(self.jobs) if j is not None]

    # --- 安全世界鏡像
    def _sync(self) -> list:
        """手臂關節角（含指）與持握件位姿鏡像到安全世界；回傳持握件代理體（無則空）。"""
        t = self.s.t
        if t != self._t_sync:
            self._t_sync = t
            cid, w = self.s.cid, self.wcid
            js = pb.getJointStates(self.s.sim.id, list(range(self.nj)), physicsClientId=cid)
            for j, st in enumerate(js):
                pb.resetJointState(self.warm, j, st[0], 0.0, physicsClientId=w)
            b = self.held()
            on = None
            if b is not None:
                spec = self.held_spec(b)
                if spec is not None:
                    on = self._proxy_body(spec)
                    pos, orn = pb.getBasePositionAndOrientation(b, physicsClientId=cid)
                    pb.resetBasePositionAndOrientation(on, pos, orn, physicsClientId=w)
            if self._proxy_on is not None and self._proxy_on != on:
                pb.resetBasePositionAndOrientation(self._proxy_on, [0, 0, -10], [0, 0, 0, 1],
                                                   physicsClientId=w)
            self._proxy_on = on
        return [] if self._proxy_on is None else [self._proxy_on]

    def _proxy_body(self, spec) -> int:
        key = (spec.shape, tuple(spec.size))
        if key not in self._proxy:
            w = self.wcid
            if spec.shape == "box":
                col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[x / 2 for x in spec.size],
                                              physicsClientId=w)
            else:
                col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=spec.size[0], height=spec.size[1],
                                              physicsClientId=w)
            self._proxy[key] = pb.createMultiBody(0, col, -1, [0, 0, -10], physicsClientId=w)
        return self._proxy[key]

    # --- 控制（只用 4.5 m 內的感測位置）
    def _control(self, t: float):
        m = self.trk.read(t)
        S = 4.0
        if m is not None:
            near = [(g, xy) for g, xy in zip(self.ghosts, m[2], strict=False)
                    if xy[0] * xy[0] + xy[1] * xy[1] <= NEAR_R * NEAR_R]
            self.r_near = min((math.hypot(xy[0], xy[1]) for _, xy in near), default=math.inf)
            if near:
                extra = self._sync()
                if self.dm is not None and self.prof is not None:  # T606 方向性位移
                    for g, xy in near:
                        pb.resetBasePositionAndOrientation(g, [float(xy[0]), float(xy[1]), H_H / 2],
                                                           [0, 0, 0, 1], physicsClientId=self.wcid)
                    self._directed(m, [(self.ghosts.index(g), xy, g) for g, xy in near], self.wcid, self.warm,
                                   extra)
                    return
                for g, xy in near:
                    pb.resetBasePositionAndOrientation(g, [float(xy[0]), float(xy[1]), H_H / 2], [0, 0, 0, 1],
                                                       physicsClientId=self.wcid)
                    S = min(S, separation(self.wcid, self.warm, g, extra))
        self.S_est = S
        self.target = self._target(t, self.S_est, self._vbar())

    def _pre(self):
        super()._pre()
        if self._vb_brake is None:
            self._t_brake = None
        elif self._t_brake is None:
            self._t_brake = self.s.t + self.s.dt  # 本子步開始減速（記錄用）
        if self.prof is not None and self.alpha < 1.0:
            dl = self.s.dt * (1.0 - self.alpha)
            self.t_lost += dl
            s0 = self.S_est < self.cfg.S0
            l1 = s0 and self.r_near - R_H - R_L1 < self.cfg.S0
            self.t_lost_S0 += dl * s0
            self.t_lost_L1 += dl * l1
            for _, j in self.active():
                j.t_lost += dl
                j.t_lost_S0 += dl * s0
                j.t_lost_L1 += dl * l1
                if self.alpha <= 1e-9:
                    j.t_alpha0 += self.s.dt

    # --- 真值（只讀）
    def _truth(self, t: float, ctrl: bool):
        if not (ctrl or self._last_S < 0.4 or self._ev is not None):
            return
        s = self.s
        act = self.active()
        Sk = {}
        if act:
            extra = self._sync()
            for k, _ in act:
                Sk[k] = separation(self.wcid, self.warm, self.humans[k].body, extra)
        S = min(Sk.values(), default=4.0)
        self._last_S = S
        q, qd = s.sim.get_state()
        v = speed_bound(self.r, q, qd, self.rho)
        moving = v > V_MOVING
        self.v_obs = max(self.v_obs, v)
        for k, j in act:
            j.min_S = min(j.min_S, Sk[k])
            if moving:
                j.min_S_moving = min(j.min_S_moving, Sk[k])
                if Sk[k] <= 0.0:
                    j.n_contact_moving += 1
        self.min_S = min(self.min_S, S)
        if moving and S < self.min_S_moving:
            self.min_S_moving, self.t_min_moving = S, t
        if moving and S <= 0.0:
            self.n_contact_moving += 1
        if self._ev is None and self.target <= 0.0 and moving and self.policy != "none":
            vw = self.alpha * self._vbar()
            # 已在減速中（先前的降速目標）才觸發停止：停止律的 α 減速率用減速開始 τ₀ 時凍結的
            # v̄_b = min(v̄_W(τ), v̄_W(τ₀))，可能大於觸發時的 v̄_W(τ) → 另記以 v̄_W(τ₀) 計的上界
            # （vB0 = α v̄_W(τ₀)：T_s ≤ vB0/a_s、位移 ≤ vB0²/2a_s；停止路徑上 v_nom ≤ v̄_W(τ₀)）
            vf = self._vb_brake if self._vb_brake is not None else self._vbar()
            self._ev = {"t_trig": t, "v0": v, "vW0": vw, "S0": S, "S_est0": self.S_est, "q0": q.copy(),
                        "pred_T": stop_model(vw, self.cfg)["T_s"], "pred_S": stop_model(vw, self.cfg)["S_s"],
                        "pre_brake": self._t_brake is not None and self._t_brake < t - 1.5 * self.s.dt,
                        "vB0": self.alpha * vf, "pred_T_b": stop_model(self.alpha * vf, self.cfg)["T_s"],
                        "pred_S_b": stop_model(self.alpha * vf, self.cfg)["S_s"]}
        if self._ev is not None:
            if self.target > 0.0:
                self._ev["resumed"] = True
                self.events.append(self._finish_ev(t, S, q))
                self._ev = None
            elif not moving:
                self.events.append(self._finish_ev(t, S, q))
                self._ev = None
        if ctrl and act:
            self._log_crew(t, S, v, moving, act)

    def _log_crew(self, t, S, v, moving, act):
        L = self.log
        L.setdefault("n_h", [])
        vb = self._vbar()
        hp = min((self.humans[k].path.pos(t) for k, _ in act), key=lambda p: float(np.hypot(*p)))
        for k, x in (("t", t), ("S", S), ("S_est", self.S_est), ("alpha", self.alpha),
                     ("target", self.target), ("v", v), ("vbar", vb),
                     ("Sp", protective_distance(self.alpha * vb, self.cfg)),
                     ("hx", float(hp[0])), ("hy", float(hp[1])), ("moving", bool(moving)),
                     ("n_h", len(act))):
            L[k].append(x)


# ====================================================================== 班次工作站
@dataclass
class CrewConfig:
    policy: str = "ssm"  # none（只觀測）/ stop / zone / ssm / dir（T606 沿路徑驗證的方向性位移）
    v_walk: float = V_WALK
    n_pool: int = 4
    ssm: SSMConfig = field(default_factory=SSMConfig)
    visible: bool = False  # 物理世界的人員視覺副本（動畫用；會改變物體 id → 求解順序，評估不用）
    # T606：等待姿態。None＝門外點（T306b）；
    # "clear"＝無事可做且人員正走向「門外點會被擋住」的站位時，退到 Q_CLEAR
    wait_pose: str | None = None
    # T607 what-if 參數（預設＝T306b，逐位元不變）
    swap_batch: int = 1  # 料箱滿後自動換上空箱（流利架，時間仍為 T_bin_swap），人員每 k 箱走入一次取走滿箱
    stand_off: float = 0.0  # 所有站位沿原路線外移 [m]（換箱完成時刻不變）


@dataclass
class CobotShiftCell(ShiftFaultCell):
    """T305b 隨機故障班次＋人員實際走入（`CrewLayer`）。"""

    crew: CrewConfig = field(default_factory=CrewConfig)

    def __post_init__(self):
        super().__post_init__()
        c = self.crew
        if c.policy not in ("none", "stop", "zone", "ssm", "dir"):
            raise ValueError(c.policy)
        if c.wait_pose not in (None, "clear"):
            raise ValueError(c.wait_pose)
        if c.swap_batch < 1 or int(c.swap_batch) != c.swap_batch:
            raise ValueError("swap_batch 須為正整數")
        if c.wait_pose is not None and c.stand_off:
            raise ValueError("等待姿態（WAIT_S）是以原站位量測，不能與 stand_off 併用")
        self._n_swap = {"binA": 0, "binB": 0}
        for nm, sw in (("binA", self.scfg.T_bin_swap), ("binB", self.scfg.T_bin_swap),
                       ("pallet", self.scfg.T_pallet_swap)):
            if walk_time(moved(ACCESS[SWAP_ACCESS[nm]], c.stand_off), c.v_walk) >= sw:
                raise ValueError(f"{nm}: 走入時間 ≥ 更換時間")
        ex = self.ex if c.policy != "none" else None
        self.layer = CrewLayer(self.s, ex, c.policy, c.ssm, self.scfg.seed, self._held_body, self._held_spec,
                               c.n_pool, c.visible)
        self.hjobs: list[HumanJob] = []
        self._iv_job: HumanJob | None = None
        self.iv_log: list[dict] = []
        self.n_clear = 0  # 退到 Q_CLEAR 的次數
        self.t_await = 0.0
        self.await_log: list[tuple] = []

    def close(self):
        self.layer.detach()
        self.layer.close()
        super().close()

    def _held_body(self):
        g = self.s.g
        if not self.ex.holding or g.obj not in self.s.wc.parts:
            return None
        return g.obj

    def _held_spec(self, b: int):
        """持握件的類別幾何（安全世界代理體）：BenchItem 依類別；料盤/虎鉗零件（胚料/成品）以 50 mm 方塊
        （成品頂面口袋忽略＝較大、保守）。"""
        from .sorting import CLASSES

        it, part = self._owners(b)
        if it is not None:
            return CLASSES[it.cls].spec
        return CUBE if part is not None else None

    # ------------------------------------------------------------ 換箱/換棧板：派遣人員
    def _service(self):
        n0 = len(self.exchanges)
        super()._service()
        for e in self.exchanges[n0:]:
            what = e["what"]
            if what in self._n_swap:  # T607：每 swap_batch 箱才走入一次
                self._n_swap[what] += 1
                if self._n_swap[what] % self.crew.swap_batch:
                    continue
            sw = self.scfg.T_pallet_swap if what == "pallet" else self.scfg.T_bin_swap
            acc = moved(ACCESS[SWAP_ACCESS[what]], self.crew.stand_off)
            t0 = e["t_start"]
            job = HumanJob(what, SWAP_ACCESS[what], t0, t0 + walk_time(acc, self.crew.v_walk), t0 + sw,
                           v=self.crew.v_walk, stand_off=self.crew.stand_off)
            self.hjobs.append(job)
            self.layer.dispatch(job)

    # ------------------------------------------------------------ 人員介入：派遣（取代全線保護停止）
    def _access_for(self, calls: list, causes: list) -> str:
        if "gripper_fault" in causes or "part_jammed" in causes:
            p = self.tcp()[:2]
            return min(ACCESS, key=lambda a: float(np.hypot(p[0] - ACCESS[a].serves[0],
                                                            p[1] - ACCESS[a].serves[1])))
        srcs = [c.get("src") for c in calls]
        if "machine_blocked" in causes or "machine" in srcs:
            return "machine"
        if "tray" in srcs:
            return "pallet"
        return "belt"

    def _dispatch_calls(self):
        new = self.operator[self._op_seen:]
        need_gf = self.gripper_fault is not None and not any(
            j.kind == "intervene" and not j.fixed for j in self.hjobs)
        if not new and not need_gf:
            return
        if self.t - self.t0 >= self.scfg.T_shift - 1e-9:
            return
        self._op_seen = len(self.operator)
        job = self._iv_job if (self._iv_job is not None and self.t < self._iv_job.t_appear - 1e-9) else None
        if job is None:
            job = HumanJob("intervene", "belt", self.t, self.t, self.t, v=self.crew.v_walk, t_call=self.t,
                           stand_off=self.crew.stand_off)
            self.hjobs.append(job)
            self._iv_job = job
        job.calls += [dict(c) for c in new]
        causes = [c["why"] for c in job.calls]
        # 夾爪故障/機台封鎖是狀態（不是呼叫）：已由另一件尚未處置的介入涵蓋時不重複計入
        # （否則重疊的介入各自加 t_fix，且站位被拉到機台側——評估中發現：stop seed 2 的死結呼叫 D 90 → 150 s）
        covered = {c for j in self.hjobs if j.kind == "intervene" and not j.fixed and j is not job
                   for c in j.causes}
        gf = {"gripper_fault", "part_jammed"}
        if self.gripper_fault is not None and not (gf & (set(causes) | covered)):
            causes.append("gripper_fault")
        if self.blocked and "machine_blocked" not in causes and "machine_blocked" not in covered:
            causes.append("machine_blocked")
        job.causes = causes
        op = self.fcfg.operator
        job.access = self._access_for(job.calls, causes)
        Tw = walk_time(job.acc, job.v)
        job.t_arrive = job.t_call + op.t_response
        job.t_appear = max(job.t_arrive - Tw, self.t)
        job.t_done = job.t_call + op.duration(causes)
        if job not in self.layer.pending:
            self.layer.pending.append(job)

    def observe(self, bb: dict):
        super().observe(bb)
        self._dispatch_calls()

    def _fix_due(self, bb) -> bool:
        return any(j.kind == "intervene" and not j.fixed and self.t >= j.t_done - 1e-9 for j in self.hjobs)

    def sk_op_fix(self, bb) -> bt.Status:
        """人員作業停留結束：套用 T305b 處置（`_operator_fix`）；夾爪重置後手臂退到門外等待點。"""
        job = next(j for j in self.hjobs
                   if j.kind == "intervene" and not j.fixed and self.t >= j.t_done - 1e-9)
        job.fixed = True
        t_start = self.t
        st, t_rem = self.machine_state()
        rec = {"t_call": job.t_call - self.t0, "t_done": job.t_done - self.t0, "t_fix": self.t - self.t0,
               "D": job.t_done - job.t_call, "causes": list(job.causes), "access": job.access,
               "calls": [dict(c) for c in job.calls], "machine": st, "t_rem": t_rem,
               "gripper_fault": self.gripper_fault, "removed": [], "unblocked": False}
        self._operator_fix(job.calls, job.causes, rec)
        if rec.get("gripper_reset"):
            self._wait_chunked(0.3)
            self._operator_retreat(rec)
        self._after_intervention()
        if self._iv_job is job:
            self._iv_job = None
        rec["t1"] = self.t - self.t0
        self.iv_log.append(rec)
        self._record("op_fix", t_start, True, causes=",".join(job.causes))
        return bt.Status.RUNNING

    def sk_await(self, bb) -> bt.Status:
        """夾爪故障/卡件：手臂無法工作，原地等待人員（設定點不變）。"""
        t0 = self.t
        self._wait_chunked(WAIT_DT)
        self.ex.t = self.t
        self.t_await += self.t - t0
        if self.await_log and abs(self.await_log[-1][1] - t0) < 1e-9:
            self.await_log[-1] = (self.await_log[-1][0], self.t)
        else:
            self.await_log.append((t0, self.t))
        return bt.Status.RUNNING

    # ------------------------------------------------------------ 等待姿態（T606）
    def _clear_needed(self) -> bool:
        """有人員正走入（尚未抵達），且其站位離門外點姿態 < S₀ + Z_d（抵達後手臂在門外點不能啟動）。"""
        c = self.crew.ssm
        return any(self.t < j.t_arrive and WAIT_S[j.access] < c.S0 + c.Z_d
                   for j in self.hjobs if not j.gone and self.t >= j.t_appear - 1e-9)

    def _at_clear(self) -> bool:
        return self.crew.wait_pose is not None and \
            float(np.max(np.abs(self._q() - np.asarray(Q_CLEAR)))) < 0.02

    def sk_unload(self, bb):
        """下料的第一個動作是由門外點直線進入機台（`TendCell.enter` 的前提）→ 從等待姿態先回門外點。"""
        if self._at_clear():
            self.to_door()
        return super().sk_unload(bb)

    def sk_wait(self, bb) -> bt.Status:
        if self.crew.wait_pose is None:
            return super().sk_wait(bb)
        if not self._at_clear():
            if self._clear_needed():
                t0 = self.t
                self.n_clear += 1
                self.goto(np.asarray(Q_CLEAR), "to_clear")
                self.ex.t = self.t
                self._record("wait", t0, True, machine0=bb["machine"], t_rem0=bb["t_rem"], clear=True)
                return bt.Status.RUNNING
            return super().sk_wait(bb)
        t0 = self.t
        self.s.step(int(round(WAIT_DT / self.s.dt)))
        self.ex.t = self.t
        self.seg("wait", t0)
        if self.skill_log and self.skill_log[-1]["action"] == "wait":
            self.skill_log[-1]["t1"] = self.t
        else:
            self._record("wait", t0, True, machine0=bb["machine"], t_rem0=bb["t_rem"], clear=True)
        return bt.Status.RUNNING

    # ------------------------------------------------------------ 執行
    def run(self) -> dict:
        from .shift import build_shift_tree

        bb: dict = {}
        inner = build_shift_tree(self)
        root = bt.Fallback("cobot_root", [
            bt.Condition("shift_over", self.all_done),
            bt.Sequence("op_fix", [bt.Condition("fix_due", self._fix_due),
                                   bt.Action("do_op_fix", self.sk_op_fix)]),
            bt.Sequence("await_operator", [
                bt.Condition("gripper_down", lambda b: self.gripper_fault is not None),
                bt.Action("do_await", self.sk_await)]),
            bt.Sequence("guarded_root", [
                bt.Condition("gripper_ok", lambda b: self.gripper_fault is None),
                bt.Fallback("work_or_escalate", [inner, bt.Action("do_escalate", self._no_action)])])])
        st, tr = bt.run_tree(root, bb, lambda: self.t, max_ticks=200000, before_tick=self.observe,
                             t_limit=self.ccfg.t_limit)
        self.trace = tr
        self.t_done = self.t
        self.tree_status = st.value
        return self.crew_metrics()

    # ------------------------------------------------------------ KPI
    def crew_metrics(self) -> dict:
        m = self.fault_metrics()
        t0, T = self.t0, self.scfg.T_shift
        t1 = t0 + T
        L = self.layer
        jobs = [j for j in self.hjobs if j.t_appear < t1]
        aw = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in self.await_log if a < t1)
        ev = L.events
        ratio_T = [e["T_stop"] / max(e["pred_T"] + self.crew.ssm.T_cyc, 1e-9)
                   for e in ev if not e.get("resumed")]
        down, _, _ = window_downtime(self.interventions, t0, T)
        presence = sum(max(0.0, min(j.t_gone, t1) - max(j.t_appear, t0)) for j in jobs)
        m.update(
            policy=self.crew.policy, v_walk=self.crew.v_walk,
            jobs=[j.as_dict(t0) for j in jobs],
            n_entries={k: sum(1 for j in jobs if j.kind == k)
                       for k in ("binA", "binB", "pallet", "intervene")},
            presence=presence,
            iv_log=self.iv_log, t_await=aw,
            # 可用率（T306b 定義）：手臂因等待人員而無法工作的時間（夾爪故障/卡件）；T305b 的全線保護停止為 0
            downtime=down + aw, availability=1.0 - (down + aw) / T,
            ssm={"min_S": float(L.min_S), "min_S_moving": float(L.min_S_moving),
                 "n_contact_moving": int(L.n_contact_moving), "t_motion": L.t_motion, "t_alpha0": L.t_alpha0,
                 "t_reduced": L.t_reduced, "t_lost": L.t_lost, "t_lost_S0": L.t_lost_S0,
                 "t_lost_L1": L.t_lost_L1, "n_clear": self.n_clear, "n_stops": L.n_stops, "v_seen": L.v_seen,
                 "v_obs": L.v_obs, "fields": L.fields, "n_events": len(ev),
                 "stop_ratio_max": max(ratio_T, default=None),
                 "disp_ratio_max": max((e["disp"] / max(e["pred_S"], 1e-9) for e in ev
                                        if not e.get("resumed") and e["pred_S"] > 1e-4), default=None),
                 "n_grow": L.n_grow,
                 "events": [{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                             for k, v in e.items()} for e in ev]},
        )
        return m


def run_cobot_shift(scfg, fcfg, crew: CrewConfig, keep_log: bool = False, **kw) -> dict:
    c = CobotShiftCell(scfg=scfg, fcfg=fcfg, crew=crew, **kw)
    try:
        m = c.run()
        if keep_log:
            m["ssm_log"] = {k: [float(x) for x in v] for k, v in c.layer.log.items()}
        return m
    finally:
        c.close()


__all__ = ["ACCESS", "Access", "CobotShiftCell", "CrewConfig", "CrewLayer", "HumanJob",
           "PART_HALF", "footprint_clearance", "job_path", "moved", "route_clearance",
           "run_cobot_shift", "walk_time"]
