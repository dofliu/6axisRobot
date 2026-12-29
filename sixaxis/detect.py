"""T208b 失敗偵測：抓取失敗、物件滑落、放置位置偏移、碰撞、力矩飽和——只用感測器量測的線上偵測器，
以模擬真值（ground truth）量測誤報率 / 漏報率。

平台：T204 取放環境 `PlaceEnv`（50 mm、0.2 kg 方塊；20 Hz 策略、2 ms 物理子步、計算力矩內環），
策略為腳本 FSM（傳統）與 T204 最佳 RL 模型；兩者都不知道偵測器存在（偵測器只「看」）。

感測器（偵測器只能讀這些；`SensorModel` 加入量測雜訊，亂數 default_rng([seed, 2081])）：
* 關節編碼器 q、q̇（q̇ 加 N(0, σ_qd²)）；
* 馬達電流換算的關節力矩 τ（= 控制器實際送出的 τ，加 N(0, (σ_τ τ_max)²)）；驅動器的「電流限制中」旗標；
* 夾爪指位置編碼器 → 指間開口 w = 0.08 − 2 s̄（加 N(0, σ_w²)）；夾爪指令（控制器自己知道）；
* 俯視深度相機（放置後驗證，`TopCamera`，深度反投影＋機器人自我遮罩）。
* 已知：任務規格（物件寬 50 mm、質量 0.2 kg、目標點、容差 20 mm）、
  手臂＋夾爪剛體模型（PyBullet 逆動力學 / 質量矩陣）。
偵測器「不讀」物件真值位姿與接觸點；真值只用於 `GroundTruth` 標記。

偵測器：
1. 抓取失敗 `grasp`：夾爪閉合指令後 T_s = 0.25 s，開口 w < w_obj − δ_g
   （閉合到物件寬度以內 → 沒夾到／只夾到邊角）。
2. 滑落 `slip`：抓取確認後、張開指令前，(a) 開口 w < w_ref − δ_s（物件離開指間，手指繼續閉合）或
   (b) 負載消失：抬升 ≥ 2 cm 後，觀測器估測的末端外力 F̂_z 與負載動態模型 −m(g + a_z) 的差 > ½ m g
       持續 T_load（物件重量不再掛在手上；a_z 由編碼器速度差分並與觀測器同頻寬低通）。
3. 碰撞 `collision`：廣義動量觀測器（De Luca & Mattone 2003；Haddadin, De Luca & Albu-Schäffer 2017）
     p = M(q) q̇，ṗ = τ + τ_ext + Ṁ q̇ − n(q, q̇)（因 Ṁ = C + Cᵀ，Cᵀq̇ − g = Ṁq̇ − n，n = Cq̇ + g）
     r = K_O (p − ∫(τ + Ṁ q̇ − n + r) dt) → ṙ = K_O (τ_ext − r)（一階低通，時間常數 1/K_O）。
   持握時扣除已知負載 τ_pay = Jᵀ [0, 0, −m g, (r_TCP × F)]；
   任一軸 |r_i − τ_pay,i| > th_i 連續 n_db 子步 → 碰撞。
   th_i 由標稱校正回合（種子 0–99，不在測試集）取 κ · max|r_i| ＋ floor（`calibrate_thresholds`）。
   階躍外力 τ_ext 的偵測延遲理論值 t_d = −ln(1 − th/|τ_ext|)/K_O（`observer_delay`）。
4. 放置偏移 `offset`：回合結束且夾爪張開時，手臂移到觀測姿態（模擬中直接設定關節角；物件已靜止），
   俯視深度相機量測物件頂面中心 x̂ 與高度；‖x̂ − g‖ > tol_xy 或頂面高度偏差 > tol_z → 偏移。
   相機量測誤差 σ_v 的二維高斯下，誤報/漏報只出現在真誤差 e ≈ tol 附近：P(alarm | e) = 1 − F_Rice(tol; e, σ_v)
   （`p_alarm_vision`）。
5. 力矩飽和 `saturation`：驅動器電流限制旗標連續 ≥ T_db（去彈跳；短暫碰觸上限不報）。

真值（`GroundTruth`，讀模擬內部；逐子步）：
* grasp：閉合後 T_s 時刻兩指墊對物件的法向力皆 > 0.5 N 否；
* slip：抓取確認（兩指接觸）後、張開指令前，物件相對 TCP 位移 > 5 mm；
* collision：手臂/夾爪任一連桿與台面/地面/障礙物法向力 > 1 N、夾持物撞障礙物 > 1 N，
  壓到物件頂面（法向 |n_z| > 0.7）> 5 N，或夾著物件壓向台面 > 10 N（≈ 5 倍重量）；
  另記次要旗標 obj_contact（張爪推物件、單指偏心推擠），用來拆解誤報；
* offset：回合結束、物件不在手中且未達目標
  （e_xy ≥ tol_xy、e_z ≥ tol_z 或傾斜 ≥ 10°，即 PlaceEnv `at_goal` 的否定）；
* saturation（有害飽和）：電流限制中且關節追蹤誤差 ‖q_ref − q‖∞ > e_sat（標稱校正最大值的 2 倍）。

故障注入（`Fault`，亂數 default_rng([seed, 208])，不消耗 env.np_random → 情境與標稱逐位元相同；
T301 再擴充為共用平台）：
* perception：物件位置量測偏差 b（|b| ~ U[10, 40] mm，方向隨機；策略看到 p_obj + b）→ 夾空/夾邊；
* slip：抬升 ≥ 2 cm 時夾持力降為 F_low ~ logU[0.3, 5] N（氣壓/電流限制故障）；Coulomb 預測
  F_low < F_min = m g/(2μ) ≈ 1.23 N（μ = 0.8）才滑落
  （改物件摩擦無效：PyBullet 既有接觸點保留建立時的摩擦係數）；
* bump：放開並退離 2 cm 後物件被碰移 d ~ U[0, 40] mm；
* obstacle：物件→目標中點放未建模方塊障礙物（35×35 mm，高 h ~ U[20, 160] mm）；
* torque：全部關節力矩上限乘 s ~ U[0.15, 0.6]（驅動器降額 / 過熱）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pybullet as pb
from scipy import ndimage, stats

from .gripper import FINGER_LINKS, S_MAX, T_TCP
from .rlpick import TABLE_C, TABLE_HALF, TABLE_TOP
from .robot import cross

KINDS = ("grasp", "slip", "collision", "offset", "saturation")
FAULTS = ("none", "perception", "slip", "bump", "obstacle", "torque")
W_OPEN = 2 * S_MAX  # 全開指間 80 mm
G = 9.81


# ---------------------------------------------------------------------- 參數
@dataclass
class SensorModel:
    sigma_tau: float = 0.005  # 力矩量測雜訊（τ_max 的比例；馬達電流感測 ≈ 0.5 %）
    sigma_qd: float = 0.002  # 關節速度雜訊 [rad/s]
    sigma_w: float = 1e-4  # 指開口雜訊 [m]


@dataclass
class DetectorConfig:
    K_O: float = 25.0  # 觀測器增益 [1/s]
    T_s: float = 0.25  # 閉合後判定抓取的時間 [s]
    delta_g: float = 0.005  # 抓取失敗：w < w_obj − δ_g
    delta_s: float = 0.003  # 滑落：w < w_ref − δ_s
    T_load: float = 0.05  # 負載消失持續 [s]
    T_blank: float = 0.2  # 殘差超過碰撞門檻後 T_blank 內不判負載消失（外力污染 F̂）[s]
    lift_arm: float = 0.02  # 抬升多少後啟動負載監測 [m]
    n_db: int = 5  # 碰撞去彈跳子步數（10 ms）
    th: np.ndarray | None = None  # 碰撞門檻（6 軸）[N·m]；None → 用 TH_DEFAULT
    T_sat: float = 0.02  # 飽和去彈跳 [s]
    tol_xy: float = 0.02
    tol_z: float = 0.01
    w_obj: float = 0.05  # 任務規格：物件寬
    m_obj: float = 0.2  # 任務規格：物件質量


# 由 scripts/t208b_report.py 的校正段（種子 0–99、腳本＋RL、標稱）得到後寫回（κ = 1.5、floor 0.3 N·m）
TH_DEFAULT = np.array([4.95, 3.03, 3.20, 1.05, 2.26, 0.46])


def calibrate_thresholds(max_abs: np.ndarray, kappa: float = 1.5, floor: float = 0.3) -> np.ndarray:
    """碰撞門檻 th_i = κ · max_calib |r_i − τ_pay,i| + floor。"""
    return kappa * np.asarray(max_abs, float) + floor


def observer_delay(th: float, tau_ext: float, K_O: float) -> float:
    """一階觀測器 ṙ = K_O(τ_ext − r) 對階躍 τ_ext 越過門檻 th 的時間；|τ_ext| ≤ th 時永不越過（inf）。"""
    a = abs(tau_ext)
    return float(-np.log(1.0 - th / a) / K_O) if a > th else float("inf")


def p_alarm_vision(e_true: float, tol: float, sigma: float) -> float:
    """量測 x̂ = x + N(0, σ²I₂)，誤差 ‖x̂ − g‖ 服從 Rice(ν = e_true, σ)；P(‖x̂ − g‖ > tol)。"""
    if sigma <= 0:
        return float(e_true > tol)
    return float(stats.rice.sf(tol / sigma, e_true / sigma))


def mu_min(mass: float, f_grip: float, a_z: float = 0.0) -> float:
    """兩指 Coulomb 夾持不滑落：2 μ F ≥ m (g + a_z)。"""
    return float(mass * (G + a_z) / (2.0 * f_grip))


# ---------------------------------------------------------------------- 相機
class TopCamera:
    """台面上方俯視深度相機（針孔、ER_TINY_RENDERER）；背景高度圖＋機器人分割遮罩 → 物件頂面中心/高度。"""

    def __init__(self, cid: int, size: int = 320, height: float = 1.05):
        self.cid, self.size = cid, size
        eye = [TABLE_C[0], TABLE_C[1], height]
        tgt = [TABLE_C[0], TABLE_C[1], TABLE_TOP]
        half = float(max(TABLE_HALF)) + 0.03
        self.fov = float(2 * np.degrees(np.arctan(half / (height - TABLE_TOP))))
        self.view = pb.computeViewMatrix(eye, tgt, [1, 0, 0])
        self.proj = pb.computeProjectionMatrixFOV(self.fov, 1.0, 0.3, 1.5)
        PV = np.array(self.proj).reshape(4, 4).T @ np.array(self.view).reshape(4, 4).T
        self.inv = np.linalg.inv(PV)
        u, v = np.meshgrid(np.arange(size), np.arange(size))
        self._xn = (2 * (u + 0.5) / size - 1).ravel()
        self._yn = (1 - 2 * (v + 0.5) / size).ravel()
        self.px = 2 * (height - TABLE_TOP) * np.tan(np.radians(self.fov / 2)) / size
        self.bg = None

    def capture(self):
        n = self.size
        img = pb.getCameraImage(n, n, self.view, self.proj, renderer=pb.ER_TINY_RENDERER,
                                physicsClientId=self.cid)
        depth = np.reshape(img[3], (n, n)).astype(np.float64)
        seg = np.reshape(img[4], (n, n))
        X = np.c_[self._xn, self._yn, 2 * depth.ravel() - 1, np.ones(depth.size)] @ self.inv.T
        P = (X[:, :3] / X[:, 3:4]).reshape(n, n, 3)
        return P, seg

    def calibrate(self, hide: list[int]):
        """背景高度圖：暫時把 hide 中的物體移到視野外後拍攝。"""
        saved = [pb.getBasePositionAndOrientation(b, physicsClientId=self.cid) for b in hide]
        for b in hide:
            pb.resetBasePositionAndOrientation(b, [0, 0, -5.0], [0, 0, 0, 1], physicsClientId=self.cid)
        self.bg = self.capture()[0][..., 2]
        for b, (p, q) in zip(hide, saved, strict=True):
            pb.resetBasePositionAndOrientation(b, p, q, physicsClientId=self.cid)

    def locate(self, robot_id: int, min_px: int = 60):
        """最大前景團塊（高出背景 6 mm、非機器人像素）的頂面中心 xy 與頂面高度；找不到 → None。"""
        P, seg = self.capture()
        base = self.bg if self.bg is not None else TABLE_TOP
        fg = (P[..., 2] > base + 0.006) & ((seg & ((1 << 24) - 1)) != robot_id) & (seg >= 0)
        lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
        if n == 0:
            return None
        sizes = ndimage.sum(fg, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < min_px:
            return None
        pts = P[lab == k]
        zt = np.percentile(pts[:, 2], 98)
        top = pts[pts[:, 2] >= zt - 0.004]
        return {"xy": top[:, :2].mean(axis=0), "z_top": float(zt), "n_px": int(sizes[k - 1])}


# ---------------------------------------------------------------------- 觀測器
class MomentumObserver:
    """離散廣義動量觀測器（半隱式；arm 6 軸列、含 2 指自由度的 8 自由度模型）。"""

    def __init__(self, env, K_O: float):
        self.env, self.K_O, self.dt = env, float(K_O), float(env.dt)
        self.reset()

    def reset(self):
        self.p_hat = None
        self.M_prev = None
        self.r = np.zeros(6)

    def update(self, q8, qd8, tau6) -> np.ndarray:
        e = self.env
        M = np.asarray(pb.calculateMassMatrix(e.body, list(q8), physicsClientId=e.cid))
        if e.pbr.rotor is not None:  # F011：動量含轉子項 (M + diag D) q̇
            M[:6, :6] += np.diag(e.pbr.rotor.D)
        n = np.asarray(pb.calculateInverseDynamics(e.body, list(q8), list(qd8), [0.0] * 8,
                                                   physicsClientId=e.cid))[:6]
        p = M[:6] @ qd8
        if self.p_hat is None:
            self.p_hat, self.M_prev = p.copy(), M
        Mdot_qd = ((M - self.M_prev)[:6] @ qd8) / self.dt
        self.r = self.K_O * (p - self.p_hat)
        self.p_hat = self.p_hat + self.dt * (tau6 + Mdot_qd - n + self.r)
        self.M_prev = M
        return self.r


# ---------------------------------------------------------------------- 監測器
@dataclass
class Alarm:
    kind: str
    t: float
    info: dict = field(default_factory=dict)


class FailureMonitor:
    """線上偵測器組（只讀感測器）。安裝後包住 env.pbr.apply_torques（逐子步取得送出的 τ 與狀態）。"""

    def __init__(self, env, cfg: DetectorConfig | None = None, sensors: SensorModel | None = None,
                 camera: bool = True):
        self.env = env
        self.cfg = cfg or DetectorConfig()
        self.sm = sensors or SensorModel()
        self.th = np.asarray(self.cfg.th if self.cfg.th is not None else TH_DEFAULT, float)
        self.obs = MomentumObserver(env, self.cfg.K_O)
        self.cam = None
        if camera:
            self.cam = TopCamera(env.cid)
            env.pbr.set_state(park_q(env), np.zeros(6))
            self.cam.calibrate([env.obj])
        self._orig = env.pbr.apply_torques
        env.pbr.apply_torques = self._apply
        self.rng = np.random.default_rng(0)
        self.record = False
        self.tap = None  # T605：只讀訊號記錄器（`learndetect.SignalTap`）；None 時行為不變
        self.reset(0)

    def detach(self):
        self.env.pbr.apply_torques = self._orig

    def reset(self, seed: int):
        self.rng = np.random.default_rng([int(seed), 2081])
        self.obs.reset()
        self.t = 0.0
        self.alarms: list[Alarm] = []
        self.fired: set = set()
        self.grip = 0.0
        self.t_close = None
        self.state = "free"  # free / closing / holding / released
        self.w_ref = None
        self.z_close = None
        self.n_load = 0
        self.n_col = 0
        self.n_sat = 0
        self.max_rc = np.zeros(6)  # 標稱校正用：max |r − τ_pay|
        self._win: list = []
        self._lwin: list = []
        self._vz = None
        self.az_f = 0.0
        self.t_col_last = -np.inf
        self.rho_col = 0.0  # ROC 統計
        self.rho_load = -np.inf
        self.sat_run = 0.0
        self.w_dec: list = []  # 抓取判定時的開口
        self.dw_min = np.inf  # 持握中 min(w − w_ref)
        self.trace: list = []
        self.cam_result = None
        self.w_now = None  # 本控制步量到的指開口（閉合判定或持握中才量）
        self.load_now = -np.inf  # 本子步的負載消失統計量 min_{T_load} Δ（有更新時）

    # ------------------------------------------------------------ 感測器
    def width(self) -> float:
        s = float(np.mean(self.env.g.finger_pos()))
        return W_OPEN - 2 * s + float(self.rng.normal(0.0, self.sm.sigma_w))

    def _alarm(self, kind, **info):
        if kind not in self.fired:
            self.fired.add(kind)
            self.alarms.append(Alarm(kind, self.t, info))

    def _payload_tau(self, q6, J=None, R=None) -> np.ndarray:
        """持握時已知負載（任務規格 m）的關節力矩 τ_pay = Jᵀ [F; r × F]（F 作用於 TCP）。"""
        e = self.env
        J = e.robot.jacobian(q6) if J is None else J
        R = e.robot.fk(q6)[:3, :3] if R is None else R
        r = R @ T_TCP[:3, 3]
        F = np.array([0.0, 0.0, -self.cfg.m_obj * G])
        return J.T @ np.concatenate([F, cross(r, F)])

    def wrench(self, q6, r6, J=None) -> np.ndarray:
        """末端（法蘭）外力旋量估測 ŵ = J⁻ᵀ r（前 3 項為力，與作用點無關）。"""
        J = self.env.robot.jacobian(q6) if J is None else J
        return np.linalg.lstsq(J.T, r6, rcond=None)[0]

    # ------------------------------------------------------------ 逐子步
    def _apply(self, tau):
        e, c = self.env, self.cfg
        tau = np.asarray(tau, float)
        js = pb.getJointStates(e.body, [*e.pbr.joints, *FINGER_LINKS], physicsClientId=e.cid)
        q8 = np.array([s[0] for s in js])
        qd8 = np.array([s[1] for s in js])
        qd8[:6] += self.rng.normal(0.0, self.sm.sigma_qd, 6)
        tmax = np.asarray(e.robot.tau_max, float)
        tau_m = tau + self.rng.normal(0.0, self.sm.sigma_tau, 6) * tmax
        r = self.obs.update(q8, qd8, tau_m)
        holding = self.state == "holding"
        q6 = q8[:6]
        J, T = e.robot.jacobian(q6), e.robot.fk(q6)
        R = T[:3, :3]
        self.load_now = -np.inf
        rc = r - (self._payload_tau(q6, J, R) if holding else 0.0)
        self.max_rc = np.maximum(self.max_rc, np.abs(rc))
        # 碰撞（另記 ρ = max_t min_{n_db 視窗} max_i |rc_i|/th_i：門檻乘 s 時「報警 ⇔ ρ > s」，供 ROC）
        self._win.append(float(np.max(np.abs(rc) / self.th)))
        if len(self._win) > c.n_db:
            self._win.pop(0)
        if len(self._win) == c.n_db:
            self.rho_col = max(self.rho_col, min(self._win))
        if np.any(np.abs(rc) > self.th):
            self.t_col_last = self.t
            self.n_col += 1
            if self.n_col >= c.n_db:
                i = int(np.argmax(np.abs(rc) / self.th))
                self._alarm("collision", joint=i, r=float(rc[i]))
        else:
            self.n_col = 0
        # 飽和（驅動器電流限制旗標；控制器送出的 τ 已截在 ±τ_max）
        if np.any(np.abs(tau) >= tmax * (1 - 1e-9)):
            self.n_sat += 1
            self.sat_run = max(self.sat_run, self.n_sat * e.dt)
            if self.n_sat * e.dt >= c.T_sat - 1e-12:
                self._alarm("saturation", joint=int(np.argmax(np.abs(tau) / tmax)))
        else:
            self.n_sat = 0
        # 負載消失（滑落 b）：負載動態模型 F_z,exp = −m (g + a_z)，a_z 為 TCP 垂直加速度
        # （編碼器 J q̇ 差分），以與觀測器相同的一階低通（K_O）濾波使兩者相位一致；
        # 失配 Δ = F̂_z − F_z,exp > ½ m g（一半以上重量消失）持續 T_load → 滑落。
        # 殘差超過碰撞門檻後 T_blank 內不判（外力污染 F̂）。
        vz = float(J[2] @ qd8[:6] + cross(J[3:] @ qd8[:6], R @ T_TCP[:3, 3])[2])
        if self._vz is not None:
            self.az_f += c.K_O * e.dt * ((vz - self._vz) / e.dt - self.az_f)
        self._vz = vz
        if holding and self.z_close is not None and self.t - self.t_col_last > c.T_blank:
            z = T[2, 3]
            if z - self.z_close >= c.lift_arm:
                Fz = self.wrench(q6, r, J)[2]
                dlt = (Fz + c.m_obj * (G + self.az_f)) / (c.m_obj * G)
                self._lwin.append(dlt)
                n = max(int(round(c.T_load / e.dt)), 1)
                if len(self._lwin) > n:
                    self._lwin.pop(0)
                if len(self._lwin) == n:
                    self.load_now = min(self._lwin)
                    self.rho_load = max(self.rho_load, self.load_now)
                self.n_load = self.n_load + 1 if dlt > 0.5 else 0
                if self.n_load * e.dt >= c.T_load - 1e-12:
                    self._alarm("slip", via="load", dlt=float(dlt))
            else:
                self._lwin = []
        if self.record:
            self.trace.append((self.t, *r, *rc))
        if self.tap is not None:
            self.tap.substep(self, js, qd8, tau_m, tau, r, rc, J, T, vz)
        self.t += e.dt
        return self._orig(tau)

    # ------------------------------------------------------------ 逐控制步（夾爪邏輯）
    def post_step(self):
        e, c = self.env, self.cfg
        g = e.grip_cmd
        self.w_now = None
        if g > 0 and self.grip == 0:
            self.state, self.t_close = "closing", self.t
            self.z_close = None
        elif g == 0 and self.grip > 0:
            self.state = "released" if self.state == "holding" else "free"
        self.grip = g
        if self.state == "closing" and self.t - self.t_close >= c.T_s - 1e-9:
            w = self.w_now = self.width()
            self.w_dec.append(w)
            if w < c.w_obj - c.delta_g:
                self._alarm("grasp", w=w)
                self.state = "free"
            else:
                self.state, self.w_ref, self.n_load = "holding", w, 0
                q, _ = e.pbr.get_state()
                self.z_close = float(e.robot.fk(q)[2, 3])
        elif self.state == "holding":
            w = self.w_now = self.width()
            self.dw_min = min(self.dw_min, w - self.w_ref)
            if w < self.w_ref - c.delta_s:
                self._alarm("slip", via="width", w=w)
        if self.tap is not None:
            self.tap.frame(self)

    # ------------------------------------------------------------ 回合結束：放置驗證
    def final_check(self, q_park=None):
        e, c = self.env, self.cfg
        if self.cam is None or e.grip_cmd > 0:
            return None
        if q_park is not None:
            e.pbr.set_state(np.asarray(q_park, float), np.zeros(6))
        loc = self.cam.locate(e.body)
        self.cam_result = loc
        if loc is None:
            self._alarm("offset", found=False)
            return loc
        exy = float(np.linalg.norm(loc["xy"] - e.goal[:2]))
        ez = abs(loc["z_top"] - (TABLE_TOP + e.part.height))
        loc.update(e_xy=exy, e_z=ez)
        if exy > c.tol_xy or ez > c.tol_z:
            self._alarm("offset", e_xy=exy, e_z=ez)
        return loc

    def first(self, kind):
        return next((a for a in self.alarms if a.kind == kind), None)


# ---------------------------------------------------------------------- 真值
class GroundTruth:
    """模擬真值事件（逐子步讀接觸與物件位姿；只用於評分）。"""

    def __init__(self, env, cfg: DetectorConfig, e_sat: float = 0.05):
        self.env, self.cfg, self.e_sat = env, cfg, e_sat
        self.obstacles: list[int] = []
        self.reset()

    def reset(self):
        self.t = 0.0
        self.events: dict = {}
        self.grip = 0.0
        self.t_close = None
        self.hold_off = None
        self.max_track = 0.0
        self.n_grasp = 0
        self.n_one = 0
        self.held_once = False
        self.n_press = 0

    def _ev(self, kind, **info):
        if kind not in self.events:
            self.events[kind] = {"t": self.t, **info}

    def _rel(self):
        e = self.env
        po, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=e.cid)
        p, _, R = e.tcp()
        return R.T @ (np.array(po) - p)

    def substep(self, env):
        e = self.env
        self.t += e.dt
        cid = e.cid
        for other in (e.table, e.pbr.plane, *self.obstacles):
            for cp in pb.getContactPoints(e.body, other, physicsClientId=cid):
                if cp[9] > 1.0:
                    self._ev("collision", what="env", link=int(cp[3]), F=float(cp[9]))
                    break
        # 壓到物件頂/底面（法向近垂直；正常夾持的指墊接觸法向為水平）
        cs = pb.getContactPoints(e.body, e.obj, physicsClientId=cid)
        f = sum(cp[9] for cp in cs if abs(cp[7][2]) > 0.7)
        if f > 5.0:
            self._ev("collision", what="object_top", F=float(f))
        # 夾著（或指墊接觸）物件把它壓向台面 > 10 N（≈ 5 倍重量；靜置只有 m g ≈ 2 N）
        # （持續 ≥ 10 ms；指墊撞上物件瞬間接觸求解器有單一子步 30–40 N 的尖峰，不算）
        fp = 0.0
        if cs and e.grip_cmd > 0:
            fp = sum(cp[9] for cp in pb.getContactPoints(e.obj, e.table, physicsClientId=cid))
        self.n_press = self.n_press + 1 if fp > 10.0 else 0
        if self.n_press >= 5:
            self._ev("collision", what="press", F=float(fp))
        # 次要旗標（不列入 collision 真值，用來拆解誤報）：夾爪張開且尚未夾持時推到物件側面 > 2 N，
        # 或偏心閉合時只有單指墊接觸 > 20 N 持續 ≥ 10 ms（物件被單指推著在台面滑/卡）
        if cs:
            F = sum(cp[9] for cp in cs)
            links = {cp[3] for cp in cs}
            if e.grip_cmd == 0 and not self.held_once and F > 2.0:
                self._ev("obj_contact", what="open_push", F=float(F))
            one = e.grip_cmd > 0 and len(links & set(FINGER_LINKS)) == 1 and F > 20.0
            self.n_one = self.n_one + 1 if one else 0
            if self.n_one >= 5:
                self._ev("obj_contact", what="one_pad", F=float(F))
        else:
            self.n_one = 0
        # 夾持中的物件撞到障礙物（力經物件傳到手臂）
        for ob in self.obstacles:
            f = sum(cp[9] for cp in pb.getContactPoints(e.obj, ob, physicsClientId=cid))
            if f > 1.0:
                self._ev("collision", what="carried_obj", F=float(f))
        if self.hold_off is not None and e.grip_cmd > 0:
            if np.linalg.norm(self._rel() - self.hold_off) > 0.005:
                self._ev("slip")

    def post_step(self, tau_ratio_any_sat: bool):
        e, c = self.env, self.cfg
        g = e.grip_cmd
        if g > 0 and self.grip == 0:
            self.t_close = self.t
        elif g == 0:
            self.t_close, self.hold_off = None, None
        self.grip = g
        if self.t_close is not None and self.t - self.t_close >= c.T_s - 1e-9:
            fc = e.finger_contacts()
            ok = all(f > 0.5 for f in fc)
            self.n_grasp += 1
            if not ok:
                self._ev("grasp", fc=[float(x) for x in fc])
            else:
                self.hold_off = self._rel()
                self.held_once = True
            self.t_close = None
        q, _ = e.pbr.get_state()
        track = float(np.max(np.abs(e.q_ref - q)))
        if tau_ratio_any_sat and track > self.e_sat:
            self._ev("saturation", track=track)
        self.max_track = max(self.max_track, track)

    def final(self, info: dict):
        e = self.env
        # 「在手中」以夾爪指令為準（T208c 修正，QA 2026-12-04）：張爪但物件仍貼著指墊（卡在指間/靠在指上）
        # 不是受控持握，未達目標即記 offset（原定義把它當在手中，造成 T208b 偏移「誤報」38/48 次）。
        in_hand = e.grip_cmd > 0
        if not in_hand and not info.get("at_goal", False):
            self._ev("offset", e_xy=float(info.get("e_xy", np.nan)), e_z=float(info.get("e_z", np.nan)))


# ---------------------------------------------------------------------- 故障注入
class Fault:
    """單一故障（level 由 rng 在每回合抽樣）。"""

    def __init__(self, env, kind: str):
        if kind not in FAULTS:
            raise ValueError(kind)
        self.env, self.kind = env, kind
        self.tau0 = np.array(env.robot.tau_max, float)
        self._obs = env._obs
        self.bias = np.zeros(3)
        if kind == "perception":
            env._obs = self._biased_obs
        self.obstacle = None
        self.rng = np.random.default_rng(0)
        self.stats: dict = {}

    def _biased_obs(self, m):
        m2 = dict(m)
        m2["po"] = m["po"] + self.bias
        m2["d"] = float(np.linalg.norm(m2["po"] - m["p"]))
        return self._obs(m2)

    def on_reset(self, seed: int, gt: GroundTruth):
        e = self.env
        self.rng = np.random.default_rng([int(seed), 208])
        self.stats = {"fault": self.kind, "fired": False}
        e.robot.tau_max = self.tau0.copy()
        if self.obstacle is not None:
            pb.removeBody(self.obstacle, physicsClientId=e.cid)
            self.obstacle = None
        gt.obstacles = []
        self.bias = np.zeros(3)
        k = self.kind
        if k == "perception":
            d, phi = self.rng.uniform(0.01, 0.04), self.rng.uniform(0, 2 * np.pi)
            self.bias = np.array([d * np.cos(phi), d * np.sin(phi), 0.0])
            self.stats.update(level=float(d), fired=True)
        elif k == "torque":
            s = self.rng.uniform(0.15, 0.6)
            e.robot.tau_max = self.tau0 * s
            self.stats.update(level=float(s), fired=True)
        elif k == "obstacle":
            h = self.rng.uniform(0.02, 0.16)
            mid = 0.5 * (e.obj_xy0 + e.goal[:2])
            he = [0.0175, 0.0175, h / 2]
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=he, physicsClientId=e.cid)
            vis = pb.createVisualShape(pb.GEOM_BOX, halfExtents=he, rgbaColor=[0.85, 0.2, 0.15, 1],
                                       physicsClientId=e.cid)
            self.obstacle = pb.createMultiBody(0, col, vis, [mid[0], mid[1], TABLE_TOP + h / 2],
                                               physicsClientId=e.cid)
            gt.obstacles = [self.obstacle]
            self.stats.update(level=float(h), fired=True)
        elif k == "slip":
            self.stats["level"] = float(np.exp(self.rng.uniform(np.log(0.3), np.log(5.0))))
        elif k == "bump":
            self.stats["level"] = float(self.rng.uniform(0.0, 0.04))
            self.phi = self.rng.uniform(0, 2 * np.pi)
            self._rel_z = None

    def policy_view(self, policy):
        if self.kind != "perception":
            return policy
        fault = self

        class _View:
            def reset(self):
                policy.reset()

            def __call__(self, obs):
                e = fault.env
                true = e.last
                m = dict(true)
                m["po"] = true["po"] + fault.bias
                e.last = m
                try:
                    return policy(obs)
                finally:
                    e.last = true

        return _View()

    def post_step(self, gt: GroundTruth):
        e, k = self.env, self.kind
        if self.stats["fired"]:
            return
        if k == "slip" and gt.hold_off is not None:
            po = pb.getBasePositionAndOrientation(e.obj, physicsClientId=e.cid)[0]
            if po[2] - e.z_obj0 >= 0.02:
                # 夾持力下降（氣壓/電流限制故障）：指馬達力上限改為 F_low（指令仍為閉合）
                e.g.close(self.stats["level"])
                self.stats.update(fired=True, t=gt.t)
        elif k == "bump":
            held_before = self.stats.get("held", False) or gt.hold_off is not None
            self.stats["held"] = held_before
            if held_before and e.grip_cmd == 0:
                p = e.last["p"]
                if self._rel_z is None:
                    self._rel_z = float(p[2])
                elif p[2] - self._rel_z >= 0.02:
                    po, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=e.cid)
                    d = self.stats["level"]
                    xy = np.array(po[:2]) + d * np.array([np.cos(self.phi), np.sin(self.phi)])
                    pb.resetBasePositionAndOrientation(e.obj, [xy[0], xy[1], po[2]], qo,
                                                       physicsClientId=e.cid)
                    pb.resetBaseVelocity(e.obj, [0, 0, 0], [0, 0, 0], physicsClientId=e.cid)
                    self.stats.update(fired=True, t=gt.t)

    def close(self):
        e = self.env
        e.robot.tau_max = self.tau0.copy()
        e._obs = self._obs
        if self.obstacle is not None:
            pb.removeBody(self.obstacle, physicsClientId=e.cid)
            self.obstacle = None


# ---------------------------------------------------------------------- 回合
def park_q(env) -> np.ndarray:
    """觀測姿態：home 姿態繞基座轉 180°（手臂移出台面上方，不遮擋俯視相機）。"""
    q = np.array(env.q_home, float)
    q[0] += np.pi
    return q


def run_detect_episode(env, policy, seed: int, fault: Fault, mon: FailureMonitor, gt: GroundTruth,
                       record: bool = False, on_step=None) -> dict:
    obs, info = env.reset(seed=seed)
    fault.on_reset(seed, gt)
    if fault.kind == "perception":
        obs = env._obs(env.last)
    mon.reset(seed)
    mon.record = record
    gt.reset()
    pol = fault.policy_view(policy)
    pol.reset()
    prev_cb = env.substep_cb
    env.substep_cb = gt.substep
    try:
        for _ in range(env.max_steps):
            obs, _, term, trunc, info = env.step(pol(obs))
            mon.post_step()
            gt.post_step(bool(info["tau_ratio"] >= 1 - 1e-9))
            fault.post_step(gt)
            if on_step is not None:
                on_step(env, mon, gt)
            if term or trunc:
                break
        gt.final(info)
        xy_true = list(pb.getBasePositionAndOrientation(env.obj, physicsClientId=env.cid)[0][:2])
        mon.final_check(park_q(env))
    finally:
        env.substep_cb = prev_cb
    gt_ev = {k: gt.events.get(k) for k in KINDS}
    al = {k: (mon.first(k).t if mon.first(k) else None) for k in KINDS}
    out = {
        "seed": int(seed), "fault": fault.kind, "level": fault.stats.get("level"),
        "fault_fired": bool(fault.stats.get("fired")), "t_fault": fault.stats.get("t"),
        "success": bool(info.get("success", False)), "collision_env": bool(info.get("collision", False)),
        "gt": {k: (v is not None) for k, v in gt_ev.items()},
        "t_gt": {k: (v["t"] if v else None) for k, v in gt_ev.items()},
        "alarm": {k: (v is not None) for k, v in al.items()},
        "obj_contact": gt.events.get("obj_contact"),
        "t_alarm": al,
        "alarm_info": {a.kind: a.info for a in mon.alarms},
        "max_rc": mon.max_rc.tolist(), "rho_col": mon.rho_col, "rho_load": float(mon.rho_load),
        "sat_run": mon.sat_run, "w_dec": mon.w_dec, "dw_min": float(mon.dw_min),
        "max_track": gt.max_track, "n_grasp": gt.n_grasp,
        "e_xy": float(info.get("e_xy", np.nan)), "xy_true": xy_true, "goal": env.goal[:2].tolist(),
        "cam": None if mon.cam_result is None else {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                     for k, v in mon.cam_result.items()},
    }
    if record:
        out["trace"] = mon.trace
    return out


# ---------------------------------------------------------------------- 評分
def confusion(res: list[dict], kind: str) -> dict:
    tp = sum(r["gt"][kind] and r["alarm"][kind] for r in res)
    fn = sum(r["gt"][kind] and not r["alarm"][kind] for r in res)
    fp = sum((not r["gt"][kind]) and r["alarm"][kind] for r in res)
    tn = sum((not r["gt"][kind]) and not r["alarm"][kind] for r in res)
    delays = [r["t_alarm"][kind] - r["t_gt"][kind] for r in res if r["gt"][kind] and r["alarm"][kind]]
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "miss_rate": fn / (tp + fn) if tp + fn else None,
            "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
            "delay": delays}


__all__ = ["Alarm", "DetectorConfig", "FAULTS", "FailureMonitor", "Fault", "GroundTruth", "KINDS",
           "MomentumObserver", "SensorModel", "TH_DEFAULT", "TopCamera", "calibrate_thresholds", "confusion",
           "mu_min", "observer_delay", "p_alarm_vision", "park_q", "run_detect_episode"]
