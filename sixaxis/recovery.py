"""T208c 恢復策略：偵測（只用感測器）→ 重抓／重新規劃／腳本技能退路／呼叫人員，以 T301 故障注入量化恢復率。

平台：T204 取放 `PlaceEnv`（50 mm、0.2 kg 方塊；20 Hz 策略、2 ms 物理子步、計算力矩內環），回合長度延長為
`MAX_STEPS` = 320 步（16 s，所有方法相同），留時間給重試。

偵測（每控制步，只讀感測器＋策略本來就有的物件位姿觀測；不讀接觸力、不讀故障注入器狀態）：
* 指開口 w = 0.08 − 2 s̄（指編碼器＋N(0, σ_w²)，σ_w = 0.1 mm，同 T208b `SensorModel`）：
  - 閉合 T_s 後 w < w_obj − δ_g → `grasp_miss`（夾空/夾邊；T208b grasp 偵測器）；
  - 閉合 T_s 後 w > w_obj + δ_o → `no_close`（指沒有閉合：致動器無回應，T208b 沒有此類，T301 夾爪故障新增）；
  - 持握中 w < w_ref − δ_s → `slip`（物件離開指間、手指繼續閉合；T208b slip-width）；
  - 持握中 w > w_ref + δ_d → `drop`（夾爪自己張開：失電）；
  - 張開指令 T_s 後 w < w_obj + δ_r → `no_open`（放不開）。
* 手–物一致性（視覺）：持握中 ‖(p_tcp − p_obj) − o₀‖ > e_hand 連續 n_hand 步 → `slip`（物件沒跟著手走）。
* 碰撞（位置誤差法，Haddadin, De Luca & Albu-Schäffer 2017 §III 的最簡形式）：
  搬運中關節追蹤誤差 ‖q_ref − q‖∞ > e_col 連續 n_col 步 → `collision`。計算力矩內環（ω_n = 25 rad/s）在
  無接觸時追蹤誤差只來自模型誤差與夾持負載（標稱 < 0.01 rad），被障礙物擋住時 q 停住而 q_ref 繼續前進
  （每步至多 v_max Δt 換算的關節增量），誤差線性增大。T208b 的動量觀測器偵測更早，但每子步要算 M(q)，
  評估成本約 4 倍；這裡用便宜的位置誤差法（e_col 以標稱回合校正，見報告）。
* 放置驗證：退離後停 n_verify 步，觀測 ‖x̂ − g‖ < tol_v 且 |ẑ − z_rest| < tol_vz 才算完成，否則 `misplaced`。

恢復（`RecoveryPlacePolicy`，T204 腳本 FSM 的超集）：
* 重抓 regrasp：grasp_miss / no_close / slip / drop / misplaced → 張爪、上升到 z_app → 依「目前觀測到的」物件
  位姿重新接近、下降、閉合（物件掉在哪就去哪撿）。
* 重新規劃 replan：collision → 沿搬運反方向退 d_back、搬運高度加 Δh（via-point 抬高）後續搬；
  障礙物高 h 時需要 k* = ⌈(h + c − z_b0)/Δh⌉ 次抬高（z_b0 = 初始搬運時物件底面高度，c = 間隙）。
* 等待重試 wait：no_open → 停在原位持續下張開指令，等待 T_wait；張開後才退離（避免 T301 發現的「夾著物件
  退離到 85 mm 才掉下」隱性失敗）。
* 退路 fallback（`FallbackPolicy`）：RL 主策略出現上述任一警報、或 T_rl 內未完成 → 改由腳本恢復 FSM
  從目前狀態接手（手中有物件且開口正常 → 直接續搬；否則先張爪上升再重抓）。
* 升級 escalate：重抓次數 > N_grasp、重放 > N_place、重新規劃 > N_replan、no_open 超過 T_wait，
  或物件掉出可達範圍 → 安全停止（手中有物件則原地停住並保持夾持，否則張爪上升 10 cm），旗標 `escalated`
  （呼叫人員；不再嘗試）。

重試的理論（報告驗證）：
* 暫態 no_close 故障窗 [t_on, t_end)、判定延遲 T_chk = n_check Δt、指閉合到判定開口所需 t_cl：
  t_close 的閉合失敗 ⇔ t_on ≤ t_close 且 t_end + t_cl > t_close + T_chk（`close_fails`）；重試週期 T_r 下
  需要約 1 + ⌈(D − T_chk + t_cl)/T_r⌉ 次閉合，D 越長越可能用完 N_grasp 而升級。
* 永久性夾持力下降 F_low < F_min = m(g + a_z)/(2μ)（T301 `slip_force_min`）時重抓也抬不起 → 必須升級。
* 鬆爪時物件高於靜置面 h → 自由落體著地速度 v = √(2 g h)（`impact_speed`）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as pb

from . import faults as F
from .gripper import S_MAX
from .rlpick import TABLE_TOP

W_OPEN = 2 * S_MAX
HOLD_PHASES = ("lift", "carry", "lower")
MOTION_PHASES = ("approach", "descend", "abort", "lift", "carry", "lower", "retreat", "backoff")
MAX_STEPS = 320
G = 9.81


@dataclass
class RecoveryConfig:
    w_obj: float = 0.05  # 任務規格：物件寬 [m]
    sigma_w: float = 1e-4  # 指開口量測雜訊 [m]
    n_check: int = 6  # 閉合後第幾步判定（同 T204 FSM n_close = 6：閉合指令後 0.25 s = T_s）
    n_open: int = 5  # 張開後第幾步判定（同 T204 FSM n_open = 5：0.20 s）
    delta_g: float = 0.005  # w < w_obj − δ_g → 夾空
    delta_o: float = 0.008  # w > w_obj + δ_o → 指未閉合
    delta_s: float = 0.003  # w < w_ref − δ_s → 滑落
    delta_d: float = 0.006  # w > w_ref + δ_d → 夾爪自行張開
    delta_r: float = 0.006  # 張開後 w < w_obj + δ_r → 放不開
    e_hand: float = 0.015  # 手–物一致性門檻 [m]
    n_hand: int = 3
    e_col: float = 0.05  # 碰撞：追蹤誤差門檻 [rad]（標稱峰值 ≈ Δq̇_max/(e ω_n) ≈ 0.026 rad 的 ≈ 2 倍）
    n_col: int = 1
    T_stall: float = 4.0  # 看門狗：運動階段超過此時間未收斂 → 視為受阻 [s]
    d_back: float = 0.04  # 碰撞後沿反方向退 [m]
    dh: float = 0.06  # 每次重新規劃抬高搬運高度 [m]
    n_verify: int = 5  # 退離後停幾步再驗證
    tol_v: float = 0.015  # 放置驗證 xy 容差（< PlaceEnv tol_xy 2 cm，留量測裕度）
    tol_vz: float = 0.008
    T_wait: float = 4.0  # no_open 最長等待 [s]
    N_grasp: int = 4  # 最多閉合次數
    N_place: int = 3  # 最多放置次數
    N_replan: int = 4
    T_rl: float = 7.0  # RL 主策略逾時 [s]


# ---------------------------------------------------------------------- 理論
def close_fails(t_close: float, t_on: float, t_end: float | None, T_chk: float, t_cl: float) -> bool:
    """no_close 暫態故障窗 [t_on, t_end) 下，於 t_close 下的閉合指令是否在判定時刻 t_close + T_chk 仍未閉合。
    故障中閉合指令被忽略；故障結束時注入器重新套用當前指令（`_reapply_grip`），指需 t_cl 才閉到判定開口以內：
    失敗 ⇔ t_on ≤ t_close 且 t_end + t_cl > t_close + T_chk（t_end = None 為永久故障）。"""
    if t_close < t_on - 1e-9:
        return False
    if t_end is None:
        return True
    return t_end + t_cl > t_close + T_chk + 1e-9


def raises_needed(h_obst: float, z_b0: float, dh: float, clearance: float = 0.0) -> int:
    """搬運時物件底面高度 z_b0（相對台面）；障礙物高 h：需抬高次數 k* = max(0, ⌈(h + c − z_b0)/Δh⌉)。"""
    return int(max(0, np.ceil((h_obst + clearance - z_b0) / dh - 1e-12)))


def impact_speed(h: float, g: float = G) -> float:
    """自高 h 鬆開自由落體的著地速度 √(2 g h)。"""
    return float(np.sqrt(2 * g * max(h, 0.0)))


# ---------------------------------------------------------------------- 感測
class GripSensor:
    """指開口編碼器（含雜訊，亂數 [seed, 2083]）。"""

    def __init__(self, env, sigma: float):
        self.env, self.sigma = env, sigma
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int):
        self.rng = np.random.default_rng([int(seed), 2083])

    def width(self) -> float:
        s = float(np.mean(self.env.g.finger_pos()))
        return W_OPEN - 2 * s + float(self.rng.normal(0.0, self.sigma))


# ---------------------------------------------------------------------- 恢復 FSM
class RecoveryPlacePolicy:
    """T204 腳本取放 FSM（同參數：kp 4、z_app 8 cm、h_carry 8 cm、h_rel 2 mm）＋偵測與恢復。
    recover=False 時只偵測（記錄事件）不恢復，行為與 `ScriptedPlacePolicy` 相同。"""

    def __init__(self, env, cfg: RecoveryConfig | None = None, recover: bool = True, kp: float = 4.0,
                 z_app: float = 0.08, tol: float = 0.006, h_carry: float = 0.08, h_rel: float = 0.002):
        self.env, self.cfg, self.recover = env, cfg or RecoveryConfig(), recover
        self.kp, self.z_app, self.tol, self.h_carry0, self.h_rel = kp, z_app, tol, h_carry, h_rel
        self.sensor = GripSensor(env, self.cfg.sigma_w)
        self.seed = 0

    # ------------------------------------------------------------ 狀態
    def reset(self):
        self.sensor.reset(self.seed)
        self.phase, self.n = "approach", 0
        self.events: list[dict] = []
        self.n_close = self.n_place = self.n_replan = 0
        self.h_carry = self.h_carry0
        self.z_app_cur = self.z_app
        self.off = np.zeros(3)
        self.w_ref = None
        self.n_hand_bad = self.n_col_bad = 0
        self.escalated = False
        self.reason = None
        self.esc_grip = -1.0
        self.t_closes: list[float] = []
        self.trk_max = 0.0  # 持握中最大追蹤誤差（標稱回合用來檢查 e_col 裕度）
        self.t_wait0 = None
        self.move_dir = np.zeros(2)
        self.trk_free = 0.0
        self._phase_prev, self.t_phase = None, 0.0
        self.after_back, self.back_grip = "lift", 1.0
        self.hold = None
        self.w_last = W_OPEN

    def t(self) -> float:
        return self.env.k * self.env.dt_c

    def _event(self, kind, **info):
        self.events.append({"t": self.t(), "kind": kind, "phase": self.phase, **info})

    def _escalate(self, why, hold_obj: bool = False):
        """安全停止並呼叫人員：手中有物件（hold_obj）→ 原地停住、保持夾持（不在空中放掉）；
        否則張爪、上升 10 cm 讓出工作區後停住。"""
        self._event("escalate", why=why)
        self.escalated, self.reason = True, why
        p = self.env.last["p"]
        self.esc_grip = 1.0 if (hold_obj and self.env.grip_cmd > 0) else -1.0
        if self.esc_grip > 0:
            self.hold = p.copy()
        else:
            self.hold = np.array([p[0], p[1], min(p[2] + 0.10, TABLE_TOP + 0.35)])
        self.phase = "escalated"

    def _regrasp(self, kind, **info):
        """偵測到 kind：恢復 → 張爪上升後重抓；不恢復 → 只記錄。"""
        self._event(kind, **info)
        if not self.recover:
            return False
        if self.n_close >= self.cfg.N_grasp:
            self._escalate(f"{kind}:max_grasp")
        else:
            self.phase = "abort"
        return True

    def takeover(self, trigger: str | None = None):
        """（退路）從目前狀態接手：放不開（no_open）→ 原地等待張開；手中有物件且開口在窗內、與 TCP 相對位置
        合理 → 續搬；否則張爪上升後重抓。"""
        e, c = self.env, self.cfg
        m = e.last
        w = self.sensor.width()
        self.w_last = w
        # 無擾切換（bumpless transfer）：設定點積分器 q_ref 重設為量測位置——RL 壓台面/被擋時 q_ref 可能已
        # 偏離實際位置（每步最多 e_max = 0.3 rad），不重設則接手瞬間產生大追蹤誤差與衝擊（也會誤觸碰撞偵測）
        q, _ = e.pbr.get_state()
        e.q_ref = q.copy()
        held = (e.grip_cmd > 0 and c.w_obj - c.delta_g <= w <= c.w_obj + c.delta_o
                and np.linalg.norm(m["p"] - m["po"]) < 0.03)
        self.n_close = 1 if e.grip_cmd > 0 else 0
        if trigger == "no_open":  # 指卡在物件上：不可上升（會把物件帶走再掉下），原地等待
            self.phase, self.n = "open", c.n_open
            self.t_wait0 = self.t()
            self.n_place = 1
            self._event("takeover", held=True)
            return
        if held:
            self.w_ref, self.off = w, m["p"] - m["po"]
            self.phase = "lift"
        else:
            self.phase = "abort"
        self._event("takeover", held=bool(held))

    # ------------------------------------------------------------ 監測（持握中）
    def _monitor_hold(self, m) -> bool:
        """回傳 True 表示偵測到異常並已切換階段。"""
        c = self.cfg
        w = self.w_last
        if w < self.w_ref - c.delta_s:
            return self._regrasp("slip", via="width", w=w)
        if w > self.w_ref + c.delta_d:
            return self._regrasp("drop", w=w)
        err = np.linalg.norm((m["p"] - m["po"]) - self.off)
        self.n_hand_bad = self.n_hand_bad + 1 if err > c.e_hand else 0
        if self.n_hand_bad >= c.n_hand:
            self.n_hand_bad = 0
            return self._regrasp("slip", via="vision", err=float(err))
        return False

    def _monitor_motion(self, m) -> bool:
        """運動階段：追蹤誤差碰撞偵測＋看門狗。受阻 → 沿運動反方向退 d_back、上升 2 cm，
        持握中抬高搬運高度 Δh、空手接近中抬高接近高度 Δh（via-point 重新規劃），再續行/重新接近。"""
        c, e = self.cfg, self.env
        q, _ = e.pbr.get_state()
        trk = float(np.max(np.abs(e.q_ref - q)))
        holding = self.phase in HOLD_PHASES or (self.phase == "backoff" and self.back_grip > 0)
        if holding:
            self.trk_max = max(self.trk_max, trk)
        else:
            self.trk_free = max(self.trk_free, trk)
        self.n_col_bad = self.n_col_bad + 1 if trk > c.e_col else 0
        kind = None
        if self.n_col_bad >= c.n_col:
            kind, info = "collision", {"trk": trk}
        elif self.t() - self.t_phase > c.T_stall:
            kind, info = "stall", {"dt": self.t() - self.t_phase}
        if kind is None:
            return False
        self.n_col_bad = 0
        # 反應：停止（設定點重設為量測位置，Haddadin et al. 2017 的 stop 反應）再退離——
        # 被擋住時 q_ref 已超前（每步至多 e_max），不重設則退離時仍有大追蹤誤差與接觸力
        e.q_ref = q.copy()
        self._event(kind, **info)
        if not self.recover:
            self.t_phase = self.t()
            return False
        if self.n_replan >= c.N_replan:
            self._escalate(f"{kind}:max_replan", hold_obj=holding)
            return True
        self.n_replan += 1
        d = self.move_dir
        self.back = np.array([*(m["p"][:2] - c.d_back * d), m["p"][2] + 0.02])
        if holding:
            self.h_carry += c.dh
            self.after_back, self.back_grip = "lift", 1.0
        else:
            if self.phase in ("approach", "abort"):
                self.z_app_cur += c.dh
            self.after_back, self.back_grip = "abort", -1.0
        self.phase = "backoff"
        return True

    # ------------------------------------------------------------ 主迴圈
    def __call__(self, obs):
        e, c = self.env, self.cfg
        m = e.last
        p, po, g = m["p"], m["po"], e.goal
        self.w_last = self.sensor.width()
        grip = -1.0
        tgt = p.copy()
        if self.phase != self._phase_prev:
            self._phase_prev, self.t_phase = self.phase, self.t()
        if self.phase in ("lift", "carry", "lower"):
            self._monitor_hold(m)
        if self.phase in MOTION_PHASES:
            self._monitor_motion(m)
        if self.recover and self.phase != "escalated" and po[2] < TABLE_TOP - 0.01:
            self._escalate("object_lost")
        ph = self.phase
        if ph == "escalated":
            tgt = self.hold
        if ph == "backoff":  # 受阻後退離，再續搬（lift）或重新接近（abort）
            grip = self.back_grip
            tgt = self.back
            if np.linalg.norm(tgt - p) < 2 * self.tol:
                self.phase = ph = self.after_back
        if ph == "abort":  # 張爪、上升（至少到物件上方 z_app）
            tgt = np.array([p[0], p[1], max(p[2], po[2] + self.z_app_cur)])
            if abs(tgt[2] - p[2]) < 2 * self.tol:
                self.phase = ph = "approach"
        if ph == "approach":
            tgt = po + [0, 0, self.z_app_cur]
            if np.linalg.norm(tgt - p) < 2 * self.tol:
                self.phase = ph = "descend"
        if ph == "descend":
            tgt = po.copy()
            if np.linalg.norm(tgt - p) < self.tol:
                self.phase, self.n = "close", 0
                ph = "close"
                self.n_close += 1
                self.t_closes.append(self.t())
        if ph == "close":
            tgt, grip = p.copy(), 1.0
            self.n += 1
            if self.n >= c.n_check:
                w = self.w_last
                if w < c.w_obj - c.delta_g:
                    if not self._regrasp("grasp_miss", w=w):
                        self.phase, self.off, self.w_ref = "lift", p - po, w
                elif w > c.w_obj + c.delta_o:
                    if not self._regrasp("no_close", w=w):
                        self.phase, self.off, self.w_ref = "lift", p - po, w
                else:
                    self.phase, self.off, self.w_ref = "lift", p - po, w
                    self.n_hand_bad = self.n_col_bad = 0
                if self.phase == "lift":
                    grip = 1.0
                    tgt = np.array([*p[:2], e.z_obj0 + self.h_carry])
            ph = self.phase
        if ph == "lift":
            grip = 1.0
            tgt = np.array([*p[:2], e.z_obj0 + self.h_carry])
            if abs(tgt[2] - p[2]) < 2 * self.tol:
                self.phase = ph = "carry"
        if ph == "carry":
            grip = 1.0
            tgt = np.array([*(g[:2] + self.off[:2]), e.z_obj0 + self.h_carry])
            if np.linalg.norm(tgt - p) < self.tol:
                self.phase = ph = "lower"
        if ph == "lower":
            grip = 1.0
            tgt = np.array([*(g[:2] + self.off[:2]), e.z_obj0 + self.h_rel + self.off[2]])
            if np.linalg.norm(tgt - p) < 0.5 * self.tol:
                self.phase, self.n = "open", 0
                self.n_place += 1
                ph = "open"
        if ph == "open":
            tgt = p.copy()
            self.n += 1
            if self.n >= c.n_open:
                if self.w_last < c.w_obj + c.delta_r:
                    if self.t_wait0 is None:
                        self._event("no_open", w=self.w_last)
                        self.t_wait0 = self.t()
                    if not self.recover:
                        self.phase, self.ret = "retreat", p.copy()
                    elif self.t() - self.t_wait0 > c.T_wait:
                        self._escalate("no_open:timeout")
                else:
                    if self.t_wait0 is not None:
                        self._event("opened", waited=self.t() - self.t_wait0)
                        self.t_wait0 = None
                    self.phase, self.ret, self.n = "retreat", p.copy(), 0
            ph = self.phase
        if ph == "retreat":
            tgt = self.ret + [0, 0, self.z_app]
            if np.linalg.norm(tgt - p) < 2 * self.tol:
                self.phase, self.n = "verify", 0
                ph = "verify"
        if ph == "verify":
            tgt = self.ret + [0, 0, self.z_app]
            self.n += 1
            if self.n >= c.n_verify:
                exy = float(np.linalg.norm(po[:2] - g[:2]))
                ez = float(abs(po[2] - e.z_obj0))
                if exy < c.tol_v and ez < c.tol_vz:
                    self.phase = "done"
                    self._event("verified", e_xy=exy)
                else:
                    self._event("misplaced", e_xy=exy, e_z=ez)
                    if not self.recover:
                        self.phase = "done"
                    elif self.n_place >= c.N_place:
                        self._escalate("misplaced:max_place")
                    else:
                        self.phase = "approach"
        if self.phase == "done":
            tgt = self.ret + [0, 0, self.z_app]
        if self.phase == "escalated":
            tgt, grip = self.hold, self.esc_grip
        v = self.kp * (tgt - p)
        nv = np.linalg.norm(v)
        if nv > e.v_max:
            v *= e.v_max / nv
        if np.linalg.norm(v[:2]) > 1e-3:
            self.move_dir = v[:2] / np.linalg.norm(v[:2])
        return np.array([*np.clip(v / e.v_max, -1, 1), grip])


# ---------------------------------------------------------------------- RL ＋ 腳本退路
class FallbackPolicy:
    """RL 主策略＋監督器：同一組感測偵測；任一警報或逾時 T_rl → 腳本恢復 FSM 從目前狀態接手
    （不再交回 RL）。"""

    def __init__(self, env, rl, cfg: RecoveryConfig | None = None):
        self.env, self.rl = env, rl
        self.cfg = cfg or RecoveryConfig()
        self.rec = RecoveryPlacePolicy(env, self.cfg)
        self.sensor = self.rec.sensor
        self.seed = 0

    def reset(self):
        self.rec.seed = self.seed
        self.rl.reset()
        self.rec.reset()
        self.fallback = False
        self.t_fallback = None
        self.trigger = None
        self.grip = 0.0
        self.n = 0
        self.state = "free"  # free / closing / holding / opening / released
        self.w_ref = None
        self.off = None
        self.n_hand_bad = 0
        self.n_bad_place = 0
        self.events: list[dict] = []

    @property
    def escalated(self):
        return self.rec.escalated

    @property
    def phase(self):
        return self.rec.phase if self.fallback else f"rl:{self.state}"

    def _alarm(self, kind, **info):
        t = self.env.k * self.env.dt_c
        self.events.append({"t": t, "kind": kind, "phase": f"rl:{self.state}", **info})
        self.fallback, self.t_fallback, self.trigger = True, t, kind
        self.rec.takeover(kind)

    def _supervise(self):
        e, c = self.env, self.cfg
        m = e.last
        w = self.sensor.width()
        g = e.grip_cmd
        t = e.k * e.dt_c
        if g > 0 and self.grip == 0:
            self.state, self.n = "closing", 0
        elif g == 0 and self.grip > 0:
            self.state, self.n = ("opening" if self.state == "holding" else "free"), 0
        self.grip = g
        self.n += 1
        if self.state == "closing" and self.n >= c.n_check:
            if w < c.w_obj - c.delta_g:
                return self._alarm("grasp_miss", w=w)
            if w > c.w_obj + c.delta_o:
                return self._alarm("no_close", w=w)
            self.state, self.w_ref, self.off = "holding", w, m["p"] - m["po"]
            self.n_hand_bad = 0
        elif self.state == "holding":
            if w < self.w_ref - c.delta_s:
                return self._alarm("slip", via="width", w=w)
            if w > self.w_ref + c.delta_d:
                return self._alarm("drop", w=w)
            err = np.linalg.norm((m["p"] - m["po"]) - self.off)
            self.n_hand_bad = self.n_hand_bad + 1 if err > c.e_hand else 0
            if self.n_hand_bad >= c.n_hand:
                return self._alarm("slip", via="vision", err=float(err))
        elif self.state == "opening" and self.n >= c.n_open:
            if w < c.w_obj + c.delta_r:
                return self._alarm("no_open", w=w)
            self.state = "released"
        if self.state == "released":
            exy = float(np.linalg.norm(m["po"][:2] - e.goal[:2]))
            ez = float(abs(m["po"][2] - e.z_obj0))
            away = m["p"][2] - m["po"][2] > 0.05
            bad = away and (exy >= c.tol_v or ez >= c.tol_vz)
            self.n_bad_place = self.n_bad_place + 1 if bad else 0
            if self.n_bad_place >= 10:
                return self._alarm("misplaced", e_xy=exy)
        if t >= c.T_rl:
            done = (self.state == "released" and np.linalg.norm(m["po"][:2] - e.goal[:2]) < c.tol_v
                    and abs(m["po"][2] - e.z_obj0) < c.tol_vz)
            if not done:
                return self._alarm("timeout")
        return None

    def __call__(self, obs):
        if not self.fallback:
            self._supervise()
        if self.fallback:
            return self.rec(obs)
        return np.asarray(self.rl(obs), float)


# ---------------------------------------------------------------------- 回合
def _obstacle_force(env, bodies) -> float:
    f = 0.0
    for b in bodies:
        for other in (env.body, env.obj):
            f += sum(cp[9] for cp in pb.getContactPoints(other, b, physicsClientId=env.cid))
    return f


def run_recovery_episode(env, policy, seed: int, specs=(), record: bool = False, frames: bool = False,
                         frame_every: int = 2) -> dict:
    """在 T301 故障注入下跑一回合（max_steps = env.max_steps）。回傳成功、事件、升級、恢復時間等。
    policy 可為 ScriptedPlacePolicy / RL / RecoveryPlacePolicy / FallbackPolicy（後兩者有 events）。"""
    inj = F.FaultInjector(env, list(specs))
    if hasattr(policy, "seed"):
        policy.seed = int(seed)
    pol = inj.wrap_policy(policy)
    f_obst = {"max": 0.0, "t": None}
    prev_cb = env.substep_cb

    def cb(en):
        if inj.obstacles:
            f = _obstacle_force(en, inj.obstacles)
            if f > f_obst["max"]:
                f_obst["max"] = f
            if f > 1.0 and f_obst["t"] is None:
                f_obst["t"] = en.k * en.dt_c
        if prev_cb is not None:
            prev_cb(en)

    try:
        obs, info = env.reset(seed=seed)
        pol.reset()
        env.substep_cb = cb
        keys = ("t", "q", "qd", "tau", "tcp", "obj", "w", "phase", "grip", "q_ref")
        log = {k: [] for k in keys} if record else None
        imgs = [env.render()] if frames else None
        succ_hist = []
        held, h_release, t_release = False, [], []
        term = trunc = False
        while not (term or trunc):
            a = np.asarray(pol(obs), float)
            obs, r, term, trunc, info = env.step(a)
            m = env.last
            if m["grasped"]:
                held = True
            elif held and not any(f > 0.0 for f in m["fc"]):
                h_release.append(float(m["h"]))
                t_release.append(env.k * env.dt_c)
                held = False
            succ_hist.append(bool(info["success"]))
            if record:
                q, qd = env.pbr.get_state()
                w = W_OPEN - 2 * float(np.mean(env.g.finger_pos()))
                for k, v in zip(log, (env.k * env.dt_c, q, qd, info["tau"], info["tcp"], info["obj"], w,
                                      getattr(policy, "phase", ""), env.grip_cmd, env.q_ref.copy()),
                                  strict=True):
                    log[k].append(v)
            if frames and env.k % frame_every == 0:
                imgs.append(env.render())
        st = inj.stats()
    finally:
        env.substep_cb = prev_cb
        inj.close()
    # 成功保持起點：最後一段連續 success 的開始時刻
    t_done = None
    if succ_hist and succ_hist[-1]:
        k = len(succ_hist) - 1
        while k > 0 and succ_hist[k - 1]:
            k -= 1
        t_done = (k + 1) * env.dt_c
    events = list(getattr(policy, "events", []))
    if hasattr(policy, "rec") and getattr(policy, "fallback", False):
        events += [ev for ev in policy.rec.events]
    out = {
        "seed": int(seed), "success": bool(info["success"]), "drop": bool(info["drop"]),
        "collision": bool(info["collision"]),
        "tipped": bool(info["tilt"] >= env.tilt_max and not info["drop"]),
        "e_xy_final": float(info["e_xy"]), "t_done": t_done, "steps": int(env.k),
        "escalated": bool(getattr(policy, "escalated", False)),
        "reason": getattr(getattr(policy, "rec", policy), "reason", None),
        "fallback": bool(getattr(policy, "fallback", False)),
        "t_fallback": getattr(policy, "t_fallback", None), "trigger": getattr(policy, "trigger", None),
        "events": events, "faults": st,
        "t_closes": list(getattr(getattr(policy, "rec", policy), "t_closes", [])),
        "h_release": h_release, "t_release": t_release,
        "trk_max": float(getattr(getattr(policy, "rec", policy), "trk_max", np.nan)),
        "obst_fmax": f_obst["max"], "t_obst": f_obst["t"],
        "goal_xy": env.goal[:2].tolist(), "obj_xy": env.obj_xy0.tolist(),
    }
    if record:
        out["log"] = {k: (np.array(v) if k != "phase" else v) for k, v in log.items()}
    if frames:
        out["frames"] = imgs
    return out


def scenarios() -> dict[str, list]:
    """T208c 評估情境（T301 故障；暫態＝故障持續 0.5–2 s 後自行恢復，永久＝至回合結束）。"""
    FS = F.FaultSpec
    return {
        "none": [],
        "move": [FS("move", level=(0.02, 0.06))],
        "slip_tr": [FS("slip", level=0.5, duration=(0.5, 2.0))],
        "slip_perm": [FS("slip", level=0.5)],
        "no_close": [FS("gripper", mode="no_close", duration=(0.5, 2.0))],
        "no_open": [FS("gripper", mode="no_open", duration=(0.5, 2.0))],
        "drop_tr": [FS("gripper", mode="drop", duration=(0.5, 2.0))],
        "drop_perm": [FS("gripper", mode="drop")],
        "bump": [FS("move", level=(0.01, 0.04), trigger="released")],
        "obstacle": [FS("obstacle", level=(0.02, 0.16))],
    }


PERMANENT = ("slip_perm", "drop_perm")

__all__ = ["FallbackPolicy", "GripSensor", "MAX_STEPS", "PERMANENT", "RecoveryConfig", "RecoveryPlacePolicy",
           "close_fails", "impact_speed", "raises_needed", "run_recovery_episode", "scenarios"]
