"""T301 故障注入測試平台：可設定、可組合、可重現的故障，供 T208c 恢復策略與 Phase 4 各項共用。

平台：T203/T204/T205 系列環境（`PickEnv` 及子類 `PlaceEnv`、`RandPlaceEnv`、`ObstPlaceEnv`；20 Hz 策略、
2 ms 物理子步、計算力矩內環）。故障以「實例屬性覆寫」安裝（`env.reset`/`env.step`/`env._obs`/
`env.g.open`/`env.g.close`），不改類別；`FaultInjector.close()` 完整還原。

故障種類（kind；`FaultSpec.level` 的意義與單位；預設觸發）：
* move：物件中途被移動（人員/鄰站碰撞、輸送帶震動）；level = 水平位移 d [m]，方向 φ ~ U[0, 2π)；
  觸發 approach＝最後下降段（夾持中心與物件水平距離 < 3 cm、指墊下緣在物件頂面上方 1–5 cm、指墊未接觸物件）。
  T207b push 用 < 10 cm 且只要求高於頂面，home 姿態常在第一步就成立（等於回合開始前移動）；
  此處收窄為「已對準、正在下降」的最壞時機。
* slip：夾持滑脫（氣壓/電流限制故障使夾持力下降）；level = 故障後夾持力 F_low [N]；觸發 lifted
  （兩指接觸、夾爪閉合且物件抬升 ≥ 2 cm）。Coulomb 兩指摩擦保持條件 2 μ F ≥ m (g + a_z)
  （T005 `f_min`）→ F_low < F_min = m (g + a_z)/(2μ) 時滑落（`slip_force_min`）。
* noise：感測雜訊突增（相機遮光/反光、EMI）；level = 物件位置量測雜訊標準差 σ [m]，
  每控制步獨立 N(0, σ² I₃)，只在 [t_on, t_on + duration) 窗內；策略（RL 觀測與腳本 FSM 讀取的狀態）
  看到同一份雜訊（`wrap_policy`），成功判定與獎勵仍用真值。預設觸發 time。
* delay：控制延遲（現場匯流排/通訊壅塞）；level = 關節設定點傳輸延遲 T_d [s]（20–60 ms），
  以 `PickEnv.cmd_delay` = round(T_d/dt) 子步 FIFO 實作（夾爪指令不延遲）；中途啟動時緩衝區以當前
  設定點填滿（零階保持）。計算力矩內環對斜坡設定點（含 q̇_d 前饋）在無延遲時穩態誤差為 0，
  有延遲時穩態落後 e = q̇_d · T_d（`ramp_lag`）。
* torque：關節力矩上限下降（驅動器過熱降額）；level = 下降比例 r（τ_max ← (1 − r) τ_max，預設 0.3）。
  重力負載下靜力平衡需 |g_i(q)| ≤ (1 − r) τ_max,i（`derate_margin`）。
* obstacle（T208c 新增）：未建模障礙物（人員放置的料箱/治具，地圖未更新）；level = 高度 h [m]，
  35×35 mm 方塊放在物件起點→目標的中點（同 T208b `detect.Fault("obstacle")`）；預設觸發 reset。
  搬運時物件底面高度 z_b < h 即會撞上（T208c 以重新規劃抬高搬運高度恢復）。
* gripper：夾爪故障（mode）——no_close：閉合指令被忽略（指保持張開，代表電磁閥/驅動器無回應）；
  no_open：張開指令被忽略（卡死在閉合，放不下）；drop：觸發時夾爪突然張開（失電）且之後閉合無效。
  duration 有限時故障結束後恢復，並重新套用控制器當前的夾爪指令。

觸發（trigger）：reset（回合開始即生效）、time（t ≥ t_on）、approach、lifted、close_cmd（第一次閉合指令
之前一刻）、open_cmd（第一次張開指令之前一刻）、released（曾抓住、已張爪且 TCP 自張爪處上升 ≥ 2 cm）。
time/close_cmd/open_cmd 在控制步「之前」檢查，其餘在控制步之後（讀模擬真值，平台具上帝視角）。
每個故障每回合最多觸發一次；duration = None 為持續到回合結束。

可重現性：第 i 個故障的亂數流 = `np.random.default_rng([seed, 301, i])`（抽 level 範圍、t_on 範圍、方向），
不消耗 `env.np_random` → 任何故障組合下，情境（物件/目標/初始關節角）與無故障時逐位元相同；
沒有任何故障時不安裝 hook（與原環境逐位元相同）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from .gripper import PAD_L
from .rlpick import TABLE_TOP

KINDS = ("move", "slip", "noise", "delay", "torque", "gripper", "obstacle")
TRIGGERS = ("reset", "time", "approach", "lifted", "close_cmd", "open_cmd", "released")
GRIPPER_MODES = ("no_close", "no_open", "drop")
DEFAULT_TRIGGER = {"move": "approach", "slip": "lifted", "noise": "time", "delay": "reset",
                   "torque": "reset", "gripper": "close_cmd", "obstacle": "reset"}
# 預設 level（範圍則每回合均勻抽樣；slip 以對數均勻抽樣）
DEFAULT_LEVEL = {"move": (0.02, 0.06), "slip": 0.5, "noise": 0.01, "delay": (0.02, 0.06),
                 "torque": 0.3, "gripper": 0.0, "obstacle": (0.02, 0.16)}
UNITS = {"move": "m", "slip": "N", "noise": "m", "delay": "s", "torque": "-", "gripper": "-", "obstacle": "m"}
OBST_HALF = 0.0175  # 障礙物半寬 [m]
NEAR_R, CLEAR, CLEAR_HI = 0.03, 0.01, 0.05  # approach 觸發幾何（最後下降段）
LIFT_ARM, RELEASE_RISE = 0.02, 0.02
G = 9.81


@dataclass
class FaultSpec:
    """一個故障的設定。level / t_on 可為數值或 (lo, hi) 範圍（每回合由該故障的亂數流抽樣）。"""

    kind: str
    level: float | tuple | None = None
    trigger: str | None = None
    t_on: float | tuple = 0.0  # trigger = time 時的發生時間 [s]
    duration: float | tuple | None = None  # 持續時間 [s]；None = 至回合結束
    mode: str = "no_close"  # gripper 專用

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown fault kind {self.kind}")
        if self.level is None:
            self.level = DEFAULT_LEVEL[self.kind]
        if self.kind == "gripper" and self.mode not in GRIPPER_MODES:
            raise ValueError(f"unknown gripper mode {self.mode}")
        if self.trigger is None:
            self.trigger = DEFAULT_TRIGGER[self.kind]
            if self.kind == "gripper":
                self.trigger = {"no_close": "close_cmd", "no_open": "open_cmd", "drop": "lifted"}[self.mode]
        if self.trigger not in TRIGGERS:
            raise ValueError(f"unknown trigger {self.trigger}")
        if self.kind == "gripper" and self.mode not in GRIPPER_MODES:
            raise ValueError(f"unknown gripper mode {self.mode}")


def _draw(rng, v, log: bool = False) -> float | None:
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        lo, hi = float(v[0]), float(v[1])
        if log:
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return float(rng.uniform(lo, hi))
    return float(v)


@dataclass
class _State:
    spec: FaultSpec
    rng: np.random.Generator
    level: float
    t_on: float
    duration: float | None
    phi: float
    fired: bool = False
    active: bool = False
    t_fire: float | None = None
    t_end: float | None = None
    info: dict = field(default_factory=dict)


class FaultInjector:
    """在環境實例上安裝一組故障。

    用法：
        inj = FaultInjector(env, [FaultSpec("slip", level=0.5), FaultSpec("delay", level=0.04)])
        pol = inj.wrap_policy(policy)      # noise 故障時讓腳本策略看到同一份雜訊
        run_place_episode(env, pol, seed)  # 照常跑；env.reset(seed) 時自動抽樣故障參數
        inj.stats()                        # 每個故障：fired、t_fire、t_end、level ...
        inj.close()                        # 還原環境
    """

    SALT = 301

    def __init__(self, env, specs: list[FaultSpec] | tuple = ()):
        self.env = env
        self.specs = [s if isinstance(s, FaultSpec) else FaultSpec(**s) for s in specs]
        self._reset, self._step, self._obs = env.reset, env.step, env._obs
        self._g_open, self._g_close = env.g.open, env.g.close
        self.tau0 = np.array(env.robot.tau_max, float)
        self.f_grip0 = float(env.f_grip)
        self.states: list[_State] = []
        self.noisy = None
        self.t = 0.0
        self._hold_seen = False
        self._z_open = None
        self.obstacles: list[int] = []
        self.installed = bool(self.specs)
        if not self.installed:  # 無故障：不安裝任何 hook（與原環境逐位元相同）
            return
        env.reset = self.reset
        env.step = self.step
        env._obs = self.obs
        env.g.open = self._open
        env.g.close = self._close

    # ------------------------------------------------------------ 夾爪攔截
    def _blocked(self, which: str) -> bool:
        for s in self.states:
            if s.spec.kind == "gripper" and s.active:
                m = s.spec.mode
                if which == "close" and m in ("no_close", "drop"):
                    return True
                if which == "open" and m == "no_open":
                    return True
        return False

    def _close(self, force: float):
        if self._blocked("close"):
            return
        for s in self.states:  # 夾持力故障期間，控制器的閉合指令只得到 F_low
            if s.spec.kind == "slip" and s.active:
                force = min(force, s.level)
        self._g_close(force)

    def _open(self, force: float = 50.0):
        if self._blocked("open"):
            return
        self._g_open(force)

    def _reapply_grip(self):
        e = self.env
        if e.grip_cmd > 0:
            self._close(e.f_grip)
        else:
            self._open()

    # ------------------------------------------------------------ 回合
    def reset(self, *, seed=None, options=None):
        e = self.env
        sd = 0 if seed is None else int(seed)
        e.robot.tau_max = self.tau0.copy()
        e.cmd_delay = 0
        self.states = []
        for i, sp in enumerate(self.specs):
            rng = np.random.default_rng([sd, self.SALT, i])
            level = _draw(rng, sp.level, log=sp.kind == "slip")
            t_on = _draw(rng, sp.t_on)
            dur = _draw(rng, sp.duration)
            phi = float(rng.uniform(0.0, 2 * np.pi))
            self.states.append(_State(sp, rng, level, t_on, dur, phi))
        self.noisy = None
        self.t = 0.0
        self._hold_seen, self._z_open = False, None
        self._remove_obstacles()
        obs, info = self._reset(seed=seed, options=options)
        # env.reset 內 g.open() 已經過攔截（此時無故障生效）
        changed = False
        for s in self.states:
            if s.spec.trigger == "reset":
                changed |= self._fire(s)
        if changed:
            obs = e._obs(e.last)
        return obs, info

    def step(self, action):
        e = self.env
        a = np.asarray(action, float)
        want_close = bool(a[3] > 0) if a.size > 3 else e.grip_cmd > 0
        for s in self.states:
            if s.fired:
                continue
            tr = s.spec.trigger
            if (tr == "time" and self.t >= s.t_on - 1e-9) or \
               (tr == "close_cmd" and want_close and e.grip_cmd == 0) or \
               (tr == "open_cmd" and not want_close and e.grip_cmd > 0):
                self._fire(s)
        obs, r, term, trunc, info = self._step(action)
        self.t = e.k * e.dt_c
        changed = False  # 物件被移動或雜訊窗結束 → 重算觀測
        m = e.last
        if m["grasped"]:
            self._hold_seen = True
        if self._hold_seen and e.grip_cmd == 0 and self._z_open is None:
            self._z_open = float(m["p"][2])
        for s in self.states:
            if s.active and s.duration is not None and self.t >= s.t_fire + s.duration - 1e-9:
                self._end(s)
                changed |= s.spec.kind == "noise"
            if s.fired or term or trunc:
                continue
            tr = s.spec.trigger
            if tr == "approach":
                dxy = float(np.linalg.norm(m["p"][:2] - m["po"][:2]))
                top = m["po"][2] + e.part.size[-1] / 2
                clear = (m["p"][2] - PAD_L / 2) - top
                ok = dxy < NEAR_R and CLEAR < clear < CLEAR_HI and not any(f > 0 for f in m["fc"])
            elif tr == "lifted":
                ok = bool(m["grasped"] and m["h"] >= LIFT_ARM)
            elif tr == "released":
                ok = self._z_open is not None and m["p"][2] - self._z_open >= RELEASE_RISE
            else:
                ok = False
            if ok:
                changed |= self._fire(s)
        if changed:
            obs = e._obs(e.last)
        return obs, r, term, trunc, info

    def obs(self, m):
        sig = sum(s.level**2 for s in self.states if s.spec.kind == "noise" and s.active) ** 0.5
        if sig <= 0:
            self.noisy = None
            return self._obs(m)
        m2 = dict(m)
        noise = np.zeros(3)
        for s in self.states:
            if s.spec.kind == "noise" and s.active:
                noise += s.rng.normal(0.0, s.level, 3)
        m2["po"] = m["po"] + noise
        m2["h"] = float(m2["po"][2] - self.env.z_obj0)
        m2["d"] = float(np.linalg.norm(m2["po"] - m["p"]))
        self.noisy = m2
        return self._obs(m2)

    # ------------------------------------------------------------ 觸發/結束
    def _fire(self, s: _State) -> bool:
        """套用故障；回傳是否改變了物件狀態（需重算觀測）。"""
        e, k = self.env, s.spec.kind
        s.fired, s.active, s.t_fire = True, True, self.t
        if k == "move":
            m = e._measure()
            d = s.level * np.array([np.cos(s.phi), np.sin(s.phi)])
            lo, hi = e.obj_low - 0.05, e.obj_high + 0.05
            xy = np.clip(m["po"][:2] + d, lo, hi)
            _, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=e.cid)
            pb.resetBasePositionAndOrientation(e.obj, [xy[0], xy[1], m["po"][2]], qo, physicsClientId=e.cid)
            pb.resetBaseVelocity(e.obj, [0, 0, 0], [0, 0, 0], physicsClientId=e.cid)
            s.info["vec"] = (xy - m["po"][:2]).tolist()
            s.active = False  # 瞬時事件
            e.last = e._measure()
            return True
        if k == "slip":
            if e.grip_cmd > 0:
                self._g_close(min(e.f_grip, s.level))
        elif k == "delay":
            D = int(round(s.level / e.dt))
            e.cmd_delay = D
            e._cmd_buf = [(e.q_ref.copy(), np.zeros(6))] * D
            s.info["substeps"] = D
        elif k == "torque":
            e.robot.tau_max = self.tau0 * (1.0 - s.level)
        elif k == "gripper" and s.spec.mode == "drop":
            self._g_open()
        elif k == "obstacle":
            h = s.level
            mid = 0.5 * (np.asarray(e.obj_xy0, float) + e.goal[:2])
            he = [OBST_HALF, OBST_HALF, h / 2]
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=he, physicsClientId=e.cid)
            vis = pb.createVisualShape(pb.GEOM_BOX, halfExtents=he, rgbaColor=[0.85, 0.2, 0.15, 1],
                                       physicsClientId=e.cid)
            b = pb.createMultiBody(0, col, vis, [mid[0], mid[1], TABLE_TOP + h / 2], physicsClientId=e.cid)
            self.obstacles.append(b)
            s.info["xy"] = mid.tolist()
            s.info["body"] = b
        return k == "noise"

    def _remove_obstacles(self):
        for b in self.obstacles:
            pb.removeBody(b, physicsClientId=self.env.cid)
        self.obstacles = []

    def _end(self, s: _State):
        e, k = self.env, s.spec.kind
        s.active, s.t_end = False, self.t
        if k == "delay":
            e.cmd_delay = 0
            e._cmd_buf = []
        elif k == "torque":
            e.robot.tau_max = self.tau0.copy()
        elif k in ("slip", "gripper"):
            self._reapply_grip()

    # ------------------------------------------------------------ 介面
    def stats(self) -> list[dict]:
        return [{"kind": s.spec.kind, "trigger": s.spec.trigger,
                 "mode": s.spec.mode if s.spec.kind == "gripper" else None,
                 "level": s.level, "t_on": s.t_on, "duration": s.duration, "fired": s.fired,
                 "t_fire": s.t_fire, "t_end": s.t_end, **s.info} for s in self.states]

    def wrap_policy(self, policy):
        if not any(s.kind == "noise" for s in self.specs):
            return policy
        return _NoisyView(self, policy)

    def close(self):
        e = self.env
        self._remove_obstacles()
        for k in ("reset", "step", "_obs"):
            e.__dict__.pop(k, None)
        e.g.__dict__.pop("open", None)
        e.g.__dict__.pop("close", None)
        e.robot.tau_max = self.tau0.copy()
        e.cmd_delay = 0
        e._cmd_buf = []
        self.installed = False


class _NoisyView:
    """腳本策略直接讀 env.last：雜訊窗內呼叫期間把 env.last 換成含雜訊的量測（同 T207b）。"""

    def __init__(self, inj: FaultInjector, policy):
        self.inj, self.policy = inj, policy

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        e = self.inj.env
        true = e.last
        if self.inj.noisy is not None:
            e.last = self.inj.noisy
        try:
            return self.policy(obs)
        finally:
            e.last = true

    def __getattr__(self, k):
        return getattr(self.policy, k)


# ---------------------------------------------------------------------- 理論
def slip_force_min(mass: float, mu: float, a_z: float = 0.0, g: float = G) -> float:
    """兩指 Coulomb 夾持保持所需的最小夾持力 F_min = m (g + a_z)/(2μ)。"""
    return float(mass * (g + a_z) / (2.0 * mu))


def ramp_lag(qd: float, t_delay: float) -> float:
    """設定點斜坡 q_d = q̇_d t 經純延遲 T_d 後，理想（無模型誤差）計算力矩內環的穩態追蹤落後 q̇_d T_d。"""
    return float(qd * t_delay)


def derate_margin(robot, q, ratio: float) -> np.ndarray:
    """降額後各軸靜力裕度 (1 − r) τ_max − |g(q)|（負值 = 無法在 q 靜止支撐自重）。"""
    gq = robot.gravity_torque(np.asarray(q, float))
    return (1.0 - ratio) * np.asarray(robot.tau_max, float) - np.abs(gq)


# ---------------------------------------------------------------------- 預設情境庫
def catalogue() -> dict[str, list[FaultSpec]]:
    """T301 報告與 T208c 使用的命名故障情境（每種故障一個代表性設定）。"""
    return {
        "none": [],
        "move": [FaultSpec("move", level=(0.02, 0.06))],
        "slip": [FaultSpec("slip", level=0.5)],
        "noise": [FaultSpec("noise", level=0.01, t_on=(0.5, 3.0), duration=1.0)],
        "delay": [FaultSpec("delay", level=(0.02, 0.06))],
        "torque": [FaultSpec("torque", level=0.3)],
        "grip_no_close": [FaultSpec("gripper", mode="no_close", duration=(0.5, 2.0))],
        "grip_no_open": [FaultSpec("gripper", mode="no_open", duration=(0.5, 2.0))],
        "grip_drop": [FaultSpec("gripper", mode="drop")],
    }
