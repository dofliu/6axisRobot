"""T207b 擾動與參數誤差穩健度：傳統規劃控制 vs RL，同一組 200 測試情境（種子 1000–1199）。

每次只施加「一種」擾動（單因子掃描，其餘維持標稱），量測成功率曲線。擾動都不消耗環境的
`np_random`（情境：物件/目標/初始關節角與無擾動時逐位元相同）；擾動自身的亂數由
`np.random.default_rng([seed, 207])` 產生，可重現。

因子（kind：意義；實作；標稱）：
* push：物件中途位移 δ [m]；手臂接近時（夾持中心與物件水平距離 < 10 cm 且指墊下緣高於物件頂面 1 cm）
  把物件沿隨機水平方向瞬移 δ（速度歸零），只發生一次；0。
* obs_noise：物件位置觀測雜訊 σ [m]；每控制步獨立高斯 N(0, σ²I₃) 加在「策略看到的」物件位置
  （RL 觀測與腳本 FSM 讀取的狀態一致）；成功判定用真值；0。
* mass：負載（物件）質量 [kg]；`changeDynamics(mass, localInertiaDiagonal)`，長方體慣量 m(b²+c²)/12；
  控制器的逆動力學模型不含物件 → 模型誤差；0.2。
* friction：物件摩擦係數 μ；`changeDynamics(lateralFriction=μ)`（指墊 μ = 1、台面 μ = 1，
  PyBullet 以乘積組合 → 有效 μ）；0.8。
* wn：關節伺服頻寬 ω_n [rad/s]；內環 K_p = ω_n²、K_d = 2ω_n（ζ = 1）；策略不知道；25。
* delay：關節設定點傳輸延遲 [s]；`PickEnv.cmd_delay` = 延遲/2 ms 子步，FIFO（夾爪不延遲）；0。

物理預測（報告中與模擬對照）：
* 摩擦：兩指夾持抬升不滑落需 2 μ F_grip ≥ m (g + a_z)（Coulomb；T005 `f_min`）→ μ_min = m(g + a_z)/(2F)；
  標稱 m = 0.2 kg、F = 40 N、a_z ≈ 0 時 μ_min ≈ 0.0245。
* 質量：同一判據 → m_max = 2 μ F/(g + a_z) ≈ 6.5 kg（μ = 0.8）；但控制器逆動力學不含負載，
  負載重力造成的穩態誤差 e ≈ J⁻¹ 方向上的 m g r /(K_p M_ii)（計算力矩控制的外力擾動），並可能使力矩飽和。
* 延遲：外迴路為比例控制 v = K_p e（K_p = 4 s⁻¹），連續時間純延遲 T_d 的迴路穩定條件 K_p T_d < π/2
  → T_d < 0.39 s；本掃描範圍（≤ 0.1 s）不應使腳本 FSM 外迴路失穩，失敗只會來自時序（例如閉合時位置未到）。
* 伺服頻寬：內環在模型精確時為 ë + 2ω_n ė + ω_n² e = q̈_d（含 q̇_d 前饋、無 q̈_d 前饋）；決策步間速度跳變 Δu
  造成峰值追蹤誤差 Δu/(e ω_n)（`velocity_step_error`），且 1/ω_n 量級的相位落後進入外迴路
  （等效延遲 ≈ 2/ω_n）。
"""

from __future__ import annotations

import numpy as np
import pybullet as pb

from . import compare as C
from .gripper import PAD_L

# 各因子的掃描值（第一個為標稱值，與 T207a 相同條件）
LEVELS = {
    "push": [0.0, 0.02, 0.04, 0.08],
    "obs_noise": [0.0, 0.005, 0.01, 0.02],
    "mass": [0.2, 1.0, 2.0, 4.0],
    "friction": [0.8, 0.1, 0.04, 0.02],
    "wn": [25.0, 12.0, 8.0, 5.0],
    "delay": [0.0, 0.02, 0.06, 0.1],
}
NOMINAL = {k: v[0] for k, v in LEVELS.items()}
UNITS = {"push": "m", "obs_noise": "m", "mass": "kg", "friction": "-", "wn": "rad/s", "delay": "s"}
PUSH_RADIUS = 0.10
PUSH_CLEAR = 0.01


class Perturbation:
    """在環境實例上安裝單一擾動（以實例屬性覆寫 reset/step/_obs，不改類別）。

    用法：pert = Perturbation(env, kind, level)；pol = pert.wrap_policy(policy)；之後照常跑回合函式。
    pert.stats 每回合重設：pushed（是否發生位移）、t_push、push_vec。"""

    def __init__(self, env, kind: str, level: float):
        if kind not in LEVELS:
            raise ValueError(f"unknown perturbation {kind}")
        self.env, self.kind, self.level = env, kind, float(level)
        self.rng = np.random.default_rng(0)
        self.stats: dict = {}
        self.noisy = None
        self._reset, self._step, self._obs = env.reset, env.step, env._obs
        self.active = self.level != NOMINAL[kind]
        if not self.active:  # 標稱值：不安裝任何 hook（與無擾動逐位元相同）
            return
        env.reset = self.reset
        if kind == "push":
            env.step = self.step
        if kind == "obs_noise":
            env._obs = self.obs
        if kind == "delay":
            env.cmd_delay = int(round(self.level / env.dt))

    # ------------------------------------------------------------ hooks
    def reset(self, *, seed=None, options=None):
        e = self.env
        self.rng = np.random.default_rng([0 if seed is None else int(seed), 207])
        self.stats = {"pushed": False, "t_push": None, "push_vec": None}
        self.noisy = None
        obs, info = self._reset(seed=seed, options=options)
        changed = False
        if self.kind == "mass":
            if e.part.shape != "box":
                raise NotImplementedError("mass 擾動只支援長方體物件")
            L, w, h = e.part.size
            m = self.level
            inertia = [m * (w * w + h * h) / 12, m * (L * L + h * h) / 12, m * (L * L + w * w) / 12]
            pb.changeDynamics(e.obj, -1, mass=m, localInertiaDiagonal=inertia, physicsClientId=e.cid)
        elif self.kind == "friction":
            pb.changeDynamics(e.obj, -1, lateralFriction=self.level, physicsClientId=e.cid)
        elif self.kind == "wn":
            e.kp, e.kd = self.level**2, 2.0 * self.level
        elif self.kind == "obs_noise":
            changed = True  # 讓 reset 觀測也含雜訊（_obs 已被覆寫，重算一次）
        if changed:
            obs = e._obs(e.last)
        return obs, info

    def obs(self, m):
        m2 = dict(m)
        m2["po"] = m["po"] + self.rng.normal(0.0, self.level, 3)
        m2["h"] = float(m2["po"][2] - self.env.z_obj0)
        m2["d"] = float(np.linalg.norm(m2["po"] - m["p"]))
        self.noisy = m2
        return self._obs(m2)

    def step(self, action):
        obs, r, term, trunc, info = self._step(action)
        e = self.env
        if not self.stats["pushed"] and not (term or trunc):
            m = e.last
            dxy = float(np.linalg.norm(m["p"][:2] - m["po"][:2]))
            top = m["po"][2] + e.part.size[-1] / 2  # box (x, y, z)／cylinder (r, h) 的高度皆為最後一項
            clear = (m["p"][2] - PAD_L / 2) - top
            if dxy < PUSH_RADIUS and clear > PUSH_CLEAR and not any(f > 0 for f in m["fc"]):
                phi = self.rng.uniform(0.0, 2 * np.pi)
                d = self.level * np.array([np.cos(phi), np.sin(phi)])
                lo, hi = e.obj_low - 0.05, e.obj_high + 0.05  # 留在台面內（取樣區外擴 5 cm）
                xy = np.clip(m["po"][:2] + d, lo, hi)
                _, qo = pb.getBasePositionAndOrientation(e.obj, physicsClientId=e.cid)
                pb.resetBasePositionAndOrientation(e.obj, [xy[0], xy[1], m["po"][2]], qo,
                                                   physicsClientId=e.cid)
                pb.resetBaseVelocity(e.obj, [0, 0, 0], [0, 0, 0], physicsClientId=e.cid)
                self.stats.update({"pushed": True, "t_push": e.k * e.dt_c,
                                   "push_vec": (xy - m["po"][:2]).tolist()})
                m2 = e._measure()
                e.last = m2
                obs = e._obs(m2)
        return obs, r, term, trunc, info

    def wrap_policy(self, policy):
        return _NoisyView(self, policy) if self.kind == "obs_noise" and self.active else policy


class _NoisyView:
    """腳本策略直接讀 env.last：呼叫期間把 env.last 換成含雜訊的物件位置（TCP 等本體感測不變），
    使傳統與 RL 看到同一份雜訊。RL 策略只讀觀測向量，換不換皆同。"""

    def __init__(self, pert: Perturbation, policy):
        self.pert, self.policy = pert, policy

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        e = self.pert.env
        true = e.last
        if self.pert.noisy is not None:
            e.last = self.pert.noisy
        try:
            return self.policy(obs)
        finally:
            e.last = true

    def __getattr__(self, k):
        return getattr(self.policy, k)


def make_env(task: str, name: str):
    """T207b 環境：place（T204）與 randplace 的「標稱」版本（dr=False：物件 70×45×50 mm 長方塊、yaw 隨機、
    無觀測雜訊），擾動由 `Perturbation` 單獨施加，不與 DR 的隨機化混在一起。"""
    kw = {"dr": False} if task == "randplace" else {}
    return C.make(task, name, **kw)


def run_robust_episode(task: str, env, policy, seed: int, kind: str, level: float,
                       pert: Perturbation | None = None) -> dict:
    """單一回合：安裝（或沿用）擾動後以 `compare.run_compare_episode` 量測統一指標，另加擾動統計。"""
    if pert is None or pert.kind != kind or pert.level != level:
        raise ValueError("pert 必須為同一 env 上的 Perturbation(kind, level)")
    r = C.run_compare_episode(task, env, pert.wrap_policy(policy), seed)
    r.update({"kind": kind, "level": float(level), **pert.stats})
    return r


def mu_min(mass: float, f_grip: float, a_z: float = 0.0, g: float = 9.81) -> float:
    """兩指 Coulomb 夾持抬升不滑落的最小摩擦係數 m(g + a_z)/(2F)。"""
    return float(mass * (g + a_z) / (2.0 * f_grip))


def velocity_step_error(du: float, wn: float) -> float:
    """臨界阻尼內環 ë + 2ω_n ė + ω_n² e = q̈_d（計算力矩：模型精確時閉迴路即此二階系統，含 q̇_d 前饋但無
    q̈_d 前饋）。每個 50 ms 決策步的設定點為斜坡，步與步之間速度跳變 Δu（q̈_d = Δu δ(t)）→
    e(t) = Δu t e^{−ω_n t}，峰值於 t = 1/ω_n：e_peak = Δu/(e ω_n)。頻寬下降時誤差與 1/ω_n 成正比。"""
    return float(du / (np.e * wn))
