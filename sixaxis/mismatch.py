"""T303 動力學失配穩健度（sim-to-sim）：受控體 ≠ 控制器模型。

Phase 3 的所有 RL 環境（`PickEnv` 系列）內環皆為計算力矩控制
    τ = M̂(q)(K_p e + K_d ė) + ĉ(q, q̇) + ĝ(q),   e = q_d − q,  K_p = ω_n²、K_d = 2ω_n（ζ = 1），
逆動力學（M̂、ĉ、ĝ）直接呼叫 PyBullet `calculateInverseDynamics(受控體)`，因此模型「精確」。
本模組把逆動力學改指向另一個 PyBullet client 中的「標稱模型」（同一份 URDF，永不修改），
再修改受控體的連桿質量／慣性，形成真正的模型失配（sim-to-sim）。

失配種類（`DynMismatch`；標稱值不安裝任何 hook，與 T205/T207 逐位元相同）：
* link_scale s：受控體所有連桿（手臂 6 連桿＋法蘭＋夾爪座＋兩指）質量與主慣量同乘 s（等密度縮放，質心不變）。
* link_rand a：每回合每個連桿的質量因子與慣量因子各自獨立 ~ U(1 − a, 1 + a)（亂數 `default_rng([seed, 303])`，
  不動 env.np_random）；a = 0.2 即 ROADMAP 的「連桿質量／慣性 ±20 %」。

其他因子沿用 T207b `robust.Perturbation`（同一份實作、同一個亂數慣例）：friction（物件 μ）、
wn（伺服頻寬，策略不知道）、delay（設定點傳輸延遲）。`Condition` 可同時安裝多個因子（2D 掃描）。

理論（報告 §2 推導）：
1. 均勻縮放（剛體動力學對慣性參數為線性，Atkeson, An & Hollerbach 1986：τ = Y(q, q̇, q̈) π）
   → 所有連桿參數 π 乘 s 時 M = sM̂、c = sĉ、g = sĝ。代入控制律：
       s(M̂ q̈ + ĉ + ĝ) = M̂ a + ĉ + ĝ   ⇒   q̈ = a/s − (s − 1)/s · M̂⁻¹(ĉ + ĝ)。
   靜止設定點下 s ë + K_d ė + K_p e = (s − 1) M̂⁻¹ ĝ：
   * 等效頻寬 ω' = ω_n/√s、阻尼比 ζ' = 1/√s（s > 1 變欠阻尼；s = 3 → ζ' = 0.577、超越量 10.8 %）；
   * 穩態重力下垂 e_ss = (s − 1) M̂⁻¹ ĝ / ω_n²（`gravity_sag`；外迴路積分 q_ref 可補償，
     但 q_ref 被夾在 q ± e_max（e_max = 0.3 rad）→ |e_ss,i| ≥ e_max 時外迴路無法再推 → 結構性失效邊界）；
   * 靜態力矩需求 s ĝ → s ≥ τ_max,i/|ĝ_i| 時飽和。
2. 取樣資料外迴路（腳本 FSM：v = K_p,out (p_t − p)、20 Hz、q_ref 斜坡、2 ms 子步內環、FIFO 延遲）的
   一自由度代理模型 `outer_loop_matrix`：狀態 [q, q̇, q_ref, 延遲緩衝] 的單控制週期線性映射（完全照
   `PickEnv.step` 的子步順序與 Bullet 半隱式 Euler），譜半徑 ρ ≥ 1 即外迴路失穩 → 預測失效邊界
   （`boundary`：延遲 T_d*、頻寬 ω_n*、質量倍率 s*）。小訊號、單位 Jacobian、忽略 v_max 飽和與耦合。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pybullet as pb

from . import robust as R
from .robot import G

LEVELS = {
    "link_scale": [1.0, 0.8, 1.2, 1.5, 2.0, 3.0, 5.0],
    "link_rand": [0.0, 0.2, 0.4],
    "friction": [0.8, 0.3, 0.5, 1.2],
    "wn": [25.0, 4.0, 3.0, 2.0],
    "delay": [0.0, 0.125, 0.15, 0.2, 0.3],
}
NOMINAL = {"link_scale": 1.0, "link_rand": 0.0, **R.NOMINAL}
UNITS = {"link_scale": "-", "link_rand": "-", **R.UNITS}
DYN_KINDS = ("link_scale", "link_rand")


class DynMismatch:
    """受控體連桿參數 ≠ 控制器逆動力學模型。

    安裝：開一個 DIRECT client 載入同一份 URDF（`URDF_USE_INERTIA_FROM_FILE`、同重力）當標稱模型，
    `env.id_body/id_cid` 改指向它；受控體（env.body）以 `changeDynamics(mass, localInertiaDiagonal)` 縮放。
    `force=True` 時標稱值也安裝（測試用：s = 1 時應與不安裝逐位元相同或在捨入誤差內）。
    `factors`：目前回合各連桿 (質量因子, 慣量因子)。"""

    def __init__(self, env, kind: str, level: float, force: bool = False):
        if kind not in DYN_KINDS:
            raise ValueError(f"unknown mismatch {kind}")
        self.env, self.kind, self.level = env, kind, float(level)
        if env.pbr.rotor is not None:
            raise NotImplementedError("DynMismatch 會把轉子慣量一起縮放，尚未支援 rotor 選項（F011）")
        self.active = force or self.level != NOMINAL[kind]
        self.factors: dict = {}
        self.mcid = None
        if not self.active:
            return
        cid, body = env.cid, env.body
        self.links = list(range(pb.getNumJoints(body, physicsClientId=cid)))
        self.nom = {}
        for lk in self.links:
            d = pb.getDynamicsInfo(body, lk, physicsClientId=cid)
            self.nom[lk] = (float(d[0]), np.array(d[2], float))
        urdf = Path(env._td.name) / "arm.urdf"
        if not urdf.exists():
            raise FileNotFoundError(urdf)
        self.mcid = pb.connect(pb.DIRECT)
        pb.setGravity(0, 0, -G, physicsClientId=self.mcid)
        self.mbody = pb.loadURDF(str(urdf), useFixedBase=True, flags=pb.URDF_USE_INERTIA_FROM_FILE,
                                 physicsClientId=self.mcid)
        env.id_body, env.id_cid = self.mbody, self.mcid
        self._reset = env.reset
        self._own_reset = "reset" in env.__dict__  # 安裝前 reset 是否已是實例屬性（其他 hook）
        if kind == "link_scale":
            self.apply({lk: (self.level, self.level) for lk in self.links})
        else:
            env.reset = self.reset

    def apply(self, factors: dict):
        e = self.env
        for lk, (fm, fi) in factors.items():
            m0, i0 = self.nom[lk]
            pb.changeDynamics(e.body, lk, mass=m0 * fm, localInertiaDiagonal=(i0 * fi).tolist(),
                              physicsClientId=e.cid)
        self.factors = {lk: (float(fm), float(fi)) for lk, (fm, fi) in factors.items()}

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng([0 if seed is None else int(seed), 303])
        a = self.level
        self.apply({lk: tuple(rng.uniform(1.0 - a, 1.0 + a, 2)) for lk in self.links})
        return self._reset(seed=seed, options=options)

    def close(self):
        """還原受控體參數與逆動力學指向（env 可再用於其他條件）。"""
        if self.mcid is None:
            return
        e = self.env
        self.apply({lk: (1.0, 1.0) for lk in self.links})
        e.id_body, e.id_cid = e.body, e.cid
        if self.kind == "link_rand":
            if self._own_reset:
                e.reset = self._reset
            else:
                e.__dict__.pop("reset", None)
        if pb.isConnected(self.mcid):
            pb.disconnect(self.mcid)
        self.mcid = None


class Condition:
    """同時安裝多個因子：{kind: level}。link_* 由 `DynMismatch`、其餘由 T207b `robust.Perturbation`。
    標稱因子不安裝。wrap_policy 處理觀測雜訊因子（沿用 T207b）。"""

    def __init__(self, env, factors: dict):
        self.env, self.factors = env, dict(factors)
        self.parts: list = []
        self._saved = {k: env.__dict__[k] for k in ("reset", "step", "_obs") if k in env.__dict__}
        for kind, level in self.factors.items():
            if kind in DYN_KINDS:
                self.parts.append(DynMismatch(env, kind, level))
            else:
                self.parts.append(R.Perturbation(env, kind, level))

    @property
    def stats(self) -> dict:
        out = {}
        for p in self.parts:
            if isinstance(p, R.Perturbation):
                out.update(p.stats)
        return out

    def wrap_policy(self, policy):
        for p in self.parts:
            if isinstance(p, R.Perturbation):
                policy = p.wrap_policy(policy)
        return policy

    def close(self):
        """依安裝的相反順序還原所有 hook（T207b 的 Perturbation 沒有 close：還原其覆寫的 reset/step/_obs、
        延遲緩衝長度；伺服增益由下一次 reset 的 apply_params 還原為標稱）。"""
        e = self.env
        for p in reversed(self.parts):
            if isinstance(p, DynMismatch):
                p.close()
            elif p.active:
                if p.kind == "delay":
                    e.cmd_delay = 0
                if p.kind == "wn" and hasattr(e, "nominal"):
                    wn = e.nominal["wn"]
                    e.kp, e.kd = wn**2, 2.0 * wn
        for k in ("reset", "step", "_obs"):  # 回到安裝前的屬性狀態（類別方法則移除實例屬性）
            e.__dict__.pop(k, None)
        e.__dict__.update(self._saved)
        self.parts = []


def run_mismatch_episode(task: str, env, policy, seed: int, cond: Condition) -> dict:
    """單一回合（`compare.run_compare_episode` 統一指標）＋條件與 link_rand 因子，另記外迴路設定點
    夾限：每控制步 |q_ref,new − q(步首)|_∞ ≥ e_max − 1e-9 即 q_ref 被夾在 q ± e_max（外迴路推不動）。
    clip_frac = 夾限步比例、e_ref_max = 整回合最大 |q_ref − q|（rad）。"""
    from . import compare as C

    orig = env.step
    trace = []

    def step(a):
        q0, _ = env.pbr.get_state()
        out = orig(a)
        trace.append(float(np.max(np.abs(env.q_ref - q0))))
        return out

    env.step = step
    try:
        r = C.run_compare_episode(task, env, cond.wrap_policy(policy), seed)
    finally:
        env.step = orig
    tr = np.asarray(trace)
    r.update({"factors": dict(cond.factors), **cond.stats,
              "clip_frac": float(np.mean(tr >= env.e_max - 1e-9)) if tr.size else 0.0,
              "e_ref_max": float(tr.max()) if tr.size else 0.0})
    for p in cond.parts:
        if isinstance(p, DynMismatch) and p.kind == "link_rand" and p.factors:
            f = np.array(list(p.factors.values()))
            r["link_mass_factor"] = f[:6, 0].tolist()
    return r


# ---------------------------------------------------------------- 理論
def model_terms(env, q, q_fingers=(0.0, 0.0)):
    """標稱模型（env.id_body）在 q 的 6×6 手臂質量矩陣 M̂_aa 與重力 ĝ_a（含夾爪，指靜止）。"""
    q8 = [*map(float, q), *map(float, q_fingers)]
    g = np.array(pb.calculateInverseDynamics(env.id_body, q8, [0.0] * 8, [0.0] * 8,
                                             physicsClientId=env.id_cid))
    M = np.array(pb.calculateMassMatrix(env.id_body, q8, physicsClientId=env.id_cid))
    return M[:6, :6], g[:6]


def gravity_sag(M, g, s: float, wn: float) -> np.ndarray:
    """均勻縮放 s 時的穩態關節誤差 e_ss = q_d − q = (s − 1) M̂⁻¹ ĝ / ω_n²（見模組說明 1）。"""
    return (s - 1.0) * np.linalg.solve(M, g) / wn**2


def inner_params(s: float, wn: float) -> dict:
    """均勻縮放後的等效內環：ω' = ω_n/√s、ζ' = 1/√s、步階超越量 exp(−πζ'/√(1 − ζ'²))（ζ' < 1）。"""
    w, z = wn / np.sqrt(s), 1.0 / np.sqrt(s)
    os_ = float(np.exp(-np.pi * z / np.sqrt(1 - z * z))) if z < 1 else 0.0
    return {"omega": float(w), "zeta": float(z), "overshoot": os_}


def outer_loop_matrix(kp_out: float = 4.0, wn: float = 25.0, delay: float = 0.0, mass_scale: float = 1.0,
                      dt_c: float = 0.05, dt: float = 0.002) -> np.ndarray:
    """腳本 FSM 外迴路的一自由度取樣資料代理模型，回傳單控制週期的線性狀態轉移矩陣 A。

    逐子步照 `PickEnv.step`：u = −K_p,out q（目標 0、單位 Jacobian）；q_d = q_prev + u (s+1) Δt、q̇_d = u；
    延遲 D = round(T_d/Δt) 子步時先 push 再 pop（FIFO）；內環 a = K_p(q_d − q) + K_d(q̇_d − q̇)；
    受控體 m q̈ = a（質量倍率 m、標稱模型 M̂ = 1；重力下垂為常數偏移，不影響穩定性）；
    Bullet 半隱式 Euler：q̇ += q̈Δt、q += q̇Δt。狀態 x = [q, q̇, q_ref, (q_d, q̇_d)×D]。"""
    n_sub = int(round(dt_c / dt))
    D = int(round(delay / dt))
    kp, kd = wn**2, 2.0 * wn
    nx = 3 + 2 * D

    def step(x):
        q, qd, q_ref = x[0], x[1], x[2]
        buf = [(x[3 + 2 * i], x[4 + 2 * i]) for i in range(D)]
        u = -kp_out * q
        q_prev = q_ref
        for s in range(n_sub):
            q_d, qd_d = q_prev + u * (s + 1) * dt, u
            if D > 0:
                buf.append((q_d, qd_d))
                q_d, qd_d = buf.pop(0)
            acc = (kp * (q_d - q) + kd * (qd_d - qd)) / mass_scale
            qd = qd + acc * dt
            q = q + qd * dt
        out = [q, qd, q_prev + u * dt_c]
        for a, b in buf:
            out += [a, b]
        return np.array(out)

    return np.column_stack([step(e) for e in np.eye(nx)])


def spectral_radius(**kw) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(outer_loop_matrix(**kw)))))


def settle_steps(rho: float, e0: float = 0.1, tol: float = 0.006) -> float:
    """誤差以 ρ^k 收斂時由 e0 降到 tol 的控制步數（ρ ≥ 1 → ∞）。"""
    return float(np.log(tol / e0) / np.log(rho)) if rho < 1 else float("inf")


def boundary(kind: str, lo: float, hi: float, tol: float = 1e-3, **kw) -> float | None:
    """以二分法找 ρ = 1 的參數值（kind ∈ delay/wn/mass_scale；其餘參數由 kw 給定）。
    lo 端須穩定、hi 端須不穩定，否則回傳 None。"""
    def rho(x):
        return spectral_radius(**{**kw, kind: x})

    if rho(lo) >= 1.0 or rho(hi) < 1.0:
        return None
    while abs(hi - lo) > tol:
        mid = 0.5 * (lo + hi)
        if rho(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ramp_response(amp: float, wn: float = 25.0, s: float = 1.0, dt_c: float = 0.05, dt: float = 0.002,
                  T: float = 1.0) -> np.ndarray:
    """單關節（無重力軸）設定點於一個控制週期內斜坡 amp（q̇_d 前饋＝斜率），之後保持；均勻縮放 s 的
    閉迴路 s q̈ = K_p(q_d − q) + K_d(q̇_d − q̇)，與 `PickEnv.step` 同子步與半隱式 Euler。回傳 q(t)（每子步）。"""
    kp, kd = wn**2, 2.0 * wn
    n_ramp, n = int(round(dt_c / dt)), int(round(T / dt))
    q = qd = 0.0
    out = np.empty(n)
    for k in range(n):
        if k < n_ramp:
            q_d, qd_d = amp * (k + 1) / n_ramp, amp / dt_c
        else:
            q_d, qd_d = amp, 0.0
        qd += (kp * (q_d - q) + kd * (qd_d - qd)) / s * dt
        q += qd * dt
        out[k] = q
    return out


def clip_boundary(M, g, wn: float, e_max: float = 0.3) -> float:
    """均勻縮放的結構性失效邊界：max_i |e_ss,i| = e_max ⇒ s* = 1 + e_max ω_n² / max_i |(M̂⁻¹ĝ)_i|。"""
    return float(1.0 + e_max * wn**2 / np.max(np.abs(np.linalg.solve(M, g))))
