"""T207 傳統規劃控制 vs RL 策略的統一比較框架（同一組 200 測試情境、同一套指標）。

五個任務都用 Phase 3 的 Gymnasium 環境（同一個計算力矩內環、同一個 20 Hz 決策週期），
差別只在「誰產生動作」——傳統方法為 T201–T206a 的規劃／腳本基準（IK＋五次多項式、
解析 FSM、T110 RRT* 規劃），RL 為 T202–T206b 訓練的 SB3 模型：

| 任務 | 環境 | 傳統方法（Phase 2 對應） | RL 模型 |
|---|---|---|---|
| reach | `ReachEnv` | IK＋五次多項式（T003）`PlannerPolicy` | sac/ppo × joint/ee |
| pick | `PickEnv` | 腳本 FSM（T102 取料段）`ScriptedPickPolicy` | sac_pick_s0/s1 |
| place | `PlaceEnv` | 腳本 FSM（T102）`ScriptedPlacePolicy` | sac_place_demo_s0/s1 |
| randplace | `RandPlaceEnv(dr=True)` | 腳本 FSM＋方位對齊 `ScriptedRandPlacePolicy` | sac_rand_demo_s0–s2 |
| obstplace | `ObstPlaceEnv` | T110 規劃＋FSM `PlannedPlacePolicy` | sac_obst_demo_s0–s2 |

統一指標（`run_compare_episode`）：
* 成功、碰撞（環境定義不變）；
* 週期時間 t_cycle = 首次 success 的時間（各環境 `t_success`）；
* 精度：reach 為最終末端距離 d_final；放置類為最終物件中心與目標水平誤差 e_xy_final；pick 無放置目標（None）；
* 最大力矩使用率 max_k max_i |τ_i|/τ_max,i（整回合；另記到首次成功為止）；
* 能耗：機械功率 P = τ·q̇（各關節功率和），以物理子步（Δt = 2 ms）矩形法積分
  E = Σ_s |τ_s·q̇_s| Δt（τ_s 為該子步施加的關節力矩、q̇_s 為施加前的關節速度）。
  另記 E_joint = Σ_s Σ_i |τ_i q̇_i| Δt（關節間不互相回收功率的上界）。T206a 的 `run_obst_episode` 只取
  每個控制週期最後一個子步 × 50 ms，本模組改為逐子步積分（兩者在平順運動下相近，見測試）。
  能耗報告到首次成功為止（E_cycle）以免不同策略成功後「停留／退離」時間長短不同造成偏差，另記整回合 E_ep。
* 運算：每個決策步策略呼叫的牆鐘時間（含規劃器的規劃時間；不含物理模擬）。

配對比較（`paired_stats`）：同一情境兩方法皆成功時，以配對差（RL − 傳統）比較週期時間／能耗／精度，
配對 t 檢定與 Wilcoxon 符號秩檢定；成功與否以精確 McNemar 檢定（不一致對的二項檢定，McNemar 1947）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .stats import wilson

SEEDS = list(range(1000, 1200))  # T201–T206 共用的 200 組測試情境

TASKS = ("reach", "pick", "place", "randplace", "obstplace")
TRAD = {"reach": "planner_joint", "pick": "scripted", "place": "scripted", "randplace": "scripted",
        "obstplace": "planned"}
RL_MODELS = {
    "reach": ["sac_joint", "ppo_joint", "sac_ee", "ppo_ee"],
    "pick": ["sac_pick_s0", "sac_pick_s1"],
    "place": ["sac_place_demo_s0", "sac_place_demo_s1"],
    "randplace": ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"],
    "obstplace": ["sac_obst_demo_s0", "sac_obst_demo_s1", "sac_obst_demo_s2"],
}


def make(task: str, name: str, **kw):
    """建立 (env, policy)。name 為傳統方法名（TRAD）或 models/ 下的 SB3 模型名。"""
    if task == "reach":
        from .rlenv import PlannerPolicy, ReachEnv, ResolvedRatePolicy

        base = {"planner_joint": ("joint", PlannerPolicy), "rr_ee": ("ee", ResolvedRatePolicy)}
        if name in base:
            mode, cls = base[name]
            env = ReachEnv(action_mode=mode, **kw)
            return env, cls(env)
        env = ReachEnv(action_mode=name.split("_")[1], **kw)
    elif task == "pick":
        from .rlpick import PickEnv, ScriptedPickPolicy

        env = PickEnv(**kw)
        if name == "scripted":
            return env, ScriptedPickPolicy(env)
    elif task == "place":
        from .rlplace import PlaceEnv, ScriptedPlacePolicy

        env = PlaceEnv(**kw)
        if name == "scripted":
            return env, ScriptedPlacePolicy(env)
    elif task == "randplace":
        from .rlrand import RandPlaceEnv, ScriptedRandPlacePolicy

        kw.setdefault("dr", True)
        env = RandPlaceEnv(**kw)
        if name == "scripted":
            return env, ScriptedRandPlacePolicy(env)
    elif task == "obstplace":
        from .rlobst import ObstPlaceEnv, PlannedPlacePolicy, ViaPointPlacePolicy

        env = ObstPlaceEnv(**kw)
        if name == "planned":
            return env, PlannedPlacePolicy(env)
        if name == "via":
            return env, ViaPointPlacePolicy(env)
    else:
        raise ValueError(f"unknown task {task}")
    from .rltrain import MODELS, SB3Policy, load

    return env, SB3Policy(load(MODELS / f"{name}_best.zip"))


class EnergyMeter:
    """包住 env.pbr.apply_torques，逐物理子步累積 |τ·q̇|Δt、Σ|τ_i q̇_i|Δt 與有號功 W = Σ τ·q̇ Δt。

    有號功用於驗證（功–能定理）：無摩擦/阻尼的剛體鏈，W = ΔT + ΔU_g（動能＋重力位能變化），
    靜止到靜止的運動 W ≈ ΔU_g = Σ_j m_j g Δz_cj。"""

    def __init__(self, env):
        self.env = env
        self.dt = float(env.dt)
        self.E = self.E_joint = self.W = 0.0
        self._orig = env.pbr.apply_torques

        def apply(tau):
            _, qd = env.pbr.get_state()
            p = np.asarray(tau, float) * qd
            self.W += float(p.sum()) * self.dt
            self.E += abs(float(p.sum())) * self.dt
            self.E_joint += float(np.abs(p).sum()) * self.dt
            return self._orig(tau)

        env.pbr.apply_torques = apply

    def reset(self):
        self.E = self.E_joint = self.W = 0.0

    def detach(self):
        self.env.pbr.apply_torques = self._orig


class TimedPolicy:
    """任意策略＋每次呼叫的牆鐘時間。"""

    def __init__(self, policy):
        self.policy = policy
        self.times: list[float] = []

    def reset(self):
        self.times = []
        self.policy.reset()

    def __call__(self, obs):
        t0 = time.perf_counter()
        a = self.policy(obs)
        self.times.append(time.perf_counter() - t0)
        return a

    def __getattr__(self, k):  # stats 等屬性轉給原策略（run_obst_episode 會讀 policy.stats）
        return getattr(self.policy, k)


@dataclass
class _Trace:
    E: list
    Ej: list
    tau: list


def run_compare_episode(task: str, env, policy, seed: int) -> dict:
    """以各任務原本的回合函式執行一回合，外加統一指標（見模組說明）。"""
    from .rlenv import run_episode
    from .rlobst import run_obst_episode
    from .rlpick import run_pick_episode
    from .rlplace import run_place_episode

    run = {"reach": run_episode, "pick": run_pick_episode, "place": run_place_episode,
           "randplace": run_place_episode, "obstplace": run_obst_episode}[task]
    meter = EnergyMeter(env)
    pol = policy if isinstance(policy, TimedPolicy) else TimedPolicy(policy)
    tr = _Trace([], [], [])
    orig_step = env.step

    def step(a):
        if not tr.E:  # 以第一個控制步為能耗零點（排除 reset 期間可能的穩定化物理步）
            meter.reset()
        out = orig_step(a)
        tr.E.append(meter.E)
        tr.Ej.append(meter.E_joint)
        tr.tau.append(float(out[4]["tau_ratio"]))
        return out

    env.step = step
    t0 = time.perf_counter()
    try:
        r = run(env, pol, seed)
    finally:
        env.step = orig_step
        meter.detach()
    wall = time.perf_counter() - t0
    t_s = r.get("t_success")
    k_s = None if t_s is None else int(round(t_s / env.dt_c))
    acc = None
    if task == "reach":
        acc = 1e3 * float(r["d_final"])
    elif task != "pick":
        acc = 1e3 * float(r["e_xy_final"])
    ts = np.asarray(pol.times) * 1e3
    out = {
        "seed": seed, "success": bool(r["success"]), "collision": bool(r["collision"]),
        "t_cycle": t_s, "acc_mm": acc, "tau_max": float(max(tr.tau)) if tr.tau else 0.0,
        "tau_max_cycle": float(max(tr.tau[:k_s])) if k_s else None,
        "E_ep": float(tr.E[-1]) if tr.E else 0.0, "E_joint_ep": float(tr.Ej[-1]) if tr.Ej else 0.0,
        "E_cycle": float(tr.E[k_s - 1]) if k_s else None,
        "E_joint_cycle": float(tr.Ej[k_s - 1]) if k_s else None,
        "steps": int(r["steps"]), "ms_mean": float(ts.mean()) if ts.size else 0.0,
        "ms_max": float(ts.max()) if ts.size else 0.0, "compute_s": float(ts.sum() / 1e3), "wall_s": wall,
    }
    if task == "obstplace":
        out["clear_min_mm"] = 1e3 * float(r["clear_min"])
        out["E_ep_t206a"] = float(r["energy"])  # T206a 近似（每控制週期最後子步），供交叉檢查
    return out


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def summarize(res: list[dict]) -> dict:
    """單一方法 200 回合的彙總：成功率＋Wilson 區間、碰撞率；週期/精度/能耗以成功回合統計。"""
    n = len(res)
    k = int(sum(r["success"] for r in res))
    ok = [r for r in res if r["success"]]
    tc = [r["t_cycle"] for r in ok]
    acc = [r["acc_mm"] for r in ok if r["acc_mm"] is not None]
    E = [r["E_cycle"] for r in ok]
    return {
        "n": n, "k": k, "success_rate": k / n, "wilson": wilson(k, n),
        "collision_rate": float(np.mean([r["collision"] for r in res])),
        "t_cycle_mean": _mean(tc), "t_cycle_median": _pct(tc, 50), "t_cycle_p95": _pct(tc, 95),
        "acc_mm_mean": _mean(acc), "acc_mm_p95": _pct(acc, 95),
        "tau_max_mean": _mean([r["tau_max"] for r in res]),
        "tau_max_max": float(max(r["tau_max"] for r in res)),
        "tau_max_cycle_mean": _mean([r["tau_max_cycle"] for r in ok]),
        "E_cycle_mean": _mean(E), "E_cycle_median": _pct(E, 50),
        "E_joint_cycle_mean": _mean([r["E_joint_cycle"] for r in ok]),
        "E_ep_mean": _mean([r["E_ep"] for r in res]),
        "ms_mean": _mean([r["ms_mean"] for r in res]), "ms_max": float(max(r["ms_max"] for r in res)),
        "compute_s_mean": _mean([r["compute_s"] for r in res]),
        "wall_s_mean": _mean([r["wall_s"] for r in res]),
    }


def mcnemar_exact(a_succ, b_succ) -> dict:
    """配對成敗的精確 McNemar 檢定：不一致對 n01（a 敗 b 成）與 n10（a 成 b 敗），
    H0 下 n10 ~ Binomial(n01 + n10, 1/2)，雙尾 p。"""
    a, b = np.asarray(a_succ, bool), np.asarray(b_succ, bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    m = n10 + n01
    p = 1.0 if m == 0 else float(stats.binomtest(n10, m, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "p": p}


def paired_stats(trad: list[dict], rl: list[dict]) -> dict:
    """同情境配對比較（依 seed 對齊）：成功 McNemar；兩者皆成功的情境上 RL − 傳統 的週期/能耗/精度差。"""
    A = {r["seed"]: r for r in trad}
    B = {r["seed"]: r for r in rl}
    seeds = sorted(set(A) & set(B))
    out = {"n": len(seeds), "mcnemar": mcnemar_exact([A[s]["success"] for s in seeds],
                                                     [B[s]["success"] for s in seeds])}
    both = [s for s in seeds if A[s]["success"] and B[s]["success"]]
    out["n_both"] = len(both)
    for key in ("t_cycle", "E_cycle", "acc_mm", "tau_max_cycle"):
        d = np.array([B[s][key] - A[s][key] for s in both
                      if B[s][key] is not None and A[s][key] is not None], float)
        # 配對 t：差值零變異時 t 無定義（NaN）。Wilcoxon 只要有非零差值即有定義：
        # 差值全相同且非零（例如每情境都恰好多 2 J）是最一致的差異，不應回報為「未檢定」。
        pt = pw = float("nan")
        if d.size >= 2 and np.ptp(d) > 0:
            pt = float(stats.ttest_1samp(d, 0.0).pvalue)
        if d.size >= 2 and np.any(d != 0):
            pw = float(stats.wilcoxon(d).pvalue)
        ratio = None
        if d.size:
            base = np.array([A[s][key] for s in both if A[s][key] is not None and B[s][key] is not None])
            ratio = float(np.mean(d + base) / np.mean(base)) if np.mean(base) != 0 else None
        out[key] = {"n": int(d.size), "diff_mean": _mean(d), "diff_median": _pct(d, 50), "p_t": pt,
                    "p_wilcoxon": pw, "ratio_of_means": ratio}
    return out
