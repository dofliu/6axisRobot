"""T202 強化學習訓練：以 Stable-Baselines3 的 PPO / SAC 訓練 T201 reach 環境，記錄學習曲線並存 checkpoint。

演算法（皆為 SB3 2.x 實作，本模組只負責組態、評估、時間預算、存檔與續訓）：
* PPO（Schulman et al. 2017, "Proximal Policy Optimization Algorithms"）：on-policy、截斷比率目標
  L = E[min(ρ_t Â_t, clip(ρ_t, 1−ε, 1+ε) Â_t)]，優勢以 GAE(γ, λ)（Schulman et al. 2016）估計。
* SAC（Haarnoja et al. 2018, "Soft Actor-Critic ..."；自動溫度 2018b）：off-policy 最大熵
  J = Σ E[r_t + α H(π(·|s_t))]，雙 Q 取最小值、目標網路 Polyak 平均 τ、溫度 α 自動調整到目標熵 −dim(A)。

學習曲線：每 eval_freq 個環境步以「固定」評估目標集（eval_seeds，與 T201/T202 最終測試集不重疊）
做確定性（取均值動作）評估，記錄成功率、平均回報、末距離、成功時間；以（成功率, 平均回報）字典序選最佳模型存
models/<name>_best.zip，並在結束時存 models/<name>_last.zip（含續訓所需的網路與最佳化器狀態，
SAC 的回放緩衝不存：檔案會 > 50MB，續訓時重新收集）。
時間預算：wall_budget_s 到時由回呼中止 learn()（CLAUDE.md：單次執行訓練 ≲ 40 分鐘）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .rlenv import ReachEnv, run_episode

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
EVAL_SEEDS = list(range(5000, 5050))  # 學習曲線用固定評估集（T201 測試集為 1000–1199）

# 預設超參數（SB3 / rl-baselines3-zoo 對 PyBullet 機械手臂 reach 類任務常用值，γ 依 100 步視界取 0.98）
HPARAMS = {
    "ppo": dict(learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.98, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.0, policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0)),
    "sac": dict(learning_rate=3e-4, buffer_size=300_000, batch_size=256, gamma=0.98, tau=0.005,
                learning_starts=2_000, train_freq=1, gradient_steps=1, ent_coef="auto",
                policy_kwargs=dict(net_arch=[256, 256])),
}


HPARAMS["sacbc"] = dict(HPARAMS["sac"])  # T204：SAC＋示範 Q-filter BC（sixaxis/sacbc.py）


def _algo(algo: str):
    from stable_baselines3 import PPO, SAC

    if algo == "sacbc":
        from .sacbc import SACBC

        return SACBC
    return {"ppo": PPO, "sac": SAC}[algo]


class SB3Policy:
    """把 SB3 模型包成 T201 `run_episode` 的策略介面（確定性：取高斯均值 / tanh 均值）。"""

    def __init__(self, model, deterministic: bool = True):
        self.model, self.deterministic = model, deterministic

    def reset(self):
        pass

    def __call__(self, obs):
        a, _ = self.model.predict(obs, deterministic=self.deterministic)
        return a


def evaluate(model, env, seeds) -> dict:
    """在固定種子集上確定性評估，回傳彙總指標（reach：T201 指標；pick：另加抓取/抬升/保持指標）。"""
    pol = SB3Policy(model)
    from .rlplace import PlaceEnv

    if isinstance(env, PlaceEnv):
        from .rlplace import run_place_episode

        res = [run_place_episode(env, pol, s) for s in seeds]
        ts = [r["t_success"] for r in res if r["t_success"] is not None]
        return {
            "success_rate": float(np.mean([r["success"] for r in res])),
            "collision_rate": float(np.mean([r["collision"] for r in res])),
            "drop_rate": float(np.mean([r["drop"] for r in res])),
            "grasp_rate": float(np.mean([r["t_grasp"] is not None for r in res])),
            "place_rate": float(np.mean([r["t_place"] is not None for r in res])),
            "return_mean": float(np.mean([r["return"] for r in res])),
            "hold_frac_mean": float(np.mean([r["hold_frac"] for r in res])),
            "e_xy_final_mean_mm": 1e3 * float(np.mean([r["e_xy_final"] for r in res])),
            "d_final_mean_mm": float("nan"),
            "t_success_mean": float(np.mean(ts)) if ts else None,
            "tau_ratio_max": float(np.max([r["tau_ratio"] for r in res])),
        }
    if isinstance(env, ReachEnv):
        res = [run_episode(env, pol, s) for s in seeds]
    else:
        from .rlpick import run_pick_episode

        res = [run_pick_episode(env, pol, s) for s in seeds]
        ts = [r["t_success"] for r in res if r["t_success"] is not None]
        return {
            "success_rate": float(np.mean([r["success"] for r in res])),
            "collision_rate": float(np.mean([r["collision"] for r in res])),
            "drop_rate": float(np.mean([r["drop"] for r in res])),
            "grasp_rate": float(np.mean([r["t_grasp"] is not None for r in res])),
            "return_mean": float(np.mean([r["return"] for r in res])),
            "hold_frac_mean": float(np.mean([r["hold_frac"] for r in res])),
            "h_final_mean_mm": 1e3 * float(np.mean([r["h_final"] for r in res])),
            "d_final_mean_mm": float("nan"),
            "t_success_mean": float(np.mean(ts)) if ts else None,
            "tau_ratio_max": float(np.max([r["tau_ratio"] for r in res])),
        }
    ts = [r["t_success"] for r in res if r["t_success"] is not None]
    return {
        "success_rate": float(np.mean([r["success"] for r in res])),
        "collision_rate": float(np.mean([r["collision"] for r in res])),
        "return_mean": float(np.mean([r["return"] for r in res])),
        "d_final_mean_mm": 1e3 * float(np.mean([r["d_final"] for r in res])),
        "t_success_mean": float(np.mean(ts)) if ts else None,
        "tau_ratio_max": float(np.max([r["tau_ratio"] for r in res])),
    }


def _make_callback(eval_env, eval_seeds, eval_freq, budget_s, name, models_dir, log, t_start, cur=None):
    from stable_baselines3.common.callbacks import BaseCallback

    class EvalBudget(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = 0
            self.best = (-1.0, -np.inf)

        def _eval(self):
            t0 = time.perf_counter()
            m = evaluate(self.model, eval_env, eval_seeds)
            eps = list(self.model.ep_info_buffer)
            m.update({
                "timesteps": int(self.model.num_timesteps),
                "wall_s": time.perf_counter() - t_start,
                "eval_s": time.perf_counter() - t0,
                "train_success": float(np.mean([e.get("success", 0.0) for e in eps])) if eps else None,
                "train_return": float(np.mean([e["r"] for e in eps])) if eps else None,
            })
            if cur is not None:
                self._curriculum(m)
            log["curve"].append(m)
            key = (m["success_rate"], m["return_mean"])
            if key > self.best:
                self.best = key
                self.model.save(models_dir / f"{name}_best")
                log["best"] = dict(m)
            print(f"[{name}] t={m['timesteps']:>8d} wall={m['wall_s']:7.1f}s succ={m['success_rate']:.2f} "
                  f"ret={m['return_mean']:8.2f} d={m['d_final_mean_mm']:6.1f}mm "
                  f"h={m.get('h_final_mean_mm', 0):6.1f}mm",
                  flush=True)

        def _curriculum(self, m):
            """課程升級：階段評估集（確定性）成功率 ≥ threshold，
            或 wall 時間超過 force_frac[k]·預算 → 下一階。"""
            k = cur["stage"]
            m["stage"] = k
            if k >= len(cur["stages"]) - 1:
                return
            cur["stage_env"].set_stage(k, cur["stages"])
            ms = evaluate(self.model, cur["stage_env"], cur["eval_seeds"])
            m["stage_success"] = ms["success_rate"]
            frac = (m["wall_s"] - cur["wall0"]) / max(cur["budget"], 1e-9)
            if ms["success_rate"] >= cur["threshold"] or frac >= cur["force_frac"][k]:
                cur["stage"] = k + 1
                cur["train_env"].set_stage(k + 1, cur["stages"])
                forced = bool(ms["success_rate"] < cur["threshold"])
                sw = {"to": k + 1, "timesteps": m["timesteps"], "wall_s": m["wall_s"],
                      "stage_success": ms["success_rate"], "forced": forced}
                log["curriculum"]["switches"].append(sw)
                print(f"[{name}] curriculum -> stage {k + 1} (succ {ms['success_rate']:.2f})", flush=True)
            log["curriculum"]["stage"] = cur["stage"]

        def _on_step(self) -> bool:
            if self.model.num_timesteps >= self.next_eval:
                self._eval()
                self.next_eval += eval_freq
            return time.perf_counter() - t_start < budget_s

        def _on_training_end(self):
            if not log["curve"] or log["curve"][-1]["timesteps"] != self.model.num_timesteps:
                self._eval()

    return EvalBudget()


def train(
    algo: str = "sac",
    action_mode: str = "ee",
    total_timesteps: int = 300_000,
    wall_budget_s: float = 1200.0,
    eval_freq: int = 10_000,
    eval_seeds=EVAL_SEEDS,
    seed: int = 0,
    name: str | None = None,
    models_dir: Path = MODELS,
    resume: bool = False,
    hparams: dict | None = None,
    env_kwargs: dict | None = None,
    torch_threads: int = 1,
    task: str = "reach",
    demo_episodes: int = 0,
    demo_noise: float = 0.15,
    curriculum: dict | None = None,
    init_from: str | Path | None = None,
    warmup_steps: int = 0,
    asym: bool = False,
) -> dict:
    """訓練一個組態並回傳紀錄（學習曲線、最佳評估、耗時、超參數）。

    task="pick" 時用 T203 `PickEnv`（action_mode 只作名稱用，動作固定為 TCP 速度＋夾爪）；
    task="place" 用 T204 `PlaceEnv`；task="randplace" 用 T205 `RandPlaceEnv`
    （隨機姿態＋domain randomization）；task="obstplace" 用 T206 `ObstPlaceEnv`（走廊障礙物）。
    demo_episodes > 0（僅 SAC、非續訓）：學習前以加噪腳本示範（成功回合）預填回放緩衝
    （DDPGfD／Nair et al. 2018），learning_starts 歸零，示範轉移與自身經驗同等抽樣。
    curriculum（僅 obstplace）：{"threshold": 0.5, "eval_seeds": [...], "force_frac": [0.3, 0.6]}，
    訓練環境由 `rlobst.CURRICULUM` 第 0 階開始，每次評估時在該階段評估集確定性評估，成功率 ≥ threshold
    或累計 wall 時間 ≥ force_frac[k]·wall_budget_s 即升下一階；學習曲線（eval_seeds）始終在標準分佈上評估，
    示範一律在標準分佈上收集。
    resume=True 時讀 models/<name>_last.zip 接續（num_timesteps 累加，學習曲線附加到既有 <name>_log.json）。
    task="perceptplace" 用 T302b `perception.PerceptRandPlaceEnv`（觀測物件狀態來自估測器誤差模型）。
    init_from（非續訓）：由既有模型（網路、最佳化器狀態與溫度 α）開始微調；num_timesteps 歸零、新紀錄，
    回放緩衝重新建立（有示範則先預填，且 learning_starts 歸零）。第一次評估（t = 0）即為起始模型，
    因此 best 至少等於起始模型在評估集上的表現。
    warmup_steps > 0（init_from／續訓的 off-policy 模型）：梯度更新前，先以起點策略（隨機性動作，同 SAC 探索）
    在訓練環境收集 warmup_steps 個轉移預填回放緩衝。T302b 實測：只有示範的小緩衝（1.6 萬轉移）立即更新時，
    critic 對示範分布過擬合，起點 76–86 % 的策略 1 萬步內崩到 22–54 %（微調崩潰；同 offline-to-online RL
    文獻，例如 Nakamoto et al. 2023 Cal-QL、Ball et al. 2023 RLPD 以大量既有資料穩定初期更新）。
    asym=True（SAC，env 觀測為 [策略 42 | 真值 42]，例如 PerceptRandPlaceEnv(privileged=True)）：
    非對稱 actor-critic（`sixaxis/asym.py`）；有 init_from 時 actor 與 critic 權重由一般 42 維存檔完整複製。
    存檔仍是非對稱模型；用 `asym.to_standard` 匯出 42 維模型供評估。
    """
    import torch
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(torch_threads)
    name = name or f"{algo}_{action_mode}"
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(env_kwargs or {})
    hp = dict(HPARAMS[algo])
    hp.update(hparams or {})

    if task == "pick":
        from .rlpick import PickEnv

        def make_env():
            return PickEnv(**env_kwargs)
    elif task == "place":
        from .rlplace import PlaceEnv

        def make_env():
            return PlaceEnv(**env_kwargs)
    elif task == "randplace":
        from .rlrand import RandPlaceEnv

        def make_env():
            return RandPlaceEnv(**env_kwargs)
    elif task == "obstplace":
        from .rlobst import ObstPlaceEnv

        def make_env():
            return ObstPlaceEnv(**env_kwargs)
    elif task == "perceptplace":
        from .perception import PerceptRandPlaceEnv

        def make_env():
            return PerceptRandPlaceEnv(**env_kwargs)
    else:
        def make_env():
            return ReachEnv(action_mode=action_mode, **env_kwargs)
    env = Monitor(make_env(), info_keywords=("success",))
    log_path = models_dir / f"{name}_log.json"
    cur = None
    if curriculum is not None:
        from .rlobst import CURRICULUM
        prev = json.loads(log_path.read_text()).get("curriculum") if resume and log_path.exists() else None
        cur = {"stages": CURRICULUM, "threshold": 0.5, "eval_seeds": list(range(6000, 6030)),
               "force_frac": [0.3, 0.6], **curriculum}
        cur["stage"] = prev["stage"] if prev else 0
        cur["train_env"] = env.unwrapped
        cur["stage_env"] = make_env()
        cur["budget"] = wall_budget_s
        env.unwrapped.set_stage(cur["stage"], cur["stages"])
    env.reset(seed=seed)
    eval_env = make_env()
    cls = _algo(algo)
    last = models_dir / f"{name}_last.zip"
    if resume and last.exists():
        model = cls.load(last, env=env)
        log = json.loads(log_path.read_text()) if log_path.exists() else {"curve": []}
        wall0 = log["curve"][-1]["wall_s"] if log["curve"] else 0.0
    elif init_from is not None and asym:
        from .asym import from_standard

        model = from_standard(init_from, env, seed=seed, **hp)
        if demo_episodes > 0:
            model.learning_starts = 0
        log, wall0 = {"curve": [], "init_from": str(Path(init_from).name), "asym": True}, 0.0
    elif init_from is not None:
        # hparams 覆寫（例如較小學習率）須在 load 時傳入：load 以存檔的超參數重建模型，
        # 事後改 hp 不會生效（學習率排程在 _setup_model 由 learning_rate 建立）
        model = cls.load(Path(init_from), env=env, device="cpu", **(hparams or {}))
        model.set_random_seed(seed)
        model.num_timesteps = 0
        if demo_episodes > 0:
            model.learning_starts = 0
        log, wall0 = {"curve": [], "init_from": str(Path(init_from).name)}, 0.0
    else:
        if demo_episodes > 0 and algo == "sac":
            hp["learning_starts"] = 0
        policy = "MlpPolicy"
        if asym:  # 非對稱 actor-critic 從頭訓練（env 觀測 [策略 42 | 真值 42]）
            from .asym import AsymSACPolicy

            policy = AsymSACPolicy
        model = cls(policy, env, seed=seed, verbose=0, **hp)
        log, wall0 = {"curve": []}, 0.0
    if demo_episodes > 0:  # 續訓時回放緩衝未存檔 → 重新收集示範（同種子，決定性）
        log["demo"] = _prefill(model, make_env, demo_episodes, demo_noise, seed, separate=algo == "sacbc")
    if warmup_steps > 0:
        log["warmup"] = _warmup(model, make_env, warmup_steps, seed)
    if cur is not None:
        log.setdefault("curriculum", {"switches": []})
        log["curriculum"].update({"stage": cur["stage"], "threshold": cur["threshold"],
                                  "force_frac": list(cur["force_frac"]),
                                  "eval_seeds": [int(x) for x in cur["eval_seeds"]],
                                  "stages": [{k: list(v) if isinstance(v, tuple) else v
                                              for k, v in st.items()} for st in cur["stages"]]})
    log.update({"task": task, "algo": algo, "action_mode": action_mode, "seed": seed,
                "hparams": _jsonable(hp), "env_kwargs": env_kwargs,
                "eval_seeds": [int(s) for s in eval_seeds]})
    t_start = time.perf_counter() - wall0
    budget = wall0 + wall_budget_s
    if cur is not None:
        cur["wall0"] = wall0
    cb = _make_callback(eval_env, eval_seeds, eval_freq, budget, name, models_dir, log, t_start, cur)
    if resume and log["curve"]:
        if (models_dir / f"{name}_best.zip").exists():
            cb.best = (log["best"]["success_rate"], log["best"]["return_mean"])
        elif log.get("best") is not None:
            # 上一輪的 best 存檔不存在（例如只提交 _last.zip 續訓）：若沿用舊的 best 門檻，本輪評估都未超過時
            # 不會產生 _best.zip，log["best"] 卻指向不存在的檔案。改為本輪重新追蹤（第一次評估即存檔），
            # 上一輪紀錄保留在 log["best_prev_missing"]（QA 2026-12-06）
            log["best_prev_missing"] = log.pop("best")
        cb.next_eval = log["curve"][-1]["timesteps"] + eval_freq
    remaining = max(total_timesteps - model.num_timesteps, 1)
    model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=not resume)
    model.save(last)
    if "best" not in log and "best_prev_missing" in log:  # 本輪沒有任何評估：保留上一輪紀錄
        log["best"] = log["best_prev_missing"]
    if hasattr(model, "bc_stats"):
        log["bc_stats"] = model.bc_stats
    log["timesteps"] = int(model.num_timesteps)
    log["wall_s"] = time.perf_counter() - t_start
    log["completed"] = bool(model.num_timesteps >= total_timesteps)
    log_path.write_text(json.dumps(log, indent=1))
    env.close()
    eval_env.close()
    if cur is not None:
        cur["stage_env"].close()
    return log


def _prefill(model, make_env, n_episodes, noise, seed, separate: bool = False) -> dict:
    """把加噪腳本示範（只取成功回合）加入 off-policy 模型的回放緩衝；
    separate=True（SACBC）則放入示範專屬緩衝。"""
    from .rlplace import collect_demos

    t0 = time.perf_counter()
    denv = make_env()
    trans, n_ok, n_try = collect_demos(denv, n_episodes, noise=noise, seed0=20_000 + 1000 * seed)
    denv.close()
    if separate:
        model.set_demos(trans)
        return {"episodes": n_ok, "tried": n_try, "transitions": len(trans), "noise": noise,
                "wall_s": time.perf_counter() - t0, "separate": True}
    rb = model.replay_buffer
    for o, a, r, o2, term, trunc in trans:
        rb.add(o[None], o2[None], a[None], np.array([r], np.float32), np.array([term or trunc]),
               [{"TimeLimit.truncated": bool(trunc and not term)}])
    return {"episodes": n_ok, "tried": n_try, "transitions": len(trans), "noise": noise,
            "wall_s": time.perf_counter() - t0}


def _warmup(model, make_env, n_steps: int, seed: int, seed0: int | None = None) -> dict:
    """以模型目前的隨機性策略（deterministic=False，同 SAC 探索）收集 n_steps 個轉移加入回放緩衝
    （不做梯度更新）；回合種子 seed0 + k，預設 seed0 = 30 000 + 1000·seed
    （與示範 20 000 + 1000·seed、評估 5000–5049、測試 1000–1199 不重疊）。"""
    seed0 = 30_000 + 1000 * seed if seed0 is None else seed0
    t0 = time.perf_counter()
    env = make_env()
    rb = model.replay_buffer
    n, k, succ = 0, 0, []
    while n < n_steps:
        obs, _ = env.reset(seed=seed0 + k)
        term = trunc = False
        info = {}
        while not (term or trunc):
            a, _ = model.predict(obs, deterministic=False)
            obs2, r, term, trunc, info = env.step(a)
            rb.add(obs[None], obs2[None], np.asarray(a, np.float32)[None], np.array([r], np.float32),
                   np.array([term or trunc]), [{"TimeLimit.truncated": bool(trunc and not term)}])
            obs = obs2
            n += 1
        succ.append(bool(info.get("success")))
        k += 1
    env.close()
    return {"transitions": n, "episodes": k, "success_rate": float(np.mean(succ)),
            "wall_s": time.perf_counter() - t0}


def load(path, algo: str | None = None):
    """讀取存檔模型（不需環境即可 predict）。algo 未給時由檔名前綴判斷。"""
    path = Path(path)
    algo = algo or path.name.split("_")[0]
    return _algo(algo).load(path, device="cpu")


def _jsonable(d):
    out = {}
    for k, v in d.items():
        plain = isinstance(v, (int, float, str, list, type(None)))
        out[k] = _jsonable(v) if isinstance(v, dict) else (v if plain else str(v))
    return out
