"""T602 RL 運算預算縮放：以步數定義的分段訓練協定、預算點快照與排程。

背景（docs/papers/PLAN.md §7.1）：T207 採用的最終 RL 模型——T204 place（SAC＋示範）與
T205 randplace（DR、SAC＋示範）——是以每次 ≈ 2100 s 的訓練執行分段累積（`rltrain.train(resume=True)`）；
每段開始時回放緩衝清空、重新預填同一組示範（SAC 回放緩衝 > 50 MB，不入庫）。T602 把預算放大到 2×／4×／8×，
每條（任務, 種子）鏈需 12–16 段，故把舊協定改寫成**以步數定義**、與硬體速度無關、可重現的版本：

* 1× 預算 B₁（每種子環境步數）＝ T207 最終模型的訓練步數平均（`cost.training_ledger`：place 157 670、
  randplace 276 615，PLAN §7.1），取整為 place 158 000、randplace 276 000；預算點 B ∈ {1, 2, 4, 8}·B₁。
* 段長 R ＝ 舊協定每段的步數：place 112 000（T204 s1 兩段共 225 341 步）、randplace 138 000
  （T205 DR 三種子兩段共 270 926–281 640 步，平均每段 138 307）；第 k 段訓練全域步數 (kR, min((k+1)R, 8B₁)]。
  一段在 1 核上 ≈ 32／39 分鐘（實測 ≈ 15 ms/步，其中 SAC 梯度更新 ≈ 13 ms），
  符合每次執行 ≈ 40 分鐘的訓練上限。
* 跨段保存（只存權重，≈ 0.94 MB）：actor、critic、溫度 log α。第 k 段開始時：新建 SAC（種子 σ = s + 100k；
  k = 0 與 `rltrain.train` 從頭訓練逐位元相同）、載入權重、critic_target ← critic、Adam 動差歸零、
  回放緩衝清空後預填同一組示範（`rltrain._prefill`，回合種子 20 000 + 1000 s，與舊協定相同）。
  與舊協定的差異：舊協定另保留 Adam 動差與目標網路（完整 SB3 存檔 3.4 MB/段，84 段會使 repo 增加
  ≈ 290 MB），且每段以同一種子重設環境與探索亂數（各段重複同一串情境）；本協定每段換種子 σ。
* 學習曲線：每 10 000 個全域步數與每個預算點，在固定評估集 5000–5049（50 回合）做確定性評估；
  best 以（成功率, 平均回報）字典序（同 `rltrain` 的 `_best` 選法）。
* 預算點快照（只存 actor，≈ 0.32 MB）：last@B（第 B 步的策略）與 best≤B（B 以前評估最佳的策略，
  T207 採用的是此種）。
* 運算量：每段 wall 時間（1 核）累加為核·時；預算點的核·時＝之前各段 wall＋本段到 B 為止的 wall。

跨段回放緩衝（F008；協定 v3，預設關閉，關閉時與上述協定 v1 逐位元相同）：v1 每段清空緩衝，續訓後 critic 只在
16 000 筆示範的窄分布上更新，randplace 的成功率在邊界後崩落（QA 2026-12-23 的 2×2 分解：緩衝主效應 +0.30、
Adam／目標網路 −0.01）。`run_session(carry=...)` 在示範之後補回線上資料：
* carry="tail"（v3）：上一段以 `save_tail=N` 另存的最近 N 筆線上轉移（`pack_tail`：float16、
  next_obs 只存不能由下一筆還原的列、位元組重排＋LZMA）。
* carry="refill"（v3r）：不存任何資料，續訓開始時以 checkpoint 的隨機性策略重新收集 N 筆（不做梯度更新，
  `rltrain._warmup`；回合種子 `refill_seed0`）——以環境步數換 repo 容量。

排程：每次執行有 n_slots 個核（預設 4），每條鏈每次執行最多推進 1 段（段與段相依）；以「剩餘段數最多者優先」
選鏈（單位工時鏈的最短完工時間排程），`project_runs` 估計剩餘執行次數。
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rltrain import EVAL_SEEDS, HPARAMS, MODELS, _jsonable, _prefill, _warmup, evaluate

T602_DIR = MODELS / "t602"
MULTS = (1, 2, 4, 8)
TASKS = {
    # ledger：T207 最終模型訓練步數平均（PLAN §7.1、docs/test-reports/data/2026-12-19_T504.json）
    "place": dict(short="place", B1=158_000, R=112_000, ledger=157_670),
    "randplace": dict(short="rand", B1=276_000, R=138_000, ledger=276_615),
}
# 不屬於 T602 預算縮放、只借用同一套分段訓練的任務。T603：感知取放＋估測時效與動作歷史，只訓練一段
ALL_TASKS = {**TASKS, "histplace": dict(short="hist", B1=96_000, R=96_000)}
DEFAULT_CFG = dict(mults=list(MULTS), eval_freq=10_000, eval_seeds=list(EVAL_SEEDS), demo_episodes=100,
                   demo_noise=0.15, hparams={}, env_kwargs={})


@dataclass(frozen=True)
class Chain:
    task: str
    seed: int

    @property
    def name(self) -> str:
        return f"{ALL_TASKS[self.task]['short']}_s{self.seed}"

    @staticmethod
    def parse(name: str) -> Chain:
        short, s = name.rsplit("_s", 1)
        task = {v["short"]: k for k, v in ALL_TASKS.items()}[short]
        return Chain(task, int(s))


CHAINS = [Chain("randplace", s) for s in range(3)] + [Chain("place", s) for s in range(3)]


def config(task: str, **over) -> dict:
    """鏈的完整組態（存入紀錄；續訓時必須相同）。"""
    t = ALL_TASKS[task]
    cfg = {"task": task, "B1": t["B1"], "R": t["R"], **DEFAULT_CFG}
    cfg.update(over)
    cfg["mults"] = [int(m) for m in cfg["mults"]]
    cfg["eval_seeds"] = [int(s) for s in cfg["eval_seeds"]]
    return cfg


def budget_points(cfg: dict) -> list[int]:
    return [int(m * cfg["B1"]) for m in cfg["mults"]]


def session_bounds(cfg: dict) -> list[tuple[int, int]]:
    """各段的全域步數區間 (t0, t1]；最後一段可能較短（到 max(mults)·B₁ 為止）。"""
    t_end = budget_points(cfg)[-1]
    out, t0 = [], 0
    while t0 < t_end:
        t1 = min(t0 + cfg["R"], t_end)
        out.append((t0, t1))
        t0 = t1
    return out


def make_env(task: str, env_kwargs: dict | None = None):
    kw = dict(env_kwargs or {})
    if task == "place":
        from .rlplace import PlaceEnv

        return PlaceEnv(**kw)
    if task == "randplace":
        from .rlrand import RandPlaceEnv

        return RandPlaceEnv(**kw)
    if task == "histplace":
        from .rlhist import HistPerceptPlaceEnv

        return HistPerceptPlaceEnv(**kw)
    raise ValueError(task)


def _paths(models_dir: Path, name: str) -> dict[str, Path]:
    d = Path(models_dir)
    return {"log": d / f"{name}_log.json", "ckpt": d / f"{name}_ckpt.pt", "best": d / f"{name}_best.pt"}


def snapshot_path(models_dir: Path, name: str, mult: int, kind: str) -> Path:
    """預算點快照：kind ∈ {"last", "best"}。"""
    return Path(models_dir) / f"{name}_b{mult}_{kind}.pt"


def snap_path(snap_dir: Path, name: str, t: int) -> Path:
    """段內 actor 快照（`run_session(snap_dir=...)`；t＝全域步數）。"""
    return Path(snap_dir) / f"{name}_t{t}.pt"


def read_log(models_dir: Path, name: str) -> dict | None:
    p = _paths(models_dir, name)["log"]
    return json.loads(p.read_text()) if p.exists() else None


def status(chain: Chain, models_dir: Path = T602_DIR, **over) -> dict:
    cfg = config(chain.task, **over)
    log = read_log(models_dir, chain.name)
    bounds = session_bounds(cfg)
    done = len(log["sessions"]) if log else 0
    return {"name": chain.name, "task": chain.task, "seed": chain.seed, "sessions_done": done,
            "sessions_total": len(bounds), "remaining": len(bounds) - done,
            "timesteps": log["sessions"][-1]["t1"] if done else 0,
            "budgets_reached": sorted(int(m) for m in (log or {}).get("budgets", {})),
            "core_h": sum(s["wall_s"] for s in log["sessions"]) / 3600 if log else 0.0}


def boundary_effects(curve: list[dict], starts: list[int], w: int = 2, floor: float = 0.1,
                     min_dt: int = 0) -> dict:
    """段邊界效應的追蹤統計（第 2 輪段邊界診斷後，改以窗口平均對照段內波動，取代單點比較）。

    curve：評估紀錄（timesteps, success_rate）；starts：續訓的段起點 t0（第 k ≥ 1 段；t0 的評估屬於前一段）。
    * 邊界統計 d(t0) ＝ t0 之後前 w 次評估的平均 − t0 以前（含）最後 w 次評估的平均。
    * 段內對照：同一條曲線上前後 2w 次評估都在同一段內的每個位置 i，
      d_i ＝ mean(c[i+1..i+w]) − mean(c[i−w+1..i])；
      只取前窗平均 ≥ floor 者（策略尚未成功時沒有東西可掉，d ≡ 0 會把對照分布壓向 0）。
      對照含學習趨勢（段內平均為正），百分位 P(d_ctrl ≤ d) 低表示邊界的變化在段內少見。
    * min_dt：後窗只取 t − t0 ≥ min_dt 的評估（本協定評估在全域 10 000 的倍數，續訓後第一次評估離 t0 只有
      2 000／4 000 步；舊協定在 +10 000 步。min_dt = 10 000 使兩協定的後窗偏移相近）。
    * recover_dt：續訓後同一段內第一個成功率 ≥ 前窗平均的評估離 t0 的步數（None＝段內未恢復）。
    評估集 50 回合：單次評估的二項標準誤 ≤ 0.071，w = 2 的兩窗平均差的標準誤 ≤ 0.071。
    """
    pts = sorted((int(c["timesteps"]), float(c["success_rate"])) for c in curve)
    st = sorted(int(s) for s in starts)
    seg = [sum(t > s for s in st) for t, _ in pts]
    y = [p for _, p in pts]
    ctrl = []
    for i in range(w - 1, len(pts) - w):
        if len(set(seg[i - w + 1:i + w + 1])) == 1:
            before = float(np.mean(y[i - w + 1:i + 1]))
            if before >= floor:
                ctrl.append(float(np.mean(y[i + 1:i + w + 1])) - before)
    out = []
    for s in st:
        idx = [i for i, (t, _) in enumerate(pts) if t <= s]
        if not idx:
            continue
        j = idx[-1]
        if j - w + 1 < 0:
            continue
        sb = seg[j - w + 1:j + 1]
        ia = [i for i in range(j + 1, len(pts)) if seg[i] == seg[j] + 1 and pts[i][0] - s >= min_dt][:w]
        if len(set(sb)) != 1 or len(ia) < w:
            continue  # 兩窗須各自完整落在邊界前後的段內
        b, a = y[j - w + 1:j + 1], [y[i] for i in ia]
        d = float(np.mean(a) - np.mean(b))
        # 恢復：續訓後同一段內第一個 ≥ 前窗平均的評估（離 t0 的步數；段內未恢復為 None）
        rec = next((pts[i][0] - s for i in range(j + 1, len(pts)) if seg[i] == seg[j] + 1
                    and y[i] >= float(np.mean(b)) - 1e-12), None)
        out.append({"t0": s, "before": b, "after": a, "after_dt": [pts[i][0] - s for i in ia],
                    "d": d, "pct": float(np.mean([c <= d for c in ctrl])) if ctrl else None,
                    "recover_dt": rec})
    c = np.array(ctrl, float)
    return {"w": w, "floor": floor, "min_dt": min_dt, "boundaries": out, "control": ctrl,
            "control_summary": {"n": int(c.size), "mean": float(c.mean()) if c.size else None,
                                "sd": float(c.std(ddof=1)) if c.size > 1 else None,
                                "p05": float(np.quantile(c, 0.05)) if c.size else None,
                                "min": float(c.min()) if c.size else None}}


def scaling_pairs(prev: dict[str, str], now: dict[str, str]) -> dict:
    """同一條鏈相鄰預算點（m/2 → m）在同一批測試情境上的逐回合配對比較（第 4 輪起，縮放的主要檢定）。

    prev／now：鏈名 → 成敗字串（'1'＝成功，依測試種子順序，兩點同一批情境）；只比較兩者皆有的鏈。
    每鏈：精確 McNemar（n10＝前一點成、這一點敗；n01＝前敗後成）；合併：各鏈情境串接後的 McNemar
    （同一情境在不同鏈視為不同配對，種子間差異由逐鏈差的種子彙總表達）；diff＝逐鏈成功率差（後 − 前）。"""
    from sixaxis.compare import mcnemar_exact
    from sixaxis.stats import seed_summary

    names = [n for n in now if n in prev]
    if not names:
        return {"chains": [], "per_chain": {}, "pooled": None, "diff": None}
    per = {}
    for n in names:
        a, b = prev[n], now[n]
        if len(a) != len(b):
            raise ValueError(f"{n}: 兩個預算點的情境數不同（{len(a)} vs {len(b)}）")
        per[n] = {**mcnemar_exact([x == "1" for x in a], [x == "1" for x in b]),
                  "rate_prev": a.count("1") / len(a), "rate_now": b.count("1") / len(b)}
    a = "".join(prev[n] for n in names)
    b = "".join(now[n] for n in names)
    return {"chains": names, "per_chain": per,
            "pooled": {**mcnemar_exact([x == "1" for x in a], [x == "1" for x in b]),
                       "rate_prev": a.count("1") / len(a), "rate_now": b.count("1") / len(b), "n": len(a)},
            "diff": seed_summary([per[n]["rate_now"] - per[n]["rate_prev"] for n in names])}


def plan_slots(remaining: dict[str, int], n_slots: int = 4) -> list[str]:
    """這次執行要推進的鏈：剩餘段數最多者優先（同數時依 dict 順序），每鏈最多 1 段。"""
    order = sorted((k for k, v in remaining.items() if v > 0), key=lambda k: -remaining[k])
    return order[:n_slots]


def project_runs(remaining: dict[str, int], n_slots: int = 4) -> int:
    """依 `plan_slots` 反覆排程，完成全部段所需的執行次數。"""
    rem, runs = dict(remaining), 0
    while any(v > 0 for v in rem.values()):
        for k in plan_slots(rem, n_slots):
            rem[k] -= 1
        runs += 1
    return runs


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _clone(sd) -> dict:
    return {k: v.detach().clone() for k, v in sd.items()}


def _new_model(task: str, env, seed: int, hparams: dict, buffer_size: int | None = None):
    from stable_baselines3 import SAC

    hp = dict(HPARAMS["sac"])
    hp.update(hparams or {})
    hp["learning_starts"] = 0  # 有示範預填（同 rltrain.train(demo_episodes > 0)）
    if buffer_size is not None:
        hp["buffer_size"] = buffer_size
    return SAC("MlpPolicy", env, seed=seed, verbose=0, **hp), hp


def load_weights(model, ckpt: dict) -> None:
    """載入跨段權重：actor、critic（critic_target ← critic）、log α；最佳化器維持新建狀態（動差為 0）。"""
    import torch

    model.policy.actor.load_state_dict(ckpt["actor"])
    model.policy.critic.load_state_dict(ckpt["critic"])
    model.policy.critic_target.load_state_dict(ckpt["critic"])
    with torch.no_grad():
        model.log_ent_coef.copy_(ckpt["log_ent_coef"])


def load_actor(path, task: str, env=None, env_kwargs: dict | None = None):
    """讀 actor 快照，回傳可 `predict` 的 SB3 SAC（回放緩衝 1，只供評估）。"""
    import torch

    env = env if env is not None else make_env(task, env_kwargs)
    model, _ = _new_model(task, env, 0, {}, buffer_size=1)
    model.policy.actor.load_state_dict(torch.load(Path(path), weights_only=True))
    return model


# ---- 預算點的 200 情境測試評估（與 T207 同情境、同環境、同指標） ----
TEST_SEEDS = list(range(1000, 1200))  # T207 的 200 個測試情境（compare.SEEDS）
TEST_ENV = {"place": {}, "randplace": {"dr": True}}  # compare.make 建立的測試環境（randplace 開 DR）
OLD_RL = {"place": "sac_place_demo_s{}", "randplace": "sac_rand_demo_s{}"}  # T207a 評估的舊 1× 模型（依種子）
TIMING_KEYS = ("ms_mean", "ms_max", "compute_s", "wall_s")  # 牆鐘量測，重現比對時排除


def eval_actor(actor_state: dict, task: str, seeds=TEST_SEEDS) -> list[dict]:
    """actor 權重在 T207 測試情境上逐回合評估：`compare.run_compare_episode`（成功、週期、放置精度、
    能耗、力矩使用率），環境同 `compare.make(task, ...)`。確定性策略只用 actor（SAC 的 `predict`
    取 tanh(μ)），故 actor 權重相同 ⇒ 與 T207a 載入完整 SB3 存檔的評估逐回合相同（tests/test_budget.py）。"""
    from .compare import run_compare_episode
    from .rltrain import SB3Policy

    env = make_env(task, TEST_ENV[task])
    model, _ = _new_model(task, env, 0, {}, buffer_size=1)
    model.policy.actor.load_state_dict(actor_state)
    pol = SB3Policy(model)
    try:
        return [run_compare_episode(task, env, pol, int(s)) for s in seeds]
    finally:
        env.close()


def old_actor(task: str, seed: int) -> dict:
    """T207a 採用的舊 1× 模型（models/<OLD_RL>_best.zip）的 actor 權重。"""
    from .rltrain import load

    return _clone(load(MODELS / f"{OLD_RL[task].format(seed)}_best.zip", "sac").policy.actor.state_dict())


def old_steps(model: str) -> dict:
    """舊模型實際訓練步數（紀錄最後一次評估）與 _best.zip 的步數（best 選法同 rltrain：
    成功率、平均回報字典序）。T207 的 place 舊 s0 只訓練了一段（90 000 步，best 在 60 000）——
    不是 1× 的同預算對照（第 4 輪發現）。"""
    p = MODELS / f"{model}_log.json"
    if not p.exists():
        return {}
    cv = json.loads(p.read_text())["curve"]
    b = max(cv, key=lambda c: (c["success_rate"], c["return_mean"]))
    return {"train_steps": int(cv[-1]["timesteps"]), "best_steps": int(b["timesteps"])}


def eqold_path(models_dir: Path, name: str, kind: str) -> Path:
    """等步數對照快照：kind ∈ {"last", "best", "meta"}（meta 為 JSON）。"""
    return Path(models_dir) / (f"{name}_eqold.json" if kind == "meta" else f"{name}_eqold_{kind}.pt")


def save_eqold(models_dir: Path, name: str, old: dict, tol: float = 0.02) -> dict | None:
    """舊模型的訓練步數不在預算點上時（T207 的 place 舊 s1 訓練 225 341 步＝1.43×B₁），
    預算點快照不是同步數對照。若鏈目前 checkpoint 的步數 t 與舊模型訓練步數 T_old 相差 ≤ tol·T_old，
    把 checkpoint 的 actor（last@t）與目前的 best actor（best≤t，選法同舊模型的 _best）另存為
    只含 actor 的快照＋meta——checkpoint／best 會被下一段覆寫，只有在這一段結束後才取得到。
    已存在則不覆寫（回傳既有 meta）；不在容許範圍回傳 None。
    old ＝ {"model", "train_steps", "best_steps"}（`old_steps`）。"""
    import torch

    models_dir = Path(models_dir)
    meta_p = eqold_path(models_dir, name, "meta")
    if meta_p.exists():
        return json.loads(meta_p.read_text())
    log = read_log(models_dir, name)
    if not log or not log["sessions"] or not old.get("train_steps"):
        return None
    t = int(log["sessions"][-1]["t1"])
    if abs(t - old["train_steps"]) > tol * old["train_steps"]:
        return None
    paths = _paths(models_dir, name)
    ck = torch.load(paths["ckpt"], weights_only=True)
    if int(ck["num_timesteps"]) != t:
        raise RuntimeError(f"{name}: checkpoint 步數 {ck['num_timesteps']} 與紀錄 {t} 不符")
    torch.save(_clone(ck["actor"]), eqold_path(models_dir, name, "last"))
    torch.save(torch.load(paths["best"], weights_only=True), eqold_path(models_dir, name, "best"))
    meta = {"name": name, "timesteps": t, "best_timesteps": int(log["best"]["timesteps"]),
            "best_evalset_success": log["best"]["success_rate"],
            "last_evalset_success": next((c["success_rate"] for c in reversed(log["curve"])
                                          if c["timesteps"] == t), None),
            "core_h": sum(s["wall_s"] for s in log["sessions"]) / 3600, "tol": tol,
            "old_model": old["model"], "old_train_steps": int(old["train_steps"]),
            "old_best_steps": int(old["best_steps"]),
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    meta_p.write_text(json.dumps(meta, indent=1))
    return meta


def save_eqold_chain(chain: Chain, models_dir: Path = T602_DIR, tol: float = 0.02) -> dict | None:
    """`save_eqold` 對鏈的同種子 T207 舊模型（`OLD_RL`；無舊模型紀錄回傳 None）。
    訓練每段結束與報告都會呼叫（冪等）。"""
    old = OLD_RL[chain.task].format(chain.seed)
    st = old_steps(old)
    return save_eqold(models_dir, chain.name, {"model": old, **st}, tol) if st else None


# ---- 跨段回放緩衝（F008，協定 v3／v3r） ----
TAIL_N = 40_000  # QA 2026-12-23 選項 D：N = 40 000 達門檻、20 000 未達
CARRY = {None: "v1", "tail": "v3", "refill": "v3r"}


def tail_path(models_dir: Path, name: str) -> Path:
    return Path(models_dir) / f"{name}_tail.xz"


def refill_seed0(seed: int, k: int) -> int:
    """重新收集的回合種子起點（第 k 段）：與示範（20 000 起）、暖機（30 000 起）、評估／測試種子及各段不重疊
    （每段 ≤ 10 000 回合）。"""
    return 1_000_000 + 1_000_000 * seed + 10_000 * k


def _f16(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        y = np.asarray(x).astype(np.float16)
    if not np.isfinite(y).all():
        raise ValueError("轉移含 float16 無法表示的值（|x| > 65 504 或非有限值）")
    return y


def _shuffle(x: np.ndarray) -> bytes:
    """(n, d) float16 → 逐欄、高低位元組分開排列（同一觀測分量的時間序列相鄰，壓縮率較高；無失真）。"""
    return np.ascontiguousarray(x.T).view(np.uint8).reshape(-1, 2).T.tobytes()


def _unshuffle(buf: bytes, n: int, d: int) -> np.ndarray:
    b = np.frombuffer(buf, np.uint8).reshape(2, -1).T
    return np.ascontiguousarray(b).view(np.float16).reshape(d, n).T


def pack_tail(rb, n: int, first: int, meta: dict | None = None) -> bytes:
    """回放緩衝 rb（未繞回）中最近 n 筆線上轉移（位置 ≥ first；first 之前是示範，續訓時重新產生故不存）
    → 壓縮位元組。obs、action、reward 以 float16 儲存；next_obs 與下一筆 obs 相同者不存（回合內連續）。"""
    import lzma

    if rb.full or rb.n_envs != 1:
        raise ValueError("只支援未繞回、單一環境的回放緩衝")
    b = int(rb.pos)
    a = max(int(first), b - int(n))
    if b - a <= 0:
        raise ValueError("沒有線上轉移可存")
    obs, nxt = rb.observations[a:b, 0], rb.next_observations[a:b, 0]
    act, rew = rb.actions[a:b, 0], rb.rewards[a:b]
    keep = np.ones(b - a, bool)
    keep[:-1] = (nxt[:-1] != obs[1:]).any(axis=1)
    parts = [_shuffle(_f16(obs)), _shuffle(_f16(nxt[keep])), _shuffle(_f16(act)), _shuffle(_f16(rew)),
             np.packbits(keep).tobytes(), np.packbits(rb.dones[a:b, 0] > 0.5).tobytes(),
             np.packbits(rb.timeouts[a:b, 0] > 0.5).tobytes()]
    head = {"n": b - a, "n_next": int(keep.sum()), "obs_dim": obs.shape[1], "act_dim": act.shape[1],
            "sizes": [len(p) for p in parts], "meta": _jsonable(meta or {})}
    h = json.dumps(head).encode()
    return lzma.compress(len(h).to_bytes(4, "little") + h + b"".join(parts), preset=6)


def unpack_tail(data: bytes) -> dict:
    """`pack_tail` 的反函數：緩衝各欄（連續量為 float16、旗標為 bool）與 meta。"""
    import lzma

    raw = lzma.decompress(data)
    m = int.from_bytes(raw[:4], "little")
    head = json.loads(raw[4:4 + m])
    pos, parts = 4 + m, []
    for s in head["sizes"]:
        parts.append(raw[pos:pos + s])
        pos += s
    n, d, da = head["n"], head["obs_dim"], head["act_dim"]
    bits = [np.unpackbits(np.frombuffer(p, np.uint8), count=n).astype(bool) for p in parts[4:]]
    obs = _unshuffle(parts[0], n, d)
    nxt = np.empty_like(obs)
    nxt[:-1] = obs[1:]
    nxt[bits[0]] = _unshuffle(parts[1], head["n_next"], d)
    return {"observations": obs, "next_observations": nxt, "actions": _unshuffle(parts[2], n, da),
            "rewards": _unshuffle(parts[3], n, 1), "dones": bits[1], "timeouts": bits[2],
            "meta": head["meta"]}


def restore_tail(rb, tail: dict) -> int:
    """把 `unpack_tail` 的轉移依時間順序接在緩衝目前內容（示範）之後；回傳筆數。"""
    n, a = len(tail["observations"]), int(rb.pos)
    if rb.full or a + n >= rb.buffer_size:
        raise ValueError(f"回放緩衝容量不足（{a} + {n} ≥ {rb.buffer_size}）")
    for key in ("observations", "next_observations", "actions"):
        getattr(rb, key)[a:a + n, 0] = tail[key]
    rb.rewards[a:a + n] = tail["rewards"]
    rb.dones[a:a + n, 0] = tail["dones"]
    rb.timeouts[a:a + n, 0] = tail["timeouts"]
    rb.pos = a + n
    return n


def run_session(task: str, seed: int, models_dir: Path = T602_DIR, torch_threads: int = 1,
                verbose: bool = True, carry: str | None = None, save_tail: int = 0, refill: int = TAIL_N,
                snap_dir: Path | None = None, init: dict | None = None, **over) -> dict:
    """訓練鏈 (task, seed) 的下一段（固定步數），存 checkpoint／best／預算點快照並回傳本段紀錄。

    carry：跨段回放緩衝（None＝協定 v1，清空；"tail"＝接回上一段存的線上轉移；"refill"＝以 checkpoint 策略重新
    收集 refill 筆）；第 0 段沒有上一段，carry 無作用。save_tail > 0：段末另存最近 save_tail 筆線上轉移
    （只讀緩衝、在訓練之後，不影響本段結果）。snap_dir：段內每次評估與段末的 actor 另存為
    `snap_path`（F008c 的段內驗證集評估用，不入庫）；只複製權重，不耗用亂數、不改變紀錄格式，
    訓練結果逐位元不變。init：第 0 段的起始權重（checkpoint 格式；T603 由既有策略接續），None＝隨機初始化。"""
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(torch_threads)
    chain = Chain(task, seed)
    name = chain.name
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = _paths(models_dir, name)
    cfg = config(task, **over)
    log = read_log(models_dir, name)
    if log is None:
        log = {"name": name, "task": task, "seed": seed, "cfg": _jsonable(cfg), "sessions": [], "curve": [],
               "best": None, "budgets": {}}
    elif log["cfg"] != _jsonable(cfg):
        raise ValueError(f"{name}: 組態與既有紀錄不同，不可接續（{log['cfg']} vs {cfg}）")
    bounds = session_bounds(cfg)
    k = len(log["sessions"])
    if k >= len(bounds):
        return {"name": name, "done": True}
    t0, t1 = bounds[k]
    sigma = seed + 100 * k
    pts = budget_points(cfg)
    wall_prev = sum(s["wall_s"] for s in log["sessions"])

    t_start, started = time.perf_counter(), time.gmtime()
    env = Monitor(make_env(task, cfg["env_kwargs"]), info_keywords=("success",))
    eval_env = make_env(task, cfg["env_kwargs"])
    model, hp = _new_model(task, env, sigma, cfg["hparams"])
    if k > 0:
        load_weights(model, torch.load(paths["ckpt"], weights_only=True))
    elif init is not None:
        load_weights(model, init)
    model.num_timesteps = t0
    demo = _prefill(model, lambda: make_env(task, cfg["env_kwargs"]), cfg["demo_episodes"], cfg["demo_noise"],
                    seed)
    n_demo = int(model.replay_buffer.pos)
    carried = None
    if carry not in CARRY:
        raise ValueError(f"carry 須為 {list(CARRY)}：{carry}")
    if carry is not None and k > 0:
        t_c = time.perf_counter()
        if carry == "tail":
            tail = unpack_tail(tail_path(models_dir, name).read_bytes())
            if tail["meta"].get("num_timesteps") != t0 or tail["meta"].get("name") != name:
                raise RuntimeError(f"{name}: 轉移存檔 {tail['meta']} 不是第 {k} 段起點 {t0} 的資料")
            carried = {"transitions": restore_tail(model.replay_buffer, tail)}
        else:
            carried = _warmup(model, lambda: make_env(task, cfg["env_kwargs"]), refill, seed,
                              refill_seed0(seed, k))
        carried.update({"kind": carry, "wall_s": time.perf_counter() - t_c})
    best_key = (log["best"]["success_rate"], log["best"]["return_mean"]) if log["best"] else (-1.0, -np.inf)
    best_actor = torch.load(paths["best"], weights_only=True) if log["best"] else None
    stats = {"evals": 0, "eval_s": 0.0}

    def snap(t: int) -> None:
        if snap_dir is not None:
            p = snap_path(snap_dir, name, t)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(_clone(model.policy.actor.state_dict()), p)

    class Cb(BaseCallback):
        def _on_step(self) -> bool:
            nonlocal best_key, best_actor
            t = int(self.model.num_timesteps)
            if t % cfg["eval_freq"] and t not in pts:
                return True
            te = time.perf_counter()
            m = evaluate(self.model, eval_env, cfg["eval_seeds"])
            eps = list(self.model.ep_info_buffer)
            m.update({"timesteps": t, "session": k, "wall_cum_s": wall_prev + time.perf_counter() - t_start,
                      "eval_s": time.perf_counter() - te,
                      "train_success": float(np.mean([e.get("success", 0.0) for e in eps])) if eps else None,
                      "train_return": float(np.mean([e["r"] for e in eps])) if eps else None})
            stats["evals"] += 1
            stats["eval_s"] += m["eval_s"]
            log["curve"].append(m)
            snap(t)
            key = (m["success_rate"], m["return_mean"])
            if key > best_key:
                best_key, best_actor = key, _clone(self.model.policy.actor.state_dict())
                torch.save(best_actor, paths["best"])
                log["best"] = dict(m)
            if t in pts:
                mult = cfg["mults"][pts.index(t)]
                actor = _clone(self.model.policy.actor.state_dict())
                torch.save(actor, snapshot_path(models_dir, name, mult, "last"))
                torch.save(best_actor, snapshot_path(models_dir, name, mult, "best"))
                log["budgets"][str(mult)] = {"timesteps": t, "core_h": m["wall_cum_s"] / 3600,
                                             "last": dict(m), "best": dict(log["best"])}
            if verbose:
                print(f"[{name}] k={k} t={t:>8d} succ={m['success_rate']:.2f} ret={m['return_mean']:8.2f} "
                      f"best={best_key[0]:.2f} wall={time.perf_counter() - t_start:7.1f}s", flush=True)
            return True

    t_learn = time.perf_counter()
    model.learn(total_timesteps=t1 - t0, callback=Cb(), reset_num_timesteps=False)
    learn_s = time.perf_counter() - t_learn
    if int(model.num_timesteps) != t1:
        raise RuntimeError(f"{name}: 段結束於 {model.num_timesteps}，預期 {t1}")
    torch.save({"actor": _clone(model.policy.actor.state_dict()),
                "critic": _clone(model.policy.critic.state_dict()),
                "log_ent_coef": model.log_ent_coef.detach().clone(), "num_timesteps": t1, "session": k},
               paths["ckpt"])
    snap(t1)
    if save_tail:
        tail_path(models_dir, name).write_bytes(
            pack_tail(model.replay_buffer, save_tail, n_demo,
                      {"name": name, "num_timesteps": t1, "session": k}))
    import gymnasium
    import stable_baselines3

    sess = {"k": k, "sigma": sigma, "t0": t0, "t1": t1, "wall_s": time.perf_counter() - t_start,
            "learn_s": learn_s,
            "step_ms": 1e3 * (learn_s - stats["eval_s"]) / (t1 - t0), "evals": stats["evals"],
            "eval_s": stats["eval_s"], "demo": demo, "ent_coef": float(np.exp(model.log_ent_coef.item())),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", started), "cpu": cpu_name(),
            "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__,
            "gymnasium": gymnasium.__version__, "hparams": _jsonable(hp)}
    if carry is not None:  # v1 的紀錄格式不變
        sess.update({"protocol": CARRY[carry], "carry": carried})
    if save_tail:
        sess["tail_saved"] = {"n": int(save_tail), "bytes": tail_path(models_dir, name).stat().st_size}
    log["sessions"].append(sess)
    paths["log"].write_text(json.dumps(log, indent=1))
    env.close()
    eval_env.close()
    return {"name": name, "done": False, **{k_: sess[k_] for k_ in ("k", "t0", "t1", "wall_s", "step_ms")},
            "best": log["best"]["success_rate"] if log["best"] else None}
