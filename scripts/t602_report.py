"""T602 報告資料：分段訓練進度（階段報告）＋與舊協定（T204/T205 最終模型）的學習曲線對照＋圖與動畫。

* 讀 models/t602/<鏈>_log.json：各段步數／wall／每步時間、學習曲線（評估集 5000–5049）、已到的預算點、排程預估；
* 第 0 段與 rltrain.train 從頭訓練逐位元相同（tests/test_budget.py），故與舊模型第一段（同種子、同超參數、同示範）
  在共同評估步數上應完全相同——逐點比對成功率與平均回報，量測硬體／版本變動下的重現性；
* 預算點評估（第 2 輪起）：已到達的預算點快照（best≤B、last@B）在 T207 的 200 個測試情境（種子 1000–1199、
  同 `compare.make` 環境、`compare.run_compare_episode` 指標）逐回合評估，與 T207a JSON 中同種子的舊 1× 模型
  與腳本基準配對比較（McNemar、種子間 t 區間）；舊 1× 模型另以同一管線（只取 actor）重評，逐回合比對 T207a
  （管線檢查）。逐回合結果快取在 data/t602_eval/（不入庫；鍵＝快照檔 SHA-256＋numpy 版本），JSON 只存成敗字串與彙總；
* 段末評估（第 6 輪起）：checkpoint 步數超過最高預算點的鏈，以 checkpoint 的 actor（last@t）在同一批 200 情境評估，
  與同鏈最高預算點的 last@B 同情境配對（`seg_end`；同任務、同步數的鏈合併）——checkpoint 會被下一段覆寫，JSON 記其 SHA-256；
* 預測檢查（第 6 輪起）：QA 2026-12-23 由 690 000 步 checkpoint 續訓的 v1 分支（docs/qa/data/2026-12-23_T602_boundary2x2.json）
  與 T602 第 5 段在共同評估步數上逐點比對（`prediction_check`）；
* 段邊界效應追蹤（第 3 輪起）：`budget.boundary_effects` 的窗口差 d（後 2 次 − 前 2 次評估平均）對同任務、
  同協定各鏈合併的段內對照取百分位（新協定與舊協定分開）；
* 前一輪的段末 checkpoint（第 8 輪起，--prev-ckpt <rev>）：某些鏈的 checkpoint 在前一輪之後已被覆寫時，由 git 的 <rev> 取回
  （`prev_ckpts`），與其他鏈同步數的 checkpoint 合成同一組段末評估；
* 縮放曲線（第 8 輪起，`scaling_curve`）：各輪量過的 last 點（預算點 last@B＋段末 last@t，段末取自各輪 JSON）依步數彙整；
* 第 8 輪的比較（2026-12-27 在任何 200 情境評估之前訂定；第七輪訓練的 place_s0／s1 2× 快照與段末 checkpoint 也還沒評估過）：
  主要比較只有 1 個——place 1× → 2× 的 last@B，3 條鏈合併的 McNemar 與配對差 95 % 區間（`vs_prev`），不需多重比較校正；
  次要比較＝段末評估各組（randplace 966 000、place 336 000、place 448 000 步；對同鏈 2× last@B），組內合併、各組間 Holm 校正；
  place 336 000 步離 2×（316 000）只有 20 000 步，用來看「同一段內短距離的波動」，不當成新的縮放點；
  rand_s0 的 4× 只有 1 條鏈，只描述、不下縮放結論；
* 圖：學習曲線（新協定實線、舊協定虛線、預算點）、預算點成功率、段邊界效應；動畫：rand_s0 的 actor 在 DR 測試情境的取放（兩視角）。

PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-21_T602        # JSON＋圖（含預算點評估）
PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-21_T602 --anim # 另做動畫
PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-21_T602 --no-eval  # 不做預算點評估
PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-22_T602_r3 --prev 2026-12-22_T602 --anim --anim-ckpt
  （--prev：與前一輪 JSON 的預算點評估逐回合比對；--anim-ckpt：動畫用目前 checkpoint 而非最高預算點快照；
    --anim-chain <鏈>：動畫的鏈，預設 rand_s0，第 5 輪起可用 place 鏈）
PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim 2026-12-27_T602_r8 --prev 2026-12-25_T602_r6 --prev-ckpt 879998a
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis.compare import mcnemar_exact, paired_stats, summarize  # noqa: E402
from sixaxis.rltrain import MODELS  # noqa: E402
from sixaxis.stats import seed_summary, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
EVAL_DIR = ROOT / "data" / "t602_eval"  # 逐回合評估快取（不入庫）
DIR = B.T602_DIR  # 鏈紀錄所在目錄
T207A = DATA / "2026-12-02_T207a.json"
QA_V1 = ROOT / "docs" / "qa" / "data" / "2026-12-23_T602_boundary2x2.json"  # v1 續訓分支（預測檢查）
GROUP_KEYS = ("success_rate", "collision_rate", "t_cycle_mean", "acc_mm_mean", "tau_max_mean", "E_cycle_mean")
# 舊協定（rltrain.train 分段續訓）的對應模型：同任務、同種子、同超參數與示範
OLD = {"rand_s0": "sac_rand_demo_s0", "rand_s1": "sac_rand_demo_s1", "rand_s2": "sac_rand_demo_s2",
       "place_s0": "sac_place_demo_s0", "place_s1": "sac_place_demo_s1"}


OLD_BUDGET_S = 2100.0  # 舊協定每段 wall 預算（scripts/t204_train.py、t205_train.py 的 --budget 預設）


def old_first_session(curve: list[dict]) -> list[dict]:
    """舊紀錄第一段：`rltrain` 的回呼每步先評估（到評估點時）再檢查 wall 預算，超過即結束該段，段末若剛評估過
    就不再評估——故第一段的最後一次評估＝第一個累計 wall_s ≥ 預算的評估（段末另評估時步數非 10 000 的倍數，
    例 T205 s0 的 138 729；剛好在評估點超過預算時段末即該評估點，例 T204 s1 的 90 000）。5 個舊紀錄皆符合。"""
    out = []
    for c in curve:
        out.append(c)
        if c["wall_s"] >= OLD_BUDGET_S:
            break
    return out


def compare_old(name: str, new_curve: list[dict]) -> dict | None:
    if name not in OLD:
        return None
    old = json.loads((MODELS / f"{OLD[name]}_log.json").read_text())
    first = old_first_session(old["curve"])
    t_end_old = first[-1]["timesteps"]
    new = {c["timesteps"]: c for c in new_curve if c["session"] == 0}
    rows = []
    for c in first:
        t = c["timesteps"]
        if t in new:
            n = new[t]
            rows.append({"t": t, "old_succ": c["success_rate"], "new_succ": n["success_rate"],
                         "old_ret": c["return_mean"], "new_ret": n["return_mean"]})
    d = [abs(r["old_ret"] - r["new_ret"]) for r in rows]
    first_div = next((r["t"] for r in rows if r["old_ret"] != r["new_ret"]), None)
    return {"old_model": OLD[name], "old_first_session_end": t_end_old, "old_hparams": old["hparams"],
            "old_total_timesteps": old["timesteps"], "rows": rows, "n_common": len(rows),
            "identical": bool(rows) and first_div is None, "first_divergence_t": first_div,
            "max_abs_ret_diff": max(d) if d else None,
            "old_curve": [[c["timesteps"], c["success_rate"], c["return_mean"]] for c in old["curve"]],
            "old_bfx": B.boundary_effects(old["curve"], [t_end_old] if len(first) < len(old["curve"]) else []),
            "old_bfx10": B.boundary_effects(old["curve"], [t_end_old] if len(first) < len(old["curve"]) else [],
                                            min_dt=10_000),
            "old_best": {k: old["best"][k] for k in ("timesteps", "success_rate", "return_mean")},
            "old_boundaries": old_boundaries(old["curve"])}


def boundaries(curve: list[dict], starts: list[int]) -> list[dict]:
    """段邊界：續訓前最後一次評估（t ≤ t0）與續訓後前兩次評估的評估集成功率。"""
    out = []
    for t0 in starts:
        before = [c for c in curve if c["timesteps"] <= t0]
        after = [c for c in curve if c["timesteps"] > t0][:2]
        if before and after:
            out.append({"t0": t0, "before": before[-1]["success_rate"],
                        "after": [[c["timesteps"] - t0, c["success_rate"]] for c in after]})
    return out


def old_boundaries(curve: list[dict]) -> list[dict]:
    """舊協定第一個段邊界（`old_first_session` 的最後一次評估；舊模型皆只有兩段）。"""
    first = old_first_session(curve)
    return boundaries(curve, [first[-1]["timesteps"]]) if len(first) < len(curve) else []


def boundary_track(chains: dict, key: str = "bfx", old_key: str = "old_bfx") -> dict:
    """段邊界效應追蹤（`budget.boundary_effects`，w = 2）：各邊界的 d 對同任務、同協定各鏈合併的段內對照取百分位。
    協定 new＝T602（Adam／目標網路重設、σ 換新），old＝T207 採用模型的舊協定（只有一個邊界）。
    key／old_key：bfx（後窗＝續訓後前 2 次評估）或 bfx10（後窗只取 t − t0 ≥ 10 000，兩協定偏移相近）。"""
    out = {}
    for task in B.TASKS:
        for proto in ("new", "old"):
            rows, ctrl = [], []
            for name, ch in chains.items():
                if B.Chain.parse(name).task != task:
                    continue
                bf = ch.get(key) if proto == "new" else (ch.get("old") or {}).get(old_key)
                if not bf:
                    continue
                ctrl += bf["control"]
                rows += [{"chain": name, "model": None if proto == "new" else ch["old"]["old_model"], **b}
                         for b in bf["boundaries"]]
            if not rows and not ctrl:
                continue
            c = np.array(ctrl, float)
            for r in rows:
                r["pct_pooled"] = float(np.mean(c <= r["d"])) if c.size else None
            ds = [r["d"] for r in rows]
            out.setdefault(task, {})[proto] = {
                "rows": rows, "control_n": int(c.size),
                "control_mean": float(c.mean()) if c.size else None,
                "control_sd": float(c.std(ddof=1)) if c.size > 1 else None,
                "control_p05": float(np.quantile(c, 0.05)) if c.size else None,
                "d_mean": float(np.mean(ds)) if ds else None, "n_boundaries": len(ds),
                "n_below_p05": int(sum(r["pct_pooled"] is not None and r["pct_pooled"] <= 0.05 for r in rows))}
    return out


LEVEL = 0.8  # 續訓前水準相同的段內對照（前窗平均 ≥ LEVEL）


def level_control(chains: dict) -> dict:
    """水準相同的段內對照（第 8 輪起）：前窗平均 ≥ LEVEL 的位置的 d（`boundary_effects(floor=LEVEL)`）。成功率高時
    向平均回歸與上限會使 d 偏負，用全部位置的對照（含上升段）會高估邊界的異常程度。"""
    out = {"level": LEVEL}
    for task in B.TASKS:
        c = [d for n, ch in chains.items() if B.Chain.parse(n).task == task and "curve" in ch
             for d in B.boundary_effects(ch["curve"], [s["t0"] for s in ch["sessions"] if s["k"] > 0],
                                         floor=LEVEL)["control"]]
        out[task] = {"n": len(c), "mean": float(np.mean(c)) if c else None, "min": min(c) if c else None,
                     "p05": float(np.quantile(c, 0.05)) if c else None}
    return out


def ckpt_options(remaining: int) -> dict:
    """跨段 checkpoint 的大小選項（供協定決策）：v1＝目前（actor＋critic＋log α）；v2＝另存 critic_target 與
    Adam 動差（exp_avg、exp_avg_sq，actor 與 critic 各一份）＝參數位元組 × (1 + 1 + 2)。以 rand_s0 的 checkpoint 量測。"""
    import torch

    p = Path(DIR) / "rand_s0_ckpt.pt"
    ck = torch.load(p, weights_only=True)
    a = sum(v.numel() * v.element_size() for v in ck["actor"].values())
    c = sum(v.numel() * v.element_size() for v in ck["critic"].values())
    v1 = p.stat().st_size
    v2 = a + c + c + 2 * (a + c)
    return {"actor_param_bytes": a, "critic_param_bytes": c, "v1_file_bytes": v1, "v2_est_bytes": v2,
            "remaining_sessions": remaining, "v1_remaining_bytes": v1 * remaining,
            "v2_remaining_est_bytes": v2 * remaining}


def git_bytes() -> dict:
    out = {}
    for p in sorted(Path(DIR).glob("*.*")):
        out[p.name] = p.stat().st_size
    return out


def collect(tag: str) -> dict:
    import gymnasium
    import stable_baselines3
    import torch

    chains, rem = {}, {}
    for c in B.CHAINS:
        log = B.read_log(DIR, c.name)
        st = B.status(c, DIR)
        rem[c.name] = st["remaining"]
        if log is None:
            chains[c.name] = {"status": st}
            continue
        sess = [{k: s[k] for k in ("k", "sigma", "t0", "t1", "wall_s", "learn_s", "step_ms", "evals", "eval_s",
                                   "ent_coef", "started_utc", "cpu", "numpy", "torch", "sb3")}
                | {"demo_transitions": s["demo"]["transitions"], "demo_wall_s": s["demo"]["wall_s"]}
                | ({"tail_saved": s["tail_saved"]} if "tail_saved" in s else {})
                for s in log["sessions"]]
        curve = [{k: c_[k] for k in ("timesteps", "session", "success_rate", "return_mean", "grasp_rate",
                                     "place_rate", "drop_rate", "collision_rate", "e_xy_final_mean_mm",
                                     "t_success_mean", "train_success", "wall_cum_s")} for c_ in log["curve"]]
        chains[c.name] = {"status": st, "cfg": log["cfg"], "sessions": sess, "curve": curve,
                          "best": {k: log["best"][k] for k in ("timesteps", "session", "success_rate", "return_mean")},
                          "budgets": log["budgets"], "old": compare_old(c.name, log["curve"]),
                          "boundaries": boundaries(log["curve"], [s_["t0"] for s_ in log["sessions"] if s_["k"] > 0]),
                          "bfx": B.boundary_effects(log["curve"], [s_["t0"] for s_ in log["sessions"] if s_["k"] > 0]),
                          "bfx10": B.boundary_effects(log["curve"], [s_["t0"] for s_ in log["sessions"] if s_["k"] > 0],
                                                      min_dt=10_000)}
    done = [s for ch in chains.values() for s in ch.get("sessions", [])]
    rate = {}
    for task, t in B.TASKS.items():
        ss = [s for name, ch in chains.items() if B.Chain.parse(name).task == task for s in ch.get("sessions", [])]
        if ss:
            rate[task] = {"step_ms_mean": float(np.mean([s["step_ms"] for s in ss])),
                          "session_wall_mean_s": float(np.mean([s["wall_s"] for s in ss])),
                          "s_per_step_all": float(np.sum([s["wall_s"] for s in ss]) / np.sum([s["t1"] - s["t0"]
                                                                                              for s in ss]))}
    proj_core_h = 0.0
    for c in B.CHAINS:
        cfg = B.config(c.task)
        left = B.budget_points(cfg)[-1] - chains[c.name]["status"]["timesteps"]
        if c.task in rate:
            proj_core_h += left * rate[c.task]["s_per_step_all"] / 3600
    return {
        "tag": tag, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__,
                     "gymnasium": gymnasium.__version__, "python": sys.version.split()[0]},
        "cpu": B.cpu_name(),
        "protocol": {task: {**t, "budget_points": B.budget_points(B.config(task)),
                            "sessions": len(B.session_bounds(B.config(task))),
                            "session_bounds": B.session_bounds(B.config(task))} for task, t in B.TASKS.items()},
        "defaults": {k: v for k, v in B.DEFAULT_CFG.items() if k != "eval_seeds"} | {"eval_seeds": "5000–5049"},
        "chains": chains, "rate": rate,
        "projection": {"remaining_sessions": rem, "remaining_total": sum(rem.values()),
                       "runs_4core": B.project_runs(rem, 4), "core_h_done": sum(s["wall_s"] for s in done) / 3600,
                       "core_h_remaining_est": proj_core_h},
        "files_bytes": git_bytes(),
        "ckpt_options": ckpt_options(sum(rem.values())),
        "bfx_level": level_control(chains),
        "boundary_track": {"dt0": boundary_track(chains, "bfx", "old_bfx"),
                           "dt10": boundary_track(chains, "bfx10", "old_bfx10")},
    }


def prediction_check(chains: dict, qa: dict) -> dict:
    """QA 的 v1 分支（由 t0 的 checkpoint 續訓 20 000 步）與 T602 由同一 checkpoint 起的那一段，在共同評估步數上逐點比對
    （成功率與平均回報完全相等才算相同）。T602 每 10 000 個全域步數評估，故只有 dt 為 10 000 倍數的點重疊。"""
    t0, rows = int(qa["t0"]), []
    for n, q in qa["chains"].items():
        now = {c["timesteps"]: c for c in chains.get(n, {}).get("curve", []) if c["timesteps"] > t0}
        for c in q["runs"]["v1"]["curve"]:
            x = now.get(t0 + int(c["dt"]))
            if x is not None:
                rows.append({"chain": n, "t": t0 + int(c["dt"]), "pred_succ": c["success_rate"],
                             "now_succ": x["success_rate"], "pred_ret": c["return_mean"], "now_ret": x["return_mean"],
                             "same": c["success_rate"] == x["success_rate"] and c["return_mean"] == x["return_mean"]})
    return {"t0": t0, "rows": rows, "n": len(rows), "same": sum(r["same"] for r in rows)}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def eval_job(job: tuple) -> tuple:
    """job ＝ (key, task, src)；src ＝ ("snap", 鏈名, m, kind, 目錄)、("eqold", 鏈名, kind, 目錄)、("ckpt", 鏈名, 目錄)
    （段末 checkpoint 的 actor）或 ("old", seed)。
    回傳 (key, 逐回合紀錄, 是否快取)。"""
    import torch

    torch.set_num_threads(1)
    key, task, src = job
    if src[0] == "snap":
        path = B.snapshot_path(Path(src[4]), src[1], src[2], src[3])
    elif src[0] == "eqold":
        path = B.eqold_path(Path(src[3]), src[1], src[2])
    elif src[0] == "ckpt":
        path = Path(src[2]) / f"{src[1]}_ckpt.pt"
    else:
        path = MODELS / f"{B.OLD_RL[task].format(src[1])}_best.zip"
    sha = _sha(path)
    cache = EVAL_DIR / f"{key}.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c["sha256"] == sha and c["numpy"] == np.__version__ and c["seeds"] == B.TEST_SEEDS:
            return key, c["rows"], True
    actor = torch.load(path, weights_only=True) if src[0] != "old" else B.old_actor(task, src[1])
    if src[0] == "ckpt":
        actor = actor["actor"]
    rows = B.eval_actor(actor, task)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"sha256": sha, "numpy": np.__version__, "seeds": B.TEST_SEEDS, "rows": rows}))
    return key, rows, False


def _succ_str(rows: list[dict]) -> str:
    return "".join("1" if r["success"] else "0" for r in rows)


def _strip(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in B.TIMING_KEYS} for r in rows]


old_steps = B.old_steps  # 舊模型實際訓練步數與 best 步數（第 4 輪起；第 5 輪移到 budget 供訓練腳本使用）


def eval_jobs(M: dict, R207: dict) -> list[tuple]:
    """本輪要評估的策略（`eval_job` 的參數）：預算點快照、舊 1× 模型（管線檢查）、等步數對照、段末 checkpoint。"""
    jobs = []
    for name, ch in M["chains"].items():
        c = B.Chain.parse(name)
        for m in sorted(int(x) for x in ch.get("budgets", {})):
            for kind in ("best", "last"):
                jobs.append((f"{name}_b{m}_{kind}", c.task, ("snap", name, m, kind, str(DIR))))
            old = B.OLD_RL[c.task].format(c.seed)
            if m == 1 and old in R207[c.task] and (MODELS / f"{old}_best.zip").exists():
                jobs.append((f"old_{old}", c.task, ("old", c.seed)))
        if B.OLD_RL[c.task].format(c.seed) in R207[c.task] and B.save_eqold_chain(c, DIR):
            for kind in ("best", "last"):  # 等步數對照（第 5 輪起）：checkpoint 步數 ≈ 舊模型訓練步數
                jobs.append((f"{name}_eqold_{kind}", c.task, ("eqold", name, kind, str(DIR))))
    for x in seg_points(M):  # 段末評估（第 6 輪起）：checkpoint 超過最高預算點
        jobs.append((f"{x['chain']}_t{x['t']}_last", B.Chain.parse(x["chain"]).task, ("ckpt", x["chain"], x["dir"])))
    return jobs


def budget_eval(M: dict) -> dict | None:
    """已到達預算點的快照在 T207 的 200 個測試情境上評估，與 T207a 的舊 1× 模型及腳本基準配對比較。"""
    R207 = json.loads(T207A.read_text())["results"]
    jobs = eval_jobs(M, R207)
    if not jobs:
        return None
    t0 = time.perf_counter()
    with get_context("spawn").Pool(min(4, len(jobs))) as pool:
        out = {k: (rows, cached) for k, rows, cached in pool.imap_unordered(eval_job, jobs)}
    E = {"test_seeds": f"{B.TEST_SEEDS[0]}–{B.TEST_SEEDS[-1]}", "n": len(B.TEST_SEEDS), "env": B.TEST_ENV,
         "numpy": np.__version__, "wall_s": time.perf_counter() - t0,
         "jobs": {k: {"cached": v[1], "episode_wall_s": float(sum(r["wall_s"] for r in v[0]))}
                  for k, v in out.items()}, "pipeline_check": {}, "tasks": {}}
    for k, (rows, _) in out.items():  # 管線檢查：舊模型以 actor-only 管線重評 vs T207a 逐回合紀錄
        if k.startswith("old_"):
            name = k[4:]
            task = "randplace" if "rand" in name else "place"
            ref = {r["seed"]: r for r in _strip(R207[task][name])}
            same = sum(r == ref[r["seed"]] for r in _strip(rows))
            E["pipeline_check"][name] = {"same": int(same), "n": len(rows),
                                         "success_now": float(np.mean([r["success"] for r in rows])),
                                         "success_t207a": float(np.mean([r["success"] for r in R207[task][name]]))}
    for task in B.TASKS:
        names = [c.name for c in B.CHAINS if c.task == task]
        mults = sorted({int(m) for n in names for m in M["chains"][n].get("budgets", {})})
        if not mults:
            continue
        scripted = R207[task]["scripted"]
        T = {"scripted": {k: v for k, v in summarize(scripted).items() if k in GROUP_KEYS + ("k", "n", "wilson")},
             "old": {}, "points": {}}
        for n in names:
            old = B.OLD_RL[task].format(B.Chain.parse(n).seed)
            if old in R207[task]:
                s = summarize(R207[task][old])
                T["old"][n] = {"model": old, **{k: s[k] for k in GROUP_KEYS + ("k", "n", "wilson")},
                               "succ": _succ_str(R207[task][old]), **old_steps(old)}
        for m in mults:
            P = {"chains": {}, "group": {}, "vs_old": {}, "pooled": {}}
            for n in names:
                bud = M["chains"][n].get("budgets", {}).get(str(m))
                if bud is None:
                    continue
                C = {}
                for kind in ("best", "last"):
                    rows = out[f"{n}_b{m}_{kind}"][0]
                    s = summarize(rows)
                    C[kind] = {**{k: s[k] for k in GROUP_KEYS + ("k", "n", "wilson", "t_cycle_median", "acc_mm_p95")},
                               "timesteps": bud[kind]["timesteps"], "evalset_success": bud[kind]["success_rate"],
                               "succ": _succ_str(rows), "vs_scripted": paired_stats(scripted, rows)}
                    if n in T["old"]:
                        C[kind]["vs_old"] = mcnemar_exact(
                            [r["success"] for r in R207[task][T["old"][n]["model"]]], [r["success"] for r in rows])
                C["core_h"] = bud["core_h"]
                P["chains"][n] = C
            done = list(P["chains"])
            for kind in ("best", "last"):
                P["group"][kind] = {k: seed_summary([P["chains"][n][kind][k] for n in done]) for k in GROUP_KEYS}
                kk = sum(P["chains"][n][kind]["k"] for n in done)
                nn = sum(P["chains"][n][kind]["n"] for n in done)
                P["pooled"][kind] = {"k": kk, "n": nn, "rate": kk / nn, "wilson": wilson(kk, nn)}
                paired = [n for n in done if n in T["old"]]
                if paired:
                    a = "".join(T["old"][n]["succ"] for n in paired)
                    b = "".join(P["chains"][n][kind]["succ"] for n in paired)
                    P["vs_old"][kind] = {
                        "chains": paired,
                        "diff": seed_summary([P["chains"][n][kind]["success_rate"] - T["old"][n]["success_rate"]
                                              for n in paired]),
                        "pooled_mcnemar": mcnemar_exact([x == "1" for x in a], [x == "1" for x in b]),
                        "old_rate": float(np.mean([x == "1" for x in a])),
                        "new_rate": float(np.mean([x == "1" for x in b]))}
            a = "".join(P["chains"][n]["best"]["succ"] for n in done)
            b = "".join(P["chains"][n]["last"]["succ"] for n in done)
            P["best_vs_last"] = mcnemar_exact([x == "1" for x in a], [x == "1" for x in b])  # n10＝best 成 last 敗
            P["core_h"] = seed_summary([P["chains"][n]["core_h"] for n in done])
            Q = T["points"].get(str(m // 2)) if m > 1 else None
            if Q:  # 縮放：同鏈前一個預算點（m/2）→ m，同情境配對（第 4 輪起）
                P["vs_prev"] = {"prev_mult": m // 2}
                for kind in ("best", "last"):
                    sp = B.scaling_pairs({n: c[kind]["succ"] for n, c in Q["chains"].items()},
                                         {n: c[kind]["succ"] for n, c in P["chains"].items()})
                    sp["metric_diff"] = {k: seed_summary([P["chains"][n][kind][k] - Q["chains"][n][kind][k]
                                                          for n in sp["chains"]])
                                         for k in GROUP_KEYS
                                         if all(P["chains"][n][kind][k] is not None
                                                and Q["chains"][n][kind][k] is not None for n in sp["chains"])}
                    P["vs_prev"][kind] = sp
            T["points"][str(m)] = P
        E["tasks"][task] = T
    E["equal_step"] = equal_step(M, out, R207, E)
    E["seg_end"] = seg_end(M, out, R207, E)
    return E


def seg_end_point(ch: dict, t: int | None = None) -> tuple[int, int]:
    """(checkpoint 步數 t, 該步數以前已到的最高預算點倍數)；t 省略＝目前 checkpoint。
    checkpoint 未超過最高預算點（剛好在預算點上，或尚無預算點）時為 (0, 0)。"""
    t = int(ch["status"]["timesteps"] if t is None else t)
    ms = [int(m) for m, b in ch.get("budgets", {}).items() if b["timesteps"] <= t]
    if not ms:
        return 0, 0
    m = max(ms)
    return (t, m) if t > ch["budgets"][str(m)]["timesteps"] else (0, 0)


def prev_ckpt_dir(rev: str) -> Path:
    return EVAL_DIR / f"ckpt_{rev}"


def earlier_segs(tag: str) -> list[tuple[str, dict]]:
    """先前各輪報告（檔名日期＋輪次早於 tag 者）的段末評估組：(報告 tag, 組)。"""
    out = []
    for p in sorted(DATA.glob("*_T602*.json")):
        if p.stem < tag:
            be = json.loads(p.read_text()).get("budget_eval") or {}
            out += [(p.stem, g) for g in (be.get("seg_end") or {}).values()]
    return out


def prev_ckpts(M: dict, rev: str) -> dict:
    """由 git 的 rev 取回已被本輪覆寫的段末 checkpoint（步數與目前不同、先前報告還沒評估過的鏈）到
    `prev_ckpt_dir`（不入庫），核對 checkpoint 步數與該 rev 的紀錄相同；回傳各鏈步數、累計核·時、SHA-256。"""
    import torch

    def show(path: str) -> bytes:
        return subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, check=True, cwd=ROOT).stdout

    rel = Path(DIR).relative_to(ROOT).as_posix()
    d = prev_ckpt_dir(rev)
    d.mkdir(parents=True, exist_ok=True)
    done = {(n, g["t"]) for _, g in earlier_segs(M["tag"]) for n in g["chains"]}
    out = {"rev": rev, "chains": {}}
    for name, ch in M["chains"].items():
        log = json.loads(show(f"{rel}/{name}_log.json"))
        t = int(log["sessions"][-1]["t1"])
        if t == ch["status"]["timesteps"] or (name, t) in done:
            continue
        p = d / f"{name}_ckpt.pt"
        p.write_bytes(show(f"{rel}/{name}_ckpt.pt"))
        if int(torch.load(p, weights_only=True)["num_timesteps"]) != t:
            raise RuntimeError(f"{name}：{rev} 的 checkpoint 步數與紀錄 {t} 不符")
        out["chains"][name] = {"timesteps": t, "core_h": sum(s["wall_s"] for s in log["sessions"]) / 3600,
                               "sha256": _sha(p)}
    return out


def seg_points(M: dict) -> list[dict]:
    """段末評估點：各鏈目前 checkpoint 與（有 --prev-ckpt 時）前一輪的 checkpoint，只取超過最高預算點者。"""
    out = []
    P = M.get("prev_ckpt") or {"chains": {}}
    for name, ch in M["chains"].items():
        pts = [(ch["status"]["timesteps"], str(DIR), ch["status"]["core_h"], None)] if ch.get("status") else []
        if name in P["chains"]:
            x = P["chains"][name]
            pts.insert(0, (x["timesteps"], str(prev_ckpt_dir(P["rev"])), x["core_h"], P["rev"]))
        for t, d, h, rev in pts:
            t_, m = seg_end_point(ch, t)
            if t_:
                out.append({"chain": name, "t": t_, "m": m, "dir": d, "core_h": h, "rev": rev})
    return out


def seg_end(M: dict, out: dict, R207: dict, E: dict) -> dict:
    """段末 checkpoint（last@t）對同鏈最高預算點 last@B 的同情境配對；同任務、同 (t, m) 的鏈合併（主要量）。
    key ＝ "<任務>@<步數>"。只看 last（第 t 步的策略），不看 best——best≤t 是 50 回合評估集的挑選結果。"""
    groups: dict[tuple, dict[str, dict]] = {}
    for x in seg_points(M):
        if f"{x['chain']}_t{x['t']}_last" in out:
            groups.setdefault((B.Chain.parse(x["chain"]).task, x["t"], x["m"]), {})[x["chain"]] = x
    res = {}
    for (task, t, m), names in groups.items():
        pts = E["tasks"][task]["points"][str(m)]["chains"]
        per = {}
        for n in names:
            rows = out[f"{n}_t{t}_last"][0]
            s = summarize(rows)
            per[n] = {**{k: s[k] for k in GROUP_KEYS + ("k", "n", "wilson", "t_cycle_median", "acc_mm_p95")},
                      "timesteps": t, "core_h": names[n]["core_h"], "succ": _succ_str(rows),
                      "ckpt_sha256": _sha(Path(names[n]["dir"]) / f"{n}_ckpt.pt"),
                      "vs_scripted": paired_stats(R207[task]["scripted"], rows)}
            if names[n]["rev"]:  # 已被下一段覆寫、由 git 取回的 checkpoint
                per[n]["ckpt_rev"] = names[n]["rev"]
        sp = B.scaling_pairs({n: pts[n]["last"]["succ"] for n in names}, {n: per[n]["succ"] for n in names})
        res[f"{task}@{t}"] = {
            "task": task, "t": t, "prev_mult": m, "prev_t": pts[next(iter(names))]["last"]["timesteps"], "chains": per,
            "group": {k: seed_summary([per[n][k] for n in names]) for k in GROUP_KEYS}, "vs_prev": sp,
            "metric_diff": {k: seed_summary([per[n][k] - pts[n]["last"][k] for n in names]) for k in GROUP_KEYS
                            if all(per[n][k] is not None and pts[n]["last"][k] is not None for n in names)}}
    return res


CURVE_KEYS = ("success_rate", "k", "n", "wilson", "t_cycle_mean", "acc_mm_mean", "E_cycle_mean", "core_h")


def scaling_curve(M: dict, tag: str) -> dict:
    """縮放曲線：各任務依步數彙整所有量過的 last 策略（預算點 last@B＋段末 last@t）。段末 checkpoint 會被覆寫，
    故較早的段末點取自先前各輪 JSON（檔名日期＋輪次早於 tag 者）的 `seg_end`；同一批 200 情境。
    dt＝離最近段邊界的步數（v1 每段開始清空緩衝，段內位置影響成功率）。"""
    E, out = M["budget_eval"], {}
    segs = [(tag, g) for g in E["seg_end"].values()] + earlier_segs(tag)
    for task, T in E["tasks"].items():
        sb = M["protocol"][task]["session_bounds"]
        pts: dict[int, dict] = {}
        for m, P in T["points"].items():
            for n, c in P["chains"].items():
                x = pts.setdefault(c["last"]["timesteps"], {"kind": f"last@{m}×", "src": tag, "chains": {}})
                x["chains"][n] = {k: (c["core_h"] if k == "core_h" else c["last"][k]) for k in CURVE_KEYS}
        for src, g in segs:
            if g["task"] == task:
                x = pts.setdefault(g["t"], {"kind": "last@t", "src": src, "chains": {}})
                for n, c in g["chains"].items():
                    x["chains"].setdefault(n, {k: c[k] for k in CURVE_KEYS})
        rows = []
        for t in sorted(pts):
            x = pts[t]
            ch = {n: x["chains"][n] for n in sorted(x["chains"])}
            rows.append({"t": t, "mult": t / M["protocol"][task]["B1"], "kind": x["kind"], "src": x["src"], "chains": ch,
                         "dt": t - max(a for a, b in sb if a < t),
                         "group": {k: seed_summary([c[k] for c in ch.values()]) for k in
                                   ("success_rate", "t_cycle_mean", "acc_mm_mean", "E_cycle_mean", "core_h")}})
        out[task] = rows
    return out


def plot_scaling(M: dict, tag: str) -> str | None:
    """縮放曲線圖：成功率、放置誤差 vs 訓練步數（B₁ 的倍數）；各鏈細線＋3 種子平均粗線（只畫 3 條鏈齊全的點），腳本為水平線。"""
    S = M.get("scaling")
    if not S:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, task in enumerate(("randplace", "place")):
        sc = M["budget_eval"]["tasks"][task]["scripted"]
        names = sorted({n for r in S[task] for n in r["chains"]})
        for i, (key, lab) in enumerate((("success_rate", "success on 200 T207 scenarios"),
                                        ("acc_mm_mean", "placement error, successful episodes [mm]"))):
            ax = axes[i, j]
            for k, n in enumerate(names):
                xy = [(r["mult"], r["chains"][n]) for r in S[task] if n in r["chains"]]
                yerr = [[c[key] - c["wilson"][0] for _, c in xy], [c["wilson"][1] - c[key] for _, c in xy]] if i == 0 else None
                ax.errorbar([x for x, _ in xy], [c[key] for _, c in xy], yerr=yerr, color=f"C{k}", marker="o", ms=4, lw=0.8,
                            elinewidth=0.6, capsize=2, alpha=0.75, label=n)
            full = [r for r in S[task] if len(r["chains"]) == 3]
            ax.plot([r["mult"] for r in full], [r["group"][key]["mean"] for r in full], "k-", lw=2.2, marker="s", ms=5,
                    label="mean of 3 seeds")
            ax.axhline(sc[key], color="0.4", ls="--", lw=1, label=f"scripted {sc[key]:.3g}")
            ax.set_ylabel(lab)
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8])
            ax.set_xticklabels(["1x", "2x", "4x", "8x"])
            ax.set_xlim(0.9, 8.8)
            ax.grid(alpha=0.3)
            ax.set_ylim((0, 1.03) if i == 0 else (0, None))
        axes[0, j].set_title({"randplace": "T205 randplace (DR), protocol v1", "place": "T204 place, protocol v1"}[task])
        axes[1, j].set_xlabel("training steps / B1")
        axes[0, j].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    p = MEDIA / f"{tag}_scaling.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p.name


def equal_step(M: dict, out: dict, R207: dict, E: dict) -> dict:
    """等步數對照（第 5 輪起）：鏈的 checkpoint 步數 ≈ 同種子舊模型的訓練步數時（`budget.save_eqold`），
    last@t（checkpoint）與 best≤t 對舊模型同情境配對——舊模型不在預算點上時（place 舊 s1 ＝ 1.43×B₁）的同步數比較。"""
    res = {}
    for name in M["chains"]:
        c = B.Chain.parse(name)
        meta_p = B.eqold_path(DIR, name, "meta")
        if f"{name}_eqold_last" not in out or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        old_rows = R207[c.task][meta["old_model"]]
        scripted = R207[c.task]["scripted"]
        T = E["tasks"].get(c.task, {"points": {}})
        r = {"task": c.task, "meta": meta}
        for kind in ("best", "last"):
            rows = out[f"{name}_eqold_{kind}"][0]
            s = summarize(rows)
            C = {**{k: s[k] for k in GROUP_KEYS + ("k", "n", "wilson", "t_cycle_median", "acc_mm_p95")},
                 "timesteps": meta["timesteps"] if kind == "last" else meta["best_timesteps"],
                 "succ": _succ_str(rows), "vs_scripted": paired_stats(scripted, rows),
                 "vs_old": mcnemar_exact([x["success"] for x in old_rows], [x["success"] for x in rows])}
            one = T["points"].get("1", {}).get("chains", {}).get(name)
            if one:  # 同鏈 1× 快照 → 等步數（同情境配對）
                C["vs_b1"] = {**mcnemar_exact([x == "1" for x in one[kind]["succ"]], [x == "1" for x in C["succ"]]),
                              "rate_b1": one[kind]["success_rate"], "b1_timesteps": one[kind]["timesteps"]}
            r[kind] = C
        so = summarize(old_rows)
        r["old"] = {"model": meta["old_model"], **{k: so[k] for k in GROUP_KEYS + ("k", "n", "wilson")},
                    "train_steps": meta["old_train_steps"], "best_steps": meta["old_best_steps"]}
        res[name] = r
    return res


def prev_check(E: dict, prev_tag: str) -> dict:
    """與前一輪 JSON 的預算點評估逐回合成敗比對（同快照、新容器重評：跨容器重現性）。"""
    P0 = json.loads((DATA / f"{prev_tag}.json").read_text()).get("budget_eval") or {"tasks": {}}
    out = {"prev_tag": prev_tag, "prev_numpy": P0.get("numpy"), "items": {}}
    for task, T in E["tasks"].items():
        T0 = P0["tasks"].get(task)
        if not T0:
            continue
        for m, P in T["points"].items():
            for n, ch in P["chains"].items():
                c0 = T0["points"].get(m, {}).get("chains", {}).get(n)
                if not c0:
                    continue
                for kind in ("best", "last"):
                    a, b = ch[kind]["succ"], c0[kind]["succ"]
                    out["items"][f"{n}_b{m}_{kind}"] = {"same": sum(x == y for x, y in zip(a, b)), "n": len(a),
                                                       "rate_now": ch[kind]["success_rate"],
                                                       "rate_prev": c0[kind]["success_rate"]}
    out["same"] = sum(v["same"] for v in out["items"].values())
    out["n"] = sum(v["n"] for v in out["items"].values())
    return out


def plot_budget(M: dict, tag: str) -> str | None:
    E = M.get("budget_eval")
    if not E or not E["tasks"]:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, task in zip(axes, ("randplace", "place")):
        T = E["tasks"].get(task)
        names = [c.name for c in B.CHAINS if c.task == task]
        if T:
            sc = T["scripted"]
            ax.axhline(sc["success_rate"], color="k", ls="--", lw=1,
                       label=f"scripted (T207a) {sc['success_rate']:.3f}")
            for i, n in enumerate(names):
                off = (i - 1) * 0.06
                if n in T["old"]:
                    o = T["old"][n]
                    xo = o["train_steps"] / M["protocol"][task]["B1"] if "train_steps" in o else 1.0  # 舊模型實際步數
                    ax.errorbar([xo * (1 - off)], [o["success_rate"]],
                                yerr=[[o["success_rate"] - o["wilson"][0]], [o["wilson"][1] - o["success_rate"]]],
                                fmt="x", color=f"C{i}", ms=7, capsize=2, alpha=0.7,
                                label=f"old {o['model']} (T207a, {o['train_steps'] / 1000:.0f}k steps)"
                                if "train_steps" in o else f"old 1x {o['model']} (T207a)")
                for kind, mk in (("best", "o"), ("last", "s")):
                    xs, ys, lo, hi = [], [], [], []
                    for m, P in T["points"].items():
                        if n in P["chains"]:
                            r = P["chains"][n][kind]
                            xs.append(int(m) * (1 + off + (0.02 if kind == "last" else 0)))
                            ys.append(r["success_rate"])
                            lo.append(r["success_rate"] - r["wilson"][0])
                            hi.append(r["wilson"][1] - r["success_rate"])
                    if xs:
                        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, color=f"C{i}", ms=6, capsize=2, ls="-", lw=0.7,
                                    mfc=f"C{i}" if kind == "best" else "none",
                                    label=f"T602 {n} {'best<=B' if kind == 'best' else 'last@B'}")
                q = (E.get("equal_step") or {}).get(n)
                if q:  # 等步數對照快照（checkpoint 步數 ≈ 舊模型訓練步數）
                    for kind, mfc in (("best", f"C{i}"), ("last", "none")):
                        r = q[kind]
                        xq = q["meta"]["timesteps"] / M["protocol"][task]["B1"] * (1 + off + (0.02 if kind == "last" else 0))
                        ax.errorbar([xq], [r["success_rate"]], yerr=[[r["success_rate"] - r["wilson"][0]],
                                                                     [r["wilson"][1] - r["success_rate"]]],
                                    fmt="D", color=f"C{i}", mfc=mfc, ms=5, capsize=2,
                                    label=f"T602 {n} {'best<=t' if kind == 'best' else 'last@t'} "
                                          f"(equal steps, {q['meta']['timesteps'] / 1000:.0f}k)")
                for g in (E.get("seg_end") or {}).values():  # 段末 checkpoint（超過最高預算點；等步數對照已畫者略過）
                    if g["task"] != task or n not in g["chains"] or (q and q["meta"]["timesteps"] == g["t"]):
                        continue
                    r = g["chains"][n]
                    ax.errorbar([g["t"] / M["protocol"][task]["B1"] * (1 + off + 0.02)], [r["success_rate"]],
                                yerr=[[r["success_rate"] - r["wilson"][0]], [r["wilson"][1] - r["success_rate"]]],
                                fmt="^", color=f"C{i}", mfc="none", ms=6, capsize=2,
                                label=f"T602 {n} last@t (session end, {g['t'] / 1000:.0f}k)")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.45, 10)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1x", "2x", "4x", "8x"])
        lows = [o["wilson"][0] for o in (T or {}).get("old", {}).values()] + \
            [P["chains"][n][k]["wilson"][0] for P in (T or {}).get("points", {}).values() for n in P["chains"]
             for k in ("best", "last")] + \
            [r["wilson"][0] for g in (E.get("seg_end") or {}).values() if g["task"] == task
             for r in g["chains"].values()]
        ax.set_ylim(min(0.3, max(0.0, min(lows, default=0.3) - 0.05)), 1.03)
        ax.set_xlabel("training budget (multiple of B1)")
        ax.set_ylabel("success on 200 T207 test scenarios (Wilson 95%)")
        ax.set_title({"randplace": "T205 randplace (DR)", "place": "T204 place"}[task])
        ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    p = MEDIA / f"{tag}_budget.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p.name


def plot_bfx(M: dict, tag: str) -> str | None:
    """段邊界效應：段內對照分布（直方圖）與各邊界的 d（垂直線），新／舊協定分開，依任務分圖。"""
    BT = (M.get("boundary_track") or {}).get("dt0", {})
    B10 = (M.get("boundary_track") or {}).get("dt10", {})
    tasks = [t for t in ("randplace", "place") if t in BT and "new" in BT[t] and BT[t]["new"]["rows"]]
    if not tasks:
        return None
    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 3.8), squeeze=False)
    bins = np.arange(-0.6, 0.61, 0.05)
    for ax, task in zip(axes[0], tasks):
        for proto, col, lab in (("new", "C0", "T602"), ("old", "C1", "old protocol")):
            D = BT[task].get(proto)
            if not D:
                continue
            ctrl = [c for n, ch in M["chains"].items() if B.Chain.parse(n).task == task
                    for c in ((ch.get("bfx") or {}).get("control", []) if proto == "new"
                              else ((ch.get("old") or {}).get("old_bfx") or {}).get("control", []))]
            ax.hist(ctrl, bins=bins, color=col, alpha=0.35, density=True,
                    label=f"{lab}: within-session control (n={D['control_n']})")
            if proto == "new":
                for r in B10[task]["new"]["rows"]:
                    ax.axvline(r["d"], color=col, lw=1.0, ls=":")
            for i, r in enumerate(sorted(D["rows"], key=lambda x: x["d"])):
                ax.axvline(r["d"], color=col, lw=1.6, ls="-" if proto == "new" else "--")
                ax.text(r["d"], ax.get_ylim()[1] * ((0.95 if i % 2 == 0 else 0.7) if proto == "new" else 0.45),
                        f"{r['chain'].split('_')[1]}@{r['t0'] // 1000}k", rotation=90, fontsize=6.5, color=col,
                        ha="right", va="top")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("d = mean(next 2 evals) - mean(last 2 evals)  (eval-set success)")
        ax.set_ylabel("density")
        ax.set_title(f"{task}: boundaries (T602 solid = first 2 evals after, dotted = evals >= +10k; "
                     "old dashed)", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    p = MEDIA / f"{tag}_bfx.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p.name


def plots(M: dict, tag: str) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = []
    for ax, task in zip(axes, ("randplace", "place")):
        b1 = M["protocol"][task]["B1"]
        for i, c in enumerate([c for c in B.CHAINS if c.task == task]):
            ch = M["chains"][c.name]
            col = f"C{i}"
            if c.name in OLD:  # 舊協定（T207 採用模型的訓練紀錄）參考曲線，鏈尚未開始也畫
                oc = np.array([[x["timesteps"], x["success_rate"]] for x in
                               json.loads((MODELS / f"{OLD[c.name]}_log.json").read_text())["curve"]])
                ax.plot(oc[:, 0] / b1, oc[:, 1], ls="--", color=col, lw=1, alpha=0.6,
                        label=f"old {OLD[c.name]}")
            if "curve" in ch:
                cv = ch["curve"]
                ax.plot([x["timesteps"] / b1 for x in cv], [x["success_rate"] for x in cv], color=col, lw=1.6,
                        marker=".", ms=3, label=f"T602 {c.name}")
        for m in (1, 2, 4, 8):
            ax.axvline(m, color="0.7", lw=0.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, 8.3)
        ax.set_xticks([0, 0.5, 1, 2, 4, 8])
        ax.set_xticklabels(["0", "0.5", "1×", "2×", "4×", "8×"])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f"training steps / B1 (B1 = {b1:,d})")
        ax.set_ylabel("eval-set success (seeds 5000-5049)")
        ax.set_title({"randplace": "T205 randplace (DR), SAC + demos", "place": "T204 place, SAC + demos"}[task])
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    p = MEDIA / f"{tag}_curves.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    names.append(p.name)

    rows = [(n, ch["old"]) for n, ch in M["chains"].items() if ch.get("old") and ch["old"]["rows"]]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        lo, hi = np.inf, -np.inf
        for i, (n, o) in enumerate(rows):
            x = np.array([[r["old_ret"], r["new_ret"], r["old_succ"], r["new_succ"]] for r in o["rows"]])
            lab = f"{n} vs {o['old_model']} ({o['n_common']} pts)"
            axes[0].plot(x[:, 0], x[:, 1], "o", ms=5, mfc="none", color=f"C{i}", label=lab)
            axes[1].plot(x[:, 2], x[:, 3], "o", ms=5, mfc="none", color=f"C{i}", label=lab)
            lo, hi = min(lo, x[:, :2].min()), max(hi, x[:, :2].max())
        axes[0].plot([lo, hi], [lo, hi], "k-", lw=0.7)
        axes[1].plot([0, 1], [0, 1], "k-", lw=0.7)
        axes[0].set_xlabel("old run: eval return")
        axes[0].set_ylabel("T602 session 0: eval return")
        axes[1].set_xlabel("old run: eval success")
        axes[1].set_ylabel("T602 session 0: eval success")
        axes[0].legend(fontsize=7)
        fig.suptitle("first-session reproduction of the old training runs (same steps, seeds 5000-5049)",
                     fontsize=10)
        fig.tight_layout()
        p = MEDIA / f"{tag}_repro.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        names.append(p.name)
    return names


def anim(M: dict, tag: str, name: str = "rand_s0", src_kind: str = "snap") -> dict:
    """測試情境（randplace 為 DR；種子 1000 起第一個成功者，最多試 20 個）的取放動畫。src_kind＝snap：最高已到預算點的
    last@B 快照（預設；之後不會被覆寫）；ckpt：目前 checkpoint（第 k 段末，下一段會覆寫，以 SHA-256 記錄，
    由 git 歷史取回）。"""
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from t201_report import label

    from sixaxis.rlplace import PlaceEnv
    from sixaxis.rlrand import RandPlaceEnv
    from sixaxis.rltrain import SB3Policy

    c = B.Chain.parse(name)
    log = B.read_log(DIR, name)
    ms = sorted(int(m) for m in log.get("budgets", {}))
    if ms and src_kind == "snap":  # 最高已到預算點的 last@B 快照（checkpoint 之後會被下一段覆寫，快照不會）
        src = f"b{ms[-1]}_last"
        ck = {"actor": torch.load(B.snapshot_path(DIR, name, ms[-1], "last"), weights_only=True),
              "num_timesteps": log["budgets"][str(ms[-1])]["timesteps"]}
    else:
        src = "ckpt"
        ck = torch.load(Path(DIR) / f"{name}_ckpt.pt", weights_only=True)
    W, H = 400, 300
    env = (RandPlaceEnv if c.task == "randplace" else PlaceEnv)(render_mode="rgb_array", render_size=(W, H))
    model = B._new_model(c.task, env, 0, {}, buffer_size=1)[0]
    model.policy.actor.load_state_dict(ck["actor"])
    pol = SB3Policy(model)
    from sixaxis.rlplace import run_place_episode

    tried = []
    seed = None
    for s in range(1000, 1020):
        r = run_place_episode(env, pol, s)
        tried.append({"seed": s, "success": bool(r["success"])})
        if r["success"]:
            seed = s
            break
    seed = seed if seed is not None else 1000
    obs, _ = env.reset(seed=seed)
    frames = []
    for k in range(env.max_steps):
        obs, _, term, trunc, info = env.step(pol(obs))
        if k % 2 == 1 or term or trunc:
            st = (" PLACED" if info["success"] else (" at goal" if info["at_goal"] else
                  (" grasped" if info["grasped"] else "")))
            f1 = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(W, H),
                                supersample=1)
            f2 = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(W, H),
                                supersample=1)
            p = getattr(env, "params", None)
            top = (f"top | box {1e3 * p['L']:.0f}x{1e3 * p['w']:.0f}x{1e3 * p['h']:.0f} mm "
                   f"{p['mass']:.2f} kg mu {p['mu']:.2f}" if p else "top | green = goal")
            frames.append(np.concatenate([
                label(f1, f"T602 {name} @ {ck['num_timesteps']:,d} steps | "
                          f"{'DR task' if c.task == 'randplace' else 'test task'} {seed} | "
                          f"t={env.k * env.dt_c:.1f}s{st}"),
                label(f2, top)], axis=1))
        if term or trunc:
            break
    env.close()
    frames += [frames[-1]] * 5
    imageio.mimsave(MEDIA / f"{tag}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((560, 210), Image.LANCZOS) for x in frames]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{tag}.gif", save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    Image.fromarray(frames[len(frames) // 2]).save(MEDIA / f"{tag}_key.png", optimize=True)
    out = {"chain": name, "source": src, "timesteps": int(ck["num_timesteps"]), "seed": seed, "tried": tried,
           "frames": len(frames)}
    if src == "ckpt":
        out["ckpt_sha256"] = _sha(Path(DIR) / f"{name}_ckpt.pt")
    return out


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--interim" not in argv:
        sys.exit("用法：t602_report.py --interim <TAG> [--anim]（最終評估模式待各鏈到達預算點後加入）")
    tag = argv[argv.index("--interim") + 1]
    M = collect(tag)
    M["models_dir"] = str(Path(DIR).relative_to(ROOT))
    if "--prev-ckpt" in argv:
        M["prev_ckpt"] = prev_ckpts(M, argv[argv.index("--prev-ckpt") + 1])
    if "--no-eval" not in argv:
        M["budget_eval"] = budget_eval(M)
        if tag >= "2026-12-27":  # 第 8 輪起
            M["scaling"] = scaling_curve(M, tag)
    if QA_V1.exists() and tag < "2026-12-27":  # 第 6 輪已檢查（6/6 相同），之後不再重複
        M["prediction_check"] = prediction_check(M["chains"], json.loads(QA_V1.read_text()))
    M["figures"] = plots(M, tag)
    for fb in (plot_budget(M, tag), plot_scaling(M, tag), plot_bfx(M, tag)):
        if fb:
            M["figures"].append(fb)
    if "--prev" in argv and M.get("budget_eval"):
        M["budget_eval"]["prev_check"] = prev_check(M["budget_eval"], argv[argv.index("--prev") + 1])
    if "--anim" in argv:
        M["anim"] = anim(M, tag, name=argv[argv.index("--anim-chain") + 1] if "--anim-chain" in argv else "rand_s0",
                         src_kind="ckpt" if "--anim-ckpt" in argv else "snap")
    elif (DATA / f"{tag}.json").exists():  # 只重做資料與圖：沿用既有動畫紀錄
        prev = json.loads((DATA / f"{tag}.json").read_text())
        for key in ("anim", "pair_anim"):
            if key in prev:
                M[key] = prev[key]
    M["git_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                   cwd=ROOT).stdout.strip()
    (DATA / f"{tag}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    E = M.get("budget_eval") or {}
    print(json.dumps({"pipeline_check": E.get("pipeline_check"),
                      "points": {t: {m: {"pooled": P["pooled"], "vs_old": P["vs_old"]} for m, P in T["points"].items()}
                                 for t, T in E.get("tasks", {}).items()}}, indent=1, ensure_ascii=False))
    print(json.dumps({"projection": M["projection"], "rate": M["rate"],
                      "old": {n: (ch["old"] or {}).get("identical") for n, ch in M["chains"].items() if "old" in ch}},
                     indent=1, ensure_ascii=False))
