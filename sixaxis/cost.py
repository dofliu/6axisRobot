"""T207c 傳統規劃控制 vs RL 的開發成本與運算成本量測。

T207a／T207b 比較了「做得多好、多穩」；本模組量化「要花多少」：

1. **訓練成本帳**（`training_ledger`）：讀 `models/*_log.json`（`rltrain.train` 寫的學習曲線），
   每個訓練組態記錄環境步數、牆鐘（單一 CPU 核，含週期性評估；續訓累加，見 `rltrain.train` 的 `wall0`）、
   示範收集步數與牆鐘、達到最佳評估成功率所需步數（`best.timesteps`）、第一次達到門檻的步數／牆鐘
   （`first_reach`，以學習曲線評估點計，評估間隔 1–5 萬步，故為上界）。
   依任務彙總為「所有嘗試過的組態」與「最終採用模型」兩種口徑——失敗的組態（如 sac_pick_s1 0 %、
   T206b 第三／四輪）也是開發成本的一部分。
2. **程式碼量**（`sloc`）：以 `tokenize`＋`ast` 計算邏輯行數（非空白、非純註解、非 docstring），
   作為「人工設計量」的可重現代理指標。傳統方法計入策略類別（＋T110 規劃模組）；RL 計入訓練基礎設施
   （`rltrain`、`sacbc`）與示範策略（T204–T206 的示範來自腳本／via-point FSM，所以 RL 的開發量
   **包含**一個可用的腳本策略）；兩者共用的環境（動力學、觀測、成功判定）不分攤。
3. **開發回合數**（`dev_sessions`）：PROGRESS.md 中每個 TaskID 的開發執行筆數（不含 QA），
   每筆為一次 ≈ 40 分鐘運算預算的排程執行，是「人／代理工時」的粗略代理。
4. **策略大小**（`policy_footprint`）：SB3 模型參數量（actor 與全部）、zip 檔大小；
   每步推論計算量以 MLP 乘加數 Σ n_in·n_out 估計。

這些代理指標的限制寫在報告「問題與限制」：SLOC 不等於設計難度（腳本 FSM 的閾值調整、
規劃器的理論推導不反映在行數上）；牆鐘依硬體而異（本專案皆為雲端容器單核）。
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import re
import tokenize
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# 最終採用模型（T207a 使用的 RL 模型；reach 的 4 組皆 100 % 成功）
FINAL = {
    "reach": ["sac_joint", "ppo_joint", "sac_ee", "ppo_ee"],
    "pick": ["sac_pick_s0", "sac_pick_s1"],
    "place": ["sac_place_demo_s0", "sac_place_demo_s1"],
    "randplace": ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"],
    "obstplace": ["sac_obst_demo_s0", "sac_obst_demo_s1", "sac_obst_demo_s2"],
}
TASK_IDS = {"reach": ("T201", "T202"), "pick": ("T203",), "place": ("T204",), "randplace": ("T205",),
            "obstplace": ("T206a", "T206b")}


# ---------------------------------------------------------------- 程式碼量
def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            first = body[0] if body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                lines.update(range(first.lineno, first.end_lineno + 1))
    return lines


def sloc_text(src: str) -> int:
    """邏輯行數：至少含一個非註解 token、且不屬於 docstring 的行。"""
    import textwrap

    src = textwrap.dedent(src)
    doc = _docstring_lines(ast.parse(src))
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}
    code: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in skip:
            continue
        for ln in range(tok.start[0], tok.end[0] + 1):
            if ln not in doc:
                code.add(ln)
    return len(code)


def sloc(obj) -> int:
    """模組、類別或函式的邏輯行數。"""
    return sloc_text(inspect.getsource(obj))


def code_inventory() -> dict:
    """各任務兩種方法的「方法專屬」程式碼量（邏輯行數）。"""
    from . import planning, rlenv, rlobst, rlpick, rlplace, rlrand, rltrain, sacbc

    trad = {
        "reach": {"PlannerPolicy": sloc(rlenv.PlannerPolicy)},
        "pick": {"ScriptedPickPolicy": sloc(rlpick.ScriptedPickPolicy)},
        "place": {"ScriptedPlacePolicy": sloc(rlplace.ScriptedPlacePolicy)},
        "randplace": {"ScriptedRandPlacePolicy": sloc(rlrand.ScriptedRandPlacePolicy)},
        "obstplace": {"ScriptedPlacePolicy": sloc(rlplace.ScriptedPlacePolicy),
                      "PlannedPlacePolicy": sloc(rlobst.PlannedPlacePolicy),
                      "planning (T110)": sloc(planning)},
    }
    infra = {"rltrain": sloc(rltrain), "sacbc": sloc(sacbc)}
    demo = {
        "reach": {}, "pick": {},
        "place": {"ScriptedPlacePolicy": sloc(rlplace.ScriptedPlacePolicy),
                  "collect_demos": sloc(rlplace.collect_demos)},
        "randplace": {"ScriptedRandPlacePolicy": sloc(rlrand.ScriptedRandPlacePolicy),
                      "collect_demos": sloc(rlplace.collect_demos)},
        "obstplace": {"ScriptedPlacePolicy": sloc(rlplace.ScriptedPlacePolicy),
                      "ViaPointPlacePolicy": sloc(rlobst.ViaPointPlacePolicy),
                      "visibility_path": sloc(rlobst.visibility_path),
                      "collect_demos": sloc(rlplace.collect_demos)},
    }
    env = {"reach": sloc(rlenv.ReachEnv), "pick": sloc(rlpick.PickEnv),
           "place": sloc(rlpick.PickEnv) + sloc(rlplace.PlaceEnv),
           "randplace": sloc(rlpick.PickEnv) + sloc(rlplace.PlaceEnv) + sloc(rlrand.RandPlaceEnv),
           "obstplace": sloc(rlpick.PickEnv) + sloc(rlplace.PlaceEnv) + sloc(rlobst.ObstPlaceEnv)}
    out = {}
    for t in trad:
        out[t] = {"trad": trad[t], "trad_total": sum(trad[t].values()),
                  "rl_demo": demo[t], "rl_infra": infra,
                  "rl_total": sum(infra.values()) + sum(demo[t].values()),
                  "shared_env": env[t]}
    return out


# ---------------------------------------------------------------- 訓練成本
def task_of(log: dict) -> str:
    return log.get("task", "reach")


def first_reach(curve: list[dict], thr: float) -> dict | None:
    """學習曲線上評估成功率第一次 ≥ thr 的評估點（步數、牆鐘）；從未達到則 None。"""
    for c in curve:
        if c.get("success_rate", 0.0) >= thr - 1e-12:
            return {"timesteps": int(c["timesteps"]), "wall_s": float(c["wall_s"])}
    return None


def run_cost(log: dict) -> dict:
    """單一訓練組態的成本摘要。"""
    demo = log.get("demo") or {}
    best = log.get("best") or {}
    return {
        "task": task_of(log), "algo": log.get("algo"), "seed": log.get("seed"),
        "timesteps": int(log.get("timesteps", 0)), "wall_s": float(log.get("wall_s", 0.0)),
        "steps_per_s": float(log.get("timesteps", 0)) / max(float(log.get("wall_s", 0.0)), 1e-9),
        "demo_transitions": int(demo.get("transitions", 0)), "demo_wall_s": float(demo.get("wall_s", 0.0)),
        "best_success": float(best.get("success_rate", 0.0)), "best_timesteps": best.get("timesteps"),
        "n_evals": len(log.get("curve", [])),
        "first_50": first_reach(log.get("curve", []), 0.5),
        "first_90": first_reach(log.get("curve", []), 0.9),
    }


def load_logs(models_dir: Path = MODELS) -> dict[str, dict]:
    paths = sorted(Path(models_dir).glob("*_log.json"))
    return {p.name[: -len("_log.json")]: json.loads(p.read_text()) for p in paths}


def training_ledger(logs: dict[str, dict], final: dict = FINAL) -> dict:
    """依任務彙總：所有組態 vs 最終採用模型的步數／牆鐘（核心·小時）。
    final 未列的任務（例如 T207 之後新增的 T302b perceptplace）也列出，其 final 為空。"""
    runs = {name: run_cost(lg) for name, lg in logs.items()}
    out = {}
    extra = sorted({r["task"] for r in runs.values()} - set(final))
    for t in [*final, *extra]:
        rs = {n: r for n, r in runs.items() if r["task"] == t}
        fin = {n: rs[n] for n in final.get(t, []) if n in rs}

        def agg(d):
            return {"n_runs": len(d),
                    "timesteps": int(sum(r["timesteps"] for r in d.values())),
                    "demo_transitions": int(sum(r["demo_transitions"] for r in d.values())),
                    "core_h": float(sum(r["wall_s"] + r["demo_wall_s"] for r in d.values()) / 3600.0)}

        out[t] = {"all": agg(rs), "final": agg(fin), "runs": rs}
    return out


# ---------------------------------------------------------------- 開發回合
def dev_sessions(progress_md: str, task_ids) -> int:
    """PROGRESS.md 中標題含任一 TaskID 的開發紀錄筆數（排除 QA 與「依 Dof 要求」的重新渲染）。"""
    n = 0
    for line in progress_md.splitlines():
        if not line.startswith("## ") or "QA" in line or "重新渲染" in line:
            continue
        head = line.split("｜", 1)[-1]
        if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![0-9a-z])", head) for t in task_ids):
            n += 1
    return n


# ---------------------------------------------------------------- 策略大小
def mlp_macs(shapes: list[tuple[int, ...]]) -> int:
    """全連接層乘加數：每個 2 維權重 (out, in) 貢獻 out·in。"""
    return int(sum(s[0] * s[1] for s in shapes if len(s) == 2))


def policy_footprint(zip_path: Path) -> dict:
    """SB3 zip 內 policy.pth 的參數量（全部／actor）、actor 乘加數與檔案大小。不需載入環境。"""
    import torch

    with zipfile.ZipFile(zip_path) as z:
        sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    n_all = sum(int(v.numel()) for v in sd.values())
    # SAC：actor.*；PPO：mlp_extractor.policy_net.* + action_net.*（值網路不參與推論）
    actor_keys = [k for k in sd if k.startswith("actor.")] or \
        [k for k in sd if k.startswith(("mlp_extractor.policy_net", "action_net", "log_std"))]
    n_actor = sum(int(sd[k].numel()) for k in actor_keys)
    # SAC 的 actor.log_std 為 Linear 層，確定性推論時仍會計算 → 計入
    macs = mlp_macs([tuple(sd[k].shape) for k in actor_keys if k.endswith("weight")])
    return {"params_all": n_all, "params_actor": n_actor, "actor_macs": macs,
            "zip_bytes": Path(zip_path).stat().st_size}


# ---------------------------------------------------------------- 有效產能
def episode_time(r: dict, dt: float = 0.05) -> float:
    """單回合佔用時間：成功取首次成功時間 t_cycle；失敗取回合實際長度 steps·dt（逾時或碰撞終止）。
    失敗的真實代價（人工復歸、重新上料）只會更大，因此這是失敗成本的下界。"""
    return float(r["t_cycle"]) if r["success"] and r.get("t_cycle") is not None else float(r["steps"]) * dt


def effective_throughput(results: list[dict], dt: float = 0.05) -> float:
    """有效產能（成功件/小時）＝ 3600·Σ成功 / Σ回合佔用時間。"""
    T = sum(episode_time(r, dt) for r in results)
    return 3600.0 * sum(bool(r["success"]) for r in results) / max(T, 1e-12)


def break_even_success(t_fast: float, rate_ref: float, t_fail: float) -> float:
    """週期 t_fast 的方法要達到參考有效產能 rate_ref（件/秒）所需的成功率 p*。

    產能 R(p) = p / (p·t_fast + (1−p)·t_fail)。令 R(p*) = rate_ref 解得
    p* = rate_ref·t_fail / (1 − rate_ref·t_fast + rate_ref·t_fail)。
    R 對 p 單調遞增（t_fail > 0），p* > 1 表示即使 100 % 成功也追不上。"""
    return rate_ref * t_fail / (1.0 - rate_ref * t_fast + rate_ref * t_fail)


def hybrid_throughput(primary: list[dict], fallback: list[dict], dt: float = 0.05,
                      detect_s: float | None = None) -> dict:
    """「RL 先做、失敗改用傳統」的有效產能（同一情境逐一配對）。

    情境 i：主方法成功 → 佔用 t_cycle；失敗 → 佔用偵測時間（預設為主方法回合實際長度 steps·dt，
    即逾時才發現；給 detect_s 則取 min(steps·dt, detect_s)）再加上退路方法的佔用時間。
    假設失敗後場景可回到該情境初始狀態重做（T208c 的恢復策略要驗證的正是這個假設）。"""
    assert [r["seed"] for r in primary] == [r["seed"] for r in fallback]
    T, k, n_fb = 0.0, 0, 0
    for a, b in zip(primary, fallback):
        if a["success"]:
            T += episode_time(a, dt)
            k += 1
        else:
            t_det = float(a["steps"]) * dt
            if detect_s is not None:
                t_det = min(t_det, detect_s)
            T += t_det + episode_time(b, dt)
            k += int(bool(b["success"]))
            n_fb += 1
    return {"success": k / len(primary), "throughput_h": 3600.0 * k / max(T, 1e-12), "n_fallback": n_fb}
