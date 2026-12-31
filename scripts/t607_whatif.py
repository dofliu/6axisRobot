"""T607 工作站數位分身 what-if 工具：命令列介面、情境案例與「模型 vs 物理模擬」的評估。

日常使用（快速模型，約數秒；不需要物理模擬）
  PYTHONPATH=. python3 scripts/t607_whatif.py --set "T_m=20" [--base "rate_h=20,safety=ssm"] [--seeds 20]
  PYTHONPATH=. python3 scripts/t607_whatif.py --sweep "T_m=10:60:10" --base "T_a=15"       # 單參數掃描
  PYTHONPATH=. python3 scripts/t607_whatif.py --tornado --base "rate_h=20,safety=ssm"       # 各參數 ±20 % 的影響
  PYTHONPATH=. python3 scripts/t607_whatif.py --verify "T_m=20" --seeds 3                   # 物理複核（每班 15–20 分鐘）

評估流程（本報告）
  --calib        種子 0 校正班次（物理，記錄關節路徑）與基準班次
  --components   由校正班次與既有報告資料產生 data/T607_components.json（含 SSM 站位損失表）
  --develop      以既有班次（T305a/T305b/F007/T306b/T606）檢查快速模型（發展集）
  --predict      寫出所有案例的預測（在物理驗證前提交）
  --physics      案例的物理班次（--phys-seeds，預設 1–3；快取 data/t607_runs/；以 numpy 2.5.3 執行，同 T306b／T606）
  --analyse      誤差統計、案例表、掃描 → docs/test-reports/data/<TAG>.json

情境案例（每格 30 分鐘 × 種子 1–3；「引用」＝同一版行為的既有班次）
  A 產能瓶頸（無故障）      base(T_a 15, T_m 30)、A_Tm15、A_Tm60、A_Ta10Tm10、A_Ta30
  B 故障與人員回應（λ_f=20） B0(t_r 60，引用 F007)、B_tr15、B_tr180、B_r40(λ_f=40)
  C 人員進場與 SSM（λ_f=20） C0(引用 T606)、C_k4(每 4 箱走入一次)、C_d25(站位外移 0.25 m)、C_both

事先判準（物理驗證前提交；發展集只用既有班次與 base）
  M1 絕對誤差：10 個新情境各 3 種子平均的總產出，快速模型相對誤差的平均 ≤ 5 %（A 組）、≤ 10 %（B、C 組）。
  M2 決策：相對各組基準的總產出變化 Δ，|快速 − 物理| ≤ 3 件；物理 |Δ| > 3 件時方向須相同。逐情境判定。
  M3 瓶頸：A 組 5 個情境的瓶頸分類（來料／機台／手臂，`whatif.bottleneck`）物理與快速模型相同。
  M4 快速模型的平均相對誤差小於解析式。
  C 組另以種子 1–6 重複 M2 的比較（T606 的基準有 6 個種子）；主要判定仍用種子 1–3，時間不足時在報告說明。
  B、C 組的物理結果受故障後的事件分歧影響（T305b、T606 已記錄），3 種子的平均本身有抽樣誤差：
  另列物理的種子間標準差，誤差落在其 95 % t 區間內者註明「物理資料不足以分辨」。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from collections import Counter
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

from sixaxis.whatif import (  # noqa: E402
    COMP_FILE,
    STAND_OFFS,
    Components,
    Scenario,
    VisitReplay,
    bottleneck,
    closed_form,
    fast_mean,
    fast_shift,
    motion_segments,
    parse_set,
    run_physics,
    visit_paths,
)

TAG = "2026-12-31_T607"
OUT = Path("docs/test-reports/data") / f"{TAG}.json"
PRED = Path("docs/test-reports/data") / f"{TAG}_predictions.json"
CACHE = Path(os.environ.get("T607_CACHE", "data/t607_runs"))
SEEDS = (1, 2, 3)
SEEDS6 = (1, 2, 3, 4, 5, 6)  # C 組的第二層比較
REPS = 40

_F, _S = {"rate_h": 20.0}, {"rate_h": 20.0, "safety": "ssm"}
CASES = {
    "base": {}, "A_Tm15": {"T_m": 15.0}, "A_Tm60": {"T_m": 60.0}, "A_Ta10Tm10": {"T_a": 10.0, "T_m": 10.0},
    "A_Ta30": {"T_a": 30.0},
    "B0": _F, "B_tr15": _F | {"t_response": 15.0}, "B_tr180": _F | {"t_response": 180.0}, "B_r40": {"rate_h": 40.0},
    "C0": _S, "C_k4": _S | {"swap_batch": 4}, "C_d25": _S | {"stand_off": 0.25},
    "C_both": _S | {"swap_batch": 4, "stand_off": 0.25},
}
# 追加驗證（看過上面 10 個情境的物理結果與快速模型掃描後加做，不計入 M1–M4；預測同樣先提交）：
# 快速模型預測加工縮短到 15 s 後，減少進場＋外移站位的收益變大。判準：物理 3 種子的 Δ 總產出 ≥ 3 件且逐種子皆 > 0
EXTRA = {"D0": _S | {"T_m": 15.0}, "D_both": _S | {"T_m": 15.0, "swap_batch": 4, "stand_off": 0.25}}
PRED_X = Path("docs/test-reports/data") / f"{TAG}_predictions_extra.json"
GROUP_BASE = {"A": "base", "B": "B0", "C": "C0"}
CITED = ("B0", "C0")  # 引用既有班次
NEW = [k for k in CASES if k not in CITED and k != "base"]


def scen(name: str) -> Scenario:
    return Scenario(name=name, **(CASES | EXTRA)[name])


# ====================================================================== 物理班次
def cell_job(a):
    kw, seed, rec = a
    sc = Scenario(**kw)
    f = CACHE / f"{sc.name}_s{seed}.json"
    if f.exists():
        return sc.name, seed, None
    CACHE.mkdir(parents=True, exist_ok=True)
    # F013 之後的預設行為不同；本報告的班次固定為當時的行為（--verify 用目前的預設）
    m = run_physics(sc, seed, rec, contact_fix=sc.name.startswith("verify_"))
    r = m.pop("_rec", None)
    if r is not None:
        np.savez_compressed(CACHE / f"{sc.name}_s{seed}_rec.npz", **r)
    f.write_text(json.dumps(m, default=float))
    print(sc.name, seed, "finished", m["finished"], "sorted", m["sorted"], "A", round(m["availability"], 3), "wall",
          round(m["wall"]), flush=True)
    return sc.name, seed, m["wall"]


def run_cells(jobs, procs: int):
    with Pool(procs, maxtasksperchild=1) as p:
        for _ in p.imap_unordered(cell_job, jobs, chunksize=1):
            pass


def load_cell(name: str, seed: int) -> dict | None:
    f = CACHE / f"{name}_s{seed}.json"
    return json.loads(f.read_text()) if f.exists() else None


# ====================================================================== 元件參數
def _t305b():
    spec = importlib.util.spec_from_file_location("t305b_report", Path(__file__).with_name("t305b_report.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fault_counts() -> dict:
    """掉落 → 遺失、推移 → 死結的次數（F007 之後的行為；T305b 只用於掉落）。
    同一種子在不同條件下的故障序列相同，但軌跡在第一個故障後分歧，各條件視為不同的班次。"""
    from sixaxis.shiftfault import fault_schedule

    rows = [("timer", r["seed"], r["operator"]) for r in json.load(open("data/2026-12-10_F007.json"))["shifts"]
            if r["fix"]]
    rows += [(r["cond"], r["seed"], r["calls"])
             for r in json.load(open("docs/test-reports/data/2026-12-30_T606.json"))["cells"]["runs"]
             if r["cond"] in ("ssm", "dir", "none") and r.get("calls") is not None]
    n = Counter()
    for _, s, calls in rows:
        k = Counter(f["kind"] for f in fault_schedule(s, 1800.0, 20.0))
        c = Counter(calls)
        n.update(move=k["move"], drop=k["drop"], dead=c["grasp_deadlock"], lost=c["part_lost"], shifts=1)
    for r in json.load(open("data/2026-12-09_T305b.json"))["runs"]:
        if r["cond"] != "nominal":
            n["drop"] += sum(f["label"] == "drop" and f["fired"] for f in r["faults"])
            n["lost"] += sum(o["why"] == "part_lost" for o in r["operator"])
            n["shifts"] += 1
    return dict(n)


def unload_share(c: Components) -> float:
    """快速模型中「掉落」故障落在下料技能的比例（p_lost = p_lost_any/此比例）。"""
    c1 = replace(c, p_lost=1.0)
    n = k = 0
    for s in range(100, 160):
        r = fast_shift(Scenario(rate_h=20.0), s, c1)
        n += r["n_drop"]
        k += r["n_lost"]
    return k / max(n, 1)


def _visit_job(a):
    kind, t_call, d, rep = a
    path, ta, tb = visit_paths(kind, t_call, d, 30.0 if kind == "belt" else None)
    r = _visit_job.R.loss(path, ta, tb, (rep, int(t_call * 100)))
    return kind, d, r["lost"]


def _visit_init(npz, rho):
    from sixaxis.ssm import SSMConfig
    from sixaxis.whatif import V_MAX

    z = np.load(npz)
    _visit_job.R = VisitReplay(motion_segments(z["q"], float(z["dt"]), float(z["t0"])), rho, SSMConfig(v_max=V_MAX))


def rho_table() -> list[float]:
    """連桿群半徑（同班次安全層：門外點姿態、持握件包絡）。"""
    import tempfile

    from sixaxis.graspsim import GraspScene
    from sixaxis.sorting import ik_near
    from sixaxis.ssm import link_geometry
    from sixaxis.ssmshift import PART_HALF
    from sixaxis.tending import P_OUT, Q_REF

    with tempfile.TemporaryDirectory() as td:
        s = GraspScene(workcell=True, urdf_path=Path(td) / "a.urdf")
        s.sim.set_state(ik_near(P_OUT, 0.0, Q_REF))
        out = [float(np.max(np.linalg.norm(g, axis=1))) for g in link_geometry(s.sim, s.r, part_half=PART_HALF)]
        s.close()
    return out


def ssm_table(procs: int) -> dict:
    """每次人員進場的平均損失 [s]：以校正班次的運動重播；換箱／換棧板用該班次實際的滿箱時刻，
    帶端介入（停留 30 s）取 12 個均勻時刻。每次進場 2 組感測雜訊。"""
    m = load_cell("calib", 0)
    J = []
    for e in m["exchanges"]:
        J += [(e["what"], e["t_start"], d, r) for d in STAND_OFFS for r in range(2)]
    J += [("belt", 60.0 + 140.0 * i, d, r) for i in range(12) for d in STAND_OFFS for r in range(2)]
    with Pool(procs, initializer=_visit_init, initargs=(str(CACHE / "calib_s0_rec.npz"), rho_table())) as p:
        R = p.map(_visit_job, J, chunksize=4)
    kinds = ("binA", "binB", "pallet", "belt")
    cell = {(k, d): [x for kk, dd, x in R if kk == k and dd == d] for k in kinds for d in STAND_OFFS}
    return {"stand_off": list(STAND_OFFS), "L": {k: [float(np.mean(cell[k, d])) for d in STAND_OFFS] for k in kinds},
            "sd": {k: [float(np.std(cell[k, d], ddof=1)) for d in STAND_OFFS] for k in kinds},
            "n": {k: len(cell[k, 0.0]) // 2 for k in kinds}}


def build_components(procs: int) -> dict:
    m = load_cell("calib", 0)
    D: dict = {}
    for s in m["skill_log"]:
        if s["ok"] and s["action"] != "wait":
            k = s["action"]
            k += "_" + s["cls"] if k == "sort" else "_" + ("bench" if s["src"] == "bench" else "tray") if k == "load" else ""
            D.setdefault(k, []).append(s["t1"] - s["t0"])
    # 由帶上直接上料很少發生：校正班次若沒有樣本，取 T305b 標稱班次
    old = [s for r in json.load(open("data/2026-12-09_T305b.json"))["runs"] if r["cond"] == "nominal" for s in r["skill_log"]
           if s["action"] == "load" and s["ok"] and s["src"] == "bench"]
    if len(D.get("load_bench", [])) < 3:
        D["load_bench"] = D.get("load_bench", []) + [s["t1"] - s["t0"] for s in old]
    un = [s["t1"] for s in m["skill_log"] if s["action"] == "unload" and s["ok"]]
    fin = [x + m["t0"] for x in m["fin_times"]]
    t_fin = [min(u - f for u in un if u >= f - 1e-6) for f in fin if any(u >= f - 1e-6 for u in un)]
    # 自動恢復的額外耗時（T305b 逐故障歸因）
    ex: dict = {"no_close": [], "no_open": [], "drop": [], "move": []}
    for cond in ("r10", "r20"):
        for p in json.load(open("data/2026-12-09_T305b.json"))["summary"]["conds"][cond]["per_seed"]:
            for a in p["attrib"]:
                if a["result"] == "auto" and a.get("extra") is not None:
                    ex[{"no_close_tr": "no_close", "no_open_tr": "no_open"}.get(a["label"], a["label"])].append(a["extra"])
    n = fault_counts()
    c = Components(t={k: float(np.mean(v)) for k, v in D.items()}, t_fin=float(np.mean(t_fin)),
                   extra={k: float(np.mean(v)) for k, v in ex.items()}, p_dead=n["dead"] / n["move"])
    share = unload_share(c)
    c.p_lost_any = n["lost"] / n["drop"]
    c.p_lost = min(1.0, c.p_lost_any / share)
    c.ssm = ssm_table(procs)
    # 重播只看標稱班次的運動；以 T606 ssm 班次（基準條件、原站位）的實測平均校正換箱／換棧板的大小，
    # 站位外移的相對變化仍完全來自重播。帶端介入樣本少（5 次），不校正
    raw = {k: list(v) for k, v in c.ssm["L"].items()}
    chk = visit_check(c)
    scale = {k: chk[k]["shift"] / chk[k]["replay"] if k != "belt" else 1.0 for k in raw}
    c.ssm.update(raw=raw, scale=scale, L={k: [x * scale[k] for x in v] for k, v in raw.items()})
    c.save()
    return {"skills": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)} for k, v in D.items()},
            "visit_check": chk, "extra_n": {k: len(v) for k, v in ex.items()}, "extra_sd": {k: float(np.std(v)) for k, v in ex.items()},
            "counts": n, "unload_share": share, "numpy": np.__version__, "calib_wall": m["wall"]}


# ====================================================================== 發展集
def dev_rows(c: Components) -> list[dict]:
    """快速模型／解析式 vs 既有物理班次（都是基準參數或 T_a = 24 s，未用來挑選案例）。"""
    R = []
    for f in ("2026-12-08_T305a", "2026-12-08_T305a_heldout"):
        R += [(f"T305a {r['cond']}", Scenario(T_a=r["T_a"]), r["seed"], r) for r in json.load(open(f"data/{f}.json"))["runs"]]
    R += [("F007 timer", Scenario(rate_h=20.0), r["seed"], r) for r in json.load(open("data/2026-12-10_F007.json"))["shifts"]
          if r["fix"]]
    for r in json.load(open("docs/test-reports/data/2026-12-30_T606.json"))["cells"]["runs"]:
        if r["cond"] in ("ssm", "none"):
            R.append((f"T606 {r['cond']}", Scenario(rate_h=20.0, safety=r["cond"]), r["seed"], r))
    out = []
    for nm, sc, s, r in R:
        q, cf = fast_mean(sc, [s], c, REPS), closed_form(sc, c)
        out.append({"set": nm, "seed": s, "sim": [r["finished"], r["sorted"]], "fast": [q["finished"], q["sorted"]],
                    "cf": [cf["finished"], cf["sorted"]], "t_lost": [r.get("t_lost"), q["t_lost"]]})
    return out


def dev_summary(rows) -> dict:
    out = {}
    for nm in dict.fromkeys(r["set"] for r in rows):
        x = [r for r in rows if r["set"] == nm]
        sim, fa, cf = (np.array([r[k] for r in x], float) for k in ("sim", "fast", "cf"))
        out[nm] = {"n": len(x), "seeds": [r["seed"] for r in x], "sim": sim.mean(0).tolist(), "fast": fa.mean(0).tolist(),
                   "cf": cf.mean(0).tolist(), "mae_fast": np.abs(fa - sim).mean(0).tolist(),
                   "max_fast": np.abs(fa - sim).max(0).tolist(),
                   "t_lost": [float(np.mean([r["t_lost"][0] or 0.0 for r in x])), float(np.mean([r["t_lost"][1] for r in x]))]}
    return out


def visit_check(c: Components) -> dict:
    """重播的每次進場損失 vs T606 ssm 班次（種子 1–6，原站位）的實測平均。
    介入只計非夾爪故障的呼叫（夾爪故障時手臂本來就停著，損失為 0）。"""
    R = [r for r in json.load(open("docs/test-reports/data/2026-12-30_T606.json"))["cells"]["runs"] if r["cond"] == "ssm"]
    out = {}
    for k, kk in (("binA", "binA"), ("binB", "binB"), ("pallet", "pallet"), ("belt", "intervene")):
        n = sum(r["by_kind"].get(kk, {"n": 0})["n"] for r in R)
        if k == "belt":
            n = sum(x != "gripper_fault" for r in R for x in r["calls"])
        out[k] = {"replay": c.loss(k, 0.0), "shift": sum(r["by_kind"].get(kk, {"t_lost": 0.0})["t_lost"] for r in R) / n, "n": n}
    return out


# ====================================================================== 預測與分析
def predict(c: Components, names=tuple(CASES)) -> dict:
    out = {}
    for k in names:
        sc = scen(k)
        q, cf = fast_mean(sc, SEEDS, c, REPS), closed_form(sc, c)
        out[k] = {"scenario": asdict(sc), "fast": q | {"bottleneck": bottleneck(q, sc)}, "closed": cf}
        if k[0] == "C":
            out[k]["fast6"] = fast_mean(sc, SEEDS6, c, REPS)
    return out


def physics_row(k: str, s: int) -> dict | None:
    if k == "B0":
        r = next(x for x in json.load(open("data/2026-12-10_F007.json"))["shifts"] if x["seed"] == s and x["fix"])
        return {x: r[x] for x in ("finished", "sorted", "scrapped", "availability", "n_interventions")} | {
            "output": r["finished"] + r["sorted"] + r["scrapped"], "calls": r["operator"], "cited": "F007"}
    if k == "C0":
        r = next(x for x in json.load(open("docs/test-reports/data/2026-12-30_T606.json"))["cells"]["runs"]
                 if x["seed"] == s and x["cond"] == "ssm")
        return {x: r[x] for x in ("finished", "sorted", "output", "availability", "t_lost", "min_S_moving")} | {
            "scrapped": r["output"] - r["finished"] - r["sorted"], "calls": r["calls"], "cited": "T606",
            "n_visits": sum(r["n_entries"].values()), "n_entries": r["n_entries"],
            "by_kind": {a: {"n": b["n"], "t_lost": b["t_lost"]} for a, b in r["by_kind"].items()}}
    r = load_cell(k, s)
    if r is None:
        return None
    o = {x: r[x] for x in ("finished", "sorted", "output", "scrapped", "availability", "n_interventions", "backlog_end",
                           "arm_util", "machine_util", "skill_mean_ok", "fin_times", "wall", "numpy", "errors")}
    o["util_machine"] = o.pop("machine_util")
    # 手臂利用率只計四種技能（`shift_metrics` 的 arm_util 另含人員介入的停線時間）
    o["arm_util"] = sum(r["skill_time"].get(x, 0.0) for x in ("load", "unload", "refill", "sort")) / r["T_shift"]
    o["calls"] = [x["why"] for x in r["operator"]]
    o["audit_bad"], o["final_bad"] = len(r["audit_bad"]), len(r["final_audit"]["abnormal"])
    if "ssm" in r:
        by: dict = {}
        for j in r["jobs"]:
            b = by.setdefault(j["kind"], {"n": 0, "t_lost": 0.0})
            b["n"] += 1
            b["t_lost"] += j["t_lost"]
        x = r["ssm"]
        o |= {"t_lost": x["t_lost"], "min_S_moving": x["min_S_moving"], "n_contact_moving": x["n_contact_moving"],
              "n_visits": sum(r["n_entries"].values()), "n_entries": r["n_entries"], "by_kind": by}
    return o


def t_half(v) -> float:
    from scipy.stats import t as tdist

    v = np.asarray(v, float)
    return float(tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def compare(pred: dict) -> dict:
    """物理 vs 提交的預測。closed_fix：更正後的解析式（提交版誤把「下料時掉落」的條件機率用在所有掉落，
    高估停機；判定 M4 用提交版，更正版並列）。"""
    out, comp = {}, Components.load()
    for k in CASES:
        rows = [physics_row(k, s) for s in SEEDS]
        if any(r is None for r in rows):
            continue
        P, C = pred[k]["fast"], pred[k]["closed"]
        x = {"rows": rows}
        for q in ("finished", "sorted", "output", "availability"):
            v = [r[q] for r in rows]
            x[q] = {"sim": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "half": t_half(v), "vals": v, "fast": P[q],
                    "closed": C[q], "fast_seed": [p[q] for p in P["per_seed"]]}
        o = x["output"]
        x["closed_fix"] = closed_form(scen(k), comp)
        x["err_closed_fix"] = x["closed_fix"]["output"] / o["sim"] - 1.0
        x["err_fast"], x["err_closed"] = o["fast"] / o["sim"] - 1.0, o["closed"] / o["sim"] - 1.0
        if "arm_util" in rows[0]:
            m = {q: float(np.mean([r[q] for r in rows])) for q in ("arm_util", "backlog_end", "availability", "util_machine")}
            x["util"] = {"sim": m, "fast": {q: P[q] for q in m}}
            x["bottleneck"] = {"sim": bottleneck(m, scen(k)), "fast": P["bottleneck"], "closed": C["bottleneck"]}
        out[k] = x
    for k, x in out.items():
        b = GROUP_BASE.get(k[0])
        if b in out and k != b:
            d = np.array(x["output"]["vals"]) - np.array(out[b]["output"]["vals"])
            x["delta"] = {"base": b, "sim": float(d.mean()), "half": t_half(d), "vals": d.tolist(),
                          "fast": x["output"]["fast"] - out[b]["output"]["fast"],
                          "closed": x["output"]["closed"] - out[b]["output"]["closed"]}
        P = pred[k]["fast"]["per_seed"]
        x["run_err"] = [[P[i][q] - r[q] for q in ("finished", "sorted", "output")] for i, r in enumerate(x["rows"])]
    # C 組第二層：種子 1–6（跑完的情境才列）
    six = {}
    for k in (k for k in CASES if k[0] == "C"):
        rows = [physics_row(k, s) for s in SEEDS6]
        if all(rows):
            six[k] = {"rows": rows, "fast": pred[k]["fast6"]["output"], "fast_t_lost": pred[k]["fast6"]["t_lost"]}
    for k, x in six.items():
        x["output"] = [r["output"] for r in x["rows"]]
        x["t_lost"] = [r["t_lost"] for r in x["rows"]]
        if k != "C0" and "C0" in six:
            for q, f in (("output", "fast"), ("t_lost", "fast_t_lost")):
                d = np.subtract(x[q], [r[q] for r in six["C0"]["rows"]])
                x["d_" + q] = {"sim": float(d.mean()), "half": t_half(d), "vals": d.tolist(), "fast": x[f] - six["C0"][f]}
    if len(six) > 1:
        out["_six"] = six
    return out


def extra_compare() -> dict:
    if not PRED_X.exists():
        return {}
    pred, out = json.loads(PRED_X.read_text()), {}
    for k in EXTRA:
        rows = [physics_row(k, s) for s in SEEDS]
        if not all(rows):
            return {}
        out[k] = {"rows": rows, "output": [r["output"] for r in rows], "t_lost": [r["t_lost"] for r in rows],
                  "fast": pred[k]["fast"]["output"], "fast_seed": [p["output"] for p in pred[k]["fast"]["per_seed"]],
                  "closed": pred[k]["closed"]["output"], "fast_t_lost": pred[k]["fast"]["t_lost"]}
    d = np.subtract(out["D_both"]["output"], out["D0"]["output"])
    out["delta"] = {"sim": float(d.mean()), "half": t_half(d), "vals": d.tolist(), "fast": out["D_both"]["fast"] - out["D0"]["fast"],
                    "closed": out["D_both"]["closed"] - out["D0"]["closed"], "ok": bool(d.mean() >= 3.0 and np.all(d > 0))}
    return out


def verdicts(cmp: dict) -> dict:
    new = [k for k in NEW if k in cmp]
    e = {g: [abs(cmp[k]["err_fast"]) for k in new if k[0] == g] for g in "ABC"}
    bc = e["B"] + e["C"]
    m2 = {k: {"diff": cmp[k]["delta"]["fast"] - cmp[k]["delta"]["sim"], "within3": abs(
        cmp[k]["delta"]["fast"] - cmp[k]["delta"]["sim"]) <= 3.0, "sign": abs(cmp[k]["delta"]["sim"]) <= 3.0 or
        np.sign(cmp[k]["delta"]["fast"]) == np.sign(cmp[k]["delta"]["sim"])} for k in new if "delta" in cmp[k]}
    a = [k for k in ("base", *new) if k in cmp and k[0] in "bA"]
    ef, ec, ecf = (float(np.mean([abs(cmp[k][q]) for k in new])) if new else None
                   for q in ("err_fast", "err_closed", "err_closed_fix"))
    return {"M1_A": float(np.mean(e["A"])) if e["A"] else None, "M1_BC": float(np.mean(bc)) if bc else None,
            "M1_max": max(((abs(cmp[k]["err_fast"]), k) for k in new), default=None),
            "M2": {k: {q: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for q, v in x.items()} for k, x in m2.items()},
            "M3": {k: cmp[k]["bottleneck"] for k in a if "bottleneck" in cmp[k]}, "M4": {"fast": ef, "closed": ec, "closed_fix": ecf}}


def _sweep_job(a):
    kw, n_seed, reps, c = a
    sc = Scenario(**kw)
    q = fast_mean(sc, range(1, n_seed + 1), c, reps)
    return {k: v for k, v in q.items() if k not in ("per_seed", "seeds")} | {"bottleneck": bottleneck(q, sc)}


def sweeps(c: Components, n_seed: int = 12, procs: int = 4) -> dict:
    """快速模型的參數圖（種子 1..n）。"""
    Ta, Tm = [10, 12, 14, 16, 18, 20, 24, 28, 32], [10, 15, 20, 25, 30, 40, 50, 60]
    J = [("map", {"T_a": ta, "T_m": tm}, {"T_a": float(ta), "T_m": float(tm)}, 1) for tm in Tm for ta in Ta]
    J += [("fault", {"rate_h": lam, "t_response": tr}, {"rate_h": float(lam), "t_response": float(tr)}, 10)
          for lam in (0, 5, 10, 20, 30, 40) for tr in (15, 60, 120, 180)]
    J += [("ssm", {"swap_batch": k, "stand_off": d}, _S | {"swap_batch": k, "stand_off": d}, 10)
          for k in (1, 2, 3, 4, 6, 8) for d in (0.0, 0.1, 0.2, 0.25, 0.3, 0.4)]
    J += [("ssm_none", {}, {"rate_h": 20.0, "safety": "none"}, 10)]
    # 機台不再是瓶頸時（加工 10／15 s），減少進場與外移站位的價值
    J += [("ssm_tm", {"T_m": tm, "swap_batch": k, "stand_off": d}, _S | {"T_m": tm, "swap_batch": k, "stand_off": d}, 10)
          for tm in (10.0, 15.0, 20.0, 30.0) for k, d in ((1, 0.0), (4, 0.25))]
    with Pool(procs) as p:
        R = p.map(_sweep_job, [(kw, n_seed, reps, c) for _, _, kw, reps in J], chunksize=2)
    out: dict = {"seeds": n_seed, "Ta": Ta, "Tm": Tm, "map": [], "fault": [], "ssm": [], "ssm_tm": []}
    for (g, key, _, _), r in zip(J, R, strict=True):
        if g == "ssm_none":
            out[g] = r
        else:
            out[g].append(key | r)
    return out


TORNADO = ("T_a", "T_m", "T_bin_swap", "T_pallet_swap", "rate_h", "t_response")


def tornado(base: Scenario, c: Components, seeds, frac: float = 0.2) -> list[dict]:
    b = fast_mean(base, seeds, c, 10)
    out = []
    for k in TORNADO:
        v = getattr(base, k)
        if not v:
            continue
        lo, hi = (fast_mean(replace(base, **{k: v * f}), seeds, c, 10)["output"] - b["output"] for f in (1 - frac, 1 + frac))
        out.append({"param": k, "value": v, "minus": lo, "plus": hi})
    return sorted(out, key=lambda r: -max(abs(r["minus"]), abs(r["plus"])))


# ====================================================================== 日常使用的輸出
LABEL = {"arrivals": "來料", "machine": "機台", "arm": "手臂"}


def show(rows: list[tuple[str, dict, dict]], sc0: Scenario):
    print(f"{'情境':<34}{'成品':>8}{'分類':>8}{'總產出':>9}{'可用率':>8}{'瓶頸':>6}{'解析式總產出':>12}")
    for nm, q, cf in rows:
        print(f"{nm:<34}{q['finished']:>8.1f}{q['sorted']:>8.1f}{q['output']:>9.1f}{q['availability']:>8.3f}"
              f"{LABEL[bottleneck(q, sc0)]:>6}{cf['output']:>12.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", metavar="K=V,…", help="改變的參數（快速模型，與 --base 比較）")
    ap.add_argument("--base", default="", metavar="K=V,…", help="基準情境（預設：飽和班次、無故障）")
    ap.add_argument("--sweep", metavar="K=a:b:step")
    ap.add_argument("--tornado", action="store_true")
    ap.add_argument("--verify", metavar="K=V,…", help="物理複核（每班 15–20 分鐘）")
    ap.add_argument("--seeds", type=int, default=20, help="快速模型的種子數；--verify 時為物理班次數（請給小的數字）")
    ap.add_argument("--procs", type=int, default=4)
    for k in ("calib", "components", "develop", "predict", "predict-extra", "physics", "analyse"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--cases", nargs="+", default=NEW)
    ap.add_argument("--phys-seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    base = Scenario(**parse_set(a.base))
    w = time.time()
    if a.calib:
        run_cells([({"name": "calib"}, 0, True)] + [({"name": "base"}, s, False) for s in SEEDS], a.procs)
    if a.components:
        r = build_components(a.procs)
        (CACHE / "components_meta.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1), COMP_FILE.read_text())
    c = None if a.calib or a.physics else Components.load()
    if a.develop:
        rows = dev_rows(c)
        for r in rows:
            print(r)
        print(json.dumps(dev_summary(rows), indent=1))
    if a.predict:
        PRED.parent.mkdir(parents=True, exist_ok=True)
        PRED.write_text(json.dumps(predict(c), indent=1, default=float, ensure_ascii=False))
        for k, x in json.loads(PRED.read_text()).items():
            print(k, {q: round(x["fast"][q], 1) for q in ("finished", "sorted", "output", "t_lost")}, x["fast"]["bottleneck"],
                  "| closed", {q: round(x["closed"][q], 1) for q in ("finished", "sorted", "output")}, x["closed"]["bottleneck"])
    if a.predict_extra:
        PRED_X.write_text(json.dumps(predict(c, tuple(EXTRA)), indent=1, default=float, ensure_ascii=False))
        for k, x in json.loads(PRED_X.read_text()).items():
            print(k, [round(p["output"], 1) for p in x["fast"]["per_seed"]], round(x["fast"]["output"], 1), round(x["closed"]["output"], 1))
    if a.physics:  # 種子優先：中斷時仍有完整的情境比較
        run_cells([({"name": k} | (CASES | EXTRA)[k], s, False) for s in a.phys_seeds for k in a.cases], a.procs)
    if a.analyse:
        pred = json.loads(PRED.read_text())
        cmp = compare(pred)
        six = cmp.pop("_six", {})
        rows = dev_rows(c)
        res = {"tag": TAG, "numpy_analyse": np.__version__, "cases": {k: asdict(scen(k)) for k in CASES},
               "components": json.loads(COMP_FILE.read_text()), "components_meta": json.loads(
                   (CACHE / "components_meta.json").read_text()), "develop": {"rows": rows, "summary": dev_summary(rows)},
               "compare": cmp, "six": six, "extra": extra_compare(), "verdicts": verdicts(cmp), "sweeps": sweeps(c, procs=a.procs),
               "tornado": {"base": tornado(Scenario(rate_h=20.0), c, range(1, 21)),
                           "ssm": tornado(Scenario(rate_h=20.0, safety="ssm"), c, range(1, 21))}}
        f = CACHE / "demo.json"
        if f.exists():  # 示範段（t607_media.py --anim）
            res["demo"] = {k: {q: v for q, v in x.items() if q not in ("t", "n", "jobs", "fast")} | {"fast_output": x["fast"][-1]}
                           for k, x in json.loads(f.read_text()).items() if k != "rec"}
        OUT.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
        print(json.dumps(res["verdicts"], indent=1, default=float, ensure_ascii=False))
    if a.verify:
        sc = replace(base, name="verify_" + a.verify.replace("=", "").replace(",", "_").replace(".", "p"), **parse_set(a.verify))
        kw = asdict(sc)
        kw["mix"] = tuple(tuple(x) for x in kw["mix"])
        S = range(1, a.seeds + 1)
        run_cells([(kw, s, False) for s in S], a.procs)
        R, q = [load_cell(sc.name, s) for s in S], fast_mean(sc, S, c, REPS)
        print(f"{'種子':<8}{'物理 成品/分類':>14}{'快速模型 成品/分類':>18}")
        for s, r, f in zip(S, R, q["per_seed"], strict=True):
            print(f"{s:<10}{r['finished']:>6}/{r['sorted']:<6}{f['finished']:>14.1f}/{f['sorted']:.1f}")
        print(f"總產出平均：物理 {np.mean([r['output'] for r in R]):.1f}、快速模型 {q['output']:.1f} 件")
    if a.set or a.sweep or a.tornado:
        S = range(1, a.seeds + 1)
        if a.tornado:
            for r in tornado(base, c, S):
                print(f"{r['param']:<14}{r['value']:>7.1f}   −20 %：{r['minus']:+6.1f} 件   +20 %：{r['plus']:+6.1f} 件")
        else:
            L = [("基準", base)]
            if a.set:
                L.append((a.set, replace(base, **parse_set(a.set))))
            if a.sweep:
                k, _, rng = a.sweep.partition("=")
                lo, hi, st = (float(x) for x in rng.split(":"))
                L += [(f"{k}={v:g}", replace(base, **parse_set(f"{k}={v:g}"))) for v in np.arange(lo, hi + st / 2, st)]
            show([(nm, fast_mean(sc, S, c, 10), closed_form(sc, c)) for nm, sc in L], base)
        print(f"（快速模型，{a.seeds} 個種子平均；每班 {base.T_shift / 60:g} 分鐘）")
    print("wall", round(time.time() - w, 1), "s")


if __name__ == "__main__":
    main()
