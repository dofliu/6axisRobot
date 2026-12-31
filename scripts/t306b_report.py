"""T306b 班次整合評估：T305b 隨機故障班次（30 分鐘、T_a = 15 s、T_m = 30 s、λ_f = 20 次/h）中的人員作業
（換箱/換棧板/介入）改為人員實際走入工作站，比較安全策略。

條件（每個種子同一來料與故障到達序列）：
* legacy：T305b 原行為（換箱/換棧板為計時器、介入＝全線保護停止 D；`ShiftFaultCell`）
* none：人員走入、安全層只觀測（手臂不減速）——人員介入改為「手臂繼續可做的工作」的生產力上限，並量測不監控時的接觸
* stop / zone / ssm：T306a 三種安全策略（`CobotShiftCell`）

`--calib`：先以 none 策略、無故障、種子 0（不在評估集）跑 600 s，量班次中機器人速度上界最大值 → v_max（0.05 進位），
寫 data/t306b_runs/calib.json，之後各條件的 SSMConfig.v_max 用此值（固定保護區 R_stop/R_warn 與前瞻窗）。
每回合快取 data/t306b_runs/<cond>_s<seed>.json（可續跑），彙總 data/<TAG>.json。

用法：PYTHONPATH=. python3 scripts/t306b_report.py --calib
      PYTHONPATH=. python3 scripts/t306b_report.py [--procs 4] [--seeds 1 2 3] [--conds legacy none stop zone ssm]
      PYTHONPATH=. python3 scripts/t306b_report.py --summary
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TAG = "2026-12-11_T306b"
DATA = Path("data")
CACHE = DATA / "t306b_runs"
T_A, T_SHIFT, RATE = 15.0, 1800.0, 20.0
CONDS = ("legacy", "none", "stop", "zone", "ssm")
LOG_KEEP = ("ssm",)  # 保留安全層時間序列的條件（圖用；只在有人員時記錄）


def ssm_cfg():
    from sixaxis.ssm import SSMConfig

    cal = json.loads((CACHE / "calib.json").read_text())
    return SSMConfig(v_max=cal["v_max"])


def calib(T: float = 600.0) -> dict:
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssmshift import CobotShiftCell, CrewConfig

    w = time.time()
    c = CobotShiftCell(scfg=ShiftConfig(seed=0, T_a=T_A, T_shift=T, contact_fix=False), fcfg=FaultConfig(rate_h=0.0),
                       crew=CrewConfig(policy="none"))
    try:
        m = c.run()
        L = c.layer
        v_obs = float(L.v_obs)
    finally:
        c.close()
    out = {"seed": 0, "T": T, "v_obs": v_obs, "v_max": math.ceil(v_obs * 20.0 - 1e-9) / 20.0,
           "finished": m["finished"], "sorted": m["sorted"], "n_entries": m["n_entries"],
           "min_S_moving": m["ssm"]["min_S_moving"], "n_contact_moving": m["ssm"]["n_contact_moving"],
           "wall": time.time() - w, "numpy": np.__version__}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "calib.json").write_text(json.dumps(out, indent=1))
    return out


def rerun_events(cond: str, seed: int) -> dict:
    """重跑一個評估回合（決定性：KPI 應與快取逐位元相同），另存停止事件明細（含減速中觸發的 v̄_W(τ₀) 上界）。"""
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssmshift import CrewConfig, run_cobot_shift

    w = time.time()
    m = run_cobot_shift(ShiftConfig(seed=seed, T_a=T_A, T_shift=T_SHIFT, contact_fix=False), FaultConfig(rate_h=RATE),
                        CrewConfig(policy=cond, ssm=ssm_cfg()))
    ref = json.loads((CACHE / f"{cond}_s{seed}.json").read_text())
    same = {k: m[k] == ref[k] for k in ("finished", "sorted", "fin_times")} | {
        "t_lost": m["ssm"]["t_lost"] == ref["ssm"]["t_lost"]}
    out = {"cond": cond, "seed": seed, "same_as_eval": same, "events": m["ssm"]["events"], "wall": time.time() - w}
    (CACHE / f"events_{cond}_s{seed}.json").write_text(json.dumps(out, default=float))
    return out


def job(args):
    cond, seed = args
    out = CACHE / f"{cond}_s{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig, run_fault_shift
    from sixaxis.ssmshift import CrewConfig, run_cobot_shift

    w = time.time()
    sc = ShiftConfig(seed=seed, T_a=T_A, T_shift=T_SHIFT, contact_fix=False)
    if cond == "legacy":
        m = run_fault_shift(sc, FaultConfig(rate_h=RATE))
    else:
        m = run_cobot_shift(sc, FaultConfig(rate_h=RATE), CrewConfig(policy=cond, ssm=ssm_cfg()),
                            keep_log=cond in LOG_KEEP)
    m.update(cond=cond, wall=time.time() - w, numpy=np.__version__)
    m.pop("series", None) if cond != "legacy" else None
    out.write_text(json.dumps(m, default=float))
    return m


# ---------------------------------------------------------------------- 分析
def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a),
            "min": float(a.min()), "max": float(a.max())}


def per_run(r: dict) -> dict:
    out = {k: r.get(k) for k in ("seed", "cond", "finished", "sorted", "output", "availability", "downtime",
                                 "scrapped", "wall", "n_interventions")}
    out["operator"] = [o["why"] for o in r["operator"]]
    out["final_bad"] = len(r["final_audit"]["abnormal"])
    out["audit_bad"] = len(r["audit_bad"])
    out["fin_times"] = r["fin_times"]
    if r["cond"] == "legacy":
        out["n_entries"] = {**r["n_exchange"], "intervene": r["n_interventions"]}
        return out
    s = r["ssm"]
    out.update(n_entries=r["n_entries"], presence=r["presence"], t_await=r["t_await"], t_lost=s["t_lost"],
               t_alpha0=s["t_alpha0"], t_reduced=s["t_reduced"], t_motion=s["t_motion"],
               min_S_moving=s["min_S_moving"], min_S=s["min_S"], n_contact_moving=s["n_contact_moving"],
               v_obs=s["v_obs"], v_seen=s["v_seen"], n_events=s["n_events"], stop_ratio_max=s["stop_ratio_max"],
               disp_ratio_max=s["disp_ratio_max"], n_grow=s["n_grow"], fields=s["fields"])
    jobs = r["jobs"]
    out["jobs"] = jobs
    by = {}
    for j in jobs:
        k = j["kind"]
        b = by.setdefault(k, {"n": 0, "t_lost": 0.0, "t_alpha0": 0.0, "presence": 0.0, "min_S_moving": []})
        b["n"] += 1
        b["t_lost"] += j["t_lost"]
        b["t_alpha0"] += j["t_alpha0"]
        b["presence"] += j["t_gone"] - j["t_appear"]
        if math.isfinite(j["min_S_moving"]):
            b["min_S_moving"].append(j["min_S_moving"])
    out["by_kind"] = by
    out["iv"] = [{k: v for k, v in x.items() if k in ("t_call", "t_done", "t_fix", "t1", "D", "causes", "access",
                                                     "machine", "t_rem", "unblocked", "gripper_reset")}
                 | {"removed": [(y["cls"], y["why"]) for y in x["removed"]]} for x in r["iv_log"]]
    return out


def summarize(runs: list[dict]) -> dict:
    by = {(r["cond"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    conds = [c for c in CONDS if any((c, s) in by for s in seeds)]
    summ = {}
    for c in conds:
        rs = [per_run(by[(c, s)]) for s in seeds if (c, s) in by]
        agg = {k: mean_sd([x.get(k) for x in rs]) for k in ("finished", "sorted", "output", "availability",
                                                            "downtime", "t_lost", "t_alpha0", "presence",
                                                            "t_await", "min_S_moving", "n_contact_moving")}
        js = [j for x in rs for j in x.get("jobs", [])]
        ms = [j["min_S_moving"] for j in js if math.isfinite(j["min_S_moving"])]
        agg["jobs_min_S_moving"] = {"n": len(ms), "n_jobs": len(js),
                                    "q": [float(np.quantile(ms, q)) for q in (0, 0.05, 0.25, 0.5, 0.75, 1)] if ms
                                    else None, "n_le0": sum(1 for v in ms if v <= 0.0)}
        summ[c] = {"per_seed": rs, "agg": agg}
    # 配對差（同種子）：各條件 − legacy、各策略 − none
    pairs = {}
    for ref in ("legacy", "none"):
        if ref not in summ:
            continue
        for c in conds:
            if c == ref or (ref == "none" and c == "legacy"):
                continue
            d = {k: [by[(c, s)][k] - by[(ref, s)][k] for s in seeds if (c, s) in by and (ref, s) in by]
                 for k in ("finished", "sorted", "output")}
            pairs[f"{c}-{ref}"] = {k: mean_sd(v) | {"vals": v} if v else None for k, v in d.items()}
    return {"conds": conds, "seeds": seeds, "summary": summ, "pairs": pairs}


def events_check() -> dict:
    """`--events` 重跑回合的停止事件明細：停止時間 vs v/a_s + T_cyc、角點位移 vs v²/2a_s（v＝觸發時 α v̄_W），
    超出者列出（含觸發時是否在 Executor 運動中：v̄_W = 0 表示非指令運動）。"""
    from sixaxis.ssm import SSMConfig

    Tc = SSMConfig().T_cyc
    out = {}
    for f in sorted(CACHE.glob("events_*_s*.json")):
        d = json.loads(f.read_text())
        ev = [e for e in d["events"] if not e.get("resumed")]
        over_T = [e for e in ev if e["T_stop"] > e["pred_T"] + Tc]
        over_S = [e for e in ev if e["disp"] > e["pred_S"]]
        out[f.stem] = {"same_as_eval": d["same_as_eval"], "n_events": len(d["events"]), "n_stops": len(ev),
                       "n_pre_brake": sum(1 for e in ev if e.get("pre_brake")),
                       "max_T_ratio": max((e["T_stop"] / (e["pred_T"] + Tc) for e in ev), default=None),
                       "max_disp_ratio": max((e["disp"] / e["pred_S"] for e in ev if e["pred_S"] > 1e-4),
                                             default=None),
                       "over_T": [{k: e[k] for k in ("t_trig", "v0", "vW0", "T_stop", "pred_T", "disp", "S0")}
                                  for e in over_T],
                       "over_disp": [{k: e[k] for k in ("t_trig", "v0", "vW0", "disp", "pred_S", "T_stop")}
                                     for e in over_S]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--conds", nargs="+", default=list(CONDS))
    ap.add_argument("--events", nargs=2, metavar=("COND", "SEED"), help="重跑一回合並存停止事件明細")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.calib:
        print(calib())
        return
    if a.events:
        r = rerun_events(a.events[0], int(a.events[1]))
        print(r["same_as_eval"], len(r["events"]))
        return
    jobs = [(c, s) for c in a.conds for s in a.seeds]
    w = time.time()
    if a.summary:
        runs = [json.loads((CACHE / f"{c}_s{s}.json").read_text()) for c, s in jobs
                if (CACHE / f"{c}_s{s}.json").exists()]
    else:
        with Pool(a.procs) as p:
            runs = []
            for r in p.imap_unordered(job, jobs):
                runs.append(r)
                print(r["cond"], r["seed"], "fin", r["finished"], "sort", r["sorted"], "wall", round(r["wall"]),
                      flush=True)
    res = summarize(runs)
    res["events_check"] = events_check()
    res.update(tag=TAG, T_shift=T_SHIFT, T_a=T_A, rate_h=RATE, numpy=np.__version__,
               calib=json.loads((CACHE / "calib.json").read_text()), wall_total=time.time() - w)
    (DATA / f"{TAG}.json").write_text(json.dumps(res, indent=1, default=float))
    for c in res["conds"]:
        ag = res["summary"][c]["agg"]
        print(c, {k: (round(v["mean"], 3) if v else None) for k, v in ag.items() if isinstance(v, dict)
                  and "mean" in v})


if __name__ == "__main__":
    main()
