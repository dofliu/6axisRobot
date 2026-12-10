"""T306a 評估：速度與分離監控（SSM）安全層的受控試驗。

區段（皆寫入 data/<TAG>.json；逐回合快取 data/t306a_runs/，不入庫）：
1. calib：標稱循環（無人員、policy none）→ 標稱速度上界最大值 v_seen（固定保護區設計用 v_max）、
   n 次搬運的標稱時間、速度上界 vs 包絡角點實際最大速度。
2. stop：停止性能試驗（ISO 10218-1 附錄 B 型）：a_s ∈ {1, 2, 3, 4} m/s² × 一個搬運循環內 40 個均勻觸發時刻 →
   停止時間/角點位移 vs 模型 v/a_s、v²/(2a_s)，停止中最大力矩使用率與追蹤誤差。
3. intrude：最壞情況闖入：4 策略 × 8 方位 × v_h ∈ {0.8, 1.2, 1.6, 2.0} m/s × 2 相位 →
   運動中最小分離距離、運動中接觸次數、停止時的分離距離。
4. visits：作業情境（工作台遠端作業 A_visit、側台旁作業 B_visit、路過 pass）× 4 策略 × v_h = 1.2 m/s × 4 相位
   → 完成 n 次搬運的時間（產能損失）、停止/降速時間、最小分離距離。

用法：PYTHONPATH=. python3 scripts/t306a_report.py [--only calib,stop,intrude,visits] [--procs 4]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sixaxis import ssm

TAG = "2026-12-11_T306a"
DATA = Path("data")
CACHE = DATA / "t306a_runs"
N_VISIT = 8  # visits：搬運次數
N_INTR = 3  # intrude：搬運次數（闖入在第一次搬運期間發生）
A_S_LIST = (1.0, 2.0, 3.0, 4.0)
N_TRIG = 40
V_LIST = (0.8, 1.2, 1.6, 2.0)
THETAS = tuple(range(0, 360, 45))
PHASES_IN = (0.0, 1.3)
PHASES_VIS = (0.0, 1.5, 3.0, 4.5)
SCEN = ("A_visit", "B_visit", "near", "pass")


def _key(d: dict) -> str:
    return "_".join(f"{k}{v}" for k, v in d.items()).replace(".", "p").replace(" ", "")


def _cached(job: dict, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (_key(job) + ".json")
    if f.exists():
        return json.loads(f.read_text())
    t = time.time()
    out = fn()
    out["cpu_s"] = time.time() - t
    f.write_text(json.dumps(out, default=float))
    return out


def cfg_from(job) -> ssm.SSMConfig:
    c = ssm.SSMConfig()
    if "v_max" in job:
        c = replace(c, v_max=job["v_max"])
    if "a_s" in job:
        c = replace(c, a_s=job["a_s"])
    return c


def _job(job: dict):
    kind = job["kind"]
    if kind == "calib":
        def fn():
            b = ssm.SSMBench("none", ())
            lay = b.layer
            pairs = []
            orig = lay._truth

            def truth(t, ctrl):
                orig(t, ctrl)
                if ctrl and b.ex.override is not None and lay.prof is not None:
                    q, qd = b.s.sim.get_state()
                    pairs.append((ssm.speed_bound(b.s.r, q, qd, lay.rho),
                                  ssm.corner_speed(b.s.r, q, qd, lay.geom)))

            lay._truth = truth
            try:
                out = b.run(N_VISIT)
                P = np.array(pairs)
                mv = P[:, 1] > 0.05
                out.update(bound_vs_corner={"n": len(P), "n_moving": int(mv.sum()),
                                            "min_ratio": float(np.min(P[mv, 0] / P[mv, 1])),
                                            "n_bound_below": int(np.sum(P[:, 0] < P[:, 1] - 1e-9)),
                                            "max_bound": float(P[:, 0].max()), "max_corner": float(P[:, 1].max()),
                                            "mean_ratio": float(np.mean(P[P[:, 1] > 0.05, 0] / P[P[:, 1] > 0.05, 1]))},
                           )
                return out
            finally:
                b.close()
        return _cached(job, fn)
    if kind == "stop":
        cfg = cfg_from(job)
        return _cached(job, lambda: ssm.stop_test(job["t_trig"], cfg))
    if kind in ("intrude", "visit"):
        cfg = cfg_from(job)
        n = N_INTR if kind == "intrude" else N_VISIT
        return _cached(job, lambda: ssm.run_bench(job["policy"], job["scen"], job["v_h"], job["t0"], n=n, cfg=cfg,
                                                  keep_log=job.get("log", False)))
    raise ValueError(kind)


def calib(pool):
    out = _job({"kind": "calib"})
    v_max = math.ceil(out["v_seen"] * 20) / 20  # 取 0.05 m/s 進位
    t_start = out["t_done"][0]
    return {"v_seen": out["v_seen"], "v_max": v_max, "t_done": out["t_done"], "t_first": t_start,
            "T_cycle": (out["t_done"][-1] - out["t_done"][0]) / (len(out["t_done"]) - 1),
            "bound_vs_corner": out["bound_vs_corner"], "rho": out["rho"], "errors": out["errors"]}


def stop_section(pool, cal):
    # 觸發時刻：第一次搬運（start 之後）一個搬運週期內均勻 40 點
    t0 = cal["t_done"][0] - cal["T_cycle"] if len(cal["t_done"]) > 1 else 0.5
    t0 = max(t0, 0.5)
    trig = [round(t0 + (k + 0.5) * cal["T_cycle"] / N_TRIG, 4) for k in range(N_TRIG)]
    jobs = [{"kind": "stop", "a_s": a, "v_max": cal["v_max"], "t_trig": t} for a in A_S_LIST for t in trig]
    res = pool.map(_job, jobs)
    rows = []
    for j, r in zip(jobs, res, strict=True):
        ev = r["event"]
        row = {"a_s": j["a_s"], "t_trig": j["t_trig"], "ok": r["ok"], "tau_ratio": r["tau_ratio"], "err_rad": r["err_rad"]}
        if ev is not None:
            row.update(v0=ev["v0"], vW0=ev["vW0"], T_stop=ev["T_stop"], disp=ev["disp"], pred_T=ev["pred_T"],
                       pred_S=ev["pred_S"])
        rows.append(row)
    summ = {}
    for a in A_S_LIST:
        R = [r for r in rows if r["a_s"] == a and "T_stop" in r and r["v0"] > 0.05]
        if not R:
            continue
        cyc = ssm.SSMConfig().T_cyc
        summ[str(a)] = {
            "n": len(R), "ok": sum(r["ok"] for r in rows if r["a_s"] == a),
            "v0_max": max(r["v0"] for r in R),
            "T_stop_max": max(r["T_stop"] for r in R),
            "T_excess_max": max(r["T_stop"] - r["pred_T"] for r in R),
            "T_ratio_max": max(r["T_stop"] / max(r["pred_T"], 1e-9) for r in R),
            "disp_max": max(r["disp"] for r in R),
            "disp_excess_max": max(r["disp"] - r["pred_S"] for r in R),
            "disp_ratio_max": max(r["disp"] / max(r["pred_S"], 1e-9) for r in R if r["pred_S"] > 1e-3),
            "n_T_within": sum(r["T_stop"] <= r["pred_T"] + cyc + 1e-9 for r in R),
            "n_disp_within": sum(r["disp"] <= r["pred_S"] + 0.002 for r in R),
            "tau_max": max(r["tau_ratio"] for r in rows if r["a_s"] == a),
            "err_max_rad": max(r["err_rad"] for r in rows if r["a_s"] == a),
        }
    return {"trig": trig, "rows": rows, "summary": summ}


def intrude_section(pool, cal):
    jobs = [{"kind": "intrude", "policy": p, "scen": f"in{th}", "v_h": v, "t0": t0, "v_max": cal["v_max"]}
            for p in ssm.POLICIES for th in THETAS for v in V_LIST for t0 in PHASES_IN]
    res = pool.map(_job, jobs)
    rows = []
    for j, r in zip(jobs, res, strict=True):
        still = [e["S_still"] for e in r["events"] if not e.get("resumed")]
        rows.append({"policy": j["policy"], "theta": int(j["scen"][2:]), "v_h": j["v_h"], "t0": j["t0"], "ok": r["ok"],
                     "min_S_moving": r["min_S_moving"], "min_S": r["min_S"], "n_contact": r["n_contact_moving"],
                     "n_stops": r["n_stops"], "S_still_min": min(still) if still else None,
                     "t_end": r["t_end"], "errors": r["errors"]})
    C = ssm.SSMConfig().C
    summ = {}
    for p in ssm.POLICIES:
        for v in V_LIST:
            R = [r for r in rows if r["policy"] == p and r["v_h"] == v]
            m = [r["min_S_moving"] for r in R]
            summ[f"{p}_{v}"] = {"n": len(R), "n_contact": sum(r["n_contact"] > 0 for r in R),
                                "n_below_C": sum(x < C for x in m), "min": float(min(m)),
                                "median": float(np.median(m)), "n_ok": sum(r["ok"] for r in R)}
    return {"rows": rows, "summary": summ}


def visits_section(pool, cal):
    base = _job({"kind": "visit", "policy": "none", "scen": None, "v_h": 1.2, "t0": 0.0, "v_max": cal["v_max"]})
    jobs = [{"kind": "visit", "policy": p, "scen": sc, "v_h": 1.2, "t0": t0, "v_max": cal["v_max"]}
            for sc in SCEN for p in ssm.POLICIES for t0 in PHASES_VIS]
    res = pool.map(_job, jobs)
    T_nom = base["t_done"][-1]
    rows = []
    for j, r in zip(jobs, res, strict=True):
        rows.append({"policy": j["policy"], "scen": j["scen"], "t0": j["t0"], "ok": r["ok"],
                     "T_n": r["t_done"][-1] if r["t_done"] else None, "loss": (r["t_done"][-1] - T_nom) if r["ok"] else None,
                     "t_alpha0": r["t_alpha0"], "t_reduced": r["t_reduced"], "n_stops": r["n_stops"],
                     "min_S_moving": r["min_S_moving"], "min_S": r["min_S"], "n_contact": r["n_contact_moving"],
                     "errors": r["errors"]})
    summ = {}
    for sc in SCEN:
        for p in ssm.POLICIES:
            R = [r for r in rows if r["scen"] == sc and r["policy"] == p]
            L = [r["loss"] for r in R if r["loss"] is not None]
            summ[f"{sc}_{p}"] = {"n": len(R), "n_ok": sum(r["ok"] for r in R),
                                 "loss_mean": float(np.mean(L)) if L else None, "loss_sd": float(np.std(L, ddof=1)) if len(L) > 1 else None,
                                 "loss_min": float(min(L)) if L else None, "loss_max": float(max(L)) if L else None,
                                 "t_alpha0_mean": float(np.mean([r["t_alpha0"] for r in R])),
                                 "t_reduced_mean": float(np.mean([r["t_reduced"] for r in R])),
                                 "min_S_moving": float(min(r["min_S_moving"] for r in R)),
                                 "n_contact": sum(r["n_contact"] > 0 for r in R)}
    return {"T_nom": T_nom, "base_t_done": base["t_done"], "rows": rows, "summary": summ}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="calib,stop,intrude,visits")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    only = a.only.split(",")
    f = DATA / f"{TAG}.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    t = time.time()
    cfg = ssm.SSMConfig()
    with Pool(a.procs) as pool:
        cal = calib(pool)
        res["calib"] = cal
        res["config"] = {**asdict(replace(cfg, v_max=cal["v_max"])), "T_r": cfg.T_r, "S0": cfg.S0,
                         "fields": ssm.static_fields(replace(cfg, v_max=cal["v_max"]))}
        if "stop" in only:
            res["stop"] = stop_section(pool, cal)
        if "intrude" in only:
            res["intrude"] = intrude_section(pool, cal)
        if "visits" in only:
            res["visits"] = visits_section(pool, cal)
    res["numpy"] = np.__version__
    res["wall_s"] = time.time() - t
    DATA.mkdir(exist_ok=True)
    f.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k in ("calib", "config")}, indent=1, default=float))
    for sec in ("stop", "intrude", "visits"):
        if sec in res:
            print(sec, json.dumps(res[sec]["summary"], indent=1, default=float))


if __name__ == "__main__":
    main()
