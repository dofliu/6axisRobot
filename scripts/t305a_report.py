"""T305a 班次工作站標稱評估（30 分鐘班次 × 2 負載條件 × 種子）。

條件（到達間隔 T_a，類別比例 紅 0.4／藍 0.3／綠 0.3，T_m = 30 s）：
* balanced：T_a = 24 s（紅色到達率 1/60 s < 機台上限）
* saturated：T_a = 15 s（紅色到達率 1/37.5 s > 機台上限 → 機台為瓶頸、輸送帶回堵、上游阻塞）
每回合結果快取於 data/t305a_runs/<cond>_s<seed>.json（可續跑），彙總寫 data/2026-12-08_T305a.json。

用法：PYTHONPATH=. python3 scripts/t305a_report.py [--procs 3] [--seeds 1 2 3]
保留種子（開發中的修正都只看過種子 1–3）：--seeds 4 5 6 --out 2026-12-08_T305a_heldout.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TAG = "2026-12-08_T305a"
DATA = Path("data")
CACHE = DATA / "t305a_runs"
CONDS = {"balanced": {"T_a": 24.0}, "saturated": {"T_a": 15.0}}
T_SHIFT = 1800.0
STEADY = 300.0  # 穩態產出率的量測窗起點 [s]（排除開班暫態）


def job(args):
    cond, seed = args
    out = CACHE / f"{cond}_s{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    from sixaxis.shift import ShiftConfig, run_shift

    w = time.time()
    m = run_shift(ShiftConfig(seed=seed, T_shift=T_SHIFT, **CONDS[cond], release_fix=False, jam_detect=False,
                                 ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False))
    m.update(cond=cond, wall=time.time() - w, numpy=np.__version__)
    out.write_text(json.dumps(m, default=float))
    return m


def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a),
            "min": float(a.min()), "max": float(a.max())}


def summarize(runs: list[dict]) -> dict:
    from sixaxis.shift import arrival_schedule, throughput_model
    from sixaxis.tending import door_time

    out = {}
    for cond in CONDS:
        rs = sorted([r for r in runs if r["cond"] == cond], key=lambda r: r["seed"])
        if not rs:
            continue
        # 技能平均時間（全部回合合併；模型輸入）
        t_arm = {}
        for k in ("load", "unload", "sort", "refill"):
            v = [r["skill_mean_ok"][k] * r["skill_n"].get(k, 0) for r in rs if r["skill_mean_ok"][k]]
            n = [r["skill_n"].get(k, 0) for r in rs if r["skill_mean_ok"][k]]
            t_arm[k] = float(sum(v) / max(sum(n), 1))
        # 機台週期元件模型（T112 Groover，S1 依序交換）：T_c = T_m + T_close + t_unload + t_load(料盤)
        T_c = rs[0]["T_m"] + door_time() + t_arm["unload"] + t_arm["load"]
        mix = [tuple(x) for x in rs[0]["mix"]]
        W = T_SHIFT - STEADY
        mod = throughput_model(rs[0]["T_a"], mix, T_c, t_arm, W)
        steady_fin, per_seed = [], []
        for r in rs:
            n = sum(1 for t in r["fin_times"] if t > STEADY)
            steady_fin.append(n / W)
            # 實際到達序列（由種子重算，與班次所用相同）：穩態窗內紅色到達率
            sched = arrival_schedule(r["seed"], T_SHIFT, r["T_a"])
            lam_real = sum(1 for a in sched if a["cls"] == "red" and STEADY < a["t"] <= T_SHIFT) / W
            # 穩態窗入料率：E(τ) = 到期數 − 上游積壓（時間序列取 τ 前最後一筆）
            def entered(tau, sched=sched, se=r["series"]):
                last = [x for x in se if x["t"] <= tau + 1e-9][-1]
                return sum(1 for a in sched if a["t"] <= last["t"]) - last["backlog"]
            lam_in_meas = (entered(T_SHIFT) - entered(STEADY)) / W
            mr = throughput_model(r["T_a"], mix, T_c, t_arm, W, lam_r=lam_real)
            per_seed.append({"seed": r["seed"], "lam_r_real": lam_real, "X_r_model_real": mr["X_r"],
                             "fin_rate": n / W, "lam_in_meas": lam_in_meas, "lam_in_model_real": mr["lam_in"],
                             "bottleneck_real": mr["bottleneck"], "ratio_real": (n / W) / mr["X_r"]})
        keys = ("n_sched", "n_arrived", "backlog_end", "n_blocked", "finished", "sorted", "output", "wip_end",
                "fin_interval", "n_cycles", "machine_util", "cycle_interval", "arm_util", "t_interlock",
                "pallet_err_xy_max", "pallet_tilt_max", "torque_util", "pretouch_stops", "wall")
        agg = {k: mean_sd([r[k] for r in rs]) for k in keys}
        agg["flow_mean"] = {c: mean_sd([r["flow_mean"][c] for r in rs]) for c in ("red", "blue", "green")}
        agg["little_L"] = mean_sd([r["little"]["L"] for r in rs])
        agg["little_lamW"] = mean_sd([r["little"]["lamW"] for r in rs])
        agg["block_delay_mean"] = mean_sd([float(np.mean(r["block_delay"])) if r["block_delay"] else 0.0
                                           for r in rs])
        agg["steady_rate_fin"] = mean_sd(steady_fin)
        agg["n_alarm"] = sum(len(r["alarms"]) for r in rs)
        agg["n_operator"] = sum(len(r["operator"]) for r in rs)
        agg["n_errors"] = sum(len(r["errors"]) for r in rs)
        agg["skill_fail"] = {k: sum(r["skill_fail"][k] for r in rs) for k in ("load", "unload", "sort", "refill")}
        agg["ratio_real"] = mean_sd([x["ratio_real"] for x in per_seed])
        agg["lam_in_meas"] = mean_sd([x["lam_in_meas"] for x in per_seed])
        out[cond] = {"seeds": [r["seed"] for r in rs], "agg": agg, "t_arm": t_arm, "T_c_model": T_c,
                     "door_time": door_time(), "model": mod, "per_seed": per_seed,
                     "steady_rate_fin_meas": float(np.mean(steady_fin))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default=f"{TAG}.json", help="彙總檔名（保留種子另存，例如 2026-12-08_T305a_heldout.json）")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for s in a.seeds for c in CONDS]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    w = time.time()
    runs = []
    with Pool(a.procs) as pool:
        for m in pool.imap_unordered(job, jobs):
            runs.append(m)
            print(f"[{time.time() - w:7.1f}s] {m['cond']} s{m['seed']}: finished {m['finished']} sorted {m['sorted']} "
                  f"arrived {m['n_arrived']}/{m['n_sched']} wall {m['wall']:.0f}s alarms {len(m['alarms'])}",
                  flush=True)
    summ = summarize(runs)
    res = {"tag": TAG, "T_shift": T_SHIFT, "conds": CONDS, "steady_from": STEADY, "summary": summ,
           "runs": sorted(runs, key=lambda r: (r["cond"], r["seed"])), "numpy": np.__version__,
           "wall_total": time.time() - w}
    (DATA / a.out).write_text(json.dumps(res, default=float))
    print(json.dumps({c: {k: v for k, v in s.items() if k != "agg"} for c, s in summ.items()}, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
