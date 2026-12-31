"""T208a 任務層行為樹評估：5 種決策策略 × T_m ∈ {15, 30} s × 評估情境 seed 1–10（seed 0 為時間模型校正用）。

用法：PYTHONPATH=. python3 scripts/t208a_report.py [--procs 4] [--seeds 10] [--out data/2026-12-04_T208a.json]
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

POLICIES = ("bt", "bt_strict", "greedy", "tend_first", "sort_first")
T_MS = (15.0, 30.0)


def _job(args):
    pol, T_m, seed = args
    from sixaxis.taskcell import CellConfig, run_cell

    w = time.time()
    try:
        m = run_cell(CellConfig(policy=pol, seed=seed, T_m=T_m, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False))  # F002 之前的行為（重現報告）
    except Exception as e:  # 記錄而不中斷整體掃描
        return {"policy": pol, "T_m": T_m, "seed": seed, "exception": repr(e)}
    m["wall"] = time.time() - w
    m.pop("events", None)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="data/2026-12-04_T208a.json")
    a = ap.parse_args()
    jobs = [(p, T, s) for T in T_MS for s in range(1, a.seeds + 1) for p in POLICIES]
    jobs.sort(key=lambda j: -j[1])  # 長的先跑
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(_job, jobs)):
            res.append(r)
            print(k + 1, len(jobs), r["policy"], r["T_m"], r["seed"], r.get("success"),
                  round(r.get("makespan", np.nan), 1), round(time.time() - t0), flush=True)
    res.sort(key=lambda r: (r["T_m"], r["seed"], POLICIES.index(r["policy"])))
    with open(a.out, "w") as f:
        json.dump({"runs": res, "wall_total": time.time() - t0, "procs": a.procs}, f, separators=(",", ":"),
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("total", time.time() - t0)


if __name__ == "__main__":
    main()
