"""T208d 主動判斷整合評估：T208a 行為樹工作站（`guard=False`）vs 整合偵測＋恢復（`guard=True`）
× 6 情境（標稱、暫態/永久 no_close、抬升掉落、暫態 no_open、取料前物件被移動）× seed 1–11（故障觸發序號分層，
seed 1–11 打到每個夾爪閉合/張開/抬升事件各一次）＝ 132 回合，T_m = 15 s、模擬上限 300 s。

用法：PYTHONPATH=. python3 scripts/t208d_report.py [--procs 4] [--seeds 11] [--out data/2026-12-06_T208d.json]
      --rerun-guard：只重跑整合（guard=True）回合並取代 JSON 中的對應項（開發中加入完工前盤點/無可行動作安全網後使用；
      這兩項只在樹判定完成或無動作時作用，T208a 基準回合不受影響）。
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

SCEN = ("nominal", "no_close_tr", "no_close_perm", "drop", "no_open_tr", "move")
# F001（2026-12-08）之後 `CellConfig.low_release`／`GuardConfig.recount` 預設 True；本報告數字以修正前行為（在搬運高度張爪）產生，
# 為維持可重現固定 False。修正後的比較見 scripts/f001_report.py 與 docs/test-reports/2026-12-08_F001.md
F001 = False
F002 = False  # F002（預觸防護下降）之前的行為：重現 T208d 報告
F003 = False  # F003（鬆爪接觸修正＋未張開原因判別）之前的行為
METHODS = (False, True)  # guard


def _job(args):
    sc, guard, seed = args
    from sixaxis.guard import run_guard_cell

    w = time.time()
    try:
        m = run_guard_cell(seed, sc, guard=guard, f001=F001, f002=F002, f003=F003, f005=False, f006=False, f013=False)
    except Exception as e:  # 記錄而不中斷整體掃描
        import traceback

        return {"scenario": sc, "guard": guard, "seed": seed, "exception": repr(e), "tb": traceback.format_exc()}
    m["wall"] = time.time() - w
    for k in ("events", "est_log", "tick_ms", "cam_ms"):
        m.pop(k, None)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=11)
    ap.add_argument("--out", default="data/2026-12-06_T208d.json")
    ap.add_argument("--rerun-guard", action="store_true")
    a = ap.parse_args()
    methods = (True,) if a.rerun_guard else METHODS
    jobs = [(sc, g, s) for s in range(1, a.seeds + 1) for sc in SCEN for g in methods]
    # 可能跑到模擬上限的（基準永久故障）先跑
    jobs.sort(key=lambda j: (j[0] != "no_close_perm" or j[1], j[2]))
    t0 = time.time()
    res = []
    with Pool(a.procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, jobs)):
            res.append(r)
            print(k + 1, len(jobs), r["scenario"], "guard" if r["guard"] else "bt", r["seed"],
                  r.get("outcome", r.get("exception")), round(r.get("makespan", np.nan), 1),
                  round(time.time() - t0), flush=True)
    wall = time.time() - t0
    meta = {"wall_total": wall, "procs": a.procs}
    if a.rerun_guard:
        old = json.load(open(a.out))
        keep = [r for r in old["runs"] if not r["guard"]]
        meta = {"wall_total": old["wall_total"], "procs": a.procs, "wall_rerun_guard": wall,
                "wall_first_pass": old["wall_total"]}
        res = keep + res
    res.sort(key=lambda r: (SCEN.index(r["scenario"]), r["guard"], r["seed"]))
    with open(a.out, "w") as f:
        json.dump({"runs": res, **meta}, f, separators=(",", ":"),
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("total", time.time() - t0)


if __name__ == "__main__":
    main()
