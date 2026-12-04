"""QA 抽查重現：T208a（行為樹任務層）與 T208b（失敗偵測）的子集，逐回合比對報告 JSON。

* T208b：以報告 JSON 已校正的門檻 th / e_sat，經 `scripts/t208b_report._job`（同一 FailureMonitor／GroundTruth／Fault 路徑）
  重跑 2 策略 × 6 條件 × 種子 1000–1024（＝300 回合），比對 gt / alarm（5 類）、success、fault_fired、
  max_rc、e_xy、相機 e_xy。
* T208a：經 `scripts/t208a_report._job` 重跑 bt / greedy / tend_first × T_m 15 s × seed 1–2（＝6 回合），
  比對 success、n_correct、makespan、starve_total、決策序列。

PYTHONPATH=.:scripts python3 scripts/qa_t208_repro.py [procs]
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t208a_report as A  # noqa: E402
import t208b_report as B  # noqa: E402

from sixaxis import detect as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF_A = ROOT / "data" / "2026-12-04_T208a.json"
REF_B = ROOT / "docs" / "test-reports" / "data" / "2026-12-04_T208b.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-04_T208_repro.json"
SEEDS_B = list(range(1000, 1025))
JOBS_A = [(p, 15.0, s) for s in (1, 2) for p in ("bt", "greedy", "tend_first")]
CATS = ("grasp", "slip", "collision", "offset", "saturation")


def _job(j):
    if j[0] == "A":
        return "A", A._job(j[1])
    return "B", B._job(j[1])


def _js(x):
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-9)))


def main(procs: int = 4):
    refb = json.loads(REF_B.read_text(encoding="utf-8"))
    refa = json.loads(REF_A.read_text(encoding="utf-8"))["runs"]
    th, e_sat = refb["calib"]["th"], refb["calib"]["e_sat"]
    jobs = [("A", j) for j in JOBS_A]
    jobs += [("B", (n, f, SEEDS_B, th, e_sat)) for n in B.POLICIES for f in D.FAULTS]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    wall = time.time() - t0

    rb = {(r["policy"], r["fault"], r["seed"]): r for r in refb["results"]}
    ra = {(r["policy"], r["T_m"], r["seed"]): r for r in refa}
    out_b, out_a = [], []
    for kind, payload in res:
        if kind == "B":
            for r in payload:
                ref = rb[(r["policy"], r["fault"], r["seed"])]
                row = {"policy": r["policy"], "fault": r["fault"], "seed": r["seed"],
                       "same_discrete": all(r["gt"][c] == ref["gt"][c] and r["alarm"][c] == ref["alarm"][c]
                                            for c in CATS)
                       and r["success"] == ref["success"] and r["fault_fired"] == ref["fault_fired"],
                       "rel_max_rc": _rel(r["max_rc"], ref["max_rc"]),
                       "rel_e_xy": _rel(r["e_xy"], ref["e_xy"]) if r["e_xy"] is not None else 0.0,
                       "rel_cam": (_rel(r["cam"]["e_xy"], ref["cam"]["e_xy"])
                                   if r.get("cam") and ref.get("cam") else 0.0)}
                if not row["same_discrete"]:
                    row["diff"] = {"gt": [r["gt"], ref["gt"]], "alarm": [r["alarm"], ref["alarm"]],
                                   "success": [r["success"], ref["success"]]}
                out_b.append(row)
        else:
            r = payload
            ref = ra[(r["policy"], r["T_m"], r["seed"])]
            out_a.append({"policy": r["policy"], "T_m": r["T_m"], "seed": r["seed"],
                          "success": [r["success"], ref["success"]],
                          "n_correct": [r["n_correct"], ref["n_correct"]],
                          "makespan": [r["makespan"], ref["makespan"]],
                          "starve_total": [r["starve_total"], ref["starve_total"]],
                          "same_decisions": _js(r["decisions"]) == ref["decisions"],
                          "wall": r["wall"]})
    summ = {"wall_s": wall,
            "B_n": len(out_b), "B_discrete_equal": sum(o["same_discrete"] for o in out_b),
            "B_max_rel_max_rc": max(o["rel_max_rc"] for o in out_b),
            "B_max_rel_e_xy": max(o["rel_e_xy"] for o in out_b),
            "B_max_rel_cam": max(o["rel_cam"] for o in out_b),
            "A_n": len(out_a), "A_same_decisions": sum(o["same_decisions"] for o in out_a),
            "A_max_abs_makespan": max(abs(o["makespan"][0] - o["makespan"][1]) for o in out_a)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summ, "T208a": out_a, "T208b": out_b}, ensure_ascii=False, indent=1,
                              default=float), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
