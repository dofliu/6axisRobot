"""QA 抽查：重跑 T206a 報告的規劃基準與不避障 FSM（2 策略 × 200 回合），與 data/2026-11-30_T206a.json 逐回合比對。

PYTHONPATH=.:scripts python3 scripts/qa_t206a_repro.py   # 約 4 分鐘，4 核

比對項目：情境（障礙物幾何、物件/目標位置）逐位元級、成敗/碰撞逐回合、首次成功時間、最小間隙、規劃路徑長。
T206a 報告 §7.5 已說明同種子在不同 env 歷史下規劃路徑長可有 1e-5 rad 級浮點差，故連續量以容差比對。
"""

import json
import time
from multiprocessing import Pool

import numpy as np
import t206a_report as R

REF = "docs/test-reports/data/2026-11-30_T206a.json"
OUT = "docs/qa/data/2026-11-30_T206a_repro.json"
POLS = ("planned", "naive")
TOL_T = 0.051      # 首次成功時間容差 [s]（一個控制週期 50 ms）
TOL_CLEAR = 1e-3   # 最小間隙容差 [m]
TOL_PATH = 1e-3    # 規劃路徑長容差 [rad]


def main():
    D = json.load(open(REF))
    chunks = [R.SEEDS[i::4] for i in range(4)]
    res = {}
    t0 = time.time()
    with Pool(4) as pool:
        for name in POLS:
            parts = pool.map(R._work, [(name, c) for c in chunks])
            new = sorted([r for p in parts for r in p], key=lambda r: r["seed"])
            ref = D["results"][name]
            assert [a["seed"] for a in new] == [b["seed"] for b in ref]
            scen = max(float(np.max(np.abs(np.array(a["obj_xy"] + a["goal_xy"]) - np.array(b["obj_xy"] + b["goal_xy"]))))
                       for a, b in zip(new, ref))
            geo = max((float(np.max(np.abs(np.array(oa[:7]) - np.array(ob[:7]))))
                       for a, b in zip(new, ref) for oa, ob in zip(a["obstacles"], b["obstacles"], strict=True)),
                      default=0.0)
            n_obs_mism = [a["seed"] for a, b in zip(new, ref) if len(a["obstacles"]) != len(b["obstacles"])]
            succ_mism = [a["seed"] for a, b in zip(new, ref) if bool(a["success"]) != bool(b["success"])]
            coll_mism = [a["seed"] for a, b in zip(new, ref) if bool(a["collision"]) != bool(b["collision"])]
            dt = [abs(a["t_success"] - b["t_success"]) for a, b in zip(new, ref)
                  if a["t_success"] is not None and b["t_success"] is not None]
            dc = [abs(a["clear_min"] - b["clear_min"]) for a, b in zip(new, ref)]
            out = {"n": len(new), "scenario_xy_maxdiff": scen, "obstacle_geom_maxdiff": geo, "n_obstacles_mismatch": n_obs_mism,
                   "success_mismatch": succ_mism, "collision_mismatch": coll_mism,
                   "t_success_maxdiff": max(dt) if dt else None, "t_success_over_tol": int(sum(x > TOL_T for x in dt)),
                   "clear_min_maxdiff": max(dc), "clear_min_over_tol": int(sum(x > TOL_CLEAR for x in dc))}
            sn, sr = R.summarize(new), D["summary"][name]
            for k in ("success_rate", "collision_rate", "t_success_mean", "e_xy_succ_mean_mm", "clear_min_p05_mm",
                      "energy_succ_mean", "tau_ratio_max"):
                out[k] = {"new": sn[k], "ref": sr[k]}
            if "plan" in new[0]:
                dp = [abs(a["plan"]["path_len"] - b["plan"]["path_len"]) for a, b in zip(new, ref)]
                out["path_len_maxdiff"] = max(dp)
                out["path_len_over_tol"] = int(sum(x > TOL_PATH for x in dp))
                out["rrt_frac"] = {"new": sn["rrt_frac"], "ref": sr["rrt_frac"]}
                out["t_plan_mean"] = {"new": sn["t_plan_mean"], "ref": sr["t_plan_mean"]}
            res[name] = out
            print(name, json.dumps(out), flush=True)
    res["runtime_s"] = time.time() - t0
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
