"""QA 抽查：重跑 T206b 第三輪報告的 SACBC 3 種子（3 × 200 回合，確定性策略），與 data/2026-12-01_T206b_r3.json 逐回合比對。

T206B_ALGO=sacbc T206B_TAG=2026-12-01_T206b_r3 PYTHONPATH=.:scripts python3 scripts/qa_t206b_r3_repro.py   # 4 核約 1.5 分鐘

比對項目：情境（障礙物數/種類、物件/目標位置）、成敗/碰撞/撞障礙物/掉落逐回合、各階段時間（抓取/提起/放置/成功）、
最小間隙、能耗、步數；並重算報告 §5.2 的彙總（3 種子平均 ± 標準差、合併 Wilson 區間、失敗型態）。
策略推論為 torch 單執行緒、確定性 → 預期逐位元一致；連續量仍以容差比對（推論時間除外）。
"""

import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("T206B_ALGO", "sacbc")
os.environ.setdefault("T206B_TAG", "2026-12-01_T206b_r3")

import numpy as np  # noqa: E402
import t206b_report as R  # noqa: E402

from sixaxis.stats import seed_summary, wilson  # noqa: E402

REF = "docs/test-reports/data/2026-12-01_T206b_r3.json"
OUT = "docs/qa/data/2026-12-01_T206b_r3_repro.json"
TOL = 1e-6
BOOL = ("success", "collision", "obstacle_hit", "drop")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare(new, ref):
    assert [a["seed"] for a in new] == [b["seed"] for b in ref]
    keys = [k for k in ref[0] if k not in ("wall_s", "t_infer", "seed")]
    mism = {k: [] for k in keys}
    maxdiff = {}
    for a, b in zip(new, ref, strict=True):
        for k in keys:
            va, vb = a.get(k), b.get(k)
            if _num(va) and _num(vb):
                d = abs(float(va) - float(vb))
                maxdiff[k] = max(maxdiff.get(k, 0.0), d)
                if d > TOL:
                    mism[k].append(a["seed"])
            elif isinstance(va, list) and isinstance(vb, list) and va and all(_num(x) for x in np.ravel(va).tolist()):
                d = float(np.max(np.abs(np.array(va, float) - np.array(vb, float)))) if len(va) == len(vb) else np.inf
                maxdiff[k] = max(maxdiff.get(k, 0.0), d)
                if d > TOL:
                    mism[k].append(a["seed"])
            elif va != vb:
                mism[k].append(a["seed"])
    return {"n": len(new), "keys_compared": keys,
            "mismatch": {k: v for k, v in mism.items() if v}, "maxdiff": maxdiff}


def main():
    D = json.load(open(REF))
    chunks = [R.SEEDS[i::4] for i in range(4)]
    res, S = {}, {}
    t0 = time.time()
    with Pool(4) as pool:
        for name in R.RL:
            t1 = time.time()
            parts = pool.map(R._work, [(name, c) for c in chunks])
            new = sorted([r for p in parts for r in p], key=lambda r: r["seed"])
            out = compare(new, D["results"][name])
            S[name] = R.summarize(new)
            for k in ("success_rate", "collision_rate", "obstacle_hit_rate", "drop_rate", "clear_min_p05_mm"):
                out[k] = {"new": S[name][k], "ref": D["summary"][name][k]}
            out["runtime_s"] = time.time() - t1
            res[name] = out
            res.setdefault("_results", {})[name] = new
            print(name, json.dumps({k: v for k, v in out.items() if k != "keys_compared"}), flush=True)
    pooled = [r for n in R.RL for r in res["_results"][n]]
    k_succ = int(sum(r["success"] for r in pooled))
    agg = {k: seed_summary([S[n][k] for n in R.RL]) for k in ("success_rate", "collision_rate", "clear_min_p05_mm")}
    fail = {"collision_obstacle": int(sum(r["obstacle_hit"] for r in pooled)),
            "collision_other": int(sum(r["collision"] and not r["obstacle_hit"] for r in pooled)),
            "drop": int(sum(r["drop"] for r in pooled)),
            "timeout": int(sum(not r["success"] and not r["collision"] and not r["drop"] for r in pooled))}
    res["aggregate"] = {"new": {**{k: [v["mean"], v["std"]] for k, v in agg.items()},
                                "pooled_success": [k_succ, len(pooled), list(wilson(k_succ, len(pooled)))],
                                "fail": fail},
                        "ref": {**{k: [D["agg_rl"][k]["mean"], D["agg_rl"][k]["std"]] for k in agg},
                                "fail": {k: D["fail_rl"][k] for k in fail}}}
    print("aggregate", json.dumps(res["aggregate"]), flush=True)
    res.pop("_results")
    res["runtime_s"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
