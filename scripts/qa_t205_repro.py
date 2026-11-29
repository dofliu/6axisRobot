"""QA 抽查：重跑 T205 最終報告部分評估（4 組 × 200 回合），與 data/2026-11-29_T205_final.json 逐回合比對。

PYTHONPATH=.:scripts python3 scripts/qa_t205_repro.py   # 約 1.5 分鐘，4 核
"""

import json
import time
from multiprocessing import Pool

import t205_report as R

REF = "docs/test-reports/data/2026-11-29_T205_final.json"
OUT = "docs/qa/data/2026-11-29_T205_repro.json"
JOBS = [("sac_rand_demo_s2", "test"), ("sac_rand_nodr_demo_s0", "test"),
        ("sac_rand_nodr_demo_s0", "test_nodr"), ("scripted", "test")]


def main():
    D = json.load(open(REF))
    t0 = time.time()
    with Pool(4) as p:
        out = p.map(R.job, JOBS)
    res = {}
    for name, kind, r in out:
        ref = D["per_episode"][name][kind]
        mism = [a["seed"] for a, b in zip(r, ref) if bool(a["success"]) != bool(b["success"])]
        s = R.summarize(r)
        res[f"{name}:{kind}"] = dict(rate_new=s["success_rate"], rate_ref=D["models"][name][kind]["success_rate"],
                                     exy_new=s["e_xy_succ_mean_mm"], exy_ref=D["models"][name][kind]["e_xy_succ_mean_mm"],
                                     n=len(r), mismatch=mism)
    res["runtime_s"] = time.time() - t0
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
