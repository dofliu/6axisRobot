"""F008b：重新收集的筆數——續訓開始時以 checkpoint 的隨機性策略重新收集 138 000 筆（與一段的線上資料等量）。

F008a（docs/test-reports/2026-12-24_F008a.md）：重新收集 40 000 筆只補回部分下降；QA 2026-12-23 的「全緩衝」（保留上一段全部
138 000 筆線上轉移）沒有下降（D 平均 +0.032）。兩者同時差在筆數與資料來源（單一策略 vs 一整段逐步變化的策略）。
本試驗把筆數補到與全緩衝相同，若下降消失，筆數就足以解釋 F008a 的不足，並得到不需入庫的協定。

設計：起點、做法、評估與 `scripts/f008_probe.py` 完全相同（同一個 `job`），只改收集筆數。
* 新執行：refill138k × 3 鏈 × σ = s + 500、σ' = s + 550；v1 × 3 鏈 × σ（20 000 步：F008a 只跑了前 4 000 步，
  缺 +20 000 步的策略，驗證集無法配對；同時用來檢查本容器能否逐位元重現 QA 的 v1 全部 6 次評估）。
* 引用 F008a JSON：v1 σ'、refill40k σ／σ'、續訓前的驗證集逐情境成敗；QA 的 D（存檔 20k／40k、全緩衝，皆 σ）。
* 主要量＝+20 000 步的策略在驗證集 7000–7199（200 情境，選協定用）的成功率，同情境配對差與 Agresti–Min 95 % 區間；
  次要量＝評估集的 D（定義同 F008a），用來與沒有驗證集資料的「全緩衝」比較。

判定（2026-12-25 執行前訂定）：
* J1 沒有下降（驗證集）：refill138k − 續訓前，3 鏈合併（600 對）的 95 % 區間下界 ≥ −0.10，σ 與 σ' 都成立。
* J2 優於 v1（驗證集）：refill138k − v1（同 σ），兩個 σ 平均後 3 條鏈都 ≥ +0.10（同 F008a 的門檻，改用驗證集）。
* J3 筆數有作用（驗證集）：refill138k − refill40k（同 σ），合併 95 % 區間下界 > 0，σ 與 σ' 都成立。
* J4 與全緩衝相當（評估集）：同 σ 的 D(refill138k) − D(全緩衝)，3 鏈平均 ≥ −0.10。全緩衝每鏈只有 1 次執行、沒有驗證集資料，
  只換續訓種子 D(v1) 就差到 0.133（F008a），故 J4 是粗略比較，不單獨決定協定。
* F008c 的候選協定：J1 且 J2 → v3r（N = 138 000，不需入庫）；否則若 J2 且 J3 → v3r（138 000 筆）與 v3（存檔 40 000 筆）取
  D(σ) 3 鏈平均較高者，相差 < 0.05 時取 v3（環境互動少）；其餘 → v3（存檔 40 000 筆）。
* 若本容器的 v1 與 QA 不逐位元相同，則 F008a／QA 的結果只能當作不同執行的參考，配對比較改列描述性。

PYTHONPATH=. python3 scripts/f008b_probe.py [行程數=4]   # F008_CACHE 指定暫存目錄（可中斷續跑）
                                                        # → docs/test-reports/data/2026-12-25_F008b.json
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f008_probe import CACHE, CELLS, QA, job, key  # noqa: E402
from f008_probe import OUT as OUT_A  # noqa: E402
from qa_t9_boundary import CHAINS, EVAL_AT, REF, ROOT, T0  # noqa: E402

TAG = "2026-12-25_F008b"
OUT = ROOT / "docs" / "test-reports" / "data" / f"{TAG}.json"
# (組別, σ 偏移, 續訓步數)；σ' 先（可與 F008a 配對），耗時短的 v1 最後（4 核時填滿空檔）
PLAN = [("refill138k", 550, 20_000), ("refill138k", 500, 20_000), ("v1", 500, 20_000)]
JOBS = [(c, *p) for p in PLAN for c in CHAINS]
N_DEMO = 16_000


def demo_fraction(n: int, t: float, n_demo: int = N_DEMO) -> float:
    """緩衝有 n_demo 筆示範＋n 筆帶入的線上資料時，續訓 [0, t] 步期間抽樣批次中示範比例的時間平均。

    SB3 的回放緩衝均勻抽樣，續訓第 u 步的示範比例為 n_demo／(n_demo + n + u)；對 u 積分取平均
    ＝ (n_demo／t)·ln((n_demo + n + t)／(n_demo + n))。"""
    return n_demo / t * float(np.log((n_demo + n + t) / (n_demo + n)))


def summary(runs: list[dict]) -> dict:
    """D 與 gain（評估集）；v1 σ、refill40k、全緩衝由 F008a／QA 的 JSON 引用。"""
    import stable_baselines3
    import torch

    from sixaxis.budget import cpu_name

    fa = json.loads(OUT_A.read_text())["chains"]
    q = json.loads((QA / "2026-12-23_T602_boundary2x2.json").read_text())["chains"]
    M = {"tag": TAG, "ref": REF, "t0": T0, "eval_at": list(EVAL_AT), "cells": {p[0]: CELLS[p[0]] for p in PLAN},
         "margin": 0.10, "versions": {"numpy": np.__version__, "torch": torch.__version__,
                                      "sb3": stable_baselines3.__version__, "python": sys.version.split()[0],
                                      "cpu": cpu_name()}, "chains": {}}
    for c in CHAINS:
        R = {key(r["cell"], r["sigma"] - int(c[-1]), r["n_steps"]): r for r in runs if r["chain"] == c}
        b0 = q[c]["before_mean"]
        D = {k: float(np.mean([e["success_rate"] for e in r["curve"]])) - b0 for k, r in R.items()}
        ref = q[c]["runs"]["v1"]["curve"]
        same = [all(a[f] == b[f] for f in ("dt", "success_rate", "return_mean", "ent_coef"))
                for a, b in zip(R["v1_s500"]["curve"], ref, strict=True)]
        cited = {k: fa[c]["D"][k] for k in ("v1_s550", "refill40k_s500", "refill40k_s550")}
        cited |= {f"{k}_s500": fa[c]["qa"][k] for k in ("buf20k", "buf40k", "reset_buf")}
        A = D | cited
        M["chains"][c] = {
            "before": q[c]["before"], "before_mean": b0, "check_qa_v1": same, "D": D, "D_cited": cited,
            "gain": {s: A[f"refill138k_{s}"] - A[f"v1_{s}"] for s in ("s500", "s550")},
            "vs_40k": {s: A[f"refill138k_{s}"] - A[f"refill40k_{s}"] for s in ("s500", "s550")},
            "vs_full_s500": A["refill138k_s500"] - A["reset_buf_s500"],
            "vs_buf40k_s500": A["refill138k_s500"] - A["buf40k_s500"], "runs": R}
    C = list(M["chains"].values())
    M["mean"] = {"D": {k: float(np.mean([(c["D"] | c["D_cited"])[k] for c in C])) for k in C[0]["D"] | C[0]["D_cited"]},
                 **{g: {s: float(np.mean([c[g][s] for c in C])) for s in ("s500", "s550")} for g in ("gain", "vs_40k")},
                 **{g: float(np.mean([c[g] for c in C])) for g in ("vs_full_s500", "vs_buf40k_s500")}}
    n = {"v1": 0, "buf20k": 20_000, "refill40k／buf40k": 40_000, "refill138k／reset_buf": 138_000}
    M["demo_fraction"] = {k: {"n": v, "start": N_DEMO / (N_DEMO + v), "mean20k": demo_fraction(v, 20_000)}
                          for k, v in n.items()}
    M["identical_to_qa"] = all(all(c["check_qa_v1"]) for c in C)
    return M


def decide(M: dict) -> dict:
    """事先訂定的判定（見檔頭）；pairs 為驗證集配對（f008b_report.evaluate）。"""
    P, m = M["val"]["pairs"], M["margin"]
    eps = 1e-9
    j1 = {s: P[f"start->refill138k_{s}"]["pooled"]["lo"] for s in ("s500", "s550")}
    j2 = {c: float(np.mean([P[f"v1_{s}->refill138k_{s}"]["per_chain"][c]["diff"] for s in ("s500", "s550")]))
          for c in M["chains"]}
    j3 = {s: P[f"refill40k_{s}->refill138k_{s}"]["pooled"]["lo"] for s in ("s500", "s550")}
    J = {"J1": all(v >= -m - eps for v in j1.values()), "J2": all(v >= m - eps for v in j2.values()),
         "J3": all(v > 0 for v in j3.values()), "J4": M["mean"]["vs_full_s500"] >= -m - eps}
    d = M["mean"]["vs_buf40k_s500"]
    if J["J1"] and J["J2"]:
        cand = "v3r"
    elif J["J2"] and J["J3"]:
        cand = "v3r" if d >= 0.05 else "v3"
    else:
        cand = "v3"
    return {**J, "j1_lo": j1, "j2_chain": j2, "j3_lo": j3, "candidate": cand}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    CACHE.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(n) as pool:
        runs = list(pool.imap_unordered(job, JOBS, chunksize=1))
    M = summary(runs)
    # 實際 wall：由各執行的結束時刻（快取檔 mtime）與耗時還原，重跑彙總時不變
    end = [(CACHE / f"{c}_{key(*p)}.json").stat().st_mtime for c, *p in JOBS]
    M["wall_s"] = max(end) - min(e - job(j)["wall_s"] for e, j in zip(end, JOBS, strict=True))
    M["core_s"] = sum(r["wall_s"] for r in runs)
    OUT.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    for c, r in M["chains"].items():
        print(c, "check", r["check_qa_v1"], {k: round(v, 3) for k, v in (r["D"] | r["D_cited"]).items()})
    print(json.dumps({k: M[k] for k in ("mean", "demo_fraction", "identical_to_qa", "wall_s", "core_s")}, indent=1))


if __name__ == "__main__":
    main()
