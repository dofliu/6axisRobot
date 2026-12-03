"""T208a 報告：data/2026-12-04_T208a.json（＋_demo.json）→ docs/test-reports/2026-12-04_T208a.md 的數值表（印到 stdout，
由報告撰寫時貼入）與 data/2026-12-04_T208a_summary.json。

用法：PYTHONPATH=. python3 scripts/t208a_write_md.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from sixaxis.stats import seed_summary, wilson
from sixaxis.tending import door_time

TAG = "2026-12-04_T208a"
POL = ("bt", "bt_strict", "greedy", "tend_first", "sort_first")


def lower_bound(r: dict) -> dict:
    """完工時間下界（同一回合實測技能時間）：
    A = 手臂工作總量（非等待技能時間和）；
    M = 機台鏈 = 第一次上料技能時間 + Σ_i (門關 + T_m) + Σ_{i<N}(下料_i + 上料_{i+1}) + 下料_N
    （機台每一循環必須等上料完成、門全關；下一循環必須等下料與上料完成）。makespan ≥ max(A, M)。"""
    sk = [s for s in r["skills"] if s["ok"]]
    loads = [s for s in sk if s["action"] == "load"]
    unl = [s for s in sk if s["action"] == "unload"]
    if not loads or len(loads) != len(unl):
        return {"A": r["arm_busy"], "M": None, "LB": r["arm_busy"]}
    N = len(loads)
    M = (loads[0]["t1"] - loads[0]["t0"]) + N * (door_time() + r["T_m"])
    M += sum(u["t1"] - u["t0"] for u in unl) + sum(L["t1"] - L["t0"] for L in loads[1:])
    return {"A": r["arm_busy"], "M": M, "LB": max(r["arm_busy"], M)}


def main():
    D = json.load(open(f"data/{TAG}.json"))
    runs = D["runs"]
    exc = [r for r in runs if "exception" in r]
    runs = [r for r in runs if "exception" not in r]
    T_MS = sorted({r["T_m"] for r in runs})
    out = {"n_runs": len(runs) + len(exc), "exceptions": exc, "wall_total": D["wall_total"], "table": {}, "paired": {}}
    for T in T_MS:
        for p in POL:
            R = [r for r in runs if r["policy"] == p and r["T_m"] == T]
            k = sum(r["success"] for r in R)
            lbs = [lower_bound(r) for r in R]
            gap = [r["makespan"] - lb["LB"] for r, lb in zip(R, lbs, strict=True)]
            row = {
                "n": len(R), "success": k, "wilson": wilson(k, len(R)) if R else None,
                "makespan": seed_summary([r["makespan"] for r in R]),
                "util": seed_summary([r["utilization"] for r in R]),
                "arm_wait": seed_summary([r["arm_wait"] for r in R]),
                "starve": seed_summary([r["starve_total"] for r in R]),
                "first_start": seed_summary([r["first_start"] for r in R]),
                "arm_busy": seed_summary([r["arm_busy"] for r in R]),
                "LB": seed_summary([lb["LB"] for lb in lbs]),
                "M": seed_summary([lb["M"] for lb in lbs if lb["M"] is not None]),
                "gap": seed_summary(gap),
                "gap_rel": seed_summary([g / lb["LB"] for g, lb in zip(gap, lbs, strict=True)]),
                "overrun": [x for r in R for x in r["side_overrun"]],
                "n_side_busy": int(sum(len(r["side_overrun"]) for r in R)),
                "torque_util": float(max(r["torque_util"] for r in R)),
                "errors": sorted({e for r in R for e in r["errors"]}),
                "tick_ms_med": float(np.median([x for r in R for x in r["tick_ms"]])) if p.startswith("bt") or
                p == "greedy" else None,
                "tick_ms_max": float(np.max([x for r in R for x in r["tick_ms"]])) if p.startswith("bt") or
                p == "greedy" else None,
                "wall": seed_summary([r["wall"] for r in R]),
            }
            out["table"][f"{p}@{T:.0f}"] = row
        # 配對：bt − 其他（同 seed）
        base = {r["seed"]: r for r in runs if r["policy"] == "bt" and r["T_m"] == T}
        for p in POL[1:]:
            oth = {r["seed"]: r for r in runs if r["policy"] == p and r["T_m"] == T}
            seeds = sorted(set(base) & set(oth))
            d = np.array([base[s]["makespan"] - oth[s]["makespan"] for s in seeds])
            pt = float(stats.ttest_1samp(d, 0).pvalue) if np.ptp(d) > 0 else float("nan")
            pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else float("nan")
            out["paired"][f"bt-{p}@{T:.0f}"] = {"n": len(seeds), "diff": seed_summary(d.tolist()), "p_t": pt,
                                                "p_wilcoxon": pw, "n_bt_better": int(np.sum(d < -1e-9)),
                                                "n_bt_worse": int(np.sum(d > 1e-9))}
    # 時間估計
    for kind in ("sort", "refill"):
        e = [x for r in runs for x in r["est_log"] if x["kind"] == kind]
        err = np.array([x["est"] - x["actual"] for x in e])
        out[f"est_{kind}"] = {"n": len(e), "mean": float(err.mean()), "abs_p50": float(np.median(abs(err))),
                              "abs_p95": float(np.percentile(abs(err), 95)), "max_abs": float(abs(err).max())}
        # 第一次（先驗）vs 之後（已校正）
        first = [r["est_log"] for r in runs]
        e1 = [x["est"] - x["actual"] for L in first for i, x in enumerate([y for y in L if y["kind"] == kind])
              if i == 0]
        e2 = [x["est"] - x["actual"] for L in first for i, x in enumerate([y for y in L if y["kind"] == kind])
              if i > 0]
        out[f"est_{kind}"].update(first_abs_mean=float(np.mean(np.abs(e1))) if e1 else None,
                                  later_abs_mean=float(np.mean(np.abs(e2))) if e2 else None)
    demo = Path(f"data/{TAG}_demo.json")
    if demo.exists():
        out["demo"] = json.load(open(demo))
        out["demo"].pop("trace", None)
    with open(f"data/{TAG}_summary.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    # 印表
    for T in T_MS:
        print(f"\n### T_m = {T:.0f} s")
        print("| 策略 | 成功 | 完工時間 [s] | 機台稼動率 | 手臂等待 [s] | 機台等手臂 [s] | 下界 max(A,M) [s] | 距下界 |")
        print("|---|---|---|---|---|---|---|---|")
        for p in POL:
            r = out["table"][f"{p}@{T:.0f}"]
            ms = r["makespan"]
            print(f"| {p} | {r['success']}/{r['n']} | {ms['mean']:.1f} ± {ms['std']:.1f} | "
                  f"{r['util']['mean']:.3f} | {r['arm_wait']['mean']:.1f} | {r['starve']['mean']:.2f} | "
                  f"{r['LB']['mean']:.1f} | {100 * r['gap_rel']['mean']:.1f} % |")
        for p in POL[1:]:
            q = out["paired"][f"bt-{p}@{T:.0f}"]
            print(f"bt − {p}: {q['diff']['mean']:+.1f} s CI {q['diff']['ci']}, p_t={q['p_t']:.2g}, "
                  f"p_w={q['p_wilcoxon']:.2g}, better {q['n_bt_better']} worse {q['n_bt_worse']}")
    for kind in ("sort", "refill"):
        print(kind, out[f"est_{kind}"])
    print("exceptions", len(exc), "wall", D["wall_total"])


if __name__ == "__main__":
    main()
