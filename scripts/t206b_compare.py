"""T206b 各輪比較：讀兩個 `t206b_report.py` 產生的 JSON，比較 3 種子的成功率與各階段（抓取/提起/放置）達成率。

不同演算法（例如第二輪 SAC vs 第三輪 SACBC）的種子彼此獨立 → 以 Welch t 檢定比較種子平均（`sixaxis.stats.welch`）；
同時列出逐情境的成功重疊（同一測試種子兩輪皆成功的情境數）。

T206B_A=2026-12-01_T206b T206B_B=2026-12-01_T206b_r3 PYTHONPATH=. python3 scripts/t206b_compare.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from sixaxis.stats import seed_summary, welch

DATA = Path(__file__).resolve().parents[1] / "docs/test-reports/data"
STAGES = {"success": lambda r: bool(r["success"]), "grasp": lambda r: r["t_grasp"] is not None,
          "lift": lambda r: r["t_lift"] is not None, "place": lambda r: r["t_place"] is not None,
          "collision": lambda r: bool(r["collision"]), "obstacle_hit": lambda r: bool(r["obstacle_hit"]),
          "timeout": lambda r: not (r["success"] or r["collision"] or r["drop"])}


def rl_runs(M: dict) -> dict:
    return {k: v for k, v in M["results"].items() if k != "via" and "@" not in k}  # "@k"＝課程階段分佈


def stage_rates(runs: dict) -> dict:
    return {s: [float(np.mean([f(r) for r in rs])) for rs in runs.values()] for s, f in STAGES.items()}


def compare(tag_a: str, tag_b: str) -> dict:
    A, B = (json.loads((DATA / f"{t}.json").read_text()) for t in (tag_a, tag_b))
    ra, rb = rl_runs(A), rl_runs(B)
    sa, sb = stage_rates(ra), stage_rates(rb)
    out = {"a": tag_a, "b": tag_b, "models_a": list(ra), "models_b": list(rb), "stages": {}}
    for s in STAGES:
        out["stages"][s] = {"a": seed_summary(sa[s]), "b": seed_summary(sb[s]), "a_seeds": sa[s], "b_seeds": sb[s],
                            "welch": welch(sb[s], sa[s])}
    succ_a = [{r["seed"] for r in rs if r["success"]} for rs in ra.values()]
    succ_b = [{r["seed"] for r in rs if r["success"]} for rs in rb.values()]
    ua, ub = set().union(*succ_a), set().union(*succ_b)
    out["overlap"] = {"union_a": len(ua), "union_b": len(ub), "both": len(ua & ub)}
    return out


if __name__ == "__main__":
    res = compare(os.environ.get("T206B_A", "2026-12-01_T206b"), os.environ.get("T206B_B", "2026-12-01_T206b_r3"))
    for s, d in res["stages"].items():
        print(f"{s:13s} A {100 * d['a']['mean']:5.1f}±{100 * d['a']['std']:4.1f}  "
              f"B {100 * d['b']['mean']:5.1f}±{100 * d['b']['std']:4.1f}  "
              f"Δ {100 * d['welch']['diff']:+5.1f} pp  p={d['welch']['p']:.3f}")
    print(res["overlap"])
    out = DATA / f"{res['b']}_vs_{res['a']}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("wrote", out)
