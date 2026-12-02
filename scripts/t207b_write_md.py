"""由 docs/test-reports/data/2026-12-03_T207b.json 產生報告中的量化表格（Markdown），輸出到 stdout。

PYTHONPATH=. python3 scripts/t207b_write_md.py > /tmp/t207b_tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

from sixaxis import robust as R

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "docs/test-reports/data/2026-12-03_T207b.json").read_text(encoding="utf-8"))
G, S = M["group"], M["summary"]
FMT = {"push": lambda v: f"{100 * v:g} cm", "obs_noise": lambda v: f"{1000 * v:g} mm",
       "mass": lambda v: f"{v:g} kg", "friction": lambda v: f"μ={v:g}", "wn": lambda v: f"{v:g} rad/s",
       "delay": lambda v: f"{1000 * v:g} ms"}
LAB = {"trad": "腳本 FSM", "rl": "RL（T204 最佳 s1）", "rl_dr": "RL DR 訓練（3 種子）",
       "rl_nodr": "RL 無 DR 訓練（3 種子）"}


def key_of(kind, level):
    return "nominal=0" if level == R.NOMINAL[kind] else f"{kind}={level:g}"


def cell(task, g, key):
    v = G[task][g][key]
    if v["seed"]:
        return f"{100 * v['seed']['mean']:.1f} ± {100 * v['seed']['std']:.1f}"
    lo, hi = v["pooled_wilson"]
    return f"{100 * v['mean']:.1f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def table(task):
    gs = list(M["methods"][task])
    out = ["| 因子 | 水準 | " + " | ".join(LAB[g] for g in gs) + " |", "|---|---|" + "---|" * len(gs)]
    out.append("| 標稱 | — | " + " | ".join(cell(task, g, "nominal=0") for g in gs) + " |")
    for kind, lv in M["levels"].items():
        for x in lv[1:]:
            out.append(f"| {kind} | {FMT[kind](x)} | " + " | ".join(cell(task, g, key_of(kind, x)) for g in gs) + " |")
    return "\n".join(out)


def secondary(task):
    gs = list(M["methods"][task])
    out = ["| 因子 | 水準 | " + " | ".join(f"{LAB[g]} 精度 mm／週期 s／飽和 %" for g in gs) + " |",
           "|---|---|" + "---|" * len(gs)]
    for kind, lv in [("nominal", [0.0])] + list(M["levels"].items()):
        for x in (lv if kind == "nominal" else lv[1:]):
            key = "nominal=0" if kind == "nominal" else key_of(kind, x)
            cells = []
            for g in gs:
                ns = M["methods"][task][g]
                vals = [S[task][n][key] for n in ns]

                def avg(k, vals=vals):
                    xs = [v[k] for v in vals if v[k] is not None]
                    return sum(xs) / len(xs) if xs else None

                a, t, s = avg("acc_mm"), avg("t_cycle"), avg("sat_frac")
                cells.append(f"{a:.1f}／{t:.2f}／{100 * s:.0f}" if a is not None else f"—／—／{100 * s:.0f}")
            lab = "標稱" if kind == "nominal" else kind
            lvl = "—" if kind == "nominal" else FMT[kind](x)
            out.append(f"| {lab} | {lvl} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def boundary():
    out = ["| 任務 | 方法 | " + " | ".join(M["levels"]) + " |", "|---|---|" + "---|" * len(M["levels"])]
    for task in M["methods"]:
        for g in M["methods"][task]:
            row = []
            for kind in M["levels"]:
                b = M["boundary50"][task][g][kind]
                row.append("> 掃描範圍" if b is None else FMT[kind](round(b, 4)))
            out.append(f"| {task} | {LAB[g]} | " + " | ".join(row) + " |")
    return "\n".join(out)


def per_model(task):
    ns = [n for g in M["methods"][task].values() for n in g]
    out = ["| 條件 | " + " | ".join(ns) + " |", "|---|" + "---|" * len(ns)]
    keys = ["nominal=0"] + [key_of(k, x) for k, lv in M["levels"].items() for x in lv[1:]]
    for key in keys:
        out.append(f"| {key} | " + " | ".join(f"{100 * S[task][n][key]['rate']:.1f}" for n in ns) + " |")
    return "\n".join(out)


def push_rate():
    out = []
    for task in M["methods"]:
        for n in [n for g in M["methods"][task].values() for n in g]:
            r = [S[task][n][key_of("push", x)]["pushed"] for x in M["levels"]["push"][1:]]
            out.append(f"{task}/{n}: " + "、".join(f"{100 * v:.1f} %" for v in r))
    return "；".join(out)


if __name__ == "__main__":
    for task in M["methods"]:
        print(f"\n### {task} 成功率 [%]\n")
        print(table(task))
        print(f"\n#### {task} 次要指標（成功回合平均放置誤差／週期；整回合觸及力矩上限比例）\n")
        print(secondary(task))
        print(f"\n#### {task} 各模型成功率 [%]\n")
        print(per_model(task))
    print("\n### 50 % 失效邊界（群組平均成功率跌破 50 % 的內插水準）\n")
    print(boundary())
    print("\n位移觸發率（各水準）：" + push_rate())
    print("\nT207a 標稱逐回合一致：", M["t207a_check"])
    print("執行時間 s：", round(M["runtime_s"], 1))
