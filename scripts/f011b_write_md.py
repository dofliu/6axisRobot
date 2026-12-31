"""F011b 測試報告（JSON → Markdown）。敘述在 f011b_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/f011b_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f011b_report as F

NL, MD = "\n", F.DATA.parent / f"{F.TAG}.md"
ENV = {"base": "原環境", "full": "轉子＋手指限速", "train": "訓練環境"}


def rt(e: dict) -> str:
    return f"{e['k']}/{e['n']}（{100 * e['rate']:.1f} %）"


def name(k: str) -> str:
    e, n = k.split("/")
    s = n.rsplit("_s", 1)[-1]
    nm = {"scr": "腳本基準", "new_last": f"新模型 種子 {s}，段末", "new_best": f"新模型 種子 {s}，段內最佳", "old_last": f"舊模型 種子 {s}，112 000 步", "t207_sac": f"T207 最終模型 s{s}"}
    return next(v for q, v in nm.items() if n.startswith(q)) + f"｜{ENV[e]}"


def eval_table(M: dict) -> str:
    rows = ["| 方法｜環境 | 成功 | 成功且沒有超限 | 關節超限的回合 | 力矩飽和的控制步 | 平均週期 [s] | 有效產能 [件/h] | 對同環境腳本的比值 | 嚴格判定的比值 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    G = M["groups"]
    for k, g in G.items():
        b = G[k.split("/")[0] + "/scripted"]
        rows.append(f"| {name(k)} | {rt(g['success'])} | {100 * g['strict']['rate']:.1f} % | {rt(g['over'])} | {100 * g['sat_frac']:.2f} % | {'—' if g['t_cycle'] is None else format(g['t_cycle'], '.2f')} | "
                    f"{g['rate']:.0f} | {g['rate'] / b['rate']:.2f} | {g['rate_strict'] / b['rate_strict']:.2f} |")
    return NL.join(rows)


def curve_table(M: dict) -> str:
    T = [p["timesteps"] for p in M["curve_new"]["0"]]
    rows = ["| 種子 | 環境 | " + " | ".join(f"{t // 1000}k" for t in T) + " | 50k–110k 平均 |", "|---:|---|" + "---:|" * (len(T) + 1)]
    for s in F.SEEDS:
        for k, nm, w in (("curve_old", "原環境（T602）", "window_old"), ("curve_new", "訓練環境（F011b）", "window_new")):
            c = {p["timesteps"]: p["success_rate"] for p in M[k][str(s)]}
            rows.append(f"| {s} | {nm} | " + " | ".join(f"{c[t]:.2f}" if t in c else "—" for t in T) + f" | **{M['T1'][w][s]:.3f}** |")
    return NL.join(rows)


def limit_table(M: dict) -> str:
    L = M["limits"]
    rows = ["| 關節 | 可用加速度的最小值 [rad/s²] | 採用上限 [rad/s²] | 占比 | 位置誤差夾限：原 → 新 [rad] |", "|---|---:|---:|---:|---:|"]
    for j in range(6):
        rows.append(f"| J{j + 1} | {L['acc_avail'][j]:.1f} | {L['acc_train'][j]:.0f} | {100 * L['ratio'][j]:.0f} % | {L['e_old']:.2f} → {L['e_train'][j]:.4f} |")
    return NL.join(rows)


def main() -> None:
    from f011b_text import body

    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
