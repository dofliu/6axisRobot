"""T306b 報告的量化表格（由 data/2026-12-11_T306b.json 產生 Markdown，貼入/更新報告第 5 節）。

用法：PYTHONPATH=. python3 scripts/t306b_write_md.py > /tmp/t306b_tables.md
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

TAG = "2026-12-11_T306b"
LAB = {"legacy": "legacy（T305b：計時換箱、介入全線停止）", "none": "none（人員走入、不監控）",
       "stop": "stop（固定保護區）", "zone": "zone（降速＋停止）", "ssm": "ssm（連續）"}


def ms(a, nd=1):
    if a is None:
        return "—"
    return f"{a['mean']:.{nd}f} ± {a['sd']:.{nd}f}"


def main():
    d = json.loads(Path(f"data/{TAG}.json").read_text())
    S, conds, seeds = d["summary"], d["conds"], d["seeds"]
    out = []
    w = out.append
    cal = d["calib"]
    w(f"校正（seed 0、無故障、600 s、none）：速度上界最大 {cal['v_obs']:.3f} m/s → v_max = {cal['v_max']:.2f} m/s；"
      f"同段人員走入 {sum(cal['n_entries'].values())} 次、運動中最小分離距離 {cal['min_S_moving'] * 1e3:.0f} mm、"
      f"接觸取樣 {cal['n_contact_moving']} 次。")
    w("")
    w("### KPI（30 分鐘班次、T_a = 15 s、λ_f = 20 次/h；平均 ± 標準差，" + f"n = {len(seeds)} 種子 {seeds}）")
    w("")
    w("| 條件 | 成品 | 分類 | 總產出 | 各種子成品 / 分類 | 人員走入次數（A/B/棧板/介入） | 人員在場 [s] | 手臂等待人員 [s] | 可用率 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for c in conds:
        ag, ps = S[c]["agg"], S[c]["per_seed"]
        per = " ; ".join(f"{r['finished']}/{r['sorted']}" for r in ps)
        ne = [r["n_entries"] for r in ps]
        ent = "/".join(f"{np.mean([e.get(k, 0) for e in ne]):.1f}" for k in ("binA", "binB", "pallet", "intervene"))
        pres = ms(ag.get("presence"), 0) if c != "legacy" else "—（計時器）"
        aw = ms(ag.get("t_await"), 1) if c != "legacy" else f"全停 {ms(ag['downtime'], 1)}"
        w(f"| {LAB[c]} | {ms(ag['finished'])} | {ms(ag['sorted'])} | {ms(ag['output'])} | {per} | {ent} | {pres} | "
          f"{aw} | {ms(ag['availability'], 4)} |")
    w("")
    w("### 配對差（同種子；平均 ± 標準差 [各種子]）")
    w("")
    w("| 比較 | 成品 | 分類 | 總產出 |")
    w("|---|---|---|---|")
    for k, v in d["pairs"].items():
        cells = []
        for kk in ("finished", "sorted", "output"):
            x = v.get(kk)
            cells.append("—" if x is None else f"{x['mean']:+.1f} ± {x['sd']:.1f} {[int(t) for t in x['vals']]}")
        w(f"| {k} | " + " | ".join(cells) + " |")
    w("")
    w("### 安全層：損失時間與分離距離（每班次平均 ± 標準差）")
    w("")
    w("| 條件 | 損失時間 ∫(1−α)dt [s] | 運動中 α = 0 [s] | 降速 [s] | 停止事件 | 運動中最小分離距離 [mm]（各班次） | "
      "運動中接觸取樣 | 每次作業最小分離 [mm] 分位 0/5/25/50 % | 作業中 ≤ 0 次數 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for c in conds:
        if c == "legacy":
            continue
        ag, ps = S[c]["agg"], S[c]["per_seed"]
        jm = ag["jobs_min_S_moving"]
        q = "/".join(f"{x * 1e3:.0f}" for x in jm["q"][:4]) if jm["q"] else "—"
        mins = ", ".join(f"{r['min_S_moving'] * 1e3:.0f}" for r in ps)
        ev = "/".join(str(r["n_events"]) for r in ps)
        w(f"| {c} | {ms(ag['t_lost'])} | {ms(ag['t_alpha0'])} | "
          f"{ms({'mean': np.mean([r['t_reduced'] for r in ps]), 'sd': np.std([r['t_reduced'] for r in ps], ddof=1)})}"
          f" | {ev} | {mins} | {ms(ag['n_contact_moving'], 0)} | {q}（n = {jm['n']}/{jm['n_jobs']}） | {jm['n_le0']} |")
    w("")
    w("### 損失時間依人員作業種類（種子平均；人員在場期間的 ∫(1−α)dt，多人同時在場時各自計入）")
    w("")
    w("| 條件 | 料箱 A | 料箱 B | 棧板 | 介入 | 合計（逐作業加總） | 每次走入平均 [s] |")
    w("|---|---|---|---|---|---|---|")
    for c in conds:
        if c in ("legacy", "none"):
            continue
        ps = S[c]["per_seed"]
        row, tot, n = [], 0.0, 0.0
        for k in ("binA", "binB", "pallet", "intervene"):
            v = np.mean([r["by_kind"].get(k, {}).get("t_lost", 0.0) for r in ps])
            nn = np.mean([r["by_kind"].get(k, {}).get("n", 0) for r in ps])
            row.append(f"{v:.1f}（{nn:.1f} 次）")
            tot += v
            n += nn
        w(f"| {c} | " + " | ".join(row) + f" | {tot:.1f} | {tot / max(n, 1e-9):.2f} |")
    w("")
    w("### 停止事件 vs 模型、速度上界（每班次）")
    w("")
    w("| 條件 | 種子 | 停止事件 | 停止時間 / (v/a_s + T_cyc) 最大 | 角點位移 / (v²/2a_s) 最大 | 速度上界（剖面）最大 [m/s] | "
      "實際最大 [m/s] | 人員池增加 |")
    w("|---|---|---|---|---|---|---|---|")
    for c in conds:
        if c in ("legacy", "none"):
            continue
        for r in S[c]["per_seed"]:
            sr = "—" if r["stop_ratio_max"] is None else f"{r['stop_ratio_max']:.3f}"
            dr = "—" if r["disp_ratio_max"] is None else f"{r['disp_ratio_max']:.3f}"
            w(f"| {c} | {r['seed']} | {r['n_events']} | {sr} | {dr} | {r['v_seen']:.3f} | {r['v_obs']:.3f} | "
              f"{r['n_grow']} |")
    w("")
    w("### 人員介入（每次）")
    w("")
    w("| 條件 | 種子 | 原因 | 站位 | t_call [s] | D [s] | 處置時刻 [s] | 移除 | 機台 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for c in conds:
        if c == "legacy":
            continue
        for r in S[c]["per_seed"]:
            for x in r["iv"]:
                rm = ", ".join(f"{a}/{b}" for a, b in x["removed"]) or "—"
                w(f"| {c} | {r['seed']} | {','.join(x['causes'])} | {x['access']} | {x['t_call']:.1f} | {x['D']:.0f} | "
                  f"{x['t_fix']:.1f} | {rm} | {x['machine']} |")
    w("")
    w("legacy 介入：" + "；".join(f"s{r['seed']} {r['operator']}（全停 {r['downtime']:.1f} s）"
                                 for r in S["legacy"]["per_seed"]) if "legacy" in S else "")
    w("")
    w("班末稽核異常件 / 換箱稽核錯誤：" + "；".join(
        f"{c} " + ",".join(f"s{r['seed']}:{r['final_bad']}/{r['audit_bad']}" for r in S[c]["per_seed"]) for c in conds))
    w("")
    w("牆鐘時間：" + "；".join(f"{c} " + "/".join(f"{r['wall'] / 60:.0f}" for r in S[c]["per_seed"]) + " 分"
                           for c in conds) + f"（4 行程並行，numpy {d['numpy']}）")
    print("\n".join(out))
    _ = math


if __name__ == "__main__":
    main()
