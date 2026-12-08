"""T305a 報告表格產生：讀 data/2026-12-08_T305a.json（＋_demo.json）印出 Markdown 表格，供報告引用（數字皆來自 JSON）。

用法：PYTHONPATH=. python3 scripts/t305a_write_md.py > /tmp/t305a_tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TAG = "2026-12-08_T305a"
DATA = Path("data")


def ms(a, f="{:.1f}", scale=1.0):
    if a is None:
        return "—"
    if a["n"] > 1:
        return (f + " ± " + f).format(a["mean"] * scale, a["sd"] * scale)
    return f.format(a["mean"] * scale)


def main():
    res = json.loads((DATA / f"{TAG}.json").read_text())
    S, runs = res["summary"], res["runs"]
    T = res["T_shift"]
    out = []
    out.append(f"numpy {res['numpy']}；各班牆鐘合計 {sum(r['wall'] for r in runs):.0f} s（"
               f"{min(r['wall'] for r in runs):.0f}–{max(r['wall'] for r in runs):.0f} s／班）\n")
    # 表 1：逐回合 KPI
    out.append("| 條件 | seed | 排程到達 | 入料 | 上游積壓（班末） | 被阻塞到達 | 成品碼垛 | 分類（A/B） | 總產出 | 班末在製品 | "
               "機台循環 | 機台稼動 | 平均完工間隔 [s] | 手臂作業比例 | 牆鐘 [s] |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        out.append(
            f"| {r['cond']} | {r['seed']} | {r['n_sched']} | {r['n_arrived']} | {r['backlog_end']} | {r['n_blocked']} | "
            f"{r['finished']} | {r['sorted']}（{r['sorted_by']['binA']}/{r['sorted_by']['binB']}） | {r['output']} | "
            f"{r['wip_end']} | {r['n_cycles']} | {r['machine_util'] * 100:.1f} % | "
            f"{r['cycle_interval']:.1f} | {r['arm_util'] * 100:.1f} % | {r['wall']:.0f} |")
    out.append("")
    # 表 2：條件彙總
    out.append("| KPI（班次 30 分鐘，3 種子 平均 ± 標準差） | balanced（T_a = 24 s） | saturated（T_a = 15 s） |")
    out.append("|---|---|---|")
    rows = [("成品碼垛數", "finished", "{:.1f}", 1), ("分類數", "sorted", "{:.1f}", 1), ("總產出", "output", "{:.1f}", 1),
            ("入料數", "n_arrived", "{:.1f}", 1), ("班末上游積壓", "backlog_end", "{:.1f}", 1),
            ("被阻塞到達數", "n_blocked", "{:.1f}", 1), ("班末在製品", "wip_end", "{:.1f}", 1),
            ("平均成品間隔 [s]", "fin_interval", "{:.1f}", 1), ("機台平均完工間隔 [s]", "cycle_interval", "{:.1f}", 1),
            ("機台稼動 [%]", "machine_util", "{:.1f}", 100), ("手臂作業比例 [%]", "arm_util", "{:.1f}", 100),
            ("輸送帶互鎖停線 [s]", "t_interlock", "{:.0f}", 1),
            ("碼垛 xy 誤差最大 [mm]", "pallet_err_xy_max", "{:.2f}", 1),
            ("碼垛傾斜最大 [°]", "pallet_tilt_max", "{:.3f}", 1), ("力矩使用率最大", "torque_util", "{:.2f}", 1),
            ("預觸停止次數", "pretouch_stops", "{:.0f}", 1)]
    for lb, k, f, sc in rows:
        out.append(f"| {lb} | " + " | ".join(ms(S[c]["agg"][k], f, sc) if c in S else "—"
                                            for c in ("balanced", "saturated")) + " |")
    for c_ in ("red", "blue", "green"):
        out.append(f"| 平均流程時間 {c_} [s] | " + " | ".join(ms(S[c]["agg"]["flow_mean"][c_]) if c in S else "—"
                                                      for c in ("balanced", "saturated")) + " |")
    out.append("| 被阻塞到達的平均延遲 [s] | " + " | ".join(ms(S[c]["agg"]["block_delay_mean"]) if c in S else "—"
                                                 for c in ("balanced", "saturated")) + " |")
    out.append("| 警報／人員呼叫／運動錯誤（3 班合計） | " + " | ".join(
        f"{S[c]['agg']['n_alarm']}／{S[c]['agg']['n_operator']}／{S[c]['agg']['n_errors']}" if c in S else "—"
        for c in ("balanced", "saturated")) + " |")
    out.append("| 技能失敗（load/unload/sort/refill） | " + " | ".join(
        "/".join(str(S[c]["agg"]["skill_fail"][k]) for k in ("load", "unload", "sort", "refill")) if c in S else "—"
        for c in ("balanced", "saturated")) + " |")
    out.append("")
    # 表 3：模型 vs 量測
    out.append("| 項目 | balanced | saturated |")
    out.append("|---|---|---|")
    cs = [c for c in ("balanced", "saturated") if c in S]

    def row(lb, fn):
        out.append(f"| {lb} | " + " | ".join(fn(S[c]) for c in cs) + " |")

    row("技能平均時間 load / unload(含碼垛) / sort / refill [s]",
        lambda s: " / ".join(f"{s['t_arm'][k]:.2f}" for k in ("load", "unload", "sort", "refill")))
    row("關門時間 T_close [s]", lambda s: f"{s['door_time']:.2f}")
    row("T_c 元件模型 = T_m + T_close + t_unload + t_load [s]", lambda s: f"{s['T_c_model']:.2f}")
    row("量測平均完工間隔 [s]", lambda s: ms(s["agg"]["cycle_interval"], "{:.2f}"))
    row("紅色到達率 λ_r [件/min]", lambda s: f"{s['model']['lam_r'] * 60:.3f}")
    row("機台上限 1/T_c [件/min]", lambda s: f"{60 / s['T_c_model']:.3f}")
    row("手臂工作量 ρ（以到達率）", lambda s: f"{s['model']['rho_arm']:.3f}")
    row("模型瓶頸", lambda s: s["model"]["bottleneck"])
    row("模型成品產出率 X_r [件/min]", lambda s: f"{s['model']['X_r'] * 60:.3f}")
    row("量測穩態成品產出率（300–1800 s）[件/min]", lambda s: ms(s["agg"]["steady_rate_fin"], "{:.3f}", 60))
    row("量測/模型（期望到達率）", lambda s: f"{s['agg']['steady_rate_fin']['mean'] / s['model']['X_r']:.3f}")
    row("實際到達序列紅色到達率（逐種子）[件/min]",
        lambda s: " / ".join(f"{q['lam_r_real'] * 60:.3f}" for q in s["per_seed"]))
    row("模型 X_r（實際到達率代入，逐種子）[件/min]",
        lambda s: " / ".join(f"{q['X_r_model_real'] * 60:.3f}" for q in s["per_seed"]))
    row("量測穩態成品產出率（逐種子）[件/min]",
        lambda s: " / ".join(f"{q['fin_rate'] * 60:.3f}" for q in s["per_seed"]))
    row("量測/模型（實際到達率，3 種子 平均 ± 標準差）", lambda s: ms(s["agg"]["ratio_real"], "{:.3f}"))
    row("有效手臂負荷 ρ_eff（模型）／量測手臂作業比例",
        lambda s: f"{s['model']['rho_eff']:.3f} ／ {ms(s['agg']['arm_util'], '{:.3f}')}")
    row("模型入料率 λ_in [件/min]", lambda s: f"{s['model']['lam_in'] * 60:.3f}")
    row("量測穩態入料率 [件/min]", lambda s: ms(s["agg"]["lam_in_meas"], "{:.3f}", 60))
    row("模型分類產出 X_s·1800 s / 量測分類數",
        lambda s: f"{s['model']['X_s'] * 1800:.1f} / {ms(s['agg']['sorted'])}")
    out.append("")
    # 表 4：Little
    out.append("| 條件 | seed | L̄ = ∫N dt / T | λ̂ = 完成數 / T [件/s] | Ŵ（已完成）[s] | λ̂Ŵ | λ̂Ŵ / L̄ | 恆等式兩算法差 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in runs:
        li = r["little"]
        out.append(f"| {r['cond']} | {r['seed']} | {li['L']:.2f} | {li['lam']:.4f} | {li['W']:.1f} | {li['lamW']:.2f} | "
                   f"{li['lamW'] / li['L']:.3f} | {abs(li['area'] - li['area_events']):.1e} |")
    out.append("")
    # 表 5：換箱／換板
    out.append("| 條件 | seed | 換箱 A | 換箱 B | 換板 | 碼垛件數 | 碼垛 xy 誤差 中位/最大 [mm] | z 誤差 最大 [mm] |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in runs:
        pal = r["pallet"]
        exy = [p["err_xy_mm"] for p in pal]
        ez = [abs(p["err_z_mm"]) for p in pal]
        out.append(f"| {r['cond']} | {r['seed']} | {r['n_exchange']['binA']} | {r['n_exchange']['binB']} | "
                   f"{r['n_exchange']['pallet']} | {len(pal)} | {np.median(exy):.2f} / {max(exy):.2f} | {max(ez):.3f} |")
    out.append("")
    ho = DATA / f"{TAG}_heldout.json"
    if ho.exists():
        h = json.loads(ho.read_text())
        out.append("保留種子 4–6（開發中的修正只看過種子 1–3）：")
        out.append("| 條件 | seed | 入料/排程 | 成品 | 分類 | 平均完工間隔 [s] | 穩態產出 量測/模型（實際到達率） | 警報／人員呼叫／技能失敗 | 碼垛 xy 最大 [mm] |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for r in h["runs"]:
            q = next(x for x in h["summary"][r["cond"]]["per_seed"] if x["seed"] == r["seed"])
            out.append(f"| {r['cond']} | {r['seed']} | {r['n_arrived']}/{r['n_sched']} | {r['finished']} | {r['sorted']} | "
                       f"{r['cycle_interval']:.1f} | {q['fin_rate'] * 60:.3f}/{q['X_r_model_real'] * 60:.3f} = "
                       f"{q['ratio_real']:.3f} | {len(r['alarms'])}／{len(r['operator'])}／{sum(r['skill_fail'].values())} | "
                       f"{r['pallet_err_xy_max']:.2f} |")
        for c, sm in h["summary"].items():
            out.append(f"* {c}：量測/模型 {ms(sm['agg']['ratio_real'], '{:.3f}')}、T_c 模型 {sm['T_c_model']:.2f} s vs "
                       f"完工間隔 {ms(sm['agg']['cycle_interval'], '{:.2f}')} s")
        out.append("")
    demo = DATA / f"{TAG}_demo.json"
    if demo.exists():
        d = json.loads(demo.read_text())
        out.append(f"示範：{d['T']:.0f} s、成品 {d['finished']}、分類 {d['sorted']}、入料 {d['n_arrived']}/{d['n_sched']}、"
                   f"畫面 {d['n_frames']}、最大追蹤誤差 {d['max_err_mrad']:.2f} mrad、最大力矩/額定 {d['max_tau_ratio']:.2f}、"
                   f"警報 {len(d['alarms'])}、人員呼叫 {len(d['operator'])}")
    print("\n".join(out))
    _ = T


if __name__ == "__main__":
    main()
