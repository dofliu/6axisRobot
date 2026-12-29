"""F012 測試報告（JSON → Markdown）。表格數值由 JSON 產生；敘述在 f012_text.py。

PYTHONPATH=.:scripts python3 scripts/f012_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f012_report as F
import numpy as np

NL, MD = "\n", F.DATA.parent / f"{F.TAG}.md"
SN = {"t111": "T111 的 54 個場景，原模型", "new_base": "40 個新場景，原模型", "new_rotor": "40 個新場景，轉子慣量", "new_full": "40 個新場景，轉子＋手指限速",
      "all": "**合計**"}
MODELS = {"base": "原模型", "rotor": "轉子慣量", "full": "轉子＋手指限速"}
CLS, WHERE = {"red": "紅方塊", "blue": "藍長方柱", "green": "綠圓柱"}, {"bench": "工作台", "floor": "地面", "other": "其他"}
MN = {"down": "下降", "up": "上升", "swing": "搬運（關節 1）"}
OC = {"success": "成功"}


def rt(e: dict, ci: bool = True) -> str:
    return f"{e['k']:,}/{e['n']:,}" + (f"（{100 * e['rate']:.1f} % [{100 * e['lo']:.1f}, {100 * e['hi']:.1f}]）" if ci and e["n"] else "")


def sort_table(M: dict) -> str:
    rows = ["| 組別 | 場景／鬆爪次數 | 持物淨轉角 > 90° | 有反向舊點 | 被帶走（> 5 mm）：沒有修正 | 有修正 | 場景成功：沒有修正 | 有修正 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, nm in SN.items():
        s = M["sort"]["summary"][k]
        rows.append(f"| {nm} | {s['scenes']}／{s['releases']:,} | {rt(s['rot90'], False)} | {rt(s['stale'], False)} | {rt(s['moved_off'])} | {rt(s['moved_on'])} | "
                    f"{rt(s['success_off'], False)} | {rt(s['success_on'], False)} |")
    return NL.join(rows)


def class_table(M: dict) -> str:
    rows = ["| 物件 | 反向舊點在 | 次數 | 被帶走 | 最大位移 [mm] |", "|---|---|---:|---:|---:|"]
    for c, cn in (("red", "紅方塊"), ("blue", "藍長方柱"), ("green", "綠圓柱")):
        for k, kn in (("one", "單一指墊"), ("both", "兩個指墊")):
            b = M["sort"]["by_class"][f"{c}_{k}"]
            rows.append(f"| {cn} | {kn} | {b['n']} | {b['moved']} | {'—' if b['max_mm'] is None else format(b['max_mm'], '.1f')} |")
    return NL.join(rows)


def fail_table(M: dict) -> str:
    rows = ["| 組別 | 種子 | 模型 | 物件 | Δψ [deg] | 反向舊點（左／右指） | 水平／鉛直位移 [mm] | 最後位置 | 修正後的場景 |", "|---|---:|---|---|---:|---:|---:|---|---|"]
    for x in M["sort"]["moved"]:
        if x["success"] or not x["n_stale"]:
            continue
        rows.append(f"| {'新場景' if x['group'] == 'new' else x['group']} | {x['seed']} | {MODELS[x['model']]} | {CLS[x['cls']]} | {x['dpsi']:.0f} | {x['stale_L']}／{x['stale_R']} | {x['dxy_mm']:.1f}／{x['dz_mm']:.1f} | "
                    f"{'、'.join(f'{CLS[c]} → {WHERE.get(w, w)}' for c, w in x['lost'])} | {'成功' if x['success_on'] else '失敗'} |")
    return NL.join(rows)


def stop_table(M: dict) -> str:
    S = {(r["motion"], round(r["v"], 3), r["stop"], r["rotor"], r["clip"]): r for r in M["stop"]}
    rows = ["| 運動 | 停止方式 | 力矩需求／額定：原模型 → 轉子 | 停止行程：不夾限 | 額定 | 75 % | 50 % | 飽和時間（額定）[ms] | 偏離原路徑（額定／50 %）[mm] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, vs in (("down", (0.25, 0.5, 0.75)), ("up", (0.25, 0.5, 0.75)), ("swing", (0.785, 1.571))):
        for v in vs:
            for st, sn in (("ahead", "預觸"), ("here", "失手")):
                g = lambda c, r=1.0: S[m, v, st, r, c]  # noqa: B023, E731
                k = 1e3 * (g(None)["R0"] if m == "swing" else 1.0)
                tr = " | ".join(f"{k * g(c)['travel']:.1f}" for c in (None, 1.0, 0.75, 0.5))
                rows.append(f"| {MN[m]} {f'{np.degrees(v):.0f} deg/s' if m == 'swing' else f'{v} m/s'} | {sn} | {g(None, None)['need']:.2f} → {g(None)['need']:.2f} | {tr} | "
                            f"{g(1.0)['over_ms']:.0f} | {g(1.0)['dev_mm']:.1f}／{g(0.5)['dev_mm']:.1f} |")
    return NL.join(rows)


def shift_table(M: dict) -> str:
    R = {(r["kind"], r["clip"], r["seed"]): r for r in M["cells"]["rows"]}
    rows = ["| 種子 | 力矩需求最大／額定 | 需求超過額定的時間 [ms]：不夾限 → 夾限 | 產出：不夾限 → 夾限 | 介入次數 | 可用率 | 與不夾限的回合 |", "|---:|---:|---:|---:|---:|---:|---|"]
    for p in M["cells"]["pairs"]:
        if p["kind"] != "t305b":
            continue
        a, b = (R["t305b", c, p["seed"]]["speed"] for c in (None, 1.0))
        same = "完全相同（沒有飽和）" if p["identical"] and p["t_first_sat"] is None else ("警報時刻與產出相同" if p["identical"] else f"{p['t_first_sat']:.1f} s 起警報時刻不同")
        rows.append(f"| {p['seed']} | {a['tau_max']:.2f} | {a['tau_over_ms']:.0f} → {b['tau_over_ms']:.0f} | {p['output'][0]} → {p['output'][1]} | "
                    f"{p['n_interventions'][0]} → {p['n_interventions'][1]} | {p['availability'][0]:.3f} → {p['availability'][1]:.3f} | {same} |")
    return NL.join(rows)


def drop_table(M: dict) -> str:
    R = {(r["kind"], r["clip"], r["seed"]): r for r in M["cells"]["rows"]}
    St = {}
    for x in M["cells"]["stops"]:
        if x["kind"] == "drop":
            St.setdefault((x["clip"], x["seed"]), []).append(x)
    rows = ["| 種子 | 結果：不夾限 → 夾限 | 正確件數 | 完工時間 [s] | 力矩需求最大／額定 | 急停時 TCP 速度 [m/s] | 停止行程 [mm]：不夾限 → 夾限 | 偏離 [mm]：不夾限 → 夾限 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for p in M["cells"]["pairs"]:
        if p["kind"] != "drop":
            continue
        a = R["drop", None, p["seed"]]["speed"]
        sa, sb = (max(St.get((c, p["seed"]), []), key=lambda x: x["need"], default=None) for c in (None, 1.0))
        mm = lambda k: "—" if sa is None or sb is None else f"{sa[k]:.1f} → {sb[k]:.1f}"  # noqa: B023, E731
        rows.append(f"| {p['seed']} | {OC.get(p['outcome'][0], p['outcome'][0])} → {OC.get(p['outcome'][1], p['outcome'][1])} | {p['n_correct'][0]} → {p['n_correct'][1]} | {p['makespan'][0]:.1f} → {p['makespan'][1]:.1f} | "
                    f"{a['tau_max']:.2f} | {'—' if sa is None else format(sa['v'], '.2f')} | {mm('travel_mm')} | {mm('dev_mm')} |")
    return NL.join(rows)


def rl_table(M: dict) -> str:
    rows = ["| 任務／方法 | 成功 | 鬆爪次數 | 有反向舊點的鬆爪 | 持物淨轉角最大 [deg] | 有反向舊點的回合中成功的 |", "|---|---:|---:|---:|---:|---:|"]
    for k, r in M["rl"].items():
        rows.append(f"| `{k}` | {rt(r['success'], False)} | {r['releases']} | {rt(r['stale'], False)} | {r['dpsi_max']:.0f} | {r['ep_stale_success']}/{r['ep_stale']} |")
    return NL.join(rows)


def main() -> None:
    from f012_text import body

    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
