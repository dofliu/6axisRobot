"""T607 測試報告（JSON → Markdown）。表格數值由 JSON 產生；敘述在 t607_text.py。

PYTHONPATH=.:scripts python3 scripts/t607_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import t607_whatif as T
from t607_media import CASE_LAB

NL, MD = "\n", Path("docs/test-reports") / f"{T.TAG}.md"
SK = {"load_tray": "上料（料盤）", "load_bench": "上料（輸送帶）", "unload": "下料＋碼垛", "refill": "補料", "sort_blue": "分類（藍）",
      "sort_green": "分類（綠）"}
EX = {"no_close": "暫態 no_close", "no_open": "暫態 no_open", "drop": "掉落後再定位", "move": "推移後重抓"}
CALL = {"grasp_deadlock": "死結", "gripper_fault": "夾爪故障", "part_lost": "零件遺失", "pick_failed": "取料失敗"}
KD = {"binA": "料箱 A", "binB": "料箱 B", "pallet": "棧板", "belt": "輸送帶（介入）"}
PN = {"T_a": "來料間隔", "T_m": "加工時間", "T_bin_swap": "換箱時間", "T_pallet_swap": "換棧板時間", "rate_h": "故障率", "t_response": "人員回應時間"}
YN = {True: "是", False: "**否**"}


def skill_table(M) -> str:
    m = M["components_meta"]
    rows = ["| 元件 | 平均 [s] | 標準差 [s] | 樣本數 |", "|---|---:|---:|---:|"]
    rows += [f"| {SK[k]} | {m['skills'][k]['mean']:.2f} | {m['skills'][k]['sd']:.2f} | {m['skills'][k]['n']} |" for k in SK]
    rows += [f"| 自動恢復：{EX[k]} | {M['components']['extra'][k]:.2f} | {m['extra_sd'][k]:.2f} | {m['extra_n'][k]} |" for k in EX]
    return NL.join(rows)


def loss_table(M) -> str:
    c = M["components"]["ssm"]
    pick = [i for i, d in enumerate(c["stand_off"]) if d in (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5)]
    rows = ["| 站位 | 進場數 | " + " | ".join(f"外移 {c['stand_off'][i]:g} m" for i in pick) + " |", "|---|---:|" + "---:|" * len(pick)]
    rows += [f"| {KD[k]} | {c['n'][k]} | " + " | ".join(f"{c['L'][k][i]:.1f}" for i in pick) + " |" for k in KD]
    return NL.join(rows)


def dev_table(M) -> str:
    rows = ["| 既有班次 | 班次數 | 物理 成品／分類 | 快速模型 | 解析式 | 快速模型逐班次平均誤差（最大） |", "|---|---:|---:|---:|---:|---:|"]
    for k, x in M["develop"]["summary"].items():
        f = "／".join(f"{a:.1f}（{b:.1f}）" for a, b in zip(x["mae_fast"], x["max_fast"], strict=True))
        rows.append(f"| {k} | {x['n']} | " + " | ".join("／".join(f"{v:.1f}" for v in x[q]) for q in ("sim", "fast", "cf")) + f" | {f} |")
    return NL.join(rows)


def case_table(M) -> str:
    rows = ["| 情境 | 物理 總產出（3 種子） | 物理 成品／分類 | 快速模型 | 誤差 | 解析式（提交版） | 誤差 | 更正後誤差 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, x in M["compare"].items():
        o = x["output"]
        cite = {"B0": "（引用 F007）", "C0": "（引用 T606）"}.get(k, "")
        rows.append(f"| {k} {CASE_LAB[k]}{cite} | {o['sim']:.1f} ± {o['sd']:.1f}（{'、'.join(f'{v:.0f}' for v in o['vals'])}） | "
                    f"{x['finished']['sim']:.1f}／{x['sorted']['sim']:.1f} | {o['fast']:.1f} | {100 * x['err_fast']:+.1f} % | "
                    f"{o['closed']:.1f} | {100 * x['err_closed']:+.1f} % | {100 * x['err_closed_fix']:+.1f} % |")
    return NL.join(rows)


def delta_table(M) -> str:
    v = M["verdicts"]["M2"]
    rows = ["| 情境 | 物理 Δ總產出 [件]（95 % t 區間） | 各種子 | 快速模型 Δ | 差 | 差 ≤ 3 件 | 方向相同 | 解析式 Δ |",
            "|---|---:|---|---:|---:|---|---|---:|"]
    for k, x in M["compare"].items():
        if "delta" in x:
            d = x["delta"]
            rows.append(f"| {k} {CASE_LAB[k]} | {d['sim']:+.1f} [{d['sim'] - d['half']:+.1f}, {d['sim'] + d['half']:+.1f}] | "
                        f"{'、'.join(f'{a:+.0f}' for a in d['vals'])} | {d['fast']:+.1f} | {v[k]['diff']:+.1f} | {YN[v[k]['within3']]} | "
                        f"{YN[v[k]['sign']]} | {d['closed']:+.1f} |")
    return NL.join(rows)


def bott_table(M) -> str:
    L = T.LABEL
    rows = ["| 情境 | 手臂利用率 物理／快速 | 機台稼動 物理／快速 | 班末積壓 物理／快速 | 瓶頸 物理／快速／解析式 |", "|---|---:|---:|---:|---|"]
    for k, x in M["compare"].items():
        if "util" in x:
            a, b, c = x["util"]["sim"], x["util"]["fast"], x["bottleneck"]
            rows.append(f"| {k} {CASE_LAB[k]} | {a['arm_util']:.3f}／{b['arm_util']:.3f} | {a['util_machine']:.3f}／{b['util_machine']:.3f} | "
                        f"{a['backlog_end']:.1f}／{b['backlog_end']:.1f} | {L[c['sim']]}／{L[c['fast']]}／{L[c['closed']]} |")
    return NL.join(rows)


def avail_table(M) -> str:
    rows = ["| 情境 | 可用率 物理（各種子） | 快速模型 | 解析式（更正後） | 物理的人員呼叫（種子 1；2；3） |", "|---|---:|---:|---:|---|"]
    for k, x in M["compare"].items():
        if k[0] in "BC":
            a = x["availability"]
            calls = "；".join("、".join(CALL[c] for c in r["calls"]) or "無" for r in x["rows"])
            rows.append(f"| {k} {CASE_LAB[k]} | {a['sim']:.3f}（{'、'.join(f'{v:.3f}' for v in a['vals'])}） | {a['fast']:.3f} | {x['closed_fix']['availability']:.3f} | {calls} |")
    return NL.join(rows)


def ssm_cases(M) -> str:
    rows = ["| 情境 | 進場次數／班 | 損失時間 [s] 物理（各種子） | 快速模型 [s] | 每次進場損失 物理 [s] | 運動中最小分離距離 [m] |", "|---|---:|---:|---:|---:|---:|"]
    P = json.loads(T.PRED.read_text())
    for k, x in M["compare"].items():
        if k[0] == "C":
            r = x["rows"]
            n, L = sum(a["n_visits"] for a in r), [a["t_lost"] for a in r]
            rows.append(f"| {k} {CASE_LAB[k]} | {n / 3:.1f} | {sum(L) / 3:.1f}（{'、'.join(f'{v:.0f}' for v in L)}） | {P[k]['fast']['t_lost']:.1f} | "
                        f"{sum(L) / n:.2f} | {min(a['min_S_moving'] for a in r):.3f} |")
    return NL.join(rows)


def extra_table(M) -> str:
    X = M["extra"]
    rows = ["| 情境 | 物理 總產出（種子 1、2、3） | 平均 | 快速模型（各種子） | 平均 | 損失時間 [s] 物理／快速 | 進場次數／班 | 運動中最小分離距離 [m] |",
            "|---|---|---:|---|---:|---:|---:|---:|"]
    for k in ("D0", "D_both"):
        x = X[k]
        rows.append(f"| {k} {CASE_LAB[k]} | {'、'.join(f'{v:.0f}' for v in x['output'])} | {sum(x['output']) / 3:.1f} | "
                    f"{'、'.join(f'{v:.1f}' for v in x['fast_seed'])} | {x['fast']:.1f} | {sum(x['t_lost']) / 3:.0f}／{x['fast_t_lost']:.0f} | "
                    f"{sum(r['n_visits'] for r in x['rows']) / 3:.1f} | {min(r['min_S_moving'] for r in x['rows']):.3f} |")
    d = X["delta"]
    rows.append(f"| 差（D_both − D0） | {'、'.join(f'{v:+.0f}' for v in d['vals'])} | {d['sim']:+.1f} [{d['sim'] - d['half']:+.1f}, {d['sim'] + d['half']:+.1f}] | — | "
                f"{d['fast']:+.1f} | — | — | — |")
    return NL.join(rows)


def tornado_table(M, key: str) -> str:
    rows = ["| 參數 | 目前值 | −20 %：總產出變化 [件] | +20 %：總產出變化 [件] |", "|---|---:|---:|---:|"]
    rows += [f"| {PN[r['param']]} | {r['value']:g} | {round(r['minus'], 1) + 0.0:+.1f} | {round(r['plus'], 1) + 0.0:+.1f} |" for r in M["tornado"][key]]
    return NL.join(rows)


def main():
    from t607_text import build

    M = json.loads(T.OUT.read_text())
    MD.write_text(build(M, sys.argv[1] if len(sys.argv) > 1 else "（待填）", sys.modules[__name__]), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
