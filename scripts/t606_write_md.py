"""T606 測試報告（JSON → Markdown）。表格數值由 JSON 產生；敘述在 t606_text.py。

PYTHONPATH=.:scripts python3 scripts/t606_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import t606_report as T

NL, MD = "\n", Path("docs/test-reports") / f"{T.TAG}.md"
POL = {"ssm": "ssm（不分方向）", "tight": "ssm＋不重複計入反應位移", "dir": "**dir**", "dirn": "dirn（字面做法）", "dirc": "dirc（dir＋等待姿態）",
       "none": "none（不減速）"}
HU = {"chase": "追趕最近點", "line": "直衝基座", "still": "站著不動"}
ST = {"pallet": "棧板", "belt": "輸送帶", "binA": "料箱 A", "binB": "料箱 B", "machine": "機台"}
SC = {"A_visit": "共用工作點 A", "B_visit": "共用工作點 B", "near": "相鄰工位", "pass": "路過"}
KD = {"binA": "料箱 A", "binB": "料箱 B", "pallet": "棧板", "intervene": "介入"}


def ci(d: dict, f: str = ".1f") -> str:
    return f"{d['mean']:+{f}} [{d['lo']:+{f}}, {d['hi']:+{f}}]"


def kin_table(M) -> str:
    s = M["kin"]["summary"]
    rows = ["| 策略 | 人員 | 手臂有動的例數 | 運動中最小分離距離 [m] | 1 % 分位 | 中位數 | 低於 C | 接觸 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for p in T.POL_KIN:
        for h in T.HUMANS:
            x = s[f"{p}_{h}"]
            rows.append(f"| {POL[p]} | {HU[h]} | {x['n_moved']:,} | {x['min']:.3f} | {x['q01']:.3f} | {x['median']:.3f} | "
                        f"{x['n_below_C']:,}（{100 * x['n_below_C'] / x['n_moved']:.1f} %） | {x['n_contact']:,} |")
    return NL.join(rows)


def still_table(M) -> str:
    s = M["kin"]["summary"]
    rows = ["| 策略 | 有降速的例數 | 不減速時間 [s] | ssm [s] | 本策略 [s] | 損失時間／ssm 的損失 | 比 ssm 慢的例數 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for p in ("tight", "dir", "dirn"):
        x = s[f"still_time_{p}"]
        rows.append(f"| {POL[p]} | {x['n_slowed']:,}/{x['n']:,} | {x['T_nom']:.2f} | {x['T_ssm']:.2f} | {x['T_pol']:.2f} | "
                    f"{100 * x['loss_ratio']:.1f} % | {x['n_slower']} |")
    return NL.join(rows)


def bench_table(M) -> str:
    V = M["bench"]["visits"]
    rows = ["| 情境 | ssm 損失 [s] | dir 損失 [s] | dir − ssm（4 個相位）[s] | 運動中最小分離距離 ssm／dir／dirn [m] |", "|---|---:|---:|---|---:|"]
    for sc in T.SCEN:
        a, b, d, n = (V[f"{sc}_{p}"] for p in ("ssm", "dir", "dir-ssm", "dirn"))
        rows.append(f"| {SC[sc]} | {a['mean']:.2f} ± {a['sd']:.2f} | {b['mean']:.2f} ± {b['sd']:.2f} | {d['mean']:+.2f}（"
                    + "、".join(f"{v:+.2f}" for v in d["vals"]) + f"） | {a['min_S_moving']:.3f}／{b['min_S_moving']:.3f}／{n['min_S_moving']:.3f} |")
    return NL.join(rows)


def intrude_table(M) -> str:
    I = M["bench"]["intrude"]
    rows = ["| 策略 | " + " | ".join(f"v_h = {v} m/s" for v in T.V_LIST) + " | 低於 C | 接觸回合 |", "|---|" + "---:|" * 5]
    for p in ("ssm", "dir", "dirn"):
        X = [I[f"{p}_{v}"] for v in T.V_LIST]
        rows.append(f"| {POL[p]}{'（T306a）' if p == 'ssm' else ''} | " + " | ".join(f"{x['min']:.3f}" for x in X)
                    + f" | {sum(x['n_below_C'] for x in X)}/{sum(x['n'] for x in X)} | {sum(x['n_contact'] for x in X)} |")
    return NL.join(rows)


def vlim_table(M) -> str:
    v = M["table"]["vlim"]
    rows = ["| 分離距離 S [m] | " + " | ".join(f"{s:g}" for s in v["S"]) + " |", "|---|" + "---:|" * len(v["S"])]
    for k, nm in (("iso", "不分方向（T306a）"), ("dir_1.0", "方向性：正對人員"), ("dir_0.0", "方向性：切向"), ("dir_-1.0", "方向性：正離人員")):
        rows.append(f"| {nm} | " + " | ".join("不受限" if x > 5.9 else f"{x:.2f}" for x in v[k]) + " |")
    return NL.join(rows)


def geo_table(M) -> str:
    B, S0 = M["table"]["S"], M["S0"]
    po = list(next(iter(B.values())))
    rows = ["| 人員站位 | 肩部外殼（與姿態無關） | " + " | ".join(po) + " |", "|---|" + "---:|" * (len(po) + 1)]
    for s in B:
        f = lambda x: f"**{x:.2f}**" if x < S0 else f"{x:.2f}"  # noqa: E731
        rows.append(f"| {ST[s]} | {'**' if B[s][po[0]]['L1'] < S0 else ''}{B[s][po[0]]['L1']:.3f}{'**' if B[s][po[0]]['L1'] < S0 else ''} | "
                    + " | ".join(f(B[s][p]["L2+"]) for p in po) + " |")
    return NL.join(rows)


def sens_table(M) -> str:
    t = M["table"]
    rows = ["| 參數 | S₀ [m] | " + " | ".join(f"S = {s:g} m" for s in t["vlim"]["S"]) + " |", "|---|" + "---:|" * (1 + len(t["vlim"]["S"]))]
    for k, x in t["sens"].items():
        rows.append(f"| {k} | {x['S0']:.3f} | " + " | ".join(f"{v:.2f}" for v in x["v"]) + " |")
    return NL.join(rows)


def runs(M) -> dict:
    return {(r["cond"], r["seed"]): r for r in M["cells"]["runs"]}


def cell_table(M) -> str:
    R = runs(M)
    rows = ["| 種子 | 條件 | 成品 | 分類 | 總產出 | 人員走入次數 | 損失時間 [s] | 其中 S < S₀ | 其中連肩部都 < S₀ | 運動中最小分離距離 [m] | 退到等待姿態次數 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in sorted({k[1] for k in R}):
        for c in ("ssm", "dir", "dirc", "none"):
            r = R.get((c, s))
            if r:
                rows.append(f"| {s} | {c} | {r['finished']} | {r['sorted']} | {r['output']} | {sum(r['n_entries'].values())} | {r['t_lost']:.1f} | {r['t_lost_S0']:.1f} | "
                            f"{r['t_lost_L1']:.1f} | {r['min_S_moving']:.3f} | {r['n_clear'] if c == 'dirc' else '—'} |")
    return NL.join(rows)


def pair_table(M) -> str:
    P = M["cells"]["pairs"]
    rows = ["| 比較（同種子配對） | 種子數 | 損失時間 [s] | 每次走入的損失 [s] | 總產出 [件] | 成品 [件] | 分類 [件] |", "|---|---:|---|---|---|---|---|"]
    for k, nm in (("dir-ssm", "**dir − ssm**（P1）"), ("dirc-dir", "**dirc − dir**（P2）"), ("dirc-ssm", "dirc − ssm"), ("ssm-none", "ssm − none"),
                  ("dir-none", "dir − none"), ("dirc-none", "dirc − none")):
        if k in P:
            x = P[k]
            rows.append(f"| {nm} | {len(x['seeds'])} | {ci(x['t_lost'])} | {ci(x['t_lost_per_entry'], '.2f') if 't_lost_per_entry' in x else '—'} | "
                        f"{ci(x['output'])} | {ci(x['finished'])} | {ci(x['sorted'])} |")
    return NL.join(rows)


def kind_table(M) -> str:
    R = runs(M)
    rows = ["| 人員作業 | " + " | ".join(f"{c}：次數／每次損失 [s]" for c in ("ssm", "dir", "dirc")) + " | dir 的損失中 S < S₀ 的比例 | 靜止或運動中最小距離 ssm／dirc [m] |",
            "|---|" + "---:|" * 5]
    for k, nm in KD.items():
        c_, mm = [], {}
        for c in ("ssm", "dir", "dirc"):
            X = [r["by_kind"][k] for (cc, _), r in R.items() if cc == c and k in r["by_kind"]]
            n, t = sum(x["n"] for x in X), sum(x["t_lost"] for x in X)
            c_.append(f"{n}／{t / n:.2f}" if n else "0／—")
            mm[c] = (min((v for x in X for v in x["min_S"]), default=np.nan), sum(x["t_lost_S0"] for x in X), t)
        rows.append(f"| {nm} | " + " | ".join(c_) + f" | {100 * mm['dir'][1] / max(mm['dir'][2], 1e-9):.0f} % | {mm['ssm'][0]:.3f}／{mm['dirc'][0]:.3f} |")
    return NL.join(rows)


def over_rows(M) -> list:
    return [(r["cond"], r["seed"], kind, e) for r in M["cells"]["runs"] for kind in ("over_T", "over_S") for e in r[kind]]


if __name__ == "__main__":
    import t606_text

    M = json.loads(T.OUT.read_text())
    MD.write_text(t606_text.build(M, sys.modules[__name__], sys.argv[1] if len(sys.argv) > 1 else "（測試結果待填）"), encoding="utf-8")
    print(MD, len(MD.read_text().splitlines()))
