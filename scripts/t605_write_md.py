"""T605 測試報告（JSON → Markdown）。表格數值由 JSON 產生；敘述在 t605_text.py。

PYTHONPATH=.:scripts python3 scripts/t605_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import numpy as np
import t605_report as R

from sixaxis import learndetect as L
from sixaxis.stats import wilson

NL, MD = "\n", R.DATA.parent / f"{R.TAG}.md"
KN = {"grasp": "抓取失敗", "slip": "滑落", "collision": "碰撞"}
DN = {"t208b": "門檻法，T208b 原值", "tuned": "門檻法，重新調整", "phase": "門檻法，分階段", "drive": "驅動器出力規則 †",
      "lr_A": "邏輯迴歸", "gbt_A": "梯度提升樹", "cnn_A": "1D-CNN", "lr_B": "邏輯迴歸 †", "gbt_B": "梯度提升樹 †", "cnn_B": "1D-CNN †"}
PN = {"scripted": "腳本", "sac_place_demo_s1": "RL"}
FN = {"none": "標稱", "perception": "感知偏差", "slip": "夾持力下降", "bump": "放置後碰移", "obstacle": "未建模障礙物", "torque": "力矩降額"}


def pct(k: int, n: int, ci: bool = True) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} %" + (f" [{100 * lo:.1f}, {100 * hi:.1f}]" if ci else "")


def dpp(d: dict) -> str:
    return f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"


def judge(M: dict, base: str, k: str, lab: str | None = None) -> dict:
    """判準 P1／P2（信賴水準 1 − 0.05/3）。"""
    r = M["test"]["test"][k][lab or M["test"]["primary"] + "_A"]["vs"][base]["adj"]
    t, f = r["tpr"], r["fpr"]
    better = t["lo"] > 0 and f["hi"] <= 0.02
    same = not better and t["lo"] >= -0.02 and f["hi"] <= 0.02
    return {"better": better, "same": same, "worse": t["hi"] < 0, "tpr": t, "fpr": f,
            "word": "較好" if better else "相當" if same else "較差" if t["hi"] < 0 else "無法判定"}


def adopt(M: dict, k: str) -> dict:
    """採用規則：P1、P3 成立，且沒看過的故障（事件 ≥ 20）命中率點估計都不低於 T208b。"""
    G = M["test"]["general"]
    lofo = {t.split("|")[1]: (g[k]["t208b"], g[k]["reduced"]) for t, g in G.items() if t.startswith("lofo") and g[k]["t208b"]["n_event"] >= 20}
    bad = [f for f, (a, b) in lofo.items() if b["tpr"] < a["tpr"]]
    p1, p3 = judge(M, "t208b", k)["better"], judge(M, "tuned", k)["better"]
    return {"P1": p1, "P3": p3, "lofo_n": len(lofo), "lofo_bad": bad, "ok": p1 and p3 and not bad}


def data_table(sets: dict) -> str:
    rows = ["| 資料 | 回合 | 控制步 | 抓取失敗 | 滑落 | 碰撞 |", "|---|---:|---:|---:|---:|---:|"]
    for n, e in sets.items():
        rows.append(f"| {n} | {e['n_ep']:,} | {e['n_step']:,} | " + " | ".join(str(e["events"][k]) for k in L.KINDS) + " |")
    return NL.join(rows)


def cv_table(M: dict) -> str:
    c = M["cv"]
    rows = ["| 偵測器 | " + " | ".join(f"{KN[k]}：pAUC／命中率" for k in L.KINDS) + " | 5 折訓練合計 [核·秒] |", "|---|" + "---:|" * 4]
    for n in ("t208b", "tuned", "phase", "drive"):
        q = [c["rules"][k].get(n) for k in L.KINDS]
        rows.append(f"| {DN[n]} | " + " | ".join("—" if x is None else f"{x['pauc']:.3f}／{100 * x['tpr']:.1f} %" for x in q) + " | — |")
    for n, r in c["models"].items():
        rows.append(f"| {DN[n]} | " + " | ".join(f"{r[k]['pauc']:.3f}／{100 * r[k]['tpr']:.1f} %" for k in L.KINDS) + f" | {r['cpu_s']:.0f} |")
    return NL.join(rows)


def main_table(M: dict, k: str, st: str = "test") -> str:
    T = M["test"][st][k]
    rows = ["| 偵測器 | 命中／事件 | 命中率 [95 %] | 誤報（過早＋無事件）／回合 | 誤報率 [95 %] | pAUC | 延遲中位／p95 [ms] | 各訓練種子的命中率／誤報率 [%] |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
    for n in ("t208b", "tuned", "phase", "drive", "lr_A", "gbt_A", "cnn_A", "lr_B", "gbt_B", "cnn_B"):
        if n not in T:
            continue
        r = T[n]
        d = r["delay"]
        s = r.get("seeds", [])
        sd = "—" if len(s) < 2 else (f"{np.mean([100 * x['tpr'] for x in s]):.1f} ± {np.std([100 * x['tpr'] for x in s], ddof=1):.1f}／"
                                     f"{np.mean([100 * x['fpr'] for x in s]):.1f} ± {np.std([100 * x['fpr'] for x in s], ddof=1):.1f}")
        b = "**" if n == M["test"]["primary"] + "_A" else ""
        rows.append(f"| {b}{DN[n]}{b} | {r['hit']}/{r['n_event']} | {pct(r['hit'], r['n_event'])} | {r['n_early']}＋{r['n_noevent']}／{r['n']:,} | "
                    f"{pct(r['false'], r['n'])} | {r['pauc']:.3f} | {'—' if d is None else format(1e3 * d['med'], '.0f') + '／' + format(1e3 * d['p95'], '.0f')} | {sd} |")
    return NL.join(rows)


def judge_table(M: dict) -> str:
    rows = ["| 類別 | 對照 | 命中率差 [百分點] | 誤報率差 [百分點] | 只有學習式命中／只有對照命中 | 判定 |", "|---|---|---:|---:|---:|---|"]
    for k in L.KINDS:
        for b in ("t208b", "tuned"):
            j = judge(M, b, k)
            v = M["test"]["test"][k][M["test"]["primary"] + "_A"]["vs"][b]
            rows.append(f"| {KN[k]} | {DN[b]} | {dpp(j['tpr'])} | {dpp(j['fpr'])} | {v['n01']}／{v['n10']} | {j['word']} |")
    return NL.join(rows)


def policy_table(M: dict) -> str:
    p = M["test"]["primary"] + "_A"
    rows = ["| 類別 | 策略 | 事件 | T208b：命中率／誤報率 | 重新調整：命中率／誤報率 | 學習式：命中率／誤報率 |", "|---|---|---:|---:|---:|---:|"]
    for k in L.KINDS:
        for q in PN:
            T = M["test"]["test"][k]
            r = [T[n]["policy"][q] for n in ("t208b", "tuned", p)]
            rows.append(f"| {KN[k]} | {PN[q]} | {r[0]['n_event']} | " + " | ".join(f"{100 * x['tpr']:.1f} %／{100 * x['fpr']:.1f} %" for x in r) + " |")
    return NL.join(rows)


def slip_table(M: dict) -> str:
    """滑落依任務結果與故障拆開。"""
    p = M["test"]["primary"]
    T = M["test"]["test"]["slip"]
    cols = ("t208b", "tuned", f"{p}_A", "drive", f"{p}_B")
    rows = ["| 滑落事件 | 事件數 | " + " | ".join(DN[c] for c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for key, nm in (("failed", "回合最後失敗"), ("benign", "回合仍然成功（良性位移）")):
        rows.append(f"| {nm} | {T['t208b'][key]['n_event']} | " + " | ".join(f"{T[c][key]['hit']}（{100 * T[c][key]['tpr']:.1f} %）" for c in cols) + " |")
    for q in PN:
        for f in FN:
            c0 = T["t208b"]["fault"][f"{q}|{f}"]
            if c0["n_event"] >= 5:
                rows.append(f"| {PN[q]}，{FN[f]} | {c0['n_event']} | " + " | ".join(str(T[c]["fault"][f"{q}|{f}"]["hit"]) for c in cols) + " |")
    return NL.join(rows)


def false_table(M: dict) -> str:
    """誤報回合數依條件（滑落與碰撞）。"""
    p = M["test"]["primary"] + "_A"
    rows = ["| 條件（200 回合） | 滑落誤報：T208b → 重新調整 → 學習式 | 碰撞誤報：T208b → 重新調整 → 學習式 |", "|---|---:|---:|"]
    for q in PN:
        for f in FN:
            r = [[M["test"]["test"][k][n]["fault"][f"{q}|{f}"]["false"] for n in ("t208b", "tuned", p)] for k in ("slip", "collision")]
            rows.append(f"| {PN[q]}，{FN[f]} | " + " | ".join(" → ".join(map(str, x)) for x in r) + " |")
    return NL.join(rows)


def general_table(M: dict) -> str:
    G, S, p = M["test"]["general"], M["test"]["shift"], M["test"]["primary"] + "_A"
    rows = ["| 測試條件 | 類別 | 事件 | T208b：命中率／誤報率 | 學習式，完整訓練集 | 學習式，縮減訓練集 | 縮減 − T208b 的命中率差 [百分點，95 %] |", "|---|---|---:|---:|---:|---:|---:|"]

    def cell(x):
        return "—" if x is None else f"{100 * x['tpr']:.1f} %／{100 * x['fpr']:.1f} %"

    for t, g in G.items():
        a, v = t.split("|")
        nm = f"沒看過「{FN[v]}」（400 回合）" if a == "lofo" else f"只用{PN[v]}訓練，測{'RL' if v == 'scripted' else '腳本'}（1,200 回合）"
        for k in L.KINDS:
            if g[k]["t208b"]["n_event"] >= 20:
                rows.append(f"| {nm} | {KN[k]} | {g[k]['t208b']['n_event']} | {cell(g[k]['t208b'])} | {cell(g[k]['full'])} | {cell(g[k]['reduced'])} | {dpp(g[k]['reduced']['vs']['t208b']['tpr'])} |")
    for k in L.KINDS:
        if S[k]["t208b"]["n_event"] >= 20:
            rows.append(f"| 修正後的模型，腳本（1,200 回合） | {KN[k]} | {S[k]['t208b']['n_event']} | {cell(S[k]['t208b'])} | {cell(S[k][p])} | — | 完整 − T208b：{dpp(S[k][p]['vs']['t208b']['tpr'])} |")
    return NL.join(rows)


def importance_table(M: dict) -> str:
    im = M["test"]["importance"]
    rows = ["| 特徵群組 | " + " | ".join(f"{KN[k]}（{f}）" for f in "AB" for k in L.KINDS) + " |", "|---|" + "---:|" * 6]
    for g in L.GROUPS:
        c = []
        for f in "AB":
            d = im[f]["drop"].get(g)
            c += ["—" if d is None else f"{np.mean(d[k]):.3f}" for k in L.KINDS]
        rows.append(f"| {g} | " + " | ".join(c) + " |")
    rows.append("| （不打亂時的 pAUC） | " + " | ".join(f"{im[f]['base'][k]:.3f}" for f in "AB" for k in L.KINDS) + " |")
    return NL.join(rows)


def main() -> None:
    from t605_text import body

    p = R.DATA / f"{R.TAG}.json"
    if len(sys.argv) > 1:
        R.save(pytest=sys.argv[1])
    M = json.loads(p.read_text())
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
