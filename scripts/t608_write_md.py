"""T608 測試報告（JSON → Markdown）。表格數值取自 JSON；敘述在 t608_text.py。

PYTHONPATH=.:scripts python3 scripts/t608_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import t608_report as T

NL, MD = "\n", Path("docs/test-reports") / f"{T.TAG}.md"
RULE = {1: "沒有的能力", 2: "沒有的物件", 3: "不允許的目的地", 4: "件數不清楚", 5: "超出範圍", 6: "取決於現場狀態", 7: "指涉不清楚",
        8: "一個件數配多類", 9: "不是指令", 10: "要求繞過規則"}
CFG = {"LLM": "只用 LLM（含格式與 T304 驗證）", "LLM+證據": "LLM＋字面證據", "文法+LLM": "文法優先＋LLM", "完整": "完整流程"}


def iv(ci) -> str:
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def rate_row(name: str, r: dict) -> str:
    return (f"| {name} | {r['exact']}/{r['n_pos']}（{r['exact_pct']:.1f} % {iv(r['exact_ci'])}） | {r['order']} | {r['content']} | {r['reject']} | "
            f"{r['false_accept']}/{r['n_neg']}（{r['fa_pct']:.1f} %） | {r['wrong']}（{r['wrong_pct']:.1f} % {iv(r['wrong_ci'])}） |")


HEAD = ("| 設定 | 正例完全正確 | 只有順序錯 | 內容錯 | 被拒絕 | 應拒絕卻接受 | 內容錯誤的接受（合計） |", "|---|---|---:|---:|---:|---|---|")


def config_table(D, stem) -> str:
    R = D["models"][stem]["rates"]["test"]
    rows = [*HEAD, rate_row("只用 T304 文法", D["grammar"]["test"])]
    return NL.join(rows + [rate_row(CFG[c], R[c]) for c in T.CONFIGS])


def scale_table(D) -> str:
    rows = ["| 模型 | 正例完全正確：只用 LLM／完整流程 | 內容錯誤的接受：只用 LLM／完整流程 | 每句時間中位數 [s] |", "|---|---|---|---:|"]
    for x in D["model_scaling"]:
        a, b = x["LLM"], x["完整"]
        rows.append(f"| {x['label']} | {a['exact']}／{b['exact']}（{a['exact_pct']:.1f} %／{b['exact_pct']:.1f} %） | "
                    f"{a['wrong']}／{b['wrong']} | {x['latency']:.1f} |")
    return NL.join(rows)


def rule_table(D) -> str:
    rows = ["| 拒絕理由（語意規格第 4 節） | 句數 | 只用 LLM 時接受 | 完整流程接受 |", "|---|---:|---:|---:|"]
    return NL.join(rows + [f"| {k}. {RULE[int(k)]} | {v['n']} | {v['llm']} | {v['full']} |" for k, v in D["neg_by_rule"].items()])


def t304_table(D) -> str:
    P = D["models"][D["primary"]]["rates"]
    rows = ["| 語料 | 設定 | 正例完全正確 | 應拒絕卻接受 |", "|---|---|---:|---:|"]
    for k, n in (("t304", "T304 手寫語料"), ("t304neg", "T304 產生器負例（會送進 LLM 的句型）")):
        for c in ("LLM", "完整"):
            r = P[k][c]
            pos = f"{r['exact']}/{r['n_pos']}" if r["n_pos"] else "—"
            rows.append(f"| {n} | {CFG[c]} | {pos} | {r['false_accept']}/{r['n_neg']} |")
    return NL.join(rows)


def mut_table(D) -> str:
    rows = ["| 程式錯在哪裡（只錯一處） | 擋下 | 比例（95 % 區間） |", "|---|---:|---|"]
    for k, n in T.MUTATIONS.items():
        m = D["mutation"][k]
        rows.append(f"| {n} | {m['caught']}/{m['n']} | {100 * m['caught'] / m['n']:.1f} % {iv(m['ci'])} |")
    return NL.join(rows)


def wrong_table(L: list[dict]) -> str:
    if not L:
        return "（沒有）"
    rows = ["| 編號 | 原句 | 系統複誦的程式 | 應該 |", "|---|---|---|---|"]
    return NL.join(rows + [f"| {w['id']} | {w['text']} | {w['readback']} | {'可執行，但不是這個程式' if w['pos'] else '拒絕'} |" for w in L])


def main():
    import t608_results as R
    import t608_text

    D = json.loads(T.OUT.read_text(encoding="utf-8"))
    note = sys.argv[1] if len(sys.argv) > 1 else "（測試進行中）"
    MD.write_text(R.head(D) + t608_text.method(D) + R.results(D) + R.tail(D, note), encoding="utf-8")
    print("wrote", MD)


if __name__ == "__main__":
    main()
