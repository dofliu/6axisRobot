"""T608 報告的摘要與結果章節（§5–§9，由 t608_write_md.py 呼叫）；數值取自 JSON。"""

from __future__ import annotations

from pathlib import Path

import t608_report as T
import t608_write_md as W

DEMO = Path("data/t608_demo.json")


def ok(b: bool) -> str:
    return "成立" if b else "**不成立**"


def p_txt(p: float) -> str:
    return f"p = {p:.2g}" if p >= 1e-4 else f"p = {p:.1e}"


def head(D: dict) -> str:
    tag, V, X = T.TAG, D["verdict"], D["exec"]
    P = D["models"][D["primary"]]
    f, raw, g = P["rates"]["test"]["完整"], P["rates"]["test"]["LLM"], D["grammar"]["test"]
    return f"""# T608 LLM 高階指令前端

日期：2026-12-31（台北 14:37 排程，開發執行）｜相依：[T304](2026-12-07_T304.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **自由語句現在可以用，但前提是保留固定規則的檢查與操作員確認。** 主要模型是在本機 CPU 執行的 9B 開放權重模型。
>
> * 接受範圍：{f['n_pos']} 句可執行的自由語句，完全正確 {f['exact']} 句（{f['exact_pct']:.1f} %）；T304 文法只能讀懂 {g['exact']} 句。
> * 安全：只用 LLM 時有 {raw['wrong']} 句接受了內容錯誤的程式（{raw['wrong_pct']:.1f} %）；加上字面證據檢查後剩 {f['wrong']} 句（{f['wrong_pct']:.1f} %，95 % 區間 {W.iv(f['wrong_ci'])}）。
> * 執行：{X['ran']} 句可行的語句送進工作站模擬，{X['success']} 句完成，{X['intent_ok']} 句的最後擺放結果與原意相同；{X['plan_rejected']} 句因庫存或容量不足在手臂移動前拒絕。
> * 事先提交的判準：{'、'.join(f'{k} {ok(v)}' for k, v in V.items())}。
> * 語句由 AI 撰寫與標註，不是真人語料；雲端 Claude 尚未測試（沒有 API 金鑰），列為 T608b。

"""


def results(D: dict) -> str:
    tag, X = T.TAG, D["exec"]
    P = D["models"][D["primary"]]
    R, f = P["rates"]["test"], P["rates"]["test"]["完整"]
    raw, g, vg, gt = R["LLM"], D["grammar"]["test"], D["vs_grammar"], P["gate"]
    lost = P["issues_pos_lost"]
    zh, en = D["by_lang"]["zh"], D["by_lang"]["en"]
    return f"""## 5. 結果

### 5.1 自由語句（測試集 {D['sets']['test']['n']} 句，主要模型）

{W.config_table(D, D['primary'])}

![轉換結果與錯誤接受](../media/{tag}_outcome.png)

* **接受範圍**：完整流程比只用文法多讀懂 {f['exact'] - g['exact']} 句（配對差 {100 * -vg['diff_ci']['diff']:.1f} 個百分點，95 % 區間 [{100 * -vg['diff_ci']['hi']:.1f}, {100 * -vg['diff_ci']['lo']:.1f}]，McNemar {p_txt(vg['p'])}）。
  中文 {zh['exact']}/{zh['n_pos']} 句、英文 {en['exact']}/{en['n_pos']} 句完全正確。
* **內容錯誤的接受**：只用 LLM 時 {raw['wrong']} 句（{raw['content']} 句可執行但程式不對、{raw['false_accept']} 句應該拒絕），完整流程 {f['wrong']} 句。
  配對比較：檢查擋下 {gt['wrong']['a_only']} 句、沒有新增 {'錯誤' if gt['wrong']['b_only'] == 0 else ''}（McNemar {p_txt(gt['wrong']['p'])}）。
* **代價**：字面檢查誤擋 {len(lost)} 句原本正確的程式（{100 * len(lost) / f['n_pos']:.1f} %）。操作員換個說法即可，不會做錯事。
* 只用 LLM 時內容錯誤的 {raw['wrong']} 句中，有 {D['would_run']['LLM']} 句連庫存檢查也擋不住，在標稱庫存下手臂會真的去做；完整流程剩 {D['would_run']['完整']} 句。

完整流程仍然接受的錯誤：

{W.wrong_table(D['wrong_full'])}

只有順序錯的 {len(D['order_full'])} 句（任務都對，階段劃分或先後不同）：

{W.wrong_table(D['order_full'])}

### 5.2 拒絕理由

{W.rule_table(D)}

### 5.3 字面檢查的能力與盲點

把 {D['mutation']['n']} 句測試語句的正確程式各改錯一處，看字面檢查能不能發現。這個測試不需要 LLM。

{W.mut_table(D)}

![變異測試](../media/{tag}_mutation.png)

正確程式被誤擋 {len(D['mutation']['false_alarm'])}/{D['mutation']['n']} 句。

### 5.4 T304 語料

{W.t304_table(D)}

### 5.5 模型大小

同一半測試集（可執行 60 句、應拒絕 60 句）：

{W.scale_table(D)}

![模型大小](../media/{tag}_models.png)

### 5.6 工作站執行

測試集 {X['n']} 句可執行的語句全部送進流程；流程接受的程式交給 T304 工作站（種子輪流取 1–12，料盤 3 件胚料，加工 15 s，numpy {X['numpy']}）。確認步驟一律自動同意，所以錯誤的程式也會執行。

| 結果 | 句數 |
|---|---:|
| 前端拒絕（手臂不動） | {X['front_rejected']} |
| 庫存或容量不足，移動前拒絕（{'、'.join(f'{k} {v}' for k, v in sorted(X['plan_codes'].items()))}） | {X['plan_rejected']}（手臂技能數 {X['skills_rejected']}） |
| 執行 | {X['ran']} |
| 　完成 | {X['success']} |
| 　最後擺放與原意相同 | {X['intent_ok']} |

執行的班次共 {X['skills']} 個技能，完工時間 {X['makespan'][0]:.1f}–{X['makespan'][1]:.1f} s，沒提到的物件被碰動 {X['disturbed']} 件。
"""
