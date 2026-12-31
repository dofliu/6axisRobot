"""T608 報告的摘要與結果章節（§5–§9，由 t608_write_md.py 呼叫）；數值取自 JSON。"""

from __future__ import annotations

import json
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
    tn, fx = P["rates"]["t304neg"]["完整"], D["fixed"]
    return f"""# T608a LLM 高階指令前端（本機模型）

日期：2026-12-31（台北 14:37 排程，開發執行）｜相依：[T304](2026-12-07_T304.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **自由語句現在可以用，但必須保留固定規則的檢查與操作員確認。** 主要模型是在本機 CPU 執行的 9B 開放權重模型。
>
> * 接受範圍：{f['n_pos']} 句可執行的自由語句，完全正確 {f['exact']} 句（{f['exact_pct']:.1f} %）；T304 文法只能讀懂 {g['exact']} 句。
> * 安全：只用 LLM 時有 {raw['wrong']} 句接受了內容錯誤的程式（{raw['wrong_pct']:.1f} %）；完整流程（文法優先＋字面證據檢查）剩 {f['wrong']} 句（{f['wrong_pct']:.1f} %，95 % 區間 {W.iv(f['wrong_ci'])}）。
> * **這個零錯誤不能推廣**：另一批 {tn['n_neg']} 句、由 T304 產生器寫成的長句負例，事先提交的設定仍誤接受 {tn['false_accept']} 句，所以判準 L4 不成立。
>   原因是文法已經指出問題（例如沒給件數），卻讓 LLM 重新判斷。改成文法的明確拒絕一律算數後，同一批剩 {fx['t304neg']['false_accept']} 句，但新產生的 {fx['fresh']['n_neg']} 句驗證仍有 {fx['fresh']['false_accept']} 句誤接受。這是看到結果後才改的，也沒有完全解決。
> * 執行：{X['ran']} 句可行的語句送進工作站模擬，{X['success']} 句完成，{X['intent_ok']} 句的最後擺放結果與原意相同；{X['plan_rejected']} 句因庫存、容量不足或物件被擋住，在手臂移動前拒絕。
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
  這批句子刻意不照文法寫，文法讀懂 {g['exact']} 句是預期結果，不代表文法有問題。
  中文 {zh['exact']}/{zh['n_pos']} 句、英文 {en['exact']}/{en['n_pos']} 句完全正確。
* **內容錯誤的接受**：只用 LLM 時 {raw['wrong']} 句（{raw['content']} 句可執行但程式不對、{raw['false_accept']} 句應該拒絕），完整流程 {f['wrong']} 句。
  同一批句子配對比較：{gt['wrong']['a_only']} 句只有在沒有檢查時才會錯，{gt['wrong']['b_only']} 句相反（McNemar {p_txt(gt['wrong']['p'])}）。
  只加字面檢查、不用文法優先時還剩 {R['LLM+證據']['wrong']} 句（「green cube」這種顏色與形狀配錯的物件，由文法擋下），所以兩道檢查都要保留。
* **代價**：字面檢查誤擋 {len(lost)} 句原本正確的程式（{100 * len(lost) / f['n_pos']:.1f} %）。操作員換個說法即可，不會做錯事。
* 只用 LLM 時內容錯誤的 {raw['wrong']} 句中，有 {D['would_run']['LLM']} 句連庫存檢查也擋不住，在標稱庫存下手臂會真的去做；完整流程有 {D['would_run']['完整']} 句。

只用 LLM 時接受的錯誤，以及完整流程擋下的原因：

{W.wrong_table(D['wrong_llm'])}

完整流程仍然接受的錯誤：

{W.wrong_table(D['wrong_full'])}

只有順序錯（任務都對，階段劃分或先後不同）的句子：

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

* 手寫正例由文法直接讀懂，所以完整流程 {P['rates']['t304']['完整']['exact']}/{P['rates']['t304']['完整']['n_pos']}；只用 LLM 反而只有 {P['rates']['t304']['LLM']['exact']}/{P['rates']['t304']['LLM']['n_pos']}。固定說法不該交給 LLM。
* 產生器負例是「幾個正常子句夾一個有問題的子句」的長句。提交版誤接受 {P['rates']['t304neg']['完整']['false_accept']}/{P['rates']['t304neg']['完整']['n_neg']} 句：

{W.neg_table(D)}

這 {len(D['t304neg_wrong'])} 句的共同點是**文法已經說出問題在哪裡**：`MISSING`（加工沒給件數）或 `INVALID_DEST`（紅色沒有預設料箱）。提交版只把部分錯誤碼當成最終決定，
這兩種碼仍交給 LLM；LLM 用別的子句的件數或料箱補上，字面都在，所以字面檢查也看不出來。

**看到結果後的修正**（`FINAL_CODES`，現在的預設值）：文法只要說得出原因就直接拒絕，只有完全讀不懂的句子才交給 LLM。

| 語料 | 提交版：正例正確／內容錯誤的接受 | 修正後：正例正確／內容錯誤的接受 |
|---|---|---|
| 自由語句測試集 | {f['exact']}/{f['n_pos']}／{f['wrong']} | {D['fixed']['test']['exact']}/{D['fixed']['test']['n_pos']}／{D['fixed']['test']['wrong']} |
| T304 手寫語料 | {P['rates']['t304']['完整']['exact']}/{P['rates']['t304']['完整']['n_pos']}／{P['rates']['t304']['完整']['wrong']} | {D['fixed']['t304']['exact']}/{D['fixed']['t304']['n_pos']}／{D['fixed']['t304']['wrong']} |
| T304 產生器負例 | —／{P['rates']['t304neg']['完整']['wrong']} | —／{D['fixed']['t304neg']['wrong']} |
| 新種子的產生器負例（{D['fixed']['fresh']['n_neg']} 句，修正後才產生） | 未測 | —／{D['fixed']['fresh']['wrong']}（只用 LLM 為 {D['fixed']['fresh_llm']['wrong']}） |

修正只會增加拒絕，不會增加接受，代價是測試集少接受 {len(D['fixed_lost'])} 句（{'、'.join(D['fixed_lost'])}）。
前三列用的是已經看過的語料，只有最後一列是新的驗證（其中 {D['fresh_repeat']} 句短句與先前語料重複），而且只含文法讀不懂的句子；其他錯誤碼由文法直接拒絕，不需要再測。

**新的驗證找到另一種漏洞**，{D['fixed']['fresh']['wrong']}/{D['fixed']['fresh']['n_neg']} 句仍被誤接受（95 % 區間 {W.iv(D['fixed']['fresh']['fa_ci'])} %）：

{W.fresh_table(D)}

模型默默省略了最後一個子句。這個子句沒有顏色、件數、料箱等可以對照的字，字面檢查看不出少了一件事，只能靠操作員看複誦內容。
可能的改法是「每個子句都要有對應」，但這會把「客人在催」這類背景句也擋下，需要新語句評估，列入 T608b。

### 5.5 模型大小

測試集中事先決定的一部分（可執行 {D['model_scaling'][0]['LLM']['n_pos']} 句、應拒絕 {D['model_scaling'][0]['LLM']['n_neg']} 句），兩個模型用同一批句子：

{W.scale_table(D)}

![模型大小](../media/{tag}_models.png)

### 5.6 工作站執行

測試集 {X['n']} 句可執行的語句全部送進流程；流程接受的程式交給 T304 工作站（種子輪流取 1–12，料盤 3 件胚料，加工 15 s，numpy {X['numpy']}）。確認步驟一律自動同意，所以錯誤的程式也會執行。使用事先提交的設定；改用修正後的設定時，{'、'.join(D['fixed_lost'])} 會在前端被拒絕，其餘相同。

| 結果 | 句數 |
|---|---:|
| 前端拒絕（手臂不動） | {X['front_rejected']} |
| 庫存、容量不足或物件被擋住，移動前拒絕（{'、'.join(f'{k} {v}' for k, v in sorted(X['plan_codes'].items()))}） | {X['plan_rejected']}（手臂技能數 {X['skills_rejected']}） |
| 執行 | {X['ran']} |
| 　完成 | {X['success']} |
| 　最後擺放與原意相同 | {X['intent_ok']} |

共執行 {X['skills']} 個技能，完工時間 {X['makespan'][0]:.1f}–{X['makespan'][1]:.1f} s，沒提到的物件被碰動 {X['disturbed']} 件。
"""


def tail(D: dict, tests: str) -> str:
    tag, V, X = T.TAG, D["verdict"], D["exec"]
    P = D["models"][D["primary"]]
    f, raw, g = P["rates"]["test"]["完整"], P["rates"]["test"]["LLM"], D["grammar"]["test"]
    demo = json.loads(DEMO.read_text(encoding="utf-8")) if DEMO.exists() else None
    cost = P["rates"]["test"]["LLM"]["exact_pct"] - P["rates"]["test"]["LLM+證據"]["exact_pct"]
    ge = P["gate_evidence"]["wrong"]
    t3, tn = P["rates"]["t304"]["完整"], P["rates"]["t304neg"]["完整"]
    dm = "（尚未產生）" if demo is None else (
        f"示範語句 {demo['good']}，種子 {demo['seed']}：完工 {demo['makespan']:.1f} s，最大追蹤誤差 {demo['max_err_mrad']:.2f} mrad。前面兩句是被字面檢查擋下的真實草案（{'、'.join(demo['bad'])}）。")
    return f"""
## 6. 判準結果

| 編號 | 結果 | 依據 |
|---|---|---|
| L1 | {ok(V['L1'])} | 完整流程 {f['exact_pct']:.1f} %；只用文法 {g['exact_pct']:.1f} %（McNemar {p_txt(D['vs_grammar']['p'])}） |
| L2 | {ok(V['L2'])} | 內容錯誤的接受 {f['wrong']}/{D['sets']['test']['n']} 句＝{f['wrong_pct']:.1f} %（95 % 區間 {W.iv(f['wrong_ci'])}） |
| L3 | {ok(V['L3'])} | 內容錯誤的接受 {raw['wrong']} → {P['rates']['test']['LLM+證據']['wrong']} 句（只加字面檢查，McNemar {p_txt(ge['p'])}）；正例完全正確的比例損失 {cost:.1f} 個百分點 |
| L4 | {ok(V['L4'])} | 手寫正例 {t3['exact']}/{t3['n_pos']}；誤接受：手寫負例 {t3['false_accept']}/{t3['n_neg']}、產生器負例 {tn['false_accept']}/{tn['n_neg']} |
| L5 | {ok(V['L5'])} | 執行 {X['ran']} 句、完成 {X['success']} 句、最後擺放與原意相同 {X['intent_ok']} 句；移動前拒絕 {X['plan_rejected']} 句、手臂技能數 {X['skills_rejected']} |

## 7. 動畫

* [MP4](../media/{tag}.mp4)／[GIF](../media/{tag}.gif)：右側面板依序顯示原句、草案、字面檢查與結論；接受的語句接著在工作站執行。
* {dm}
* 關鍵畫面：[被拒絕](../media/{tag}_key_reject.png)、[被接受](../media/{tag}_key_accept.png)、[執行中](../media/{tag}_key_run.png)、[完成](../media/{tag}_key_end.png)；[關節角、速度、力矩與追蹤誤差](../media/{tag}_joint_curves.png)。

{LIMITS(D)}

## 9. 重現

```bash
PYTHONPATH=. python3 scripts/t608_report.py --analyse      # 只讀 data/t608_cache/，數秒重算全部數字，不需要模型
PYTHONPATH=. python3 scripts/t608_report.py --exec         # 工作站執行（4 行程，numpy {X['numpy']}）
python3 -m pip install llama-cpp-python==0.3.38            # 只有收集新回應才需要
PYTHONPATH=. python3 scripts/t608_report.py --collect --gguf Qwen3.5-9B-Q4_K_M.gguf --sets test
PYTHONPATH=. python3 scripts/t608_report.py --collect --claude <模型名> --sets test   # 雲端模型：需要憑證，會計費
PYTHONPATH=.:scripts python3 scripts/t608_media.py --plots
```

模型檔取自 Hugging Face `unsloth/Qwen3.5-{{2B,4B,9B}}-GGUF`（Apache-2.0），沒有放進 repo；雜湊值見 §3.1。

## 10. 測試

{tests}

`tests/test_llmfront.py` 檢查：格式不符的回應一律拒絕、字面檢查對每種錯誤的反應、文法讀得懂就不呼叫 LLM、沒有確認就不執行、快取重播與不混用、雲端介面的請求內容與中止原因，以及由快取重算的全部數字與報告 JSON 相同。

{CONCL(D)}
"""


def LIMITS(D: dict) -> str:
    P = D["models"][D["primary"]]
    lost, L = P["issues_pos_lost"], P["latency"]
    mu = D["mutation"]
    rv, mg = mu["reverse_stages"], mu["merge_stages"]
    return f"""## 8. 問題與限制

* **語句不是真人說的**：撰寫、標註與本系統都由 AI 完成，真人的口誤、方言與現場用語沒有測到。準確率不能直接當作現場表現，需要真人語句重測（T608b）。
* **「內容錯誤」的區間仍寬**：完整流程的 95 % 區間上界是 {P['rates']['test']['完整']['wrong_ci'][1]:.1f} %。{D['sets']['test']['n']} 句不足以證明錯誤率低於 1 %，所以操作員確認不能省略。
* **測試集不代表所有說法**：同一套設定在自由語句上 0 句錯誤，在 T304 產生器的長句上卻有 {P['rates']['t304neg']['完整']['false_accept']}/{P['rates']['t304neg']['完整']['n_neg']}。換一種句型，錯誤率就可能不同。
* **整個子句被省略時可能查不出來**：句子裡夾著「幫我整理一下」這種沒有具體內容的要求時，模型可能直接略過（§5.4）。
* **先後順序查不出來**：階段先後顛倒時，字面檢查只擋下 {rv['caught']}/{rv['n']}；依序變成同時擋下 {mg['caught']}/{mg['n']}。這兩類要靠操作員看複誦內容。本項沒有測操作員能不能看出錯誤。
* **字面檢查會誤擋**：{len(lost)} 句正確的草案被擋，例子有「500 毫秒」（沒有支援的單位）、「one more second」（讀不出是 1 秒）、「都不要碰……只要補料」（「只要」被當成條件）。
  看過測試集之後**沒有**再改規則，因為改了就需要新的測試句才能評估；已列入 T608b。
* **規則依語言與工作站撰寫**：只支援中文與英文；新增物件、目的地或任務時，詞彙表要一起改。
* **模型本身的誤判**：9B 模型會拒絕做得到的事，例如把「一對」當成不清楚的件數，或說胚料不能放料盤。
* **延遲**：每句中位 {L['median']:.1f} s、第 90 百分位 {L['p90']:.1f} s（4 核 CPU、沒有 GPU）。對一句一句下指令還可以，不適合即時對話。
* **模型大小的比較縮小了**：原訂 2B 與 4B 各跑 120 句，容器中途重新啟動後時間不足，只跑 4B 的 {2 * T.N_HALF} 句，句數少，只能看大致差距。
* **雲端模型未測**：`AnthropicBackend` 只以假的用戶端驗證請求格式與中止原因，沒有真實回應，也沒有費用與延遲數據。"""


def CONCL(D: dict) -> str:
    P = D["models"][D["primary"]]
    f, raw, g = P["rates"]["test"]["完整"], P["rates"]["test"]["LLM"], D["grammar"]["test"]
    V = D["verdict"]
    bad = [k for k, v in V.items() if not v]
    return f"""## 11. 結論

1. LLM 讓自由語句可以使用：完全正確由 {g['exact']}/{g['n_pos']} 句提高到 {f['exact']}/{f['n_pos']} 句，而且在本機 CPU 上就能執行，不需要雲端服務。
2. 不可以只靠 LLM。它自己會接受 {raw['wrong']} 句內容錯誤的程式；完整流程（文法優先＋不用 LLM 的字面檢查）剩 {f['wrong']} 句，代價是多拒絕 {raw['exact'] - f['exact']} 句正確的草案。
3. 判準 {'、'.join(k for k in V if V[k])} 成立{f"，{'、'.join(bad)} 不成立" if bad else ''}。{'L3 是因為誤擋比例超過事先訂的 5 個百分點，錯誤接受確實顯著減少。' if 'L3' in bad else ''}{'L4 是因為讓 LLM 重新判斷文法已經拒絕的句子，已改為文法的明確拒絕一律算數，但新句子驗證仍有漏網。' if 'L4' in bad else ''}
4. 建議做法：文法優先、LLM 補充、字面檢查把關、操作員看複誦內容後確認。先後順序顛倒、整個子句被省略，都要靠確認步驟發現。
5. 下一步（T608b）需要 Dof 提供 API 金鑰與一批真人語句，才能測雲端模型並重新估計錯誤率。"""
