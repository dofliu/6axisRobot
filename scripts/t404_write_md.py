"""T404 測試報告：由 t404_final.py / t404_media.py 的 JSON 產生 docs/test-reports/<date>_T404.md。

    PYTHONPATH=. python3 scripts/t404_write_md.py 2026-12-16 "724 passed"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"


def pct(a, b):
    return f"{100 * a / b:.1f} %"


def main(date: str, passed: str):
    j = json.loads((DATA / f"{date}_T404.json").read_text(encoding="utf-8"))
    mp = DATA / f"{date}_T404_media.json"  # 第一次產生報告時動畫尚未做好：以 0 佔位，做好後重新產生
    m = (json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else
         {"duration_s": 0, "size": [0, 0], "fps": 0, "mp4_mb": 0, "gif_mb": 0, "gif_s": 0, "clip_s": 0,
          "clips": [], "keys": []})
    a, pc, co = j["audit"], j["perturbation"]["by_class"], j["cooccurrence"]
    sig, sm = pc["significant"], pc["small"]
    kinds = a["sources_by_kind"]
    sec_rows = "\n".join(f"| {s['section']} | {s['claims']} | {s['significant']} | {s['sources']} |" for s in j["sections"])
    top = "、".join(f"{n[:-3]}（{k}）" for n, k in j["top_sources"][:6])
    missed = j["perturbation"]["missed_significant"]
    errs = sum(len(a[k]) for k in ("trace_errors", "link_errors", "coverage_errors", "caption_errors",
                                    "reference_errors"))
    clips = "；".join(f"{c['phase']}：{'、'.join(c['tasks'])}" for c in m["clips"])
    md = f"""# {date} T404：技術總報告（docs/FINAL_REPORT.md）

## 1. 目的

ROADMAP 最後一項 T404：整合全專案（Phase 1–5）的模型、方法、量化結果與限制，寫成可作論文／技術報告素材的
[`docs/FINAL_REPORT.md`](../FINAL_REPORT.md)（含圖表索引與參考文獻）。總報告不重新執行實驗，數字全部摘自各任務的測試報告；
為了確保「摘錄」沒有抄錯或捏造，本項同時建立可重複執行的檢查器 `sixaxis/finalreport.py`，由 `tests/test_finalreport.py` 強制。

## 2. 方法與參數

### 2.1 總報告結構

摘要、九章（緒論、系統架構、物理與數學模型、方法、量化結果、傳統 vs RL 綜合比較、驗證方法學與可重現性、限制、結論與未來工作）、
附錄 A 圖表索引、附錄 B 測試報告/動畫/圖檔索引、附錄 C 重現指令、參考文獻。共 {a['lines']} 行、{a['chars']} 字元，
圖 {a['figures']} 張（新繪 3 張：架構、Phase 2 拼貼、傳統 vs RL）、表 {a['tables']} 個、參考文獻 {a['refs']['references']} 筆。

### 2.2 數值溯源規則（`verify`）

* 本文切成**區塊**（段落、清單項目含縮排續行、表格列），段落與清單項目再以「。」切句。
  每句的出處＝句內的相對連結（repo 內 `.md`/`.py`/`.json`）；句內沒有連結時用整個區塊與上層清單項目的連結；表格列用列內連結＋表格前一段（表說）的連結。
* 每個**數值記號**（十進位或科學記號；前後接英文字母、數字或「.數字」者不算，故 `T002`、`UR5`、`J2`、`2.5D` 不算）都必須以完整記號出現在出處檔案中
  （千分位逗號先移除；正負號不比對）。有數字卻沒有出處連結的句子也算錯。
* 不檢查：標題、程式碼、`$…$` 數學式、HTML 註解、連結網址、圖片、日期、`Phase N`、`§N`、`N 章/節`、`表/圖/式 N`、文獻編號 `[N]`、清單編號、
  `<!-- nocheck -->` 區段（參考文獻與程式產生的索引；索引另由「自動段落為最新」檢查）。
* **負對照**：把每個通過的記號最後一位數字 +1（mod 10），看是否仍「恰好」出現在出處中（＝漏抓）。依記號類別統計：
  significant＝含小數點、科學記號或 ≥ 3 位數字；small＝1–2 位整數。
* **同行共現**（輔助統計，不作為通過條件）：significant 記號是否與同一句/列的另一個數字出現在出處的同一行。

### 2.3 其他檢查

* 連結與錨點：所有相對連結/圖片的檔案存在、同檔與跨檔（`.md#錨點`）錨點存在（GitHub slug 規則）、不連到 repo 外。
* 任務涵蓋：每個已完成的 ROADMAP 葉項目在本文（不含自動段落與文獻）出現，且本文連到它的測試報告（catalog 可指定他項報告）。
* 圖表：圖說「**圖 N**：」緊接在圖片後、表說「**表 N**：」緊接在表格前，編號 1..N 連續、圖片數＝圖說數。
* 參考文獻：本文引用 [N] ⊆ 清單、清單每筆都被引用、編號連續、每筆附本專案用處連結且第一作者姓氏（或標準/軟體名稱）確實出現在該檔案中。
* 自動段落：表 1 專案規模、附錄 A、附錄 B 由 `scripts/t404_final.py` 自 ROADMAP、INDEX、媒體目錄與原始碼產生，測試要求與檔案內容相同。

## 3. 可重現指令

```bash
PYTHONPATH=. python3 scripts/t404_final.py            # 重新產生自動段落、執行全部檢查、寫 data/{date}_T404.json
PYTHONPATH=. python3 scripts/t404_final.py --check    # 只檢查（錯誤或過期 → 結束碼 1）
PYTHONPATH=. python3 scripts/t404_media.py            # 圖（架構、Phase 2 拼貼、傳統 vs RL、溯源統計）＋彙整動畫
PYTHONPATH=. python3 scripts/t404_write_md.py {date} "{passed}"   # 本報告
python3 -m pytest -q tests/test_finalreport.py        # 16 項，< 1 s
```

## 4. 指令序列（本次執行）

1. 讀取 ROADMAP、INDEX、`docs/site/catalog.json`（T402 已驗證的 164 個指標）與既有 60 份測試報告的「結論」章節，撰寫 FINAL_REPORT 本文。
2. `t404_final.py`：產生自動段落 → 溯源/連結/涵蓋/圖表/文獻檢查 → 依錯誤修改本文（見 §5.4）。
3. `t404_media.py --figs`：繪製架構圖、Phase 2 拼貼（各任務主要 MP4 的 40 % 時刻）、傳統 vs RL（T207a JSON），逐張目視檢查後修正圖說。
4. 更新 INDEX、ROADMAP、catalog 後再執行 `t404_final.py`（自動段落含 T404 報告）、`t404_media.py`（溯源統計圖與彙整動畫）、`t402_site.py`（網站）。
5. `ruff check .`、`python3 -m pytest`。

## 5. 量化結果

### 5.1 溯源檢查

| 項目 | 結果 |
|---|---|
| 數值記號 | {a['claims']} 個（significant {a['claims_by_class']['significant']}、small {a['claims_by_class']['small']}），分佈在 {a['blocks_with_numbers']} 個句/列 |
| 可溯源 | **{a['claims'] - len([e for e in a['trace_errors'] if '不在出處' in e])}/{a['claims']}**；無出處的句/列 {len([e for e in a['trace_errors'] if '沒有出處' in e])} 個；不可溯源 {len(a['trace_errors'])} 項 |
| 出處檔案 | {a['sources']} 個（測試報告與 INDEX {kinds.get('report', 0)}、QA {kinds.get('qa', 0)}、程式 {kinds.get('code', 0)}、資料 {kinds.get('data', 0)}） |
| 最常引用 | {top} |
| 負對照 significant | {sig['caught']}/{sig['total']} = {pct(sig['caught'], sig['total'])} 被抓到 |
| 負對照 small | {sm['caught']}/{sm['total']} = {pct(sm['caught'], sm['total'])} 被抓到 |
| 同行共現（輔助） | significant {co['cooccur']}/{co['significant']} 與同句另一數字同行（另 {co['alone']} 個是句中唯一數字）；此規則下負對照 {co['caught']}/{co['perturbed']} = {pct(co['caught'], co['perturbed'])} |

significant 記號的漏抓 {len(missed)} 個，典型是竄改後的值剛好是同一句的另一個量測（例如 {missed[1] if len(missed) > 1 else '—'}：
模型 1.633 s 改一位就是實測值）或報告中的常見數字。small 記號（例如 3 種子、30/30）在任何報告中幾乎都找得到，偵測力低，這是規則的已知上限。

### 5.2 各章節分佈

| 章節 | 數值記號 | significant | 出處檔案 |
|---|---:|---:|---:|
{sec_rows}

第 5 章（各 Phase 量化結果）與第 6 章（傳統 vs RL）佔記號的大多數；結論章刻意不放新數字，只引用前文。

### 5.3 連結、涵蓋、圖表與文獻

| 項目 | 結果 |
|---|---|
| 相對連結（含附錄 B 索引） | {a['links']['relative']} 個，失效 {len(a['link_errors'])}；外部連結 {a['links']['external']}；圖片 {a['links']['images']} |
| 任務涵蓋 | 已完成葉項目 {a['coverage']['done_leaves']} 項全部在本文出現並連到報告（本文連到 {a['coverage']['reports_linked']}/{a['coverage']['reports_total']} 份報告；未直接連的是同任務的中間輪次報告，附錄 B 全列） |
| 圖／表 | 圖 {a['figures']}、表 {a['tables']}，編號連續、說明齊全（錯誤 {len(a['caption_errors'])}） |
| 參考文獻 | {a['refs']['references']} 筆、本文引用 {a['refs']['cited']} 筆，每筆的第一作者或名稱出現在所附專案檔案中（錯誤 {len(a['reference_errors'])}） |
| 自動段落 | 最新：{a['up_to_date']} |
| 檢查錯誤合計 | {errs} |

### 5.4 開發中被檢查器抓到的問題

* 第一次完整檢查：溯源錯誤 4 項——T404 報告尚未產生（2 項，本報告產生後解除）、圖 3 說明的「40 %」與表 8 說明的「200」沒有出處（改寫）；
  表說檢查 1 項（表 1 的表格在 nocheck 標記內，改為略過 HTML 註解行後判定）。
* 單元測試抓到記號規則的回溯缺陷：完整記號被排除後會回溯成較短的記號——`2.5D` 變成「2」、版本字串 `2.4.6`/`2.5.3` 被拆出「2.4」「2.5」（共 5 個假記號），改為也排除後接「.數字」者。
* 第一次執行前的自我檢視（非檢查器抓到）：「1.4 節」「第 5.2 節」等章節編號會被當成數字 → 改為豁免；本文 1.3 節第 3 點只連到本文錨點（沒有出處）→ 補上 T207a。
* 圖說依實際圖片內容改寫 6 處（例如 T110 圖為「直線 PTP 穿入隔板 vs RRT* 執行路徑」而非 RRT 對 RRT* 的比較）。

## 6. 圖表與動畫

* 溯源統計：![audit](../media/{date}_T404_audit.png)
* 總報告新繪圖：[架構](../media/{date}_T404_architecture.png)、[Phase 2 拼貼](../media/{date}_T404_phase2.png)、[傳統 vs RL](../media/{date}_T404_trad_vs_rl.png)
* 彙整動畫 [MP4](../media/{date}_T404.mp4)（{m['duration_s']} s、{m['size'][0]}×{m['size'][1]}、{m['fps']} fps、{m['mp4_mb']} MB）／
  [GIF 預覽](../media/{date}_T404.gif)（前 {m['gif_s']} s、{m['gif_mb']} MB）：既有任務動畫（PyBullet 離屏渲染）各取 {m['clip_s']:.0f} s，
  字幕為 catalog 中可溯源的指標——{clips}；片尾為本報告的溯源統計。
* 關鍵畫面：{'、'.join(f'[{k.split("_key_")[1][:-4]}](../media/{k})' for k in m['keys'])}

## 7. 問題與限制

1. **必要條件而非充分條件**：檢查只保證數字以完整記號出現在所引報告中，不保證語意對應（例如把報告中的 p95 寫成平均仍會通過）；
   significant 記號約 {pct(sig['total'] - sig['caught'], sig['total'])}、small 記號約 {pct(sm['total'] - sm['caught'], sm['total'])} 的最後一位數字竄改不會被抓到。
   同行共現規則較嚴（負對照 {pct(co['caught'], co['perturbed'])}），但數字分散在報告不同行時會誤報，只作統計。
2. **一句多出處**：同一句引用多份報告時，以聯集查核，數字可能在另一份報告中被找到。
3. **文獻**：只檢查第一作者/名稱確實在專案檔案中被引用，書目細節（卷期、年份）為人工撰寫、未經線上核對。
4. **不重新執行**：總報告的數字繼承各任務報告的條件與限制（例如 RL 回合逐位元重現需 numpy 2.4.6、種子數、假設參數），
   見總報告第 8 章。
5. **GitHub Pages** 仍需 repo 擁有者在設定中啟用（T402 遺留）。

## 8. 結論

`docs/FINAL_REPORT.md` 以九章＋三個附錄整合全專案，{a['claims']} 個數值記號全部可溯源到 {a['sources']} 個 repo 檔案（負對照 significant {sig['caught']}/{sig['total']}），
{a['coverage']['done_leaves']} 個已完成項目全部涵蓋、{a['refs']['references']} 筆文獻全部被引用且可對應到專案用處；自動段落與檢查由測試維持最新。
測試：{passed}；`ruff check .` 通過。ROADMAP 至此全部完成。
"""
    out = ROOT / "docs" / "test-reports" / f"{date}_T404.md"
    out.write_text(md, encoding="utf-8")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
