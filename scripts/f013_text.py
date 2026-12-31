"""F013 報告全文（由 f013_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import f013_report as F
import f013_write_md as W


def ok(b: bool) -> str:
    return "成立" if b else "不成立"


def body(M: dict) -> str:
    b, J, inc, v1 = M["bench_summary"], M["judge"], M["incidence"], M["v1"]
    ev = next(c for c in M["cells"] if (c["case"], c["seed"]) == ("C_both", 2))
    o, n = ev["old"], ev["new"]
    same = sum(c["identical"] for c in M["cells"])
    fx, od = ([r for r in M["forced"] if r["mode"] == m] for m in ("fix", "old"))
    stuck = [r for r in fx if "contact_stuck" in r["calls"]]
    auto = [r for r in fx if r["fired"] and not r["calls"]]
    old_low = max(r["max_low"] for r in od)
    v2 = [r for r in M["forced_v2"] if "part_lost" in r["calls"]]
    dl = lambda r: sum(x[1] == "grasp_deadlock" for x in r["calls"])  # noqa: E731
    tag = F.TAG
    return f"""# F013 修正：接觸中止後手臂停在低處，造成誤判遺失與取料失敗

日期：2026-12-31（Dof 08:42 指示，互動執行）｜相依：[T607](2026-12-31_T607.md)（發現問題）、[F007](2026-12-10_F007.md)、[T208d](2026-12-06_T208d.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **已修正，預設開啟。** 紅方塊邊緣離護欄 ≤ 1 mm 時，夾爪會連護欄一起夾住，抬升時碰撞中止，手臂就停在那裡並擋住相機，系統因此誤報零件遺失。
>
> * 試驗台：修正前 {b['old']['n']} 次有 {b['old']['false_lost']} 次誤報遺失，手臂最久停在低處 {b['old']['max_low']:.0f} s；修正後兩者都是 0，原本能完成的零件也都仍能完成。
> * 強制接觸：在 {J['J2']['n']} 個動作中途強制中止，{len(auto)} 個自動退離後繼續工作，{len(stuck)} 個因為夾著零件停在高處而保持夾持、請人員處理；沒有誤報遺失，也沒有把零件丟下。
> * 原事件班次：誤報的零件遺失與取料失敗由 {len(o['false_calls'])} 次降為 {len(n['false_calls'])} 次，成品 {o['finished']} → {n['finished']} 件、分類 {o['sorted']} → {n['sorted']} 件。這只是一個班次，不能當成產能改善的證據。
> * 其餘 {len(M['cells']) - 1} 個重跑的班次{'都和 T607 逐位元相同，既有報告的結論不受影響' if not J['J3']['changed'] else f"有 {len(J['J3']['changed'])} 個和 T607 不同，見 §5.3"}。

## 1. 目的

[T607](2026-12-31_T607.md) 的一個班次有兩件正常零件被報廢。追查順序如下：

1. 夾爪夾取靠護欄的紅件，抬升時碰到護欄，運動以 `COLLISION` 中止。
2. 手臂停在 TCP 高度 0.137 m。之後的路徑規劃都因起點已在接觸中而失敗，約 21 s 無法離開。
3. 手臂擋住輸送帶末端的相機，系統看不到零件，誤報「零件遺失」。
4. 旁邊沒有碰到的綠件也被記兩次取料失敗。人員依紀錄移走這兩件，兩件都報廢。

本項找出根本原因並修正，同時確認其他班次不受影響。

## 2. 原因與修正

### 2.1 為什麼會夾到護欄

![指墊與護欄的剖面](../media/{tag}_geometry.png)

抓取檢查（T111 起）只看**張開**時的指墊位置：指墊離障礙要 ≥ 4 mm。護欄厚 10 mm，張開的指墊內面離 50 mm 方塊的側面 15 mm。
零件邊緣離護欄 d 時，指墊內面與護欄外面的間隙是 15 − 10 − d = 5 − d mm，所以 d ≤ 1 mm 就通過檢查。
此時護欄夾在指墊與零件之間，閉合會把護欄一起夾住。

### 2.2 修正內容

`CellConfig.contact_fix`／`ShiftConfig.contact_fix`，預設開啟：

| 項目 | 內容 | 程式 |
|---|---|---|
| 抓取檢查 | 指墊由張開到閉合**掃過的區域**也不能有高於指墊下緣（垂直餘裕 2 mm）的障礙 | `sorting.jaw_sweep`、`grasp_candidates(sweep=True)`；死結分析 `deadlock.analyse` 用同一檢查 |
| 接觸後退離 | 運動因接觸中止 → 停住 → 夾著零件時先沿原路降回離抓取高度 3 mm 內再張爪 → 以 0.05 m/s 鉛直上升 15 mm（這段容許原有的接觸）→ 恢復碰撞檢查，升到搬運高度。夾著零件且高於抓取高度 50 mm 以上就不張爪，改請人員處理（`contact_stuck`） | `GuardCell._on_contact`、`_contact_retreat` |
| 放置後的接觸 | 零件已放好、手臂上升離開時接觸：退離後視同完成，零件照常記帳 | `guard.PLACED_UP` |
| 清點 | 手臂擋住取料相機時不清點零件；規劃起點已在接觸中時先退離再規劃，不計入零件的失敗次數 | `_cam_blocked`、`_check_recount`、`_unblock_start` |

`run_guard_cell(f013=False)`、`run_order(f013=False)`、`ShiftConfig(contact_fix=False)` 為修正前的行為；所有既有報告與動畫腳本都固定用舊行為。

## 3. 方法

| 試驗 | 內容 | 次數 |
|---|---|---:|
| 試驗台 | 紅、綠、藍件各一，邊緣離兩側護欄 0–32 mm 共 {len(M['gaps'])} 個距離；三種設定 | {len(M['bench'])} |
| 強制接觸 | 在 {len({(r['skill'], r['tag']) for r in fx})} 個指定動作中途回報一次接觸（抬升取兩個時間點）；修正前後各一 | {len(M['forced'])} |
| 班次 | [T607](2026-12-31_T607.md) 的 8 個 30 分鐘班次重跑，含原事件班次；numpy 2.5.3，同 T607 | {len(M['cells'])} |

三種設定：修正前；只有退離與清點修正（確認真的碰到時能不能恢復）；全部修正。

判準寫在 `scripts/f013_report.py` 檔頭，評估前提交（`a13de1e`）：

* **J1 試驗台**：修正前要能重現誤報；後兩種設定的誤報遺失、因此報廢的零件、停在低處超過 5 s 都是 0。
* **J2 強制接觸**：每一個都能退離或以正確原因升級，沒有誤報遺失，班末稽核沒有異常。
* **J3 班次**：原事件班次沒有接觸造成的誤報；其他班次和 T607 逐位元相同。

**看到結果後改過兩次程式，判準都沒有改。** 本報告的數字都是最後一版。

1. 第一版的閉合檢查在垂直方向沿用 4 mm 餘裕，J1 成立，但靠護欄的綠圓柱有 {sum(1 for r in v1['rows'] if r['cls'] == 'green' and r['gap'] <= 1.0 and not r['done']) - sum(1 for r in M['bench'] if r['mode'] == 'old' and r['cls'] == 'green' and r['gap'] <= 1.0 and not r['done'])} 個試驗由「完成」變成「不能抓」：
   圓柱較高，指墊下緣比護欄高約 3 mm，閉合時由護欄上方通過，本來就沒有問題。餘裕改為 2 mm 後，試驗台、強制接觸與班次全部重跑，
   並加事後項目 **J4**：每個組合的完成件數不少於修正前。
2. 第二版的強制接觸 **J2 不成立**：{len(M['forced_v2'])} 個案例中有 {len(v2)} 個是零件已放進料箱或料盤、手臂正要上升離開時接觸，技能被當成失敗，下一次清點找不到零件而誤報遺失，正常零件被報廢。
   改為退離後視同完成這段上升（`guard.PLACED_UP`），強制接觸全部重跑，並加入離開虎鉗、離開棧板兩個案例。這個修改只影響有接觸中止的情況，班次沒有這種事件，不必重跑。

可重現指令：

```bash
PYTHONPATH=. python3 scripts/f013_report.py --bench                      # 試驗台，4 行程約 33 分鐘
PYTHONPATH=. python3 scripts/f013_report.py --forced                     # 強制接觸
PYTHONPATH=/opt/np253:. python3 scripts/f013_report.py --cells           # 班次（numpy 2.5.3），4 行程約 45 分鐘；需先有 T607 的快取
PYTHONPATH=. python3 scripts/f013_report.py --analyse
PYTHONPATH=.:scripts python3 scripts/f013_media.py --anim --plots
PYTHONPATH=.:scripts python3 scripts/f013_write_md.py
```

指令序列（試驗台一次夾取）：`approach0`（零件上方）→ `descend` → 閉合 → `lift`，修正後遇到接觸時插入 `contact_down` → `contact_release` → `contact_free` → `contact_up`。

## 4. 動畫

![修正前後對照](../media/{tag}.gif)

左：修正前；中：只有退離與清點修正；右：全部修正。紅件離護欄 0.3 mm，上排為工作站，下排為護欄近景。完整版：[MP4](../media/{tag}.mp4)。

![關節曲線](../media/{tag}_joint_curves.png)

## 5. 結果

### 5.1 試驗台（J1 {ok(J['J1']['hold'])}，J4 {ok(J['J4']['hold'])}）

{W.bench_table(M)}

![試驗台結果](../media/{tag}_bench.png)

修正前發生碰撞的組合：

{W.gap_table(M)}

* 只有紅方塊會發生。綠圓柱與藍長方柱較高，指墊由護欄上方通過。
* 相機量測誤差使實際界線在 0.5–1.0 mm 之間變動，兩側護欄略有不同。
* 「只有退離」時手臂仍會碰護欄一次再退開；加上新的抓取檢查後不再碰撞，直接判定不能抓。
* 紅件離護欄 0–27 mm 本來就沒有可行的夾取方向（[F007](2026-12-10_F007.md)），結果是請人員移開，修正沒有增加可抓的零件。

### 5.2 強制接觸（J2 {ok(J['J2']['hold'])}）

{W.forced_table(M)}

* 「停在低處」只計輸送帶上方 TCP 低於 0.20 m 且沒有移動的時間；修正前最久 {old_low:.0f} s。試驗台的 {b['old']['max_low']:.0f} s 則是停到人員處置完才離開。
* 夾著零件停在高處時，張爪會把零件從高處丟下，因此保持夾持、請人員處理。這 {len(stuck)} 例中有 {sum(r['scrapped'] for r in stuck)} 例的零件由人員取走（計為報廢）。
* **這一點比修正前保守**：修正前放入動作中止時，程式沒有檢查結果，直接在停下的高度張爪，零件落下約 0.1 m；這幾例剛好都落在目的地，所以沒有呼叫人員。實機上這等於摔零件，因此改為升級，代價是多一次人員進場。

### 5.3 班次（J3 {ok(J['J3']['hold'])}）

{W.cell_table(M)}

![原事件班次](../media/{tag}_shift.png)

* 原事件班次修正後沒有接觸中止。那兩件改以「無法夾取」請人員移開（該類呼叫 {dl(o)} → {dl(n)} 次），報廢 {o['scrapped']} → {n['scrapped']} 件：靠護欄的零件本來就抓不到，修正改變的是**原因正確**，以及手臂不再停在低處。
* {same}/{len(M['cells'])} 個班次逐位元相同。
* 發生率：T607 的 {inc['shifts']} 個班次共 {inc['hours']:.1f} 小時，只有 {inc['collision']} 次這種接觸中止；同一批班次的「無法夾取」呼叫有 {inc['deadlock_calls']} 次。

## 6. 測試

{M.get('pytest', '（待填）')}

`tests/test_f013.py`：抓取檢查的界線、綠圓柱仍可夾取、候選只減不增、旗標預設值、護欄夾取的三種設定、強制接觸的退離／升級／放置後記帳、沒有接觸時逐位元相同、報告判準。

## 7. 問題與限制

* 強制接觸是在正常位置回報一次假的接觸，沒有真的卡住的外力；真實卡死（退不開）只由 `contact_stuck` 升級處理，沒有實際試過。
* 退離假設沿原路鉛直回去沒有障礙。下降與抬升都是鉛直線所以成立，若以後加入斜向進刀就要改。
* **離護欄 1–27 mm 的綠圓柱仍被判定不能抓**，但指墊其實可由護欄上方通過，只是垂直間隙約 3 mm 小於 4 mm 餘裕。這是既有行為，本項沒有改；放寬後可能減少人員進場，列為後續候選。
* 原事件只有一個班次，成品與分類的差不能推論為產能改善。

## 8. 結論

根本原因是抓取檢查沒有看閉合過程，後果被放大則是因為接觸中止後沒有退離。兩者都已修正並預設開啟。判準 J1 {ok(J['J1']['hold'])}、J2 {ok(J['J2']['hold'])}、J3 {ok(J['J3']['hold'])}，事後項目 J4 {ok(J['J4']['hold'])}。
"""
