"""T603a 報告全文（由 t603_write_md.py 呼叫）；敘述中的數值取自 JSON，敘述依據的事實以 assert 檢查。"""

from __future__ import annotations

import t603_report as S
import t603_write_md as W


def body(M: dict) -> str:
    B, I, T, tag = M["base"], M["info"], M["trained"], S.TAG
    ci, pair, L = W.ci, W.pair, M["base"]["loss"]
    cam, cln, did, bl = T["diff"]["cam"], T["diff"]["clean"], T["did"], T["blank"]
    wall = [t["wall_s"] / 60 for t in M["train"].values()]
    r = lambda c: "／".join(f"{v:.3f}" for v in B["rate"][c]["values"])  # noqa: E731
    fb = B["failure"]["cam"]
    an = M["anim"]
    return f"""# T603a 估測時效與動作歷史（第一部分）：基準、資訊量與前兩對訓練

日期：2027-01-02｜相依：[T302b](2026-12-07_T302b.md)、[F011b](2026-12-31_F011b.md)、[F011c](2026-12-31_F011c.md)、[T602](2027-01-01_T602.md)｜資料：[data/{tag}.json](data/{tag}.json)

@@SUMMARY@@

## 1. 目的

[T302b](2026-12-07_T302b.md) 量到：取放策略改用 RGB-D 相機估測物件位置後，成功率下降，而且「推到物件、估測還停在舊位置」的失敗，在訓練時加入感知誤差也沒有減少。它的推測是觀測裡沒有「估測已經多久沒更新」，策略分辨不出來，並建議把這項資訊與過去的動作加進觀測。T603 檢驗這個建議。

一次執行最多訓練 4 段，所以拆成兩次：

* **T603a（本報告）**：觀測擴充、起點策略的基準、資訊量分析、前兩對訓練。
* **T603b**：後兩對訓練，四對齊全後依判準判定，並在 200 個測試情境做最終評估。

## 2. 方法

### 2.1 新增的觀測

| 觀測 | 維度 | 定義 |
|---|---:|---|
| 原觀測 | 42 | T205／T302 的觀測；物件位置、方位、尺寸來自估測器 |
| 估測時效 | 1 | 現在 − 最後一張被採用的完整可見影像的**拍攝時間**，除以 2 s 並截在 1。沒有遮擋時在 0.05 與 0.10 s 之間交替；持握中不取像，繼續增加 |
| 動作歷史 | 20 | 過去 4 步（0.2 s）的 5 維動作；回合開始前為 0 |

4 步的依據：取像週期 2 步、影像延遲 1 步，再加 1 步。動作歷史還有一個與相機無關的用途：修正後環境限制了關節速度指令的加速度，「目前的速度指令」不在原觀測裡，過去的動作可以部分補上。所以判準同時要看沒有感知誤差的條件。

### 2.2 訓練

| 項目 | 內容 |
|---|---|
| 起點 | `models/f008c/rand_s{{0,1,2}}_ckpt.pt`，T205 隨機取放，舊環境訓練 966 000 步 |
| 觀測擴充 | 第一層網路在新輸入處補 0（`rlhist.expand_weights`）：起始策略與原策略輸出相同（測試檢查），是否使用新觀測由訓練決定 |
| 環境 | 修正後手臂模型 `drivetrain.TRAIN_KW`；T302b 的誤差模型相機（每回合 0–10 mm 標定偏差、射線遮擋、10 Hz、延遲 50 ms、手臂進入前先拍一張） |
| 兩組 | 「加時效與動作歷史」63 維；「對照」42 維。其他設定、種子、步數都相同 |
| 協定 | SAC，100 個腳本示範在新環境收集，回放緩衝由空白開始，96 000 步；每 12 000 步以固定評估集（5000–5049）評估並存檔 |
| 本次 | 訓練種子 0、1，兩組共 4 段；4 行程平行，各 {min(wall):.0f}–{max(wall):.0f} 分鐘 |

### 2.3 評估條件

{W.base_table(M)}

上表是**起點策略**不續訓、直接放進修正後環境的成功率（驗證集種子 7000–7199）。腳本策略在 cam 條件為 {M['scripted_cam']:.3f}。

### 2.4 判準（四對齊全後才判定）

寫在 `scripts/t603_report.py` 檔頭，訓練前提交（`5f1d7b5`）。「後段平均」＝60 000、72 000、84 000、96 000 步四個時間點的平均。

| 判準 | 內容 |
|---|---|
| A1 改善相機條件 | cam 的後段平均 aug − base：四對平均 ≥ +0.03、情境群集的 95 % 區間下界 > 0、每一對 ≥ −0.05 |
| A2 改善來自感知 | cam 的 aug − base 減去 clean 的 aug − base，95 % 區間下界 > 0 |
| A3 策略使用了新觀測 | 評估時把時效或動作歷史換成固定值，至少一種使成功率下降（區間上界 < 0） |
| A4 採用 | 最佳存檔在 200 個測試情境的 cam 條件，aug − base 區間下界 > 0，而且高於起點 |

A1 的門檻 +0.03 約是遮擋損失（{L['noocc-model0']['pooled']['diff']:.3f}）的一半；這個損失就是「知道估測過時」最多能補回的量。

### 2.5 可重現指令

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=. python3 scripts/t603_report.py --base       # 起點基準，4 行程約 17 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --info       # 資訊量分析的資料，約 0.5 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --train      # 4 段訓練
PYTHONPATH=. python3 scripts/t603_report.py --eval       # 訓練後的評估，逐組快取
PYTHONPATH=. python3 scripts/t603_report.py --analyse
PYTHONPATH=.:scripts python3 scripts/t603_media.py
PYTHONPATH=.:scripts python3 scripts/t603_write_md.py
```

段內各時間點的存檔（`data/t603_runs/snap`）不入庫，逐情境的成敗都在 JSON；`models/t603/` 保留段末與固定評估集最佳的存檔。

指令序列（策略每 50 ms 輸出一次）：TCP 速度 3 維＋繞垂直軸轉速＋夾爪開合 → 關節速度 → 加速度限制 → 計算力矩內環。

## 3. 動畫

![有無時效與動作歷史](../media/{tag}.gif)

左：加時效與動作歷史；右：對照（種子 {an['seed_model']} 的段末策略）。上排是場景，下排是相機影像：黃框＝估測、青框＝真實位置，標題列出時效與估測誤差。情境依規則挑「第一個左成右敗」與「第一個左敗右成」，不代表比例。完整版：[MP4](../media/{tag}.mp4)、[結束畫面](../media/{tag}_key.png)。

@@ANIM@@

![關節與估測曲線](../media/{tag}_joint_curves.png)

## 4. 結果

### 4.1 起點策略：感知造成多少損失

![起點策略](../media/{tag}_base.png)

{W.loss_table(M)}

* 相機條件（{r('cam')}）比無誤差條件（{r('clean')}）平均低 {L['clean-cam']['pooled']['diff']:.3f}。
* **遮擋只占其中一部分**：{ci(L['noocc-model0']['pooled'])}。估測永遠是新影像時也只能補回這麼多。
* 相機條件的 {fb['n']} 回合中，閉合時估測已失準（> {S.FROZEN_MM:.0f} mm）的有 {fb['k_frozen']} 回合，失準時成功率 {100 * fb['succ_frozen']:.0f} %，沒失準時 {100 * fb['succ_ok_est']:.0f} %。**{100 * fb['fail_other']:.0f} % 的回合是估測正常、策略自己失敗**，這部分不是時效能解決的。
* gt 比 clean 高：這些策略是看著獨立雜訊的觀測訓練的，換成無雜訊的觀測反而稍差。

### 4.2 新觀測多提供了多少資訊

策略看不看得出估測已失準？取起點策略在 {I['n_ep']} 個回合（情境 8000–8199，與驗證、測試不重疊）中第一次閉合之前的 {I['n_steps']:,} 步，其中 {I['n_pos']} 步（{I['n_ep_pos']} 個回合）的估測誤差超過 5 mm，用梯度提升樹辨識這些步。交叉驗證以情境分組，區間以情境重抽。這項分析在訓練開始後、看到訓練結果前完成，不在判準內。

![資訊量](../media/{tag}_info.png)

{W.info_table(M)}

* **原觀測已經看得出大部分的失準**（AUC {I['auc']['base']['auc']:.3f}）：觀測裡有指墊接觸、末端位置與估測位置的差。T302b 說「策略無法分辨」並不正確；沒有學會使用，和沒有這項資訊是兩回事。
* **時效大致就是時鐘**：手臂伸出後相機幾乎都被擋住，{100 * I['age_is_clock']:.0f} % 的步時效等於回合經過的時間，兩者的等級相關 {I['age_vs_step']:.2f}。只看時效的 AUC {I['auc']['age']['auc']:.3f}，只看經過時間 {I['auc']['step']['auc']:.3f}。
* 加上時效多 {I['gain']['base+age']['d']:+.3f}（區間包含 0）；加上動作歷史多 {I['gain']['base+act']['d']:+.3f}，區間下界剛好在 0 附近。
* 誤差超過 5 mm 的步，時效全部大於 0.10 s（{I['pos_when_fresh']} 例外）：影像是新的時候估測不會失準，符合「看不到時被推走」的解釋。

### 4.3 訓練後：前兩對（不判定）

![各時間點](../media/{tag}_curve.png)

{W.late_table(M)}

{W.train_table(M)}

@@TRAINED@@

### 4.4 策略有沒有使用新觀測

@@BLANK@@

### 4.5 失敗型態與保留率

{W.fail_table(M)}

{W.keep_table(M)}

@@FAIL@@

## 5. 問題與限制

@@LIMITS@@

## 6. 結論

@@CONCL@@
"""
