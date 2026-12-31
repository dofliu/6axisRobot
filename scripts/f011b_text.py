"""F011b 報告全文（由 f011b_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import f011b_report as F
import f011b_write_md as W


def ok(b: bool) -> str:
    return "成立" if b else "不成立"


def ci(e: dict, k: float = 1.0, f: str = "+.3f") -> str:
    return f"{k * e['diff']:{f}} [{k * e['lo']:{f}}, {k * e['hi']:{f}}]"


def body(M: dict) -> str:
    T1, T2, T3, G, L = M["T1"], M["T2"], M["T3"], M["groups"], M["limits"]
    tag = F.TAG
    r, rs = T3["rate"], T3["rate_strict"]
    wall = [x["wall_s"] / 60 for x in M["train"]]
    ol = [G[f"base/old_last_s{s}"] for s in F.SEEDS]
    pool = lambda g, k: sum(x[k]["k"] for x in g) / sum(x[k]["n"] for x in g)  # noqa: E731
    sat = lambda g: sum(x["sat_frac"] for x in g) / len(g)  # noqa: E731
    an = M.get("anim", {})
    sc = {e: G[f"{e}/scripted"] for e in F.ENVS}
    head = M["headline"]
    return f"""# F011b 修正後手臂模型上的 RL 重新訓練與產能結論更新

日期：2026-12-31（Dof 08:42 指示，互動執行）｜相依：[F011a](2026-12-29_F011a.md)、[F010](2026-12-28_F010.md)、[T207c](2026-12-03_T207c.md)｜資料：[data/{tag}.json](data/{tag}.json)

{head}

## 1. 目的

[F010](2026-12-28_F010.md) 發現取放任務的 RL 回合大多超過關節速度上限，來源是模型缺了轉子慣量與手指速度上限。
[F011a](2026-12-29_F011a.md) 補上兩者後，超限大幅減少，但現有 RL 模型的產能低於腳本，而且指令使馬達力矩飽和。這些模型都是在舊環境訓練的，不能代表「在正確的模型上訓練會怎樣」。

本項回答三個問題：

1. 在修正後的環境從頭訓練，學習會不會變差？
2. 新模型還會不會超速、使力矩飽和？
3. RL 取放的產能能不能高於腳本？

## 2. 模型與設定

### 2.1 訓練環境

`drivetrain.TRAIN_KW`，套用在 T204 的取放環境 `PlaceEnv`：

| 項目 | 原環境 | 訓練環境 | 依據 |
|---|---|---|---|
| 轉子反射慣量 | 無 | 文獻值（基座三軸 2.18、腕部 0.234 kg·m²） | [F011a](2026-12-29_F011a.md) |
| 單指速度上限 | 無（實際約 3.2 m/s） | 0.15 m/s | 夾爪規格，[F011a](2026-12-29_F011a.md) |
| 速度指令 | 每個控制步可任意跳變 | 每軸加速度有上限，步內等加速度，並加入加速度前饋 | §2.2 |
| 位置誤差夾限 | 各軸 {L['e_old']:.2f} rad | 每軸 {min(L['e_train']):.3f}–{max(L['e_train']):.3f} rad | 同一加速度除以 ω_n² |
| 鬆爪接觸修正 | 無 | 有 | [F003](2026-12-09_F003.md) |

策略的觀測、動作、獎勵都沒有改變。新選項預設關閉，原環境逐位元不變（`tests/test_models.py`、`tests/test_f011b.py`）。

### 2.2 加速度上限怎麼訂

馬達力矩扣掉重力後，每軸可用的加速度是 (τ_max − |g_j|)/(M_jj + D_j)。在工作區內取 {L['n']} 個工具朝下的姿態，用最小值的約一半當上限：

{W.limit_table(M)}

六軸同時以上限加速、慣量耦合取最壞符號時，力矩為額定的 {100 * L['worst_tau_ratio']:.0f} %（不含速度項與接觸力）。

速度指令的改變量整個向量等比縮放，TCP 的加速方向不變。設定點最多領先手臂預測位置一個誤差夾限；若改用步初位置計算，穩態速度會被限制在 e_max/Δt（關節 2 只剩 {L['e_train'][1] / 0.05:.2f} rad/s），這個錯誤在訓練前由測試發現並改正。

## 3. 方法

* **訓練**：T602 協定的第一段，SAC＋100 個腳本示範，0 → 112 000 步，種子 0–2，只換環境；示範也在訓練環境收集。三個行程平行，各 {min(wall):.0f}–{max(wall):.0f} 分鐘。
* **對照**：T602 三條 place 鏈在同一步數（112 000）的模型，舊環境、同種子、同協定，由 git 歷史取回。
* **測試**：T207 的 200 個情境。新模型在訓練環境；舊模型在原環境與訓練環境（直接移植）；T207 的最終模型在訓練環境；腳本在三種環境。
* **超限**：任一 2 ms 子步關節速度超過 180 deg/s。**嚴格判定**：超限即視為失敗（同 F010）。
* **有效產能**：成功件數除以全部回合占用的時間，失敗的時間也計入（同 T207c）。

判準寫在 `scripts/f011b_report.py` 檔頭，訓練前提交（`491d6c0`）：

* **T1 可訓練性**：50 000–110 000 步的 7 次固定評估平均成功率，以及段末模型在 200 情境的合併成功率，新 − 舊都 ≥ −0.10。
* **T2 物理合理性**：段末模型合併，超限回合 ≤ 10 %，力矩飽和的控制步 ≤ 1 %。
* **T3 產能**：最佳新模型對同環境腳本的有效產能比 > 1，原判定與嚴格判定都要成立。

可重現指令：

```bash
PYTHONPATH=. python3 scripts/f011b_report.py --limits
PYTHONPATH=. python3 scripts/f011b_report.py --train 0 1 2        # 3 行程
PYTHONPATH=. python3 scripts/f011b_report.py --eval               # 4 行程；舊 checkpoint 需先由 git 歷史取回（見 docs/PROGRESS.md）
PYTHONPATH=. python3 scripts/f011b_report.py --analyse
PYTHONPATH=.:scripts python3 scripts/f011b_media.py
PYTHONPATH=.:scripts python3 scripts/f011b_write_md.py
```

指令序列（策略每 50 ms 輸出一次）：TCP 速度 3 維 ＋ 夾爪開合 → DLS 換成關節速度 → 加速度限制 → 計算力矩內環。

## 4. 動畫

![舊模型與新模型](../media/{tag}.gif)

左：舊模型在原環境；右：同種子的新模型在訓練環境（種子 {an.get('seed_model', '—')}，情境 {'、'.join(str(x) for x in an.get('scenarios', []))}）。情境的選法見 `scripts/f011b_media.py`，不代表成功率比例。完整版：[MP4](../media/{tag}.mp4)。

![關節曲線](../media/{tag}_joint_curves.png)

## 5. 結果

### 5.1 可訓練性（T1 {ok(T1['hold'])}）

![學習曲線](../media/{tag}_curves.png)

{W.curve_table(M)}

* 灰底區間的平均成功率：舊 {sum(T1['window_old']) / 3:.3f} → 新 {sum(T1['window_new']) / 3:.3f}（差 {T1['d_window']:+.3f}）。
* 段末模型在 200 情境的合併成功率：舊 {T1['test_old']:.3f} → 新 {T1['test_new']:.3f}，差 {ci(T1['ci_test'])}。逐種子差：{'、'.join(ci(x, f='+.3f') for x in T1['d_seed'])}。
* 區間只含情境的抽樣誤差。每種環境只有三個訓練種子，種子之間的差異很大，所以這裡只能判斷有沒有明顯變差，不能說兩者相等。
{M['notes']['T1']}

### 5.2 速度與力矩（T2 {ok(T2['hold'])}）

{W.eval_table(M)}

![評估總覽](../media/{tag}_eval.png)

* 段末新模型合併：超限回合 {W.rt(T2['over'])}，力矩飽和的控制步 {100 * T2['sat_frac']:.2f} %。同步數的舊模型在原環境為 {100 * pool(ol, 'over'):.1f} % 與 {100 * sat(ol):.2f} %。
{M['notes']['T2']}

### 5.3 產能（T3 {ok(T3['hold'])}）

| 比較（最佳模型／同環境腳本） | 原判定 | 嚴格判定 |
|---|---:|---:|
| **新模型，訓練環境** | **{r['new']['ratio']:.2f}** | **{rs['new']['ratio']:.2f}** |
| 舊模型，原環境，同步數 | {r['old_base']['ratio']:.2f} | {rs['old_base']['ratio']:.2f} |
| 舊模型直接移植，同步數 | {r['old_train']['ratio']:.2f} | {rs['old_train']['ratio']:.2f} |
| T207 最終模型直接移植 | {r['t207_train']['ratio']:.2f} | {rs['t207_train']['ratio']:.2f} |

* 腳本基準：原環境 {sc['base']['t_cycle']:.2f} s、訓練環境 {sc['train']['t_cycle']:.2f} s，成功率 {100 * sc['base']['success']['rate']:.1f} % 與 {100 * sc['train']['success']['rate']:.1f} %。
{M['notes']['T3']}

## 6. 測試

{M.get('pytest', '（待填）')}

`tests/test_f011b.py`：預設逐位元不變、加速度限制與連續性、指令速度可達、亂數動作不飽和、腳本在訓練環境可完成、設定的依據、報告判準。

## 7. 問題與限制

{M['notes']['limits']}

## 8. 結論

{M['notes']['conclusion']}
"""
