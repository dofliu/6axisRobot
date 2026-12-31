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
    X1, X2, Fm = M["explore"]["E1"], M["explore"]["E2"], M["explore"]["fail"]
    ck, t7 = X2["train/t602_ckpt"]["rate_strict"], X2["train/t207_s1"]["rate_strict"]
    per = [ck["per"][f"t602_ckpt_s{s}"] for s in F.SEEDS]
    tn = [g for k, g in G.items() if k.startswith("train/")]
    n_tr, k_tr = sum(g["over"]["n"] for g in tn), sum(g["over"]["k"] for g in tn)
    assert k_tr == 0
    fm = [Fm[f"train/new_last_s{s}"] for s in F.SEEDS]
    rc = M["release_check"]
    e_ft, e_bt = X1["full>train/t602_ckpt_all"], X1["base>train/t602_ckpt_all"]
    return f"""# F011b 修正後手臂模型上的 RL 重新訓練與產能結論更新

日期：2026-12-31（Dof 08:42 指示，互動執行）｜相依：[F011a](2026-12-29_F011a.md)、[F010](2026-12-28_F010.md)、[T207c](2026-12-03_T207c.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **從頭重新訓練一段沒有得到更好的策略。比較有效的做法是替現有策略加上指令加速度限制：不必重新訓練，就能不超速、力矩不飽和，成功率也回升。**
>
> * **T1 可訓練性 {ok(T1['hold'])}**：同樣 112 000 步，段末成功率由舊環境的 {T1['test_old']:.3f} 降為 {T1['test_new']:.3f}。約 {100 * sum(x['at_goal'] for x in fm) / sum(x['fail'] for x in fm):.0f} % 的失敗是物件已送到目標，但沒有放開夾爪。
> * **T2 物理合理性 {ok(T2['hold'])}**：新模型 {T2['over']['n']} 回合有 {T2['over']['k']} 次超限，力矩飽和的控制步 {100 * T2['sat_frac']:.2f} %。
> * **T3 產能 {ok(T3['hold'])}**：最佳新模型的有效產能只有腳本的 {r['new']['ratio']:.2f} 倍。
> * **看到結果後加做的移植試驗**：舊環境訓練的策略直接放進修正後、加了指令限制的環境，{n_tr:,} 回合（含新模型與腳本）沒有任何超限。
>   T207 最佳模型的產能是腳本的 {t7['ratio']:.2f} 倍 [{t7['lo']:.2f}, {t7['hi']:.2f}]，分不出高低；T602 訓練最久的三個策略平均 {ck['ratio']:.2f} 倍 [{ck['lo']:.2f}, {ck['hi']:.2f}]，但三個種子是 {per[0]:.2f}、{per[1]:.2f}、{per[2]:.2f} 倍，差異很大。
>
> 因此 T207c 的「RL 取放產能 1.62 倍」仍不可引用；目前能說的是「有些訓練種子快於腳本，有些慢得多，而且成功率都低於腳本的 100 %」。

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
PYTHONPATH=. python3 scripts/f011b_report.py --eval               # 4 行程約 15 分鐘；舊 checkpoint 自動由 git 歷史取回
PYTHONPATH=. python3 scripts/f011b_report.py --extra              # 探索性移植評估，4 行程約 15 分鐘
PYTHONPATH=. python3 scripts/f011b_report.py --analyse
PYTHONPATH=.:scripts python3 scripts/f011b_media.py
PYTHONPATH=.:scripts python3 scripts/f011b_write_md.py
```

指令序列（策略每 50 ms 輸出一次）：TCP 速度 3 維 ＋ 夾爪開合 → DLS 換成關節速度 → 加速度限制 → 計算力矩內環。

## 4. 動畫

![三種策略對照](../media/{tag}.gif)

左：舊模型（112 000 步）在原環境；中：同種子的新模型在訓練環境；右：T602 最新策略移植到訓練環境（種子 {an.get('seed_model', '—')}）。
情境 {an['scenarios'][0]} 三者都成功；情境 {an['scenarios'][-1]} 的新模型把物件送到目標卻沒有放開。情境的選法見 `scripts/f011b_media.py`，不代表成功率比例。完整版：[MP4](../media/{tag}.mp4)。

![關節曲線](../media/{tag}_joint_curves.png)

## 5. 結果

### 5.1 可訓練性（T1 {ok(T1['hold'])}）

![學習曲線](../media/{tag}_curves.png)

{W.curve_table(M)}

* 灰底區間的平均成功率：舊 {sum(T1['window_old']) / 3:.3f} → 新 {sum(T1['window_new']) / 3:.3f}（差 {T1['d_window']:+.3f}）。
* 段末模型在 200 情境的合併成功率：舊 {T1['test_old']:.3f} → 新 {T1['test_new']:.3f}，差 {ci(T1['ci_test'])}。逐種子差：{'、'.join(ci(x, f='+.3f') for x in T1['d_seed'])}。
* 區間只含情境的抽樣誤差。每種環境只有三個訓練種子，種子之間的差異很大，所以這裡只能判斷有沒有明顯變差，不能說兩者相等。
* **失敗的樣子**：段末模型失敗的回合中，物件離目標不到 20 mm 的有 {fm[0]['at_goal']}/{fm[0]['fail']}、{fm[1]['at_goal']}/{fm[1]['fail']}、{fm[2]['at_goal']}/{fm[2]['fail']}（種子 0–2）。逐回合檢查前 {rc[0]['n']} 個情境，在目標處失敗的 {sum(x['at_goal'] for x in rc)} 回合，結束時夾爪指令{'全部' if all(x['at_goal'] == x['at_goal_closed'] for x in rc) else '多數'}仍是閉合。
* 平均回報（50 000–110 000 步）沒有這麼大的差別：舊 {'／'.join(f'{x:.0f}' for x in T1['return_old'])}，新 {'／'.join(f'{x:.0f}' for x in T1['return_new'])}。看起來抓取與搬運的學習進度相近，差別集中在最後的放開。
* 可能的原因是手指限速使放開變慢、獎勵延後，但沒有做試驗確認。
* 段末只是單一時間點，起伏很大：種子 1 在 100 000 步的評估是 {next(p['success_rate'] for p in M['curve_new']['1'] if p['timesteps'] == 100_000):.2f}，110 000 步降為 {next(p['success_rate'] for p in M['curve_new']['1'] if p['timesteps'] == 110_000):.2f}。區間平均的差在容許範圍內，段末的差超過。依事先判準仍判定變差。

### 5.2 速度與力矩（T2 {ok(T2['hold'])}）

{W.eval_table(M)}

![評估總覽](../media/{tag}_eval.png)

* 段末新模型合併：超限回合 {W.rt(T2['over'])}，力矩飽和的控制步 {100 * T2['sat_frac']:.2f} %。同步數的舊模型在原環境為 {100 * pool(ol, 'over'):.1f} % 與 {100 * sat(ol):.2f} %。
* 直接移植的舊模型同樣沒有超限，所以超限消失不是重新訓練的效果，而是來自環境。其中轉子慣量與手指限速已去掉大部分超限（F011a；本項的 T602 最新策略在該條件為 {sum(G[f'full/t602_ckpt_s{s}']['over']['k'] for s in F.SEEDS)}/600），指令限制去掉剩下的部分，並使力矩不再飽和（§5.4）。

### 5.3 產能（T3 {ok(T3['hold'])}）

| 比較（最佳模型／同環境腳本） | 原判定 | 嚴格判定 |
|---|---:|---:|
| **新模型，訓練環境** | **{r['new']['ratio']:.2f}** | **{rs['new']['ratio']:.2f}** |
| 舊模型，原環境，同步數 | {r['old_base']['ratio']:.2f} | {rs['old_base']['ratio']:.2f} |
| 舊模型直接移植，同步數 | {r['old_train']['ratio']:.2f} | {rs['old_train']['ratio']:.2f} |
| T207 最終模型直接移植 | {r['t207_train']['ratio']:.2f} | {rs['t207_train']['ratio']:.2f} |

* 腳本基準：原環境 {sc['base']['t_cycle']:.2f} s、訓練環境 {sc['train']['t_cycle']:.2f} s，成功率 {100 * sc['base']['success']['rate']:.1f} % 與 {100 * sc['train']['success']['rate']:.1f} %。
* 新模型只訓練一段。舊鏈在這個步數的產能也低於腳本，所以 T3 不成立有一部分是步數不足。

### 5.4 移植舊策略（探索性，看到 T1–T3 後加做）

問題與統計方法在執行前寫定（檔頭），但這是看到結果後才決定做的，不屬於事先判準。

![移植結果](../media/{tag}_transfer.png)

{W.transfer_table(M)}

產能比的區間以情境重抽 10 000 次得到，**只含情境的抽樣誤差**。三個種子的差異遠大於這個區間，所以不能推論「一般而言 RL 比腳本快」。

指令限制的影響：

{W.step_table(M)}

* 只有轉子慣量與手指限速時（F011a 的條件），T602 最新策略的成功率比原環境低很多，而且力矩常常飽和。再加上指令限制，成功率 {ci(e_ft)}，力矩幾乎不再飽和。
* 但和原環境相比仍有損失：成功率 {ci(e_bt)}，種子 0 下降最多（{X1['base>train/t602_ckpt_s0']['a']:.3f} → {X1['base>train/t602_ckpt_s0']['b']:.3f}）。表中訓練越久的策略，移植的損失越大；可能是越來越依賴原環境的動態，沒有驗證。
* 「指令限制」包含加速度上限、位置誤差夾限、加速度前饋與鬆爪修正，沒有分開測試。

## 6. 測試

{M.get('pytest', '（待填）')}

`tests/test_f011b.py`：預設逐位元不變、加速度限制與連續性、指令速度可達、亂數動作不飽和、腳本在訓練環境可完成、設定的依據、報告判準。

## 7. 問題與限制

* 只做了 place。pick、randplace 的產能結論沒有重新評估，仍依 [F011a](2026-12-29_F011a.md)：不可引用。
* 每種條件只有三個訓練種子，種子間差異很大。
* 新模型只訓練 112 000 步，不能說在修正後環境訓練更久會怎樣。
* 訓練時間 {max(wall):.0f} 分鐘，超過每次約 40 分鐘的上限。**更正（2026-12-31，[F011c](2026-12-31_F011c.md)）**：原先寫「原因是第 4 個核心同時在跑對照組評估」，但 F011c 沒有並行其他工作時每步時間也相近（19.6 ms，本項 18.9–19.2 ms），所以這不是主因；這兩次的 CPU 較慢（2.10 GHz，T602 為 2.30 GHz），新環境的計算也較多。
* 有效產能沒有計入失敗後的人工處理時間；RL 的失敗率較高，計入後比值會更低。
* 轉子慣量是文獻值，不是實機量測。

## 8. 結論

判準：T1 {ok(T1['hold'])}、T2 {ok(T2['hold'])}、T3 {ok(T3['hold'])}。

1. **指令加速度限制應與修正後的模型一起使用。** 轉子慣量與手指限速去掉大部分超速，指令限制則讓力矩不再飽和，並使 T602 最新策略的成功率回升 {100 * e_ft['diff']:.1f} 個百分點，都不需要重新訓練。之後的 RL 取放任務一律使用 `TRAIN_KW`。
2. **不建議從頭訓練。** 一段 112 000 步只得到 {T1['test_new']:.3f} 的成功率，而現成的 T602 策略移植後平均已有 {e_bt['b']:.3f}。
3. **T207 的產能結論更新**：place 的 RL 產能由「1.62 倍」改為「T207 模型與腳本分不出高低；訓練更久的策略依種子為 {min(per):.2f}–{max(per):.2f} 倍」。成功率以腳本最高的結論不變。
4. **下一步建議（待 Dof 決定）**：T602 剩餘的 48 段不要再用原環境訓練；改為從 T602 現有的 place checkpoint，在 `TRAIN_KW` 環境接續訓練一段（3 條鏈、一次執行），看能不能補回移植的損失。
"""
