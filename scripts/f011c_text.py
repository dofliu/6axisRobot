"""F011c 報告全文（由 f011c_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import f011c_segment as S
import f011c_write_md as W


def ok(b: bool) -> str:
    return "成立" if b else "**不成立**"


def body(M: dict) -> str:
    C, T, J, R, H, G = M["compare"], M["test"], M["decision"], M["ratio"], M["handling"], M["groups"]
    K, tag, late, early = W.K, S.TAG, C["late"], C["early"]
    ci, mean = W.ci, lambda d: sum(d[k] for k in W.K) / 3
    base, st, en, be = mean(M["base_test"]), T["end"]["a"], T["end"]["b"], T["best"]["b"]
    rc = {q: M["ratio_chain"][q] for q in ("end", "best")}
    f = lambda e: f"{e['ratio']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}]"  # noqa: E731
    wall = [M["train"][k]["wall_s"] / 60 for k in K]
    sb = "／".join(f"{G[f'test/best_s{k}']['success']['rate']:.3f}" for k in K)
    s2 = [r for r in M["rows"]["test/end_s2"] if not r["success"]]
    assert not J["continue"] and not J["D2"] and J["D1"] and J["D3"] and not J["D4"]
    assert M["start_same_as_f011b"]
    return f"""# F011c 由 T602 的 place checkpoint 在修正後環境接續訓練一段

日期：2026-12-31（Dof 18:25 同意，互動執行）｜相依：[F011b](2026-12-31_F011b.md)、[F009b](2026-12-28_F009b.md)、[T207c](2026-12-03_T207c.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **依訓練前訂的判準不通過，T602 停在目前的預算點收尾。續訓平均有改善，但各訓練鏈方向不一致。**
>
> * 三條鏈在修正後環境各接續 112 000 步。驗證集的後段平均比直接移植高 {ci(late['pooled'])}，剛好超過 +0.05 的門檻；但種子 2 下降 {-late['chain']['2']['diff']:.3f}，略超過「任一鏈最多下降 0.05」的門檻。兩項都離門檻很近。
> * 這三條鏈中，移植損失越大的，續訓越有用：種子 0 {ci(late['chain']['0'])}，種子 1 {ci(late['chain']['1'])}，種子 2 {ci(late['chain']['2'])}。
> * 續訓一開始都先大幅下降（前 40 000 步平均 {ci(early['pooled'])}），約 60 000 步後才回到原來的水準。
> * **挑選存檔很重要**：以固定評估集挑出的段內最佳策略，在測試情境的成功率為 {sb}，有效產能是腳本的 {rc['best']['0']['ratio']:.2f}／{rc['best']['1']['ratio']:.2f}／{rc['best']['2']['ratio']:.2f} 倍，600 回合沒有超速。段末策略則是 {rc['end']['0']['ratio']:.2f}／{rc['end']['1']['ratio']:.2f}／{rc['end']['2']['ratio']:.2f} 倍。
> * 這個產能優勢有條件：RL 仍有約 {100 * (1 - be):.0f} % 失敗，如果每次失敗平均要多花 {H['best']['all']:.0f} 秒以上處理，優勢就消失。

## 1. 目的

[F011b](2026-12-31_F011b.md) 發現：舊環境訓練的 T602 策略放進修正後的環境（轉子慣量、手指限速、指令加速度限制）就不再超速，但 200 個測試情境的平均成功率由 {base:.3f} 降為 {st:.3f}。
Dof 同意不再於舊環境訓練 T602 剩餘的 48 段。本項檢驗替代做法：由現有 checkpoint 在新環境接續訓練一段，能不能補回移植損失。

## 2. 方法

### 2.1 訓練

| 項目 | 內容 |
|---|---|
| 起點 | `models/t602/place_s{{0,1,2}}_ckpt.pt`，560 000／560 000／448 000 步（舊環境訓練） |
| 環境 | `PlaceEnv(**drivetrain.TRAIN_KW)`，同 F011b |
| 協定 | T602 的下一段，112 000 步：actor、critic、log α 接續，Adam 動差重設；100 個腳本示範在新環境重新收集；**回放緩衝從空白開始**，不接舊環境的轉移（動態不同） |
| 模型 | `models/f011c/`（段末 checkpoint、段內最佳、40 000 筆轉移） |
| 時間 | 3 行程平行，沒有並行其他工作，各 {min(wall):.0f}–{max(wall):.0f} 分鐘 |

### 2.2 評估與判準

單一時間點的成功率起伏可達 0.2 以上（[F009a](2026-12-27_F009a.md)），所以主要看**後段平均**：段起點後約 60 000、80 000、100 000 步與段末，共 4 個時間點，在 200 個驗證情境（種子 7000–7199）的平均成功率。
對照是同一個 checkpoint 不續訓、直接移植，同情境配對。產能另以 T207 的 200 個測試情境（1000–1199）評估。

判準寫在 `scripts/f011c_segment.py` 檔頭，訓練前提交（`a032181`）：

| 判準 | 內容 | 結果 |
|---|---|---|
| D1 補回損失 | 後段平均 − 直接移植，三鏈平均 ≥ +0.05，95 % 區間下界 > 0 | {ci(late['pooled'])}，{ok(J['D1'])} |
| D2 沒有鏈變差 | 每條鏈 ≥ −0.05 | {'／'.join(f"{late['chain'][k]['diff']:+.3f}" for k in K)}，{ok(J['D2'])} |
| D3 物理合理性 | 段末策略超速回合與力矩飽和控制步都 ≤ 1 % | {M['phys']['over']['k']}/{M['phys']['over']['n']}、{100 * M['phys']['sat_frac']:.2f} %，{ok(J['D3'])} |
| D4 產能（另外判定） | 段末策略三鏈都高於腳本，平均的區間下界 > 1 | {'／'.join(f"{rc['end'][k]['ratio']:.2f}" for k in K)}，{ok(J['D4'])} |

D1–D3 都成立才建議 T602 改在新環境繼續。D2 不成立，所以結論是 **T602 停在目前的預算點收尾**。

### 2.3 可重現指令

```bash
PYTHONPATH=. python3 scripts/f011c_segment.py --train      # 3 行程，約 45 分鐘
PYTHONPATH=. python3 scripts/f011c_segment.py --eval       # 4 行程，約 22 分鐘
PYTHONPATH=. python3 scripts/f011c_segment.py --analyse
PYTHONPATH=.:scripts python3 scripts/f011c_media.py
PYTHONPATH=.:scripts python3 scripts/f011c_write_md.py
```

指令序列（策略每 50 ms 輸出一次）：TCP 速度 3 維＋夾爪開合 → 關節速度 → 加速度限制 → 計算力矩內環。

## 3. 動畫

![直接移植與續訓後](../media/{tag}.gif)

左：直接移植；右：續訓後的段末策略（種子 {M['anim']['seed_model']}，成功率變化最大的鏈）。情境 {M['anim']['scenarios'][0]} 左敗右成，情境 {M['anim']['scenarios'][-1]} 左成右敗，不代表比例。完整版：[MP4](../media/{tag}.mp4)。

![關節曲線](../media/{tag}_joint_curves.png)

## 4. 結果

### 4.1 續訓過程（驗證集）

![續訓過程](../media/{tag}_curve.png)

{W.val_table(M)}

「舊環境」是同一個 checkpoint 在原環境的成功率（[F009b](2026-12-28_F009b.md)），沒有檢查超速，只供參考。

* **先降後升**：三條鏈在 P1 都下降，幅度 {min(C['start'][k] - C['points']['P1'][k] for k in K):.2f}–{max(C['start'][k] - C['points']['P1'][k] for k in K):.2f}。T602 在舊環境接續 place 時，段初兩點平均也下降 {-M['old_dip']:.2f}（[F009b](2026-12-28_F009b.md)），這次是 {-early['pooled']['diff']:.2f}。每段開始都清空回放緩衝，這次又同時換了環境，兩者的影響沒有分開。
* **段末不代表整段**：種子 2 在 P4 是 {C['points']['P4']['2']:.3f}，段末降到 {C['points']['end']['2']:.3f}。
* 三條鏈訓練中的固定評估（每次 50 情境，用來挑選段內最佳）：

{W.curve_table(M)}

### 4.2 測試情境

![測試情境](../media/{tag}_eval.png)

{W.test_table(M)}

* 三鏈平均成功率：直接移植 {st:.3f} → 段末 {en:.3f}（{ci(T['end']['pooled'])}）→ 段內最佳 {be:.3f}（{ci(T['best']['pooled'])}）。舊環境為 {base:.3f}。
* 種子 2 的段末策略失敗 {len(s2)} 回合，其中 {sum(r['acc_mm'] < 20 for r in s2)} 回合物件已在目標 20 mm 內，和 F011b 的「到位不放開」相同。
* 直接移植的成敗與 F011b 逐情境相同。

### 4.3 產能：段內最佳策略（不在判準內）

「段內最佳」依固定評估集（種子 5000–5049）挑選，和測試情境不重疊，也是 T207 選模型的方法。它在訓練前就排入評估，但判準用的是段末，所以這裡只作為補充結果。

| 策略 | 種子 0 | 種子 1 | 種子 2 | 平均 |
|---|---:|---:|---:|---:|
| 直接移植 | {' | '.join(f(M['ratio_chain']['start'][k]) for k in K)} | {f(R['start']['rate_strict'])} |
| 續訓後，段末 | {' | '.join(f(rc['end'][k]) for k in K)} | {f(R['end']['rate_strict'])} |
| 續訓後，段內最佳 | {' | '.join(f(rc['best'][k]) for k in K)} | {f(R['best']['rate_strict'])} |

數值是對腳本的有效產能比；區間只含情境的抽樣誤差，不含訓練種子間的差異。

* 段內最佳的三條鏈都高於 1，但種子 0 的區間下界是 {rc['best']['0']['lo']:.3f}，不能說它確定快於腳本。
* **失敗處理時間是關鍵**（看到結果後加做的換算）：上表只計失敗回合本身的時間，沒有計人工或重試的處理時間。設每次失敗另加 X 秒，RL 與腳本打平的 X 是：

| 策略 | 種子 0 | 種子 1 | 種子 2 | 三鏈合併 |
|---|---:|---:|---:|---:|
| 直接移植 | {' | '.join(f"{H['start'][k]:.1f}" for k in K)} | {H['start']['all']:.1f} |
| 續訓後，段末 | {' | '.join(f"{H['end'][k]:.1f}" for k in K)} | {H['end']['all']:.1f} |
| 續訓後，段內最佳 | {' | '.join(f"{H['best'][k]:.1f}" for k in K)} | {H['best']['all']:.1f} |

  負值表示不計處理時間就已經比腳本慢。工作站班次假設人員處理一次取料失敗要 90 s（[T305b](2026-12-09_T305b.md)），遠大於這些數值；所以失敗必須能自動重試、不需要人員，RL 才可能有產能優勢。

## 5. 測試

{M.get('pytest', '（待填）')}

`tests/test_f011c.py`：時間點與段邊界、判準的計算、起點檔案與紀錄、報告數值重算、模型重現。

## 6. 問題與限制

* 判準 D1 只超過門檻 {late['pooled']['diff'] - 0.05:.3f}，D2 只差 {-late['chain']['2']['diff'] - 0.05:.3f}。換一組種子，兩者都可能翻轉；判準是事先訂的，所以不修改。
* 續訓同時多了 112 000 步，無法分開「適應新環境」與「訓練更久」。
* 平均改善主要來自種子 0。只有三條鏈，不能推論續訓一般都有用。
* 每段 {min(wall):.0f}–{max(wall):.0f} 分鐘，超過每次約 40 分鐘的上限。沒有並行其他工作，所以 F011b 報告原先寫的原因不對，已更正。之後在這個環境訓練，段長改為約 96 000 步。
* 只做了 place，pick、randplace 沒有重新評估。

## 7. 結論與後續

1. **T602 停在目前的預算點收尾**（依判準）。下一步是寫 T602 的最終縮放結論，不再訓練。
2. **T207c 的 place 產能結論更新**：在修正後環境，續訓後以評估集挑選的策略，成功率 {sb}，產能是腳本的 {rc['best']['0']['ratio']:.2f}–{rc['best']['2']['ratio'] if rc['best']['2']['ratio'] > rc['best']['1']['ratio'] else rc['best']['1']['ratio']:.2f} 倍，而且沒有超速。
   引用時必須同時說明：成功率低於腳本的 100 %；每次失敗的額外處理時間超過約 {H['best']['all']:.0f} 秒就沒有優勢；段末策略沒有通過事先判準。
3. **對 T603、T604 的建議**：由現有策略在 `TRAIN_KW` 接續比從頭訓練好（F011b 從頭訓練 112 000 步只有 0.145），但至少要訓練 60 000 步以上才會回到原水準，而且要以評估集挑選存檔，不要直接用段末。
"""
