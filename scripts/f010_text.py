"""F010 報告全文（由 f010_write_md.py 呼叫）。"""

from __future__ import annotations

import f010_report as F
import f010_write_md as W
import numpy as np

from sixaxis import compare as C
from sixaxis import speedaudit as A


def render(M: dict, pytest: str) -> str:
    S, mech, J, JS, B = M["summary"], M["mechanism"], M["judge"]["t207"], M["judge"]["slow"], M["bench"]
    rl = W.pooled_first(M, "t207", W.TESTED)
    n_over, n_short = W.coarse(M)
    seen = W.sampled_over(M)
    rep = M["repro"]
    n_rep, k_rep = (sum(v[k] for v in rep.values()) for k in ("n", "identical"))
    trad = {t: S["t207"][t][C.TRAD[t]] for t in C.TASKS}
    slow_all = np.array([[S["slow"][t][n]["success"]["rate"], S["t207"][t][n]["success"]["rate"]] for t, n in W.TESTED])
    A_, md = M.get("anim"), []
    e0, e1 = (A_["episodes"] if A_ else (None, None))
    trad_over = "、".join(f"{t} {s['over']['k']}/200" for t, s in trad.items())
    changed = [k for k in ("J1", "J2", "J3", "J4") if not J["hold"][k]]
    changed_s = [k for k in ("J1", "J3", "J4") if not JS["hold"][k]]
    P = M["pooled"]
    md.append(f"""# F010 稽核：RL 回合的關節速度超限

日期：2026-12-28（台北 14:37 排程，開發執行）｜相依：無（問題於 [F009a](2026-12-27_F009a.md) §5.5 發現）｜資料：[data/{M['tag']}.json](data/{M['tag']}.json)

{P['headline']}

## 1. 目的

RL 環境只限制 TCP 速度指令與關節力矩，沒有限制實際的關節速度；[T207a](2026-12-02_T207a.md) 的比較也只報告力矩使用率。
[F009a](2026-12-27_F009a.md) 在 20 個驗證情境中，看到部分 RL 回合的關節速度超過模型上限 180 deg/s。
本項在 T207 的同一批 200 個測試情境，對五個任務的傳統基準與最終 RL 模型逐 2 ms 子步量測關節速度，回答：

1. 超限有多普遍、發生在什麼時候、原因是什麼？
2. 把超限視為失敗時，[T207](2026-12-03_T207c.md) 的結論是否改變？
3. 環境是否需要速度上限？

## 2. 方法

### 2.1 上限與判定

上限取模型參數 `RobotParams.qd_max`，每軸 180 deg/s，與 Universal Robots 的 UR5 技術規格表相同
（六軸的 Maximum speed 都是 ± 180°/Sec.，[PDF](https://www.universal-robots.com/media/1801303/eng_199901_ur5_tech_spec_web_a4.pdf)）。
實機上這是安全功能：UR 使用手冊的 SF4 Joint Speed Limit 寫明 “A robot stop will be initiated to prevent exceeding any limit”
（[手冊](https://www.universal-robots.com/manuals/EN/HTML/SW10_11/Content/prod-usr-man/complianceUR5e/safetyFunctionsAndinterfaces/safety_functions_table1.htm)）。
因此**主要判定**為：整回合任一子步、任一關節 |q̇| > 180 deg/s，該回合即視為失敗。傳統方法與 RL 同樣套用。
手冊的公開表格沒有寫實機量測速度的濾波與偵測時間，所以另做門檻與持續時間的敏感度分析（§5.5）。

### 2.2 量測

`sixaxis/speedaudit.py` 的 `SpeedMeter` 掛在環境既有的 `substep_cb`，每次 `stepSimulation` 之後讀取關節速度、接觸點與手指速度，不改變模擬。
一個事件是連續超限的子步區間。事件的原因看起點前 1/ω_n（ω_n = 25 rad/s 時 40 ms）內出現過的接觸：
內環誤差動態 ë + 2ω_n ė + ω_n² e = d(t) 對脈衝的速度響應為 ė = d₀(1 − ω_n t)e^(−ω_n t)，在 t = 1/ω_n 過零，更早的衝量已沒有同向貢獻。
事件起點在夾爪閉合指令後 100 ms 內、且窗內有夾爪–物件接觸者，歸為「閉合撞擊」。

### 2.3 事先訂定的判準

以下判準寫在 `scripts/f010_report.py` 檔頭，於 200 情境評估前提交（`2e45cb3`）。任一項翻轉即視為「T207 結論改變」：

* **J1** 成功率排序：每個 RL 模型對傳統基準的 McNemar 檢定，方向與是否顯著（p < 0.05）與原判定相同。
* **J2** 「簡單自由空間動作 RL 可用」：reach 四個模型對規劃器的配對成功率差，95 % 區間下界 ≥ −0.05。
* **J3** 「RL 成功時週期較短」：兩方法皆（嚴格）成功的情境中，週期差 < 0，且配對 t 與 Wilcoxon 都 p < 0.05；少於 20 個情境記為無法判定。
* **J4** 「把失敗時間計入後，最佳 RL 的有效產能高於傳統」（T207c 的同一公式；reach／pick／place／randplace）。

### 2.4 機制假說與檢驗

正式評估前，先以 5 個模型 × 6 個驗證種子做煙霧測試，多數 RL 回合在夾爪閉合的瞬間超限。
[T601b1](2026-12-20_T601b1.md) 記錄過手指以約 4 m/s 撞上物件，因為 PyBullet 沒有強制 URDF 的 0.15 m/s 速度上限。
於是在評估前寫下假說：**物件偏離兩指中線時，高速手指只從一側撞上，衝量經過 TCP 到腕軸的力臂，使腕部關節瞬間加速。**以三種方式檢驗：

* 受控試驗台：手臂靜止在取物姿態、只閉合夾爪，掃描偏心量與手指速度上限。
* 剛體衝量預測：Δq̇ = M(q)⁻¹ J_vᵀ ŷ P，衝量取兩指動量 P = 2 m_f v。
* 反事實：同策略、同 200 情境，只把手指速度限制在 0.15 m/s（夾持力上限、增益、目標不變；策略沒有重新訓練）。
  事先門檻：pick／place／randplace 的 {mech['n_models']} 個 RL 模型合併，超限回合比例相對降低 ≥ 50 % 即支持假說。

## 3. 可重現指令

```bash
PYTHONPATH=. python3 scripts/f010_report.py --eval            # 200 情境評估（4 行程，本次 {M['eval_wall_s'] / 60:.0f} 分鐘）
PYTHONPATH=. python3 scripts/f010_report.py --bench           # 受控試驗台與衝量預測
PYTHONPATH=.:scripts python3 scripts/f010_media.py            # 圖與動畫
PYTHONPATH=.:scripts python3 scripts/f010_write_md.py         # 本報告
python3 -m pytest tests/test_speedaudit.py
```

環境：Python 3.13、numpy {M['numpy']}、torch {M['torch']}、PyBullet 3.2.7。

## 4. 執行序列

1. T207a 的 5 任務 × 19 方法，各 200 情境（種子 1000–1199），以 `run_compare_episode` 加上 `SpeedMeter` 重跑。
2. 次要對象：[T602](2026-12-27_T602_r8.md) 的 2× 預算點快照（place、randplace 各 3 條鏈）。
3. 反事實（手指 ≤ 0.15 m/s）：13 個使用夾爪的方法。obstplace 的規劃器每回合要重新規劃、耗時長，沒有納入反事實。
4. 物理步長減半（1 ms）：pick、place、randplace 的傳統基準與最佳 RL。
5. 受控試驗台：{len(F.BENCH_Y)} 個偏心量 × {len(F.BENCH_V)} 種手指速度上限。

**管線檢查**：T207a 的 {n_rep:,} 回合中 {k_rep:,} 回合的成敗、碰撞、週期、精度、能耗、力矩使用率與步數完全相同{P['repro_note']}

## 5. 量化結果

### 5.1 超限的普遍程度

{W.over_table(M, 't207')}

「參考速度」是內環收到的關節速度指令 |Δq_ref|/Δt。{P['ref_note']}

{P['coarse_note'].format(n=n_over, k=n_short, seen=100 * seen)}

### 5.2 發生時機與原因

{W.cause_table(M, 't207')}

{P['cause_note']}

第一次閉合當下的偏心量（工具座標的閉合方向）與閉合後 100 ms 內的峰值：

{W.close_table(M)}

{P['close_note']}

### 5.3 超限即視為失敗時的成功率

{W.strict_table(M)}

### 5.4 T207 的結論是否改變

{W.judge_table(M, 't207')}

{P['judge_note']}

### 5.5 敏感度：門檻與持續時間

以下只描述，不進入判定。各欄為「符合該條件的超限視為失敗」時的成功率。

{W.sens_table(M)}

{P['sens_note']}

### 5.6 機制檢驗

**受控試驗台**（手臂靜止、方塊 0.2 kg、夾持力 40 N；表內為關節速度峰值 deg/s，粗體＝超限；y 為偏心量 mm）：

{W.bench_table(M)}

{P['bench_note']}

**反事實：手指 ≤ 0.15 m/s**

{W.slow_table(M)}

{P['slow_note']}

反事實條件下重算同一組判準（傳統與 RL 都用限速後的結果；不取代 §5.4 的主要判定）：

{W.judge_table(M, 'slow')}

{P['slow_judge_note']}

### 5.7 T602 的 2× 快照

{W.over_table(M, 't602')}

{P['t602_note']}

### 5.8 物理步長減半

{W.fine_table(M)}

{P['fine_note']}

## 6. 圖表與動畫

![每回合關節速度峰值](../media/{M['tag']}_peaks.png)

![三種判定的成功率](../media/{M['tag']}_success.png)

![受控試驗台與 200 情境的偏心量](../media/{M['tag']}_mechanism.png)
""")
    if A_:
        ev = e0["event"]
        md.append(f"""
動畫（`{A_['name']}`，情境 {A_['seed']}；左：原夾爪模型，右：手指 ≤ 0.15 m/s；閉合前後為 4 ms 間隔的慢動作）：
[MP4](../media/{M['tag']}.mp4)、[GIF](../media/{M['tag']}.gif)

![動畫](../media/{M['tag']}.gif)

選法：兩個條件都成功、原模型超限而限速後不超限的情境中，峰值最接近「成功且超限回合」中位數者。
原模型在 {ev['t']:.3f} s 由 q{ev['joint']} 先超限，峰值 {e0['peak']:.0f} deg/s、持續 {ev['ms']:.0f} ms，終點誤差 {e0['e_xy_mm']:.1f} mm；
限速後峰值 {e1['peak']:.0f} deg/s，終點誤差 {e1['e_xy_mm']:.1f} mm。

![關鍵畫面](../media/{M['tag']}_key.png)

![關節角、速度、力矩與物件誤差](../media/{M['tag']}_joint_curves.png)
""")
    md.append(f"""
## 7. 測試

`tests/test_speedaudit.py` 10 項：量測只讀（掛載前後逐位元相同、hook 還原）；自由空間的已知初速事件長度與誤差動態解析解一致；接觸旗標；
偏心閉合超限而對中不超限、限速後不超限且夾持力仍為 40 N；衝量響應與數值 Jacobian 一致；嚴格判定的定義不改寫輸入；
JSON 的彙總與判定可由逐回合資料重算、報告可由 JSON 逐字重建。全套：{pytest}

## 8. 問題與限制

{P['limits']}

## 9. 結論

{P['conclusion']}

## 10. 建議與後續

{P['advice']}
""")
    _ = (slow_all, trad_over, changed, changed_s, rl, B, A)
    return "".join(md)
