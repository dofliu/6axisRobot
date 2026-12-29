"""T605 報告全文（由 t605_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import numpy as np
import t605_report as R
import t605_write_md as W

from sixaxis import learndetect as L


def r1(x: dict, key: str = "tpr") -> str:
    return f"{100 * x[key]:.1f} %"


def cases_table(M: dict) -> str:
    C = M["test"]["cases"]
    rows = ["| 類別 | 漏報 | 其中任務仍成功 | 過早報警 | 無事件誤報 | 誤報中 T208b 也誤報 | 誤報中任務成功的回合 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in L.KINDS:
        c = C[k]
        m = [x for x in c if x["type"] == "miss"]
        f = [x for x in c if x["type"] != "miss"]
        rows.append(f"| {W.KN[k]} | {len(m)} | {sum(x['success'] for x in m)} | {sum(x['type'] == 'early' for x in f)} | {sum(x['type'] == 'false' for x in f)} | "
                    f"{sum(x['t208b_false'] for x in f)} | {sum(x['success'] for x in f)} |")
    return "\n".join(rows)


def adopt_table(M: dict) -> str:
    yn = {True: "成立", False: "不成立"}
    rows = ["| 類別 | P1（勝過 T208b） | P3（勝過重新調整的門檻） | 沒看過的故障中，命中率低於 T208b 的 | 採用 |", "|---|---|---|---|---|"]
    for k in L.KINDS:
        a = W.adopt(M, k)
        rows.append(f"| {W.KN[k]} | {yn[a['P1']]} | {yn[a['P3']]} | {len(a['lofo_bad'])}/{a['lofo_n']} 種" + (f"（{'、'.join(W.FN[f] for f in a['lofo_bad'])}）" if a["lofo_bad"] else "")
                    + f" | {'是' if a['ok'] else '否'} |")
    return "\n".join(rows)


def adapt_table(M: dict) -> str:
    a = M["explore"]["adapt"]
    nm = {"t208b": "T208b 門檻法（不變）", "0": "學習式，不調整", "recal": "學習式，只用新模型 50 個種子重選門檻", "10": "加入新模型 10 個種子（60 回合）重訓",
          "25": "加入 25 個種子（150 回合）重訓", "50": "加入 50 個種子（300 回合）重訓"}
    rows = ["| 偵測器（滑落） | 命中／事件 | 命中率 | 誤報／回合 | 誤報率 |", "|---|---:|---:|---:|---:|"]
    for k, n in nm.items():
        x = a[k]
        rows.append(f"| {n} | {x['hit']}/{x['n_event']} | {r1(x)} | {x['false']}/{x['n']} | {r1(x, 'fpr')} |")
    return "\n".join(rows)


def shift_table(M: dict) -> str:
    S = M["test"]["shift"]
    rows = ["| 偵測器 | 抓取失敗：命中率／誤報率 | 滑落：命中率／誤報率 | 碰撞：命中率／誤報率 |", "|---|---:|---:|---:|"]
    for n in ("t208b", "tuned", "lr_A", "gbt_A", "cnn_A", "lr_B", "gbt_B", "cnn_B"):
        rows.append(f"| {W.DN[n]} | " + " | ".join(f"{r1(S[k][n])}／{r1(S[k][n], 'fpr')}" for k in L.KINDS) + " |")
    return "\n".join(rows)


def drop_table(M: dict) -> str:
    rows = ["| 策略 | F_low/F_min | 有滑落：報警／回合 | 沒有滑落：報警／回合 |", "|---|---|---:|---:|"]
    for x in M["explore"]["force_drop"]:
        rows.append(f"| {W.PN[x['policy']]} | {x['lo']:g}–{x['hi']:g} | {x['alarm_event']}/{x['n_event']} | {x['alarm_none']}/{x['n_none']} |")
    return "\n".join(rows)


def body(M: dict) -> str:
    T, S, G, c, E = M["test"]["test"], M["test"]["shift"], M["test"]["general"], M["cv"], M["explore"]
    p = M["test"]["primary"] + "_A"
    s, g, q = T["slip"], T["grasp"], T["collision"]
    J = {(k, b): W.judge(M, b, k) for k in L.KINDS for b in ("t208b", "tuned")}
    A = {k: W.adopt(M, k) for k in L.KINDS}
    v = s[p]["vs"]["t208b"]
    vt = s[p]["vs"]["tuned"]
    lo_s, lo_c = G["lofo|slip"]["slip"], G["lofo|obstacle"]["collision"]
    og = G["only|scripted"]["grasp"]
    ls = G["only|scripted"]["slip"]
    sh, ad = S["slip"], E["adapt"]
    a_w = 3.0 * c["tuned"]["slip"]["s"] / c["tuned"]["slip"]["a_w"]
    a_l = 0.5 * c["tuned"]["slip"]["s"]
    fd = E["force_drop"]
    mid = [x for x in fd if x["policy"] == "scripted" and x["lo"] >= 1.25]
    low = [x for x in fd if x["hi"] <= 1.0]
    rl_n = [x for x in fd if x["policy"] != "scripted" and x["lo"] >= 1.25]
    lc = M["test"]["learning_curve"]["slip"]
    sf = E["shift_false"]
    im = M["test"]["importance"]["A"]["drop"]
    d, tm = M["dataset"], M["timing"]
    ev = M["anim"]["episodes"]
    tag = R.TAG
    miss = [x for x in M["test"]["cases"]["slip"] if x["type"] == "miss"]
    n_ob = sum(x["fault"] == "obstacle" for x in miss)
    sets = {"訓練（種子 0–99）": M["sets"]["train"], "測試（種子 1000–1199）": M["sets"]["test"], "修正後的模型（腳本，種子 1000–1199）": M["sets"]["shift"]}
    nom = sum(s[p]["fault"][f"{x}|none"]["false"] for x in W.PN)
    adopted = [W.KN[k] for k in L.KINDS if A[k]["ok"]]
    return f"""# T605 學習式失敗偵測器：與 T208b 門檻法在同一批回合、同一誤報預算下的比較

日期：2026-12-30（台北 02:37 排程，開發執行）｜相依：[T208b](2026-12-04_T208b.md)｜資料：[data/{tag}.json](data/{tag}.json)、課程資料集 [T605_detector_dataset.npz](../../data/T605_detector_dataset.npz)

> **{'建議改用學習式的類別：' + '、'.join(adopted) if adopted else '三類失敗都不建議用學習式取代門檻法'}。學習式在訓練過的條件內明顯改善滑落偵測，但換一個沒看過的條件就可能失效。**
>
> * **滑落**：梯度提升樹用與 T208b 相同的感測器，命中率由 {r1(s['t208b'])} 提高到 {r1(s[p])}，誤報率 {r1(s['t208b'], 'fpr')} → {r1(s[p], 'fpr')}。和「用同一批資料重新調整的門檻」比，仍高 {100 * vt['tpr']['diff']:.1f} 個百分點，所以改善來自學習，不只是重新調參數。
> * **但滑落沒有通過事先的判準 P1**：誤報率差的區間上界為 {100 * J['slip', 't208b']['fpr']['hi']:+.1f} 個百分點，超過事先訂的 +2。標稱回合的滑落誤報也由 0/400 增為 {nom}/400。
> * **抓取失敗與碰撞沒有改善**：T208b 的門檻法已經很好（命中率 {r1(g['t208b'])} 與 {r1(q['t208b'])}），碰撞判定為相當，抓取失敗的事件太少，無法判定。
> * **泛化差**：訓練時拿掉「夾持力下降」，滑落命中率只剩 {r1(lo_s['reduced'])}（門檻法 {r1(lo_s['t208b'])}）。換到 F011a 修正後的手臂模型，誤報率升到 {r1(sh[p], 'fpr')}，門檻法仍是 {r1(sh['t208b'], 'fpr')}。加入 10 個種子的新模型資料重訓後恢復。

## 1. 目的

[T208b](2026-12-04_T208b.md) 用門檻偵測失敗，滑落的漏報率達 42.8 %，RL 策略更差。審稿人也會問：為什麼用門檻，而不是學習式偵測器？
本項在同樣的模擬平台、感測器與測試回合上，訓練三種分類器與門檻法比較，回答三個問題：

1. 在同樣的誤報預算下，學習式能不能抓到更多失敗？
2. 改善是來自學習，還是只因為用了含故障的資料重新調整？
3. 換了故障種類、策略或手臂模型後，還能不能用？

飽和與放置偏移不在範圍內：有害飽和可由控制器直接計算，放置偏移由回合末的相機量測，都不是時間序列分類問題。

## 2. 資料與方法

### 2.1 資料

平台、六種條件（標稱＋5 種故障）、兩種策略（腳本 FSM、RL `sac_place_demo_s1`）與真值定義都沿用 T208b。
測試集的 2,400 回合與 T208b 的報告逐回合相同（警報時刻、三類真值、殘差峰值）。

{W.data_table(sets)}

表中三類欄位為有真值事件的回合數。T208b 只用標稱回合校正；本項的訓練集用同一組校正種子，但六種條件都有。
「修正後的模型」是 [F011a](2026-12-29_F011a.md) 的轉子慣量＋手指限速，只用來測試，不參與訓練或選門檻。

### 2.2 訊號與特徵

`SignalTap` 掛在 T208b 的監測器上，只讀它已經算好的量，不改變任何回合（逐位元測試）。

| 來源 | 內容 |
|---|---|
| 動量觀測器 | 六軸殘差／碰撞門檻：每控制步的峰值與平均、最近 0.4 s 的最大值與上升量 |
| 末端外力估測 | F̂_z/(m g) 的目前值、最近 0.4 s 的最小／最大／平均，持握時的負載失配 |
| 指編碼器 | 指開口、1／2／8 步的變化量、相對於抓取判定時的變化 |
| 手臂編碼器 | 關節速度、TCP 高度與鉛直速度、加速度 |
| 關節驅動器 | 力矩使用率、電流限制旗標比例 |
| 控制器已知 | 夾爪指令、是否持握、閉合後的時間 |
| 夾爪驅動器出力（只在特徵集 B，標記 †） | 目前值與最近 0.4 s 的最小值，雜訊 0.2 N（假設值） |

* **特徵集 A** 與 T208b 的感測器相同，是主要比較；**特徵集 B** 多一個夾爪驅動器出力。
* 每個控制步（50 ms）判斷一次，特徵只用到當下以前的資料。物件位置、目標與手臂的水平位置都沒有放入。

### 2.3 模型

| 模型 | 設定 | 線上每步運算（單核） |
|---|---|---:|
| 邏輯迴歸 | 標準化、L2，重尾特徵先取 asinh | {tm['lr_ms']:.2f} ms |
| 梯度提升樹（Friedman 2001） | {c['hp']['gbt']['max_iter']} 棵、每棵最多 {c['hp']['gbt']['max_leaf_nodes']} 葉、學習率 {c['hp']['gbt']['learning_rate']}，每類一個 | {tm['gbt_ms']:.1f} ms |
| 1D-CNN | 100 Hz 訊號最近 0.4 s，三層卷積，{tm['cnn_params']:,} 個參數，三類共用 | {tm['cnn_ms']:.2f} ms |

表中時間是單一模型對三類的推論，不含特徵計算（{tm['features_ms']:.1f} ms）。梯度提升樹與 CNN 各用 3 個訓練種子，偵測分數取三者平均，實際運算為 3 倍；梯度提升樹約 {3 * tm['gbt_ms']:.0f} ms，佔 50 ms 控制步的一大半。

### 2.4 計分

每回合每類只看第一次報警 t_a 與第一次真值事件 t_e：

* **命中**：t_a ≥ t_e − ε（抓取失敗、滑落 ε = 0.25 s，碰撞 0.10 s）。
* **誤報**：沒有事件卻報警，或報警比事件早超過 ε。分母是全部回合，因為每個回合都有「事件之前」的時間。
* T208b 原本不看先後，只要回合內有事件也有報警就算命中。這種算法會獎勵「一看到 RL 就報警」的偵測器，所以本項改用上面的定義，T208b 的數字也一併重算（原定義下為 {s['t208b']['legacy']['hit']}/{s['t208b']['legacy']['n_event']}，與 T208b 報告一致）。

### 2.5 事先訂定的設計與判準

以下在看任何測試結果之前提交（`63a324f`、`329c618`），之後沒有修改：

* 超參數與主要模型只用訓練種子的 5 折交叉驗證挑選，以情境種子分組。
* 誤報預算＝T208b 門檻法在訓練回合上的誤報率（抓取失敗 {100 * c['alpha']['grasp']:.2f} %、滑落 {100 * c['alpha']['slip']:.2f} %、碰撞 {100 * c['alpha']['collision']:.2f} %）。各偵測器取不超過預算的最低門檻，原樣用到測試種子。
* **P1 較好**：對 T208b 的命中率差區間下界 > 0，且誤報率差區間上界 ≤ +2 個百分點。**P2 相當**：命中率差下界 ≥ −2，且誤報率差上界 ≤ +2。
* **P3 來自學習**：對「重新調整的門檻」重做 P1。
* **採用規則**：P1 與 P3 都成立，且沒看過的故障（事件 ≥ 20）命中率都不低於 T208b。
* 區間以情境種子為群集做拔靴法；三類各比一次，信賴水準取 1 − 0.05/3。

「重新調整的門檻」用同一批含故障的訓練回合與同一預算，最佳化兩個滑落判據的比例。結果是開口縮小 {a_w:.2f} mm 即報警（原本 3 mm），負載失配門檻則放寬到 {a_l:.1f}（原本 0.5），等於幾乎只看開口。

## 3. 可重現指令

```bash
python3 -m pip install scikit-learn==1.10.0                                       # 其餘見 requirements.txt（numpy 2.4.6）
PYTHONPATH=.:scripts python3 scripts/t605_report.py --collect train               # 另有 test、shift；4 核合計約 30–40 分鐘
PYTHONPATH=.:scripts python3 scripts/t605_report.py --cv                          # 交叉驗證與門檻，約 10 分鐘
PYTHONPATH=.:scripts python3 scripts/t605_report.py --test                        # 測試與泛化，約 20 分鐘
PYTHONPATH=.:scripts python3 scripts/t605_report.py --explore                     # §5.6 的加做診斷，約 3 分鐘
PYTHONPATH=.:scripts python3 scripts/t605_report.py --export                      # 課程資料集與運算時間
PYTHONPATH=.:scripts python3 scripts/t605_media.py                                # 圖與動畫
python3 -m pytest tests/test_learndetect.py -q
```

## 4. 指令序列（每回合）

`env.reset(seed)` → `Fault.on_reset` → 每控制步：策略 → `env.step`（監測器逐 2 ms 子步更新觀測器，`SignalTap.substep` 記錄）→
`mon.post_step`（夾爪邏輯，`SignalTap.frame` 彙整成一個控制步）→ `OnlineDetector.step`（特徵 → 三個模型的分數 → 與門檻比較）→ 真值與故障更新。

## 5. 結果

### 5.1 交叉驗證（訓練種子，只用來選模型與門檻）

{W.cv_table(M)}

pAUC 是誤報率 0–10 % 內的平均命中率。特徵集 A 三類平均為梯度提升樹 {c['mean_pauc_A']['gbt']:.3f}、CNN {c['mean_pauc_A']['cnn']:.3f}、邏輯迴歸 {c['mean_pauc_A']['lr']:.3f}，因此主要模型是**梯度提升樹**。

### 5.2 測試種子：滑落

{W.main_table(M, 'slip')}

† 使用夾爪驅動器出力，不屬於與 T208b 相同的感測器。Wilson 區間把回合視為獨立；同一種子的 12 個回合其實相關，所以判定只用 §5.4 的種子群集區間。

![事件層 ROC](../media/{tag}_roc.png)

* 梯度提升樹比 T208b 多抓到 {v['n01']} 次、少抓到 {v['n10']} 次。兩者都命中的 {v['delay_diff']['n']} 次中，有 {v['delay_diff']['earlier']} 次報得較早，差距中位數 {abs(1e3 * v['delay_diff']['med']):.0f} ms。
* 邏輯迴歸與 T208b 相近（{r1(s['lr_A'])}），推測改善需要特徵之間的非線性組合。CNN 直接讀原始訊號，結果接近梯度提升樹。
* 驅動器出力的 Coulomb 規則只有一個門檻，命中率就有 {r1(s['drive'])}。但它偵測的是「夾持力不足」，在本實驗中就是故障本身；由障礙物撞落的滑落它抓到 {s['drive']['fault']['scripted|obstacle']['hit'] + s['drive']['fault']['sac_place_demo_s1|obstacle']['hit']} 次。

{W.slip_table(M)}

改善最多的是良性位移（物件在指間滑動 > 5 mm，但任務仍成功）：{s['t208b']['benign']['hit']} → {s[p]['benign']['hit']}/{s[p]['benign']['n_event']}。
對任務有影響的滑落由 {r1(s['t208b']['failed'])} 提高到 {r1(s[p]['failed'])}，差 {W.dpp(v['failed'])} 個百分點。

### 5.3 測試種子：抓取失敗與碰撞

{W.main_table(M, 'grasp')}

{W.main_table(M, 'collision')}

抓取失敗只看一個時刻的指開口，門檻法就是接近最佳的判據。碰撞的事件大多是 RL 夾著物件壓向台面，外力遠高於門檻，也沒有改善空間。
腳本策略的碰撞命中率由 {r1(q['t208b']['policy']['scripted'])} 升到 {r1(q[p]['policy']['scripted'])}，來自輕擦障礙物的回合。

### 5.4 判準

{W.judge_table(M)}

區間為 98.3 %（1 − 0.05/3）。滑落對 T208b 的命中率差很明確，但誤報率差的上界超過 +2 個百分點，依事先規則不能算「較好」。

![配對差](../media/{tag}_diff.png)

{W.policy_table(M)}

誤報的分布也不同：

{W.false_table(M)}

T208b 的滑落誤報集中在障礙物條件（撞擊後的殘差被當成負載消失），標稱回合是 0。學習式把障礙物條件的誤報減少，但在兩種策略的標稱回合都有少量誤報。
這對實際使用不利：標稱回合佔多數時，學習式會讓原本不會停的工作停下來。

### 5.5 泛化

{W.general_table(M)}

只列事件 ≥ 20 的組合。「縮減訓練集」是拿掉該條件後重訓並重選門檻；「完整訓練集」的學習式看過該故障，列出作為對照。

![泛化](../media/{tag}_general.png)

* **沒看過夾持力下降**：滑落命中率 {r1(lo_s['reduced'])}，門檻法 {r1(lo_s['t208b'])}。訓練集的滑落大多由這種故障產生，拿掉後模型幾乎沒有學到滑落。
* **沒看過障礙物**：碰撞命中率 {r1(lo_c['reduced'])}，門檻法 {r1(lo_c['t208b'])}。
* **只用腳本訓練、測 RL**：抓取失敗的誤報率 {r1(og['reduced'], 'fpr')}；滑落命中率 {r1(ls['reduced'])}，與門檻法（{r1(ls['t208b'])}）差不多。

**採用規則的結果**：

{adopt_table(M)}

換到修正後的手臂模型（門檻與模型都不變）：

{shift_table(M)}

T208b 的門檻法在新模型上維持原來的水準。梯度提升樹與 CNN 的滑落偵測有七到八成的回合誤報。
邏輯迴歸的滑落沒有退化，但抓取失敗的誤報率為 {r1(S['grasp']['lr_A'], 'fpr')}，所以也不能說線性模型就比較可靠。

### 5.6 看到結果後加做的診斷

這一節不影響 §5.4 的判定。

**學到的是滑落，還是「夾持力下降」這個動作？** 夾持力下降的回合依剩餘夾持力 F_low 與理論下限 F_min = m g/(2μ) = 1.23 N 的比值分組：

{drop_table(M)}

F_low < F_min 而且真的滑落的 {sum(x['n_event'] for x in low)} 個回合全部有報警。腳本策略在 1.25 倍以上的 {sum(x['n_none'] for x in mid)} 個回合力量下降但沒有滑落，報警 {sum(x['alarm_none'] for x in mid)} 次。
所以對腳本策略，模型不是一看到力量下降就報警。RL 策略在 1.25 倍以上沒有滑落的 {sum(x['n_none'] for x in rl_n)} 個回合有 {sum(x['alarm_none'] for x in rl_n)} 次報警，分辨力較差。

**新模型上為什麼誤報？** {E['shift_false']['n']} 次誤報中有 {E['shift_false']['tc_le_04']} 次發生在閉合指令後 0.4 s 內。把特徵分組換回原模型同情境的值：
換掉觀測器殘差後誤報率由 {r1(E['swap']['none'], 'fpr')} 降到 {r1(E['swap']['觀測器殘差'], 'fpr')}，換掉末端外力與負載降到 {r1(E['swap']['末端外力與負載'], 'fpr')}，其他各組降幅都不到 {max(1.5, 100 * (E['swap']['none']['fpr'] - min(E['swap'][x]['fpr'] for x in ('指開口', '手臂運動', '驅動器電流', '夾爪指令與階段')))):.1f} 個百分點。
取閉合後 0.45 s 內的 {sf['n_pair']} 次誤報，和原模型同情境、同一個閉合後時間比較中位數：

* 持物的負載估測 F̂_z/(m g) 在原模型是 {sf['median']['fz'][0]:.2f}（重量完全量到應為 −1），在新模型只有 {sf['median']['fz'][1]:.2f}。對模型來說，這和負載消失一半一樣。
* 關節 2 的殘差由碰撞門檻的 {sf['median']['pk2'][0]:.2f} 倍變為 {sf['median']['pk2'][1]:.2f} 倍；指開口相對判定時的變化則幾乎相同（{sf['median']['w_rel'][0]:.2f} 與 {sf['median']['w_rel'][1]:.2f} mm）。

T208b 的負載判據要失配超過 0.5 且抬升 ≥ 2 cm 才算，所以大多沒有觸發。觀測器在新模型上起步時偏差較大的原因，本項沒有查明。

**要多少新資料才能恢復？** 用新模型種子 1000–1049 調整，在種子 1050–1199 的 {ad['n_ep']} 回合上評估：

{adapt_table(M)}

只重選門檻沒有用，命中率仍是 {r1(ad['recal'])}；加入 60 個含故障的新回合重訓，就回到門檻法以上。這表示要用學習式，部署後必須有含故障的資料。

### 5.7 特徵重要度與資料量

{W.importance_table(M)}

數字是把該組特徵在測試控制步之間打亂後 pAUC 的下降（3 次平均，單一訓練種子）。

![特徵重要度與學習曲線](../media/{tag}_importance.png)

* 滑落同時用到指開口（{np.mean(im['指開口']['slip']):.3f}）、觀測器殘差（{np.mean(im['觀測器殘差']['slip']):.3f}）、末端外力（{np.mean(im['末端外力與負載']['slip']):.3f}）與手臂運動（{np.mean(im['手臂運動']['slip']):.3f}）。T208b 的滑落判據只用指開口與末端外力，各一個門檻。
* 抓取失敗幾乎只看指開口，碰撞幾乎只看殘差，和 T208b 的設計一致。
* 滑落的 pAUC 隨訓練種子數仍在上升：10 個種子 {np.mean(lc['10']):.3f}、25 個 {np.mean(lc['25']):.3f}、50 個 {np.mean(lc['50']):.3f}、100 個 {np.mean(lc['100']):.3f}。

### 5.8 失敗案例

{cases_table(M)}

* 滑落漏報 {len(miss)} 次中有 {n_ob} 次在障礙物條件：物件被撞離指間，與訓練集中以夾持力下降為主的滑落不同。
* 逐回合清單（策略、故障、種子、水準、事件與報警時刻）在 JSON 的 `test.cases`。

### 5.9 課程資料集

`data/T605_detector_dataset.npz`（{d['bytes'] / 1e6:.1f} MB）供課程單元 T703 使用：{d['episodes']['train']:,} 個訓練回合與 {d['episodes']['test']:,} 個測試回合，{len(L.FRAME)} 個通道、{(d['steps']['train'] + d['steps']['test']):,} 個控制步，附三類事件時刻、故障種類與門檻法統計量。
訊號量化成 int16。只用這個檔案重訓，梯度提升樹的滑落命中 {d['gbt']['slip']['hit']}/{d['gbt']['slip']['n_event']}、誤報 {d['gbt']['slip']['false']} 次（原始訊號為 {s[p]['hit']} 與 {s[p]['false']}）；門檻法的抓取失敗與滑落結果相同，碰撞因量化差 {abs(d['t208b']['collision']['hit'] - q['t208b']['hit'])} 次命中。讀取函式為 `learndetect.read_dataset`。

## 6. 圖表與動畫

動畫由 `OnlineDetector` 線上執行，報警時刻與離線評估相同。

* 左：{W.PN[ev[0]['policy']]}，{W.FN[ev[0]['fault']]}，種子 {ev[0]['seed']}。物件在 {ev[0]['t_gt']:.2f} s 滑落，學習式在 {ev[0]['t_a']:.2f} s 報警，門檻法沒有報警。
* 右：{W.PN[ev[1]['policy']]}，{W.FN[ev[1]['fault']]}，種子 {ev[1]['seed']}。沒有滑落，門檻法在 {ev[1]['t_thr']:.2f} s 誤報，學習式沒有報警。

![動畫](../media/{tag}.gif)

[MP4](../media/{tag}.mp4)｜[關鍵畫面](../media/{tag}_key.png)

![關節曲線](../media/{tag}_joint_curves.png)

## 7. 問題與限制

1. **故障來自同一個注入器**：訓練與測試的故障種類、水準分布相同，§5.2 的改善是分布內的結果。§5.5 顯示這個前提一旦不成立，改善就不存在。
2. **評估在原模型上**：[F011a](2026-12-29_F011a.md) 已建議之後改用修正後的模型。結論的方向（分布內較好、分布外較差）適用，但數值要重新量測。
3. **控制步解析度**：學習式每 50 ms 判斷一次。T208b 原本每 2 ms 判斷，這裡也以控制步末計時，因為恢復策略只能在控制步動作。
4. **滑落真值含良性位移**：指間位移 > 5 mm 就算事件，不論任務是否成功（與 T208b 相同）。
5. **夾爪驅動器出力**：故障就是把它調低，所以特徵集 B 的滑落結果偏樂觀，不能外推到摩擦下降等其他原因。
6. **只比較一個主要模型**：其他模型與特徵集 B 的數字供參考，沒有做多重比較校正。§5.6 是看到結果後才做的。
7. 障礙物條件的回合結果與連續執行的分塊有關（物件建立順序影響接觸求解）；測試集沿用 T208b 的分塊，才能逐回合相同。

## 8. 結論

1. 三類都不符合事先的採用規則，**線上偵測維持 T208b／T208c 的門檻法**。
2. 滑落的漏報有很大一部分是門檻法沒有用到的資訊造成的：同樣的感測器，學習式把命中率由 {r1(s['t208b'])} 提高到 {r1(s[p])}。
3. 學習式的失效方式是大量誤報，而且只換門檻無法修復。要採用時，須在部署的模型上以含故障的資料重訓，並監看殘差與負載估測的分布是否偏離訓練資料。
4. 對論文 P1：「為什麼用門檻」可以用這組結果回答。分布內學習式較強，但門檻法不需要故障資料，換模型後也維持原本的水準。

測試：{M.get('pytest', '（待填）')}
"""
