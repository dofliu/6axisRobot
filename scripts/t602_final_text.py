"""T602 收尾報告全文（由 t602_final_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import t602_final as F
import t602_final_write_md as W


def body(M: dict) -> str:
    G, P, tag, mean = M["groups"], M["policies"], F.TAG, W.mean
    S1 = {t: {(e, d["role"]): d for e in F.ENVS for d in M["S1"][t][f"{e}/raw"]} for t in W.TASKS}
    fit = {t: M["S2"][t]["base/raw"] for t in W.TASKS}
    pw = {t: fit[t]["fit"]["models"]["power"] for t in W.TASKS}
    hp = {t: fit[t]["hindcast"]["models"]["power"]["mean_err"] for t in W.TASKS}
    S3, wb, one = M["S3"], M["wobble"], M["one_step"]
    end = {t: [k for k, v in P.items() if v["set"] == "end" and v["task"] == t] for t in W.TASKS}
    last = {c: max((v["t"], v["core_h"]) for v in P.values() if v["set"] == "end" and v["chain"] == c) for c in {v["chain"] for v in P.values()}}
    hours = sum(h for _, h in last.values())
    # 每倍預算的核·時（各鏈最後的存檔），用來把冪律外推的倍數換成時間
    per_m = {t: mean(h / (s / M["B1"][t]) for c, (s, h) in last.items() if c.startswith(F.SHORT[t])) for t in W.TASKS}
    cells = [(t, e, k, v) for t in W.TASKS for e in F.ENVS for k, v in S3[t][e].items()]
    over = {t: [G[f"base/{k}"]["over"]["rate"] for k in end[t]] for t in W.TASKS}
    strict = {t: [G[f"base/{k}"]["strict"]["rate"] for k in end[t]] for t in W.TASKS}
    tr_rows = [g for k, g in G.items() if k.startswith("train/") and "scripted" not in k]
    tr_over, tr_n = sum(g["over"]["k"] for g in tr_rows), sum(g["over"]["n"] for g in tr_rows)
    thr = {t: S3[t]["train"] for t in W.TASKS}
    win = {t: [k for k, v in thr[t].items() if v["thr"]["lo"] > 1] for t in W.TASKS}
    r3 = {t: {k: v for k, v in thr[t].items() if v["n_chain"] == 3} for t in W.TASKS}
    rng = lambda d: (min(v["thr"]["ratio"] for v in d.values()), max(v["thr"]["ratio"] for v in d.values()))  # noqa: E731
    f = lambda v: f"{v['ratio']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"  # noqa: E731
    acc = {t: (min(v["acc_ratio"] for a, _, _, v in cells if a == t), max(v["acc_ratio"] for a, _, _, v in cells if a == t)) for t in W.TASKS}
    tr = (min(v["t_ratio"] for *_, v in cells), max(v["t_ratio"] for *_, v in cells))
    se = {t: wb[f"{t}/base"]["sd"] * (2 / 3) ** 0.5 for t in W.TASKS}  # 兩個時間點、各三條鏈的平均差
    late2, early2 = (mean(G[f"base/end/place_s{s}@{t}"]["success"]["rate"] for s in (0, 1)) for t in (560_000, 224_000))
    pmax = max(G[f"{e}/{k}"]["p"] for e in F.ENVS for k, v in P.items() if v["set"] in ("end", "best"))
    d1 = {e: [x for x in one if x["env"] == e] for e in F.ENVS}
    S4 = M["S4"]
    # 敘述所依據的事實；資料改變而不再成立時直接中止
    assert all(v[j] == v["n_chain"] for *_, v in cells for j in ("J1", "JA", "J3"))
    assert all(S1[t][e, "early"]["verdict"] == "up" and S1[t][e, "early"]["same_sign"] for t in W.TASKS for e in F.ENVS)
    assert all(S1[t][e, "main"]["verdict"] == "down" for t in W.TASKS for e in F.ENVS)
    assert not any(fit[t]["rule"]["ok"] for t in W.TASKS) and all(fit[t]["fit"]["best"] == "power_floor" for t in W.TASKS)
    assert set(win["place"]) == {"end@224000", "best@now"} and not win["randplace"]
    assert all(v["thr"]["hi"] < 0.12 for a, e, _, v in cells if e == "base")
    assert all(S4[t][e]["J1"] == 3 for t in W.TASKS for e in F.ENVS)
    assert all(-S1[t]["base", "main"]["diff"] < 2 * se[t] for t in W.TASKS) and abs(late2 - early2) < 0.05
    assert M["prior"]["same"] == M["prior"]["n"]
    ps = M["S2"]["place"]["base/strict"]
    assert ps["rule"]["ok"] and ps["fit"]["models"]["power"]["budget"] > 1e30
    return f"""# T602 RL 運算預算縮放：最終結論

日期：2027-01-01（台北 02:37 排程，開發執行）｜狀態：完成 `[x]`（不再訓練）｜先前各輪：[第 1](2026-12-21_T602.md)、[2](2026-12-22_T602.md)、[3](2026-12-22_T602_r3.md)、[4](2026-12-23_T602.md)、[5](2026-12-23_T602_r5.md)、[6](2026-12-25_T602_r6.md)、[8 輪](2026-12-27_T602_r8.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **把訓練預算加到 T207 的 2.8 至 4 倍，沒有讓 RL 追上腳本。成功率約在 1 至 1.4 倍預算就停止上升。**
>
> * 固定方塊取放（place）：成功率由 0.71 倍預算的 {S1['place']['base', 'early']['a']:.3f} 升到 1.42 倍的 {S1['place']['base', 'early']['b']:.3f}，再加倍到 2.84 倍是 {S1['place']['base', 'main']['b']:.3f}。
> * 隨機方位取放（randplace）：由 0.5 倍的 {S1['randplace']['base', 'early']['a']:.3f} 升到 1 倍的 {S1['randplace']['base', 'early']['b']:.3f}，3.5 倍是 {S1['randplace']['base', 'main']['b']:.3f}。
> * T207 的三項結論在**每個預算點、每條訓練鏈、兩種手臂模型**都維持：RL 成功率較低、放置誤差較大、成功時週期較短。
> * **不能外推「要多少預算才到 99 %」**：事先訂的三個條件不成立。最樂觀的曲線是 place 約 {pw['place']['budget']:.0f} 倍、randplace 約 {round(pw['randplace']['budget'], -2):.0f} 倍，但它用前半段資料預測後半段時高估了 {hp['place']:.2f} 與 {hp['randplace']:.2f}。
> * **8 倍沒有做到**（Dof 2026-12-31 同意停止）。最多訓練到 place 3.54 倍（兩條鏈）、randplace 4 倍（一條鏈）；三條鏈齊全的是 2.84 與 3.5 倍。
> * 這些策略在訓練用的手臂模型裡，大多數回合都超速（超過 180 deg/s）。放進修正後的模型就幾乎不超速，但成功率多半更低，1 倍預算以後同樣沒有改善。

## 1. 目的

T207 的結論是傳統控制在成功率與精度勝出，但它只比較了一種訓練預算。T602 要回答：

1. 加大 RL 的訓練預算，成功率、精度與週期會怎麼變？
2. 要多少預算才能達到傳統方法的 99 %？
3. T207 的結論在哪個預算點會改變？

本報告不再訓練，只用已有的存檔做最後評估。原訂的 8 倍預算點沒有做到，原因是 [F010](2026-12-28_F010.md) 發現訓練環境缺少馬達轉子慣量與手指限速，
而 [F011c](2026-12-31_F011c.md) 在修正後環境接續訓練沒有通過事先判準。

## 2. 方法

### 2.1 存檔、環境與情境

| 項目 | 內容 |
|---|---|
| 訓練鏈 | place、randplace 各 3 個種子，SAC＋100 個腳本示範，分段訓練（`sixaxis/budget.py`）；累計 {hours:.1f} 核·時 |
| 1 倍預算 B₁ | place 158 000 步、randplace 276 000 步（T207 採用模型的平均步數） |
| **段末**存檔 | 每一段結束時的 checkpoint，由 git 歷史取回，共 {len(end['place']) + len(end['randplace'])} 個。每點離段起點都是整段，所以不同預算之間可以直接比較 |
| 其他存檔 | 預算點快照（last）、以固定評估集挑選的最佳（best）、保留轉移的協定 v3（[F008c2](2026-12-26_F008c2.md)、[F009b](2026-12-28_F009b.md)） |
| 訓練環境 | T207 與 T602 各輪用的模型 |
| 修正後環境 | `drivetrain.TRAIN_KW`：轉子慣量、手指 0.15 m/s、關節速度指令的加速度限制；策略直接移植，沒有重新訓練 |
| 情境 | T207 的 200 個測試情境（種子 1000–1199），每 2 ms 量一次關節速度 |

本報告重跑了先前各輪已報告的 {M['prior']['n'] // 200} 組評估，逐情境成敗 {M['prior']['same']:,}/{M['prior']['n']:,} 相同。

### 2.2 判準

寫在 `scripts/t602_final.py` 檔頭，評估前提交（`540a762`）。place 的成功率大多在先前報告看過；randplace 在修正後環境的結果、超速比例、曲線擬合與 v3 的測試結果沒有看過。

| 判準 | 內容 | 結果 |
|---|---|---|
| S1 縮放 | 段末存檔的同情境配對差；95 % 區間不含 0 為上升或下降，整個在 ±0.05 內為持平 | 前期上升，1 倍以後沒有改善（§4.1） |
| S2 外推 | 三個條件都成立才引用「達到 99 % 的預算」：最佳曲線到得了 99 %、前半段能預測後半段（誤差 ≤ 0.05）、重抽區間有限 | 兩個任務都**不成立**（§4.2） |
| S3 T207 的結論 | 每個存檔對同環境的腳本：J1 成功率、JA 放置誤差、J3 週期、J4 有效產能 | J1、JA、J3 全部維持；J4 依任務與存檔而定（§4.3） |
| S4 協定 v3 | 保留轉移的協定是否改變結論 | 不改變（§4.4） |

曲線模型與依據見 `sixaxis/scaling.py`：學習曲線的回顧（[Viering & Loog 2021](https://arxiv.org/abs/2103.10948)）指出冪律與指數最常見，但沒有通用的模型，也有資料變多反而變差的例子。

### 2.3 可重現指令

```bash
git fetch --unshallow                                        # 淺層 clone 才需要，段末存檔在 git 歷史
PYTHONPATH=. python3 scripts/t602_final.py --ckpt
PYTHONPATH=. python3 scripts/t602_final.py --eval            # 4 行程，約 100 分鐘，可中斷續跑
PYTHONPATH=. python3 scripts/t602_final.py --analyse
PYTHONPATH=.:scripts python3 scripts/t602_final_media.py
PYTHONPATH=.:scripts python3 scripts/t602_final_write_md.py
```

指令序列：策略每 50 ms 輸出 TCP 速度（randplace 另有繞垂直軸的轉速）與夾爪開合，轉成關節速度參考，由計算力矩內環追蹤。環境：numpy {M['numpy']}。

## 3. 動畫

![同一情境在不同預算的策略與腳本](../media/{tag}.gif)

由左到右：同一條鏈（種子 0）的三個預算點，最右邊是腳本；上排為 45° 視角，下排為俯視。共三段：
{_anim(M)}
情境是挑選來展示變化與剩下的失敗，不代表比例；成功率標在畫面上方。完整版：[MP4](../media/{tag}.mp4)。

![第一段的關節角、速度、力矩與物件距離](../media/{tag}_joint_curves.png)

曲線每 50 ms 取樣一次，看不到只有數 ms 的超速；超速比例以每 2 ms 的量測計算（§4.1）。

## 4. 結果

### 4.1 縮放：前期快速上升，之後沒有改善

![縮放曲線](../media/{tag}_scaling.png)

實心點為三條鏈的平均，空心點只有一或兩條鏈，細線為各鏈。

**place**（1 倍 ＝ 158 000 步；腳本兩個環境都是 1.000）

{W.curve_table(M, 'place')}

**randplace**（1 倍 ＝ 276 000 步；腳本兩個環境都是 1.000，扣掉超速後在訓練環境為 {G['base/scripted/randplace']['strict']['rate']:.3f}）

{W.curve_table(M, 'randplace')}

事先訂的比較（S1）：

{W.s1_table(M)}

* **前期的上升很明確**：兩個任務、兩個環境、每條鏈都上升。
* **1 倍以後沒有改善的證據**。place 224 000 → 448 000 步與 randplace 276 000 → 966 000 步的差都是負的，區間不含 0。
* **但也不能說「訓練越久越差」**（看到結果後加算）：上面的區間只含情境抽樣。同一條鏈在 1 倍以後的各段末存檔，成功率的標準差是 place {wb['place/base']['sd']:.3f}、randplace {wb['randplace/base']['sd']:.3f}，
  約為情境抽樣（{wb['place/base']['sd_sampling']:.3f}、{wb['randplace/base']['sd_sampling']:.3f}）的兩倍；在修正後環境更大（{wb['place/train']['sd']:.3f}、{wb['randplace/train']['sd']:.3f}），相鄰兩段最多差 {max(v['max_step'] for v in wb.values()):.2f}。
  三鏈平均的差因此有約 {se['place']:.3f} 與 {se['randplace']:.3f} 的標準誤，上述的下降都不到兩倍標準誤。
* place 的 560 000 步只有種子 0、1，平均 {late2:.3f}；同兩條鏈在 224 000 步是 {early2:.3f}，差距也在起伏內。
* **扣掉超速後，訓練環境幾乎沒有成功**：段末存檔有 {100 * min(over['place'] + over['randplace']):.0f}–{100 * max(over['place'] + over['randplace']):.0f} % 的回合超速，扣掉後成功率是 {min(strict['place']):.3f}–{max(strict['place']):.3f}（place）與 {min(strict['randplace']):.3f}–{max(strict['randplace']):.3f}（randplace）。
  在修正後環境，{tr_n:,} 個 RL 回合只有 {tr_over} 個超速。

### 4.2 外推到 99 %：現有資料不支持

![四種曲線的擬合](../media/{tag}_fit.png)

實線用全部段末存檔擬合，虛線只用實心點（前半段預算）擬合同一種曲線，空心點是要預測的後半段。place 的前半段只有兩個預算點，不足以擬合三個參數的「冪律＋下限」。

{W.s2_table(M, 'base/raw')}

* 兩個任務的 AICc 最佳曲線都是「冪律＋下限」，漸近值是 {fit['place']['fit']['models']['power_floor']['asymptote']:.3f}（place）與 {fit['randplace']['fit']['models']['power_floor']['asymptote']:.3f}（randplace），到不了 99 %。所以依規則不引用所需預算。這條曲線的 b 落在搜尋上限 5，意思是「一個預算點之後就持平」，a、b 的數值本身沒有意義。
* **place 的證據較弱**：純冪律與最佳曲線的 ΔAICc 只差 {pw['place']['d_aicc']:.1f}，分不出「到頂」與「很慢地上升」。如果冪律是對的，99 % 需要 {pw['place']['budget']:.1f} 倍 [{pw['place']['budget_ci'][0]:.1f}, {pw['place']['budget_ci'][2]:.1f}]，每條鏈約 {pw['place']['budget'] * per_m['place']:.0f} 核·時。
  不過同一條冪律由前半段預測後半段時，平均高估 {hp['place']:.3f}，所以這個數字只能當下限參考。
* **randplace 較清楚**：純冪律比最佳曲線差 {pw['randplace']['d_aicc']:.1f}（ΔAICc），而且需要約 {pw['randplace']['budget']:.0f} 倍，每條鏈約 {pw['randplace']['budget'] * per_m['randplace']:.0f} 核·時，實務上不可行。
* 在修正後環境，兩個任務也都不成立（資料檔 `S2`）。
* **規則有一個漏洞**：把超速視為失敗後，place 的三個條件形式上都成立，但算出的預算約是 1e{_exp(ps['fit']['models']['power']['budget'])} 倍，沒有意義。規則應該另外要求預算在可行範圍內；判準是事先訂的，所以照實列出，不採用這個數字。

### 4.3 T207 的結論在哪個預算點改變

![對腳本的比值](../media/{tag}_cost.png)

**place**

{W.s3_table(M, 'place')}

**randplace**

{W.s3_table(M, 'randplace')}

「J1 成功率較低」等欄是符合 T207 說法的鏈數。比值都是 RL／腳本；有效產能把超速的回合算失敗，區間只含情境抽樣。「打平的失敗處理時間」是每次失敗另加多少秒，RL 的產能就降到與腳本相同；負值表示不加就已經較低。

* **沒有任何預算點改變 J1、JA、J3**：{len(cells)} 組比較（{len(cells) // 2} 個預算點 × 2 個環境）中，每條鏈的成功率都低於腳本（McNemar p 最大 {pmax:.2g}；腳本 200 個情境全部成功），放置誤差是腳本的 {acc['place'][0]:.0f}–{acc['place'][1]:.0f} 倍（place）與 {acc['randplace'][0]:.1f}–{acc['randplace'][1]:.1f} 倍（randplace），成功時的週期是腳本的 {tr[0]:.2f}–{tr[1]:.2f} 倍。
* **精度沒有隨預算接近腳本**：成功條件是距目標 20 mm 內，RL 停在 cm 級就能得到全部獎勵，沒有誘因再靠近。
* **J4 有效產能**在訓練環境都不成立（扣掉超速後最高 {max(v['thr']['ratio'] for _, e, _, v in cells if e == 'base'):.2f} 倍）。在修正後環境：
  * place 的三鏈平均介於 {rng(r3['place'])[0]:.2f}–{rng(r3['place'])[1]:.2f} 倍，只有兩組的區間下界大於 1：1.42 倍預算的段末 {f(thr['place']['end@224000']['thr'])}，以及全部訓練中的最佳 {f(thr['place']['best@now']['thr'])}。兩組都有一條鏈低於 1。加大預算沒有讓它更穩定。
  * randplace 在每個預算點都低於腳本，三鏈平均 {rng(r3['randplace'])[0]:.2f}–{rng(r3['randplace'])[1]:.2f} 倍。
  * place 有優勢的條件仍然是失敗能自動重試：打平的處理時間最多 {max(x for v in thr['place'].values() for x in v['handling_s'] if x is not None):.0f} s，而班次模擬假設人員處理一次取料失敗要 90 s（[T305b](2026-12-09_T305b.md)）。

### 4.4 協定 v3 不改變結論

{W.s4_table(M)}

* randplace 改用 v3 後，段末成功率較高，和驗證集的結果方向相同（[F008c2](2026-12-26_F008c2.md)）；但 3.5 倍預算的 {S4['randplace']['base']['b']:.3f} 和 v1 在 1 倍的 {S1['randplace']['base', 'main']['a']:.3f} 差不多，仍然顯著低於腳本。
* place 在兩個環境的方向相反，沒有一致的效果。
* T602 不再訓練，所以「是否改用 v3」不需要再決定。

### 4.5 只差一次梯度更新，成功率就會變（加做）

評估中發現，預算點快照與同步數的段末 checkpoint 不是同一組權重：快照在評估時存檔，checkpoint 又多了最後一次梯度更新，權重最大只差 {max(x['dw_max'] for x in one):.4f}。{len(d1['base'])} 對策略在 200 個情境的比較：

| 環境 | 成敗改變的情境（每 200 個） | 成功率差的絕對值，平均 | 最大 |
|---|---:|---:|---:|
{chr(10).join(f"| {W.EN[e]} | {min(x['changed'] for x in d1[e])}–{max(x['changed'] for x in d1[e])} | {mean(abs(x['diff']) for x in d1[e]):.3f} | {max(abs(x['diff']) for x in d1[e]):.3f} |" for e in F.ENVS)}

單一存檔的成功率本身就有這個程度的不確定。比較兩個訓練設定時，不能只看一個存檔。

## 5. 測試

{M.get('pytest', '（待填）')}

* `tests/test_scaling.py`：已知曲線的參數與所需預算能還原、網格解等於最小平方解、到不了 99 % 時回傳無限大、持平資料不會被外推、回溯檢驗抓得到提前到頂的曲線。
* `tests/test_t602_final.py`：S1、S2 由逐情境成敗重算後與報告相同；與先前報告的重評全部一致；目前 checkpoint 在兩個環境重跑，成敗與超速都相同。

## 6. 問題與限制

* **結論屬於這個訓練方式**：SAC＋示範、分段訓練且每段清空緩衝、單核 CPU、策略 20 Hz 且沒有影像輸入。連續訓練、更大的網路或別的演算法可能有不同的縮放。
* **沒有 8 倍預算點，也沒有做原訂為輔的有障礙取放（obstplace）**。place 三條鏈齊全的最大預算是 2.84 倍，randplace 是 3.5 倍；更大預算是否再上升沒有證據。
* 策略在有缺陷的模型上訓練。修正後環境的結果是直接移植，不是在該環境訓練同樣步數的縮放曲線；[F011c](2026-12-31_F011c.md) 顯示接續訓練加上挑選存檔可以改善 place。
* 只有 3 個訓練種子，區間大多只含情境抽樣。重抽訓練鏈時只有 3 條可抽，S2 的區間偏窄。
* place 的測試情境在先前各輪已經看過，S1、S3 對 place 是確認，不是全新的檢定。
* 核·時來自不同的雲端機器，每步 12–24 ms，只能看量級。

## 7. 結論與後續

1. **T602 完成條件**：縮放曲線（成功率、精度、週期對核·時）與 T207 結論的檢查已完成；外推的結論是「現有資料不支持」；8 倍預算標明未達成。
2. **T207 的結論在 0.5–4 倍預算維持**：需要高成功率或 mm 級精度時用腳本。RL 只有「成功時較快」這一項穩定的優勢；在這個範圍內加大預算，沒有讓它追上。
3. **引用方式**：縮放結論請註明「舊環境訓練、分段協定、最多 4 倍」。place 的產能優勢只在部分存檔出現，引用時要附逐鏈數值與失敗處理時間的條件。
4. **對 T603、T604 的建議**：把預算用在更多種子與更多時間點的平均，而不是把單一訓練拉長；以評估集挑選存檔，並用多個存檔估計起伏。
5. **存檔**：`models/f008c/`、`models/f009/` 原本留給 v3 決定後接續訓練，現在不再需要。依規則沒有刪除，是否清理由 Dof 決定。
"""


def _exp(x: float) -> int:
    import math

    return int(math.floor(math.log10(x)))


def _anim(M: dict) -> str:
    if "anim" not in M:
        return "（待產生）"
    out = []
    for i, s in enumerate(M["anim"]["segments"]):
        ok = "、".join(f"{n.replace('x budget', ' 倍').replace('scripted', '腳本')}{'成功' if a else '失敗'}" for n, a in zip(s["names"], s["success"], strict=True))
        out.append(f"（{i + 1}）{s['task']} 情境 {s['seed']}：{ok}。")
    return "".join(out)
