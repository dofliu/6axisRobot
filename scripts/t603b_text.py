"""T603b 報告全文（由 t603b_write_md.py 呼叫）；敘述中的數值取自 JSON，敘述依據的事實以 assert 檢查。"""

from __future__ import annotations

import numpy as np
import t603_report as S
import t603b_write_md as W
from scipy import stats


def body(M: dict) -> str:
    T, P, E, tag, ci, tci = M["trained"], M["posthoc"], M["test_set"], S.TAG_B, W.ci, W.tci
    cam, did, did2, bl, st = T["diff"]["cam"], T["did"], P["did_age"], T["blank"], T["start"]["cam"]
    clk, sp, D = P["clock-model0"], M["spread"]["cam"], T["decision"]
    ab, as_, bs, R = E["aug-base"], E["aug-start"], E["base-start"], E["rate"]
    V, F = T["failure"], E["failure"]
    d = [p["diff"] for p in cam["pair"]]
    new = [M["train"][f"{a}/s{s}"]["wall_s"] / 60 for a in S.ARMS for s in M["new"]]
    half3 = float(stats.t.ppf(0.975, 2) * sp["sd"] / np.sqrt(3))
    avg = {a: float(np.mean(list(R[a].values()))) for a in S.ARMS} | {"start": float(np.mean([R["start"][str(W.chain(M, s))] for s in M["now"]]))}
    an, e = M["anim"], {(x["scenario"], x["run"]): x for x in M["anim"]["episodes"]}
    s1, s2 = an["scenarios"]
    keep = dict(W.pooled_keep(M))
    # 敘述依據的事實
    assert D == {"A1": False, "A2": True, "A3": True, "n_pairs": 4, "final": True} and not E["A4"]
    assert cam["pooled"]["diff"] >= 0.03 and cam["pooled"]["lo"] > 0 and min(d) < S.GATE["chain"] and cam["between"]["ci"][0] < 0 < cam["between"]["ci"][1]
    assert did2["pooled"]["lo"] < 0 < did2["pooled"]["hi"] and ab["pooled"]["lo"] < 0 < ab["pooled"]["hi"] and ab["pooled"]["diff"] < 0
    assert clk["pooled"]["lo"] < 0 < clk["pooled"]["hi"] and abs(clk["pooled"]["diff"]) < 0.03
    assert as_["pooled"]["hi"] < 0 and bs["pooled"]["hi"] < 0 and all(p["diff"] < 0 for x in (as_, bs, st["aug"], st["base"]) for p in x["pair"])
    assert M["pairs"]["1"] == M["pairs"]["11"] and d[1] - d[3] > 0.15 and R["scripted"] == 1.0
    assert all(v["same"] == v["n"] == 25 for v in M["check"].values()) and all(x[k]["hi"] < 0 for x in (bl["age"], bl["act"]) for k in ("pooled",))
    assert V["aug"]["frozen"] > V["base"]["frozen"] > M["base"]["failure"]["cam"]["frozen"] and abs(F["aug"]["frozen"] - F["base"]["frozen"]) < 0.01
    assert [e[s1, k]["success"] for k in ("start", "base", "aug")] == [True, True, False] and [e[s2, k]["success"] for k in ("start", "base", "aug")] == [False, False, True]
    assert e[s1, "aug"]["acc_mm"] > 20 and e[s1, "aug"]["age_max"] < 5 and min(e[s2, k]["acc_mm"] for k in ("start", "base")) > 300
    assert max(new) < 40 and bs["between"]["ci"][1] < 0 and st["base"]["between"]["ci"][1] < 0 < st["aug"]["between"]["ci"][1]

    return f"""# T603b 估測時效與動作歷史（第二部分）：四對訓練的判定

日期：2027-01-02｜相依：[T603a](2027-01-02_T603a.md)｜資料：[data/{tag}.json](data/{tag}.json)（種子 0、1 的逐情境成敗在 [data/{S.TAG}.json](data/{S.TAG}.json)）

> **把「估測多久沒更新」與過去 4 步動作加進觀測，沒有可重複的效果。T603 到此結案，不採用。**
>
> * **四對訓練的結果有正有負**：相機條件的成功率，加新觀測減對照，逐對為 {'／'.join(f'{x:+.3f}' for x in d)}。平均 {cam['pooled']['diff']:+.3f}，計入種子間差異的 95 % 區間是 {tci(cam['between'])}，包含 0。
> * **換成測試集，方向就反過來**：各取最佳存檔在 200 個測試情境評估，差是 {ci(ab['pooled'])}。
> * **續訓後都比不續訓差**：測試集相機條件，起點策略直接移植 {avg['start']:.3f}，續訓後對照 {avg['base']:.3f}、加新觀測 {avg['aug']:.3f}。腳本是 {R['scripted']:.3f}。
> * **種子間差異很大**：逐對差的標準差 {sp['sd']:.3f}。照這個幅度，3 對訓練只能分辨約 {half3:.2f} 以上的差，要把誤差縮到 ±0.05 約需 {sp['n_need']} 對。
> * 四項判準：A1、A4 不成立；A3 成立；A2 形式上成立，但那是判準設計的漏洞造成的，修正後不成立。

## 1. 目的

[T603a](2027-01-02_T603a.md) 完成四對訓練中的兩對，兩個種子方向相反。本項補上後兩對，依訓練前寫好的判準做最終判定，並在沒有用過的 200 個測試情境評估。

T603a 結束時已經知道判準 A1 不會成立（種子 0 低於逐對下限）。所以本項的重點是效果有多大、隨訓練種子變動多少。

## 2. 方法

觀測、環境、訓練協定與評估條件和 T603a 完全相同，說明見其[第 2 節](2027-01-02_T603a.md#2-方法)。名詞：「加新觀測」＝續訓時觀測加上估測時效與過去 4 步動作；「對照」＝續訓、觀測不變；「起點」＝不續訓，把既有策略直接放進修正後的環境。

| 項目 | 內容 |
|---|---|
| 新訓練 | 訓練種子 2（起點鏈 2）與 11（起點鏈 1），兩組共 4 段，各 96 000 步，{min(new):.0f}–{max(new):.0f} 分鐘（在 40 分鐘上限內） |
| 合併 | 種子 0、1 的逐情境成敗取自 T603a 的 JSON。併入前以入庫的段末存檔重評 4 × 25 個情境，成敗全部相同 |
| 主要量 | 相機條件、驗證集 200 情境、60 000–96 000 步四個存檔的平均 |
| 測試集 | 每段取固定評估集最佳的存檔，在情境 1000–1199 評估（T603 先前沒有用過） |

訓練前另外寫明四件事（`scripts/t603_report.py` 檔頭，提交 `7347d97`），原判準 A1–A4 不變：

1. 同時列出以「對」為單位的區間。它包含 0 時，只能寫「沒有可重複的效果」。
2. A2 同時列原定義與修正版，以修正版為準。
3. 時效換成時鐘後，若差的區間含 0 且小於 0.03，就寫「分不出差別」。
4. A4 的「高於起點」以區間下界 > 0 判定。

### 可重現指令

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=. python3 scripts/t603_report.py --part b --check     # 種子 0、1 的重現檢查，約 1 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --part b --train     # 4 段訓練，約 38 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --part b --eval      # 4 行程約 61 分鐘，可續跑
PYTHONPATH=. python3 scripts/t603_report.py --part b --posthoc   # 約 10 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --part b --test      # 約 31 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --part b --analyse
PYTHONPATH=.:scripts python3 scripts/t603b_media.py
PYTHONPATH=.:scripts python3 scripts/t603b_write_md.py
```

指令序列（策略每 50 ms 輸出一次）：TCP 速度 3 維＋繞垂直軸轉速＋夾爪開合 → 關節速度 → 加速度限制 → 計算力矩內環。

## 3. 動畫

![起點、對照、加新觀測](../media/{tag}.gif)

左：起點直接移植；中：續訓的對照；右：續訓並加新觀測（訓練種子 {an['seed_model']} 的最佳存檔）。上排是場景，下排是相機影像：黃框＝估測、青框＝真實位置。兩個測試情境依規則挑選（第一個「起點成、加新觀測敗」與第一個「起點敗、加新觀測成」），不代表比例。完整版：[MP4](../media/{tag}.mp4)、[結束畫面](../media/{tag}_key.png)。

* 情境 {s1}：起點與對照放在離目標 {e[s1, 'start']['acc_mm']:.0f} mm 與 {e[s1, 'base']['acc_mm']:.0f} mm 處，成功。加新觀測的策略放在 {e[s1, 'aug']['acc_mm']:.1f} mm 處，剛好超過容許的 20 mm；手臂移開後相機重新看到工件，估測已正確，但策略沒有回頭修正。
* 情境 {s2}：起點停在工件旁沒有夾起，對照把手臂舉高後停住，兩者都沒有移動工件；加新觀測的策略放在 {e[s2, 'aug']['acc_mm']:.1f} mm 處，成功。

![關節與估測曲線](../media/{tag}_joint_curves.png)

## 4. 結果

### 4.1 判定

| 判準（T603a 訓練前訂定） | 結果 | 判定 |
|---|---|---|
| A1 改善相機條件：平均 ≥ +0.03、區間下界 > 0、每一對 ≥ −0.05 | 平均 {ci(cam['pooled'])}，但種子 0 為 {d[0]:+.3f} | **不成立** |
| A2 改善來自感知：區間下界 > 0 | 原定義 {ci(did['pooled'])}；修正版 {ci(did2['pooled'])} | 原定義成立，**修正版不成立**（以修正版為準） |
| A3 策略使用了新觀測 | 固定時效 {bl['age']['pooled']['diff']:+.3f}、固定動作歷史 {bl['act']['pooled']['diff']:+.3f}，兩個區間都低於 0 | 成立 |
| A4 採用：測試集上優於對照，也優於起點 | 對照 {ci(ab['pooled'])}；起點 {ci(as_['pooled'])} | **不成立** |

### 4.2 四對的差與種子間差異

![逐對的差](../media/{tag}_pairs.png)

{W.effect_table(M)}

* **平均的正值不能當成改善**。只看情境抽樣，{ci(cam['pooled'])} 不含 0；但這個區間只回答「換一批情境會怎樣」，沒有回答「重新訓練一次會怎樣」。把種子間差異算進去，區間是 {tci(cam['between'])}。
* **差異不只來自起點**。種子 1 與 11 由同一條鏈開始，只有訓練種子不同，差卻是 {d[1]:+.3f} 與 {d[3]:+.3f}。
* **逐對差的標準差 {sp['sd']:.3f}**，只有四對，所以這個估計本身也很粗（95 % 區間 {sp['sd_ci'][0]:.3f}–{sp['sd_ci'][1]:.3f}）。用它推算，要讓平均的誤差在 ±{sp['half']:.2f} 以內約需 {sp['n_need']} 對（{sp['n_need_ci'][0]}–{sp['n_need_ci'][1]} 對）；3 對的誤差是 ±{half3:.2f}，4 對是 ±{(cam['between']['ci'][1] - cam['between']['ci'][0]) / 2:.2f}。之後用同樣做法比較 RL 訓練設定時，要先看預期的差有沒有這麼大。

{W.pair_table(M)}

{W.train_table(M)}

這次每步約 18–20 ms，T603a 約 25–27 ms。兩次的處理器型號相同，原因沒有查。

### 4.3 測試集

![成功率](../media/{tag}_rates.png)

{W.test_table(M)}

* **方向和驗證集相反**：驗證集後段平均是 {cam['pooled']['diff']:+.3f}，測試集最佳存檔是 {ab['pooled']['diff']:+.3f}。兩者的情境與存檔挑選方式都不同，而且都在種子間差異的範圍內。
* **續訓沒有一段超過起點**。對照比起點低 {-bs['pooled']['diff']:.3f}，計入種子間差異後區間 {tci(bs['between'])} 仍低於 0；加新觀測低 {-as_['pooled']['diff']:.3f}，四對都是負的，但種子間區間 {tci(as_['between'])} 較寬，包含 0。
* 腳本策略在同一條件 200／200 成功。
* 起點的平均依四對計算（鏈 1 算兩次）；4.5 節的失敗型態表是三條鏈各算一次，所以起點是 {W.pct(F['start']['success'])}。

### 4.4 策略怎麼使用新觀測

評估時把新觀測換掉（誤差模型條件 model0，後段四點平均）：

{W.blank_table(M)}

* 固定任何一項都使成功率下降，四對一致，所以策略確實依賴新觀測。
* **時效的作用和時鐘分不出差別**：換成經過時間後差 {ci(clk['pooled'])}。T603a 的這個發現在後兩對也成立。
* **A2 的漏洞在後兩對也出現**：把無感知誤差條件的時效由恆為 0 改成相機的時效，成功率平均回升 {P['clean_age-clean']['pooled']['diff']:+.3f}。原定義的 A2 之所以「成立」，是因為策略在這個條件看到訓練時沒有的輸入而變差，不是因為相機條件變好。

### 4.5 失敗型態與保留率

![失敗型態](../media/{tag}_fail.png)

{W.fail_table(M)}

* **預期的改善沒有出現**。新觀測本來要減少「估測已失準還照著舊位置去夾」。這類失敗在測試集是 {W.pct(F['aug']['fail_frozen'])}，對照 {W.pct(F['base']['fail_frozen'])}；在驗證集後段 {W.pct(V['aug']['fail_frozen'])}，對照 {W.pct(V['base']['fail_frozen'])}，沒有比較少。
* **主要的失敗是估測正常、策略自己沒做好**：測試集起點 {W.pct(F['start']['fail_other'])}，續訓後 {W.pct(F['base']['fail_other'])}（對照）與 {W.pct(F['aug']['fail_other'])}（加新觀測）。續訓後多出來的失敗主要在這一類。

{W.keep_table(M)}

（加新觀測的「無感知誤差」欄用時效取自相機的版本，避開 4.4 節的漏洞。）

* 續訓後的比值接近 1（{keep['對照（最佳）']['ratio']:.3f} 與 {keep['加新觀測（最佳）']['ratio']:.3f}，起點 {keep['起點']['ratio']:.3f}），但這不是感知變好：兩個條件的成功率都下降，沒有誤差的條件降得更多。保留率也沒有高於起點。這和 [T302b](2026-12-07_T302b.md) 的提醒相同：基準成功率下降時，落差會跟著縮小。

## 5. 問題與限制

* **「沒有可重複的效果」不等於「證明沒有效果」**。四對的區間是 {tci(cam['between'])}，真實的差若在 ±0.1 以內，這個設計看不出來。能排除的是大幅改善（超過約 +{cam['between']['ci'][1]:.1f}）。
* 四對只有三個起點；種子 1 與 11 共用起點，所以四對不完全獨立，以對為單位的區間可能偏窄。
* 結論只適用於這裡的做法：由舊環境訓練的策略，在感知環境用 SAC 接續 96 000 步、回放緩衝由空白開始。從頭訓練、循環網路、更長的訓練都沒有測試。
* 續訓為什麼變差，仍沒有用實驗分開（感知誤差、換手臂模型、清空回放緩衝同時存在）。
* 最佳存檔由 50 個固定情境挑選，挑選本身有雜訊；種子 0 的加新觀測挑到的存檔，在驗證集是四個後段存檔中最低的。
* 段內各時間點的存檔沒有入庫，逐情境成敗都在 JSON。

測試：{M.get('pytest', '（待填）')}

## 6. 結論

1. **不採用估測時效與動作歷史**。T302b 推測「策略不知道估測過時」是瓶頸；補上這項資訊後，相機條件沒有可重複的改善，對應的失敗也沒有減少。
2. **相機條件的建議不變**：使用腳本＋預拍（測試集 {R['scripted']:.3f}）。RL 直接移植起點策略（{avg['start']:.3f}），不要在感知環境續訓，並保留 T208c 的腳本退路。
3. **種子間差異是比較 RL 設定時的主要限制**。逐對差的標準差約 {sp['sd']:.2f}，3 個種子只看得出約 {half3:.2f} 以上的差。只報告情境抽樣的區間，會把雜訊寫成效果。
4. **對 T604 的影響**：同樣 3 個種子、同樣的接續協定，只能回答很大的差異。開始前要先決定增加種子數，或改用變異較小的設計。
"""
