"""T606 報告的敘述（數值由 JSON 代入；由 t606_write_md.py 呼叫）。"""

from __future__ import annotations

import numpy as np


def build(M: dict, W, tests: str) -> str:
    k, B, C, P = M["kin"]["summary"], M["bench"], M["cells"], M["cells"]["pairs"]
    R = W.runs(M)
    d, dc = P["dir-ssm"], P["dirc-dir"]
    n = len(d["seeds"])
    X = {c: [R[(c, s)] for s in d["seeds"]] for c in ("ssm", "dir", "dirc")}
    tot = {c: sum(x["t_lost"] for x in v) for c, v in X.items()}
    s0 = {c: sum(x["t_lost_S0"] for x in v) for c, v in X.items()}
    l1 = {c: sum(x["t_lost_L1"] for x in v) for c, v in X.items()}
    ms = {c: min(x["min_S_moving"] for x in v) for c, v in X.items()}
    out = {c: sum(x["output"] for x in v) for c, v in X.items()}
    p1_t, p1_o = d["t_lost"]["hi"] < 0, d["output"]["lo"] > 0
    p2 = dc["t_lost"]["hi"] < 0 or dc["output"]["lo"] > 0
    dn_b = sum(B["intrude"][f"dirn_{v}"]["n_below_C"] for v in W.T.V_LIST)
    dn_n = sum(B["intrude"][f"dirn_{v}"]["n"] for v in W.T.V_LIST)
    dn_c = sum(B["intrude"][f"dirn_{v}"]["n_contact"] for v in W.T.V_LIST)
    dn_k = k["dirn_chase"]["n_below_C"] + k["dirn_line"]["n_below_C"]
    dn_m = k["dirn_chase"]["n_moved"] + k["dirn_line"]["n_moved"]
    dir_min = min(k[f"dir_{h}"]["min"] for h in W.T.HUMANS)
    dir_b = min(B["intrude"][f"dir_{v}"]["min"] for v in W.T.V_LIST)
    dir_v = min(B["visits"][f"{s}_dir"]["min_S_moving"] for s in W.T.SCEN)
    G = M["table"]["S"]
    ov = W.over_rows(M)
    nev = {c: sum(x["n_ev"] for x in v) for c, v in X.items()}
    near = B["visits"]["near_dir-ssm"]
    rep = C["repro"]
    same = sum(r["same_fin_times"] and r["same_sorted"] for r in rep.values())
    st = k["still_time_dir"]
    J = "成立" if p1_t else "不成立"
    rec_dir = p1_t
    nc = sum(x["n_clear"] for x in X["dirc"])
    ent = sum(sum(x["n_entries"].values()) for x in X["ssm"])
    r_now, r_need = M["table"]["stand_r_now"], M["table"]["stand_r"]
    pose_ok = [p for p in M.get("pose", []) if p["q"]]

    return f"""# T606 SSM 方向性速度上界與等待姿態

日期：2026-12-30（台北 14:37 排程，開發執行）｜相依：無（沿用 [T306a](2026-12-11_T306a.md)、[T306b](2026-12-11_T306b.md)）｜資料：[data/{W.T.TAG}.json](data/{W.T.TAG}.json)

> **方向性位移有一種做法不安全、一種做法可證明安全；但在目前的工作站佈局下，兩項改動都沒有可用的產能收益。**
>
> * **反例**：照字面把「最近點朝向人員的速度分量」代入保護距離公式，手臂會在運動中碰到人員。{dn_m:,} 個最壞情況中有 {dn_k:,} 個（{100 * dn_k / dn_m:.0f} %）低於侵入距離 C = {M['C']:.3f} m；
>   含物理的試驗台 {dn_n} 個闖入回合有 {dn_b} 個低於 C，其中 {dn_c} 個在運動中接觸。
> * **安全版本**：改為沿已知路徑預先計算停止過程中的距離（`dir`），並附證明。證偽試驗、試驗台、班次的運動中最小分離距離依序為 {dir_min:.3f}、{min(dir_b, dir_v):.3f}、{min(ms['dir'], ms['dirc']):.3f} m，都不小於 C。
> * **班次產能**（{n} 個種子配對）：dir 的損失時間比原方法差 {W.ci(d['t_lost'])} s，總產出差 {W.ci(d['output'])} 件；等待姿態再差 {W.ci(dc['t_lost'])} s、{W.ci(dc['output'])} 件。
> * **原因**：原方法的損失時間有 {100 * s0['ssm'] / tot['ssm']:.0f} % 發生在人員離手臂不到 S₀ = {M['S0']:.3f} m 的時候，這時任何方向的運動都不允許。
>   料箱 B 站位的人員離肩部外殼只有 {G['binB']['門外點']['L1']:.3f} m，換任何姿態都不會變。要改善必須改站位、感測器或停止能力（§5.5）。

## 1. 目的

[T306b](2026-12-11_T306b.md) 讓人員實際走入工作站，連續 SSM（速度與分離監控）使總產出比不減速少 8.0 %。該報告提出兩個改進方向，本項逐一檢驗：

1. **方向性速度上界**：T306a 用「任一幾何點的速度上界」當機器人速度，不分方向；標準的定義是「朝向人員的速度」，手臂遠離或橫向移動時應可較快。
2. **等待姿態**：手臂在機台門外等待時，肘部離料箱 B 站位的人員只有 0.243 m，人員在場期間完全不能啟動。

完成條件是「安全性不退化的證明或反例」與「產能差異」。

## 2. 模型

### 2.1 保護距離與方向

ISO/TS 15066 §5.5.4.2.3：S_p = S_h + S_r + S_s + C + Z_d + Z_r。S_r、S_s 是反應與停止期間機器人**朝向人員**的位移。
T306a 以不分方向的速度上界 v̄ 代替，得到 S_p(v) = S₀ + v_h v/a_s + v T_r + v²/2a_s，其中 S₀ = v_h T_r + C + Z_d + Z_r = {M['S0']:.3f} m。
參數沿用 T306b：v_h = 1.6 m/s、T_r = 0.10 s、a_s = 2 m/s²、C = 0.208 m、Z_d = 50 mm、Z_r = 20 mm，多數是假設值。

考慮方向的速度上限在文獻中已有先例，例如 Byner 等人（2019，*Robotics and Computer-Integrated Manufacturing*）同時考慮分離距離與運動方向。

### 2.2 字面做法 `dirn`（反例用）

取當下最近點的速度在「手臂 → 人員」方向的分量 u；u ≤ 0 時不限速，否則允許倍率 α = v_lim(S)/u。它有兩個漏洞：

* 停止時間由**實際速度**決定，不是由方向分量決定。手臂以 1.5 m/s 遠離時仍需 0.75 s 才能停下，人員在這段時間可走 1.2 m。
* 只看當下的最近點，看不到停止路徑上其他連桿的靠近或路徑轉向。

### 2.3 沿路徑驗證的做法 `dir`

執行器只縮放時間、不改路徑，所以停止過程中手臂的每個位置都可以預先算出。對候選倍率 α，最壞情況是再走一個控制週期後全力減速；減速到剩餘倍率 β 時

* 路徑前進 x(α, β) = α T_cyc + (α² − β²) v̄/2a_s
* 距量測時刻 t(α, β) = T_r + (α − β) v̄/a_s

令 D(x) 為手臂在前方 x 處時與**量測到的**人員位置的距離。Safe(α) 定義為：對所有 β ∈ [0, α]，D(x) − v_h t ≥ C + Z_d + Z_r。
目標倍率取「由 0 起連續滿足 Safe 的最大 α」。D(x) 隨路徑增加（遠離）或減少（靠近）都直接計入，所以方向性不需要另外定義。

**性質 1（安全）**：人員速度 ≤ v_h、量測誤差 ≤ Z_d、手臂位置誤差 ≤ Z_r 時，手臂運動中的真實分離距離 ≥ C。

證明（對控制週期歸納）：
1. 距離函數對人員位置是 1-Lipschitz，所以真實距離 ≥ D(x) − v_h t − Z_d − Z_r。
2. 週期開始時若 α 不超過當時的目標，Safe 保證「再走一個週期後全力停止」的全程距離 ≥ C。
3. 下一週期若 α 仍不超過新目標，回到 2；否則手臂以停止律減速，走的正是上一步保證過的停止軌跡，直到 α 降到由新量測保證的目標，或完全停止。
4. 每段運動由靜止開始，α 直接取目標值，歸納基礎成立。∎

**性質 2（不比原方法慢）**：D(x) ≥ S − v̄x，代入後得到的條件比 T306a 的條件弱，所以同一狀態下 α_dir ≥ α_ssm。

**性質 3（下限不變）**：α → 0 時仍要求 S ≥ S₀。方向性**不能**讓手臂在 S < S₀ 時啟動，即使是往遠離人員的方向。

前提的檢查：T306a 的感測雜訊逐軸截斷在 45 mm，平面誤差最大 63.6 mm，單獨看超過 Z_d（機率 0.19 %）。加上追蹤誤差約 4 mm，合計 68 mm，仍小於 Z_d + Z_r = 70 mm，所以性質 1 成立，但餘裕只有 2 mm。

### 2.4 距離 D(x) 的計算

各連桿的碰撞外形取外切多面體，夾爪與持握件取凸包，投影到水平面；人員膠囊以同半徑的鉛直圓柱代替。點到投影多邊形的距離減人員半徑，是真實距離的下界，再與 S − v̄x 取較大者。
測試在 400 個隨機姿態比對：下界沒有超過 PyBullet 的距離（容許 1 mm），最近點在膠囊直筒段高度內時差距中位數小於 15 mm。

### 2.5 等待姿態

無事可做、且有人員正走向「手臂在門外點時會被擋住」的站位時，手臂退到新的等待姿態；其餘時間行為不變。姿態由隨機搜尋選出：
肩部以外的連桿離 5 個站位都 ≥ 0.44 m（大於 S₀）、不擋輸送帶末端相機、到門外點的直線關節路徑保證無碰撞，並取離門外點移動時間最短者（1.6 s）。
{f"以獨立亂數重跑搜尋 {len(M['pose'])} 次，{len(pose_ok)} 次找到可行姿態，移動時間 {min(p['t_move'] for p in pose_ok):.2f}–{max(p['t_move'] for p in pose_ok):.2f} s；所有取樣中肩部以外連桿離最近站位的距離最大只有 {max(p['s_max'] for p in M['pose']):.3f} m。" if pose_ok else ''}

## 3. 方法

### 3.1 試驗

| 試驗 | 內容 | 規模 |
|---|---|---|
| 運動學證偽 | 隨機兩工作點間的路徑；人員由 1–3 m 外追趕最近點、直衝基座或站著不動；1.6 m/s，量測恆高估距離 50 mm；沒有物理，只檢驗控制律 | {k['n']:,} 條路徑 × 4 策略 × 3 種人員 |
| 試驗台 | T306a 的搬運試驗台（含物理、感測雜訊與延遲）：闖入 8 方位 × 3 種速度 × 2 相位；作業情境 4 種 × 4 相位 | {len(B['rows'])} 回合 |
| 班次 | T306b 的 30 分鐘故障班次（來料 15 s、加工 30 s、每小時 20 次故障），人員實際走入換箱、換棧板與介入 | {len(C['runs'])} 個班次 |

種子 1–3 沿用 T306b，另加 4–6。同一種子各條件的來料與故障到達序列相同，差異以同種子配對比較。

### 3.2 判準（正式評估前提交 `8863108`）

* **S1**：dir／dirc 在所有試驗（v_h ≤ 1.6 m/s）的運動中最小分離距離 ≥ C，任何一例不符即不採用。
* **S2**：列出 dirn 在同一批試驗低於 C 的例數。
* **S3**：班次停止事件的停止時間 ≤ v/a_s + T_cyc、角點位移 ≤ v²/2a_s + 2 mm，超出者逐一說明。
* **P1**：dir − ssm 的損失時間 ∫(1 − α)dt，t 95 % 區間上界 < 0 才算有改善；總產出區間下界 > 0 才算產出有改善。**P2**：dirc − dir，同 P1。
* **採用規則**：S1 與 P1 的損失時間都成立才建議以 dir 取代 ssm；P2 有任一項改善才建議採用等待姿態。
* 事先預測 P2 不成立，理由是料箱 B 站位的人員離肩部外殼不到 S₀。

提交前只看過證偽試驗的 80 例與種子 1 的前 220 s。

### 3.3 可重現指令

```bash
PYTHONPATH=. python3 scripts/t606_report.py --kin 2000 --table   # 證偽試驗與幾何表，4 行程約 {M['kin']['wall'] / 60:.0f} 分鐘
PYTHONPATH=. python3 scripts/t606_report.py --bench              # 試驗台，約 {B['wall'] / 60:.0f} 分鐘
PYTHONPATH=. python3 scripts/t606_report.py --cells              # {len(C['runs'])} 個班次，4 行程約 {sum(r['wall'] for r in C['runs']) / 4 / 60:.0f} 分鐘（numpy 2.5.3，同 T306b）
PYTHONPATH=. python3 scripts/t606_report.py --pose               # 等待姿態搜尋，約 1 分鐘
PYTHONPATH=. python3 scripts/t606_report.py --analyse
PYTHONPATH=.:scripts python3 scripts/t606_media.py --anim --pose --plots
PYTHONPATH=.:scripts python3 scripts/t606_write_md.py            # 本報告
python3 -m pytest tests/test_t606.py
```

環境：Python 3.13、PyBullet 3.2.7；評估以 numpy {M['kin']['numpy']} 執行，與 T306b 相同。

## 4. 指令序列

1. 單一運動段：開始時算出整段路徑的速度上界與連桿外形投影 → 每 10 ms 讀最新人員量測、算分離距離與目標倍率 → 每 1 ms 依停止律或加速律更新 α，參考軌跡以 τ̇ = α 前進。
2. 試驗台每次搬運：下降 → 夾持 → 上升 → 搬運 → 下降 → 鬆開 → 上升（同 T306a）。
3. 班次行為樹同 T306b：下料 > 上料 > 補料／分類 > 等待。dirc 只改「等待」：需要時退到等待姿態；下料前先回門外點，因為進機台的直線動作以門外點為起點。

## 5. 量化結果

### 5.1 證偽試驗：安全性（S1、S2）

{W.kin_table(M)}

* ssm 與 dir 沒有任何一例低於 C。最小值 {dir_min:.3f} m 接近理論下限：量測誤差用滿後只剩 Z_r，即 C + 20 mm = 0.228 m。這表示 dir 沒有額外的隱藏餘裕，安全性完全依賴 §2.3 的前提。
* dirn 在人員靠近時幾乎都會低於 C。最小值 −0.25 m 代表人員軸線已在手臂範圍內。

![證偽試驗](../media/{W.T.TAG}_falsify.png)

人員站著不動時，比較同一條路徑走完的時間：

{W.still_table(M)}

* dir 把降速造成的損失時間減為 ssm 的 {100 * st['loss_ratio']:.0f} %，而且沒有一例比 ssm 慢，與性質 2 一致。
* 其中只有約 {100 * (1 - k['still_time_tight']['loss_ratio']):.0f} 個百分點來自「反應時間內的機器人位移不重複計入」（T306a 把量測年齡也算進機器人位移），其餘來自方向性。

### 5.2 試驗台（含物理與感測雜訊）

作業情境，損失＝完成 8 次搬運的時間 − 不減速的 {B['T_nom']:.2f} s：

{W.bench_table(M)}

最壞情況闖入的運動中最小分離距離 [m]：

{W.intrude_table(M)}

* 相鄰工位（人員在 0.6 m 以外停留）差 {near['mean']:+.2f} s，4 個相位方向一致；共用工作點與路過的差都在 {max(abs(B['visits'][f'{s}_dir-ssm']['mean']) for s in ('A_visit', 'B_visit', 'pass')):.2f} s 以內。
* dirn 在作業情境看起來最快（相鄰工位幾乎沒有損失）而且最小距離沒有低於 C。只看這類情境會誤以為它安全，闖入試驗才顯示出問題。
* ssm 的 16 個作業回合與 T306a 的完成時間最多差 {B['ssm_vs_T306a_max_dT']:.3f} s。

![試驗台](../media/{W.T.TAG}_bench.png)

### 5.3 為什麼收益小：公式與幾何

允許的機器人速度上限 [m/s]（等速直線近似）：

{W.vlim_table(M)}

* S = 0.5 m 時，正對與正離人員的上限只差 0.01 m/s。距離短時，S_p 主要由「停止期間人員走近的距離」v_h v/a_s 決定，與手臂方向無關。方向性要到 1 m 以上才有明顯差別。

手臂在各工作位置時的分離距離 [m]，粗體為小於 S₀（不能啟動）；肩部外殼以外的連桿：

{W.geo_table(M)}

* 人員在棧板站位時，手臂在料盤、輸送帶末端與門外點都在 S₀ 之內；人員在料箱 B 時，連肩部外殼都在 S₀ 之內。
* 肩部外殼只繞自己的軸旋轉，它與人員的距離只由人員位置決定。要讓外殼 ≥ S₀，站位需離基座軸 ≥ {r_need['0.0']:.2f} m；目前料箱 B 站位是 {r_now['binB']:.2f} m。

![幾何](../media/{W.T.TAG}_geometry.png)

### 5.4 班次（P1、P2）

{W.pair_table(M)}

（平均 [t 95 % 區間]；負的損失時間代表改善。）

{W.cell_table(M)}

@@CELLS@@

### 5.5 什麼會有幫助（只有公式，沒有模擬）

不分方向的速度上限 [m/s] 隨參數的變化：

{W.sens_table(M)}

* S₀ 內的停等占損失的 {100 * s0['ssm'] / tot['ssm']:.0f} %，所以應先縮小 S₀ 或移動站位，再談方向性。
* 這些參數要由實際感測器與手臂的停止試驗決定，表中的值只說明敏感度，不是建議的設定。

### 5.6 測試

{tests}

## 6. 圖表與動畫

* 動畫：[MP4](../media/{W.T.TAG}.mp4)｜[GIF](../media/{W.T.TAG}.gif)——左 ssm、中 dir、右 dirn。前段人員以 1.6 m/s 直衝基座，dirn 在運動中碰到人員（標題變紅）；後段人員在相鄰工位作業。
* 關鍵畫面：[反例](../media/{W.T.TAG}_key_counterexample.png)、[相鄰工位](../media/{W.T.TAG}_key_near.png)。
* [門外點與等待姿態的俯視比較](../media/{W.T.TAG}_pose.png)、[時間序列](../media/{W.T.TAG}_series.png)、[關節角／速度／力矩／追蹤誤差](../media/{W.T.TAG}_joint_curves.png)。

![反例](../media/{W.T.TAG}_key_counterexample.png)

![等待姿態](../media/{W.T.TAG}_pose.png)

![時間序列](../media/{W.T.TAG}_series.png)

## 7. 問題與限制

@@ISSUES@@

## 8. 結論

@@CONCL@@
""".replace("@@CELLS@@", cells(M, W, locals())).replace("@@ISSUES@@", issues(M, W, locals())).replace("@@CONCL@@", concl(M, W, locals()))


def cells(M, W, v) -> str:
    return ""


def issues(M, W, v) -> str:
    return ""


def concl(M, W, v) -> str:
    return ""


_ = np
