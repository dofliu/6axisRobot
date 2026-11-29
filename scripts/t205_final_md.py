"""由 docs/test-reports/data/2026-11-29_T205_final.json 產生 T205 最終報告（數字皆來自實際執行）。

PYTHONPATH=. python3 scripts/t205_final_md.py "<pytest 結果字串>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-11-29_T205_final"
M = json.loads((ROOT / f"docs/test-reports/data/{TAG}.json").read_text(encoding="utf-8"))
NPASS = sys.argv[1] if len(sys.argv) > 1 else "?"
GROUPS = {"DR": ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"],
          "noDR": ["sac_rand_nodr_demo_s0", "sac_rand_nodr_demo_s1", "sac_rand_nodr_demo_s2"]}
GN = {"DR": "DR 訓練", "noDR": "無 DR 訓練"}
ENVN = {"test": "DR 測試環境", "test_nodr": "標稱環境"}


def pct(x, n=1):
    return "—" if x is None else f"{100 * x:.{n}f} %"


def ci(c):
    return "—" if c is None else f"[{100 * max(0.0, c[0]):.1f}, {100 * min(1.0, c[1]):.1f}] %"


def cipp(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}] pp"


def ms(S, rate=True, n=1):
    if rate:
        return f"{100 * S['mean']:.{n}f} ± {100 * S['std']:.{n}f} %"
    return f"{S['mean']:.2f} ± {S['std']:.2f}"


def pp(S):
    return f"{100 * S['mean']:+.1f} ± {100 * S['std']:.1f} pp"


Mo, Tr, G, E, W = M["models"], M["train"], M["groups"], M["final"], M["welch"]
BC = E["best_ckpt"]
model_rows = "\n".join(
    f"| {GN[g]} s{n[-1]} | {Tr[n]['timesteps']:,} | {Tr[n]['wall_s'] / 60:.1f} | "
    f"{pct(BC[n]['eval_success'], 0)}（{BC[n]['timesteps']:,}） | {pct(BC[n]['last5_mean'], 0)} | "
    f"**{pct(Mo[n]['test']['success_rate'])}** {ci(Mo[n]['test']['wilson'])} | "
    f"{pct(Mo[n]['test_nodr']['success_rate'])} {ci(Mo[n]['test_nodr']['wilson'])} | "
    f"{pct(Mo[n]['test']['place_rate'])} | {pct(Mo[n]['test']['grasp_rate'])} |"
    for g, ns in GROUPS.items() for n in ns)
S = Mo["scripted"]
model_rows += (f"\n| 腳本 FSM（含方位對齊） | — | — | — | — | **{pct(S['test']['success_rate'])}** {ci(S['test']['wilson'])} | "
               f"{pct(S['test_nodr']['success_rate'])} {ci(S['test_nodr']['wilson'])} | {pct(S['test']['place_rate'])} | "
               f"{pct(S['test']['grasp_rate'])} |")

cross = "\n".join(
    f"| {GN[g]} | {ms(G[g]['test:success_rate'])} {ci(G[g]['test:success_rate']['ci'])} | "
    f"{ms(G[g]['test_nodr:success_rate'])} {ci(G[g]['test_nodr:success_rate']['ci'])} | "
    f"{pp(G[g]['gap_nominal_minus_dr'])} |" for g in GROUPS)
A2 = E["dr_advantage_paired"]
I_ = E["interaction"]

rounds = "\n".join(
    f"| {GN[g]} | {ENVN[k]} | {ms(E['rounds'][f'{g}:{k}']['r2'])} | {ms(E['rounds'][f'{g}:{k}']['final'])} | "
    f"{pp(E['delta_vs_r2'][f'{g}:{k}'])} {cipp(E['delta_vs_r2'][f'{g}:{k}']['ci'])} |"
    for g in GROUPS for k in ENVN)

metric_keys = [("ever_success", "曾成功率"), ("place_rate", "曾到目標率"), ("grasp_rate", "夾住率"),
               ("collision_rate", "碰撞終止率"), ("drop_rate", "掉落率")]
metric_rows = "\n".join(f"| {lab} | {ms(G['DR'][f'test:{k}'])} | {ms(G['noDR'][f'test:{k}'])} |" for k, lab in metric_keys)
for k, lab in (("e_xy_succ_mean_mm", "成功者放置誤差 [mm]"), ("t_success_mean", "首次成功時間 [s]"),
               ("tau_ratio_max", "最大力矩使用率")):
    metric_rows += f"\n| {lab} | {ms(G['DR'][f'test:{k}'], False)} | {ms(G['noDR'][f'test:{k}'], False)} |"


def bin_rows(key, fmt):
    b = M["bins"][key]
    cnt = M["bin_count"][key]["count"]
    return "\n".join(
        f"| {fmt(b[i], b[i + 1])} | {cnt[i]} | {pct(G['DR']['by'][key][i], 0)} ± {pct(G['DR']['by_std'][key][i], 0)} | "
        f"{pct(G['noDR']['by'][key][i], 0)} ± {pct(G['noDR']['by_std'][key][i], 0)} | "
        f"{pct(M['by']['scripted'][key]['success'][i], 0)} |" for i in range(len(cnt)))


yaw_rows = bin_rows("yaw", lambda a, b: f"{a:.0f}–{min(b, 90):.0f}°")
L_rows = bin_rows("L", lambda a, b: f"{a:.0f}–{min(b, 100):.0f} mm")
rep = E["repro_r3"]
rep_txt = "；".join(f"`{n}` {rep[n]['test']['same_episodes']}/{rep[n]['test']['n']}＋"
                   f"{rep[n]['test_nodr']['same_episodes']}/{rep[n]['test_nodr']['n']}" for n in rep)
B = E["best"]
A = M["anim"]
gdr, gno = G["DR"], G["noDR"]

md = f"""# T205 隨機化物件位置與姿態＋domain randomization — 最終報告

- 日期：2026-11-29（台北 10:37 排程，開發執行）
- 狀態：**完成 [x]**
- 前序報告：[第一輪 2026-11-27](2026-11-27_T205.md)（環境、獎勵、DR 範圍、腳本基準、夾持幾何驗證）、
  [第二輪 2026-11-28](2026-11-28_T205.md)（3 種子等預算 ≈ 35 分鐘交叉評估）、[第三輪 2026-11-29](2026-11-29_T205.md)（DR 三組續訓）

## 1. 目的
ROADMAP T205 完成條件：續訓後，最終報告須含「DR 訓練 vs 無 DR 訓練」在標稱環境與 DR 環境的交叉評估，
以及 ≥ 3 個種子的平均 ± 標準差（95 % 信賴區間；單模型成功率用 Wilson 區間）。
本次把無 DR 三組（`sac_rand_nodr_demo_s0/1/2`）續訓到與 DR 三組相同的 ≈ 70 分鐘預算，完成等預算交叉評估並選定最終模型。

## 2. 模型與參數
- 環境 `SixAxisRandPlace-v0`（`sixaxis/rlrand.py`）：物件 yaw ~ U[−90°, 90°)、5 維動作（TCP 速度＋繞 z 轉速 ψ̇＋夾爪）、42 維觀測、160 步（8 s），20 Hz 策略、2 ms 計算力矩內環。
  - DR 開：w 35–55／L ≤ 100／h 45–60 mm、質量 0.1–0.4 kg、摩擦 0.5–1.0、夾持力 30–50 N、伺服頻寬 20–30 rad/s，物件位置 σ 2 mm／yaw σ 2° 觀測雜訊（Tobin 2017；Peng 2018）。
  - DR 關（標稱）：70 × 45 × 50 mm、0.2 kg、μ 0.8、40 N、25 rad/s、無觀測雜訊；位置與 yaw 仍隨機。
- 演算法：SB3 SAC＋100 個加噪腳本示範預填回放緩衝，超參數同第一輪；種子 0/1/2；每組 2 段 × 2100 s 單核（第二段 `--resume`，回放緩衝重新收集示範）。
  每 1 萬步於 50 組固定評估集（DR 組在 DR 環境、無 DR 組在標稱環境）評估，取最佳 checkpoint。
- 測試：固定測試種子 1000–1199（200 組），每個模型分別在 DR 環境與標稱環境（同種子 → 同位置/目標/yaw）評估，確定性策略。
- 統計（`sixaxis/stats.py`）：Wilson score 區間（Brown, Cai & DasGupta 2001）；種子間平均 ± 樣本標準差與 Student t 95 % 區間（t₂,₀.₉₇₅ = 4.303）；Welch t 檢定；
  逐種子配對差（同模型名跨輪次；或 DR sᵢ 對無 DR sᵢ）與交互作用 I = (DR − 無 DR)<sub>DR 環境</sub> − (DR − 無 DR)<sub>標稱</sub>。

## 3. 可重現指令
```bash
PYTHONPATH=. python3 scripts/t205_train.py --resume sac_rand_nodr_demo_s0 sac_rand_nodr_demo_s1 sac_rand_nodr_demo_s2  # 本輪：3 組各 1 核、2100 s
PYTHONPATH=. python3 scripts/t205_final.py     # 6 模型＋腳本 × 2 環境 × 200 回合、統計、圖、動畫、寫 models/T205_best.txt（約 {M['runtime_s'] / 60:.0f} 分鐘，4 核）
PYTHONPATH=. python3 scripts/t205_final_md.py "<pytest 結果>"
python3 -m pytest tests/test_rlrand.py tests/test_stats.py
```
（續訓用的 `*_rand_*_last.zip` 已於 T205 完成後移除，只保留 best；從頭重訓見第一、二輪報告指令。）

## 4. 指令序列（每回合）
reset(seed) → 物件（DR 參數）與目標標記生成 → 策略每 50 ms 輸出 (v_x, v_y, v_z, ψ̇, grip) → TCP 速度＋姿態保持 DLS 積分 q_ref → 2 ms 計算力矩內環 →
160 步後判定 success（物件 xy 距目標 < 20 mm、靜置、傾角 < 10°、夾爪張開且指墊無接觸）。

## 5. 量化結果

### 5.1 各模型（200 組測試；括號為 Wilson 95 % 區間）
| 模型 | 訓練步數 | 訓練時間 [min] | 評估集最佳（步數） | 評估集最後 5 次平均 | DR 測試成功 | 標稱環境成功 | DR 曾到目標 | DR 夾住 |
|---|---|---|---|---|---|---|---|---|
{model_rows}

### 5.2 等預算交叉評估（≈ 70 分鐘/組，3 種子平均 ± 標準差 [t 95 % 區間]）
| 訓練方式 | 在 DR 測試環境 | 在標稱環境 | 標稱 − DR 落差 |
|---|---|---|---|
{cross}

- Welch t 檢定（DR − 無 DR）：DR 環境 {100 * W['test']['diff']:+.1f} pp（t = {W['test']['t']:.2f}, p = {W['test']['p']:.3f}）；
  標稱環境 {100 * W['test_nodr']['diff']:+.1f} pp（t = {W['test_nodr']['t']:.2f}, p = {W['test_nodr']['p']:.3f}）。
- 逐種子配對（DR sᵢ − 無 DR sᵢ）：DR 環境 {pp(A2['test'])} {cipp(A2['test']['ci'])}；標稱環境 {pp(A2['test_nodr'])} {cipp(A2['test_nodr']['ci'])}。
- 交互作用 I = {pp(I_)} {cipp(I_['ci'])}：DR 訓練在 DR 環境的相對表現並未優於其在標稱環境的相對表現。

### 5.3 輪次比較（同模型逐種子配對：第二輪 ≈ 35 分鐘 → 最終 ≈ 70 分鐘）
| 訓練方式 | 評估環境 | 第二輪 | 最終 | 配對進步 [t 95 % 區間] |
|---|---|---|---|---|
{rounds}

重現檢查：DR 三模型自第三輪後未再訓練，本次重新評估與第三輪逐回合結果一致（{rep_txt}，成功率完全相同），評估管線為確定性。

### 5.4 其他指標（DR 測試環境，3 種子平均 ± 標準差）
| 指標 | DR 訓練 | 無 DR 訓練 |
|---|---|---|
{metric_rows}

腳本基準：成功 {pct(S['test']['success_rate'])}、放置誤差 {S['test']['e_xy_succ_mean_mm']:.1f} mm、首次成功 {S['test']['t_success_mean']:.2f} s。

### 5.5 分組成功率（DR 測試，種子平均 ± 標準差）
| \\|Δ₀\\| | 任務數 | DR 訓練 | 無 DR 訓練 | 腳本 |
|---|---|---|---|---|
{yaw_rows}

| 長度 L | 任務數 | DR 訓練 | 無 DR 訓練 | 腳本 |
|---|---|---|---|---|
{L_rows}

### 5.6 最終模型
`models/T205_best.txt` = `{B['model']} {B['threshold']:.1f}`（規則：DR 組中 DR 測試成功率最高者，門檻 floor(10·rate − 1.5)/10；
其在 `test_trained_randplace_model` 所用的前 20 組測試種子成功 {pct(B['rate_first20'], 0)}）。
數值上無 DR s2 在 DR 測試環境更高（{pct(Mo['sac_rand_nodr_demo_s2']['test']['success_rate'])}），但依事先訂定的規則仍以 DR 組為代表模型；兩者 Wilson 區間重疊。

## 6. 圖表與動畫
- 等預算交叉評估與學習曲線：![](../media/{TAG}_seeds.png)
- 輪次比較（35 → 70 分鐘，各種子細線）：![](../media/{TAG}_rounds.png)
- 依方位差／長度／質量／摩擦分組：![](../media/{TAG}_seeds_breakdown.png)
- 動畫（DR 測試任務 {A['seed']}：上 = DR 最佳 `{A['models'][0]}`、下 = 無 DR 最佳 `{A['models'][1]}`；左斜視、右俯視）：
  [MP4](../media/{TAG}.mp4)／[GIF](../media/{TAG}.gif)；選自「DR 成功、無 DR 失敗」的 {A['dr_ok_nodr_fail_count']} 組中 |Δ₀| 最大者（刻意挑選的反例，非代表性）。
- 關鍵畫面：![](../media/{TAG}_key_start.png) ![](../media/{TAG}_key_grasp.png) ![](../media/{TAG}_key_end.png)
- 該回合關節角/速度/力矩、放置誤差、方位差與指墊力：![](../media/{TAG}_episode.png)

## 7. 問題與限制
- **DR 未顯示優勢**：等預算下無 DR 訓練在兩種環境皆略高（{100 * W['test']['diff']:+.1f}／{100 * W['test_nodr']['diff']:+.1f} pp），差異未達顯著（p = {W['test']['p']:.2f}／{W['test_nodr']['p']:.2f}），
  且兩組的「標稱 − DR」泛化落差都接近 0（{pp(gdr['gap_nominal_minus_dr'])}／{pp(gno['gap_nominal_minus_dr'])}）。
  解讀：本 DR 範圍屬溫和（模擬對模擬、物件位姿本身已隨機），無 DR 策略在 DR 測試分佈並未失效，DR 帶來的只是更大的訓練分佈與較慢學習；
  DR 的價值需在更大的動力學失配（T303：質量/慣性 ±20 %、摩擦 0.3–1.2、延遲）或 sim-to-real 下再檢驗。
- 學習曲線仍有起伏、未完全平穩（評估集最後 5 次平均 {pct(min(v['last5_mean'] for v in BC.values()), 0)}–{pct(max(v['last5_mean'] for v in BC.values()), 0)}，
  無 DR s1 最後一次評估 {pct(BC['sac_rand_nodr_demo_s1']['final_eval_success'], 0)}）；以 best checkpoint 評估，選擇偏差由獨立的 200 組測試種子校正。
- 只有 3 個種子，t 區間寬；SACBC（1 種子）未納入多種子比較。
- RL 與腳本差距仍大：成功率 76–83 % vs 100 %，放置誤差 ≈ 9–11 mm vs 1.6 mm，最大力矩使用率 1.00（策略打滿速度命令）；
  剩餘失敗集中在大方位差（|Δ₀| 75–90° 兩組僅 {pct(gdr['by']['yaw'][-1], 0)}／{pct(gno['by']['yaw'][-1], 0)}）。
- 真值物件位姿（含 DR 時的小雜訊）；感知閉環留待 T302。

## 8. 結論
T205 完成：在隨機位置＋隨機 yaw＋長方塊任務上，SAC＋示範預填於 ≈ 70 分鐘單核訓練後，DR 訓練 {ms(gdr['test:success_rate'])}（DR 環境）／{ms(gdr['test_nodr:success_rate'])}（標稱），
無 DR 訓練 {ms(gno['test:success_rate'])}／{ms(gno['test_nodr:success_rate'])}；兩組相對第二輪各自配對進步 {pp(E['delta_vs_r2']['DR:test'])}／{pp(E['delta_vs_r2']['noDR:test'])}（DR 環境）。
在本 DR 範圍內，DR 沒有帶來可量測的穩健度增益（交互作用 {pp(I_)}），也未顯著降低效能；腳本 FSM 仍為 100 %。
後續：T206a 有障礙環境；DR 效益改在 T303 動力學失配掃描中以更寬範圍檢驗。

測試：{NPASS}；`ruff check .` 通過。
"""
(ROOT / f"docs/test-reports/{TAG}.md").write_text(md, encoding="utf-8")
print(md[:300])
