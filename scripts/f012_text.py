"""F012 報告全文（由 f012_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import f012_report as F
import f012_write_md as W
import numpy as np

from sixaxis.drivetrain import ROTOR_UR5


def ok(b: bool) -> str:
    return "成立" if b else "不成立"


def fp(p: float) -> str:
    return f"{p:.3g}"


def body(M: dict) -> str:
    S, J = M["sort"]["summary"], M["judge"]
    al, t1, nb = S["all"], S["t111"], S["new_base"]
    me = M["sort"]["mechanism"]
    rep = M["sort"]["t111_repro"]
    left = [x for r in M["sort"]["rows"] for x in (r["on"] or r["off"])["releases"] if x["moved_mm"] > F.MOVED_MM]
    fails = [x for x in M["sort"]["moved"] if not x["success"] and x["n_stale"]]
    f0 = fails[0] if fails else None
    st = {(r["motion"], round(r["v"], 3), r["stop"], r["rotor"], r["clip"]): r for r in M["stop"]}
    sw = {(s, c): st["swing", 1.571, s, 1.0, c] for s in ("ahead", "here") for c in (None, 1.0, 0.5)}
    sm = max(abs(r["model"]["travel"] / r["travel"] - 1) for r in M["stop"] if r["motion"] == "swing" and r["rotor"])
    cr = {(r["kind"], r["clip"], r["seed"]): r for r in M["cells"]["rows"]}
    over = [(k, sum(cr[k, None, s]["speed"]["tau_over_ms"] for s in ss), max(cr[k, None, s]["speed"]["tau_max"] for s in ss))
            for k, ss in (("t305b", range(1, 7)), ("drop", range(1, 12)))]
    real = [x for x in M["cells"]["stops"] if x["n"] >= 100]
    hs = {c: [x for x in real if not x["ahead"] and x["clip"] == c] for c in (None, 1.0)}
    rl = M["rl"]
    rl_st = sum(r["stale"]["k"] for k, r in rl.items() if "sac_" in k)
    rl_n = sum(r["releases"] for k, r in rl.items() if "sac_" in k)
    an = M.get("anim", {}).get("event", {})
    t4, t4p, tn, t3 = M["trace"]  # post_plan 4、同場景＋搬運中清除、new 5004、post_plan 3
    tag = F.TAG
    v90 = 1e3 * sw["ahead", None]["R0"]
    return f"""# F012 修正：工作站的兩個既有缺口（`SortCell` 的鬆爪接觸修正、控制器力矩夾限）

日期：2026-12-29（台北 14:37 排程，開發執行）｜相依：[F003](2026-12-09_F003.md)、[F011a](2026-12-29_F011a.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **鬆爪修正有效，已預設開啟；力矩夾限{'可以和轉子慣量一起使用' if J['recommend_clip'] else '未通過判準，不建議使用'}，仍預設關閉。**
>
> * 沒有修正時，{al['releases']:,} 次鬆爪中有 {al['stale']['k']} 次指墊上留著反向的舊接觸點，其中 {al['moved_stale']['k']} 次物件被帶走超過 5 mm。修正後，有反向舊點的 {al['moved_on_stale']['n']} 次鬆爪都沒有再帶走物件。
> * 這個問題在原模型上就存在。T111 的 54 個場景有 {t1['moved_stale']['k']}/{t1['releases']} 次鬆爪因此帶走物件，但物件仍在正確的箱內，所以當時沒有發現；40 個新場景有 {40 - nb['success_off']['k']} 個因此失敗，修正後成功。
> * 事先判準 A2 要求「開啟後被帶走 0 次」，實際剩 {len(left)} 次，所以**嚴格來說沒有達到**。這一次沒有反向舊點，是圓柱在搬運途中已在手中傾斜，屬於另一個問題。
> * 夾限在額定力矩後，班次與夾持滑脫回合的成敗、介入次數{'都沒有改變' if J['C4']['ok'] and J['C3']['ok'] else '有改變（見 §5.4）'}；預觸停止的行程最多增加 {max(J['C1']['extra_mm'].values()):.2f} mm，失手急停在搬運中的行程變為 {sw['here', 1.0]['travel'] / sw['here', None]['travel']:.1f} 倍。

## 1. 目的

[F011a](2026-12-29_F011a.md) 留下兩個工作站的缺口：

1. **鬆爪接觸**：[F003](2026-12-09_F003.md) 發現 PyBullet 的接觸點法向不隨物件轉動更新，持物轉動超過 90° 後，舊接觸點會在鬆爪時把指墊拉回物件。
   之後的工作站都套用了修正，只有 [T111](2026-11-20_T111.md) 的 `SortCell` 漏掉。F011a 有一個回合因此把圓柱帶出料箱。
2. **力矩夾限**：工作站控制器的馬達力矩沒有上限。加上轉子慣量後，急停時的需求達到額定的 2.03 倍，實機做不到。

本項補上兩者，並量化前後差異。

## 2. 模型與實作

### 2.1 鬆爪接觸修正

* `SortConfig.release_fix`（預設開啟）：鬆爪前檢查兩指墊內面的接觸點，有反向（法向與指墊外法向夾角 > 91.1°）的舊點才清除接觸流形。機制與判據同 F003 §2。
* 既有的 T111、F011a 腳本固定為 `release_fix=False`，可重現原報告。
* 新的只讀量測 `contactfix.ReleaseProbe`：每次鬆爪記錄持物淨轉角 Δψ、反向舊點數，以及鬆爪到退離後物件的位移。

### 2.2 力矩夾限

* `tau_clip`（預設 None）：馬達力矩指令限制在 ±tau_clip × 額定（基座三軸 150、腕部 28 N·m）。`GraspScene` 與分類、上下料、行為樹、班次四個設定類別都有這個選項。
* 夾限的對象是馬達力矩，在換算成受控體力矩（F011a §2.2）之前。`CellSpeedMeter` 記錄的仍是夾限前的需求。
* 停止方式有兩種，控制器都是臨界阻尼（ω_n = 60 rad/s）：

| 停止方式 | 設定點 | 不夾限的行程 | 峰值力矩需求 | 使用時機 |
|---|---|---|---|---|
| 預觸 | 前方 q̇/ω_n | v/ω_n | J ω_n q̇ | [F002](2026-12-08_F002.md) 下降中預測指墊會撞上表面 |
| 失手 | 目前姿態 | v/(e ω_n) | 2 J ω_n q̇ | [T208d](2026-12-06_T208d.md) 持握中失手、升級停止 |

* 只有單一關節運動時，夾限後的停止可用一維模型計算（`drivetrain.stop_1dof`）：J ẍ = clip(J(−2ω_n ẋ − ω_n²(x − x_d)), ±τ_lim)，J = M₁₁ + D₁。
  關節 1 在取物姿態為 {sw['here', None]['J1']:.2f} kg·m²，其中轉子占 {ROTOR_UR5[0]:.2f}。

## 3. 方法

### 3.1 條件

| 部分 | 內容 | 回合 |
|---|---|---|
| (a) T111 場景 | T111 報告的 54 個完整系統場景（DP／貪婪／掃描各 12、立柱 8、密集 10），原模型 | 54 |
| (a) 新場景 | 種子 5000–5039 × 原模型／轉子慣量／轉子＋手指限速 | 120 |
| (b) 受控停止 | 下降、上升、搬運 × 兩種停止 × 有無轉子 × 夾限 無／100 %／75 %／50 % | {len(M['stop'])} |
| (b) 故障班次 | T305b（600 s、每小時 20 次故障）× 夾限 無／額定 × 種子 1–6，轉子＋手指限速 | 12 |
| (b) 夾持滑脫 | T208d `drop`× 夾限 無／額定 × 種子 1–11，轉子＋手指限速 | 22 |
| (c) RL 環境 | place、randplace 的腳本與 RL 模型在 T207 的 200 情境，只讀普查 | {200 * len(rl):,} |

(a) 的每個場景先不修正地執行；有反向舊點的 {sum(1 for r in M['sort']['rows'] if any(x['n_stale'] for x in r['off']['releases']))} 個場景再以修正重跑。
其餘場景修正不會動作，抽 {J['A3']['n']} 個確認逐位元相同。

### 3.2 判準

寫在 `scripts/f012_report.py` 檔頭，於 (a)、班次與滑脫的正式評估前提交（`ca99af0`）。受控停止（C1、C2）在開發時已看過部分數值，不算事先訂定。

* **A1**：沒有場景由成功變失敗。**A2**：開啟後被帶走（三維位移 > 5 mm）的鬆爪為 0。**A3**：抽查場景逐位元相同。
* **C1**：預觸停止（下降 ≤ 0.75 m/s）的行程增加 ≤ 1 mm。**C2**：失手急停偏離原路徑 ≤ 5 mm，0.2 s 後關節速度 ≤ 0.01 rad/s。
* **C3**：班次每個種子的產出差 ≤ 1 件、合計差 ≤ 5 %、介入次數相同、沒有新的警報種類，預觸停止都停在接觸之前。
* **C4**：滑脫回合每個種子的結果與正確件數相同。C1–C4 都成立才建議使用夾限。

煙霧測試只用 F011a 已知的失敗回合（種子 5）。當時發現圓柱是黏在單一指墊上被提起，水平位移只有 0.2 mm，所以在提交前把「被帶走」改為三維位移。

### 3.3 可重現指令

```bash
PYTHONPATH=. python3 scripts/f012_report.py --sort      # (a)，4 行程約 35 分鐘
PYTHONPATH=. python3 scripts/f012_report.py --stop      # 受控停止，約 1 分鐘
PYTHONPATH=. python3 scripts/f012_report.py --cells     # 班次與滑脫，4 行程約 30 分鐘
PYTHONPATH=. python3 scripts/f012_report.py --rl        # RL 環境普查，約 3 分鐘
PYTHONPATH=. python3 scripts/f012_report.py --trace     # 看到結果後加做的手內傾斜追蹤，約 1 分鐘
PYTHONPATH=.:scripts python3 scripts/f012_report.py --analyse
PYTHONPATH=.:scripts python3 scripts/f012_media.py      # 圖與動畫
PYTHONPATH=.:scripts python3 scripts/f012_write_md.py   # 本報告
python3 -m pytest tests/test_f012.py
```

環境：Python 3.13、numpy {M['numpy']}、torch 2.15.0+cpu、PyBullet 3.2.7。

## 4. 執行序列

1. 加入兩個選項與量測工具，單元測試通過，舊報告的腳本固定為舊行為。
2. 提交設計與判準，執行 (a)、(b)、(c)；看到結果後加做手內傾斜的追蹤（§5.3），判準沒有修改。
3. 每件物件的指令序列與 T111 相同：接近 → 下降 → 夾 → 抬升 → 搬運 → 下降 → 鬆爪 → 退離；量測窗為鬆爪指令到退離到搬運高度。

## 5. 量化結果

### 5.1 鬆爪修正的前後對照

{W.sort_table(M)}

* **A1 {ok(J['A1']['ok'])}**：由成功變失敗 {J['A1']['worse']} 個，由失敗變成功 {J['A1']['better']} 個。
* **A2 {ok(J['A2']['ok'])}**：位移超過 5 mm 的鬆爪由 {al['moved_off']['k']} 次降為 {al['moved_on']['k']} 次，沒有降到 0。
  其中有反向舊點的由 {al['moved_stale']['k']}/{al['moved_stale']['n']} 降為 {al['moved_on_stale']['k']}/{al['moved_on_stale']['n']}；沒有反向舊點的由 {al['moved_nostale']} 次變為 {len(left)} 次，這部分的減少是軌跡改變造成的，不是修正的效果（§5.3）。
* **A3 {ok(J['A3']['ok'])}**：{J['A3']['same']}/{J['A3']['n']} 個場景逐位元相同。
* 場景成敗本身的差異很小（失敗 {174 - al['success_off']['k']} → {174 - al['success_on']['k']}，McNemar p = {fp(al['p'])}），單看成功率不能宣稱有改善；修正的依據是機制與被帶走的次數。
* 修正動作之後，接觸狀態不同，後面的軌跡也會不同：場景週期最多差 {M['sort']['dcycle_fix']['max']:.1f} s，平均差 {abs(M['sort']['dcycle_fix']['mean']):.2f} s。兩欄的鬆爪總數與反向舊點數因此略有差異。
* 重現檢查：不修正時，T111 的 54 個場景有 {rep['same_success']}/{rep['n']} 個成敗、{rep['same_correct']}/{rep['n']} 個正確件數與原報告相同，週期最大差 {rep['dcycle_max']:.2f} s。

不修正時失敗、且由反向舊點造成的場景：

{W.fail_table(M)}

![鬆爪](../media/{tag}_release.png)

### 5.2 機制

{al['releases']:,} 次鬆爪依持物淨轉角分組：

| | 有反向舊點 | 沒有 |
|---|---:|---:|
| 淨轉角 > 90° | {me['rot_and_stale']} | {me['rot_no_stale']} |
| 淨轉角 ≤ 90° | {me['norot_stale']} | {me['norot_no_stale']} |

* 反向舊點幾乎都在淨轉角 > 90° 的鬆爪，與 F003 的機制一致。唯一的例外是 `post_plan` 種子 3：避障路徑沒有限制工具朝下，途中工具傾斜到 {t3['tool_max']:.0f}° 再回正。
  淨轉角雖小，途中的姿態變化已超過 90°；物件在手中沒有移動（相對夾爪 ≤ {t3['inhand_max']:.1f}°）。
* 轉角大不代表一定有反向舊點：部分舊點會在搬運中被新的接觸點取代。
* `SortCell` 特別容易遇到，因為料箱固定以 ψ = 90° 放置，而取物角由物件方位決定；{al['rot90']['k']}/{al['rot90']['n']} 次鬆爪的淨轉角超過 90°。
* 依物件與指墊分組：

{W.class_table(M)}

T111 報告記錄過「懸空 5 mm 鬆爪時，圓柱偶爾黏在指墊上被帶走」，當時以放到箱底再鬆爪解決。這很可能是同一個機制，本項沒有回頭驗證。

### 5.3 修正後仍移動的一次鬆爪

剩下的是 `post_plan` 種子 4 的綠圓柱（位移 {left[0]['moved_mm']:.1f} mm，鬆爪時接觸法向的最大夾角只有 {left[0]['max_angle']:.0f}°，沒有反向舊點）。
看到結果後加做追蹤（`--trace`），量物件相對於夾爪的傾斜：

| 場景 | 搬運中清除過期接觸點 | 手內傾斜 > 5° 的時刻（夾住後） | 當時接觸法向最大夾角 | 手內傾斜最大／鬆爪時 |
|---|---|---:|---:|---:|
| `post_plan` 種子 4 | 否 | {t4['onset']['t_after_grip']:.2f} s | {t4['onset']['angle']:.0f}° | {t4['inhand_max']:.0f}°／{t4['inhand_end']:.0f}° |
| `post_plan` 種子 4 | 超過 10° 就清除（{t4p['purges']} 次） | {t4p['onset']['t_after_grip']:.2f} s | {t4p['onset']['angle']:.0f}° | {t4p['inhand_max']:.0f}°／{t4p['inhand_end']:.0f}° |
| 新場景種子 5004（轉子＋手指限速） | 否 | {tn['onset']['t_after_grip']:.2f} s | {tn['onset']['angle']:.0f}° | {tn['inhand_max']:.0f}°／{tn['inhand_end']:.0f}° |

* 圓柱在搬運中繞兩指墊的連線擺動，鬆爪時還沒回正，張開後才落下或靠到箱壁。
* 搬運中持續清除過期接觸點，只延後了傾斜，沒有防止；種子 5004 開始傾斜時，接觸法向的夾角只有 {tn['onset']['angle']:.0f}°。
  所以過期法向不是主因。真正的原因沒有查明。
* T111 原報告已記錄 216 件料箱物件中有 3 件傾斜超過 5°。這些物件都在正確的料箱內。

### 5.4 力矩夾限

**受控停止**（行程為 TCP 沿運動方向的最大位移，單位 mm；除第三欄外都有轉子慣量）：

{W.stop_table(M)}

* **C1 {ok(J['C1']['ok'])}**：預觸停止在額定夾限下，行程最多增加 {max(J['C1']['extra_mm'].values()):.2f} mm。飽和最長 {st['down', 0.75, 'ahead', 1.0, 1.0]['over_ms']:.0f} ms，之後的力矩裕度足以補回。
* **C2 {ok(J['C2']['ok'])}**：失手急停偏離原路徑最多 {J['C2']['dev_max']:.1f} mm，0.2 s 後關節速度最多 {J['C2']['qd_max']:.4f} rad/s。
* **取捨**：失手急停的設定點是目前姿態，需求是預觸的兩倍，搬運中達到額定的 {sw['here', None]['need']:.1f} 倍。
  夾限後 TCP 會先越過停止點 {v90 * sw['here', 1.0]['travel']:.0f} mm 再退回（不夾限為 {v90 * sw['here', None]['travel']:.0f} mm），與預觸方式的 {v90 * sw['ahead', 1.0]['travel']:.0f} mm 接近，但多了一段退回。
* 一維模型與模擬的停止行程最大相差 {100 * sm:.2f} %（關節 1，三種夾限、兩種停止、兩個速度）。

![停止](../media/{tag}_stop.png)

**故障班次**（T305b，轉子慣量＋手指限速）：

{W.shift_table(M)}

* **C3 {ok(J['C3']['ok'])}**：產出合計 {J['C3']['output'][0]} → {J['C3']['output'][1]} 件，{'逐種子都相同' if not any(J['C3']['d_output']) else '逐種子差 ' + '、'.join(f'{x:+d}'.replace('-', '−') for x in J['C3']['d_output'])}；介入次數{'逐種子都相同' if not any(J['C3']['d_interv']) else '有差異'}；{'沒有新的警報種類' if not J['C3']['new_alarm_seeds'] else f"種子 {J['C3']['new_alarm_seeds']} 出現新的警報種類"}。
* 夾限後 {J['C3']['n_gap']} 次預觸停止都停在接觸之前，指墊與物件的最小真值間隙 {J['C3']['gap_min']:.1f} mm。
* 不夾限的種子 1–3 與 F011a {'完全相同' if all(x['same'] for x in M['cells']['repro_f011a']) else '不完全相同'}（產出、警報種類與時刻）。

**夾持滑脫**（T208d `drop`，觸發序號 1–11 各一次）：

{W.drop_table(M)}

* **C4 {ok(J['C4']['ok'])}**：成功 {J['C4']['success'][0]}/{J['C4']['n']} → {J['C4']['success'][1]}/{J['C4']['n']}。
* 需求超過額定的時間：班次合計 {over[0][1]:.0f} ms（最大 {over[0][2]:.2f} 倍）、滑脫回合合計 {over[1][1]:.0f} ms（最大 {over[1][2]:.2f} 倍）。都發生在急停的瞬間。
* 失手類的停止行程中位數由 {np.median([x['travel_mm'] for x in hs[None]]):.1f} 增為 {np.median([x['travel_mm'] for x in hs[1.0]]):.1f} mm，偏離原方向最多 {max(x['dev_mm'] for x in hs[1.0]):.1f} mm。

![工作站](../media/{tag}_cells.png)

### 5.5 其他會鬆爪的模組（描述，沒有判準）

RL 環境沒有 F003 的修正。用同一個普查工具量 T207 的 200 情境：

{W.rl_table(M)}

RL 模型合計 {rl_st}/{rl_n:,} 次鬆爪有反向舊點（{100 * rl_st / rl_n:.1f} %），接觸法向的最大夾角為 {min(r['angle_max'] for k, r in rl.items() if 'sac_' in k):.0f}–{max(r['angle_max'] for k, r in rl.items() if 'sac_' in k):.0f}°；兩個腳本基準都沒有。
這些回合的成敗是否受影響沒有分析。T101–T104 與 T112 的夾爪方位固定，持物不轉動，不會產生這種舊點。

## 6. 畫面

![動畫](../media/{tag}.gif)

{'新場景' if an.get('group') == 'new' else an.get('group', '')}種子 {an.get('seed', '')}（{ {'base': '原模型', 'rotor': '轉子慣量', 'full': '轉子＋手指限速'}.get(an.get('model'), '') }）的同一次鬆爪：左邊沒有修正，右邊有修正。鬆爪前後以慢動作播放。
選法：不修正時失敗的場景中，優先取原模型、種子最小者。（[MP4](../media/{tag}.mp4)、[關鍵畫面](../media/{tag}_key.png)）

![關節曲線](../media/{tag}_joint_curves.png)

## 7. 問題與限制

* A2 嚴格來說不成立。圓柱在手中擺動的原因沒有查明；發生率低，沒有造成場景失敗。
* 立柱場景的避障路徑沒有限制工具朝下，途中可傾斜到 {t3['tool_max']:.0f}°。這是 T110／T111 的既有設計，實際搬運開口容器時不能這樣做。
* 場景失敗很少見，本項量到的是「被帶走的次數」減少，不是成功率的顯著提升。
* 鬆爪修正是模擬接觸模型的修正，不是機器人的能力；實機的接觸法向永遠跟著表面。
* 夾限用的額定力矩是模型參數，沒有考慮力矩隨速度下降，也沒有減速機的瞬間容許力矩。
* 受控停止是空手的；持物急停時物件是否滑動沒有量。失手時物件已經滑脫，但升級停止可能仍持物。
* 夾限只在急停時起作用。若改用更快的速度或更大的 ω_n，飽和時間會變長，須重新檢查。
* 6 個班次與 11 個滑脫回合只能說沒有觀察到差異，不能證明等價。

## 8. 結論

1. `SortCell` 的鬆爪接觸修正有效：有反向舊點的 {al['moved_on_stale']['n']} 次鬆爪都不再帶走物件，沒有場景變差，已預設開啟。
2. T111 的結論（54/54 場景成功）不受影響，但當時有 {t1['moved_stale']['k']} 次鬆爪因過期接觸點把物件帶走超過 5 mm；成功判定只看是否在箱內，所以沒有發現。{f"原模型的新場景中有一個（種子 {f0['seed']}）因此失敗。" if f0 and f0['model'] == 'base' else ''}
3. 力矩夾限{'通過全部判準：使用 `rotor=1.0` 時建議一併設定 `tau_clip=1.0`' if J['recommend_clip'] else '未通過全部判準，不建議使用'}。預設仍為關閉，既有報告不變。

## 9. 建議與下一步

* F011b 從頭訓練時，建議 RL 環境一併加入鬆爪接觸修正。目前只影響約 {100 * rl_st / rl_n:.0f} % 的鬆爪，但從頭訓練時加入沒有額外成本。
* 失手急停可改用預觸的停止方式（設定點在前方 q̇/ω_n），力矩需求減半、不必退回，代價是行程由 v/(e ω_n) 變為 v/ω_n。目前不改，以維持既有報告的行為。
* 下一項依 ROADMAP 順序；F011b 與 T602 剩餘段仍待 Dof 決定。

測試：{M.get('pytest', '')}
"""
