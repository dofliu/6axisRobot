"""T601a 報告：由 docs/test-reports/data/<日期>_T601a.json（＋_media.json）產生 Markdown。

用法：python3 scripts/t601a_write_md.py 2026-12-20 "N passed（…）"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATE = sys.argv[1]
PASSED = sys.argv[2] if len(sys.argv) > 2 else "（未填）"
TAG = f"{DATE}_T601a"
M = json.loads((ROOT / "docs" / "test-reports" / "data" / f"{TAG}.json").read_text(encoding="utf-8"))
MD = json.loads((ROOT / "docs" / "test-reports" / "data" / f"{TAG}_media.json").read_text(encoding="utf-8"))


def e(x, d=1):
    return f"{x:.{d}e}"


def f(x, d=2):
    return f"{x:.{d}f}"


fk, jac, mm, idd, fd, ik = M["fk"], M["jacobian"], M["mass_matrix"], M["inverse_dynamics"], M["forward_dynamics"], M["ik"]
sw, en, pr, ch = M["swing"], M["swing"]["energy"], M["swing"]["pairs"], M["swing"]["chaos"]["1e-09"]
acc, ctc, perf, par = M["accuracy_speed"], M["ctc"], M["perf_us"], M["params"]
v = M["versions"]

L = []
A = L.append
A("# 2026-12-20 T601a：跨引擎模型一致性（robot.py RNE／PyBullet／MuJoCo）")
A("")
A("## 1. 目的")
A("檢查本專案的剛體模型是否依賴 PyBullet：以同一組 DH／慣性參數建立 MuJoCo 模型（第三個獨立實作，Todorov et al. 2012 的廣義座標遞迴動力學），"
  "把 [T002](2026-11-01_T002.md) 的指標（FK、IK 往返、Jacobian、逆動力學、自由擺動能量與軌跡、效能）在 robot.py、PyBullet、MuJoCo 三方比對，"
  "並找出每一項差異的原因。T601b 的接觸情境比較以本項的模型為基礎：本項確認剛體部分一致後，T601b 量到的差異才能歸因於接觸模型與積分器。")
A("")
A("## 2. 模型與參數")
A("* 手臂參數同 T002（`sixaxis/robot.py::RobotParams`：UR5 類標準 DH、連桿質量 (3.7, 8.393, 2.275, 1.219, 1.219, 0.1879) kg、等效均質圓柱慣量）。")
A("* **MJCF 由 DH 直接產生**（`sixaxis/mjsim.py::build_mjcf`，不經 URDF）：第 i 個 body 的 `pos/quat` ＝ `robot.pF[i]/RF[i]`（F_i = Tz(d)Tx(a)Rx(α)），"
  "`<inertial>` ＝ 質心 `robot.com[i]`、主軸 `R_in[i]`、主慣量 `I_diag[i]`；`inertiafromgeom=\"false\"`（視覺/碰撞幾何不影響質量）；"
  "鉸鏈軸 z、無阻尼／摩擦／電樞慣量；法蘭為 link6 內的 site、不帶質量（與 robot.py 的 RNE 相同）；重力 (0, 0, −9.81)。"
  "數值比對時關閉接觸、放寬限位（同 T002 對 PyBullet 的處理）。提交的 `robots/ur5_like.xml` 由 `python3 -m sixaxis.mjsim` 產生（含 UR 型外觀網格，可直接以 MuJoCo viewer 開啟）。")
A("* 比較的六個實作：")
A("")
A("| 代號 | 實作 | 法蘭質量 |")
A("|---|---|---|")
A("| robot | `SixAxisRobot`（自寫 FK／封閉解 IK／RNE，T001） | 0 |")
A("| MJ | MuJoCo，MJCF 由 `build_mjcf` 產生 | 0 |")
A(f"| MJf | 同上，但法蘭為帶 {e(M['flange_mass_kg'], 0)} kg 點質量的 body | {e(M['flange_mass_kg'], 0)} kg |")
A("| MJu | MuJoCo 的 URDF 匯入器載入 `robots/ur5_like.urdf`（`fusestatic=false` 保留法蘭 body、丟棄視覺網格） | "
  f"{e(par['MJu']['flange_body_mass_kg'], 0)} kg |")
A("| PB | PyBullet 載入同一個 URDF（本專案其餘部分使用的物理引擎） | "
  f"{e(par['PB']['flange_link_mass_kg'], 0)} kg |")
A("| PB0 | 同上，第一次查詢前以 `changeDynamics` 把法蘭質量設 0 | 0 |")
A("")
A(f"* 版本：Python {v['python']}、numpy {v['numpy']}、MuJoCo {v['mujoco']}、pybullet {v['pybullet']}。積分器：MuJoCo `Euler` 為半隱式歐拉"
  "（q̇ ← q̇ + h q̈、q ← q + h q̇，與 PyBullet 同族）、`RK4`（與 `SixAxisRobot.simulate` 同）、`implicitfast`。")
A("* 統計抽樣同 T002：q ~ U(±π)、q̇ ~ U(±2) rad/s、q̈ ~ U(±5) rad/s²；正動力學另取 τ ~ U(±0.5 τ_max)。亂數種子 20261220。")
A("")
A("## 3. 可重現指令")
A("```bash")
A("python3 -m pip install -r requirements.txt      # 新增 mujoco==4.2.0")
A("python3 -m sixaxis.mjsim                          # 重新產生 robots/ur5_like.xml")
A("python3 -m pytest tests/test_mjsim.py -q          # 10 項（約 2 s）")
A(f"PYTHONPATH=. python3 scripts/t601a_report.py {DATE}            # 量測 → JSON＋5 張圖（約 {M['wall_total_s']:.0f} s）")
A("apt-get install -y libosmesa6                     # MuJoCo 離屏渲染（無 GPU）")
A(f"PYTHONPATH=.:scripts python3 scripts/t601a_media.py {DATE}     # 並排動畫（約 {MD['wall_s']:.0f} s）")
A(f"python3 scripts/t601a_write_md.py {DATE} \"{PASSED}\"")
A("```")
A("")
A("## 4. 指令序列（量測流程）")
A("1. 參數：比較編譯後模型的質量、質心、慣性張量（連桿座標）與關節座標系。")
A(f"2. 靜態比對：FK（{fk['n']} 姿態，法蘭＋6 個連桿座標系＋質心）、IK 往返（robot.py 封閉解的每組解以 MuJoCo FK 驗證）、"
  f"Jacobian（{jac['n']} 姿態，另與 MuJoCo FK 的中央差分比較）、質量矩陣與逆動力學（{mm['n']} 組）、正動力學（{fd['n']} 組；PyBullet 以一步 Δq̇/dt 取得 q̈）。")
A("3. 自由擺動（T002 初始條件 q0 = (0.3, −0.4, 0.8, −0.5, 0.6, 0.2)、q̇0 = (0.5, −0.3, 0.4, 1.0, −0.8, 0.6)，零力矩 2 s）：各實作／積分器／步長的能量漂移與軌跡分離；"
  "初始 q 加 δ0 = 1e-12、1e-9、1e-6 rad 量測混沌放大倍率。")
A(f"4. 精度–速度（Erez et al. 2015 式）：t = {acc['T_s']} s 時對參考解（{acc['ref']}）的誤差與能量漂移 vs 步長、每模擬秒的牆鐘時間。")
A(f"5. 控制轉移：同一個計算力矩控制器（robot.py 模型、ω_n = {ctc['wn_rad_s']:.0f} rad/s、臨界阻尼、1 kHz）追蹤 T002 水平圓 {ctc['T_s']:.0f} s，受控體分別為 PyBullet、MuJoCo Euler、MuJoCo RK4。")
A("6. 效能：單次呼叫耗時。")
A("")
A("## 5. 量化結果")
A("### 5.1 編譯後模型參數 vs robot.py（最大絕對差）")
A("| 實作 | 質量 kg | 質心 m | 慣性張量 kg·m² | 關節位置 m | 關節旋轉 |")
A("|---|---|---|---|---|---|")
for k in ("MJ", "MJu"):
    p = par[k]
    A(f"| {k} | {e(p['mass_kg'])} | {e(p['com_m'])} | {e(p['inertia_kgm2'])} | {e(p['joint_pos_m'])} | {e(p['joint_rot'])} |")
A(f"| PB | {e(par['PB']['mass_kg'])} | {e(par['PB']['com_m'])} | {e(par['PB']['inertia_kgm2'])} | — | — |")
A("")
A("### 5.2 T002 指標的三引擎對照（最大值；括號內為 RMS）")
A("| 項目 | T002 判準 | MJ vs robot | MJu vs PB | PB vs robot | PB0 vs robot |")
A("|---|---|---|---|---|---|")
A(f"| FK 法蘭位置 m（{fk['n']} 姿態） | < 1e-6 | {e(fk['MJ_flange_pos']['max'])}（{e(fk['MJ_flange_pos']['rms'])}） | "
  f"MJu vs robot {e(fk['MJu_flange_pos']['max'])} | {e(fk['PB_flange_pos']['max'])}（{e(fk['PB_flange_pos']['rms'])}） | 同 PB |")
A(f"| FK 法蘭姿態 rad | — | {e(fk['MJ_flange_rot']['max'])} | — | {e(fk['PB_flange_rot']['max'])} | 同 PB |")
A(f"| 6 個連桿座標系原點 m | — | {e(fk['MJ_links_pos']['max'])} | MJu vs robot {e(fk['MJu_links_pos']['max'])} | {e(fk['PB_links_pos']['max'])} | 同 PB |")
A(f"| 6 個連桿質心 m | — | {e(fk['MJ_com']['max'])} | — | {e(fk['PB_com']['max'])} | 同 PB |")
A(f"| IK 往返殘差（{ik['n_targets']} 目標、{ik['n_solutions']} 組解，以 MuJoCo FK 驗證） | < 1e-9 | {e(ik['residual_MJ_fk']['max'])} | — | — | — |")
A(f"| Jacobian（{jac['n']} 姿態） | < 1e-6（vs 數值微分） | {e(jac['MJ_vs_robot']['max'])}；vs MuJoCo 數值微分 {e(jac['MJ_vs_numeric']['max'])} | — | "
  f"{e(jac['PB_vs_robot']['max'])} | 同 PB |")
s = jac["sigma_min"]
A(f"| 奇異點 σ_min（一般／腕 q5=0／肘 q3=0） | σ_min → 0 | MJ {f(s['generic']['MJ'], 4)}／{e(s['wrist(q5=0)']['MJ'])}／{e(s['elbow(q3=0)']['MJ'])}；"
  f"robot {f(s['generic']['robot'], 4)}／{e(s['wrist(q5=0)']['robot'])}／{e(s['elbow(q3=0)']['robot'])} | — | — | — |")
A(f"| 質量矩陣 kg·m²（{mm['n']}） | — | {e(mm['MJ_vs_robot']['max'])} | {e(mm['MJu_vs_PB']['max'])} | {e(mm['PB_vs_robot']['max'])} | {e(mm['PB0_vs_robot']['max'])} |")
A(f"| 逆動力學 N·m（{idd['n']}） | < 1e-3 | {e(idd['MJ_vs_robot']['max'])}（{e(idd['MJ_vs_robot']['rms'])}） | {e(idd['MJu_vs_PB']['max'])} | "
  f"{e(idd['PB_vs_robot']['max'])}（{e(idd['PB_vs_robot']['rms'])}） | {e(idd['PB0_vs_robot']['max'])} |")
A(f"| 重力項 g(q)／偏置項 c(q, q̇) N·m | — | {e(idd['MJ_gravity_vs_robot']['max'])}／{e(idd['MJ_bias_vs_robot']['max'])} | — | — | — |")
A(f"| 正動力學相對誤差 ‖Δq̈‖/‖q̈‖（{fd['n']}） | — | {e(fd['MJ_vs_robot']['max'])} | PB vs MJf {e(fd['PB_vs_MJf']['max'])} | — | {e(fd['PB0_vs_robot']['max'])} |")
A("")
A("### 5.3 法蘭佔位質量的分解（逆動力學）")
A("| 量 | 最大值 N·m | RMS N·m |")
A("|---|---|---|")
for k, lab in (("PB_vs_robot", "PB − robot（T002 的 1.3e-5 差異）"), ("flange_effect_MJf_minus_MJ", "MJf − MJ（只有法蘭 1e-6 kg 的效應）"),
               ("PB_minus_robot_minus_flange_effect", "(PB − robot) − (MJf − MJ)"), ("MJf_vs_PB", "MJf vs PB（同模型、兩引擎）"),
               ("PB0_vs_robot", "PB0 vs robot（去掉佔位質量）")):
    A(f"| {lab} | {e(idd[k]['max'])} | {e(idd[k]['rms'])} |")
trap = idd["pb_cache_trap"]
A(f"| 陷阱：先查詢一次再把法蘭設 0（改前／改後） | {e(trap['zero_after_first_query_before_Nm'])}／{e(trap['zero_after_first_query_after_Nm'])} | — |")
A("")
A("### 5.4 自由擺動：能量（2 s，零力矩、無摩擦）")
A("| 實作 | 步長 | E0 J | 漂移 J | 相對漂移 | 牆鐘 s |")
A("|---|---|---|---|---|---|")
names = {"robot_rk4_1ms": "robot RK4", "MJ_rk4_1ms": "MJ RK4", "MJ_rk4_0.1ms": "MJ RK4", "MJ_rk4_ref_0.01ms": "MJ RK4（參考解）",
         "MJ_euler_1ms": "MJ Euler", "MJ_euler_0.1ms": "MJ Euler", "MJ_implicitfast_1ms": "MJ implicitfast", "MJf_euler_1ms": "MJf Euler",
         "MJf_euler_0.1ms": "MJf Euler", "MJu_euler_0.1ms": "MJu Euler", "PB_1ms": "PB", "PB_0.1ms": "PB", "PB0_1ms": "PB0", "PB0_0.1ms": "PB0"}
for k, lab in names.items():
    x = en[k]
    A(f"| {lab} | {x['dt_s'] * 1e3:g} ms | {f(x['E0_J'], 3)} | {e(x['drift_J'], 2)} | {e(x['rel_drift'], 2)} | {f(x['wall_s'], 3)} |")
A("")
A("### 5.5 自由擺動：軌跡分離 max_i |q_A,i − q_B,i|（rad）")
A("| 比較 | 說明 | 0.1 s | 0.2 s | 0.5 s | 1 s | 1.5 s | 2 s |")
A("|---|---|---|---|---|---|---|---|")
for k, x in pr.items():
    A(f"| {k} | {x['desc']} | " + " | ".join(e(x[f'dq_at_{T:g}s']) for T in (0.1, 0.2, 0.5, 1.0, 1.5, 2.0)) + " |")
A("")
A("混沌放大倍率 G(t) = |Δq(t)|/δ0（MJ RK4 0.1 ms，初始 q 每軸加 δ0）：")
A("")
A("| δ0 | 0.1 s | 0.2 s | 0.5 s | 1 s | 1.5 s | 2 s | 有限時間 Lyapunov 指數 ln G(2 s)/2 |")
A("|---|---|---|---|---|---|---|---|")
for d0, x in sw["chaos"].items():
    A(f"| {d0} rad | " + " | ".join(f"{x[f'gain_at_{T:g}s']:.3g}" for T in (0.1, 0.2, 0.5, 1.0, 1.5, 2.0)) + f" | {f(x['ftle_2s_per_s'])} s⁻¹ |")
A("")
A(f"### 5.6 精度–速度（t = {acc['T_s']} s；參考解 {acc['ref']}，與 2e-5 s 解相差 {e(acc['ref_selfcheck_vs_2e-5'])} rad）")
A("| 實作 | dt | max\\|q − q_ref\\| rad | 能量漂移 J | 每模擬秒牆鐘 s |")
A("|---|---|---|---|---|")
for k, x in acc["methods"].items():
    for row in x["rows"]:
        A(f"| {k} | {row['dt_s'] * 1e3:g} ms | {e(row['err_rad'], 2)} | {e(row['energy_drift_J'], 2)} | {row['wall_per_sim_s']:.3g} |")
A("")
A("觀察到的收斂階（log 誤差對 log dt 的斜率）：" + "、".join(f"{k} {f(x['observed_order'])}" for k, x in acc["methods"].items()) + "。")
A("")
A(f"### 5.7 控制轉移：同一個計算力矩控制器、三個受控體（ω_n = {ctc['wn_rad_s']:.0f} rad/s，1 kHz，{ctc['T_s']:.0f} s 水平圓）")
A("| 受控體 | 關節誤差最大 rad | 關節誤差 RMS rad | TCP 誤差最大 m | TCP 誤差 RMS m | J2／J3 峰值力矩 N·m | 牆鐘 s |")
A("|---|---|---|---|---|---|---|")
for k, x in ctc["plants"].items():
    A(f"| {k} | {e(x['joint_err_max_rad'], 2)} | {e(x['joint_err_rms_rad'], 2)} | {e(x['tcp_err_max_m'], 2)} | {e(x['tcp_err_rms_m'], 2)} | "
      f"{f(x['tau_peak_Nm'][1], 3)}／{f(x['tau_peak_Nm'][2], 3)} | {f(x['wall_s'], 1)} |")
A("")
A("| 受控體之間 | max\\|Δq\\| rad | max\\|Δτ\\| N·m |")
A("|---|---|---|")
for k, x in ctc["cross"].items():
    A(f"| {k} | {e(x['dq_max_rad'], 2)} | {e(x['dtau_max_Nm'], 2)} |")
A("")
A("### 5.8 效能（單執行緒，單次呼叫 µs）")
A("| 運算 | robot.py | MuJoCo | PyBullet |")
A("|---|---|---|---|")
for k, lab in (("fk", "FK"), ("jacobian", "Jacobian"), ("inverse_dynamics", "逆動力學"), ("mass_matrix", "質量矩陣"),
               ("forward_dynamics", "正動力學"), ("step_euler", "一步（Euler）"), ("step_rk4", "一步（RK4）")):
    row = [perf[s_].get(k) for s_ in ("robot", "MuJoCo", "PyBullet")]
    A(f"| {lab} | " + " | ".join("—" if x is None else f"{x:.1f}" for x in row) + " |")
A("")
A("PyBullet 的 FK 含 `resetJointState`＋`getLinkState`；robot.py 的一步 RK4 ≈ 4 次正動力學。")
A("")
A("## 6. 圖表與動畫")
A(f"![一致性總覽](../media/{TAG}_consistency.png)")
A("")
A("圖 1：各量的最大差異（對數）。MJ 與 robot.py、MJu 與 PB、PB0 與 robot.py 皆在 1e-12 以下；PB 與 robot.py 的 FK／質量矩陣／逆動力學差異分別來自單精度輸出與法蘭佔位質量（第 7 節）。")
A("")
A(f"![法蘭佔位質量](../media/{TAG}_flange.png)")
A("")
A("圖 2：每組 (q, q̇, q̈) 的 PyBullet − RNE 力矩差（縱軸）與 MuJoCo 中只加法蘭 1e-6 kg 造成的力矩差（橫軸）落在 y = x 上。")
A("")
A(f"![自由擺動](../media/{TAG}_swing.png)")
A("")
A("圖 3：左：自由擺動的軌跡分離（實線）與初始擾動的混沌放大（虛線）；同模型同積分器的兩引擎維持在 1e-10 以下，換積分器或加法蘭質量的差異被放大到 rad 級。"
  "右：總能量；RK4 守恆，半隱式歐拉（PyBullet 與 MuJoCo Euler 重疊）漂移與步長成正比。")
A("")
A(f"![精度–速度](../media/{TAG}_accuracy_speed.png)")
A("")
A("圖 4：左：t = 0.5 s 的誤差 vs 步長（歐拉一階、RK4 四階；PyBullet 與 MuJoCo Euler／implicitfast 重疊）；右：誤差 vs 每模擬秒的運算成本。")
A("")
A(f"![計算力矩控制](../media/{TAG}_ctc.png)")
A("")
A("圖 5：同一個計算力矩控制器在三個受控體上的追蹤誤差、PyBullet 受控體的力矩、受控體之間的力矩差。")
A("")
A(f"動畫（左：MuJoCo {v['mujoco']} 內建渲染器、右：PyBullet TinyRenderer，同一模型並排；下方曲線的紅色游標為目前時刻）：")
A(f"段 A 為計算力矩控制追蹤水平圓（兩引擎差 {e(MD['ctc_dq_max_rad'])} rad，畫面上無法區分）；段 B 為 0.5 倍速的自由擺動，左 MuJoCo RK4 1 ms、右 PyBullet 0.1 ms，"
  f"兩者在 1.5 s 後分開（2 s 時 max|Δq| = {f(MD['swing_sep_at_2s_rad'])} rad、法蘭相距 {MD['swing_flange_gap_at_2s_m'] * 1000:.1f} mm），"
  "下方曲線同時顯示同一積分器時兩引擎只差 1e-10 rad 量級。段 B 兩個渲染場景都不放地面（數值比對不含地面，手臂會擺到基座平面以下）。")
A("")
A(f"![動畫](../media/{TAG}.gif)")
A("")
A(f"MP4：[{TAG}.mp4](../media/{TAG}.mp4)（GIF {f(MD['gif_MB'])} MB、MP4 {f(MD['mp4_MB'])} MB，共 {MD['frames']} 幀、{MD['fps']} fps、{MD['size'][1]}×{MD['size'][0]}）。"
  f"關鍵畫面：[段 A 中段](../media/{TAG}_A_mid.png)、[段 B 起點](../media/{TAG}_B_start.png)、[段 B 終點](../media/{TAG}_B_end.png)。")
A("")
A("## 7. 差異原因")
A(f"1. **MuJoCo（MJCF）與 robot.py 在捨入誤差內一致**：FK {e(fk['MJ_flange_pos']['max'])} m、Jacobian {e(jac['MJ_vs_robot']['max'])}、質量矩陣 {e(mm['MJ_vs_robot']['max'])} kg·m²、"
  f"逆動力學 {e(idd['MJ_vs_robot']['max'])} N·m、正動力學相對 {e(fd['MJ_vs_robot']['max'])}；同為 RK4 1 ms 的自由擺動 2 s 後只差 {e(pr['MJ_rk4_vs_robot_rk4_1ms']['dq_at_2s'])} rad。"
  "兩者的動力學演算法不同（MuJoCo：複合剛體法求 M、RNE 求偏置；robot.py：逐欄 RNE 求 M），所以這是獨立實作的交叉驗證，而 MJCF 與 URDF 匯入器產生的模型也逐項相同（MJu vs robot 的 FK 同為捨入誤差）。")
A(f"2. **T002 的 PyBullet 逆動力學差 1.3e-5 N·m 完全來自 URDF 法蘭的 1e-6 kg 佔位質量**（`RobotParams.flange_mass`，只為讓 PyBullet 的固定連桿有慣性資料）："
  f"PB − robot 最大 {e(idd['PB_vs_robot']['max'])} N·m，減去 MuJoCo 中只加這個質量的效應後剩 {e(idd['PB_minus_robot_minus_flange_effect']['max'])} N·m；"
  f"把佔位質量設 0 後 PB0 vs robot 為 {e(idd['PB0_vs_robot']['max'])} N·m、質量矩陣 {e(mm['PB0_vs_robot']['max'])} kg·m²。"
  f"同一個 URDF 給 MuJoCo 匯入器（MJu）與 PyBullet 時兩者差 {e(idd['MJu_vs_PB']['max'])} N·m。"
  f"診斷陷阱：PyBullet 的逆動力學樹在第一次查詢時建立並快取，先查詢一次再 `changeDynamics` 把質量設 0，差異仍為 {e(trap['zero_after_first_query_after_Nm'])} N·m（改前 {e(trap['zero_after_first_query_before_Nm'])}）。")
A(f"3. **T002 的 PyBullet FK 差 4.0e-08 m 是 `getLinkState` 輸出連桿座標系時的單精度捨入，不是模擬狀態的誤差**：同一呼叫回傳的連桿質心位置與 robot.py 差 {e(fk['PB_com']['max'])} m、"
  f"PyBullet Jacobian 差 {e(jac['PB_vs_robot']['max'])}，但連桿座標系原點差 {e(fk['PB_links_pos']['max'])} m；q = 0 時 link2 原點的誤差 {fk['PB_q0_link2_err_m']:.6e} m "
  f"恰等於把 link1 質心偏移 d1/2 以 float32 表示後乘 2 的捨入（{fk['f32_roundoff_2x_com1_m']:.6e} m），即由質心座標系換回連桿座標系的換算在單精度下進行。"
  "T002 報告寫的「PyBullet 內部單精度/四元數轉換」得到確認並定位到輸出路徑；動力學計算本身為倍精度（下一點的軌跡比對）。")
A(f"4. **PyBullet 的步進就是半隱式歐拉**：同一個 URDF、同步長的 PB 與 MJu Euler 在 2 s 後只差 {e(pr['PB_vs_MJu_euler_0.1ms']['dq_at_2s'])} rad（0.1 ms），"
  f"PB0 與 MJ Euler（1 ms）差 {e(pr['PB0_vs_MJ_euler_1ms']['dq_at_2s'])} rad；同模型配對的 2 s 能量漂移前 10 位小數相同"
  f"（1 ms：PB {f(en['PB_1ms']['drift_J'], 10)} J vs MJf {f(en['MJf_euler_1ms']['drift_J'], 10)} J、PB0 {f(en['PB0_1ms']['drift_J'], 10)} J vs MJ {f(en['MJ_euler_1ms']['drift_J'], 10)} J；"
  f"0.1 ms：PB {f(en['PB_0.1ms']['drift_J'], 10)} J vs MJu {f(en['MJu_euler_0.1ms']['drift_J'], 10)} J）。T002 量到的 PyBullet 能量漂移 0.36 J 因此是積分器的性質而非引擎錯誤；"
  f"本模型無阻尼與致動器，MuJoCo `implicitfast` 與 `Euler` 的軌跡逐位元相同（2 s 後差 {e(pr['MJ_implicitfast_vs_euler_1ms']['dq_at_2s'])} rad）。")
A(f"5. **T002 的「2 s 時軌跡發散 5.40 rad」是一階積分誤差被混沌放大，不是模型差異**：本次重現 PB 0.1 ms vs robot RK4 1 ms 在 2 s 為 {f(pr['PB_0.1ms_vs_robot_rk4_1ms']['dq_at_2s'])} rad；"
  f"歐拉 0.1 ms 對參考解在 0.5 s 的誤差為 {e(pr['MJ_euler_0.1ms_vs_ref']['dq_at_0.5s'])} rad，而初始擾動從 0.5 s 到 2 s 再放大 {ch['gain_at_2s'] / ch['gain_at_0.5s']:.0f} 倍"
  f"（2 s 總放大 {ch['gain_at_2s']:.3g} 倍、有限時間 Lyapunov 指數 {f(ch['ftle_2s_per_s'])} s⁻¹，三個 δ0 的倍率相同＝線性化區）。"
  f"法蘭佔位質量本身也會被放大：只差 1e-6 kg 的 MJf 與 MJ 在 2 s 差 {e(pr['MJf_vs_MJ_euler_1ms']['dq_at_2s'])} rad。")
A(f"6. **步長與積分器才是主要的模擬差異來源**：t = 0.5 s 時歐拉（PyBullet 與 MuJoCo 相同）1 ms 誤差 {e(acc['methods']['MJ_euler']['rows'][1]['err_rad'])} rad、收斂階 "
  f"{f(acc['methods']['MJ_euler']['observed_order'])}；RK4 1 ms 誤差 {e(acc['methods']['MJ_rk4']['rows'][1]['err_rad'])} rad、收斂階 {f(acc['methods']['MJ_rk4']['observed_order'])}。"
  f"在閉迴路中，同一個計算力矩控制器在 PB 與 MJ Euler 受控體上的關節軌跡差 {e(ctc['cross']['PB_vs_MJ_euler']['dq_max_rad'])} rad（法蘭佔位質量的效應），"
  f"換成 MJ RK4 則差 {e(ctc['cross']['PB_vs_MJ_rk4']['dq_max_rad'])} rad、力矩差 {e(ctc['cross']['PB_vs_MJ_rk4']['dtau_max_Nm'])} N·m；"
  f"追蹤誤差 PB {e(ctc['plants']['PB']['joint_err_max_rad'])} rad vs MJ RK4 {e(ctc['plants']['MJ_rk4']['joint_err_max_rad'])} rad 的差別也來自積分器（1 kHz 零階保持＋一階步進）。")
A("")
A("## 8. 問題與限制")
A("* 只比較無接觸的剛體動力學：無關節摩擦、阻尼、電樞慣量、致動器動態；接觸（夾持、倒角插入、F003 鬆爪、T108 觸地）是 T601b 的範圍。")
A("* MuJoCo 是新增的相依套件（`mujoco==4.2.0`）；離屏渲染需要 OpenGL，本容器無 GPU 時須 `apt-get install libosmesa6` 並設 `MUJOCO_GL=osmesa`（`scripts/t601a_media.py` 自動設定），測試與量測不需要渲染。")
A("* PyBullet 連桿座標系的單精度捨入以黑箱證據（質心為倍精度、q = 0 誤差等於 float32 捨入）定位到輸出換算，未逐行檢查 PyBullet 原始碼。"
  "本專案其他模組讀取 `link_pose` 的位置會帶 1e-8 m 量級誤差，對 mm 級的任務量測沒有影響。")
A("* 法蘭佔位質量沿用不改：改成 0 會改變所有 PyBullet 模擬的逐位元結果（第 7 節第 5 點的混沌放大），使既有報告無法逐位元重現；其力矩效應 ≤ 1.3e-5 N·m，遠小於任何控制或量測門檻。")
A(f"* 混沌放大倍率只量了 T002 的一組初始條件（{f(ch['ftle_2s_per_s'])} s⁻¹ 為 2 s 窗的平均值，不是全域 Lyapunov 指數）。")
A("* 效能數字為本容器單執行緒量測，僅供相對比較。")
A("")
A("## 9. 結論")
A(f"T601a 完成：由 DH 直接產生的 MuJoCo 模型與自寫的 RNE 在 FK（{e(fk['MJ_flange_pos']['max'])} m）、Jacobian（{e(jac['MJ_vs_robot']['max'])}）、"
  f"質量矩陣（{e(mm['MJ_vs_robot']['max'])} kg·m²）、逆動力學（{e(idd['MJ_vs_robot']['max'])} N·m）、能量（RK4 1 ms 自由擺動漂移 {e(en['MJ_rk4_1ms']['drift_J'])} J，與 robot.py 相同）上一致到捨入誤差，"
  f"PyBullet 去掉 1e-6 kg 法蘭佔位質量後也與兩者一致（{e(idd['PB0_vs_robot']['max'])} N·m）。T002 留下的三個差異都找到原因：逆動力學 1.3e-5 N·m＝法蘭佔位質量、"
  "FK 4.0e-08 m＝`getLinkState` 輸出的單精度換算、2 s 軌跡發散＝半隱式歐拉的一階誤差被混沌放大。本專案的剛體模型不依賴 PyBullet；"
  f"跨引擎比較時真正會改變結果的是積分器與步長（歐拉 1 ms 在 0.5 s 已差 {e(acc['methods']['MJ_euler']['rows'][1]['err_rad'])} rad），T601b 比較接觸情境時須讓兩引擎使用相同的積分器與步長，或分開報告積分器的貢獻。")
A(f"MuJoCo 的單次逆動力學 {perf['MuJoCo']['inverse_dynamics']:.1f} µs、質量矩陣 {perf['MuJoCo']['mass_matrix']:.1f} µs（robot.py {perf['robot']['inverse_dynamics']:.0f}／{perf['robot']['mass_matrix']:.0f} µs）。")
A("")
A(f"測試：{PASSED}。")
A("")
out = ROOT / "docs" / "test-reports" / f"{TAG}.md"
out.write_text("\n".join(L), encoding="utf-8")
print("wrote", out)
