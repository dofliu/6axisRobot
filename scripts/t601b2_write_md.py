"""T601b2 測試報告（JSON → Markdown）。
用法：python3 scripts/t601b2_write_md.py 2026-12-21 "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATE = sys.argv[1]
PYTEST = sys.argv[2] if len(sys.argv) > 2 else "（未填）"
TAG = f"{DATE}_T601b2"
M = json.loads((ROOT / "docs/test-reports/data" / f"{TAG}.json").read_text(encoding="utf-8"))
MD = json.loads((ROOT / "docs/test-reports/data" / f"{TAG}_media.json").read_text(encoding="utf-8"))
S, P, V = M["summary"], M["params"], M["versions"]
C, T, TC = S["cham"], S["touch"], S["touch_cmp"]
MJV = list(P["contact_variants"])


def f(x, fmt=".2f"):
    return "—" if x is None or x != x else format(x, fmt)


def sel(**kw):
    return [r for r in M["rows"] if all(r.get(k) == v for k, v in kw.items())]


def ratio_pred(mu):
    return (1 + mu) / (1 - mu)


# ---------------- 表：μ 掃描（e = 0.8 mm）
engs = ["penalty"] + MJV
hdr_mu = "| μ | Coulomb | " + " | ".join("penalty（T109）" if e == "penalty" else f"MJ {e}" for e in engs) + " |"
sep_mu = "|---" * (len(engs) + 2) + "|"
rows_mu = []
for mu in P["MU_LIST"]:
    cells = []
    for e in engs:
        r = (sel(set="cham_mu", contact=e, mu=mu) or sel(set="cham_e", contact=e, mu=mu, e_mm=0.8))[0]
        cells.append(f"{r['ratio_med']:.3f}（{(r['ratio_med'] / ratio_pred(mu) - 1) * 100:+.1f} %）")
    rows_mu.append(f"| {mu:.1f} | {ratio_pred(mu):.3f} | " + " | ".join(cells) + " |")

# ---------------- 表：MuJoCo 滑動段接觸
rows_sl = []
for e in MJV:
    s = C[e]["slide"]
    me = 0.3 * s["eta"]
    rows_sl.append(f"| {e} | {C[e]['ratio_e08_mu03']:.4f} | {C[e]['ratio_err_pct_e08']:+.2f} | {s['n']:.0f} | "
                   f"{s['phi_rms_deg']:.2f} | {s['phi_span_deg']:.1f} | {s['pen_mm'] * 1e3:.1f} | {s['eta']:.3f} | "
                   f"{(1 + me) / (1 - me):.4f} | {s['ratio_contact']:.4f} |")

# ---------------- 表：e 掃描摘要
rows_e = []
for e in engs:
    c = C[e]
    lab = "penalty（T109）" if e == "penalty" else f"MJ {e}"
    re = c["ratio_err_pct_e"]
    rows_e.append(f"| {lab} | " + " | ".join(f"{re[k]:+.2f}" for k in sorted(re)) +
                  f" | {c['lat_err_pct']['0.8']:+.1f} | {c['lat_err_pct_max_e04']:.1f} |")
e_keys = sorted(C["penalty"]["ratio_err_pct_e"])

# ---------------- 表：觸地（含雜訊 σ 0.3 N）
TD = P["touch_contacts"]


def os_cell(r, c, lab=""):
    v = r[f"{c}{lab}_os"] * 100
    return f"{v:.1f}" + ("" if r[f"{c}{lab}_ok"] else "＊")


rows_td = []
for r in T:
    rows_td.append(f"| {r['k_e']:.0e} | {r['D']:.0f} | {r['t108_sim_os'] * 100:.1f} | " + " | ".join(os_cell(r, c) for c in TD) +
                   f" | {r['pred_spring'] * 100:.1f} |")
rows_n0 = []
for r in T:
    rows_n0.append(
        f"| {r['k_e']:.0e} | {r['D']:.0f} | {os_cell(r, 'mj_w', '_n0')} | {r['pred_spring'] * 100:.1f} | "
        f"{os_cell(r, 'mj_wd', '_n0')} | {r['pred_spring_d1'] * 100:.1f} | {os_cell(r, 'mj_m01', '_n0')} | "
        f"{r['mj_m01_pred_soft'] * 100:.1f} | {os_cell(r, 'mj_m90', '_n0')} | {r['mj_m90_pred_soft'] * 100:.1f} | "
        f"{os_cell(r, 'mj_def', '_n0')} | {r['mj_def_pred_soft'] * 100:.1f} |")

r50 = next(r for r in T if r["k_e"] == 5e4 and r["D_mode"] == "fixed")
r2e5 = next(r for r in T if r["k_e"] == 2e5 and r["D_mode"] == "fixed")
r1e6 = next(r for r in T if r["k_e"] == 1e6 and r["D_mode"] == "fixed")
r1e4 = next(r for r in T if r["k_e"] == 1e4 and r["D_mode"] == "fixed")
pbp = {p["peg_shape"]: p for p in S["pb_probe"]}
dtr = {d["contact"]: d for d in S["cham_dt"]}
pen = C["penalty"]
lam = S["lam"]
m90k = r50["mj_m90_K"]
DEF_OK = [r["mj_def_os"] for r in T if r["mj_def_ok"]]
AH = sel(set="touch", contact="mj_m90", k_e=5e4, D_mode="fixed", sigma=0.0)[0]["soft"]["A_hat"]

md = f"""# {DATE} T601b2：力控接觸的跨引擎比較（T109 倒角滑入力比、T108 力控觸地超越量）

## 1. 目的
T601 檢查本專案接觸類結論是否依賴 PyBullet。[T601a](2026-12-20_T601a.md) 證明剛體模型與引擎無關，[T601b1](2026-12-20_T601b1.md) 比較了夾持接觸；本項 T601b2 處理兩個**力控接觸**情境：

* **T109 倒角滑入力比**：[T109](2026-11-18_T109.md) §4.1 結論「滑動段 F_ax/F_lat 與準靜態 Coulomb 式 (1 + μ tanα)/(tanα − μ) 最大差 0.5 %」。
* **T108 力控觸地超越量**：[T108](2026-11-16_T108.md) §5.2 結論「觸地超越量由含伺服柔度的一維模型預測（穩定情境最大差 6.6 個百分點）」。

這兩個結論的接觸力**原本就不是 PyBullet 算的**：T109 的銷–孔接觸是自寫的罰函數＋錨點摩擦（`insertion.PegBody`，20 kHz），T108 的研磨墊是 Winkler 彈性基礎的解析力（`finishing.PadModel`）。PyBullet 只負責手臂的剛體動力學。所以本項分兩層回答：(1) 換掉手臂引擎，結論是否不變；(2) 改由一般物理引擎的原生接觸計算接觸力，結論是否仍成立。

## 2. 模型與參數
### 2.1 倒角滑入台（T109 §4.1，無手臂）
手部（RCC 上板）以 {P['ch_v'] * 1e3:.0f} mm/s 等速下壓，側向固定在偏移 e。銷體 m = {P['peg']['mass']} kg、I_xx = {P['peg']['I_xx']:.1e}、I_zz = {P['peg']['I_zz']:.1e} kg·m²，以 RCC 6 自由度彈簧–阻尼連到手部（K_lat = {P['rcc']['K_lat']:.0f} N/m、K_ax = {P['rcc']['K_ax']:.0e} N/m、K_rot = {P['rcc']['K_rot']:.0f} N·m/rad、L_c = 0）。孔 Ø{2 * P['hole']['R'] * 1e3:.2f} mm、45° 倒角寬 {P['hole']['w_c'] * 1e3:.1f} mm，銷 Ø{2 * P['peg']['r'] * 1e3:.0f} mm。

| 接觸實作 | 說明 |
|---|---|
| penalty（T109 原模型） | `PegBody.advance`：銷端外緣 36 點與孔口稜線 144 點的罰函數法向力＋錨點切向彈簧摩擦，1 ms／20 子步 |
| MuJoCo（`MJChamferBench`） | 銷＝圓柱 geom（自由體）；孔＝{P['n_sec']} 個凸扇形網格。每片的 (r, z) 剖面＝孔壁、45° 倒角、頂面、外緣的凸多邊形，頂點半徑乘 1/cos(π/N)，使每片中線上的面恰在理想半徑；偏移方向 +x 正對第 0 片中線。RCC 力用同一個 `PegBody._rcc` 計算，以 `xfrc_applied` 施加。時間步 {P['ch_dt'] * 1e6:.0f} µs（＝T109 子步），implicitfast |
| PyBullet 原生接觸（探測） | 同一扇形凸包（`GEOM_MESH`）＋圓柱或 72 邊凸包銷，同一 RCC 力（`applyExternalForce`）、{P['ch_dt'] * 1e6:.0f} µs |

MuJoCo 接觸變體：T601b1 的 6 種（pyr 預設金字塔錐、pyr_ns＋noslip、ell 橢圓錐、ell10＋impratio 10、ell_ns＋noslip、ell_tc4＝solref 時間常數 4 ms），另加 solref 時間常數 1 ms 的硬接觸 pyr_tc1／ell_tc1。

量測同 T109：每 1 ms 取子步平均的手部受力，F_lat＝側向分量、F_ax＝軸向分量扣除銷體靜重；力比取滑動段（深度 0.2–0.8 w_c 且 F_lat > 0.3 N）的中位數。MuJoCo 另在滑動段逐點讀接觸力（`slide_contacts`）：點數、接觸點方位角的力加權均方根 φ_rms 與最大值、最大穿透、摩擦飽和度 η = Σ|f_t|/(μ Σ f_n)、由接觸力直接算的力比。

### 2.2 力控觸地（T108 §5.2，手臂閉迴路）
`MJFinishCell` 是 `FinishCell` 的 MuJoCo 對應：同一手臂（MJCF 由 DH 直接產生）＋同質量 2.2 kg、質心、慣量的研磨主軸；同一計算力矩控制（ω_n = 60 rad/s）、同一力前饋 −J_TCPᵀw_m；導納外環、感測雜訊與低通直接共用 `FinishCell` 的程式（雜訊亂數序列相同）。`touchdown_seq` 是 `FinishCell.finish()` 從路徑規劃到觸地完成的同一序列，在 PyBullet 上與原函式觸地段逐位元相同（`tests/test_mjforce.py`）。導納 M = {P['force']['M']} kg、F_d = {P['force']['F_d']} N、v_app = {P['force']['v_app'] * 1e3:.0f} mm/s、感測 σ = {P['force']['sigma_F']} N、低通 {P['force']['f_c']:.0f} Hz。

| 代號 | 手臂 | 接觸力 |
|---|---|---|
| pb_w | PyBullet | Winkler 外力（原 T108） |
| mj_w | MuJoCo | 同一 Winkler 外力（`xfrc_applied`，作用點 TCP）→ 只換手臂引擎 |
| mj_wd | MuJoCo | 同 mj_w，但力感測器晚 1 步 |
| mj_m01 | MuJoCo | 原生接觸：定值阻抗 d₀ = 0.01、負值 solref 使靜態剛性＝k_e、無接觸阻尼 |
| mj_m90 | MuJoCo | 原生接觸：定值阻抗 d₀ = 0.9（MuJoCo 預設阻抗的下限）、靜態剛性＝k_e、無接觸阻尼 |
| mj_def | MuJoCo | 原生接觸：預設 solref (0.02, 1)、solimp {tuple(P['solimp_def'])}（與 k_e 無關） |

原生接觸的研磨墊是 TCP 處半徑 12.5 mm 的球（單點接觸、condim 1 無摩擦，觸地只看法向）。mj_wd 存在的理由：原生接觸的約束力取決於本步施加的力矩，只能在步後讀出，所以力前饋必然晚 1 步；mj_wd 把這個時序差單獨隔離出來。

### 2.3 解析與一維模型
* **倒角力比**（Whitney 1982）：F_z/F_x = (1 + μ tanα)/(tanα − μ)，α = 45° 時 (1 + μ)/(1 − μ)；側向力峰值 K_lat(e − c)。
* **MuJoCo 軟接觸使力比偏離的兩個機制**（本項分析，`mjforce.py` 檔頭）：
  1. 接觸弧展開：軟接觸允許穿透 δ，圓形銷緣與圓錐倒角的接觸由單點展開成一段弧。各點法向的側向分量乘 cos φ 部分抵消、軸向分量不變，力比變大（純法向時為 1/⟨cos φ⟩）。
  2. 摩擦未飽和：摩擦列的參考加速度只有阻尼項（T601b1 §2.3），滑移速度下的摩擦可能小於 μN。以 η 表示時，單點力比為 (1 + ημ)/(1 − ημ)。
* **觸地一維模型**（`predict_touchdown_1d`）：導納、感測低通、伺服柔度 Λ(ë + 2ω_n ė + ω_n² e) = −F + F_m 同 T108；感測另可加純延遲。接觸律有兩種：
  * spring：F = k_e·max(x, 0)，即 T108 模型（delay = 0 時與 `predict_touchdown` 逐位元相同）。
  * soft（本項推導）：單一接觸列 (A + R) f = a_ref − a₀，a_ref = −B ṙ − K d(r) r，R = (1 − d)/d · Â。沿法向 A = 1/Λ_n，a₀ 為無接觸時的加速度（參考 z̈ − 2ω_n ė − ω_n² e ＋ F_m/Λ_n）。得
    **F = max(0, (K d x + B ẋ + a₀)/(1/Λ_n + R))**，靜態剛性 **k_static = K d²/((1 − d) Â)**。d → 0 時退化為彈簧–阻尼；d 大時 F 含「瞬時傳遞」項（約束直接吸收施加力的一部分），不再是彈簧。
  * K、B 由 efc_KBIP、Â 由 efc_diagA 讀出，d(r) 用 MuJoCo 的 solimp 函數（`impedance`，與 efc_KBIP 的阻抗一致，有測試），故無擬合參數。Λ_n 在觸地姿態以 MuJoCo 質量矩陣計算：{lam['mj']:.4f} kg（PyBullet {lam['pb']:.4f} kg）。

版本：Python {V['python']}、numpy {V['numpy']}、MuJoCo {V['mujoco']}、pybullet {V['pybullet']}。

## 3. 可重現指令
```bash
python3 -m pip install -r requirements.txt
python3 -m pytest tests/test_mjforce.py -q                         # 11 項（fast 6／slow 5）
PYTHONPATH=. python3 scripts/t601b2_report.py {DATE} --procs 4    # 量測 → JSON＋4 張圖（約 {M['wall_s'] / 60:.1f} 分鐘）
PYTHONPATH=. python3 scripts/t601b2_report.py {DATE} --summary    # 由逐筆資料重算彙總與圖
apt-get install -y libosmesa6                                     # MuJoCo 離屏渲染
PYTHONPATH=. python3 scripts/t601b2_media.py {DATE}                # 動畫（約 {MD['wall_s'] / 60:.0f} 分鐘）
python3 scripts/t601b2_write_md.py {DATE} "<pytest 結果>"
```
量測共 {len(M['rows'])} 次執行（{M['wall_s']:.1f} s，4 行程），逐筆結果在 JSON 的 `rows`。

## 4. 指令序列
* **倒角台**：手部起始於銷端名目位置在頂面上方 0.8 mm、側向 e，銷體放在準靜態下垂位置 → 手部以 2 mm/s 下壓，直到銷端深度 > 3 mm。e ∈ {{{', '.join(f'{x:g}' for x in P['E_LIST'])}}} mm（μ = 0.3）；μ ∈ {{{', '.join(f'{x:g}' for x in P['MU_LIST'])}}}（e = 0.8 mm）。
* **觸地**（＝`finish()`）：沿 40 mm 直線規劃 → 關節 PTP 到起點上方 30 mm → 0.6 s 五次多項式降到名目面上方 3 mm → 導納觸地，直到 |F − F_d| ≤ 5 % 持續 0.15 s（上限 2 s，未穩定為 NO_CONTACT）。超越量＝第一次接觸後的峰值/F_d − 1。網格同 T108：k_e ∈ {{1e4, 5e4, 2e5, 5e5, 1e6, 2e6}} N/m × D ∈ {{600 N·s/m, 臨界 2√(k_e M)}}，每格 6 種接觸 × 感測雜訊 {{0.3, 0}} N。

## 5. 量化結果
### 5.1 T109 原模型的重現
penalty 倒角台 {S['t109_repro']['n']} 個 e 值的側向/軸向峰值與 T109 JSON 最大差 {S['t109_repro']['max_abs_diff']:.1f} N、力比最大差 {S['t109_repro']['ratio_max_abs_diff']:.1f}（逐位元相同）。PyBullet 版 FinishCell 的觸地超越量與 T108 JSON 12 格最大差 {TC['pbw_vs_t108_max_pp']:.1f} 個百分點。

### 5.2 倒角滑入力比：μ 掃描（e = 0.8 mm，括號為相對 Coulomb）
{hdr_mu}
{sep_mu}
{chr(10).join(rows_mu)}

* **硬接觸時與引擎無關**：pyr_tc1／ell_tc1 在 6 個 μ 與 7 個 e 的力比最大差 {C['pyr_tc1']['max_abs_ratio_err_pct']:.2f} %／{C['ell_tc1']['max_abs_ratio_err_pct']:.2f} %，比 T109 原模型（{pen['max_abs_ratio_err_pct']:.2f} %）更接近 Coulomb 式。
* **MuJoCo 預設軟接觸會偏離**，且方向依摩擦錐而相反：
  * 金字塔錐 pyr 在 μ = 0.3 偏 {C['pyr']['ratio_err_pct_e08']:+.1f} %，在 μ = 0.5 偏 {C['pyr']['ratio_err_pct_mu']['0.5']:+.1f} %；
  * 橢圓錐 ell 在 μ = 0.3 偏 {C['ell']['ratio_err_pct_e08']:+.1f} %，μ = 0 也偏 {C['ell']['ratio_err_pct_mu']['0.0']:+.1f} %（無摩擦時的偏差只能來自幾何）。
* noslip 不改變結果：pyr_ns 與 pyr、ell_ns 與 ell 的力比相同到小數第 3 位。impratio 10 只略降橢圓錐的偏差（{C['ell10']['ratio_err_pct_e08']:+.1f} %）。solref 時間常數縮到 4 ms 時偏差降到 {C['ell_tc4']['ratio_err_pct_e08']:+.2f} %。

### 5.3 MuJoCo 偏差的機制（滑動段逐點接觸，e = 0.8 mm、μ = 0.3）
| 變體 | 力比 | 相對 Coulomb [%] | 接觸點數 | φ_rms [°] | φ_max [°] | 最大穿透 [µm] | η | (1+ημ)/(1−ημ) | 由接觸力算的力比 |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows_sl)}

* **金字塔錐＝摩擦未飽和**：pyr 的 η = {C['pyr']['slide']['eta']:.3f}，代入 (1 + ημ)/(1 − ημ) 得 {(1 + 0.3 * C['pyr']['slide']['eta']) / (1 - 0.3 * C['pyr']['slide']['eta']):.4f}，與由接觸力算的 {C['pyr']['slide']['ratio_contact']:.4f} 差 {abs(C['pyr']['slide']['ratio_contact'] / ((1 + 0.3 * C['pyr']['slide']['eta']) / (1 - 0.3 * C['pyr']['slide']['eta'])) - 1) * 100:.1f} %。穿透只有 {C['pyr']['slide']['pen_mm'] * 1e3:.1f} µm，接觸弧小（φ_rms {C['pyr']['slide']['phi_rms_deg']:.1f}°）。
* **橢圓錐＝接觸弧展開**：ell 的摩擦已飽和（η = {C['ell']['slide']['eta']:.3f}），但穿透 {C['ell']['slide']['pen_mm'] * 1e3:.1f} µm 使接觸展開到 {C['ell']['slide']['n']:.0f} 點、φ_max {C['ell']['slide']['phi_span_deg']:.1f}°（φ_rms {C['ell']['slide']['phi_rms_deg']:.1f}°），力比變大。
* 硬接觸（tc 1 ms）時兩個機制都消失：單點接觸、η = 1、穿透 < 0.1 µm。
* **步長**：25 µs 時 pyr {dtr['pyr']['ratio_med']:.4f}（50 µs 為 {dtr['pyr']['ratio_dt50']:.4f}）、ell {dtr['ell']['ratio_med']:.5f}（{dtr['ell']['ratio_dt50']:.5f}）。偏差是軟接觸模型本身的性質，不是步長誤差。

### 5.4 倒角力比與側向力峰值：e 掃描（μ = 0.3；力比相對 Coulomb [%]）
| 實作 | """ + " | ".join(f"e = {k}" for k in e_keys) + """ | 側向峰值相對 K_lat(e−c)，e = 0.8 [%] | 側向峰值最大差（e ≥ 0.4）[%] |
|---""" + "|---" * (len(e_keys) + 2) + f"""|
{chr(10).join(rows_e)}

側向力峰值在所有實作都高於準靜態 K_lat(e − c)：T109 原模型 e ≥ 0.4 mm 最大 {pen['lat_err_pct_max_e04']:.1f} %，MuJoCo 硬接觸 {C['ell_tc1']['lat_err_pct_max_e04']:.1f} %，MuJoCo 預設 pyr {C['pyr']['lat_err_pct_max_e04']:.1f} %、ell {C['ell']['lat_err_pct_max_e04']:.1f} %（接觸弧把銷再往側推）。

### 5.5 PyBullet 原生接觸：在本尺度不可用
| 銷形狀 | 碰撞邊界 | 結果 | 最大深度 [mm] | 軸向力峰值 [N] | 結束時接觸點半徑 [mm] |
|---|---|---|---|---|---|
| 圓柱（GEOM_CYLINDER） | 預設 | 未插入（卡在倒角入口） | {pbp['cylinder']['depth_max_mm']:.2f} | {pbp['cylinder']['F_ax_peak']:.0f} | {pbp['cylinder']['contact_r_mm'][0]:.2f}–{pbp['cylinder']['contact_r_mm'][1]:.2f} |
| 72 邊凸包 | 0 | 未插入（停在頂面上方） | {pbp['hull']['depth_max_mm']:.2f} | {pbp['hull']['F_ax_peak']:.0f} | {pbp['hull']['contact_r_mm'][0]:.2f}–{pbp['hull']['contact_r_mm'][1]:.2f} |

圓柱銷的接觸點落在半徑 {pbp['cylinder']['contact_r_mm'][0]:.2f}–{pbp['cylinder']['contact_r_mm'][1]:.2f} mm，但孔壁在 {P['hole']['R'] * 1e3:.2f} mm、倒角在 {P['hole']['R'] * 1e3:.2f}–{(P['hole']['R'] + P['hole']['w_c']) * 1e3:.2f} mm：碰撞幾何膨脹了約 0.4 mm，比徑向間隙 {(P['hole']['R'] - P['peg']['r']) * 1e6:.0f} µm 大 4 倍以上。把碰撞邊界設 0 後銷反而停在頂面上方。PyBullet 的凸體碰撞在亞毫米特徵上不可靠，這正是 T109 改用自寫罰函數接觸的原因。本項 T109 情境因此只比較「自寫模型 vs MuJoCo vs 解析」。

### 5.6 觸地超越量（感測雜訊 0.3 N，同 T108；單位 %，＊＝2 s 內未穩定）
| k_e [N/m] | D [N·s/m] | T108 報告 | pb_w | mj_w | mj_wd | mj_m01 | mj_m90 | mj_def | 彈簧模型 |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows_td)}

* **只換手臂引擎，超越量不變**：mj_w 與 pb_w 在兩者都穩定的 10 格最大差 {TC['mjw_vs_pbw_max_pp']:.2f} 個百分點。在兩者都發散的 k_e = 2e6、D = 600 為 {TC['mjw_vs_pbw_max_pp_all']:.1f}（發散後的軌跡不可比）。
* **力感測晚 1 步的影響**：mj_wd − mj_w 在 k_e = 5e4 為 {TC['mjwd_minus_mjw_pp']['5e+04_fixed']:+.1f}、2e5 為 {TC['mjwd_minus_mjw_pp']['2e+05_fixed']:+.1f} 個百分點。在 k_e = 1e6、D = 600 會讓原本穩定的觸地發散（{r1e6['mj_wd_os'] * 100:.1f} % vs {r1e6['mj_w_os'] * 100:.1f} %）。
* **d₀ = 0.01 的原生接觸＝彈簧＋晚 1 步**：mj_m01 與 mj_wd 在兩者都穩定時最大差 {TC['m01_vs_mjwd_max_pp']:.2f} 個百分點。
* **預設阻抗 d₀ = 0.9**：靜態剛性與 Winkler 相同時，超越量大很多（k_e = 1e4：{r1e4['mj_m90_os'] * 100:.1f} % vs {r1e4['pb_w_os'] * 100:.1f} %；5e4：{r50['mj_m90_os'] * 100:.1f} % vs {r50['pb_w_os'] * 100:.1f} %）。
* **MuJoCo 預設接觸**：與 k_e 無關。靜態剛性 {TC['def_kstat']:.0f} N/m 由 solref/solimp 與 body_invweight0 決定，D = 600 時超越量都是 {r50['mj_def_os'] * 100:.1f} %，穩定的 {len(DEF_OK)} 格範圍 {min(DEF_OK) * 100:.1f}–{max(DEF_OK) * 100:.1f} %（D = 4000 未穩定，見 §7）。

### 5.7 一維模型 vs 模擬（感測雜訊 0，單位 %）
| k_e | D | mj_w | 彈簧 | mj_wd | 彈簧＋1 ms | mj_m01 | soft | mj_m90 | soft | mj_def | soft |
|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows_n0)}

* **彈簧模型只適用 Winkler 型接觸**：在兩者都穩定的情境，mj_w 對彈簧模型最大差 {TC['mjw_n0_vs_spring_max_pp']:.1f} 個百分點（T108 報告為 6.6），mj_wd 對「彈簧＋1 ms 延遲」{TC['mjwd_n0_vs_spring_d1_max_pp']:.1f}。
  彈簧模型對 mj_m90 在 k_e ≤ 2e5 差到 {TC['spring_vs_m90_n0_max_pp_le2e5']:.1f} 個百分點。
* **軟約束一維模型（無擬合）預測原生接觸**：k_e ≤ 2e5 的 6 格最大差 mj_m01 {TC['soft_n0_vs_pred_max_pp_le2e5']['mj_m01']:.1f}、mj_m90 {TC['soft_n0_vs_pred_max_pp_le2e5']['mj_m90']:.1f}、mj_def {TC['soft_n0_vs_pred_max_pp_le2e5']['mj_def']:.1f} 個百分點。
  k_e ≥ 5e5 時 mj_m90 失準（全部穩定情境最大差 {TC['soft_n0_vs_pred_max_pp']['mj_m90']:.1f}），與 T108 的彈簧模型在穩定邊界附近失準相同：一維模型只描述法向單一模態，且不含 1 ms 離散效應。
* 以 k_e = 5e4 為例：d₀ = 0.9 時 K = {m90k:.0f} s⁻²、Â = {AH:.5f} kg⁻¹；soft 模型預測 {r50['mj_m90_pred_soft'] * 100:.1f} %、模擬（無雜訊）{r50['mj_m90_n0_os'] * 100:.1f} %，彈簧模型 {r50['pred_spring'] * 100:.1f} %。

### 5.8 判定
| 結論（出處） | 判定 | 依據 |
|---|---|---|
| T109：倒角滑入力比＝(1+μ)/(1−μ)（§4.1） | **與引擎無關（硬接觸時）；MuJoCo 預設設定需註明** | MuJoCo tc 1 ms 兩種錐最大差 {C['pyr_tc1']['max_abs_ratio_err_pct']:.2f}／{C['ell_tc1']['max_abs_ratio_err_pct']:.2f} %；預設 pyr {C['pyr']['ratio_err_pct_e08']:+.1f} %（摩擦未飽和 η {C['pyr']['slide']['eta']:.3f}）、ell {C['ell']['ratio_err_pct_e08']:+.1f} %（接觸弧 φ_rms {C['ell']['slide']['phi_rms_deg']:.1f}°） |
| T109：側向力峰值≈K_lat(e − c)（§4.1） | 與引擎無關（定性），量值依接觸軟硬 | T109 原模型 e ≥ 0.4 最大高 {pen['lat_err_pct_max_e04']:.1f} %、MuJoCo 硬接觸 {C['ell_tc1']['lat_err_pct_max_e04']:.1f} %、預設 ell {C['ell']['lat_err_pct_max_e04']:.1f} % |
| T109：PyBullet 原生接觸可否取代自寫模型 | **不可（PyBullet 專屬限制）** | 圓柱銷卡在入口（軸向 {pbp['cylinder']['F_ax_peak']:.0f} N）、凸包銷停在頂面上方；碰撞幾何膨脹 ≈ 0.4 mm ≫ 間隙 80 µm |
| T108：觸地超越量由含伺服柔度的一維彈簧模型預測（§5.2） | **手臂引擎無關；接觸模型需註明** | pb_w vs mj_w 最大差 {TC['mjw_vs_pbw_max_pp']:.2f} 個百分點；MuJoCo 原生接觸不是彈簧（d₀ 0.9 時彈簧模型差 {TC['spring_vs_m90_n0_max_pp_le2e5']:.1f}），由軟約束模型預測（≤ {max(TC['soft_n0_vs_pred_max_pp_le2e5'].values()):.1f}，k_e ≤ 2e5） |
| T108：k_e = 2e6 時 NO_CONTACT（穩定極限） | 與手臂引擎無關；原生接觸改變極限 | pb_w、mj_w 皆未穩定；感測晚 1 步使 k_e = 1e6、D = 600 也發散；mj_def 與 k_e 無關 |

## 6. 圖表與動畫
![倒角力比](../media/{TAG}_chamfer.png)

![倒角序列](../media/{TAG}_chamfer_series.png)

![觸地超越量](../media/{TAG}_touchdown.png)

![觸地力曲線](../media/{TAG}_touch_series.png)

動畫（{MD['frames']} 幀、{MD['fps']} fps）：
* 段 A：MuJoCo 倒角台（預設金字塔錐，孔半透明），右側是 penalty／MuJoCo pyr／ell／ell tc 1 ms 的力比曲線與目前深度。
* 段 B：觸地，k_e = 5e4 N/m。左為 MuJoCo 原生接觸 d₀ = 0.9（超越 {MD['B']['mj_m90']['sim_os'] * 100:.1f} %），右為 PyBullet＋Winkler（{MD['B']['pb_w']['sim_os'] * 100:.1f} %），下方為法向力。

![動畫](https://github.com/dofliu/6axisRobot/blob/main/docs/media/{TAG}.gif?raw=true)

[MP4](../media/{TAG}.mp4)（GIF {MD['gif_MB']:.2f} MB、MP4 {MD['mp4_MB']:.2f} MB）

| 段 A | 段 B |
|---|---|
| ![A](../media/{TAG}_A.png) | ![B](../media/{TAG}_B.png) |

## 7. 問題與限制
* **T109 與 T108 的接觸本來就不是 PyBullet 算的**，所以「PyBullet vs MuJoCo」在這兩個情境實際比的是：自寫接觸模型 vs MuJoCo 原生接觸，加上手臂引擎（PyBullet vs MuJoCo，同一 Winkler 外力）。PyBullet 原生接觸只做了探測（§5.5），沒有調整到可用。
* **MuJoCo 孔幾何是多邊形近似**（{P['n_sec']} 片，每片中線上精確、片邊界處孔徑大 R(1/cos(π/N) − 1) ≈ 6 µm）。銷偏移方向正對片中線；其他方位角未測。
* **觸地原生接觸用單點球、無摩擦**。原 T108 的研磨墊是平面分布接觸，並有主軸旋轉摩擦（只產生繞軸力矩）；本項只比較法向暫態。
* **原生接觸的力前饋晚 1 步**是 MuJoCo 的結構性限制（約束力依賴本步力矩）。本項以 mj_wd 隔離它的影響，但沒有實作「預估本步約束力」的補償。
* **D = 4000 N·s/m（k_e = 2e6 臨界阻尼）**時，導納外環的顯式離散本身就不穩定：D·dt/M = 2，速度更新因子 1 − D·dt/M = −1。
  所有實作都受影響（T108 的 2e6 臨界案例亦 NO_CONTACT），所以不納入模型比較。
* 一維模型在穩定邊界附近（k_e ≥ 5e5）失準，原因同 T108（單一法向模態、連續時間近似）；soft 模型的有效範圍是 k_e ≤ 2e5。
* 單一種子：本項是確定性物理比較（無學習），雜訊只有感測高斯雜訊（共同亂數），另以無雜訊執行做模型比較。

## 8. 結論
* **T109 倒角滑入力比與引擎無關，前提是接觸夠硬**：MuJoCo 以 solref 1 ms 計算時，兩種摩擦錐在 μ 0–0.5、e 0.4–1.0 mm 的力比與 Coulomb 式最大差 {max(C['pyr_tc1']['max_abs_ratio_err_pct'], C['ell_tc1']['max_abs_ratio_err_pct']):.2f} %（T109 原模型 {pen['max_abs_ratio_err_pct']:.2f} %）。
  MuJoCo **預設**接觸會偏離，且兩種摩擦錐方向相反、機制不同：金字塔錐摩擦未飽和（{C['pyr']['ratio_err_pct_e08']:+.1f} %，μ = 0.5 時 {C['pyr']['ratio_err_pct_mu']['0.5']:+.1f} %）、橢圓錐接觸弧展開（{C['ell']['ratio_err_pct_e08']:+.1f} %）。兩者都可由逐點接觸力定量解釋。
  引用 T109 結論時應註明「接觸穿透 ≪ e − c 且摩擦飽和」。PyBullet 原生接觸在此尺度不可用，支持 T109 採自寫接觸模型。
* **T108 觸地超越量與手臂引擎無關、與接觸模型有關**：同一 Winkler 外力下 PyBullet 與 MuJoCo 最大差 {TC['mjw_vs_pbw_max_pp']:.2f} 個百分點。
  改用 MuJoCo 原生接觸時，即使靜態剛性相同，彈簧模型與模擬也可差 {TC['spring_vs_m90_n0_max_pp_le2e5']:.1f} 個百分點（d₀ = 0.9、k_e ≤ 2e5）；預設接觸則與 k_e 無關（D = 600 時 {r50['mj_def_os'] * 100:.1f} %）。
  本項推導的軟約束一維模型在 k_e ≤ 2e5 以 ≤ {max(TC['soft_n0_vs_pred_max_pp_le2e5'].values()):.1f} 個百分點預測三種原生接觸，無擬合參數。另外，原生接觸只能在步後讀出接觸力，力前饋晚 1 步，使 k_e = 1e6 的觸地失穩。
  引用 T108 時應註明「Winkler 彈簧接觸、無接觸阻尼、同步感測」。
* 至此 T601 的 4 個接觸情境（T005、F003、T109、T108）都有 PyBullet／自寫模型 vs MuJoCo vs 解析的對照：與引擎無關的是 T005 夾持力轉折與 T109 力比（硬接觸）；F003 鬆爪鎖死與「夾住不滑」是 PyBullet 專屬；T108 超越量依接觸模型。

測試：{PYTEST}
"""
(ROOT / "docs/test-reports" / f"{TAG}.md").write_text(md, encoding="utf-8")
print(f"wrote docs/test-reports/{TAG}.md ({len(md)} chars)")
