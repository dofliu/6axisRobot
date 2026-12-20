"""T601b1 報告 md：由 data/<日期>_T601b1.json 與 _media.json 產生 docs/test-reports/<日期>_T601b1.md。
用法：python3 scripts/t601b1_write_md.py 2026-12-20 "<pytest 結果字串>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-12-20"
PYTEST = sys.argv[2] if len(sys.argv) > 2 else "（未填）"
TAG = f"{DATE}_T601b1"
M = json.loads((ROOT / "docs/test-reports/data" / f"{TAG}.json").read_text(encoding="utf-8"))
MD = json.loads((ROOT / "docs/test-reports/data" / f"{TAG}_media.json").read_text(encoding="utf-8"))
S, P = M["summary"], M["params"]
FMIN = P["f_min_static_N"]
MJV = ["pyr", "pyr_ns", "ell", "ell10", "ell_ns", "ell_tc4"]
ENG = ["pb"] + [f"mj:{c}" for c in MJV]
NAME = {"pb": "PB", **{f"mj:{c}": f"MJ {c}" for c in MJV}}


def g(x, n=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "是" if x else "否"
    ax = abs(x)
    if ax != 0 and (ax < 1e-3 or ax >= 1e5):
        return f"{x:.1e}"
    return f"{x:.{n}f}"


def rows(set_, engine, **kw):
    return [r for r in M["rows"] if r["set"] == set_ and r["engine"] == engine
            and all(r.get(k) == v for k, v in kw.items())]


L = []
A = L.append
A("# 2026-12-20 T601b1：夾持接觸的跨引擎比較（T005 夾持力轉折、F003 鬆爪鎖死）")
A("")
A("## 1. 目的")
A("T601 檢查本專案接觸類結論是否依賴 PyBullet。[T601a](2026-12-20_T601a.md) 已證明剛體模型（FK、動力學）在 PyBullet 與 MuJoCo 一致到捨入誤差，"
  "所以本項量到的差異只能來自接觸模型、約束求解與積分。T601b 依 ROADMAP 拆成兩項；本項 T601b1 處理**夾持接觸**的兩個情境：")
A("")
A("* **T005 夾持力轉折**：[T005](2026-11-03_T005.md) 結論「最小夾持力與 Coulomb 解析式一致」（靜態 F_min = mg/(2μ) = 1.226 N、"
  "動態 m(g+a)/(2μ) = 1.68 N），以及「夾得住時不滑（≥ 1.6 N 時 1 s 下滑 < 1e-4 mm）」。")
A("* **F003 鬆爪鎖死**：[F003](2026-12-09_F003.md) 結論「持物轉 |Δψ| > 90° 後指墊留下反向舊接觸點、兩指皆有時鎖死」，F003 推斷這是 PyBullet 持久接觸流形的假象。")
A("")
A("每個情境都做 PyBullet vs MuJoCo vs 解析模型對照，判定哪些結論與引擎無關、哪些需註明。T109 倒角滑入力比與 T108 觸地超越量留給 T601b2。")
A("")
A("## 2. 模型與參數")
A("### 2.1 同一場景、兩個引擎")
A("PyBullet 側就是原 T005/F003 的 `GraspScene`（私有暫存 URDF）。MuJoCo 側是新的 `sixaxis/mjgrasp.py::MJGraspScene`，介面相同，所以兩個引擎執行**同一份指令序列**：")
A("")
A("* `mjgrasp.hold_slip` 就是 `graspsim.static_slip` 的序列；")
A("* `graspsim.run_pick_lift` 直接接受 MuJoCo 場景；")
A("* `mjgrasp.release_seq` 就是 `contactfix.release_trial(fix=False)` 的序列。")
A("")
A("序列等價的證明：在 PyBullet 上，新序列與原函式**逐位元相同**（`tests/test_mjgrasp.py::test_pb_sequences_equal_originals`）。")
A(f"另外，本次 PyBullet 靜態掃描與 T005 JSON 的 10 個數值最大差 {S['static_t005_repro_max_abs_mm']:g} mm（逐位元相同）；"
  f"F003 受控試驗 {S['f003']['pb']['f003_cache_match']['n']} 個同條件試驗與 F003 快取（numpy 2.5.3）的鎖死與反向點數 "
  f"{S['f003']['pb']['f003_cache_match']['same_locked_and_stale']}/{S['f003']['pb']['f003_cache_match']['n']} 相同。")
A("")
A("| 項目 | PyBullet（原 T005/F003） | MuJoCo（`MJGraspScene`） |")
A("|---|---|---|")
A("| 手臂 | URDF；計算力矩 ω_n = 60 rad/s，ID＝`calculateInverseDynamics`（含夾爪、指加速度 0） | MJCF 由 DH 直接產生（T601a）；同一控制律，ID＝`mj_step1` 後的 M(q)[a, 0] + qfrc_bias |")
A("| 夾爪 | 掌 0.45 kg、指 0.05 kg、指墊 20×10×40 mm、開口 80 mm（`gripper.py`） | 同尺寸/質量/慣量（`gripper_tool_xml`） |")
A(f"| 指驅動 | 位置馬達＋力上限 F（接觸後法向力 ≈ F） | `<position>` kp {g(P['kp_finger'], 0)} N/m、kv {g(P['kv_finger'], 0)} N·s/m、forcerange ±F（接觸時飽和於 F） |")
A("| 兩指連動 | GEAR 約束 | 關節等式約束 q_l = q_r |")
A(f"| 摩擦 | 兩體 lateralFriction 乘積：指墊 1.0 × 物件 0.8 = {g(P['mu'], 1)}；frictionAnchor | 兩 geom 取最大值：全部設 {g(P['mu'], 1)}；condim 3（無扭轉/滾動，同 PB） |")
A("| 接觸模型 | 硬約束、序列脈衝 100 次迭代、ERP 修正；持久接觸流形（每對最多 4 點，F003 機制） | 軟約束（Todorov 2014 [@todorov2014convex]），每步由幾何重新產生接觸 |")
A("| 積分 | 1 ms 半隱式歐拉 | 1 ms implicitfast（無阻尼時同 Euler，T601a） |")
A("")
A(f"版本：Python {M['versions']['python']}、numpy {M['versions']['numpy']}、MuJoCo {M['versions']['mujoco']}、pybullet {M['versions']['pybullet']}。")
A("")
A("### 2.2 MuJoCo 接觸變體")
A("MuJoCo 的摩擦有幾個可調設定（MuJoCo 文件 Modeling › Contact、Computation › Constraint model）。本項比較 6 種：")
A("")
A("| 代號 | 摩擦錐 | impratio | noslip 迭代 | solref 時間常數 |")
A("|---|---|---|---|---|")
for c in MJV:
    v = P["contact_variants"][c]
    A(f"| {c} | {v['cone']} | {g(v['impratio'], 0)} | {v['noslip']} | {g(v.get('tc', P['tc0']), 3)} s |")
A("")
A("pyr 是 MuJoCo 預設。impratio 是摩擦相對法向的阻抗比，文件建議抓取時調高。noslip 以無正則化的 PGS 重解摩擦方向。")
A("")
A("### 2.3 解析模型")
A(f"* **Coulomb 夾持**（T005）：兩指對夾，保持需要 2μF ≥ m(g + a)。靜態 F_min = mg/(2μ) = {g(FMIN)} N；"
  f"快速抬升（a_peak = {g(S['dynamic']['pb']['a_peak'], 2)} m/s²）為 {g(S['f_min_dynamic_N'], 2)} N。")
A("* **MuJoCo 軟約束蠕滑**（本項推導，`mjgrasp.py` 檔頭）：")
A("  * MuJoCo 的約束力解 (A + R) f = a_ref − J a₀。摩擦列沒有位置誤差，所以參考加速度只有阻尼項 a_ref = −B·(J v)。")
A("  * 等速滑移的穩態（約束加速度為 0）代入，得每列 R_j f_j = −B_j (J_j v)。")
A("  * 物件以速度 v 鉛直滑移時，鉛直摩擦合力等於物重，所以 **v_creep = m g / Σ_j (B_j/R_j)(u_j·ẑ)²**。")
A("    u_j 是該列的切向方向：橢圓錐為 t_j，金字塔錐為 ±μ t_j。")
A("  * R、B 取自執行中的 `efc_R`、`efc_KBIP`，所以**沒有擬合參數**。式中不含夾持力 F（F 只經由穿透深度改變阻抗、進而改變 R），與 1/impratio 成正比。")
A("  * 金字塔錐的限制：每個接觸的法向力由兩對邊（鉛直對、水平對）分擔。鉛直對的反向邊須保持 > 0 上式才成立；若法向力平分給兩對，"
  f"條件是 F ≥ 2 F_min = {g(2 * FMIN)} N。低於此值反向邊被夾到 0，蠕滑會更大。")
A("* **F003 機制**（[F003](2026-12-09_F003.md) §2.1）：PyBullet 持久流形中未被取代的舊點，法向不隨持物轉動更新。"
  "|Δψ| > 90° 時舊法向朝外，張開被當成穿透而被拉回；兩指皆有這種點即鎖死。MuJoCo 每步重新做碰撞偵測，沒有持久流形，預測不會鎖死。")
A("")
A("## 3. 可重現指令")
A("```bash")
A("python3 -m pip install -r requirements.txt")
A("python3 -m pytest tests/test_mjgrasp.py -q                         # 9 項（約 6 s）")
A(f"PYTHONPATH=. python3 scripts/t601b1_report.py {DATE} --procs 4    # 量測 → JSON＋5 張圖（約 2.5 分鐘）")
A(f"PYTHONPATH=. python3 scripts/t601b1_report.py {DATE} --summary    # 由逐筆資料重算彙總與圖")
A("apt-get install -y libosmesa6                                     # MuJoCo 離屏渲染")
A(f"PYTHONPATH=. python3 scripts/t601b1_media.py {DATE}                # 並排動畫（約 1 分鐘）")
A(f"python3 scripts/t601b1_write_md.py {DATE} \"<pytest 結果>\"")
A("```")
A(f"量測共 {len(M['rows'])} 次執行（{g(M['wall_s'], 1)} s，PyBullet 4 行程平行、MuJoCo 主行程），逐筆結果在 JSON 的 `rows`。")
A("")
A("## 4. 指令序列")
A("* **靜態夾持**（`hold_slip`＝T005 §5.2）：60 N 預夾 0.4 s → 抬 5 cm（0.8 s）→ 0.3 s → 夾持力降到 F → 0.1 s → 靜止 1 s，量物件相對 TCP 的下滑。"
  f"1 s 下滑 > {g(P['drop_mm'], 0)} mm 判為夾不住；轉折力 F* 是細掃（1.200–1.300 N，步長 0.005 N）中「該值與所有更大值都夾得住」的最小 F。")
A("* **快速抬升**（`run_pick_lift`＝T005 §5.3）：開 0.3 s → 閉 F 0.6 s → 0.5 s 五次多項式抬 15 cm → 保持 0.4 s → 放回 → 開 → 退。"
  "T005 判準：保持後物件相對 TCP 位移 < 2 mm 為夾住。")
A("* **標稱取放**（T005 §5.1）：同上，40 N、抬升 1.0 s。")
A("* **鬆爪試驗**（`release_seq`＝F003 受控試驗）：開 → 閉 40 N → 抬 5 cm → 只轉 J6 Δψ → 放回台面 → 0.2 s → 張開 50 N 0.4 s。"
  "張開後平均行程 > 2 mm 判為鎖死。網格：物件 4 種 × Δψ 11 值 × 指墊–物件偏角 {0, 0.8, 1.6}°。")
A("* **閉合暫態**：藍柱（60 mm 面）偏角 0–1.6°，閉合 40 N 0.5 s，量指最大速度與閉合後物件偏航。")
A("")
A("## 5. 量化結果")
A("### 5.1 靜態夾持力轉折（T005 §5.2）")
A("1 s 下滑 [mm]（PB 欄與 T005 報告逐位元相同）：")
A("")
A("| F [N] | " + " | ".join(NAME[e] for e in ENG) + " |")
A("|---" * (len(ENG) + 1) + "|")
for F in P["F_STAT"]:
    A(f"| {g(F, 1)} | " + " | ".join(g(S["static"][e][f"{F:g}"]["slip_mm"], 3) for e in ENG) + " |")
A("")
A(f"轉折力 F*（細掃），解析 {g(FMIN)} N：")
A("")
A("| 引擎 | 第一個夾住的 F [N] | F* [N] | F* 相對解析 | 第一個夾住之後仍掉落的次數 |")
A("|---|---|---|---|---|")
for e in ENG + ["pb_dt0.5ms"]:
    nm = NAME.get(e, "PB 步長 0.5 ms")
    A(f"| {nm} | {g(S['threshold_first_N'][e])} | {g(S['threshold_N'][e])} | {S['threshold_err_pct'][e]:+.1f} % | {S['fine_drops_above_first'][e]} |")
A("")
A(f"* **轉折與 Coulomb 解析一致，與引擎無關**：MuJoCo 6 種設定 F* = {g(S['threshold_N']['mj:ell_tc4'])}–{g(S['threshold_N']['mj:pyr'])} N"
  f"（{S['threshold_err_pct']['mj:ell_tc4']:+.1f}…{S['threshold_err_pct']['mj:pyr']:+.1f} %）；"
  f"PyBullet {g(S['threshold_N']['pb'])} N（{S['threshold_err_pct']['pb']:+.1f} %）、步長 0.5 ms 時 {g(S['threshold_N']['pb_dt0.5ms'])} N。"
  "PyBullet 需要比解析值多約 6 % 的夾持力。")
A(f"  PyBullet 的轉折不是單調的：{g(S['threshold_first_N']['pb'])} N 第一次夾住，之後的細掃點仍有 {S['fine_drops_above_first']['pb']} 次掉落"
  f"（步長 0.5 ms：{g(S['threshold_first_N']['pb_dt0.5ms'])} N 起、{S['fine_drops_above_first']['pb_dt0.5ms']} 次）。"
  "MuJoCo 各設定在第一個夾住點之後全部夾住（0 次）。")
A("* **夾得住之後的行為依賴引擎**：")
A(f"  * PyBullet 在 F ≥ 1.6 N 時 1 s 下滑 ≤ {g(max(S['slip_hold_1s_mm']['pb'].values()), 6)} mm；")
A(f"  * MuJoCo 預設（pyr）在 3 N 時 1 s 仍下滑 {g(S['slip_hold_1s_mm']['mj:pyr']['3'], 2)} mm，ell {g(S['slip_hold_1s_mm']['mj:ell']['3'], 2)}、"
  f"ell10 {g(S['slip_hold_1s_mm']['mj:ell10']['3'], 3)}、ell_tc4 {g(S['slip_hold_1s_mm']['mj:ell_tc4']['3'], 3)} mm；")
A(f"  * 只有 noslip 消除（ell_ns {g(S['slip_hold_1s_mm']['mj:ell_ns']['3'], 4)} mm）。原因見 §5.2。")
A("")
A("### 5.2 MuJoCo 夾得住時的等速蠕滑：實測 vs 預測")
A("末 0.5 s 的下滑速度（mm/s）與 §2.3 的無擬合預測：")
A("")
A("| F [N] | " + " | ".join(f"{c} 實測／預測" for c in ("pyr", "ell", "ell10", "ell_tc4")) + " |")
A("|---" * 5 + "|")
cr = {(c["engine"], c["F"]): c for c in S["creep"]}
for F in P["F_CREEP"]:
    cells = []
    for c in ("pyr", "ell", "ell10", "ell_tc4"):
        x = cr.get((f"mj:{c}", F))
        cells.append(f"{g(x['v_meas'], 3)}／{g(x['v_pred'], 3)}" if x else "—")
    A(f"| {g(F, 2)} | " + " | ".join(cells) + " |")
A("")
E = S["creep_err_max_pct"]
A(f"* 預測誤差（最大）：ell {g(E['ell (all F)'], 2)} %、ell10 {g(E['ell10 (all F)'], 4)} %、ell_tc4 {g(E['ell_tc4 (all F)'])} %、"
  f"pyr（F ≥ 2F_min = {g(2 * FMIN, 2)} N）{g(E['pyr F >= 2 F_min'], 4)} %。")
A(f"  金字塔錐在 F < 2F_min 時誤差達 {g(E['pyr F < 2 F_min'], 1)} %：反向邊被夾到 0，實測比預測大，與 §2.3 的條件一致。")
ed = S["edges"]
A(f"  逐列邊力（pyr）：F = 1.6／2.0／2.4 N 時鉛直對反向邊力最小值 {g(ed['1.6']['vertical_neg_min'], 0)}，水平邊對承擔法向力的 "
  f"{ed['1.6']['horizontal_share'] * 100:.0f}／{ed['2']['horizontal_share'] * 100:.0f}／{ed['2.4']['horizontal_share'] * 100:.0f} %；"
  f"F = 2.5 N 起反向邊 > 0（{g(ed['2.5']['vertical_neg_min'], 4)} N）、水平對恰好 {ed['2.5']['horizontal_share'] * 100:.0f} %。"
  f"邊界落在 2.4–2.5 N 之間，與 2F_min = {g(2 * FMIN, 3)} N 一致。")
ir = S["impratio"]
A(f"* impratio 1→20（ell，F = 3 N）：實測 {g(ir[0]['v_meas'])} → {g(ir[-1]['v_meas'], 4)} mm/s，"
  f"比值 {g(ir[0]['v_meas'] / ir[-1]['v_meas'], 2)}（預測 1/impratio）。")
tc = S["tc"]
A(f"* solref 時間常數 {g(tc[0]['tc'])}–{g(tc[-1]['tc'], 2)} s：實測 {g(tc[0]['v_meas'], 3)}–{g(tc[-1]['v_meas'], 3)} mm/s，"
  f"預測 {g(tc[0]['v_pred'], 3)}–{g(tc[-1]['v_pred'], 3)}。蠕滑不與時間常數成正比，因為穿透深度改變阻抗 I(r)，預測已含此效應。")
dt = {(x["engine"], x["dt"]): x for x in S["dt"]}
A(f"* 步長 1／0.5／0.25 ms：ell {g(dt[('mj:ell', 0.001)]['v_meas'], 4)}／{g(dt[('mj:ell', 0.0005)]['v_meas'], 4)}／{g(dt[('mj:ell', 0.00025)]['v_meas'], 4)}、"
  f"pyr {g(dt[('mj:pyr', 0.001)]['v_meas'], 4)}／{g(dt[('mj:pyr', 0.0005)]['v_meas'], 4)}／{g(dt[('mj:pyr', 0.00025)]['v_meas'], 4)} mm/s。"
  "蠕滑與步長無關，是軟約束模型本身的性質，不是積分誤差。")
ns = S["noslip_v_max_mm_s"]
A(f"* noslip：ell_ns 全部 F 的 |v| ≤ {g(ns['mj:ell_ns'], 4)} mm/s。pyr_ns 只在 F ≥ 2F_min 時消除（{g(ns['mj:pyr_ns'], 4)} mm/s）；"
  f"F = 1.3／2.4 N 仍為 {g(S['pyr_ns_below_2fmin']['1.3'], 2)}／{g(S['pyr_ns_below_2fmin']['2.4'], 2)} mm/s，與 pyr 相同。")
A("")
A("### 5.3 動態快速抬升（T005 §5.3）")
A(f"抬升中最大滑移 [mm]（括號：T005 判準夾住）。解析 m(g+a)/(2μ) = {g(S['f_min_dynamic_N'], 2)} N：")
A("")
A("| F [N] | " + " | ".join(NAME[e] for e in ENG) + " |")
A("|---" * (len(ENG) + 1) + "|")
for i, F in enumerate(P["F_DYN"]):
    A(f"| {g(F, 1)} | " + " | ".join(
        f"{g(S['dynamic'][e]['rows'][i]['slip_mm'], 3)}{'（夾住）' if S['dynamic'][e]['rows'][i]['held'] else ''}" for e in ENG) + " |")
A("")
A("| 引擎 | T005 判準的轉折 | 高力基準滑移 (10 N) [mm] | 超出基準 < 2 mm 的轉折 |")
A("|---|---|---|---|")
for e in ENG:
    d = S["dynamic"][e]
    A(f"| {NAME[e]} | {g(d['F_held_t005'], 1) if d['F_held_t005'] else '10 N 仍未夾住'} | {g(d['baseline_mm'], 3)} | {g(d['F_knee'], 1)} |")
A("")
A("* MuJoCo 橢圓錐家族（ell10、ell_ns、ell_tc4）在 1.6 N 失敗、1.7 N 夾住，轉折包含解析 1.68 N。")
A("  ell 與 pyr 的蠕滑基準在 0.9 s 內已超過 2 mm，所以 T005 判準下永遠「未夾住」；以「超出 10 N 基準」判定，ell 轉折 1.7 N、pyr 2.5 N（金字塔錐在 F < 2F_min 蠕滑較大）。")
pbd = S["dynamic"]["pb"]
fd = S["f_min_dynamic_N"]
f_ok = pbd["F_held_t005"]
f_bad = max(r["F"] for r in pbd["rows"] if not r["held"])
slip_bad = [r["slip_mm"] for r in pbd["rows"] if r["F"] == f_bad][0]
DYN_PCT = f"{(f_bad / fd - 1) * 100:.0f}–{(f_ok / fd - 1) * 100:.0f} %"
A(f"* PyBullet 在細分網格上 {g(f_bad, 1)} N 仍滑 {g(slip_bad, 2)} mm、{g(f_ok, 1)} N 才夾住。")
A(f"  T005 原網格（1.5→2.0）看起來包含 1.68 N，細分後 PyBullet 的動態轉折在 {g(f_bad, 1)}–{g(f_ok, 1)} N，比解析值多 {DYN_PCT}，與靜態多 6 % 同方向。")
A("")
A("### 5.4 標稱取放 40 N（T005 §5.1）")
A("| 引擎 | 物件 | 指行程 [mm]（幾何值） | 抬升滑移 [mm] | T005 夾住 | 釋放漂移 [mm] |")
A("|---|---|---|---|---|---|")
geo = {"cube50": 15.0, "block": 10.0, "cyl": 15.0}
for e in ENG:
    for o in ("cube50", "block", "cyl"):
        x = S["nominal"][e][o]
        A(f"| {NAME[e]} | {o} | {g(x['finger_stroke_mm'][0], 2)}（{g(geo[o], 0)}） | {g(x['slip_lift_mm'], 3)} | {g(x['held'])} | {g(x['release_drift_mm'], 3)} |")
A("")
pen = S["penetration_mm"]
pmin = lambda es: min(min(pen[e].values()) for e in es)  # noqa: E731
pmax = lambda es: max(max(pen[e].values()) for e in es)  # noqa: E731
dflt = ["mj:pyr", "mj:pyr_ns", "mj:ell", "mj:ell10", "mj:ell_ns"]
A(f"* 指行程超出幾何值的部分是穿透量：PyBullet {g(pmin(['pb']), 3)}–{g(pmax(['pb']), 3)} mm；"
  f"MuJoCo 預設 solref 在 40 N 下 {g(pmin(dflt), 1)}–{g(pmax(dflt), 1)} mm（ell_tc4 {g(pmin(['mj:ell_tc4']), 1)}–{g(pmax(['mj:ell_tc4']), 1)} mm）。")
A("  原因是指只有 0.05 kg：軟約束的穿透隨 1/有效質量 × 時間常數² 增加。")
nr = S["nominal_slip_range_mm"]
lo = min(nr[e][0] for e in ("mj:pyr", "mj:ell"))
hi = max(nr[e][1] for e in ("mj:pyr", "mj:ell"))
st = ("mj:ell10", "mj:pyr_ns", "mj:ell_ns", "mj:ell_tc4")
A(f"* T005「三種物件都抓穩」（本次 PyBullet 滑移 ≤ {g(nr['pb'][1] * 1e3, 1)} µm）只在 PyBullet 成立。"
  f"MuJoCo pyr／ell 抬升＋保持 1.4 s 內滑移 {g(lo, 1)}–{g(hi, 1)} mm，不符 T005 的 2 mm 判準。")
dc = S["decomp"]
A(f"* ell10／noslip／tc4 判為夾住，殘餘 {g(min(nr[e][0] for e in st), 2)}–{g(max(nr[e][1] for e in st), 2)} mm。逐軸分解（cube50，抬升＋保持結束時）：")
for e in ("pb", "mj:pyr", "mj:ell_ns", "mj:ell_tc4"):
    x, y, z = dc[e]["dxyz_mm"]
    A(f"  * {NAME[e]}：x {g(x, 3)}、y {g(y, 4)}、z {g(z, 3)} mm；")
A("  鉛直（z）分量是蠕滑。MuJoCo 各設定另有沿指墊寬度（x）方向的水平位移，noslip 也不消除。"
  "可能原因：摩擦列沒有位置項，抬升加速時產生的切向位移不會回復；本項未進一步分解。")
A("")
A("### 5.5 F003 鬆爪鎖死")
f3 = S["f003"]
A("| Δψ | PB 有反向點 | PB 兩指皆有 | PB 鎖死 | PB 拖走 > 1 mm | PB 最大拖走 [mm] | PB 最大法向夾角 | MJ pyr／ell 鎖死 | MJ 最大法向夾角 pyr／ell |")
A("|---|---|---|---|---|---|---|---|---|")
for d in P["DPSI"]:
    k = f"{d:g}"
    b, p, el = f3["pb"]["by_dpsi"][k], f3["mj:pyr"]["by_dpsi"][k], f3["mj:ell"]["by_dpsi"][k]
    A(f"| {d:+g}° | {b['stale']}/{b['n']} | {b['both']} | {b['locked']} | {b['drag_gt1']} | {g(b['max_drag_mm'], 2)} | {g(b['max_angle'], 1)}° "
      f"| {p['locked']}／{el['locked']} | {g(p['max_angle'], 2)}°／{g(el['max_angle'], 2)}° |")
A("")
so = f3["pb"]["stale_only_beyond_90"]
A(f"* **PyBullet 重現 F003 機制**：{f3['pb']['n']} 次中反向點 {f3['pb']['stale']} 次，全部在 |Δψ| > 90°（{so['of_which_beyond_90']}/{so['stale']}）。")
A(f"  鎖死 {f3['pb']['locked']} 次，全部兩指皆有反向點，最小鎖死夾角 {g(f3['pb']['min_locked_angle_deg'], 1)}°；只有一指的 {f3['pb']['one_pad']} 次 0 鎖死。"
  f"未鎖死試驗的最大拖走 {g(f3['pb']['max_drag_mm'], 1)} mm。")
A(f"  鎖死依物件：block60／cube／block40／cyl = {f3['pb']['locked_by_kind']['block60']}／{f3['pb']['locked_by_kind']['cube']}／{f3['pb']['locked_by_kind']['block40']}／{f3['pb']['locked_by_kind']['cyl']}；"
  f"依偏角 0／0.8／1.6° = {f3['pb']['locked_by_yaw']['0']}／{f3['pb']['locked_by_yaw']['0.8']}／{f3['pb']['locked_by_yaw']['1.6']}。")
A(f"* **MuJoCo 不鎖死**：pyr、ell 各 {f3['mj:pyr']['n']} 次，鎖死 {f3['mj:pyr']['locked']}／{f3['mj:ell']['locked']}、反向點 {f3['mj:pyr']['stale']}／{f3['mj:ell']['stale']}。")
A(f"  張開前指墊接觸法向與內面法向的最大夾角 {g(f3['mj:pyr']['max_angle_deg'], 2)}°／{g(f3['mj:ell']['max_angle_deg'], 2)}°（PyBullet 最大 {g(f3['pb']['max_angle_deg'], 1)}°）；"
  f"最大拖走 {g(f3['mj:pyr']['max_drag_mm'], 2)}／{g(f3['mj:ell']['max_drag_mm'], 2)} mm。")
A("  也就是說，MuJoCo 的接觸法向每步跟著表面，持物轉幾度都一樣。")
A("")
cl = S["close"]
A("閉合暫態（藍柱 60 mm 面、40 N）——F003 的前提「指墊–物件偏角被保留」也依賴引擎：")
A("")
A("| 初始偏角 | PB 閉合後偏航 | MJ pyr 閉合後偏航 | MJ ell 閉合後偏航 | PB／MJ pyr 指行程 [mm] |")
A("|---|---|---|---|---|")
for y in ("0", "0.4", "0.8", "1.2", "1.6"):
    A(f"| {y}° | {g(cl['pb'][y]['obj_yaw_deg'], 2)}° | {g(cl['mj:pyr'][y]['obj_yaw_deg'], 2)}° | {g(cl['mj:ell'][y]['obj_yaw_deg'], 2)}° | "
      f"{g(cl['pb'][y]['stroke_mm'], 2)}／{g(cl['mj:pyr'][y]['stroke_mm'], 2)} |")
A("")
A(f"* 兩引擎的指都以 {g(cl['pb']['0']['finger_vmax_m_s'], 1)} m/s 撞上物件（PB 未強制 URDF 的 0.15 m/s 速度上限，MJ 以同樣的力飽和閉合）。"
  f"撞擊瞬間的指行程峰值：PB {g(cl['pb']['0']['stroke_max_mm'], 2)} mm、MJ pyr {g(cl['mj:pyr']['0']['stroke_max_mm'], 1)} mm（靜止後 {g(cl['mj:pyr']['0']['stroke_mm'], 2)} mm）。"
  "MuJoCo 預設軟接觸在 4 m/s 撞擊下，指墊暫時深入物件，峰值接近指行程上限 40 mm，之後才被推回；PyBullet 硬約束只超出約 2 mm。"
  "這個暫態是 1.6° 時藍柱被撞轉的原因。")
A("* PyBullet 閉合後保留初始偏角，這正是 F003 所需「只有一側邊緣穿透」的條件。")
A("* MuJoCo 的多點軟接觸把小偏角壓回約一半（0.8° → 0.40°／0.54°）。1.6° 時撞擊使藍柱轉了約 92°，改以 40 mm 面夾持（行程 21.3 mm）。")
A("  所以 MuJoCo 的 block60 偏角 1.6° 試驗實際上是 40 mm 面夾持，結論不變（0 鎖死）。")
A("")
A("### 5.6 判定：哪些結論與引擎無關")
A("| 結論（來源） | PyBullet | MuJoCo | 解析 | 判定 |")
A("|---|---|---|---|---|")
A(f"| 靜態夾持力轉折＝mg/(2μ)（T005 §5.2） | F* {g(S['threshold_N']['pb'])} N（{S['threshold_err_pct']['pb']:+.1f} %） | 6 種設定 {g(S['threshold_N']['mj:ell_tc4'])}–{g(S['threshold_N']['mj:pyr'])} N | {g(FMIN)} N | **與引擎無關**（PB 偏高約 6 %，報告數字照舊有效） |")
A(f"| 快速抬升轉折含 m(g+a)/(2μ)（T005 §5.3） | {g(f_bad, 1)}–{g(f_ok, 1)} N | 橢圓錐 1.6–1.7 N；pyr 以超出基準判定 2.5 N | {g(S['f_min_dynamic_N'], 2)} N | **需註明**：細分後 PB 轉折高於解析 {DYN_PCT}；T005 的「包含」來自 0.5 N 粗網格 |")
A(f"| 夾得住時不滑（T005 §5.2：≥ 1.6 N 下滑 < 1e-4 mm） | 成立 | 不成立：1.6–3 N 時 1 s 下滑 {g(S['slip_hold_1s_mm']['mj:ell10']['3'], 2)}–{g(S['slip_hold_1s_mm']['mj:pyr']['1.6'], 1)} mm（等速蠕滑）；只有 noslip 消除 | 軟約束式誤差 ≤ {g(E['ell (all F)'], 1)} % | **引擎相依**：PB 的「零滑移」是硬摩擦約束的性質，MuJoCo 預設下夾持物會慢慢滑出 |")
A(f"| 40 N 取放三物件抓穩（T005 §5.1） | 滑移 ≤ {g(nr['pb'][1] * 1e3, 1)} µm、穿透 ≤ {g(pmax(['pb']), 3)} mm | pyr／ell 滑移 {g(lo, 1)}–{g(hi, 1)} mm 不符 2 mm 判準；穿透 {g(pmin(dflt), 1)}–{g(pmax(dflt), 1)} mm | — | **需註明**：定性「抓得住」在調硬的 MuJoCo 設定成立，數值為 PB 專屬 |")
A(f"| 持物轉 >90° 後鬆爪鎖死（F003） | 鎖死 {f3['pb']['locked']}/{f3['pb']['n']}、拖走最大 {g(f3['pb']['max_drag_mm'], 1)} mm | 0/{f3['mj:pyr']['n'] + f3['mj:ell']['n']}、拖走 ≤ {g(max(f3['mj:pyr']['max_drag_mm'], f3['mj:ell']['max_drag_mm']), 2)} mm | 實體夾爪不會 | **PyBullet 假象**（證實 F003 的推斷）；F003 修正只對 PB 必要 |")
A("")
A("## 6. 圖表與動畫")
for nm, cap in (("static", "靜態夾持力掃描與轉折細掃"), ("creep", "MuJoCo 蠕滑：實測 vs 預測、F 與參數掃描"),
                ("dynamic", "快速抬升"), ("f003", "F003 鬆爪：鎖死次數與張開前接觸法向夾角"), ("series", "靜態保持的下滑時間序列")):
    A(f"![{cap}](../media/{TAG}_{nm}.png)")
A("")
A(f"動畫（左 MuJoCo 預設 pyr、右 PyBullet，同一指令序列；下方為量測曲線）：[MP4](../media/{TAG}.mp4)（{g(MD['mp4_MB'], 2)} MB）／[GIF](../media/{TAG}.gif)（{g(MD['gif_MB'], 2)} MB）。")
A(f"* 段 A：夾持力降到 {g(MD['A']['F_N'], 1)} N 靜止 {g(MD['A']['T_hold_s'], 0)} s。MuJoCo 下滑 {g(MD['A']['slip_mm']['mj'], 1)} mm，PyBullet {g(MD['A']['slip_mm']['pb'], 4)} mm。")
A(f"* 段 B：F003 條件轉 180° 後張開。PyBullet 鎖死（反向點 {MD['B']['pb']['n_stale']}、最大夾角 {g(MD['B']['pb']['max_angle_deg'], 1)}°），MuJoCo 正常張開（最大夾角 {g(MD['B']['mj']['max_angle_deg'], 3)}°）。")
A("* 渲染場景（PB 加地面、MJ 加視覺 geom 與不碰撞的地面）只供畫面；MuJoCo 有無渲染的物理逐位元相同，報告數值取自無渲染執行。")
A("")
A(f"![段 A 結束](../media/{TAG}_A_end.png)")
A(f"![段 B 結束](../media/{TAG}_B_end.png)")
A("")
A("## 7. 問題與限制")
A("* MuJoCo 側是「同一場景的另一個實作」，指驅動以 `<position>` 致動器模擬 PB 位置馬達的力飽和。兩者接觸時都施加 F，但自由閉合的暫態不同（§5.5 閉合暫態）。")
A(f"* MuJoCo 結果依接觸設定而變：3 N 時 1 s 下滑 {g(S['slip_hold_1s_mm']['mj:ell10']['3'], 2)}–{g(S['slip_hold_1s_mm']['mj:pyr']['3'], 2)} mm（noslip ≈ 0）、"
  f"40 N 穿透 {g(pmin(['mj:ell_tc4']), 1)}–{g(pmax(dflt), 1)} mm。本報告不宣稱哪個設定「對」，只指出 T005 的數值結論屬於哪個模型。"
  "實體夾爪的微滑由材料與表面決定，需 T609 實機驗證。")
A("* 金字塔錐的蠕滑在 F < 2F_min 時沒有封閉預測（反向邊被夾到 0）。本報告只給出條件與實測。")
A("* 鬆爪試驗只做「放到底」（z_rel = 0）；F003 原網格另有下壓 2 mm 與懸空 30 mm。F003 已說明鎖死與鬆爪高度無關，本項未重做。")
A("* 指以約 4 m/s 撞擊物件（PB 未強制 URDF 速度上限，T005 起即如此），不是實體夾爪的速度。閉合暫態的引擎差異（§5.5：MuJoCo 撞擊時指墊暫時深入物件）受此影響；"
  "穩態的夾持、蠕滑與鬆爪結論不受影響。之後若在 MuJoCo 做取放，應限制閉合速度。")
A("")
A("## 8. 結論")
A("* **與引擎無關**：靜態夾持力轉折與 Coulomb 解析式一致。MuJoCo 6 種接觸設定的誤差都 < 1 %，PyBullet +6 %。T005 的力下限結論在兩個引擎都成立。")
A("* **PyBullet 專屬**：")
A("  * 「夾得住就完全不滑」：MuJoCo 預設以軟約束等速蠕滑，本項推導的 v = m g / Σ(B/R)(u·ẑ)² 無擬合，誤差 < 0.4 %（金字塔錐需 F ≥ 2F_min）；")
A("  * 40 N 下 0.01 mm 的穿透；")
A("  * F003 的鬆爪鎖死與拖走：MuJoCo 0/264 鎖死，證實 F003「PyBullet 持久接觸流形假象」的判斷。")
A(f"* **需註明**：T005 快速抬升「轉折包含解析值」只在粗網格成立。細分後 PyBullet 轉折在 {g(f_bad, 1)}–{g(f_ok, 1)} N，MuJoCo 橢圓錐在 1.6–1.7 N（含 1.68 N）。")
A("* 對後續研究（P2、T609）的含意：")
A("  * 力下限類的結論可跨引擎引用；")
A("  * 滑移量、穿透、鎖死類的結論須標明引擎與接觸設定；")
c25, c10 = cr[("mj:ell", 2.5)], cr[("mj:ell", 10.0)]
A(f"  * 取放類任務若移植到 MuJoCo，持物時間長時需 noslip 或提高 impratio。提高夾持力只能透過穿透深度略降蠕滑"
  f"（§5.2，ell：2.5 → 10 N 由 {g(c25['v_meas'], 2)} 降到 {g(c10['v_meas'], 2)} mm/s），不能消除。")
A("* 下一步：T601b2 力控接觸（T109 倒角滑入力比、T108 觸地超越量）。")
A("")
A(f"測試：{PYTEST}")
A("")
(ROOT / "docs/test-reports" / f"{TAG}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", TAG)
