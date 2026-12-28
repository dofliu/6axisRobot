"""F010 報告全文（由 f010_write_md.py 呼叫）。"""

from __future__ import annotations

import f010_report as F
import f010_write_md as W

from sixaxis import compare as C
from sixaxis import speedaudit as A

KEYS3 = ("pick", "place", "randplace")
GN = {"t207": "原模型", "slow": "手指 ≤ 0.15 m/s", "inertia": "腕部慣量 ＋0.1", "both": "兩者"}


def over_of(M: dict, g: str, t: str, n: str) -> str:
    e = M["summary"][g][t][n]["over"]
    return f"{e['k']}/{e['n']}"


def j4(M: dict, g: str) -> str:
    return "／".join(f"{M['judge'][g]['J4'][t]['ratio_strict']:.2f}" for t in KEYS3)


def explore_table(M: dict) -> str:
    G = M["mechanism"]["groups"]
    rows = ["| 條件 | 超限回合 [Wilson 95 %] | 相對降低 | 峰值中位 [deg/s] | 第一個事件的關節 q4／q5／q6 | 成功率 | 超限即失敗的成功率 |", "|---|---|---:|---:|---|---:|---:|"]
    for g, x in G.items():
        r = M["mechanism"]["reduction"].get(g)
        j = x["first_joint"]
        rows.append(f"| {GN[g]} | {x['over']['k']:,}/{x['over']['n']:,}　{W.r3(x['over'])} | {'—' if r is None else f'{100 * r:.0f} %'} | {x['peak_median']:.0f} | "
                    f"{j['4']}／{j['5']}／{j['6']} | {x['success']['rate']:.3f} | {x['strict']['rate']:.3f} |")
    return W.NL.join(rows)


def explore_models(M: dict) -> str:
    rows = ["| 任務 | 方法 | 超限回合：" + " → ".join(GN[g] for g in GN) + " | 成功率（同順序） | 超限即失敗（同順序） |", "|---|---|---|---|---|"]
    for t in KEYS3:
        for n in (C.TRAD[t], *C.RL_MODELS[t]):
            S = [M["summary"][g][t][n] for g in GN]
            rows.append(f"| {t} | {W.tag(t, n)} | " + " → ".join(str(x["over"]["k"]) for x in S) + " | " + " → ".join(
                f"{x['success']['rate']:.3f}" for x in S) + " | " + " → ".join(f"{x['strict']['rate']:.3f}" for x in S) + " |")
    return W.NL.join(rows)


def j4_table(M: dict) -> str:
    rows = ["| 任務 | 原判定 | 任一子步 | 連續 > 4 ms | > 10 ms | > 20 ms |", "|---|" + "---:|" * 5]
    for t, x in M["j4_sensitivity"].items():
        rows.append(f"| {t} | {M['judge']['t207']['J4'][t]['ratio_orig']:.2f} | " + " | ".join(f"{x[k]:.2f}" for k in F.CRITERIA) + " |")
    return W.NL.join(rows)


def cell_table(M: dict) -> str:
    B = M["bench_cell"]
    ys = sorted({r["y_mm"] for r in B})
    rows = ["| 手指速度上限 | " + " | ".join(f"y = {y:g}" for y in ys) + " |", "|---|" + "---:|" * len(ys)]
    for v in (None, A.V_FINGER):
        r = {x["y_mm"]: x["peak"] for x in B if x["v_max"] == v}
        rows.append(f"| {'無（原模型）' if v is None else f'{v:g} m/s'} | " + " | ".join(f"{'**' if r[y] > 180 else ''}{r[y]:.0f}{'**' if r[y] > 180 else ''}" for y in ys) + " |")
    return W.NL.join(rows)


def texts(M: dict) -> dict:
    """敘述段落；數值全部取自 JSON。"""
    S, J, mech, B = M["summary"], M["judge"]["t207"], M["mechanism"], M["bench"]
    G, red = mech["groups"], mech["reduction"]
    pct = lambda x, d=1: f"{100 * x:.{d}f} %"  # noqa: E731
    rl = W.pooled_first(M, "t207", W.TESTED)
    n_over, view = G["t207"]["over"]["k"], W.control_step_view(M)
    tr = {t: S["t207"][t][C.TRAD[t]] for t in C.TASKS}
    reach = [S["t207"]["reach"][n]["over"]["k"] for n in C.RL_MODELS["reach"]]
    P1, PO = S["t207"]["place"]["sac_place_demo_s1"], S["t207"]["randplace"]["scripted"]
    rc = M["repro_check"]
    allrows = [r for g in M["results"].values() for t in g.values() for v in t.values() for r in v if r["speed"]["over"]]
    ref_first = sum(r["speed"]["events"][0]["ref"] > 180.0 for r in allrows)
    orig = "／".join(f"{J['J4'][t]['ratio_orig']:.2f}" for t in KEYS3)
    y = {n: S["t207"][t][n]["close"]["y_median"] for t, n in (("place", "scripted"), ("place", "sac_place_demo_s1"))}
    ys = S["t207"]["randplace"]["scripted"]["close"]
    j45 = {g: x["first_joint"]["4"] + x["first_joint"]["5"] for g, x in G.items()}
    j6 = {g: x["first_joint"]["6"] for g, x in G.items()}
    b = {(r["v_max"], r["y_mm"]): r["peak"] for r in B["rows"]}
    fj = M["j4_sensitivity"]
    t6 = [S["t602"][t][n] for t in S["t602"] for n in S["t602"][t]]
    t6p, t6r = ([S["t602"][t][n] for n in S["t602"][t]] for t in ("place", "randplace"))
    rng = lambda v, d=3: f"{min(v):.{d}f}–{max(v):.{d}f}"  # noqa: E731
    slow_tr = [S["slow"][t]["scripted"]["over"]["k"] for t in KEYS3]
    ex = {t: [S[g][t][n]["success"]["rate"] for g in ("t207", "inertia")] for t, n in zip(KEYS3, ("sac_pick_s0", "sac_place_demo_s1", "sac_rand_demo_s2"), strict=True)}
    T: dict = {}
    T["headline"] = f"""> **取放任務的 RL 回合幾乎都有關節速度超限；把超限視為失敗，T207 的產能結論改變，其他結論不變。**
>
> * pick／place／randplace 的 {mech['n_models']} 個 RL 模型合併，{n_over:,}/{G['t207']['over']['n']:,} 回合（{pct(G['t207']['over']['rate'])}）超過 180 deg/s；reach 的 RL 為 {sum(reach)}/800。
>   傳統方法多半沒有，但 randplace 的腳本也有 {PO['over']['k']}/200。
> * 「最佳 RL 的有效產能高於傳統」（pick／place／randplace 為 {orig} 倍）在超限視為失敗時變成 {j4(M, 't207')} 倍。
> * 超限是接觸反應，不是策略下達過快的指令。事先寫下的假說「手指高速撞擊是主因」**沒有達到自訂門檻**（手指限速後只減少 {pct(red['slow'], 0)}，門檻 50 %）。
>   看到結果後加做的探索指向另一個因素：模型沒有馬達轉子的反射慣量，腕部過輕；補上約 0.1 kg·m² 後超限減少 {pct(red['inertia'], 0)}。
> * 兩者都是模型與實機不同的地方，因此這些比例**不能當成實機的失敗率**，RL 的產能優勢是否成立要等模型修正後重新評估。"""
    T["repro_note"] = f"""；成敗不同的只有 {sum(v['n'] - v['same_success'] for v in M['repro'].values())} 回合。
不同的回合在全新環境中各以「掛量測器」與「不掛量測器」重跑，{sum(r['meter_identical'] for r in rc)}/{len(rc)} 逐位元相同，所以差異不是量測造成的；
其中 {sum(not r['same_as_audit'] for r in rc)} 回合在全新環境的結果與連續評估時不同，表示這些情境對同一行程先前執行的回合敏感（T207a 每 50 個情境重建環境，本次每 25 個）。"""
    T["ref_note"] = f"""所有條件的 {len(allrows):,} 個超限回合中，第一個事件發生時參考速度超過 180 deg/s 的有 {ref_first} 個：
策略與內環沒有要求超限的速度。表中很大的參考速度是超限之後才出現的——關節被撞開後，夾限 |q_ref − q| ≤ 0.3 rad 把參考值一起拖走。"""
    T["coarse_note"] = f"""事件很短，而且閉合撞擊固定發生在控制步開始後數 ms。place 的 4 個 RL 策略（T207 最佳與 §5.7 的三條鏈）共 {view[0]} 個超限回合，第一事件長度中位數 {view[1]} ms；
若只在每個 50 ms 控制步結束時取樣，只有 {view[2]} 個回合會被看到。F009a 正是這樣取樣，所以它回報的「20 個情境中 0–3 個」是低估。"""
    T["cause_note"] = f"""{mech['n_models']} 個 RL 模型合併的 {rl['n']:,} 個第一事件中，閉合撞擊 {rl['cause'].get('close-impact', 0)} 個、夾爪碰到仍在台面上的物件 {rl['cause'].get('obj-env', 0)} 個、
夾爪碰到台面 {rl['cause'].get('tool-env', 0)} 個、張開時 {rl['cause'].get('open', 0)} 個；{rl['phase'].get('pre', 0)} 個發生在第一次抓住之前。
全部都在關節 4–6（{rl['joint'].get('4', 0)}／{rl['joint'].get('5', 0)}／{rl['joint'].get('6', 0)} 個），沒有一個在關節 1–3；第一事件發生時力矩飽和的有 {rl['sat']} 個。
傳統基準的 {sum(x['over']['k'] for x in tr.values())} 個超限回合全部是閉合撞擊。
超限與任務成敗關係不大：place 最佳模型的成功回合也有 {P1['over_in_success']['k']}/{P1['over_in_success']['n']} 超限，所以只看成功率看不出這個問題。"""
    T["close_note"] = f"""腳本先對準才閉合，偏心量中位數 {y['scripted']:.1f} mm；place 最佳 RL 為 {y['sac_place_demo_s1']:.1f} mm。randplace 的腳本讀取含雜訊的物件位置，
偏心量 p95 達 {ys['y_p95']:.1f} mm，超過 §5.6 試驗台的臨界值，因此也有超限。
偏心量很大的列（數十 mm 以上）是策略在還沒到物件附近時就閉合過夾爪，第一次閉合沒有碰到物件，所以相關係數不能跨模型比較。"""
    T["judge_note"] = """* **J1、J2 維持**：傳統的成功率原本就較高，RL 扣掉的回合又比傳統多，差距只會擴大；reach 沒有夾爪，也沒有任何超限。
* **J3**：只有 reach 與 `sac_place_demo_s1` 還有足夠的共同成功情境，週期仍較短；其餘模型的嚴格成功回合太少，無法判定。
* **J4 改變**：T207c 認為 pick、place 的最佳 RL 產能明顯較高、randplace 略高，嚴格判定下三者都不成立；reach 的產能優勢不變。

因此「成功率、精度、穩健度由傳統方法勝出」與「RL 可用於簡單自由空間動作」不受影響；
**「中等難度取放追求產能時以 RL 為主」這項建議，在夾爪與腕部模型修正、並重新評估之前應暫停引用。**"""
    T["sens_note"] = f"""J4 的有效產能比（最佳 RL／傳統）隨持續時間門檻的變化：

{j4_table(M)}

判定對「多短的超限會觸發停止」很敏感：只計連續超過 10 ms 的超限時，`sac_place_demo_s1` 的成功率為 {M['sensitivity']['t207']['place']['sac_place_demo_s1']['min_ms']['10.0']:.3f}，
place 的產能比回到 {fj['place']['10']:.2f}，pick 與 randplace 仍低於 1（{fj['pick']['10']:.2f}、{fj['randplace']['10']:.2f}）；放寬到 20 ms 時 place 為 {fj['place']['20']:.2f}，另外兩項仍低於 1。
門檻倍率的影響較小：place 最佳 RL 即使放寬到 1.5 倍上限（270 deg/s），成功率也只有 {M['sensitivity']['t207']['place']['sac_place_demo_s1']['alpha']['1.5']:.3f}。"""
    T["bench_note"] = f"""* 原模型的手指以 {B['v_finger']:.1f} m/s 撞擊。偏心 1 mm 以上即超限（{b[None, 1.0]:.0f}–{b[None, 14.0]:.0f} deg/s），對中時只有 {b[None, 0.0]:.0f} deg/s。
  臨界值與步長有關：手指每 2 ms 前進約 6.4 mm，偏心很小時兩指在同一子步接觸，衝量互相抵消。
* 剛體衝量預測：P = 2 m_f v = {B['impulse_Ns']:.2f} N·s，單位衝量使關節 5 產生 {abs(B['unit_impulse_deg_s'][4]):.0f} deg/s，預測 {B['predicted_peak']:.0f} deg/s；
  偏心 1–4 mm 的實測為 {min(b[None, k] for k in (1.0, 2.0, 4.0)):.0f}–{max(b[None, k] for k in (1.0, 2.0, 4.0)):.0f} deg/s，量級一致（沒有擬合參數）。
* 手指 ≤ 0.75 m/s 時所有偏心量都不超限；0.15 m/s 時峰值 ≤ {max(v for (vm, _), v in b.items() if vm == 0.15):.0f} deg/s，最終夾持力不變。

**問題不限於 RL 環境**：工作站（T005 以後的取放、分類、上下料、班次）共用同一個夾爪模型。以 `GraspScene`（1 ms 步長）做同樣試驗，峰值為：

{cell_table(M)}

工作站的物件位置來自相機或已知座標，偏心量通常小於 1 mm，是否實際發生超限沒有在本項量測。"""
    T["slow_note"] = f"""{mech['n_models']} 個 RL 模型合併，超限回合由 {G['t207']['over']['k']:,} 降為 {G['slow']['over']['k']:,}（相對降低 {pct(red['slow'])}），**未達事先訂定的 50 %，假說不成立為主因**。
但它解釋了其中一種：第一個事件在關節 4、5 的回合由 {j45['t207']} 降為 {j45['slow']}，留下的 {j6['slow']} 個都在關節 6。傳統基準的超限則完全消失（{'／'.join(map(str, slow_tr))}）。
RL 的成功率也同時下降，因為策略是在瞬間閉合的夾爪上訓練的，限速屬於訓練分布外。"""
    T["slow_judge_note"] = "反事實條件下 J4 仍然翻轉，所以「手指限速就能恢復 RL 的產能優勢」沒有得到支持；這裡的策略沒有重新訓練，不能推論重新訓練後的結果。"
    T["explore"] = f"""**探索：剩下的關節 6 超限（看到結果後加做，不是事先規劃的檢驗）**

模型中關節 6 的等效慣量只有約 4.7×10⁻⁴ kg·m²（連桿 6、法蘭與夾爪）。計算力矩內環的剛性與慣量成正比，K = M₆₆ ω_n² ≈ 0.29 N·m/rad，
指尖離工具軸約 45 mm，1 N 的摩擦力就有 0.045 N·m，足以讓關節 6 在約 30 ms 內加速到 180 deg/s。
實機的關節另有馬達轉子經減速比放大的慣量 N²J_m，本專案的模型沒有這一項；例如 MuJoCo Menagerie 的
[UR5e 模型](https://github.com/google-deepmind/mujoco_menagerie/blob/main/universal_robots_ur5e/ur5e.xml)每軸另設 armature = 0.1 kg·m²。
為檢查這個因素，在連桿 6 加一片薄圓盤（繞工具軸 0.1、橫向各 0.05 kg·m²；內環用同一個模型），與手指限速做 2×2 比較：

{explore_table(M)}

{explore_models(M)}

* 只加腕部慣量，超限回合就由 {G['t207']['over']['k']:,} 降為 {G['inertia']['over']['k']}（相對降低 {pct(red['inertia'])}），關節 6 先超限的由 {j6['t207']} 降為 {j6['inertia']}；兩者都改為 {G['both']['over']['k']}（{pct(red['both'])}）。
  圓盤的橫向慣量也讓關節 4、5 變重，所以閉合撞擊造成的超限同時減少（{j45['t207']} → {j45['inertia']}）。
* 最佳模型的成功率：pick {ex['pick'][0]:.3f} → {ex['pick'][1]:.3f}、place {ex['place'][0]:.3f} → {ex['place'][1]:.3f} 變動很小，randplace {ex['randplace'][0]:.3f} → {ex['randplace'][1]:.3f} 下降較多；成功回合絕大多數不再超限。
* 以同樣的嚴格判定重算 J4：只加腕部慣量時，pick／place／randplace 為 {j4(M, 'inertia')} 倍；兩者都改時為 {j4(M, 'both')} 倍。
  也就是說 §5.4 的 J4 翻轉與模型的這兩個缺項有關，模型不同，結論就不同。
* 剩下的超限集中在較差的策略：兩者都改之後的 {G['both']['over']['k']} 個中，{S['both']['pick']['sac_pick_s1']['over']['k'] + S['both']['place']['sac_place_demo_s0']['over']['k']} 個來自成功率接近 0 的 `sac_pick_s1` 與 `sac_place_demo_s0`。

這是看到資料後才選的試驗，慣量值取自第三方模型且只試了一個值，只能說明「腕部慣量足以改變結論」，不能當作修正後模型的評估。"""
    T["t602_note"] = f"""訓練步數加倍後沒有看到改善：place 三條鏈的嚴格成功率 {rng([x['strict']['rate'] for x in t6p])}、randplace {rng([x['strict']['rate'] for x in t6r])}，超限回合 {min(x['over']['k'] for x in t6)}–{max(x['over']['k'] for x in t6)}/200。
獎勵與觀測都沒有懲罰或呈現超限，策略沒有理由避開它。"""
    T["fine_note"] = """步長減半後，RL 的超限回合數與峰值中位數相近，結論不依賴 2 ms 步長；pick、place 腳本原有的 1、2 個超限則消失，屬於臨界附近的個案。
這只檢查了積分步長，沒有檢查接觸模型本身：每秒數公尺的撞擊在 PyBullet 與 MuJoCo 的暫態就不同（[T601b1](2026-12-20_T601b1.md)）。"""
    T["limits"] = """* 主要判定是「任一 2 ms 子步超限即失敗」，比實機嚴格或寬鬆都有可能：實機有速度濾波與偵測時間，但也會在超限前就減速。§5.5 顯示 J4 對這個選擇敏感。
* 「閉合撞擊」的歸因用固定的 100 ms 窗與接觸旗標，是分類規則，不是因果證明；因果證據來自受控試驗台與限速反事實。
* 反事實與探索試驗都沒有重新訓練策略，成功率的下降混合了「模型改變」與「訓練分布外」兩種效果。
* 腕部慣量的試驗以剛體圓盤近似轉子反射慣量，會同時提高關節 4、5 的慣量；0.1 kg·m² 取自第三方模型，不是 UR5 的量測值。
* obstplace 的規劃器沒有做反事實；連續路徑製程（T105–T109）與工作站班次沒有稽核。
* 以同一環境得到的其他 RL 結果（T207b、T208b、T208c、T302、T303、T602、F008、F009）都含有同樣的超限，本項沒有逐一重算。"""
    T["conclusion"] = f"""1. **普遍程度與時機**：取放任務的 RL 模型 {n_over:,}/{G['t207']['over']['n']:,} 回合超限，reach 為 0/800；傳統基準只有 randplace 的腳本明顯（{PO['over']['k']}/200）。
   超限集中在腕部關節 4–6，發生在夾爪閉合或碰到物件、台面的瞬間，長度多為數 ms 到數十 ms；內環的參考速度當時都在上限內。
2. **T207 的結論**：成功率排序（J1）與 reach 的結論（J2）維持；取放任務的「最佳 RL 有效產能高於傳統」（J4）在超限視為失敗時不成立
   （{orig} 倍 → {j4(M, 't207')} 倍）。這項翻轉對停止條件敏感：只計連續超過 10 ms 的超限時，place 回到 {fj['place']['10']:.2f} 倍。
3. **原因**：手指沒有速度上限（{B['v_finger']:.1f} m/s 撞擊）解釋了關節 4、5 的超限，但不是主因，事先的假說沒有通過。
   探索試驗顯示腕部慣量的影響更大：補上 0.1 kg·m² 後超限減少 {pct(red['inertia'], 0)}，pick 與 place 的最佳 RL 產能仍高於傳統。
4. **含意**：在模型補上這兩項並重新評估之前，RL 取放的產能優勢既不能引用，也不能說已被推翻。"""
    T["advice"] = """**是否在環境加入關節速度上限：建議先修模型，再加限制。** 參考速度本來就在上限內，直接加上「超限即終止」會讓策略去適應模型的缺陷。建議順序：

1. 補上關節的轉子反射慣量（數值須有 UR5 的來源），並強制手指速度上限；兩者都做成選項，預設關閉時逐位元不變。
2. 用本項的 `SpeedMeter` 重新稽核傳統與 RL，並檢查工作站任務是否也有超限。
3. 仍有超限時，才把超限列為終止條件或獎勵懲罰。

以上列為 ROADMAP 的 **F011**，排在 T602 之前。

**需要 Dof 決定：T602 剩餘的 48 段要不要暫停？** 修正模型後，現有 RL 模型的訓練環境就與新環境不同。
T602 的縮放曲線在舊模型內仍可互相比較，但絕對成功率與產能不能代表修正後的系統。建議先完成 F011，再決定 T602 在舊模型上收尾，或在新模型上以較少的預算點重做；
T603、T604 都要從頭訓練，應直接使用修正後的模型。"""
    return T


def render(M: dict, pytest: str) -> str:
    mech, rep = M["mechanism"], M["repro"]
    n_rep, k_rep = (sum(v[k] for v in rep.values()) for k in ("n", "identical"))
    A_, md = M.get("anim"), []
    e0, e1, e2 = A_["episodes"] if A_ else (None, None, None)
    P = texts(M)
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
PYTHONPATH=. python3 scripts/f010_report.py --repro --explore # 重現差異檢查、腕部慣量探索（約 7 分鐘）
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
6. 看到 1–5 的結果後加做：腕部慣量 × 手指限速的 2×2 探索（§5.6 末）。

**管線檢查**：T207a 的 {n_rep:,} 回合中 {k_rep:,} 回合的成敗、碰撞、週期、精度、能耗、力矩使用率與步數完全相同{P['repro_note']}

## 5. 量化結果

### 5.1 超限的普遍程度

{W.over_table(M, 't207')}

「參考速度」是內環收到的關節速度指令 |Δq_ref|/Δt。{P['ref_note']}

{P['coarse_note']}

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

{P['explore']}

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
動畫（`{A_['name']}`，情境 {A_['seed']}；左：原模型，中：手指 ≤ 0.15 m/s，右：腕部慣量 ＋0.1 kg·m²；閉合前後為 4 ms 間隔的慢動作）：
[MP4](../media/{M['tag']}.mp4)、[GIF](../media/{M['tag']}.gif)

![動畫](../media/{M['tag']}.gif)

選法：三個條件都成功、原模型超限而另外兩個不超限的情境中，原模型峰值最接近「成功且超限回合」中位數者；不代表比例。
原模型在 {ev['t']:.3f} s 由 q{ev['joint']} 先超限，峰值 {e0['peak']:.0f} deg/s、持續 {ev['ms']:.0f} ms，終點誤差 {e0['e_xy_mm']:.1f} mm；
手指限速後峰值 {e1['peak']:.0f} deg/s、終點誤差 {e1['e_xy_mm']:.1f} mm；加腕部慣量後峰值 {e2['peak']:.0f} deg/s、終點誤差 {e2['e_xy_mm']:.1f} mm。

![關鍵畫面](../media/{M['tag']}_key.png)

![關節角、速度、力矩與物件誤差](../media/{M['tag']}_joint_curves.png)
""")
    md.append(f"""
## 7. 測試

`tests/test_speedaudit.py` 9 項：量測只讀（掛載前後逐位元相同、hook 還原）；自由空間的已知初速事件長度與誤差動態解析解一致；接觸旗標；
偏心閉合超限而對中不超限、限速後不超限且夾持力仍為 40 N；加上的腕部慣量同時進入物理與內環；衝量響應與數值 Jacobian 一致；嚴格判定的定義不改寫輸入；
JSON 的彙總與判定可由逐回合資料重算、報告可由 JSON 逐字重建。全套：{pytest}

## 8. 問題與限制

{P['limits']}

## 9. 結論

{P['conclusion']}

## 10. 建議與後續

{P['advice']}
""")
    return "".join(md)
