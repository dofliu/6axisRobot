"""F011a 報告全文（由 f011a_write_md.py 呼叫）；敘述中的數值取自 JSON。"""

from __future__ import annotations

import f011a_report as F
import f011a_write_md as W

from sixaxis import compare as C
from sixaxis import drivetrain as DT

G3 = F.GRASP
BEST = {"pick": "sac_pick_s0", "place": "sac_place_demo_s1", "randplace": "sac_rand_demo_s2"}


def j4(M: dict, g: str, key: str = "ratio_strict") -> str:
    return "／".join(f"{M['judge'][g]['J4'][t][key]:.2f}" for t in G3)


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %"


def joints(v, d: int = 2) -> str:
    return "／".join(f"{x:.{d}f}" for x in v)


def texts(M: dict) -> dict:
    P, K, L = M["pooled"], M["K"], M["sat_limits"]
    full, rot, slow, base = P["full"], P["rotor"], P["slow"], P["t207"]
    R = M["residual"]["full"]
    bm = R["by_model"]
    worst = max(bm, key=bm.get)
    rest_k, rest_n = full["over"]["k"] - bm[worst], full["n"] - 200
    tr = K["K4"]["trad"]
    tr_lo = min(v["lo"] for v in tr.values())
    ch, sat = M["change"], M["saturation"]
    base_sat = sum(sat[f"{t}/{n}"]["base"]["sat"] for t in G3 for n in C.RL_MODELS[t])
    trad_sat = {t: sat[f"{t}/{C.TRAD[t]}"]["full"]["sat"] for t in C.TASKS}
    reach_sat = {n: sat[f"reach/{n}"]["full"]["sat"] for n in C.RL_MODELS["reach"]}
    cells = M["cells"]["summary"]
    k3 = K["K3"]
    cb = {k: max(v["base"]["peak"]) for k, v in cells.items()}
    B = {(x["engine"], x["scale"], x["y_mm"]): x["peak"] for x in M["bench"]["close"]}
    ys = [y for y in F.BENCH_Y if y >= 4.0]
    pk = lambda e, s: [B[e, s, y] for y in ys]  # noqa: E731
    ap = M["bench"]["approx"]["full"]
    dsucc = {t: ch["full"][f"{t}/{BEST[t]}"] for t in G3}
    n_base_cell = sum(len(v["base"]["events"]) for v in cells.values())
    T: dict = {}
    T["headline"] = f"""> **補上文獻值的轉子慣量後，關節超限大多消失；再加上手指速度上限，現有 RL 模型的取放產能優勢就不成立。傳統方法不受影響。**
>
> * 轉子慣量找到兩個可引用的來源，反射到腕部為 {DT.ROTOR_UR5E[4]:.2f}–{DT.ROTOR_UR5[5]:.2f} kg·m²（原模型的腕關節 6 只有 {L['M_jj'][5]:.1e} kg·m²）。
> * 兩個選項都開啟（full）時，取放任務 7 個 RL 模型的超限回合由 {base['over']['k']:,}/{base['n']:,} 降為 {full['over']['k']}/{full['n']:,}（{pct(full['over']['rate'])}），
>   達到事先門檻 10 %，但餘裕很小；其中 {bm[worst]} 個來自成功率為 0 的 `{worst.split('/')[1]}`，其餘 6 個模型合計 {rest_k}/{rest_n:,}。
> * 最佳 RL／傳統的有效產能比（pick／place／randplace，超限即失敗）：只加轉子為 {j4(M, 'rotor')} 倍，與 T207 的 {j4(M, 't207', 'ratio_orig')} 接近；
>   再限制手指速度後降為 {j4(M, 'full')} 倍，原因是成功率下降，不是超限。策略沒有重新訓練，重新訓練後的結論留給 F011b。
> * 新的限制：有轉子慣量時，RL 的指令會使馬達力矩飽和（{full['sat_ep']['k']:,}/{full['n']:,} 回合；原模型 {base_sat}）。腕部過輕的原模型把這個問題蓋住了。
> * 工作站三項任務在原模型上{'沒有任何超限' if n_base_cell == 0 else f'共有 {n_base_cell} 次超限'}，開啟兩個選項後成敗相同、產出合計相同；只有班次的馬達力矩需求在短暫時刻超過額定。"""
    T["gap"] = f"""[F010](2026-12-28_F010.md) 發現取放任務的 RL 回合有 {pct(base['over']['rate'])} 超過關節速度上限 180 deg/s，並指向模型的兩個缺項：
關節只有連桿慣量、沒有馬達轉子的反射慣量，手指沒有速度上限。當時的慣量值 0.1 kg·m² 取自第三方模型，只試了一個值，而且只加在腕部。本項要回答："""
    T["src"] = f"""* **主要參考值**：Raviola 等人 2023 年的 UR5 多體模型（[Robotics 12(3):71](https://doi.org/10.3390/robotics12030071)）。Table 2 給轉子慣量 J_M，Table 3 給諧波減速機波產生器的 J_WG；
  減速比由齒數得 202/(202 − 200) = 101。波產生器與馬達軸同轉，所以 D = N²(J_M + J_WG)。同團隊 2021 年的 UR5 辨識論文（[doi](https://doi.org/10.1007/978-3-030-75259-0_8)）也寫明減速比為 101。
* **交叉核對**：Clochiatti 等人 2024 年對 UR5e 的辨識（[Robotica 42:2430–2452](https://doi.org/10.1017/S0263574724000833)），Table IV 給馬達與減速機慣量，減速比 100。
  機型不同、方法不同（由控制器的目標力矩辨識），腕部的 D 仍只差約 10 %，基座三軸差 14–30 %。
* 三篇的作者、標題、年份、出處都以 Crossref 核對；數值讀自全文 PDF。F010 用的 0.1 kg·m² 約為腕部文獻值的 {0.1 / DT.ROTOR_UR5[5]:.0%}。
* 一份 2020 年的碩士論文（[PDF](https://webthesis.biblio.polito.it/15519/1/tesi.pdf)）把關節 1–3 的 J_M 列為 1.87e−8，與上述來源差 10⁴ 倍，研判是筆誤，未採用。

手指速度上限取 0.15 m/s：Robotiq 的[產品單張](https://blog.robotiq.com/hubfs/Product-sheets/Adaptive%20Grippers/Product-sheet-Adaptive-Grippers-EN.pdf)列出 2F-85 的閉合速度為 20–150 mm/s。
單張沒有說明這是單指速度還是兩指開口的變化率；若是後者，單指只有 0.075 m/s，本項用的是較寬鬆的解讀。"""
    T["model"] = """真實轉子 j 的動能為 ½J(N q̇_j + z_j·ω_(j−1))² = ½D_j(q̇_j + z_j·ω_(j−1)/N)²。N 約 100 時耦合項可忽略，質量矩陣變成 M(q) + diag(D)，與 MuJoCo 的 `armature` 相同。
PyBullet 沒有這個參數，因此分兩部分處理（`sixaxis/drivetrain.py`）：

1. **接觸響應（近似）**：連桿 j 的慣性張量只加關節軸向分量 D_j z_j z_jᵀ，質量矩陣變成 M'(q) = M + Aᵀ diag(D) A，A_ji = z_j·z_i。與精確模型只差非對角的耦合項。
2. **自由運動（精確）**：把馬達力矩 τ 換算成施加於受控體的力矩 τ' = τ + ID_ax(q, q̇, q̈*) − D∘q̈*，q̈* = (M + diag D)⁻¹(τ − h)。
   沒有接觸時，加速度與精確模型完全相同；力矩、能耗、飽和都以馬達力矩計算。

控制器知道自己的馬達慣量（計算力矩加上 D∘q̈，UR 的前饋也含這一項，見 Clochiatti 2024 §3.2）。兩個選項預設關閉，關閉時走原本的程式路徑。

單元測試的檢查結果：軸向張量的封閉式動力學與自寫 RNE 差 < 1e−11 N·m；PyBullet 一步的加速度與獨立計算的精確模型差 < 1e−3 rad/s²
（不做第 2 點的換算時差 > 1 rad/s²）；0.5 s 的力矩驅動軌跡與 MuJoCo 原生 `armature` 差 < 1e−6 rad。"""
    T["approx_note"] = f"""水平方向（夾爪閉合與側向碰撞）的關節速度峰值與精確模型相差約 {100 * abs(1 - ap['x']['peak_ratio'][1]):.0f} % 以內；垂直方向偏低，中位數為精確值的 {ap['z']['peak_ratio'][1]:.2f} 倍，
所以**往下壓的接觸會低估關節速度**。這個誤差遠小於沒有轉子時的誤差：原模型在 TCP 水平方向的可動度是精確模型的 {ap['x']['mobility_none_over_exact'][1]:.0f}–{ap['y']['mobility_none_over_exact'][1]:.0f} 倍。"""
    T["pool_note"] = f"""* **K1 {'成立' if K['K1']['hold'] else '不成立'}**：full 條件下 {full['over']['k']}/{full['n']:,}（{pct(full['over']['rate'])}，Wilson 95 % [{pct(full['over']['lo'])}, {pct(full['over']['hi'])}]），門檻 10 %。
  {'區間上界超過門檻，' if full['over']['hi'] > 0.10 else ''}結果由單一模型主導：`{worst.split('/')[1]}`（成功率 0）占 {bm[worst]} 個，其餘 6 個模型合計 {rest_k}/{rest_n:,}（{pct(rest_k / rest_n)}）。
* **只加轉子**就降到 {rot['over']['k']}/{rot['n']:,}，**只限手指**是 {slow['over']['k']}/{slow['n']:,}（F010）→ 主要作用來自轉子慣量，與 F010 的探索一致。
* 剩下的超限換了機制：第一個事件發生時，{R['sat']}/{R['n']} 個力矩已經飽和，參考速度超過上限的有 {R['ref_over']} 個。
  典型情況是策略把夾爪壓在台面或物件上，力矩飽和，接觸一鬆開關節就被加速。"""
    ef, eb = L["full"], L["base"]
    T["sat_note"] = f"""內環的需求約為 τ ≈ (M_jj + D_j)(ω_n² e + 2ω_n Δq̇)，ω_n = {L['wn']:.0f} rad/s。達到額定力矩的門檻（取物起始姿態，忽略重力與耦合）：

| | 關節 1／2／3 | 關節 4／5／6 |
|---|---|---|
| 位置誤差 e [rad]：原模型 | {joints(eb['e_sat'][:3])} | {joints(eb['e_sat'][3:], 1)} |
| 位置誤差 e [rad]：加上轉子 | {joints(ef['e_sat'][:3])} | {joints(ef['e_sat'][3:])} |
| 速度指令階躍 Δq̇ [rad/s]：原模型 | {joints(eb['du_sat'][:3])} | {joints(eb['du_sat'][3:], 0)} |
| 速度指令階躍 Δq̇ [rad/s]：加上轉子 | {joints(ef['du_sat'][:3])} | {joints(ef['du_sat'][3:])} |

環境允許的位置誤差是 {L['e_max']} rad、關節速度指令上限是 {L['omega_max']} rad/s，每 50 ms 可以任意改變。加上轉子後，兩者都超過飽和門檻：
策略把夾爪壓在表面上、或突然換向時，馬達就會飽和。原模型的腕部幾乎不可能飽和，這個限制因此沒有顯現。
reach 的關節速度模式也一樣（曾飽和的回合 {'、'.join(f'`{n}` {v}/200' for n, v in reach_sat.items())}），但不影響成功率。
傳統方法的指令平滑，曾飽和的回合只有 {'、'.join(f'{t} {v}' for t, v in trad_sat.items())}（各 200 回合）。"""
    T["succ_note"] = f"""* 5 個傳統基準的成功率在 full 都沒有下降（差的 95 % 區間下界最低 {W.sg(tr_lo)}），週期也幾乎不變，{'符合' if K['K4']['trad_hold'] else '不符合'} K4 對傳統基準的要求（≥ −0.05）。
* 最佳 RL 的成功率：pick {W.sg(dsucc['pick']['diff'])}、place {W.sg(dsucc['place']['diff'])}、randplace（`{BEST['randplace']}`）{W.sg(dsucc['randplace']['diff'])}，三者都顯著下降。
  §5.5 把兩個選項分開看。"""
    j = M["judge"]["full"]
    T["judge_note"] = f"""* **J3 現在可以判定**：超限變少後，共同成功的情境都夠多，RL 成功時的週期仍較短（週期比 {min(v['ratio'] for v in j['J3'].values()):.2f}–{max(v['ratio'] for v in j['J3'].values()):.2f}）。
* **J4 不成立，但原因與 F010 不同**：不計超限、只看任務成敗時，產能比也只有 {'／'.join(f"{M['ratio_orig_rule']['full'][t]:.2f}" for t in G3)}。
  也就是說，翻轉來自成功率下降，不是速度上限的判定方式。reach 維持 {j['J4']['reach']['ratio_strict']:.2f} 倍。"""
    T["split"] = split_text(M)
    te = cells["t305b"]["full"]["tau_events"]
    al = {r["seed"]: list(zip(r["alarm_t"], r["alarms"], strict=True)) for r in M["cells"]["rows"] if r["kind"] == "t305b" and r["cond"] == "full"}
    lines = []
    for e in te:
        near = min(al[e["seed"]], key=lambda x: abs(x[0] - e["t"]))
        e["alarm"], e["dt_ms"] = near[1], 1e3 * (e["t"] - near[0])
        lines.append(e)
    fx = {x["fix"]: x for x in M["f003_check"]}
    st = {(x["v"], x["rotor"] is not None, x["clip"]): x for x in M["bench"]["stop"]}
    T["cell_note"] = f"""* **K3a（原模型是否有超限）**：{sum(len(v['base']['seeds']) for v in cells.values())} 個回合都沒有，最大峰值為 {'、'.join(f'{x:.0f}' for x in cb.values())} deg/s（T111、T208a、T305b）。
  工作站的物件位置來自相機或已知座標，閉合時偏心很小，F010 試驗台上的衝擊沒有在這些任務中出現。
* **K3b（開啟選項後是否受影響）**：T111、T208a 不受影響（成敗相同，平均時間變化 {W.sg(100 * k3['t111']['time_change'], 1)} %、{W.sg(100 * k3['t208a']['time_change'], 1)} %）。
  T305b 的產出合計不變（{sum(cells['t305b']['base']['ok'])} → {sum(cells['t305b']['full']['ok'])} 件），但**力矩需求超過額定，依判準記為受影響**。

**力矩需求超過額定的時刻**（工作站控制器沒有力矩夾限，因此這是「需求」）：3 個班次共 {len(te)} 段、合計 {sum(e['ms'] for e in te):.0f} ms。

| 種子 | 時刻 [s] | 關節 | 需求／額定 | 持續 [ms] | 最近的警報（時間差） |
|---:|---:|---:|---:|---:|---|
{W.NL.join(f"| {e['seed']} | {e['t']:.3f} | {e['joint']} | {e['ratio']:.2f} | {e['ms']:.0f} | `{e['alarm']}`（{W.sg(e['dt_ms'], 0)} ms） |" for e in lines)}

{stop_text(te, lines)}
看到結果後加做的受控試驗：TCP 以 v 鉛直下降後下達同樣的停止指令，比較不夾限與夾限在額定力矩時的停止行程：

| v [m/s] | 力矩需求／額定：原模型 | 加上轉子 | 停止行程 [mm]：加上轉子、不夾限 | 夾限在額定 |
|---:|---:|---:|---:|---:|
{W.NL.join(f"| {v:g} | {st[v, False, False]['need']:.2f} | {st[v, True, False]['need']:.2f}（{st[v, True, False]['over_ms']:.0f} ms） | {st[v, True, False]['travel_mm']:.2f} | {st[v, True, True]['travel_mm']:.2f} |" for v in (0.25, 0.5, 0.75))}

夾限後停止行程最多只增加 {max(st[v, True, True]['travel_mm'] - st[v, True, False]['travel_mm'] for v in (0.25, 0.5, 0.75)):.2f} mm，遠小於預觸的 5 mm 餘裕，對 F002 的防護沒有實質影響。失手急停（`lost`）沒有做這個試驗，列入 F012。

**T111 的一個失敗回合**：「只加轉子」的 seed 5 有一個綠色圓柱在放入料箱後被夾爪拖出、掉到地上（full 與原模型都成功，不影響 K3 的判定）。
原因是 [F003](2026-12-09_F003.md) 已知的 PyBullet 過期接觸點：鬆爪時指墊上有法向偏離 {fx[True]['purges'][0]['max_angle_deg']:.0f}° 的舊接觸點。`SortCell` 當初沒有套用 F003 的修正；
套用後同一情境{'成功' if fx[True]['success'] else '仍失敗'}。這是既有缺口，與轉子模型無關，新軌跡只是剛好觸發 → 列為 F012。"""
    T["bench_note"] = f"""* 兩個引擎的絕對值不同（手指以數 m/s 撞擊的暫態本來就依賴接觸模型，見 [T601b1](2026-12-20_T601b1.md)），但**加上轉子後都大幅下降**：
  倍率 1 時，偏心 4–12 mm 的峰值由 PyBullet {min(pk('pb', None)):.0f}–{max(pk('pb', None)):.0f}、MuJoCo {min(pk('mj:ell', None)):.0f}–{max(pk('mj:ell', None)):.0f} deg/s，
  降為 {min(pk('pb', 1.0)):.0f}–{max(pk('pb', 1.0)):.0f} 與 {min(pk('mj:ell', 1.0)):.0f}–{max(pk('mj:ell', 1.0)):.0f} deg/s。
* 倍率 0.1（腕部約 {0.1 * DT.ROTOR_UR5[5]:.3f} kg·m²）時，兩個引擎都已低於 180 deg/s。結論不依賴 PyBullet 的近似方式。
* MuJoCo 使用橢圓錐（`ell`）。金字塔錐（`pyr`）在部分偏心量會讓高速手指穿入物件、最後沒有夾住，數據在 JSON 中，不列入比較。"""
    T["conclusion"] = conclusion(M, worst, rest_k, rest_n)
    return T


def split_text(M: dict) -> str:
    c = M["change"]
    o = M["ratio_orig_rule"]

    def d(g, t):
        return f"{W.sg(c[g][f'{t}/{BEST[t]}']['diff'])}"

    return f"""各條件下成功率（＊＝與原模型的 McNemar p < 0.05，未做多重比較校正）：

{W.change_table(M)}

三個最佳 RL 模型的成功率變化（pick／place／randplace）：只限手指 {'／'.join(d('slow', t) for t in G3)}，只加轉子 {'／'.join(d('rotor', t) for t in G3)}，兩者 {'／'.join(d('full', t) for t in G3)}。
對應的產能比（只看任務成敗）為 {'／'.join(f'{o["slow"][t]:.2f}' for t in G3)}、{'／'.join(f'{o["rotor"][t]:.2f}' for t in G3)}、{'／'.join(f'{o["full"][t]:.2f}' for t in G3)}。"""


def conclusion(M: dict, worst: str, rest_k: int, rest_n: int) -> str:
    P, K, o = M["pooled"], M["K"], M["ratio_orig_rule"]
    full = P["full"]
    return f"""1. **模型缺項有可引用的數值**：UR5 的轉子反射慣量約為基座三軸 {DT.ROTOR_UR5[0]:.1f}、腕部三軸 {DT.ROTOR_UR5[5]:.2f} kg·m²，兩個獨立來源一致到約 10 %（腕部）與 14–30 %（基座）。
2. **F010 的超限主要是模型缺項造成（K1 {'成立，餘裕很小' if K['K1']['hold'] else '不成立'}）**：{P['t207']['over']['k']:,} → {full['over']['k']}/{full['n']:,}。主要作用來自轉子慣量。餘下的集中在成功率為 0 的 `{worst.split('/')[1]}`；
   其他模型合計 {rest_k}/{rest_n:,}，且機制變成力矩飽和後的加速。
3. **T207 的結論（K2）**：成功率排序、reach 的結論、「RL 成功時週期較短」都維持。「最佳 RL 的取放產能高於傳統」**取決於手指速度**：
   只補轉子時產能比為 {'／'.join(f'{o["rotor"][t]:.2f}' for t in G3)}，再限制手指速度後為 {'／'.join(f'{o["full"][t]:.2f}' for t in G3)}（pick／place／randplace，只看任務成敗）。
   實機的手指一定有速度上限，所以**現有 RL 模型的取放產能優勢不能引用**；策略沒有重新訓練，因此也還不能說 RL 做不到。
4. **傳統方法與工作站沒有變差**：5 個傳統基準的成功率都沒有下降；稽核的三項工作站任務（T111、T208a、T305b）在原模型上沒有超限，
   開啟兩個選項後成敗相同、產出合計相同，這三項的既有結論不受影響。例外是班次的力矩需求短暫超過額定（依判準記為受影響），受控試驗顯示夾限後的停止行程幾乎不變。
   力控製程（T107–T109）、銲接與噴塗沒有稽核，不在這個結論之內。
5. **新發現的限制**：在有轉子慣量的手臂上，RL 的速度指令階躍與壓在表面上的位置誤差會使馬達飽和（{full['sat_ep']['k']:,}/{full['n']:,} 回合）。重新訓練前應先限制指令的加速度。"""


ADVICE = """**K4：建議 F011b 採用 full（轉子 × 1＋手指 0.15 m/s）**，兩個條件（K1、傳統基準不退化）都成立。重新訓練前另外建議：

* 對速度指令加上加速度限制，或把位置誤差夾限由 0.3 rad 縮小到飽和門檻以內（關節 1–3 約 0.06–0.09 rad）。否則策略會在飽和狀態下學習，實機無法重現。
* 夾爪閉合需要約 0.1–0.3 s，策略要有足夠的閉合等待時間；示範腳本的等待是 0.3 s，在 full 下成功率仍為 100 %。

**需要 Dof 決定**：

1. **是否以 full 模型進行 F011b**（place 3 種子從頭訓練一段，與舊模型同段比較）？建議採用。
2. **T602 剩餘的 48 段**：建議停在目前的預算點、以現有資料收尾，不再於舊模型上續訓。舊模型上的產能結論已確定不能直接用於實機情境，
   把運算留給新模型較有價值。若選擇在舊模型上完成，縮放曲線仍可在舊模型內部互相比較。

收到指示前，先做不依賴這個決定的 **F012**（`SortCell` 套用 F003 修正、工作站控制器的力矩夾限）。"""


def render(M: dict) -> str:
    T = texts(M)
    A_ = M.get("anim")
    tag = M["tag"]
    if A_:
        b, f = A_["episodes"]
        cap = f"""`{A_['name']}`（{A_['task']}），情境 {A_['seed']}，兩個條件都成功。左為原模型（峰值 {b['peak']:.0f} deg/s，{b['t_success']:.2f} s 完成），右為轉子慣量＋手指限速（峰值 {f['peak']:.0f} deg/s，{f['t_success']:.2f} s 完成，
{f['sat_steps']} 個控制步力矩飽和）。閉合前後以 12.5 倍慢動作播放；橘色長條表示超過關節速度上限或力矩飽和。選法：兩個條件都成功、原模型超限而新模型不超限的情境中，原模型峰值最接近中位數者。"""
    else:
        cap = ""
    return f"""# F011a 模型選項（轉子反射慣量、手指速度上限）與重新稽核

日期：2026-12-29（台北 02:37 排程，開發執行）｜相依：[F010](2026-12-28_F010.md)｜資料：[data/{tag}.json](data/{tag}.json)

{T['headline']}

## 1. 目的

{T['gap']}

1. UR5 的轉子慣量與減速比有沒有可引用的來源？
2. 補上兩個缺項後，超限還剩多少？T207 的結論 J1–J4 是否改變，對慣量值有多敏感？
3. 工作站的任務（T111、T208a、T305b）是否也受影響？

## 2. 模型

### 2.1 數值來源

{T['src']}

{W.rotor_table()}

### 2.2 PyBullet 的實作

{T['model']}

### 2.3 接觸響應的近似誤差

取物工作區內 200 個工具朝下的姿態，TCP 受單位衝量時的關節速度峰值（max_i |Δq̇_i|，Δq̇ = M⁻¹J_vᵀ n̂）與可動度 n̂ᵀJ_v M⁻¹J_vᵀ n̂：

{W.approx_table(M)}

{T['approx_note']}

## 3. 方法

### 3.1 條件

策略與傳統基準都**沒有重新訓練或調整**。原模型與「只限手指」直接引用 F010 的逐回合資料（同一批情境、同一套量測）。

| 條件 | 轉子慣量 | 手指速度上限 | RL／傳統的回合 | 工作站 |
|---|---|---|---|---|
| 原模型 | 無 | 無 | 引用 F010 | ✓ |
| 只限手指 | 無 | 0.15 m/s | 引用 F010 | ✓（T111、T208a） |
| 只加轉子 | 文獻值 × 1 | 無 | pick／place／randplace 10 個方法 × 200 | ✓（T111、T208a） |
| **full（主要）** | 文獻值 × 1 | 0.15 m/s | 5 任務 × 19 方法 × 200 | ✓ |
| 敏感度 | × 0.05、0.2、0.5 | 0.15 m/s | 10 個方法 × 200 | — |

* 情境：T207 的種子 1000–1199，與 F010 相同的 `run_audit_episode`（逐 2 ms 子步）。
* 工作站：T111 分類（5 種子）、T208a 行為樹工作站（5 種子）、T305b 故障班次（每小時 20 次故障、600 s、3 種子），`CellSpeedMeter` 逐 1 ms 子步量測。

### 3.2 事先訂定的判準

寫在 `scripts/f011a_report.py` 檔頭，於正式評估前提交（`9ed49da`）：

* **K1**：full 條件下，pick／place／randplace 的 7 個 RL 模型合併，超限回合 ≤ 10 % → F010 的超限主要是模型缺項造成。
* **K2**：T207 的 J1–J4（定義同 F010，超限即失敗）在 full 是否維持，以及對慣量倍率的敏感度。
* **K3**：工作站在原模型上是否有任何超限（a）；開啟選項後，任一回合成敗改變、平均時間或產出變化 > 5 %、或力矩需求超過額定，即為受影響（b）。
* **K4**：K1 成立，且 5 個傳統基準的成功率差 95 % 區間下界都 ≥ −0.05 → 建議 F011b 採用 full。

評估前以 5 個方法 × 6 個驗證種子做過煙霧測試（確認可執行與估計時間），當時已看到 full 幾乎沒有超限、RL 的力矩多為飽和，因此加入力矩飽和的描述項。

### 3.3 可重現指令

```bash
PYTHONPATH=. python3 scripts/f011a_report.py --rl full rotor s0.05 s0.2 s0.5   # RL 與傳統（3 行程約 45 分鐘，逐塊快取）
PYTHONPATH=. python3 scripts/f011a_report.py --cells                          # 工作站（1 行程約 75 分鐘）
PYTHONPATH=. python3 scripts/f011a_report.py --bench                          # 受控試驗與近似誤差（約 20 秒）
PYTHONPATH=. python3 scripts/f011a_report.py --extra                          # 看到結果後加做：T111 失敗回合的原因
PYTHONPATH=.:scripts python3 scripts/f011a_report.py --analyse                # 彙總與判定
PYTHONPATH=.:scripts python3 scripts/f011a_media.py                           # 圖與動畫
PYTHONPATH=.:scripts python3 scripts/f011a_write_md.py                        # 本報告
python3 -m pytest tests/test_drivetrain.py
```

環境：Python 3.13、numpy {M['numpy']}、torch {M['torch']}、PyBullet 3.2.7、MuJoCo 4.2.0。

## 4. 執行序列

1. 查核文獻數值，實作 `sixaxis/drivetrain.py`，單元測試通過。
2. 受控試驗（偏心閉合 × 轉子倍率 × 兩個引擎）與近似誤差。
3. 提交設計與判準後，執行 RL 與工作站的稽核。
4. 過程中，obstplace 的規劃器在一條新軌跡上拋出例外。原因是 [T110](2026-11-19_T110.md) 的 RRT* 既有缺陷：解的成本剛好等於直線距離（下界）時，Informed 取樣沒有可改善的目標，卻仍從空清單取亂數。
   已修正為直接停止並加上回歸測試。這個情況在修正前一定會拋例外，所以**既有報告的結果不受影響**；評估由快取接續，判準沒有修改。

## 5. 量化結果

### 5.1 超限與力矩飽和（7 個 RL 模型合併，各 200 情境）

{W.pooled_table(M)}

{T['pool_note']}

![敏感度](../media/{tag}_sensitivity.png)

### 5.2 為什麼力矩會飽和

{T['sat_note']}

### 5.3 各方法：原模型 → full

{W.method_table(M)}

{T['succ_note']}

![各方法的峰值](../media/{tag}_methods.png)

### 5.4 T207 的結論（K2，full 條件、超限即失敗）

{W.judge_table(M)}

{T['judge_note']}

### 5.5 兩個選項各自的影響與慣量敏感度

{T['split']}

J1、J3、J4 的判定（超限即失敗；粗體＝產能比大於 1）：

{W.sens_table(M)}

{sens_note(M)}

### 5.6 工作站（K3）

{W.cell_table(M)}

{T['cell_note']}

![工作站](../media/{tag}_cells.png)

### 5.7 受控偏心閉合：與 MuJoCo 的交叉驗證

手臂靜止在取物姿態、只閉合夾爪（手指不限速，衝擊最大），關節速度峰值 [deg/s]；MuJoCo 使用原生 `armature`（精確模型）：

{W.bench_table(M)}

{T['bench_note']}

![受控試驗](../media/{tag}_bench.png)

## 6. 畫面

![動畫](../media/{tag}.gif)

{cap}（[MP4](../media/{tag}.mp4)、[關鍵畫面](../media/{tag}_key.png)）

![關節曲線](../media/{tag}_joint_curves.png)

## 7. 問題與限制

* 接觸響應是近似：垂直方向的關節速度偏低約 {100 * (1 - M['bench']['approx']['full']['z']['peak_ratio'][1]):.0f} %，所以往下壓時的超限可能少算。剩下的超限多發生在壓著台面的時候，這一點對 K1 的邊界結果不利。
* K1 的餘裕很小，而且 7 個模型是固定的一組，比例會隨納入哪些模型而變。
* 策略沒有重新訓練，成功率下降混合了「模型改變」與「訓練分布外」。這裡只能說現有模型不能直接使用。
* 轉子數值取自文獻，沒有本專案自己的實機量測；關節摩擦、諧波減速機的柔度與背隙都沒有納入。
* 手指速度只試了 0.15 m/s 一個值；若規格指的是兩指開口的變化率，單指應為 0.075 m/s，影響會更大。
* 工作站只跑了 13 個原模型回合，沒有超限不代表永遠不會發生。使用力控的製程（T107–T109）與銲接、噴塗沒有稽核。
* RL 環境得到的其他結果（T207b、T208b、T208c、T302、T303、T602、F008、F009）沒有在新模型上重算。

## 8. 結論

{T['conclusion']}

## 9. 建議與下一步

{ADVICE}

測試：{M.get('pytest', '')}
"""


def stop_text(te: list, lines: list) -> str:
    n = sum((e["alarm"] == "pretouch" and -450 < e["dt_ms"] <= 0) or (e["alarm"] == "lost" and abs(e["dt_ms"]) < 5) for e in lines)
    return f"""{n}/{len(te)} 段對應 `pretouch`（[F002](2026-12-08_F002.md) 的預觸停止；警報在停止並退離後約 0.4 s 才記錄）或 `lost`（持握中失手，當下停止），也就是控制器要求立即停止的時候。
停止的減速度需求與 ω_n q̇ 成正比（工作站 ω_n = 60 rad/s），乘上基座三軸約 2 kg·m² 的轉子慣量就超過額定。"""


def sens_note(M: dict) -> str:
    J = {g: M["judge"][g]["J4"] for g in F.SENS}
    r = M["judge"]["rotor"]["J4"]
    rng = "、".join(f"{t} {min(J[g][t]['ratio_strict'] for g in F.SENS):.2f}–{max(J[g][t]['ratio_strict'] for g in F.SENS):.2f}" for t in G3)
    near = max(M["ratio_orig_rule"][g]["place"] for g in F.SENS)
    return f"""* **手指限速之下，四個慣量倍率的產能比都低於 1**（{rng}）。J4 的判定不依賴慣量的確切數值；其中 place 最接近 1，若不計超限、只看任務成敗，最高為 {near:.2f}，與傳統相當。
* **只加轉子、不限手指時**，產能比為 {'／'.join(f"{r[t]['ratio_strict']:.2f}" for t in G3)}，超限視為失敗也仍高於 1。
  F010 看到的「超限使產能優勢消失」由轉子慣量解決；現在的障礙是手指閉合變慢；可能的原因是策略在瞬間閉合的夾爪上訓練，閉合變慢屬於訓練分布外（本項沒有拆解失敗型態）。
* 超限回合在倍率 0.5 就降到與倍率 1 相同的水準（{M['pooled']['s0.5']['over']['k']} 與 {M['pooled']['full']['over']['k']}），倍率 0.05 仍有 {M['pooled']['s0.05']['over']['k']} 個；力矩飽和則隨慣量持續增加（{'、'.join(f"{M['pooled'][g]['sat_ep']['k']}" for g in F.SENS)} 個回合）。"""
