"""T609 測試報告（JSON → Markdown）；敘述所依據的事實以 assert 檢查。

PYTHONPATH=.:scripts python3 scripts/t609_write_md.py ["<pytest 結果>"]
"""

from __future__ import annotations

import json
import sys

import t609_report as P
from t609_media import NAME

from sixaxis import realrobot as R
from sixaxis import realtwin as T

NL = "\n"
OUT = P.DATA.parent / f"{P.TAG}.md"
ZH = R.VERDICT_ZH


def g(v, n=3):
    return "—" if v is None else "0" if abs(v) < 1e-9 else f"{v:.{n}g}"


def band(b):
    return f"≥ {b[0]:g}" if b[1] is None else f"{b[0]:g}–{b[1]:g}" if b[0] >= 0 else f"{b[0]:g} 到 {b[1]:g}"


def mc_table(M):
    L = ["| 指標 | 容許帶 | 涵蓋率 | 真值＝預期：判一致 | 真值在邊緣：誤判一致／誤判不同（取較大的邊） | 注入偏差（真值） | 判不同 | 區間半寬 |",
         "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in P.MET:
        r = {x["at"]: x for x in M["mc"] if x["metric"] == k}
        e = [x for a, x in r.items() if a.startswith("edge")]
        ed = f"{max(x['agree'] for x in e):.3f}／{max(x['differ'] for x in e):.3f}" if e else "—"
        c, d = r["center"], r["deviation"]
        L.append(f"| {NAME[k]} | {band(M['bands'][k]['band'])} | {c['cover']:.3f} | {c['agree']:.3f} | {ed} | "
                 f"{d['truth']:g} | {d['differ']:.3f} | {c['half_median']:.2g} |")  # fmt: skip
    return NL.join(L)


def design_table(M):
    L = [
        "| 指標 | 調整的次數 | 每個選項：判一致（真值＝預期）／判不同（注入偏差） | 採用 |",
        "|---|---|---|---|",
    ]
    for k in P.DESIGN:
        d = [x for x in M["design"] if x["metric"] == k]
        if not d:
            continue
        t = []
        for o in sorted({x["n_opt"] for x in d}):
            a = {x["at"]: x for x in d if x["n_opt"] == o}
            t.append(f"{o} 次 {a['center']['agree']:.2f}／{a['deviation']['differ']:.2f}")
        L.append(f"| {NAME[k]} | `{d[0]['key']}` | {'；'.join(t)} | {R.N[d[0]['key']]} |")
    return NL.join(L)


def reh_table(M):
    L = [
        "| 指標 | 容許帶 | A 估計 [95 % 區間] | A 真值 | A 判定 | B 估計 [95 % 區間] | B 真值 | B 判定 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in P.MET:
        row = [NAME[k], band(M["bands"][k]["band"])]
        for s in "AB":
            e, c = M["rehearsal"][s]["metrics"][k], M["rehearsal"][f"{s}_check"]
            tv = c["truth"].get(k)
            mark = "" if tv is None or c["in_ci"][k] else "（區間外）"
            row += [f"{g(e['value'])} [{g(e['lo'])}, {g(e['hi'])}]" if e["value"] is not None else "—",
                    f"{g(tv)}{mark}", ZH[e["verdict"]]]  # fmt: skip
        L.append("| " + " | ".join(row) + " |")
    return NL.join(L)


def gate_table(M):
    L = ["| 注入的錯誤 | 程式的訊息（第一則） |", "|---|---|"]
    for x in M["gate"]:
        if x["kind"] == "fault":
            L.append(f"| {x['name']} | {x['errors'][0].replace('|', '／')} |")
    return NL.join(L)


def body(M, tests):
    J, sim = M["criteria"], M["expected"]["sim"]
    A, B = M["rehearsal"]["A"], M["rehearsal"]["B"]
    ok = lambda k: "成立" if J[k]["ok"] else "**不成立**"  # noqa: E731
    k_in, n_in = J["V5"]["in_ci"]
    out = [(s, k) for s in "AB" for k, v in M["rehearsal"][f"{s}_check"]["in_ci"].items() if not v]
    assert sorted(out) == [
        ("A", "abs_rms_mm"),
        ("A", "cycle_err_pct"),
        ("A", "wn"),
        ("B", "cycle_err_pct"),
        ("B", "wn"),
    ]
    wa, wb = T.effective_servo(T.TRUTH_A.wn)[0], T.effective_servo(T.TRUTH_B.wn)[0]
    for an, w in ((A, wa), (B, wb)):
        e = an["metrics"]["wn"]
        assert e["lo"] <= w <= e["hi"]
    assert J["V5"]["A_ok"] and not J["V5"]["B_wrong"] and not J["V5"]["ok"]
    assert all(J[k]["ok"] for k in ("V2", "V3", "V4"))
    blind = [x for x in M["gate"] if x["kind"] == "blind"]
    caught = [x["name"] for x in blind if x["rejected"]]
    assert caught == ["工件質量填錯（2.0 → 1.5 kg）"]
    d24 = [
        x for x in M["design"] if x["metric"] == "place_success" and x["n_opt"] == 24 and x["at"] == "center"
    ][0]
    assert d24["agree"] == 0
    v1 = {x["metric"]: x["cover"] for x in M["mc"] if x["at"] == "center"}
    return f"""# 2027-01-01 T609：實機驗證協定與資料管線

> 狀態：**完成 `[x]`**。協定、現場工具與分析程式已完成，並以合成資料驗證。
> **本報告沒有任何實機資料**；所有「量測」都來自模擬（虛擬實機）或亂數。實機執行需要 Dof 的設備，見協定第 11 節。

## 1. 目的
本專案的結論全部來自模擬。T609 準備好實機對照需要的東西：
1. 實驗協定 [docs/realrobot/PROTOCOL.md](../realrobot/PROTOCOL.md)：設備、安全、步驟、預期值、容許帶與判定規則。
2. 資料管線：產生隨機化計畫 → 檢查資料 → 分析 → 判定「一致／不同／無法判定」。
3. 在拿到實機資料之前，先確認這套分析本身可靠：區間準不準、會不會誤判、需要多少次試驗、錯誤的資料擋不擋得住。

## 2. 模型與參數

### 2.1 實驗內容
共 {M["n_trials"]} 次試驗、12 個指標，分 6 組：E1 精度、E2 伺服、E3 夾持力、E4 取放、E5 時間、E6 失效邊界。
支援 UR5 與 UR5e（DH 參數取自原廠文件）；外部規格與法規共 {len(json.loads((P.ROOT / "docs/realrobot/data/sources.json").read_text(encoding="utf-8"))["sources"])} 筆，逐字原文在 [sources.json](../realrobot/data/sources.json)。

### 2.2 估計式（推導與出處寫在 `sixaxis/realrobot.py` 檔頭）
* 重複精度：ISO 9283 的 RP = l̄ + 3S_l，五個位姿合併，區間用 delta method。
* 絕對精度：量測座標系未知，先做剛體配準（Kabsch）再取殘差 RMS，區間用逐位姿 jackknife。
* 伺服：多正弦激勵的頻率響應，擬合純延遲加二階系統 H = e^(−jωT_d)·ω_n²/(s² + 2ζω_n s + ω_n²)。
* 三種轉折點（夾持力、偏移、延遲）：logistic 迴歸加 Firth 懲罰；成功與失敗完全分開時仍有有限估計。
* κ = 轉折夾持力 ÷ [mg/(2μ)]：摩擦係數與夾持力增益都用現場實測值。
* 時間：UR `movej` 的梯形速度 T = d/v + v/a，擬合 T_實測 = c + βT。

### 2.3 虛擬實機（`sixaxis/realtwin.py`）
* 物理層：依計畫在 PyBullet 逐項執行 E2、E3F、E4、E5、E6Y、E6D，輸出與 UR 官方 `record.py` 相同格式的紀錄檔。
  紀錄含編碼器雜訊 2×10⁻⁵ rad、時間戳抖動 ±5 %、掉包 0.5–1 %。
* E1、斜面摩擦與力校正不是剛體模擬能回答的量，由設定的真值加雜訊產生。
* 演練 A：與模擬一致，只有規格等級的雜訊。演練 B：注入 9 個已知偏差（重複精度變差、DH 誤差、延遲 80 ms、
  頻寬 6 rad/s、實際夾力 70 %、夾持面摩擦為斜面值的 65 %、放置座標偏 1.6 mm、速度 90 %、開口少 4 mm）。

### 2.4 判準（執行 V1–V5 之前提交，commit `7803efd`）
| 判準 | 內容 | 結果 |
|---|---|---|
| V1 | 95 % 區間涵蓋率，12 個指標都 ≥ 0.92 | 最低 {J["V1"]["min_cover"]:.3f}（{NAME[J["V1"]["metric"]]}），{ok("V1")} |
| V2 | 真值在容許帶邊緣時，誤判一致與誤判不同都 ≤ 0.05 | 最高 {J["V2"]["max_wrong"]:.3f}，{ok("V2")} |
| V3 | 真值＝預期時判一致、真值有偏差時判不同，都 ≥ 0.80 | 最低 {J["V3"]["min_agree"]:.3f}、{J["V3"]["min_differ"]:.3f}，{ok("V3")} |
| V4 | 每一種資料錯誤都被拒絕；100 個乾淨 session 沒有誤拒 | {J["V4"]["detected"]}/{J["V4"]["faults"]}、誤拒 {J["V4"]["false_reject"]}/{J["V4"]["clean"]}，{ok("V4")} |
| V5 | 演練 A 全部一致、B 的判定全部正確，且真值有 8 成以上落在區間內 | 判定全對；真值涵蓋 {k_in}/{n_in}，{ok("V5")} |

V5 的判定部分全對，但第三個條件只有 {k_in}/{n_in}（{k_in / n_in:.0%}），依事先的寫法記為不成立，原因見 §5.4。
提交之後改過兩次設定，每次都全部重跑，判準的文字沒有改：
* 命令速度超過或剛好等於協定自己的 250 mm/s 上限 → 關節速度由 0.6 降為 0.3 rad/s、直線速度由 250 降為 200 mm/s，並加上自動檢查。
* 夾持力試驗的工件頂到夾爪掌體 → 提高夾持點（§7）。

## 3. 可重現指令
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:scripts
python3 scripts/t609_report.py --expected     # 模擬預期值（30 s，4 行程）
python3 scripts/t609_report.py --design       # 樣本數（1 分鐘）
python3 scripts/t609_report.py --mc           # V1–V3（約 5 分鐘）
python3 scripts/t609_report.py --gate         # V4（約 1 分鐘）
python3 scripts/t609_report.py --rehearse     # V5（約 2 分鐘）
python3 scripts/t609_report.py --analyse      # 彙總 JSON
python3 scripts/t609_media.py                 # 圖與動畫
python3 scripts/t609_write_md.py              # 本報告
python3 -m pytest tests/test_realrobot.py -q
```
版本：Python 3.13、numpy {M["numpy"]}、pybullet 3.2.7。現場使用的命令見協定第 5、9 節（`scripts/t609_session.py`）。
資料：[2027-01-01_T609.json](data/2027-01-01_T609.json)。

## 4. 指令序列
| 組別 | 每次試驗的動作 |
|---|---|
| E2 | 單軸多正弦命令 25 s（0.2–8 Hz，前 1 s 漸增），記錄命令角與實際角 |
| E1 | `movej` 到 5 個位姿循環 30 次；另 20 個位姿各到 3 次 |
| E5 | `movej(q, a, v)` 一段，以標記暫存器計時；夾持與釋放另外計時 |
| E3 | 斜面測 μ → 力量計校正 → 以「比例 × mg/(2μ̂ĝ)」的命令力閉合 → 1.5 s 抬 50 mm → 保持 |
| E4 | `movel` 下降 → 夾 → `movel` 抬升 → `movej` 搬運 → `movel` 下降 → 放 → `movel` 抬升 → `movej` 返回 |
| E6 | 取料點沿閉合方向偏移後夾取；取放腳本外加命令延遲 |

## 5. 結果

### 5.1 模擬預期值
在協定的條件下重新模擬（無雜訊），兩種機型各跑一次：

| 機型 | κ | 偏移邊界（負／正側）[mm] | 放置誤差平均／最大 [mm] | 成功 | 週期預測誤差最大 [%] |
|---|---|---|---|---|---|
{NL.join(f"| {k} | {s['kappa']:.3f} | {s['jaw_neg_mm']:.3f}／{s['jaw_pos_mm']:.3f} | {s['place_err_mean_mm']:.3f}／{s['place_err_max_mm']:.3f} | {s['place_success'][0]}/{s['place_success'][1]} | {s['cycle_err_pct_max']:.3f} |" for k, s in sim.items())}

* κ 接近 1，與 Coulomb 下限相符；偏移邊界與幾何值 15 mm 差 0.125 mm（掃描間隔 0.25 mm 的中點）。
* 放置誤差與 [T102](2026-11-10_T102.md) 的平均 0.446 mm、最大 0.623 mm 相近。兩次的佈局與動作參數不同，只能說量級一致。

### 5.2 樣本數
{design_table(M)}

* 取放 24 次即使全部成功也判不出「成功率 ≥ 0.9」（{d24["agree"]:.0%}）；至少要 35 次全成功，協定訂 40 次。40 次中失敗 1 次就會變成「無法判定」。
* 夾持力與延遲的次數原訂每個水準 8 次與 20 次，計算後減為 5 次與 10 次，總數由 647 減為 {M["n_trials"]} 次。
* 轉折的寬度（夾持力 4 %、偏移 0.15 mm、延遲 10 ms）是假設值。實機的轉折若更寬，區間會變寬，判定傾向「無法判定」。

### 5.3 區間與判定的可靠度（蒙地卡羅）
{mc_table(M)}

* 涵蓋率最低的是{NAME[J["V1"]["metric"]]}（{J["V1"]["min_cover"]:.3f}，名目 0.95）：3 倍標準差的估計對尾端敏感，150 個距離仍略嫌少。協定判定用的容許帶遠寬於這個差距。
* 轉折類指標的涵蓋率高於 0.95（κ {v1["kappa"]:.3f}、偏移 {v1["jaw_half_mm"]:.3f}），區間偏保守。

### 5.4 端到端物理演練
{reh_table(M)}

* **判定全部正確**：A 的 12 個指標都一致；B 的 9 個注入偏差都判不同，沒有注入的 2 個維持一致，E6D 因 E2 未過關卡而不執行。
* B 同時有「夾爪出力只有 70 %」與「夾持面較滑」兩個原因。分析分得開：力增益 {B["metrics"]["force_gain"]["value"]:.2f}（真值 0.70）、
  κ {B["metrics"]["kappa"]["value"]:.2f}（真值 {M["rehearsal"]["B_check"]["truth"]["kappa"]:.2f}）。
* **真值涵蓋只有 {k_in}/{n_in}**，5 個落在區間外，都不是隨機誤差：
  * 伺服頻寬（A、B）：真值寫的是控制器設定值 60 與 6 rad/s，但虛擬實機以 2 ms 離散執行，理論等效值為 {wa:.1f} 與 {wb:.3f} rad/s，
    兩者都在區間內（A [{A["metrics"]["wn"]["lo"]:.1f}, {A["metrics"]["wn"]["hi"]:.1f}]、B [{B["metrics"]["wn"]["lo"]:.3f}, {B["metrics"]["wn"]["hi"]:.3f}]）。錯的是判準裡的真值。
  * 絕對精度（A）：真值 0，估計 {A["metrics"]["abs_rms_mm"]["value"]:.3f} mm 是量測雜訊本身（每軸 0.05 mm、平均 3 次）。這個指標不會小於儀器雜訊。
  * 週期預測誤差（A、B）：{A["metrics"]["cycle_err_pct"]["value"]:+.2f} % 與 {B["metrics"]["cycle_err_pct"]["value"]:+.2f} %，遠小於 ±3 % 的容許帶；
    每段時間的估計差約 1 ms，紀錄的取樣間隔是 8 ms。B 的其餘差距沒有追到原因。
  * 對實機的意義：自動紀錄的資料隨機誤差很小，95 % 區間會窄到看不見系統誤差。判定要看容許帶，不能看「區間有沒有包含預期值」。

重現檢查：以最終程式重跑兩個演練（各約 50 s），全部指標與本報告逐位元相同。

### 5.5 資料檢查
{J["V4"]["faults"]} 種注入錯誤全部被拒絕，100 個乾淨 session（兩種機型、兩種真值，縮減次數、125 Hz）沒有誤拒：

{gate_table(M)}

* 這些錯誤是先想到才寫檢查，所以 100 % 只代表「已知的錯誤擋得住」，不是對未知錯誤的偵測率。
* 另外試了 4 種事先認為擋不住的錯誤：工件質量填錯會被命令力的檢查發現；**成功／失敗填反一次、E4 的 x 與 y 對調、TCP 偏移差 5 mm 沒有被發現**，協定要求由第二個人核對。

## 6. 圖表與動畫
* 動畫：[MP4](../media/{P.TAG}.mp4)／[GIF](../media/{P.TAG}.gif)。依序為 E1 五個位姿循環、E3F 夾持力 0.9 倍（滑落）與 1.6 倍（夾住）、E6Y 偏移 14 mm（夾起）與 17 mm（壓到工件而停止）。
* 關鍵畫面：[E1](../media/{P.TAG}_key_e1.png)、[E3F](../media/{P.TAG}_key_e3f.png)、[E6Y](../media/{P.TAG}_key_e6y.png)
* [演練 A、B 的判定](../media/{P.TAG}_verdicts.png)、[三種真值下的判定比例](../media/{P.TAG}_power.png)、[樣本數](../media/{P.TAG}_design.png)
* [演練資料的擬合](../media/{P.TAG}_fits.png)、[一次取放的關節角、速度、力矩與追蹤誤差](../media/{P.TAG}_joint_curves.png)

![判定](../media/{P.TAG}_verdicts.png)

## 7. 問題與限制
* **沒有實機驗證**。協定步驟、RTDE 配方與現場工具都沒有在任何硬體或 URSim 上執行過。
* 虛擬實機和分析程式出自同一個人（AI）之手，共同的誤解（例如座標定義）不會在演練中暴露。`load_session` 會用第一筆紀錄比對 FK 與控制器回報的 TCP，相差 10 mm 以上就拒絕。
* 開發中修正的四個問題：
  1. 夾持力水準原本在出發前固定。用合成資料試跑時，實際出力偏低會使全部試驗失敗，轉折點落在測試範圍外，所以改為由現場的 μ 與力增益換算。
  2. 偏移 17 mm 時，模擬會把方塊壓翻 90° 再夾起來，原本算成功；改為下降途中壓到工件（> 5 N）就停止並記為失敗。
  3. `movej` 的 TCP 速度超過協定的 250 mm/s 上限，`movel` 剛好等於上限（§2.4）。
  4. 夾持力試驗原本夾在 100 mm 高鋼塊的中心，頂面穿入夾爪掌體 5 mm，抬升時被推開，看起來像 1.08–1.3 倍下限時滑 3–5 mm。
     看動畫才發現；改為夾在中心上方 20 mm，並以測試檢查掌體接觸力為 0。協定也加了同樣的要求。
* 修正後，夾持力在下限的 1.02–1.08 倍時，離台瞬間仍滑 2–8 mm 後停住，所以成功判準是滑移 < 10 mm。實機是否也有這段滑移未知。
* 協定沒有涵蓋：RL 策略在實機執行、負載與連桿質量失配、長時間運轉、人機協作。
* ISO 9283 依 1990 版公開試閱頁與引用論文整理，正式量測前要以較新的 1998 版全文核對。

## 8. 結論
測試：{tests}

1. 實機驗證需要的協定、工具與分析程式已完成，共 {M["n_trials"]} 次試驗、12 個指標，量測時間估計約 7 小時（未實測）。
2. 以合成資料檢驗，判定在 5 項判準中有 {sum(J[k]["ok"] for k in J)} 項成立；物理演練的判定全部正確（A 12/12、B 11/11，另 1 項依關卡不執行）。
3. V5 不成立的部分是「真值落在 95 % 區間內」只有 {k_in}/{n_in}：3 個是真值或指標的定義問題，2 個是 0.3 % 以下的系統誤差。這說明實機分析必須用容許帶判定。
4. 下一步需要 Dof 決定設備與時段（協定第 11 節）；在那之前不阻擋其他工作。
"""


def main():
    M = json.loads((P.DATA / f"{P.TAG}.json").read_text(encoding="utf-8"))
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        (P.DATA / f"{P.TAG}.json").write_text(
            json.dumps(M, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
    OUT.write_text(body(M, M.get("pytest", "（待填）")), encoding="utf-8")


if __name__ == "__main__":
    main()
