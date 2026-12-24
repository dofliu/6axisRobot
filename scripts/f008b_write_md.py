"""F008b 測試報告（JSON → Markdown）：結論的判定句由資料產生。

PYTHONPATH=.:scripts python3 scripts/f008b_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

from f008_probe import OUT as OUT_A
from f008b_probe import OUT, ROOT, TAG

M = json.loads(OUT.read_text())
FA = json.loads(OUT_A.read_text())
CH, V, J, K, A = M["chains"], M["val"], M["decision"], M["cost"], M["anim"]
P, MEAN = V["pairs"], M["mean"]["D"]
MD = ROOT / "docs" / "test-reports" / f"{TAG}.md"
NL = "\n"
VN = {"start": "續訓前（690 000 步）", "v1_s500": "v1，σ", "v1_s550": "v1，σ'（F008a）", "refill40k_s500": "收集 40k，σ（F008a）",
      "refill40k_s550": "收集 40k，σ'（F008a）", "refill138k_s500": "收集 138k，σ", "refill138k_s550": "收集 138k，σ'"}
YES = {True: "成立", False: "**不成立**"}


def sg(x: float, n: int = 3) -> str:
    return f"{x:+.{n}f}".replace("-", "−")


def pv(p: float) -> str:
    return f"{p:.3g}" if p >= 1e-3 else f"{p:.1e}"


def ci(e: dict) -> str:
    return f"{sg(e['diff'])} [{sg(e['lo'])}, {sg(e['hi'])}]"


def pool(a: str, b: str) -> dict:
    return P[f"{a}->{b}"]["pooled"]


def val_rows() -> str:
    rows = []
    for r, n in VN.items():
        e = [V["rates"][c][r] for c in CH]
        m = V["means"][r]
        rows.append(f"| {n} | " + " | ".join(f"{x['rate']:.3f} [{x['wilson'][0]:.3f}, {x['wilson'][1]:.3f}]" for x in e)
                    + f" | {m['mean']:.3f} ± {m['std']:.3f} |")
    return NL.join(rows)


def pair_rows() -> str:
    rows = []
    for k, v in P.items():
        a, b = (VN[x].replace("（F008a）", "") for x in k.split("->"))
        p, s = v["pooled"], v["seed_diff"]
        rows.append(f"| {a} → {b} | " + " | ".join(sg(v["per_chain"][c]["diff"]) for c in CH) +
                    f" | {ci(p)} | {p['n10']}／{p['n01']} | {pv(p['p'])} | {sg(s['mean'])} [{sg(s['ci'][0])}, {sg(s['ci'][1])}] |")
    return NL.join(rows)


DK = ("v1_s500", "v1_s550", "refill40k_s500", "refill40k_s550", "refill138k_s500", "refill138k_s550", "buf40k_s500", "reset_buf_s500")


def d_rows() -> str:
    rows = [f"| {c} | {r['before'][0]:.2f}／{r['before'][1]:.2f} | " +
            " | ".join(sg((r["D"] | r["D_cited"])[k]) for k in DK) + " |" for c, r in CH.items()]
    return NL.join([*rows, "| **平均** | | " + " | ".join(sg(MEAN[k]) for k in DK) + " |"])


def curve_rows() -> str:
    rows = []
    for c, r in CH.items():
        for n, k in (("v1，σ", "v1_s500"), ("收集 138k，σ", "refill138k_s500"), ("收集 138k，σ'", "refill138k_s550")):
            rows.append(f"| {c} | {n} | " + " | ".join(f"{p['success_rate']:.2f}" for p in r["runs"][k]["curve"]) + " |")
    return NL.join(rows)


def frac_rows() -> str:
    name = {"v1": "v1（清空）", "buf20k": "存檔 20k（QA）", "refill40k／buf40k": "收集 40k／存檔 40k",
            "refill138k／reset_buf": "收集 138k／全緩衝"}
    key = {"v1": ("v1_s500",), "buf20k": ("buf20k_s500",), "refill40k／buf40k": ("refill40k_s500", "buf40k_s500"),
           "refill138k／reset_buf": ("refill138k_s500", "reset_buf_s500")}
    return NL.join(f"| {name[k]} | {v['n']:,d} | {100 * v['start']:.0f} % | {100 * v['mean20k']:.1f} % | "
                   + "／".join(sg(MEAN[x]) for x in key[k]) + " |" for k, v in M["demo_fraction"].items())


def judge_rows() -> str:
    j1, j2, j3 = J["j1_lo"], J["j2_chain"], J["j3_lo"]
    return NL.join([
        f"| J1 沒有下降 | 收集 138k − 續訓前，合併區間下界 ≥ −0.10（兩個 σ） | σ {sg(j1['s500'])}、σ' {sg(j1['s550'])} | {YES[J['J1']]} |",
        f"| J2 優於 v1 | 收集 138k − v1，兩個 σ 平均，3 鏈都 ≥ +0.10 | {'／'.join(sg(x) for x in j2.values())} | {YES[J['J2']]} |",
        f"| J3 筆數有作用 | 收集 138k − 收集 40k，合併區間下界 > 0（兩個 σ） | σ {sg(j3['s500'])}、σ' {sg(j3['s550'])} | {YES[J['J3']]} |",
        f"| J4 與全緩衝相當（粗略） | D(收集 138k) − D(全緩衝)，σ，3 鏈平均 ≥ −0.10 | {sg(M['mean']['vs_full_s500'])} | {YES[J['J4']]} |"])


def verdict() -> str:
    g = [pool(f"v1_{s}", f"refill138k_{s}") for s in ("s500", "s550")]
    b = [pool("start", f"refill138k_{s}") for s in ("s500", "s550")]
    m = [pool(f"refill40k_{s}", f"refill138k_{s}") for s in ("s500", "s550")]
    cand = {"v3r": "v3r（重新收集 138 000 筆，不需入庫）", "v3": "v3（另存最近 40 000 筆轉移，每段 1.83 MB）"}[J["candidate"]]
    d4 = M["mean"]["vs_full_s500"]
    out = [f"1. **比清空緩衝好**：+20 000 步的驗證集成功率比 v1 高 σ {ci(g[0])}、σ' {ci(g[1])}；J2 {YES[J['J2']]}。"]
    if J["J1"]:
        out.append(f"2. **續訓後沒有觀察到超過 0.10 的下降**：與續訓前相差 σ {ci(b[0])}、σ' {ci(b[1])}（J1 成立）。")
    else:
        out.append(f"2. **沒有完全回到續訓前的水準**：與續訓前相差 σ {ci(b[0])}、σ' {ci(b[1])}（J1 不成立，下界須 ≥ −0.10）。")
    n3 = sum(J["j3_lo"][k] > 0 for k in ("s500", "s550"))
    out.append(f"3. **收集筆數由 40 000 增為 138 000 的作用**：σ {ci(m[0])}、σ' {ci(m[1])}；J3 {YES[J['J3']]}"
               + ("。" if J["J3"] else f"（區間下界 > 0 的 σ 有 {n3}/2 個），沒有可重複的改善證據。"))
    full = [r["vs_full_s500"] for r in CH.values()]
    txt = (f"4. **與全緩衝比較**：同 σ 的評估集 D 平均 {sg(MEAN['refill138k_s500'])}，全緩衝 {sg(MEAN['reset_buf_s500'])}，"
           f"逐鏈相差 {'／'.join(sg(x) for x in full)}，平均 {sg(d4)}；J4 {YES[J['J4']]}。")
    if J["J4"]:
        txt += "全緩衝每鏈只有 1 次執行、沒有驗證集資料，這一項不能證明兩者等價。"
    else:
        rep = max(abs(r["D"]["refill138k_s550"] - r["D"]["refill138k_s500"]) for r in CH.values())
        two = (MEAN["refill138k_s500"] + MEAN["refill138k_s550"]) / 2 - MEAN["reset_buf_s500"]
        txt += ("兩者的筆數與示範比例相同、最佳化器同樣重設，只差線上資料的來源，因此結果**不支持「F008a 的不足只是筆數不夠」**；"
                "較可能的原因是收集資料只來自段末的單一策略，缺少上一段逐步變化的策略所留下的資料。此歸因屬暫定："
                f"全緩衝每鏈只有 1 次執行，而收集 138k 只換續訓種子 D 就相差最多 {rep:.3f}，與這個差距同量級"
                f"（收集組改取兩個 σ 平均時，差距為 {sg(two)}）。")
    out.append(txt)
    out.append(f"5. **F008c 的候選協定：{cand}**，依執行前訂定的規則選出。存檔 40 000 筆的依據仍是 QA 每鏈 1 次的執行；這只是整段比較的候選，不是改用的決定；T602 維持 v1。")
    return NL.join(out)


def main(pytest: str) -> str:
    v = M["versions"]
    same = sum(all(r["check_qa_v1"]) for r in CH.values())
    st = sum(V["start_same_as_f008a"].values())
    rep = {k: [(r["D"] | r["D_cited"])[f"{k}_s550"] - (r["D"] | r["D_cited"])[f"{k}_s500"] for r in CH.values()]
           for k in ("v1", "refill138k")}
    nm = {A["runs"][0]: "v1", A["runs"][1]: "收集 138k"}
    ep = "；".join(f"情境 {e['seed']}：{nm[e['run']]} {'成功' if e['success'] else '失敗'}（終點誤差 {e['e_xy_mm']:.1f} mm、"
                  f"{e['steps']} 步、力矩使用率 {e['tau_ratio']:.2f}）" for e in A["episodes"])
    lab = {"s500": "σ", "s550": "σ'"}
    swing = max((max(y) - min(y), f"{c}、{lab[k]}：{min(y):.2f}–{max(y):.2f}") for c, r in CH.items() for k in lab
                for y in [[e["success_rate"] for e in r["runs"][f"refill138k_{k}"]["curve"]]])
    vswing = max(abs(V["rates"][c]["refill138k_s550"]["rate"] - V["rates"][c]["refill138k_s500"]["rate"]) for c in CH)
    seg_min = 138 * K["learn_ms_per_step"] / 60
    return f"""# F008b 修正：T602 段邊界重新收集的筆數（138 000 筆）

日期：2026-12-25（台北 02:37 排程，開發執行）｜相依：F008a｜資料：[data/{TAG}.json](data/{TAG}.json)

## 1. 目的

T602 的分段訓練協定（v1）每段開始都清空回放緩衝，randplace 續訓後成功率因此下降（[QA 2026-12-23](../qa/2026-12-23.md)）。
[F008a](2026-12-24_F008a.md) 測過不需入庫的替代作法：續訓開始時以 checkpoint 的策略重新收集 40 000 筆轉移，只補回部分下降。
QA 保留上一段全部 138 000 筆的「全緩衝」則沒有下降。兩者同時差在**筆數**與**資料來源**（單一策略 vs 一整段逐步變化的策略）。
本項把收集筆數補到 138 000，回答：筆數補足後下降是否消失？能否作為 F008c 整段比較的候選協定？

T602 的訓練維持 v1，本次沒有推進任何 T602 訓練段。

## 2. 模型與參數

* 協定 v3r（`sixaxis/budget.py` 的 `run_session(carry="refill", refill=N)`）：示範 16 000 筆＋以 checkpoint 的隨機性策略收集 ≥ N 筆（整回合、不做梯度更新）→ 訓練。
* 起點、評估與實作同 F008a（`scripts/f008_probe.py` 的 `job`）：git {M['ref']} 的 rand_s0／s1／s2 checkpoint（{M['t0']:,d} 步），續訓 20 000 步，
  評估集 5000–5049 評估 +4／+8／+10／+12／+16／+20 千步。
* 新執行 9 個：收集 138 000 筆 × 3 鏈 × 續訓種子 σ = s + 500 與 σ' = s + 550；v1 × 3 鏈 × σ（F008a 只跑了前 4 000 步，缺驗證集資料）。
* 引用：F008a 的 v1 σ' 與收集 40k（σ、σ'），QA 的存檔 20k／40k 與全緩衝（σ，只有評估集 D）。
* **主要量**：+20 000 步的策略在驗證集 7000–7199（200 情境）的成功率，同情境配對差與 95 % 區間（Agresti & Min 2005）。
  這一步是在選協定，所以沒有使用 T207 的 200 個測試情境。**次要量** D＝6 次續訓後評估平均 − 續訓前最後 2 次評估平均。

### 2.1 批次中的示範比例

SB3 的回放緩衝均勻抽樣。帶入 n 筆線上資料、示範 n_d = 16 000 筆時，續訓第 u 步的示範比例為 n_d/(n_d + n + u)，
在 [0, t] 的時間平均為 (n_d/t)·ln[(n_d + n + t)/(n_d + n)]（對 u 積分；`f008b_probe.demo_fraction`，測試以數值平均與實際緩衝抽樣檢查）：

| 作法 | 帶入筆數 n | 續訓開始時 | 20 000 步平均 | D 平均（σ，評估集） |
|---|---:|---:|---:|---|
{frac_rows()}

重新收集與存檔在同一筆數下的示範比例相同，差別只在線上資料的來源。

### 2.2 判定（執行前訂定，寫在 `scripts/f008b_probe.py` 檔頭並於試驗開始前單獨提交）

| 判定 | 內容 |
|---|---|
| J1 沒有下降 | 驗證集：收集 138k − 續訓前，3 鏈合併的 95 % 區間下界 ≥ −0.10，兩個 σ 都成立 |
| J2 優於 v1 | 驗證集：收集 138k − v1（同 σ），兩個 σ 平均後 3 條鏈都 ≥ +0.10 |
| J3 筆數有作用 | 驗證集：收集 138k − 收集 40k（同 σ），合併區間下界 > 0，兩個 σ 都成立 |
| J4 與全緩衝相當 | 評估集：同 σ 的 D 差，3 鏈平均 ≥ −0.10（粗略，不單獨決定協定） |

候選協定：J1 且 J2 → v3r（138 000 筆）；否則若 J2 且 J3 → v3r（138 000 筆）與 v3（存檔 40 000 筆）取 D(σ) 平均較高者，相差 < 0.05 取 v3；其餘 → v3。

## 3. 可重現指令

```bash
export F008_CACHE=/tmp/f008b_cache
PYTHONPATH=. python3 scripts/f008b_probe.py 4                          # 受控試驗（9 個執行，4 核）
PYTHONPATH=.:scripts python3 scripts/f008b_report.py --eval --media    # 驗證集評估、判定、圖與動畫
PYTHONPATH=.:scripts python3 scripts/f008b_write_md.py                 # 本報告
python3 -m pytest tests/test_budget.py -k "f008b or demo_fraction"
```

環境：{v['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}。

## 4. 執行序列

1. 載入權重 → critic_target ← critic、Adam 動差歸零 → 示範 16 000 筆 → （收集組）收集 138 000 筆 → 訓練 20 000 步。
2. 依序派工：收集 138k（σ'）→ 收集 138k（σ）→ v1（σ），各 3 條鏈。
3. 試驗 wall {M['wall_s'] / 60:.0f} 分鐘、{M['core_s'] / 3600:.2f} 核·時（4 行程平行）。

## 5. 量化結果

### 5.1 跨容器對照

* v1（σ）的 6 次評估（成功率、平均回報、溫度）與 QA 紀錄逐位元相同：{same}/3 條鏈。
* 續訓前的 3 個策略在驗證集 200 情境的逐回合成敗與 F008a 相同：{st}/3。

{"因此 F008a 與 QA 的結果可直接作為同起點、同 σ 的配對對照。" if same == 3 and st == 3 else "**不完全相同，與 F008a／QA 的配對比較只作描述。**"}

### 5.2 判定結果

| 判定 | 門檻 | 結果 | |
|---|---|---|---|
{judge_rows()}

### 5.3 +20 000 步的策略：驗證集 200 情境

| 策略 | rand_s0 | rand_s1 | rand_s2 | 3 鏈平均 ± 標準差 |
|---|---:|---:|---:|---:|
{val_rows()}

腳本基準（`ScriptedRandPlacePolicy`）在同一批情境 {FA['val']['rates']['-']['scripted']['k']}/200（F008a）。

| 比較（A → B） | rand_s0 | rand_s1 | rand_s2 | 合併配對差 [95 %] | A 成 B 敗／A 敗 B 成 | McNemar p | 鏈間平均 [t 95 %，n = 3] |
|---|---:|---:|---:|---|---:|---:|---|
{pair_rows()}

配對差區間只含情境抽樣誤差；鏈間 t 區間含訓練種子差異，n = 3 時很寬。

### 5.4 續訓後的下降 D（評估集）

| 鏈 | 續訓前 2 次 | v1，σ | v1，σ' | 收集 40k，σ | 收集 40k，σ' | 收集 138k，σ | 收集 138k，σ' | 存檔 40k，σ（QA） | 全緩衝，σ（QA） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{d_rows()}

只換續訓種子時 D 的差（rand_s0／s1／s2）：v1 {'／'.join(sg(x) for x in rep['v1'])}，收集 138k {'／'.join(sg(x) for x in rep['refill138k'])}。
收集 138k 與存檔 40k（同 σ）的 D 差為 {'／'.join(sg(r['vs_buf40k_s500']) for r in CH.values())}，平均 {sg(M['mean']['vs_buf40k_s500'])}。

各次評估（50 回合，單次二項標準誤約 0.07）：

| 鏈 | 組別 | +4k | +8k | +10k | +12k | +16k | +20k |
|---|---|---:|---:|---:|---:|---:|---:|
{curve_rows()}

### 5.5 成本

| 項目 | 數值 |
|---|---:|
| 收集筆數（整回合，最少／最多） | {K['refill_n'][0]:,d}／{K['refill_n'][1]:,d} |
| 收集時隨機性策略的回合成功率 | {K['refill_success'][0]:.2f}–{K['refill_success'][1]:.2f} |
| 收集速度（環境步，含策略推論） | {K['refill_ms_per_env_step']:.2f} ms／步 |
| 收集 138 000 筆的時間 | {K['refill138k_s']:.0f} s |
| 訓練速度（含評估） | {K['learn_ms_per_step']:.1f} ms／步（一段 138 000 步約 {seg_min:.0f} 分鐘） |
| 每段增加的時間 | +{100 * K['wall_frac']:.0f} % |
| 每段增加的環境互動 | +{100 * K['env_frac']:.0f} % |
| git 歷史增加 | 0 MB（存檔 40 000 筆：每段 {FA['storage']['tail40k_MB']:.2f} MB） |

**環境互動加倍**：若採用 v3r（138 000 筆），T602 縮放曲線以環境步數為橫軸時，第 1 段之後每段的樣本數是 v1 的 2 倍，
不能與舊模型的步數直接比較；以核·時為橫軸則已含在 wall 內。

## 6. 圖表與動畫

![續訓後的學習曲線](../media/{TAG}_curves.png)

![示範比例與驗證集成功率](../media/{TAG}_effect.png)

動畫（{A['chain']}，左：v1；右：收集 138k；皆為續訓 +20 000 步、σ）：[MP4](../media/{TAG}.mp4)、[GIF](../media/{TAG}.gif)

![動畫](../media/{TAG}.gif)

情境選法：兩者差最大的鏈，驗證集中第一個「v1 敗、收集成」與第一個「v1 成、收集敗」的情境各一（沒有後者則省略），用來展示兩種不一致，不代表比例。{ep}。

![關節角、速度、力矩與物件誤差](../media/{TAG}_joint_curves.png)

## 7. 測試

`tests/test_budget.py` 新增 3 項：示範比例公式（數值平均、實際緩衝抽樣）、判定規則的各分支、報告 JSON 的判定與配對差可由逐情境成敗重算。
全套：{pytest}，`ruff check .` 通過。

## 8. 問題與限制

* 只測 1 個邊界（{M['t0']:,d} 步）、3 條鏈、續訓 20 000 步；整段的效果與恢復步數由 F008c 判定。
* 主要量只取 +20 000 步這一個時間點，而續訓後的策略仍在大幅變動：收集 138k 在同一次執行內，評估集成功率的最大與最小值相差可達 {swing[0]:.2f}
  （{swing[1]}）。只換續訓種子，收集 138k 的驗證集成功率就相差最多 {vswing:.3f}。
* 全緩衝沒有 +20 000 步的策略可在驗證集評估（重現需先重跑整段 138 000 步），因此「相當」只能用評估集的 D、每鏈 1 次執行粗略比較。
* 收集組的兩個 σ 使用同一批收集情境（`refill_seed0(s, k)`），只有探索動作與後續訓練的亂數不同。
* 沒有直接量測 critic 誤差；「示範比例」是理論值，與下降量的關係只有 6 個組別、每鏈 1 次執行，不作因果推論。
* 都是模擬結果；place 沒有觀察到邊界下降，未測。

## 9. 結論

{verdict()}

### 後續

* **T602 第六輪**（下次）：`t602_train.py --save-tail 40000`，維持 v1，結果同時作為 F008c 的起點。
* **F008c**：由 828 000 步起，以上述候選協定訓練一整段（138 000 步 × 3 鏈），與 T602 第七輪的 v1 同一段比較。
  單一時間點與單次執行的變異很大（§8），主要量應取段內多個時間點的驗證集成功率平均，不只看段末。
* **給 Dof**：目前不需要決定；F008c 完成後再提供協定建議。
"""


if __name__ == "__main__":
    MD.write_text(main(sys.argv[1] if len(sys.argv) > 1 else "（未填）"), encoding="utf-8")
    print(MD, len(MD.read_text().splitlines()))
