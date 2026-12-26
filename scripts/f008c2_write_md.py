"""F008c2 測試報告（JSON → Markdown）：協定 v3 與 v1 三條鏈的整段配對比較、W1／W3 判定與給 Dof 的建議。

表格沿用 f008c_write_md（同一份 JSON 結構）；判定句與建議由 `f008c_segment.decide` 的結果產生。
PYTHONPATH=.:scripts python3 scripts/f008c2_write_md.py <日期>_F008c2 "<pytest 結果>"
"""

from __future__ import annotations

import sys

import f008c_segment as F
import f008c_write_md as W
import numpy as np

CH = list(F.CHAINS)
YN = {True: "成立", False: "**不成立**"}


def segment_rows(M: dict) -> str:
    C = M["compare"]
    A = C["A"]
    rows = [f"| {c} | {A['v3'][c]:.3f} | {A['v1'][c]:.3f} | {W.ci(C['segment']['per_chain'][c])} | "
            f"{W.V['v3'][c][W.END]['rate']:.3f} | {W.V['v1'][c][W.END]['rate']:.3f} | {W.sg(C['end']['per_chain'][c])} |" for c in CH]
    m = {g: np.mean(list(A[g].values())) for g in A}
    e = {g: np.mean([W.V[g][c][W.END]["rate"] for c in CH]) for g in A}
    rows.append(f"| **3 鏈合併** | **{m['v3']:.3f}** | **{m['v1']:.3f}** | **{W.ci(C['segment']['pooled'])}** | {e['v3']:.3f} | {e['v1']:.3f} | "
                f"**{W.ci(C['end']['pooled'])}** |")
    return W.NL.join(rows)


def point_rows(M: dict) -> str:
    """3 鏈平均的逐時間點差（只描述）。"""
    r = {t: [W.V["v3"][c][str(t)]["rate"] - W.V["v1"][c][str(t)]["rate"] for c in CH] for t in (*F.POINTS, F.T1)}
    return W.NL.join(["| 步數 | " + " | ".join(f"{t // 1000}k" for t in r) + " |", "|---|" + "---:|" * len(r),
                      "| 3 鏈平均差 | " + " | ".join(W.sg(np.mean(x)) for x in r.values()) + " |",
                      "| 差 > 0 的鏈數 | " + " | ".join(str(sum(v > 0 for v in x)) for x in r.values()) + " |"])


def gate_rows(M: dict) -> str:
    C, D = M["compare"], M["decision"]
    s, p = C["segment"], D["W1_parts"]
    per = "／".join(W.sg(s["per_chain"][c]["diff"]) for c in CH)
    return W.NL.join([
        f"| W1a | A(v3) − A(v1) 的 3 鏈平均 ≥ +0.05 | {W.sg(s['seed_diff']['mean'])} | {YN[p['mean']]} |",
        f"| W1b | 3 條鏈都 > 0 | {per} | {YN[p['all_chains']]} |",
        f"| W1c | 情境群集 95 % 區間下界 > 0 | {W.sg(s['pooled']['lo'])} | {YN[p['ci']]} |",
        f"| W3 | 段末 v3 − v1 的 95 % 區間下界 ≥ −0.10 | {W.sg(C['end']['pooled']['lo'])} | {YN[D['W3']]} |"])


def advice(M: dict) -> tuple[str, str]:
    """(判定句, 給 Dof 的建議)。"""
    D, C = M["decision"], M["compare"]
    rem = M["remaining_rand"]
    mb = np.mean([W.T["v3"][c]["session"]["tail_saved"]["bytes"] for c in CH]) * rem / 1e6
    if D["recommend"] == "v3":
        return ("**W1 與 W3 都成立 → 依事先規則，建議 T602 的 randplace 改用 v3。**",
                f"""* **需要 Dof 決定：randplace 剩餘的 {rem} 段是否改用協定 v3？** 建議改用。收到指示前 T602 維持 v1。
  * 改用：由 `models/f008c/` 的 {F.T1:,d} 步接續（不必重訓），repo 約多 {mb:.0f} MB；place 沒有觀察到段邊界下降（[T602 第六輪](2026-12-25_T602_r6.md)），維持 v1。
    （2026-12-27 更正：第六輪當時只有 112,000 步的 3 個邊界、續訓前成功率都低於 0.5；之後續訓前成功率高的 place 邊界也出現下降，
    見 [T602 第八輪](2026-12-27_T602_r8.md) §5.3.1 與 §8。本報告的比較只測 randplace，不能據此認定 place 維持 v1 沒有代價。）
    代價是 randplace 的縮放曲線由兩段協定組成（{F.T0:,d} 步以前為 v1），1×／2× 與 4×／8× 的比較須註明。
  * 不改用：整條曲線同一協定，但 4×／8× 的結果會包含每段重新補回緩衝的損失，低估連續訓練。""")
    why = "、".join(k for k, ok in (("W1", D["W1"]), ("W3", D["W3"])) if not ok)
    return (f"**{why} 不成立 → 依事先規則，建議維持 v1，F008 結案。**",
            f"""* **不需要 Dof 決定**：T602 維持 v1。`models/f008c/` 與 `models/t602/*_tail.xz` 不再需要，可由工作樹移除。
  * 縮放曲線的結論須註明只適用於「每段開始清空回放緩衝」的分段訓練（段內平均差 {W.ci(C['segment']['pooled'])}）。""")


def main(tag: str, tests: str) -> str:
    M = W.load(tag)
    V, C, T, v = W.V, W.C, W.T, M["versions"]
    if C["chains_both"] != CH or M["decision"]["pending"]:
        raise RuntimeError("兩組未齊全，不可產生判定報告")
    s, end, dip = C["segment"], C["end"]["pooled"], C["dip"]
    sd = s["seed_diff"]
    verdict, todo = advice(M)
    new = [T["v1"][c]["session"] for c in CH[1:]]
    ev = {c: T["v3"][c]["mean"] - T["v1"][c]["mean"] for c in CH}
    rec = {g: "／".join(f"{T[g][c]['boundary']['recover_dt']:,d}" if T[g][c]["boundary"]["recover_dt"] is not None else "未恢復" for c in CH)
           for g in ("v3", "v1")}
    e0 = {g: W.pooled_end_vs_start(CH, g) for g in ("v3", "v1")}
    acc = {g: np.mean([V[g][c][W.END]["acc_mm"] for c in CH]) for g in ("v3", "v1")}
    cyc = {g: np.mean([V[g][c][W.END]["t_cycle"] for c in CH]) for g in ("v3", "v1")}
    lo, hi = sd["ci"]
    pt = {t: np.mean([V["v3"][c][str(t)]["rate"] - V["v1"][c][str(t)]["rate"] for c in CH]) for t in F.POINTS}
    seg_t = "不含 0" if lo > 0 or hi < 0 else "含 0"
    n_ep = 200 * (2 + 2 * 8)
    tb = [T["v3"][c]["session"]["tail_saved"]["bytes"] / 1e6 for c in CH]
    base = M["merged"]
    return f"""# F008c2 修正：協定 v3 與 v1 的整段比較與協定建議

日期：{tag[:10]}（台北 14:37 排程，開發執行）｜相依：[F008c1](2026-12-26_F008c1.md)、T602 第七輪的 v1 訓練段｜資料：[data/{tag}.json](data/{tag}.json)

> {verdict}

## 1. 目的

T602 的分段訓練協定 v1 每段開始清空回放緩衝，randplace 續訓後成功率下降（[QA 2026-12-23](../qa/2026-12-23.md)）。
候選協定 v3 另存每段最近 40 000 筆線上轉移，下一段開始時接回。
[F008c1](2026-12-26_F008c1.md) 已訓練 v3 三條鏈與 v1 rand_s0；本項補上 v1 的 rand_s1、rand_s2，完成三條鏈的配對比較，
依訓練前訂定的門檻決定是否建議改用 v3。

## 2. 模型與參數

設計、起點（git {F.REF}，828 000 步）、續訓種子 σ = s + 600 與驗證集都與 F008c1 相同，兩組只差是否接回 40 000 筆轉移。
主要量 A＝840 000 到 960 000 步共 7 個策略在驗證集 7000–7199（200 情境）的平均成功率。
同一情境在 7 個時間點重複評估，成敗彼此相關，故區間以情境為群集（`stats.cluster_diff_ci`）。

判定門檻寫在 `scripts/f008c_segment.py` 檔頭，於 F008c1 訓練前單獨提交，本次沒有修改：

* W1 整段較高：A(v3) − A(v1) 的 3 鏈平均 ≥ +0.05、3 條鏈都 > 0、情境群集 95 % 區間下界 > 0。
* W3 段末不較差：966 000 步的 v3 − v1，600 對配對差的 95 % 區間下界 ≥ −0.10。
* W1 且 W3 才建議改用 v3；否則維持 v1。

## 3. 可重現指令

```bash
export F008C_CACHE=/tmp/f008c_cache
PYTHONPATH=. python3 scripts/t602_train.py rand_s1 rand_s2 place_s0 place_s1 --snap-dir $F008C_CACHE/v1   # T602 第七輪（重跑須先還原起點的檔案）
PYTHONPATH=.:scripts python3 scripts/f008c_segment.py --eval --tag {tag} --pairs v1:rand_s1,v1:rand_s2 --merge {base['tag']}
PYTHONPATH=.:scripts python3 scripts/f008c_media.py --tag {tag}
PYTHONPATH=.:scripts python3 scripts/f008c2_write_md.py {tag}
python3 -m pytest tests/test_budget.py -k "f008c"
```

環境：{v['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}（與 F008c1 相同）。

## 4. 執行序列

1. T602 第七輪：rand_s1、rand_s2 的第 6 段（828 000 → 966 000 步）與 place_s0、place_s1 的第 2 段平行訓練。
   randplace 兩段各 {new[0]['wall_s'] / 60:.1f}、{new[1]['wall_s'] / 60:.1f} 分鐘（每步 {new[0]['step_ms']:.1f}、{new[1]['step_ms']:.1f} ms）；段長是協定的一部分，不切段。
2. 驗證集評估：起點 2 個策略＋2 段 × 8 個快照，各 200 情境，共 {n_ep:,d} 回合。
3. 併入 F008c1 的逐情境成敗。跨執行對照：rand_s1、rand_s2 起點策略重評的 400 個情境成敗與 F008c1 全部相同（不同即中止）。

place 兩段屬於 T602，本報告不評估，結果留待 T602 第七輪階段報告。

## 5. 量化結果

### 5.1 判定

| 條件 | 門檻 | 實測 | 結果 |
|---|---|---|---|
{gate_rows(M)}

### 5.2 同鏈比較

| 鏈 | A(v3) | A(v1) | 段內平均差 [95 %，情境群集] | 段末 v3 | 段末 v1 | 段末差 |
|---|---:|---:|---|---:|---:|---|
{segment_rows(M)}

段末合併：v1 成 v3 敗 {end['n10']}、v1 敗 v3 成 {end['n01']}，McNemar p = {end['p']:.3g}。
以 3 條鏈為單位的段內平均差為 {W.sg(sd['mean'])}，t 區間 [{W.sg(lo)}, {W.sg(hi)}]（{seg_t}）。
情境群集區間不含訓練執行間的變異，t 區間才包含；但 3 個樣本的標準差只有 {sd['std']:.3f}，可能低估。
改用 v1 過去各段的鏈內變異估計，3 鏈平均差的標準誤約 {W.N['se_diff']:.3f}（F008c1 §2.2），實測差約為其 {sd['mean'] / W.N['se_diff']:.1f} 倍。

逐時間點的差（只描述）：

{point_rows(M)}

### 5.3 驗證集成功率（200 情境）

| 組別 | 鏈 | 起點 828k | {' | '.join(f'{t // 1000}k' for t in F.POINTS)} | A（7 點平均） | 段末 966k（Wilson 95 %） |
|---|---|---:|{'---:|' * 7}---:|---:|
{W.val_rows(("v3", "v1"))}

### 5.4 續訓後下降（840k、860k 平均 − 起點）

| 組別 | 鏈 | 差 [95 %，情境群集] |
|---|---|---|
{W.dip_rows()}

### 5.5 訓練紀錄與評估集（50 情境，每 10 000 步）

| 組別 | 鏈 | wall [分] | ms／步 | 續訓前 2 次 | 續訓後 2 次 | 差 | 恢復步數 | 段內平均 | v1 過去 4 段的段內平均 |
|---|---|---:|---:|---|---|---:|---:|---:|---|
{W.train_rows()}

評估集與驗證集是不同的情境，段內平均差 v3 − v1 為 {'／'.join(W.sg(ev[c]) for c in CH)}（平均 {W.sg(np.mean(list(ev.values())))}）。

{W.curve_rows()}

### 5.6 段末策略（驗證集）

| 組別 | 鏈 | 成功率 | 碰撞回合 | 成功者週期 [s] | 成功者放置誤差 [mm] |
|---|---|---|---:|---:|---:|
{W.end_rows()}

## 6. 圖表與動畫

![學習曲線與驗證集成功率](../media/{tag}_curves.png)

![段內平均與續訓後下降](../media/{tag}_effect.png)

動畫（{M['anim']['chain']}，左：v1；右：v3；皆為 966 000 步）：[MP4](../media/{tag}.mp4)、[GIF](../media/{tag}.gif)

![動畫](../media/{tag}.gif)

選法：本次新增對照的鏈中段末差距最大者（rand_s0 的動畫見 F008c1），取第一個「v1 敗、v3 成」與第一個「v1 成、v3 敗」的驗證情境，不代表比例。{W.anim_text()}。

![關節角、速度、力矩與物件誤差](../media/{tag}_joint_curves.png)

## 7. 測試

`tests/test_budget.py` 新增 1 項：本報告的比較與判定可由逐情境成敗重算、與 F008c1 重疊的資料逐字相同、兩組續訓種子與起訖相同、
報告可由 JSON 逐字重建。判定規則的各分支已由 F008c1 的測試涵蓋。全套：{tests}，`ruff check .` 通過。

## 8. 問題與限制

* 每條鏈每種協定只訓練 1 次。情境群集區間只含評估情境的抽樣誤差；含訓練變異的是 3 條鏈的 t 區間，樣本數只有 3。
* 只比較一段（828 000 → 966 000 步）。v3 連續使用多段的累積效果沒有測試。
* v3 只接回最近 40 000 筆，Adam 動差與目標網路仍重設；全緩衝（138 000 筆）沒有做整段比較。
* 驗證集只用來選協定，成功率不可與 T207 測試情境上的數字直接比較。
* 都是模擬結果；只測 randplace。

## 9. 結論

1. {verdict}
2. **段內平均**：v3 − v1 為 {W.ci(s['pooled'])}（3 鏈合併），逐鏈 {'／'.join(W.sg(s['per_chain'][c]['diff']) for c in CH)}。
3. **段末**：v3 − v1 為 {W.ci(end)}（McNemar p = {end['p']:.3g}）。與起點相比，v3 {W.ci(e0['v3'])}、v1 {W.ci(e0['v1'])}。
   差距集中在段的前中段：840k–{F.POINTS[-2] // 1000}k 為 {W.sg(min(list(pt.values())[:-1]))} 到 {W.sg(max(list(pt.values())[:-1]))}，960k 只剩 {W.sg(pt[F.POINTS[-1]])}；
   這與「v1 的緩衝在段內重新填滿後追上一部分」一致，v3 的主要作用較可能是減少每段開頭的損失（解釋，未另做試驗）。
4. **續訓後下降**：v3 {W.ci(dip['v3']['pooled'])}、v1 {W.ci(dip['v1']['pooled'])}（3 鏈合併）。評估集的恢復步數 v3 {rec['v3']}、v1 {rec['v1']}。
5. **段末品質**：成功者放置誤差 v3 {acc['v3']:.1f} mm、v1 {acc['v1']:.1f} mm，週期 {cyc['v3']:.2f} s、{cyc['v1']:.2f} s（3 鏈平均，只描述）。
6. **成本**：v3 每段存檔 {min(tb):.2f}–{max(tb):.2f} MB，接回時間 < 0.1 s；環境互動與梯度更新次數與 v1 相同。

### 後續

{todo}
* **T602**：第七輪的訓練已完成（rand 三鏈到 966 000 步、place_s0／s1 到 336 000 步），階段報告留待下一次執行。
"""


if __name__ == "__main__":
    md = F.DATA.parent / f"{sys.argv[1]}.md"
    md.write_text(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "（測試結果待填）"))
    print(md, len(md.read_text()))
