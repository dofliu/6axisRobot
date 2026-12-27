"""F009b 測試報告（JSON → Markdown）：place 的協定 v3 與 v1 三條鏈整段配對比較、W1／W3 判定與給 Dof 的建議。

表格沿用 f009_write_md（同一份 JSON 結構）；判定句與建議由 `f009_segment.decide` 的結果產生，兩種結果的文字都在看到資料前寫好
（`635dd76`）。`margin`／`p2_vs_start`（§5.3、§5.4 後段）是看到結果後加做的敏感度分析，只描述判定的餘裕，不改變判定。
PYTHONPATH=.:scripts python3 scripts/f009b_write_md.py <日期>_F009b "<pytest 結果>"
"""

from __future__ import annotations

import sys

import f009_segment as S
import f009_write_md as W
import numpy as np
from f008c2_write_md import YN
from f008c_write_md import ci, sg

from sixaxis.stats import paired_diff_ci

CH, NL = list(S.CHAINS), "\n"


def segment_rows(M: dict) -> str:
    C, V = M["compare"], M["val"]
    A = C["A"]
    rows = [f"| {c} | {A['v3'][c]:.3f} | {A['v1'][c]:.3f} | {ci(C['segment']['per_chain'][c])} | "
            f"{V['v3'][c][S.END]['rate']:.3f} | {V['v1'][c][S.END]['rate']:.3f} | {sg(C['end']['per_chain'][c])} |" for c in CH]
    m = {g: np.mean(list(A[g].values())) for g in A}
    e = {g: np.mean([V[g][c][S.END]["rate"] for c in CH]) for g in A}
    rows.append(f"| **3 鏈合併** | **{m['v3']:.3f}** | **{m['v1']:.3f}** | **{ci(C['segment']['pooled'])}** | {e['v3']:.3f} | {e['v1']:.3f} | "
                f"**{ci(C['end']['pooled'])}** |")
    return NL.join(rows)


def point_diffs(M: dict) -> dict[str, list[float]]:
    V = M["val"]
    return {p: [V["v3"][c][p]["rate"] - V["v1"][c][p]["rate"] for c in CH] for p in (*S.POINTS, S.END)}


def point_rows(M: dict) -> str:
    """逐時間點的同鏈差（只描述）。"""
    r = point_diffs(M)
    rows = ["| 鏈 | " + " | ".join("段末" if p == S.END else p for p in r) + " |", "|---|" + "---:|" * len(r)]
    rows += [f"| {c} | " + " | ".join(sg(x[i]) for x in r.values()) + " |" for i, c in enumerate(CH)]
    rows.append("| **3 鏈平均** | " + " | ".join(f"**{sg(np.mean(x))}**" for x in r.values()) + " |")
    return NL.join(rows)


def gate_rows(M: dict) -> str:
    C, D = M["compare"], M["decision"]
    s, p = C["segment"], D["W1_parts"]
    per = "／".join(sg(s["per_chain"][c]["diff"]) for c in CH)
    return NL.join([
        f"| W1a | A(v3) − A(v1) 的 3 鏈平均 ≥ +0.05 | {sg(s['seed_diff']['mean'])} | {YN[p['mean']]} |",
        f"| W1b | 3 條鏈都 > 0 | {per} | {YN[p['all_chains']]} |",
        f"| W1c | 情境群集 95 % 區間下界 > 0 | {sg(s['pooled']['lo'])} | {YN[p['ci']]} |",
        f"| W3 | 段末 v3 − v1 的 95 % 區間下界 ≥ −0.10 | {sg(C['end']['pooled']['lo'])} | {YN[D['W3']]} |"])


def failed(D: dict) -> str:
    return "、".join(k for k in ("W1", "W3") if not D[k])


def advice(M: dict) -> tuple[str, str]:
    """(判定句, 給 Dof 的建議)。"""
    D, C = M["decision"], M["compare"]
    rem = M["remaining_place"]
    mb = np.mean([M["train"]["v3"][c]["session"]["tail_saved"]["bytes"] for c in CH]) * rem / 1e6
    t = "／".join(f"{S.BOUNDS[c][1]:,d}" for c in CH)
    if D["recommend"] == "v3":
        thin = f"""
  * 規則之外的看法（看到結果後）：place 的證據明顯弱於 randplace（段內平均差 {ci(C['segment']['pooled'])}，randplace 為 +0.165 [+0.145, +0.184]）。
    若 randplace 改用 v3，建議 place 一起改，兩個任務維持同一協定；若 randplace 不改，只為 place 改用的理由不強。""" if is_thin(M) else ""
        return ("**W1 與 W3 都成立 → 依事先規則，建議 T602 的 place 改用 v3。**",
                f"""* **需要 Dof 決定：place 剩餘的 {rem} 段是否改用協定 v3？** 建議改用。收到指示前 T602 維持 v1。
  * 改用：由 `models/f009/` 的 {t} 步接續（不必重訓），repo 約多 {mb:.0f} MB。
    縮放曲線須註明 {S.BOUNDS['place_s0'][0]:,d}／{S.BOUNDS['place_s1'][0]:,d}／{S.BOUNDS['place_s2'][0]:,d} 步以前為 v1。
  * 不改用：整條曲線同一協定，但結果包含每段重新補回緩衝的損失。{thin}
* randplace 是同一個問題（[F008c2](2026-12-26_F008c2.md) 建議改用 v3，仍待決定），兩個任務可一起決定。""")
    return (f"**{failed(D)} 不成立 → 依事先規則，建議 T602 的 place 維持 v1，F009 結案。**",
            f"""* **place 不需要 Dof 決定**：T602 的 place 維持 v1，`models/f009/` 不再使用。
  * place 的縮放曲線須註明只適用於「每段開始清空回放緩衝」的分段訓練（段內平均差 v3 − v1 為 {ci(C['segment']['pooled'])}）。
* randplace 是否改用 v3 仍待 Dof 決定（[F008c2](2026-12-26_F008c2.md) 建議改用）；兩個任務的比較各自獨立，本結果不改變該建議。""")


def signs(x: list[float]) -> str:
    n = sum(v > 0 for v in x)
    return f"{n} 條鏈 v3 較高、{sum(v < 0 for v in x)} 條較低"


def p2_text(M: dict) -> str:
    """F009a 留下的問題：P2（8× 預算點的段內位置）方向相反是否重複。"""
    p, per = M["compare"]["at_8x"]["pooled"], M["compare"]["at_8x"]["per_chain"]
    new = [per[c] for c in ("place_s0", "place_s1")]
    rep = "兩條新鏈都沒有重複這個方向" if min(new) >= 0 else "兩條新鏈都重複這個方向" if max(new) < 0 else "兩條新鏈一正一負，方向不一致"
    pool = "v3 在這個位置較高，與「v1 會低估 8×」的動機一致" if p["lo"] > 0 else \
        "v3 在這個位置較低，與「v1 會低估 8×」的動機相反" if p["hi"] < 0 else "區間含 0，無法判定 v1 是否低估 8×"
    return (f"F009a 的 place_s2 在 P2 是 v3 較低（{sg(per['place_s2'])}）。新增的 place_s0、place_s1 為 {sg(new[0])}、{sg(new[1])}：{rep}。{NL}"
            f"3 鏈合併 {ci(p)}（v1 成 v3 敗 {p['n10']}、v1 敗 v3 成 {p['n01']}，McNemar p = {p['p']:.3g}），{pool}。")


def margin(M: dict) -> dict:
    """判定的餘裕（看到結果後加做）：最接近門檻的鏈差多少回合、去掉一條鏈、以及把段末併入平均時的結果。"""
    per = {c: M["compare"]["segment"]["per_chain"][c]["diff"] for c in CH}
    six = {c: float(np.mean([x[i] for x in point_diffs(M).values()])) for i, c in enumerate(CH)}
    n = 200 * len(S.POINTS)
    weak = min(per, key=per.get)
    return {"n": n, "weak": weak, "weak_eps": round(per[weak] * n), "weak_diff": per[weak],
            "mean_eps": round((np.mean(list(per.values())) - S.GATE["W1_mean"]) * n * len(CH)),
            "loo": {c: float(np.mean([v for k, v in per.items() if k != c])) for c in CH},
            "six": six, "six_mean": float(np.mean(list(six.values())))}


def is_thin(M: dict) -> bool:
    """W1 成立，但去掉任一條鏈、或把段末併入平均，就會低於門檻。"""
    m, g = margin(M), S.GATE["W1_mean"]
    return M["decision"]["W1"] and (min(m["loo"].values()) < g or m["six_mean"] < g or min(m["six"].values()) <= 0)


def p2_vs_start(M: dict) -> dict:
    """P2 對起點的配對差（3 鏈合併，600 對）：8× 預算點的量測位置本身比續訓前低多少，兩種協定各一。"""
    out = {}
    for g in ("v3", "v1"):
        a, b = ("".join(M["val"][x][c][t]["succ"] for c in CH) for x, t in ((S.START, S.START), (g, S.P8X)))
        n10, n01 = (sum(x + y == p for x, y in zip(a, b, strict=True)) for p in ("10", "01"))
        out[g] = paired_diff_ci(n10, n01, len(a))
    return out


def margin_rows(M: dict) -> str:
    m = margin(M)
    g = S.GATE["W1_mean"]
    ok = {True: "仍達門檻", False: "**低於門檻**"}
    lo, hi = M["compare"]["segment"]["seed_diff"]["ci"]
    rows = [f"| W1b 最弱的鏈（{m['weak']}） | {sg(m['weak_diff'])} | {m['n']:,d} 次評估中只差 {m['weak_eps']} 次成功 |",
            f"| W1a 高出門檻的量 | {sg(np.mean(list(M['compare']['A']['v3'].values())) - np.mean(list(M['compare']['A']['v1'].values())) - g)} | "
            f"{m['n'] * len(CH):,d} 次評估中約 {m['mean_eps']} 次成功 |"]
    rows += [f"| 去掉 {c} 的 2 鏈平均差 | {sg(v)} | {ok[v >= g]} |" for c, v in m["loo"].items()]
    rows += [f"| 段末併入平均（6 點）的 3 鏈平均差 | {sg(m['six_mean'])} | {ok[m['six_mean'] >= g]} |",
             f"| 段末併入平均（6 點）的逐鏈差 | {'／'.join(sg(m['six'][c]) for c in CH)} | "
             f"{'3 條鏈都 > 0' if min(m['six'].values()) > 0 else '**不是 3 條鏈都 > 0**'} |",
             f"| 以鏈為單位的 t 區間 | [{sg(lo)}, {sg(hi)}] | {'不含 0' if lo > 0 or hi < 0 else '**含 0**'} |"]
    return NL.join(rows)


def main(tag: str, tests: str) -> str:
    M = W.load(tag)
    C, V, T, v = M["compare"], M["val"], M["train"], M["versions"]
    if C["chains_both"] != CH or M["decision"]["pending"]:
        raise RuntimeError("兩組未齊全，不可產生判定報告")
    s, end, dip, base = C["segment"], C["end"]["pooled"], C["dip"], M["merged"]
    sd, n5 = s["seed_diff"], M["null"]["5pt"]
    lo, hi = sd["ci"]
    t8, b8 = S.B.session_bounds(S.B.config("place"))[-1]
    verdict, todo = advice(M)
    new = [T["v1"][c]["session"] for c in ("place_s0", "place_s1")]
    ev = {c: T["v3"][c]["mean"] - T["v1"][c]["mean"] for c in CH}
    rec = {g: "／".join(f"{T[g][c]['boundary']['recover_dt']:,d}" if T[g][c]["boundary"]["recover_dt"] is not None else "未恢復" for c in CH)
           for g in ("v3", "v1")}
    e0 = {g: W.end_vs_start(M, g, CH) for g in ("v3", "v1")}
    acc, cyc = ({g: np.mean([V[g][c][S.END][k] for c in CH]) for g in ("v3", "v1")} for k in ("acc_mm", "t_cycle"))
    pt = {p: float(np.mean(x)) for p, x in point_diffs(M).items()}
    sw, sw_at = W.swing(M)
    logs = S.start_logs()
    thin, m, ps = is_thin(M), margin(M), p2_vs_start(M)
    note = (f"{NL}>{NL}> **餘裕很小**（§5.3）：{m['weak']} 的差只有 {sg(m['weak_diff'])}，去掉 {max(CH, key=lambda c: s['per_chain'][c]['diff'])} 後"
            f"平均差剩 {sg(min(m['loo'].values()))}；段末與 8× 預算點的位置都分不出高低。這是「依規則成立」，不是「效果明確」。") if thin else ""
    both_low = all(e["hi"] < 0 for e in ps.values())
    cached = "（含事先以快取分批評估的區塊，不是整批評估的時間）" if M["eval_cached"] else ""
    return f"""# F009b 修正：place 協定 v3 與 v1 的整段比較與協定建議

日期：{tag[:10]}（台北 02:37 排程，開發執行）｜相依：[F009a](2026-12-27_F009a.md)、T602 第九輪的 v1 訓練段｜資料：[data/{tag}.json](data/{tag}.json)

> {verdict}{note}

## 1. 目的

T602 的分段訓練協定 v1 每段開始清空回放緩衝；候選協定 v3 另存每段最近 40 000 筆線上轉移，下一段開始時接回。
[F008c2](2026-12-26_F008c2.md) 只在 randplace 比較過兩者，而 [T602 第八輪](2026-12-27_T602_r8.md) 發現 place 續訓前成功率高時，段邊界也會下降。
[F009a](2026-12-27_F009a.md) 已訓練 v3 三條鏈與 v1 place_s2；本項補上 v1 的 place_s0、place_s1，完成三條鏈的配對比較，
依訓練前訂定的門檻決定是否建議 place 改用 v3，並檢查 F009a 在 8× 預算點段內位置看到的反方向結果是否重複。

## 2. 模型與參數

設計、起點（git {S.REF}；place_s0／s1 448 000 步、place_s2 336 000 步）、續訓種子 σ = s + 100k 與驗證集都與 F009a 相同，
兩組只差是否接回 40 000 筆轉移。主要量 A＝段內 5 個等距時間點的策略，在驗證集 7000–7199（200 情境）的平均成功率。
時間點以離段起點的步數對齊：{W.PT}；前者為 place_s0／s1，後者為 place_s2。
同一情境在 5 個時間點重複評估，成敗彼此相關，故區間以情境為群集（`stats.cluster_diff_ci`）。

判定門檻寫在 `scripts/f009_segment.py` 檔頭，於 F009a 訓練前單獨提交（`701ac01`），本次沒有修改：

* W1 整段較高：A(v3) − A(v1) 的 3 鏈平均 ≥ +0.05、3 條鏈都 > 0、情境群集 95 % 區間下界 > 0。
* W3 段末不較差：段末的 v3 − v1，600 對配對差的 95 % 區間下界 ≥ −0.10。
* W1 且 W3 才建議改用 v3；否則維持 v1。

P2 是 place 8× 預算點在段內的位置（離段起點 32 000 步），其比較與續訓後下降、段末品質都只描述，不進入判定。

## 3. 可重現指令

```bash
export F009_CACHE=/tmp/f009_cache
PYTHONPATH=. python3 scripts/t602_train.py place_s0 place_s1 --snap-dir $F009_CACHE/v1   # T602 第九輪（重跑須先還原起點的檔案）
PYTHONPATH=.:scripts python3 scripts/f009_segment.py --eval --tag {tag} --pairs v1:place_s0,v1:place_s1 --merge {base['tag']}
PYTHONPATH=.:scripts python3 scripts/f009_media.py --tag {tag}
PYTHONPATH=.:scripts python3 scripts/f009b_write_md.py {tag}
python3 -m pytest tests/test_budget.py -k "f009"
```

環境：{v['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}（F009a：numpy {base['versions']['numpy']}、torch {base['versions']['torch']}）。

## 4. 執行序列

1. T602 第九輪：place_s0、place_s1 的第 4 段（448 000 → 560 000 步）平行訓練，各 {new[0]['wall_s'] / 60:.1f}、{new[1]['wall_s'] / 60:.1f} 分鐘
   （每步 {new[0]['step_ms']:.1f}、{new[1]['step_ms']:.1f} ms）。只訓練這兩段：其他鏈的 v1 段在改用 v3 後會作廢，另外 2 核用來執行測試與評估。
2. 驗證集評估：起點 2 個策略＋2 段 × 6 個快照，各 200 情境，共 {200 * (2 + 2 * 6):,d} 回合{cached}。
3. 併入 F009a 的逐情境成敗。跨執行對照：起點策略的成敗若與先前紀錄不同即中止；place_s0、place_s1 起點重評的 400 個情境與 F009a 全部相同。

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
以 3 條鏈為單位的段內平均差為 {sg(sd['mean'])}，t 區間 [{sg(lo)}, {sg(hi)}]（{'不含 0' if lo > 0 or hi < 0 else '含 0'}）。
情境群集區間不含訓練執行間的變異，t 區間才包含，但樣本數只有 3（標準差 {sd['std']:.3f}）。
以 v1 過去各段的鏈內變異估計，3 鏈平均差的標準誤約 {n5['se_diff']:.3f}（自由度 2），實測差為其 {sd['mean'] / n5['se_diff']:.1f} 倍。

逐時間點的 v3 − v1（只描述）：

{point_rows(M)}

### 5.3 判定的餘裕

本節在看到結果後加做，只說明判定有多接近門檻，不改變 §5.1 的判定。

| 檢查 | 數值 | 說明 |
|---|---:|---|
{margin_rows(M)}

### 5.4 8× 預算點的段內位置（P2）

{p2_text(M)}
同一次執行內，相鄰時間點的成功率最多變動 {sw:.3f}（{sw_at}），單一時間點的差要保守解讀。

看到結果後加做：P2 與起點相比，v3 為 {ci(ps['v3'])}、v1 為 {ci(ps['v1'])}（3 鏈合併）。
place 的最後一段只有 {b8 - t8:,d} 步（{t8:,d} → {b8:,d}），8× 預算點不論用哪個協定都在段邊界後 {b8 - t8:,d} 步量測。
{'兩種協定在這個位置都低於續訓前，所以改用 v3 不能排除 8× 被低估的疑慮，需要另外處理量測位置。' if both_low else '至少一種協定在這個位置與續訓前分不出高低。'}

### 5.5 驗證集成功率（200 情境）

| 組別 | 鏈 | 起點 | {' | '.join(S.POINTS)} | A（5 點平均） | 段末（Wilson 95 %） |
|---|---|---:|{'---:|' * 5}---:|---:|
{W.val_rows(M)}

### 5.6 續訓後變化（P1、P2 平均 − 起點）

| 組別 | 鏈 | 差 [95 %，情境群集] |
|---|---|---|
{W.dip_rows(M)}

### 5.7 訓練紀錄與評估集（50 情境，每 10 000 步）

| 組別 | 鏈 | 步數 | wall [分] | ms／步 | 續訓前 2 次 | 續訓後 2 次 | 差 | 恢復步數 | 段內平均 |
|---|---|---|---:|---:|---|---|---:|---:|---:|
{W.train_rows(M)}

恢復步數＝續訓後第一次評估 ≥ 續訓前 2 次平均時離邊界的步數。同鏈 v1 過去各段（第 2 段起）的段內平均：
{'、'.join(f"{c} {'／'.join(f'{x:.3f}' for x in W.past(c, logs))}" for c in CH)}。
評估集與驗證集是不同的情境，評估集段內平均差 v3 − v1 為 {'／'.join(sg(ev[c]) for c in CH)}（平均 {sg(np.mean(list(ev.values())))}）。

{W.curve_rows(M)}

### 5.8 段末策略（驗證集）

| 組別 | 鏈 | 成功率 | 碰撞回合 | 成功者週期 [s] | 成功者放置誤差 [mm] |
|---|---|---|---:|---:|---:|
{W.end_rows(M)}

## 6. 圖表與動畫

![學習曲線與驗證集成功率](../media/{tag}_curves.png)

![段內平均與續訓後變化](../media/{tag}_effect.png)

動畫（{M['anim']['chain']}，左：v1；右：v3；皆為段末 {S.BOUNDS[M['anim']['chain']][1]:,d} 步）：[MP4](../media/{tag}.mp4)、[GIF](../media/{tag}.gif)

![動畫](../media/{tag}.gif)

選法：本次新增對照的鏈中段末差距最大者（place_s2 的動畫見 F009a），取第一個「v1 敗、v3 成」與第一個「v1 成、v3 敗」的驗證情境，不代表比例。{W.anim_text(M)}。

![關節角、速度、力矩與物件誤差](../media/{tag}_joint_curves.png)

## 7. 測試

`tests/test_budget.py` 新增 2 項：判定兩種結果的建議文字、8× 位置敘述與餘裕檢查（合成資料）；
比較與判定可由逐情境成敗重算、門檻與 F009a 相同、與 F009a 重疊的資料逐字相同、每條鏈兩組的續訓種子與起訖相同、報告可由 JSON 逐字重建。全套：{tests}，`ruff check .` 通過。

## 8. 問題與限制

* 每條鏈每種協定只訓練 1 次。情境群集區間只含評估情境的抽樣誤差；含訓練變異的是 3 條鏈的 t 區間，樣本數只有 3。
* 只比較一段。協定連續使用多段的累積效果沒有測試。
* 三條鏈的起點步數不同（s2 少 112 000 步），合併時視為同一種邊界。
* v1 place_s2 與 v3 三條鏈在前一次執行訓練，本次的 place_s0／s1 在另一個容器；套件版本與 CPU 型號相同，起點策略重評逐情境相同。
* 部分 RL 回合的關節速度超過模型上限（F009a §5.5），本報告沒有排除，稽核列為 F010。
* 驗證集只用來選協定，成功率不可與 T207 測試情境上的數字直接比較。都是模擬結果；只測 place。

## 9. 結論

1. {verdict}
2. **段內平均**：v3 − v1 為 {ci(s['pooled'])}（3 鏈合併），逐鏈 {'／'.join(sg(s['per_chain'][c]['diff']) for c in CH)}；{signs([s['per_chain'][c]['diff'] for c in CH])}。
3. **段末**：v3 − v1 為 {ci(end)}（McNemar p = {end['p']:.3g}），{W.verb(end)}。與起點相比，v3 {ci(e0['v3'])}、v1 {ci(e0['v1'])}。
4. **續訓後變化**：v3 {ci(dip['v3']['pooled'])}、v1 {ci(dip['v1']['pooled'])}（3 鏈合併）。評估集的恢復步數 v3 {rec['v3']}、v1 {rec['v1']}。
5. **8× 預算點的段內位置**：v3 − v1 為 {ci(C['at_8x']['pooled'])}，{W.verb(C['at_8x']['pooled'])}；逐時間點的 3 鏈平均差介於 {sg(min(pt.values()))} 與 {sg(max(pt.values()))}。
   與起點相比，v3 {ci(ps['v3'])}、v1 {ci(ps['v1'])}{'：兩種協定都低於續訓前，F009 的動機（v1 特別低估 8×）沒有得到支持，低估與否取決於量測位置' if both_low else ''}。
6. **段末品質**：成功者放置誤差 v3 {acc['v3']:.1f} mm、v1 {acc['v1']:.1f} mm，週期 {cyc['v3']:.2f} s、{cyc['v1']:.2f} s（3 鏈平均，只描述）。

### 後續

{todo}
* **8× 量測位置**：T602 訓練 place 最後一段前，先決定 8× 點的處理方式（例如同時報告 {t8:,d} 步的段末，或把最後 {b8 - t8:,d} 步併入前一段）。
* **T602**：place_s0、place_s1 已到 560 000 步（v1），這兩段與 place_s2 的第 3 段在 T207 情境上的評估留待下一份 T602 階段報告。
* **F010**：RL 回合關節速度超限的稽核。
"""


if __name__ == "__main__":
    md = S.DATA.parent / f"{sys.argv[1]}.md"
    md.write_text(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "（測試結果待填）"))
    print(md, len(md.read_text()))
