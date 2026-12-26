"""F008c1 測試報告（JSON → Markdown）：數值與判定句由資料產生；v1 三條鏈未齊全時只描述、不判定。

PYTHONPATH=.:scripts python3 scripts/f008c_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f008c_segment as F
import numpy as np

from sixaxis.stats import paired_diff_ci

S0, END = str(F.T0), str(F.T1)
NL = "\n"
GN = {"v1": "v1（清空）", "v3": "v3（接回 40 000 筆）"}


def load(tag: str) -> dict:
    """讀入一份彙總 JSON 供本模組的表格函式使用（F008c2 的報告產生器共用這些表格）。"""
    global M, MD, V, C, T, N
    M = json.loads((F.DATA / f"{tag}.json").read_text())
    MD = F.DATA.parent / f"{tag}.md"
    V, C, T, N = M["val"], M["compare"], M["train"], M["null"]
    return M


load(F.TAG)


def sg(x: float, n: int = 3) -> str:
    return f"{x:+.{n}f}".replace("-", "−")


def ci(e: dict) -> str:
    return f"{sg(e['diff'])} [{sg(e['lo'])}, {sg(e['hi'])}]"


def wil(e: dict) -> str:
    return f"{e['rate']:.3f} [{e['wilson'][0]:.3f}, {e['wilson'][1]:.3f}]"


def pooled_end_vs_start(chains: list[str], g: str = "v3") -> dict:
    a, b = ("".join(V[x][c][t]["succ"] for c in chains) for x, t in (("start", S0), (g, END)))
    n10, n01 = (sum(x + y == p for x, y in zip(a, b, strict=True)) for p in ("10", "01"))
    return {**paired_diff_ci(n10, n01, len(a)), "n10": n10, "n01": n01}


def val_rows(groups: tuple[str, ...] = ("v3",)) -> str:
    """各鏈逐時間點的成功率；groups＝另列 3 鏈平均的組別。"""
    rows = []
    for g in ("v3", "v1"):
        for c, r in V[g].items():
            rows.append(f"| {GN[g]} | {c} | {V['start'][c][S0]['rate']:.3f} | " + " | ".join(f"{r[str(t)]['rate']:.3f}" for t in F.POINTS)
                        + f" | **{C['A'][g][c]:.3f}** | {wil(r[END])} |")
    for g in groups:
        A = [C["A"][g][c] for c in F.CHAINS]
        rows.append(f"| {g} | 3 鏈平均 | " + f"{np.mean([V['start'][c][S0]['rate'] for c in F.CHAINS]):.3f} | " + " | ".join(
            f"{np.mean([V[g][c][str(t)]['rate'] for c in F.CHAINS]):.3f}" for t in F.POINTS)
            + f" | **{np.mean(A):.3f}** ± {np.std(A, ddof=1):.3f} | {np.mean([V[g][c][END]['rate'] for c in F.CHAINS]):.3f} |")
    return NL.join(rows)


def dip_rows() -> str:
    rows = []
    for g in ("v3", "v1"):
        D = C["dip"][g]
        rows += [f"| {GN[g]} | {c} | {ci(e)} |" for c, e in D["per_chain"].items()]
        if len(D["per_chain"]) > 1:
            rows.append(f"| {GN[g]} | **3 鏈合併** | **{ci(D['pooled'])}** |")
    return NL.join(rows)


def train_rows() -> str:
    rows = []
    for g in ("v3", "v1"):
        for c, r in T[g].items():
            s, b = r["session"], r["boundary"]
            rec = f"{b['recover_dt']:,d}" if b["recover_dt"] is not None else "段內未恢復"
            past = N["segment_means"][c]
            rows.append(f"| {GN[g]} | {c} | {s['wall_s'] / 60:.1f} | {s['step_ms']:.2f} | {b['before'][0]:.2f}／{b['before'][1]:.2f} | "
                        f"{b['after'][0]:.2f}／{b['after'][1]:.2f} | {sg(b['d'], 2)} | {rec} | {r['mean']:.3f} | {min(past):.3f}–{max(past):.3f} |")
    return NL.join(rows)


def curve_rows() -> str:
    rows = [f"| {GN[g]} | {c} | " + " | ".join(f"{p['success_rate']:.2f}" for p in r["curve"]) + " |" for g in ("v3", "v1") for c, r in T[g].items()]
    head = "| 組別 | 鏈 | " + " | ".join(f"{p['timesteps'] // 1000}k" for p in T["v3"][F.CHAINS[0]]["curve"]) + " |"
    return NL.join([head, "|---|---|" + "---:|" * len(T["v3"][F.CHAINS[0]]["curve"]), *rows])


def end_rows() -> str:
    return NL.join(f"| {GN[g]} | {c} | {wil(r[END])} | {r[END]['collisions']} | {r[END]['t_cycle']:.2f} | {r[END]['acc_mm']:.1f} |"
                   for g in ("v3", "v1") for c, r in V[g].items())


def anim_text() -> str:
    A = M["anim"]
    r = "；".join(f"情境 {e['seed']} {'v1' if e['model'].startswith('v1') else 'v3'} {'成功' if e['success'] else '失敗'}"
                 f"（終點誤差 {e['e_xy_mm']:.1f} mm、{e['steps']} 步、力矩使用率 {e['tau_ratio']:.2f}）" for e in A["episodes"])
    return r


def main(tests: str) -> None:
    ch, c0 = list(F.CHAINS), C["chains_both"]
    dip3, e3 = C["dip"]["v3"]["pooled"], pooled_end_vs_start(ch)
    seg, dv1 = C["segment"]["per_chain"][c0[0]], C["dip"]["v1"]["per_chain"][c0[0]]
    dv3 = C["dip"]["v3"]["per_chain"][c0[0]]
    endd = C["end"]["pooled"]
    tb = [T["v3"][c]["session"]["tail_saved"]["bytes"] / 1e6 for c in ch]
    kb = [T["v3"][c]["session"]["carry"]["wall_s"] for c in ch]
    evm = {c: (T["v3"][c]["mean"], np.mean(N["segment_means"][c])) for c in ch}
    dev = float(np.mean([a - b for a, b in evm.values()]))
    se1 = N["sd_within"] * np.sqrt(1 / 3 + 1 / 12)
    v = M["versions"]
    wall = max(r["session"]["wall_s"] for g in T.values() for r in g.values()) / 60
    ms = [f(r["session"]["step_ms"] for g in T.values() for r in g.values()) for f in (min, max)]
    core = sum(r["session"]["wall_s"] for g in T.values() for r in g.values()) / 3600
    dip_txt = ("仍有下降" if dip3["hi"] < 0 else "區間含 0，沒有觀察到明確的下降" if dip3["lo"] <= 0 else "沒有下降")
    seg_txt = ("v3 較高" if seg["lo"] > 0 else "v3 較低" if seg["hi"] < 0 else "區間含 0，分不出高低")
    MD.write_text(f"""# F008c1 修正：協定 v3 的整段訓練（與 v1 的整段比較，第 1 部分）

日期：2026-12-26（台北 02:37 排程，開發執行）｜相依：F008b、T602 第六輪｜資料：[data/{F.TAG}.json](data/{F.TAG}.json)

> **本報告不含協定判定。** 事先訂定的判定（§2.2）要求兩組各 3 條鏈；v1 目前只有 rand_s0，rand_s1／s2 由 T602 第七輪訓練後在 F008c2 完成比較。

## 1. 目的

T602 的分段訓練協定 v1 每段開始清空回放緩衝，randplace 續訓後成功率下降（[QA 2026-12-23](../qa/2026-12-23.md)）。
[F008a](2026-12-24_F008a.md) 與 [F008b](2026-12-25_F008b.md) 只看邊界後 20 000 步，並依事先規則選出候選協定 v3：
每段另存最近 40 000 筆線上轉移，下一段開始時接回。本項由同一起點（828 000 步）各訓練一整段（138 000 步），回答：
v3 是否提高整段的成功率，值得每段多存約 1.8 MB？

整段訓練受單次執行約 40 分鐘的上限限制，分兩次執行：

| 子項 | 內容 |
|---|---|
| **F008c1（本次）** | 段內策略快照、判定門檻（訓練前提交）；v3 三條鏈＋v1 rand_s0 的第 6 段；驗證集評估 |
| F008c2 | T602 第七輪訓練 v1 rand_s1／s2 的同一段後，完成 3 鏈配對比較與給 Dof 的協定建議 |

v1 rand_s0 就是 T602 的正式訓練段，用來填滿第 4 核。

## 2. 模型與參數

* 起點：T602 第六輪結束的 rand_s0／s1／s2（git {F.REF}，828 000 步的權重與 40 000 筆轉移存檔）。
* 兩組相同：續訓種子 σ = s + 600、示範 16 000 筆、critic_target ← critic、Adam 動差歸零、SAC 超參數（`sixaxis/budget.py`）。
  只差 v3 在示範之後接回上一段最近 40 000 筆轉移（`run_session(carry="tail")`）。
* v3 在獨立目錄 `models/f008c/` 訓練，不覆寫 T602 的檔案；段末另存 40 000 筆，若採用 v3 可直接接續。
* 段內快照 `run_session(snap_dir=...)`：每次評估與段末只複製 actor 權重，不耗用亂數；
  測試確認開啟與否的 checkpoint、學習曲線與紀錄欄位逐位元相同。快照不入庫。

### 2.1 主要量

續訓後的成功率在同一次執行內大幅擺動（F008b：最多相差 0.54），故不用單一時間點。
A(組, 鏈) ＝ 840 000、860 000 … 960 000 步共 7 個策略在驗證集 7000–7199（200 情境）成功率的平均。
驗證集與 T207 的測試情境、學習曲線的評估集都不重疊（這是選協定，不動用測試情境）。

同一情境在 7 個時間點重複評估，各次成敗彼此相關，不能當成獨立樣本。
故先對每個情境 i 取平均差 d_i，再以 200 個 d_i 做 t 區間（`stats.cluster_diff_ci`）。
測試檢查：完全重複的評估不會讓區間變窄，模擬涵蓋率在 0.92–0.98。區間只含情境抽樣誤差，不含訓練種子間的變異。

### 2.2 判定（訓練前訂定，寫在 `scripts/f008c_segment.py` 檔頭並單獨提交；F008c2 使用）

| 判定 | 內容 |
|---|---|
| W1 整段較高 | A(v3) − A(v1)：3 鏈平均 ≥ +0.05、3 條鏈都 > 0、情境群集 95 % 區間下界 > 0 |
| W3 段末不較差 | 966 000 步 v3 − v1，3 鏈合併配對差的 95 % 區間下界 ≥ −0.10 |
| 建議 | W1 且 W3 → 建議 randplace 改用 v3（由 Dof 決定）；其餘 → 維持 v1，F008 結案 |

次要量只描述：W2 續訓後下降（840 000 與 860 000 步平均 − 起點）、評估集的恢復步數、段末週期與放置誤差。

門檻 0.05 的依據：v1 第 2–5 段的段內評估平均，鏈內標準差合併 {N['sd_within']:.3f}，
兩組各 1 次執行時 3 鏈平均差的標準誤約 {N['se_diff']:.3f}，0.05 約為其 {0.05 / N['se_diff']:.1f} 倍。

## 3. 可重現指令

```bash
export F008C_CACHE=/tmp/f008c_cache
PYTHONPATH=.:scripts python3 scripts/f008c_segment.py --train    # 4 段平行（已完成的段會跳過；重跑須先還原起點的檔案）
PYTHONPATH=.:scripts python3 scripts/f008c_segment.py --eval     # 驗證集評估與彙總
PYTHONPATH=.:scripts python3 scripts/f008c_media.py              # 圖與動畫
PYTHONPATH=.:scripts python3 scripts/f008c_write_md.py           # 本報告
python3 -m pytest tests/test_budget.py tests/test_stats.py -k "f008c or cluster or v3_restores"
```

環境：{v['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}。

## 4. 執行序列

1. 載入 828 000 步的權重 → 示範 16 000 筆 →（v3）接回 40 000 筆 → 訓練 138 000 步到 966 000 步；每 10 000 步評估並存快照。
2. 4 段平行，最長 {wall:.1f} 分鐘、共 {core:.2f} 核·時。段長是 T602 協定的一部分，不切段；
   {f"本次容器較慢（每步 {ms[0]:.1f}–{ms[1]:.1f} ms，第六輪約 15.5 ms），超過 40 分鐘上限。" if wall > 40 else "在 40 分鐘上限內。"}
3. 起點 3 個策略與 4 段 × 8 個快照，各 200 個驗證情境，共 {200 * (3 + 4 * 8):,d} 回合（{M['eval_wall_s'] / 60:.0f} 分鐘）。

## 5. 量化結果

### 5.1 驗證集成功率（200 情境）

| 組別 | 鏈 | 起點 828k | {' | '.join(f'{t // 1000}k' for t in F.POINTS)} | A（7 點平均） | 段末 966k（Wilson 95 %） |
|---|---|---:|{'---:|' * 7}---:|---:|
{val_rows()}

### 5.2 續訓後下降（840k、860k 平均 − 起點）

| 組別 | 鏈 | 差 [95 %，情境群集] |
|---|---|---|
{dip_rows()}

### 5.3 v3 與 v1 的同鏈比較（目前只有 rand_s0）

| 量 | v3 − v1 [95 %] |
|---|---|
| 段內平均 A | {ci(seg)} |
| 段末 966k（v1 成 v3 敗 {endd['n10']}／v1 敗 v3 成 {endd['n01']}，McNemar p = {endd['p']:.3g}） | {ci(endd)} |

只有 1 條鏈，不作判定。

### 5.4 訓練紀錄與評估集（50 情境，每 10 000 步）

| 組別 | 鏈 | wall [分] | ms／步 | 續訓前 2 次 | 續訓後 2 次 | 差 | 恢復步數 | 段內平均 | v1 過去 4 段的段內平均 |
|---|---|---:|---:|---|---|---:|---:|---:|---|
{train_rows()}

恢復步數＝續訓後第一次評估 ≥ 續訓前 2 次平均時離邊界的步數。

{curve_rows()}

### 5.5 段末策略（驗證集）

| 組別 | 鏈 | 成功率 | 碰撞回合 | 成功者週期 [s] | 成功者放置誤差 [mm] |
|---|---|---|---:|---:|---:|
{end_rows()}

### 5.6 v3 的成本

| 項目 | 數值 |
|---|---:|
| 每段轉移存檔 | {min(tb):.2f}–{max(tb):.2f} MB |
| 接回 40 000 筆的時間 | {min(kb):.2f}–{max(kb):.2f} s |
| 由 {F.T1:,d} 步起 randplace 剩餘 {M['remaining_rand']} 段全用 v3 的 repo 增加量 | 約 {np.mean(tb) * M['remaining_rand']:.0f} MB |

## 6. 圖表與動畫

![學習曲線與驗證集成功率](../media/{F.TAG}_curves.png)

![段內平均與續訓後下降](../media/{F.TAG}_effect.png)

動畫（{M['anim']['chain']}，左：v1；右：v3；皆為 966 000 步）：[MP4](../media/{F.TAG}.mp4)、[GIF](../media/{F.TAG}.gif)

![動畫](../media/{F.TAG}.gif)

情境選法：第一個「v1 敗、v3 成」與第一個「v1 成、v3 敗」的驗證情境，不代表比例。{anim_text()}。

![關節角、速度、力矩與物件誤差](../media/{F.TAG}_joint_curves.png)

## 7. 測試

`tests/test_budget.py` 新增 3 項：判定規則各分支與未齊全時不判定、門檻依據可由訓練紀錄重算、報告 JSON 可由逐情境成敗重算；
既有的 v1 逐位元不變測試加入段內快照。`tests/test_stats.py` 新增 1 項：情境群集區間。
全套：{tests}，`ruff check .` 通過。

## 8. 問題與限制

* v1 只有 1 條鏈，本報告不能回答 v3 是否優於 v1。
* 每格 1 次執行。F008b 中只換續訓種子就使續訓後 20 000 步的下降量相差最多 0.227；整段平均的變異較小，但仍是主要不確定來源。
* 「v1 過去 4 段」的訓練步數較少，與第 6 段不是同一起點，只供參考。
* v3 只接回最近 40 000 筆，Adam 動差與目標網路仍重設；全緩衝（138 000 筆）沒有做整段比較。
* 都是模擬結果；只測 randplace。

## 9. 結論

1. **v3 整段訓練完成**：3 條鏈的段內平均 A 為 {'／'.join(f"{C['A']['v3'][c]:.3f}" for c in ch)}，段末 {'／'.join(f"{V['v3'][c][END]['rate']:.3f}" for c in ch)}，起點 {'／'.join(f"{V['start'][c][S0]['rate']:.3f}" for c in ch)}。
2. **v3 續訓後**：840k、860k 平均與起點相差 {ci(dip3)}（3 鏈合併），{dip_txt}。段末與起點相差 {ci(e3)}。
3. **同鏈對照只有 rand_s0**：段內平均 v3 − v1 為 {ci(seg)}，{seg_txt}；續訓後下降 v3 {ci(dv3)}、v1 {ci(dv1)}。單一鏈不作判定。
4. **評估集**：v3 的段內平均比同鏈 v1 過去 4 段的平均高 {sg(dev)}（3 鏈平均；鏈內變異推得的標準誤約 {se1:.3f}）；
   同一次執行的 v1 rand_s0 為 {T['v1']['rand_s0']['mean']:.3f}，與它過去的 {min(N['segment_means']['rand_s0']):.3f}–{max(N['segment_means']['rand_s0']):.3f} 相近。起點與訓練步數不同，只供參考。
5. **T602 維持 v1**，協定建議待 F008c2。

### 後續

* **T602 第七輪**：`t602_train.py --snap-dir $F008C_CACHE/v1`（排程為 rand_s1、rand_s2、place_s0、place_s1）。
* **F008c2**：同一次執行接著做
  `f008c_segment.py --eval --tag <日期>_F008c2 --pairs v1:rand_s1,v1:rand_s2 --merge {F.TAG}`，再依 §2.2 判定。
* **給 Dof**：目前不需要決定；F008c2 會附上是否改用 v3 的建議。
""")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "（測試結果待填）")
