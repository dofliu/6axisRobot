"""F009a 測試報告（JSON → Markdown）：數值與判定句由資料產生；v1 三條鏈未齊全時只描述、不判定。

PYTHONPATH=.:scripts python3 scripts/f009_write_md.py <TAG> "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f009_segment as S
import numpy as np
from f008c_write_md import ci, sg, wil

from sixaxis.stats import paired_diff_ci

F, NL = S.F, "\n"
GN = {"v1": "v1（清空）", "v3": "v3（接回 40 000 筆）"}
PT = "P1（+12k／14k）、P2（+32k／34k）、P3（+52k／54k）、P4（+72k／74k）、P5（+92k／94k）"


def load(tag: str) -> dict:
    return json.loads((S.DATA / f"{tag}.json").read_text())


def end_vs_start(M: dict, g: str, chains: list[str]) -> dict:
    a, b = ("".join(M["val"][x][c][t]["succ"] for c in chains) for x, t in ((S.START, S.START), (g, S.END)))
    n10, n01 = (sum(x + y == p for x, y in zip(a, b, strict=True)) for p in ("10", "01"))
    return {**paired_diff_ci(n10, n01, len(a)), "n10": n10, "n01": n01}


def val_rows(M: dict) -> str:
    V, rows = M["val"], []
    for g in ("v3", "v1"):
        for c, r in V[g].items():
            rows.append(f"| {GN[g]} | {c} | {V['start'][c][S.START]['rate']:.3f} | " + " | ".join(f"{r[p]['rate']:.3f}" for p in S.POINTS)
                        + f" | **{M['compare']['A'][g][c]:.3f}** | {wil(r[S.END])} |")
        if len(V[g]) == len(S.CHAINS):
            m = [np.mean([V[g][c][p]["rate"] for c in S.CHAINS]) for p in (*S.POINTS, S.END)]
            A = list(M["compare"]["A"][g].values())
            rows.append(f"| {GN[g]} | 3 鏈平均 | {np.mean([V['start'][c][S.START]['rate'] for c in S.CHAINS]):.3f} | "
                        + " | ".join(f"{x:.3f}" for x in m[:-1]) + f" | **{np.mean(A):.3f}** ± {np.std(A, ddof=1):.3f} | {m[-1]:.3f} |")
    return NL.join(rows)


def dip_rows(M: dict) -> str:
    rows = []
    for g in ("v3", "v1"):
        D = M["compare"]["dip"][g]
        rows += [f"| {GN[g]} | {c} | {ci(e)} |" for c, e in D["per_chain"].items()]
        if len(D["per_chain"]) > 1:
            rows.append(f"| {GN[g]} | **3 鏈合併** | **{ci(D['pooled'])}** |")
    return NL.join(rows)


def past(c: str, logs: dict) -> list[float]:
    """同一條鏈 v1 過去各段（第 2 段起）的段內評估平均。"""
    return [float(np.mean([e["success_rate"] for e in logs[c]["curve"] if e["session"] == k])) for k in range(2, S.SESSION[c])]


def train_rows(M: dict) -> str:
    rows = []
    for g in ("v3", "v1"):
        for c, r in M["train"][g].items():
            s, b = r["session"], r["boundary"]
            rec = f"{b['recover_dt']:,d}" if b["recover_dt"] is not None else "段內未恢復"
            rows.append(f"| {GN[g]} | {c} | {s['t0']:,d} → {s['t1']:,d} | {s['wall_s'] / 60:.1f} | {s['step_ms']:.2f} | {b['before'][0]:.2f}／{b['before'][1]:.2f} | "
                        f"{b['after'][0]:.2f}／{b['after'][1]:.2f} | {sg(b['d'], 2)} | {rec} | {r['mean']:.3f} |")
    return NL.join(rows)


def curve_rows(M: dict) -> str:
    n = len(M["train"]["v3"][S.CHAINS[0]]["curve"])
    rows = ["| 組別 | 鏈 | " + " | ".join(f"第 {i + 1} 次" for i in range(n)) + " |", "|---|---|" + "---:|" * n]
    for g in ("v3", "v1"):
        for c, r in M["train"][g].items():
            y = [f"{p['success_rate']:.2f}" for p in r["curve"]]
            rows.append(f"| {GN[g]} | {c} | " + " | ".join(y + ["—"] * (n - len(y))) + " |")
    return NL.join(rows)


def end_rows(M: dict) -> str:
    return NL.join(f"| {GN[g]} | {c} | {wil(r[S.END])} | {r[S.END]['collisions']} | {r[S.END]['t_cycle']:.2f} | {r[S.END]['acc_mm']:.1f} |"
                   for g in ("v3", "v1") for c, r in M["val"][g].items())


def speed_rows(M: dict) -> str:
    return NL.join(f"| {'T204 腳本' if r['policy'] == 'script' else r['policy']} | {r['over']}/{r['n']} | {r['median_peak']:.0f} | "
                   f"{max(r['max_per_joint']):.0f}（q{int(np.argmax(r['max_per_joint'])) + 1}） |" for r in M["speed"])


def anim_text(M: dict) -> str:
    return "；".join(f"情境 {e['seed']} {e['model'][:2]} {'成功' if e['success'] else '失敗'}"
                    f"（終點誤差 {e['e_xy_mm']:.1f} mm、{e['steps']} 步、力矩使用率 {e['tau_ratio']:.2f}）" for e in M["anim"]["episodes"])


def verb(e: dict) -> str:
    return "v3 較高" if e["lo"] > 0 else "v3 較低" if e["hi"] < 0 else "區間含 0，分不出高低"


def swing(M: dict) -> tuple[float, str]:
    """同一次執行內，相鄰時間點（P1…P5，間隔 20 000 步）驗證集成功率的最大變化。"""
    x = [(abs(r[b]["rate"] - r[a]["rate"]), f"{g} {c} {a} → {b}") for g in ("v3", "v1") for c, r in M["val"][g].items()
         for a, b in zip(S.POINTS, S.POINTS[1:])]
    return max(x)


def dropped(e: dict) -> str:
    return "仍有下降" if e["hi"] < 0 else "高於起點" if e["lo"] > 0 else "區間含 0，沒有觀察到明確的下降"


def main(tag: str, tests: str) -> str:
    M = load(tag)
    C, V, T, v = M["compare"], M["val"], M["train"], M["versions"]
    if not M["decision"]["pending"]:
        raise RuntimeError("本產生器用於 F009a（v1 未齊全）；判定報告見 F009b")
    ch, both = list(S.CHAINS), C["chains_both"][0]
    seg, p8, end = C["segment"]["per_chain"][both], C["at_8x"]["pooled"], C["end"]["pooled"]
    d3, dd3, dd1 = C["dip"]["v3"]["pooled"], C["dip"]["v3"]["per_chain"], C["dip"]["v1"]["per_chain"]
    e3 = end_vs_start(M, "v3", ch)
    tb = [T["v3"][c]["session"]["tail_saved"]["bytes"] / 1e6 for c in ch]
    kb = [T["v3"][c]["session"]["carry"]["wall_s"] for c in ch]
    ses = [r["session"] for g in T.values() for r in g.values()]
    wall, core = max(s["wall_s"] for s in ses) / 60, sum(s["wall_s"] for s in ses) / 3600
    ms = [f(s["step_ms"] for s in ses) for f in (min, max)]
    n5 = M["null"]["5pt"]
    rec = "／".join(f"{T['v3'][c]['boundary']['recover_dt']:,d}" if T["v3"][c]["boundary"]["recover_dt"] is not None else "未恢復" for c in ch)
    rec1 = T["v1"][both]["boundary"]["recover_dt"]
    sw, sw_at = swing(M)
    opposite = seg["diff"] * p8["diff"] < 0
    p2_note = (f"{NL}P2 的差與段內平均**方向相反**。同一次執行內，相鄰時間點的成功率最多變動 {sw:.3f}（{sw_at}），{NL}"
               "所以單一時間點的差不能解讀為協定在該位置的效果；8× 預算點是否會被 v1 低估，本次資料沒有回答。") if opposite else ""
    logs = S.start_logs()
    prev = {c: past(c, logs) for c in ch}
    miss = "、".join(M["decision"]["missing_v1"])
    return f"""# F009a 修正：place 段邊界的協定比較，v3 整段訓練與第一條對照鏈

日期：{tag[:10]}（台北 14:37 排程，開發執行）｜相依：[F008c2](2026-12-26_F008c2.md)、[T602 第八輪](2026-12-27_T602_r8.md)｜資料：[data/{tag}.json](data/{tag}.json)

> **本報告不含協定判定。** 訓練前訂定的判定（§2.2）要求兩組各 3 條鏈；v1 目前只有 {both}，{miss} 於 F009b 補上後判定。

## 1. 目的

T602 的分段訓練協定 v1 每段開始清空回放緩衝。[F008c2](2026-12-26_F008c2.md) 在 randplace 上證實協定 v3
（另存每段最近 40 000 筆線上轉移，下一段接回）的整段成功率較高，但沒有測 place。
[T602 第八輪](2026-12-27_T602_r8.md) §5.3.1 發現，續訓前成功率高的 5 個 place 段邊界也全部下降。
place 的 8× 預算點離段起點只有 32 000 步，若 v1 在該處還沒恢復，縮放曲線的 8× 會被低估。

本項由同一起點各訓練一整段（112 000 步），回答：place 是否也應改用 v3？單次執行只能訓練 4 段，分兩次：

| 子項 | 內容 |
|---|---|
| **F009a（本次）** | 判定門檻（訓練前提交）；v3 三條鏈＋v1 {both}；驗證集評估 |
| F009b | T602 第九輪訓練 v1 {miss} 的同一段後，完成 3 鏈配對比較與給 Dof 的協定建議 |

v1 {both} 就是 T602 的正式訓練段。

## 2. 模型與參數

* 起點：T602 第八輪結束的 place_s0／s1（448 000 步）與 place_s2（336 000 步），權重與 40 000 筆轉移取自 git {S.REF}。
* 兩組相同：續訓種子 σ = s + 100k（k 為段序）、示範 16 000 筆、critic_target ← critic、Adam 動差歸零、SAC 超參數（`sixaxis/budget.py`）。
  只差 v3 在示範之後接回上一段最近 40 000 筆轉移（`run_session(carry="tail")`）。
* v3 在獨立目錄 `models/f009/` 訓練，不覆寫 T602 的檔案；段末另存 40 000 筆，若採用 v3 可直接接續。

### 2.1 主要量

A(組, 鏈) ＝ 段內 5 個等距時間點的策略，在驗證集 7000–7199（200 情境）成功率的平均。
三條鏈起點不同，故以離段起點的步數對齊：{PT}；前者為 place_s0／s1，後者為 place_s2。
間隔 20 000 步與 F008c 相同。同一情境重複評估彼此相關，區間以情境為群集（`stats.cluster_diff_ci`）。

### 2.2 判定（訓練前訂定，寫在 `scripts/f009_segment.py` 檔頭並單獨提交；F009b 使用）

| 判定 | 內容 |
|---|---|
| W1 整段較高 | A(v3) − A(v1)：3 鏈平均 ≥ +0.05、3 條鏈都 > 0、情境群集 95 % 區間下界 > 0 |
| W3 段末不較差 | 段末 v3 − v1，3 鏈合併配對差的 95 % 區間下界 ≥ −0.10 |
| 建議 | W1 且 W3 → 建議 place 改用 v3（由 Dof 決定）；其餘 → place 維持 v1 |

門檻值同 F008c。雜訊依據較弱：只有 place_s0／s1 有兩個可比的 v1 段，鏈內標準差合併 {n5['sd_within']:.3f}，
3 鏈平均差的標準誤約 {n5['se_diff']:.3f}（自由度 2），0.05 約為其 {0.05 / n5['se_diff']:.1f} 倍。

次要量只描述：續訓後變化（P1、P2 平均 − 起點）、P2 的 v3 − v1（8× 預算點在段內的位置）、評估集恢復步數、段末品質。

## 3. 可重現指令

```bash
export F009_CACHE=/tmp/f009_cache
PYTHONPATH=.:scripts python3 scripts/f009_segment.py --train     # 4 段平行（已完成的段會跳過；重跑須先還原起點的檔案）
PYTHONPATH=.:scripts python3 scripts/f009_segment.py --eval      # 驗證集評估與彙總
PYTHONPATH=.:scripts python3 scripts/f009_segment.py --speed     # 關節速度峰值（併入同一份 JSON）
PYTHONPATH=.:scripts python3 scripts/f009_media.py               # 圖與動畫
PYTHONPATH=.:scripts python3 scripts/f009_write_md.py {tag}
python3 -m pytest tests/test_budget.py -k "f009"
```

環境：{v['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}。

## 4. 執行序列

1. 載入起點權重 → 示範 16 000 筆 →（v3）接回 40 000 筆 → 訓練 112 000 步；每 10 000 步評估並存快照（不入庫）。
2. 4 段平行，最長 {wall:.1f} 分鐘、共 {core:.2f} 核·時（每步 {ms[0]:.1f}–{ms[1]:.1f} ms）{"，在 40 分鐘上限內。" if wall <= 40 else "，超過 40 分鐘上限；段長是 T602 協定的一部分，不切段。"}
3. 起點 3 個策略與 4 段 × 6 個快照，各 200 個驗證情境，共 {200 * (3 + 4 * 6):,d} 回合（{M['eval_wall_s'] / 60:.0f} 分鐘）。

## 5. 量化結果

### 5.1 驗證集成功率（200 情境）

| 組別 | 鏈 | 起點 | {' | '.join(S.POINTS)} | A（5 點平均） | 段末（Wilson 95 %） |
|---|---|---:|{'---:|' * 5}---:|---:|
{val_rows(M)}

### 5.2 續訓後變化（P1、P2 平均 − 起點）

| 組別 | 鏈 | 差 [95 %，情境群集] |
|---|---|---|
{dip_rows(M)}

### 5.3 v3 與 v1 的同鏈比較（目前只有 {both}）

| 量 | v3 − v1 [95 %] |
|---|---|
| 段內平均 A | {ci(seg)} |
| P2（8× 預算點的段內位置；v1 成 v3 敗 {p8['n10']}／v1 敗 v3 成 {p8['n01']}，McNemar p = {p8['p']:.3g}） | {ci(p8)} |
| 段末（v1 成 v3 敗 {end['n10']}／v1 敗 v3 成 {end['n01']}，McNemar p = {end['p']:.3g}） | {ci(end)} |

只有 1 條鏈，不作判定。{p2_note}

### 5.4 訓練紀錄與評估集（50 情境，每 10 000 步）

| 組別 | 鏈 | 步數 | wall [分] | ms／步 | 續訓前 2 次 | 續訓後 2 次 | 差 | 恢復步數 | 段內平均 |
|---|---|---|---:|---:|---|---|---:|---:|---:|
{train_rows(M)}

恢復步數＝續訓後第一次評估 ≥ 續訓前 2 次平均時離邊界的步數。同鏈 v1 過去各段（第 2 段起）的段內平均：
{'、'.join(f"{c} {'／'.join(f'{x:.3f}' for x in prev[c])}" for c in ch)}。

段內逐次評估（第 1 次離段起點 2 000／4 000 步，之後每 10 000 步；place_s2 的段末 448 000 步不在評估點上）：

{curve_rows(M)}

### 5.5 段末策略（驗證集）

| 組別 | 鏈 | 成功率 | 碰撞回合 | 成功者週期 [s] | 成功者放置誤差 [mm] |
|---|---|---|---:|---:|---:|
{end_rows(M)}

關節曲線（§6）出現超過模型速度上限 {M['speed'][0]['limit_deg_s']:.0f} deg/s 的峰值，故另查前 {M['speed'][0]['n']} 個驗證情境（每控制步取樣）：

| 策略 | 有關節超過上限的回合 | 各回合峰值的中位數 [deg/s] | 最大峰值 [deg/s] |
|---|---:|---:|---:|
{speed_rows(M)}

RL 環境的限制只有 TCP 速度與力矩飽和，沒有關節速度上限。上列成功率沒有排除這些回合。

### 5.6 v3 的成本

| 項目 | 數值 |
|---|---:|
| 每段轉移存檔 | {min(tb):.2f}–{max(tb):.2f} MB |
| 接回 40 000 筆的時間 | {min(kb):.2f}–{max(kb):.2f} s |
| 本段之後 place 剩餘 {M['remaining_place']} 段全用 v3 的 repo 增加量 | 約 {np.mean(tb) * M['remaining_place']:.0f} MB |

## 6. 圖表與動畫

![學習曲線與驗證集成功率](../media/{tag}_curves.png)

![段內平均與續訓後變化](../media/{tag}_effect.png)

動畫（{M['anim']['chain']}，左：v1；右：v3；皆為段末 {S.BOUNDS[M['anim']['chain']][1]:,d} 步）：[MP4](../media/{tag}.mp4)、[GIF](../media/{tag}.gif)

![動畫](../media/{tag}.gif)

情境選法：第一個「v1 敗、v3 成」與第一個「v1 成、v3 敗」的驗證情境，不代表比例。{anim_text(M)}。

![關節角、速度、力矩與物件誤差](../media/{tag}_joint_curves.png)

## 7. 測試

`tests/test_budget.py` 新增 2 項：時間點對齊、門檻與雜訊依據可由入庫紀錄重算、未齊全時不判定；
報告 JSON 可由逐情境成敗重算，且報告可由 JSON 逐字重建。全套：{tests}，`ruff check .` 通過。

## 8. 問題與限制

* v1 只有 1 條鏈，本報告不能回答 place 是否該改用 v3。
* 每格 1 次執行。F008b 中只換續訓種子就使續訓後 20 000 步的下降量相差最多 0.227，整段平均的變異較小，但仍是主要的不確定來源。
* P2 與段末都是單一時間點，受同一次執行內的擺動影響（相鄰時間點最多變動 {sw:.3f}）；評估情境的區間不含這項變異。
* 三條鏈的起點步數不同（s2 少 112 000 步），合併時視為同一種邊界。
* 起點的驗證集成功率已高，v3 能提高的空間有上限；A 差距的大小不可直接與 randplace 比較。
* 部分 RL 回合的關節速度超過模型上限（§5.5），先前的 T207 比較只列力矩使用率；完整稽核列為 F010。
* 驗證集只用來選協定，成功率不可與 T207 測試情境上的數字直接比較。都是模擬結果。

## 9. 結論

1. **v3 整段訓練完成**：3 條鏈的段內平均 A 為 {'／'.join(f"{C['A']['v3'][c]:.3f}" for c in ch)}，段末 {'／'.join(f"{V['v3'][c][S.END]['rate']:.3f}" for c in ch)}，起點 {'／'.join(f"{V['start'][c][S.START]['rate']:.3f}" for c in ch)}。
2. **v3 續訓後**：P1、P2 平均與起點相差 {ci(d3)}（3 鏈合併），{dropped(d3)}。段末與起點相差 {ci(e3)}。評估集恢復步數 {rec}。
3. **同鏈對照只有 {both}**：段內平均 v3 − v1 為 {ci(seg)}，{verb(seg)}；續訓後變化 v3 {ci(dd3[both])}、v1 {ci(dd1[both])}；
   v1 的評估集恢復步數 {f'{rec1:,d}' if rec1 is not None else '段內未恢復'}。P2（8× 預算點的段內位置）v3 − v1 為 {ci(p8)}（McNemar p = {p8['p']:.3g}）{"，與段內平均方向相反" if opposite else ""}。
   段末差 {ci(end)}，{verb(end)}。單一鏈不作判定。
4. **T602 的 place 維持 v1**，協定建議待 F009b。

### 後續

* **F009b**：`t602_train.py place_s0 place_s1 <另 2 鏈> --snap-dir $F009_CACHE/v1`，接著
  `f009_segment.py --eval --tag <日期>_F009b --pairs v1:place_s0,v1:place_s1 --merge {tag}`，再依 §2.2 判定。
* **給 Dof**：place 目前不需要決定。randplace 是否改用 v3 仍待決定（F008c2 建議改用）。
"""


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else S.TAG
    md = S.DATA.parent / f"{tag}.md"
    md.write_text(main(tag, sys.argv[2] if len(sys.argv) > 2 else "（測試結果待填）"))
    print(md, len(md.read_text()))
