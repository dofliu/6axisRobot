"""F008a 測試報告（JSON → Markdown）：結論的判定句由資料產生。

PYTHONPATH=.:scripts python3 scripts/f008_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import numpy as np
from f008_probe import OUT, ROOT, TAG

M = json.loads(OUT.read_text())
CH = M["chains"]
V, S, A = M["val"], M["storage"], M["anim"]
MD = ROOT / "docs" / "test-reports" / f"{TAG}.md"


def sg(x: float, n: int = 3) -> str:
    return f"{x:+.{n}f}".replace("-", "−")


def pv(p: float) -> str:
    return f"{p:.3g}" if p >= 1e-3 else f"{p:.1e}"


def ci(e: dict) -> str:
    return f"{sg(e['diff'])} [{sg(e['lo'])}, {sg(e['hi'])}]"


def d_rows() -> list[str]:
    rows = []
    for c, r in CH.items():
        D, q = r["D"], r["qa"]
        rows.append(f"| {c} | {r['before'][0]:.2f}／{r['before'][1]:.2f} | {sg(D['v1_s500'])} | {sg(D['v1_s550'])} | "
                    f"{sg(D['refill40k_s500'])} | {sg(D['refill40k_s550'])} | "
                    f"{sg(q['buf20k'])} | {sg(q['buf40k'])} | {sg(q['reset_buf'])} |")
    m, q = M["mean"]["D"], M["mean"]["qa_D"]
    rows.append(f"| **平均** | | {sg(m['v1_s500'])} | {sg(m['v1_s550'])} | {sg(m['refill40k_s500'])} | "
                f"{sg(m['refill40k_s550'])} | {sg(q['buf20k'])} | {sg(q['buf40k'])} | "
                f"{sg(q['reset_buf'])} |")
    return rows


def g_rows() -> list[str]:
    rows = []
    for c, r in CH.items():
        g = r["gain"]
        rows.append(f"| {c} | {sg(g['refill40k_s500'])} | {sg(g['refill40k_s550'])} | {sg(r['gain_refill40k_mean'])} | "
                    f"{sg(r['qa']['buf40k'] - r['D']['v1_s500'])} | "
                    f"{sg(r['qa']['reset_buf'] - r['D']['v1_s500'])} |")
    g = M["mean"]["gain"]
    v1, q = M["mean"]["D"]["v1_s500"], M["mean"]["qa_D"]
    rows.append(f"| **平均** | {sg(g['refill40k_s500'])} | {sg(g['refill40k_s550'])} | "
                f"{sg((g['refill40k_s500'] + g['refill40k_s550']) / 2)} | "
                f"{sg(q['buf40k'] - v1)} | {sg(q['reset_buf'] - v1)} |")
    return rows


def curve_rows() -> list[str]:
    rows = []
    for c, r in CH.items():
        cs = [("v1，σ（QA）", r["qa"]["v1_curve"])] + [
            (n, r["runs"][k]["curve"]) for n, k in (("v1，σ'", "v1_s550"), ("收集 40k，σ", "refill40k_s500"),
                                                     ("收集 40k，σ'", "refill40k_s550"))]
        rows += [f"| {c} | {n} | " + " | ".join(f"{p['success_rate']:.2f}" for p in cv) + " |" for n, cv in cs]
    return rows


VN = {"start": "續訓前（690 000 步）", "v1_s550": "v1，σ'", "refill40k_s550": "收集 40k，σ'",
      "refill40k_s500": "收集 40k，σ"}


def val_rows() -> list[str]:
    rows = []
    for r, n in VN.items():
        e = [V["rates"][c][r] for c in CH]
        m = V["means"][r]
        rows.append(f"| {n} | " + " | ".join(f"{x['rate']:.3f} [{x['wilson'][0]:.3f}, {x['wilson'][1]:.3f}]" for x in e)
                    + f" | {m['mean']:.3f} ± {m['std']:.3f} |")
    return rows


def pair_rows() -> list[str]:
    rows = []
    for k, v in V["pairs"].items():
        a, b = k.split("->")
        p, s = v["pooled"], v["seed_diff"]
        rows.append(f"| {VN[a]} → {VN[b]} | " + " | ".join(sg(v["per_chain"][c]["diff"]) for c in CH) +
                    f" | {ci(p)} | {p['n10']}／{p['n01']} | {pv(p['p'])} | {sg(s['mean'])} [{sg(s['ci'][0])}, {sg(s['ci'][1])}] |")
    return rows


def verdict() -> str:
    e, md, q = M["effective"], M["mean"]["D"], M["mean"]["qa_D"]
    g1 = [r["gain"]["refill40k_s500"] for r in CH.values()]
    g2 = [r["gain"]["refill40k_s550"] for r in CH.values()]
    gm = [r["gain_refill40k_mean"] for r in CH.values()]
    npos = sum(x > 0 for x in g1 + g2)
    p, s0, s1 = (V["pairs"][k]["pooled"] for k in ("v1_s550->refill40k_s550", "start->refill40k_s550",
                                                   "start->refill40k_s500"))
    rmax = max(abs(d) for d in M["v1_replicate_diff"].values())
    buf0 = CH["rand_s0"]["qa"]["buf40k"] - CH["rand_s0"]["D"]["v1_s500"]
    ok = e["primary_refill40k_s500"] and e["replicated_refill40k"]
    yes = {True: "成立", False: "**不成立**"}
    out = [
        f"1. **事先訂定的判定**：主要判定{yes[e['primary_refill40k_s500']]}（σ 的 gain {'／'.join(map(sg, g1))}，"
        f"門檻為 3 條鏈都 ≥ +0.10）；重複試驗判定{yes[e['replicated_refill40k']]}"
        f"（兩個 σ 平均 {'／'.join(map(sg, gm))}）。"
        + ("重新收集 40 000 筆可作為協定。" if ok else "因此不建議以「重新收集 40 000 筆」取代 v1。"),
        f"2. **有部分作用但不足**：gain 在 {npos}/6 個執行為正；驗證集 200 情境 × 3 鏈上，+20 000 步時比 v1（σ'）高 {ci(p)}"
        f"（McNemar p = {pv(p['p'])}），但仍比續訓前低：σ' {ci(s0)}、σ {ci(s1)}。",
        f"3. **單次執行的變異不可忽略**：只換續訓種子，D(v1) 就相差最多 {rmax:.3f}，超過 0.10 的門檻。"
        f"QA「存檔 40 000 筆達門檻」同樣是每格一次執行（rand_s0 的 gain 只有 {sg(buf0)}），應視為暫定結果；"
        "後續比較改以驗證集 200 情境為主要量，並保留重複試驗。",
        f"4. **資料量是下一個要檢查的因素**：全緩衝（138 000 筆線上轉移）的 D 平均為 {sg(q['reset_buf'])}，兩種 40 000 筆的作法"
        f"（存檔 {sg(q['buf40k'])}、收集 {sg(md['refill40k_s500'])}／{sg(md['refill40k_s550'])}）都仍下降，以上述的單次變異無法分出兩者高下。"
        "是筆數不足，還是收集資料只來自單一策略，本試驗無法區分。",
    ]
    return "\n".join(out)


def main(pytest: str) -> str:
    v = M["versions"]
    rep = "／".join(f"{c} {sg(d)}" for c, d in M["v1_replicate_diff"].items())
    rmax = max(abs(d) for d in M["v1_replicate_diff"].values())
    rr = [r["D"]["refill40k_s550"] - r["D"]["refill40k_s500"] for r in CH.values()]
    chk = sum(r["check_identical"] for r in CH.values())
    T, rem = S["tail_total_MB"], S["remaining_segments"]
    on, rf = S["bytes_per_transition_online"], S["bytes_per_transition_refill"]
    ep = "；".join(f"情境 {e['seed']}：{e['run'].split('_')[0]} {'成功' if e['success'] else '失敗'}"
                  f"（終點誤差 {e['e_xy_mm']:.1f} mm、{e['steps']} 步、力矩使用率 {e['tau_ratio']:.2f}）" for e in A["episodes"])
    nl = "\n"
    refs = [r["runs"][k]["refill"] for r in CH.values() for k in ("refill40k_s500", "refill40k_s550")]
    ov = max(x["transitions"] for x in refs)
    return f"""# F008a 修正：T602 跨段回放緩衝協定 v3／v3r 與短程受控試驗

日期：2026-12-24（台北 14:37 排程，開發執行）｜相依：T602、QA 2026-12-23｜資料：[data/{TAG}.json](data/{TAG}.json)

## 1. 目的

T602 的分段訓練協定（v1）每段開始都清空回放緩衝，randplace 續訓後的評估集成功率因此下降；QA 2026-12-23 的 2×2 受控分解
把下降歸因於清空緩衝（保留緩衝的主效應 +0.30），不是 Adam／目標網路重設（−0.01），見 [QA 報告](../qa/2026-12-23.md)。
F008 要提供不清空的協定，並在整段（138 000 步、3 條鏈）比較。依本次實測（4 行程平行、每步 {S['learn_ms_per_step']:.0f} ms，含同時執行的單元測試負載），一段約需
{138 * S['learn_ms_per_step'] / 60:.0f} 分鐘，超過單次執行約 40 分鐘的訓練上限，故把 F008 拆成：

* **F008a（本報告）**：實作兩種跨段緩衝協定、測試、容量估計，並以 20 000 步的受控試驗檢查**不需入庫**的作法是否有效；
* **F008b**：依本報告結果，檢查重新收集的筆數（§9）；
* **F008c**：整段比較 v1 與選出的協定。

T602 的訓練在 Dof 決定前維持 v1，本次沒有推進任何 T602 訓練段。

## 2. 模型與參數（`sixaxis/budget.py`）

| 協定 | `run_session` 參數 | 第 k ≥ 1 段開始時的回放緩衝 | 跨段存檔 |
|---|---|---|---|
| v1（預設） | — | 示範 16 000 筆 | 權重 |
| v3 | `carry="tail"`，上一段 `save_tail=N` | 示範＋上一段最近 N 筆線上轉移（float16） | 權重＋轉移檔 `<鏈>_tail.xz` |
| v3r | `carry="refill"`，`refill=N` | 示範＋以 checkpoint 的隨機性策略重新收集 ≥ N 筆（不做梯度更新） | 權重 |

* **轉移檔**（`pack_tail`／`unpack_tail`／`restore_tail`）：obs、action、reward 轉 float16（溢位或非有限值報錯）；
  回合內 next_obs(i) = obs(i+1)，只另存不相等的列；各欄依時間排列、高低位元組分開後以 LZMA 壓縮。示範由同一組種子重新產生，不存。
  載入時檢查鏈名與步數等於本段起點，不符即拒絕。
* **重新收集**（`rltrain._warmup`）：回合種子 `refill_seed0(s, k)` = 1 000 000 + 1 000 000·s + 10 000·k 起，與示範（20 000 起）、
  評估集（5000–5049）、測試（1000–1199）、驗證（7000–7199）及其他段不重疊。收集的步數不計入 T602 的訓練步數，另記於紀錄的 `carry`。
* 兩者的差別：存檔的轉移來自上一段最後 N 步**逐步變化**的策略；重新收集的轉移全部來自段末的**同一個**策略。

### 2.1 受控試驗設計（`scripts/f008_probe.py`，判定門檻在執行前寫入腳本）

* 起點：第五輪提交（git {M['ref']}）的 rand_s0／s1／s2 checkpoint（{M['t0']:,d} 步），與 QA 的分支相同；續訓 20 000 步，
  在評估集（50 回合）評估 +4／+8／+10／+12／+16／+20 千步。
* 組別：v1、重新收集 40 000 筆；續訓種子 σ = s + 500（同 QA）與 σ' = s + 550（重複試驗；QA 每格只有一次）。
* 主要量 D＝6 次續訓後評估的平均 − 續訓前最後 2 次評估的平均；gain＝D(組) − D(v1)（同鏈、同 σ）。
* 主要判定（同 QA 選項 D 的門檻）：重新收集 40k 在 σ 的 gain 於 3 條鏈都 ≥ +0.10。重複試驗判定：兩個 σ 平均的 gain 於 3 條鏈都 ≥ +0.10。
* 原計畫另有只作描述的 100 000 筆組：4 行程平行時每步約 35 ms，全部執行會超過單次 40 分鐘的訓練上限，在該組開始執行之前移除；
  判定組別與門檻不變。
* 續訓 +20 000 步的策略另在**驗證集 7000–7199**（200 情境）評估。這一步是在選協定，所以沒有使用 T207 的 200 個測試情境。

## 3. 可重現指令

```bash
export F008_CACHE=/tmp/f008_cache
PYTHONPATH=. python3 scripts/f008_probe.py 4                          # 受控試驗（12 個執行，4 核）
PYTHONPATH=.:scripts python3 scripts/f008_report.py --eval --media    # 驗證集評估、圖與動畫
PYTHONPATH=.:scripts python3 scripts/f008_write_md.py                 # 本報告
python3 -m pytest tests/test_budget.py -k "tail or refill or v3 or v1"
```

環境：{v['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}。需完整 git 歷史（由 `git show {M['ref']}:…` 取 checkpoint）。

## 4. 執行序列

1. 載入權重 → critic_target ← critic、Adam 動差歸零 → 示範 16 000 筆 → （重新收集組）收集 N 筆 → 訓練 20 000 步。
2. 依序：v1（σ，前 4 000 步，對照 QA）→ 收集 40k（σ）→ v1（σ'）→ 收集 40k（σ'），各 3 條鏈。
3. 試驗 wall {M['wall_s'] / 60:.0f} 分鐘、{M['core_s'] / 3600:.2f} 核·時（4 核平行）。超過 40 分鐘的原因：本容器每步較慢，且開頭約 2 分鐘有 4 個
   前一次啟動遺留的行程搶核（已停止；它們沒有寫出任何結果，也不影響數值，只影響時間）。

## 5. 量化結果

### 5.1 與 QA 的對照

v1（σ）重跑前 4 000 步的評估（成功率、平均回報、溫度）與 QA 紀錄**逐位元相同 {chk}/3**，因此直接引用 QA 的 v1、存檔與全緩衝結果作為同起點、同 σ 的對照。

### 5.2 續訓後的下降 D（評估集）

| 鏈 | 續訓前 2 次 | v1，σ（QA） | v1，σ' | 收集 40k，σ | 收集 40k，σ' | 存檔 20k，σ（QA） | 存檔 40k，σ（QA） | 全緩衝，σ（QA） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{nl.join(d_rows())}

相對 v1 的 gain：

| 鏈 | 收集 40k，σ | 收集 40k，σ' | 收集 40k，兩 σ 平均 | 存檔 40k，σ（QA） | 全緩衝，σ（QA） |
|---|---:|---:|---:|---:|---:|
{nl.join(g_rows())}

* **重複試驗的變異**：只換續訓種子時 D(v1) 的差為 {rep}（最大 {rmax:.3f}），收集 40k 的差為 {'／'.join(sg(x) for x in rr)}。
  單一執行的 D 有這個量級的隨機性，QA 與本報告的單次差異都要以此為尺度解讀。

各次評估（評估集 50 回合，單次二項標準誤約 0.07）：

| 鏈 | 組別 | +4k | +8k | +10k | +12k | +16k | +20k |
|---|---|---:|---:|---:|---:|---:|---:|
{nl.join(curve_rows())}

### 5.3 +20 000 步的策略：驗證集 200 情境

| 策略 | rand_s0 | rand_s1 | rand_s2 | 3 鏈平均 ± 標準差 |
|---|---:|---:|---:|---:|
{nl.join(val_rows())}

腳本基準（`ScriptedRandPlacePolicy`）在同一批情境 {V['rates']['-']['scripted']['k']}/200。

| 比較（A → B） | rand_s0 | rand_s1 | rand_s2 | 合併配對差 [95 %] | A 成 B 敗／A 敗 B 成 | McNemar p | 鏈間平均 [t 95 %，n = 3] |
|---|---:|---:|---:|---|---:|---:|---|
{nl.join(pair_rows())}

配對差區間（Agresti & Min 2005）只含情境抽樣誤差；鏈間 t 區間含訓練種子差異，n = 3 時很寬。

### 5.4 容量與時間成本

| 項目 | 數值 |
|---|---:|
| 轉移檔每筆位元組（實際訓練的線上轉移，{len([1 for r in CH.values() for k in r['runs'] if not k.endswith('_check')])} 個執行，最小／平均／最大） | {on[0]:.1f}／{on[1]:.1f}／{on[2]:.1f} |
| 同上，重新收集的轉移 | {rf[0]:.1f}／{rf[1]:.1f}／{rf[2]:.1f} |
| v3 每段轉移檔（N = 40 000） | {S['tail40k_MB']:.2f} MB（QA 的 float16＋zlib 為 {S['qa_zlib_40k_MB']:.2f} MB） |
| v3 用於剩餘 {rem['randplace']} 個 randplace 段，git 歷史增加 | {T['rand_only']:.0f} MB |
| v3 用於剩餘全部 {sum(rem.values())} 段（以 randplace 的每筆大小估計） | {T['all']:.0f} MB |
| v3r 的 git 歷史增加 | 0 MB |
| v3r 收集速度（環境步，含策略推論） | {S['refill_ms_per_env_step']:.2f} ms／步 |
| v3r 收集 40 000 筆的時間 | {S['refill40k_s']:.0f} s（一段 138 000 步訓練時間的 {100 * S['refill40k_wall_frac']:.1f} %） |
| v3r 額外的環境互動 | 每段 +{100 * S['refill40k_env_frac']:.0f} %（40 000／138 000） |

* 收集時隨機性策略的回合成功率 {S['refill_success'][0]:.2f}–{S['refill_success'][1]:.2f}；以整回合收集，實際最多 {ov:,d} 筆。
* 完整緩衝改放 GitHub Releases（QA 的選項 E，每段 57 MB）：{rem['randplace']} 段約 {57 * rem['randplace'] / 1000:.1f} GB，屬對外發布檔案、需 Dof 同意；v3r 不需要它。

## 6. 圖表與動畫

![續訓後的學習曲線](../media/{TAG}_curves.png)

![下降量與驗證集成功率](../media/{TAG}_effect.png)

動畫（{A['chain']}，左：v1；右：收集 40k；皆為續訓 +20 000 步、σ'）：[MP4](../media/{TAG}.mp4)、[GIF](../media/{TAG}.gif)

![動畫](../media/{TAG}.gif)

情境選法：驗證集中第一個「v1 敗、收集成」與第一個「v1 成、收集敗」的情境各一（沒有後者則省略），用來展示兩種不一致，不代表比例。{ep}。

![關節角、速度、力矩與物件誤差](../media/{TAG}_joint_curves.png)

## 7. 測試

`tests/test_budget.py` 新增 8 項：

* 轉移檔往返（N = 1／25／60／超過現有筆數）：連續量等於原值的 float16、旗標相同、不含示範、不動到緩衝原內容；
* 溢位、NaN、無線上轉移、容量不足、緩衝繞回都報錯；重新收集的種子區間互不重疊；
* `save_tail` 不影響訓練：兩段 v1 的 checkpoint 與學習曲線逐位元相同，v1 紀錄不多出欄位；
* v3 第 1 段的緩衝＝示範｜上一段最近 N 筆（float16）｜本段，存檔不屬於本段起點時拒絕接續；
* v3r 重跑逐位元相同、第 0 段等同 v1、收集筆數不計入訓練步數。

另外以修改前的程式（git worktree）與修改後的程式各跑兩段 randplace（300＋300 步），checkpoint 張量、7 個評估點與紀錄欄位完全相同。
全套：{pytest}

## 8. 問題與限制

* 只測 1 個邊界（{M['t0']:,d} 步）、3 條鏈、續訓 20 000 步；整段的效果與恢復步數由 F008c 判定。存檔與全緩衝的 σ' 沒有重複試驗。
* 收集組與存檔組相差的不只是「是否入庫」：收集的資料來自單一策略、且多用了環境互動。以環境步數為橫軸的縮放曲線須把收集步數另列；以核·時為橫軸則已含在 wall 內。
* 下降的機制（critic 只在示範分布上更新）仍是推測，本試驗只顯示補回線上分布的資料後下降如何改變，沒有直接量測 critic 誤差。
* place 沒有觀察到邊界下降，未測；協定若要對兩個任務一致，place 也應使用同一 `carry`。
* 訓練與本報告的試驗都是模擬結果。

## 9. 結論

{verdict()}

### 後續

* **F008b（下次）**：同一起點，重新收集 138 000 筆（與一段的線上資料等量），主要量改為驗證集 200 情境；若與全緩衝相當，即得到不需入庫的協定。
* **F008c**：整段比較 v1 與選出的協定（續訓後下降、恢復步數、段末成功率）。起點取 T602 第六輪結束的 828 000 步：
  第六輪照 v1 訓練並加 `--save-tail 40000`（不影響訓練結果），存檔組就不必為了取得轉移而重跑一段。
* **給 Dof**：目前不需要在 v1 與存檔協定之間作決定，T602 維持 v1；F008c 完成後再提供整段的比較結果。
"""


if __name__ == "__main__":
    assert np.isfinite(M["wall_s"])
    MD.write_text(main(sys.argv[1] if len(sys.argv) > 1 else "（未填）"), encoding="utf-8")
    print(MD, len(MD.read_text().splitlines()))
