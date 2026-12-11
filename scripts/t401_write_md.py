"""由 T401 JSON 產生繁體中文測試報告，並更新 README.md 的分層表（數字全部取自實際 pytest 執行）。

用法：PYTHONPATH=. python3 scripts/t401_write_md.py   # 讀 docs/test-reports/data/<TAG>.json
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = os.environ.get("T401_TAG", "2026-12-11_T401")
DATE = TAG.split("_")[0]
D = json.loads((ROOT / "docs" / "test-reports" / "data" / f"{TAG}.json").read_text())
TIERS = ("fast", "slow", "model")
MEDIA = f"../media/{TAG}"
SLOW_S = 3.0


def _fn(k: str) -> str:
    return k.split("[")[0]


def _mmss(s: float) -> str:
    return f"{s / 60:.1f} 分（{s:.0f} s）"


base, runs, tiers = D["baseline"], D["runs"], D["tiers"]

# ---- 分界掃描（以函式為單位；model 層固定另計） ----
fn_t: dict[str, list[float]] = defaultdict(list)
for k, t in base["tests"].items():
    fn_t[_fn(k)].append(t)
is_model = {_fn(k) for k, v in tiers.items() if v == "model"}
scan = []
for thr in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 10.0):
    slow = {f for f, v in fn_t.items() if max(v) >= thr and f not in is_model}
    fast = [f for f in fn_t if f not in slow and f not in is_model]
    scan.append((thr, sum(len(fn_t[f]) for f in fast), sum(sum(fn_t[f]) for f in fast),
                 sum(len(fn_t[f]) for f in slow), sum(sum(fn_t[f]) for f in slow)))
model_base = sum(sum(fn_t[f]) for f in is_model if f in fn_t)
model_base_n = sum(len(fn_t[f]) for f in is_model if f in fn_t)

# ---- 各層執行 ----
rows = []
for t in TIERS:
    r = runs[t]
    o = r["outcomes"]
    rows.append(f"| `{t}` | {r['n']} | {o['passed']} | {o['skipped']} | {o['failed'] + o['error']} | "
                f"{r['sum_s']:.1f} | {_mmss(r['wall_s'])} | `{r['cmd']}` |")
if "model_np246" in runs:
    r = runs["model_np246"]
    o = r["outcomes"]
    rows.append(f"| `model`（numpy {r['numpy']}） | {r['n']} | {o['passed']} | {o['skipped']} | {o['failed'] + o['error']} | "
                f"{r['sum_s']:.1f} | {_mmss(r['wall_s'])} | `PYTHONPATH=<numpy 2.4.6>:. python3 -m pytest -m model` |")
tier_tab = "\n".join(rows)
total_wall = sum(runs[t]["wall_s"] for t in TIERS)  # 三層各一次（不含 numpy 2.4.6 的 model 重跑）
total_n = sum(runs[t]["n"] for t in TIERS)
all_tiers = {k: v for k, v in tiers.items()}
cnt = {t: sum(v == t for v in all_tiers.values()) for t in TIERS}


def _top(t, n=10):
    items = sorted(runs[t]["tests"].items(), key=lambda kv: -kv[1])[:n]
    return "\n".join(f"| {v:.1f} | `{k}` |" for k, v in items)


# fast 層單獨執行 vs 基準中同一批測試（模組 fixture 歸屬移轉、快取）
fast_run = runs["fast"]["tests"]
same = [k for k in fast_run if k in base["tests"]]
fast_base_same = sum(base["tests"][k] for k in same)
fast_run_same = sum(fast_run[k] for k in same)
shift = sorted(((fast_run[k] - base["tests"][k], k) for k in same), reverse=True)[:5]
shift_tab = "\n".join(f"| `{k}` | {base['tests'][k]:.2f} | {fast_run[k]:.2f} | {d:+.2f} |" for d, k in shift)
max_fast = max(fast_run.values())
over_hint = [k for k, v in fast_run.items() if v >= 5.0]

# ---- model 層 ----
props = runs["model"].get("props", {})
props46 = runs.get("model_np246", {}).get("props", {})
R = D["regress"]
gates = [(k.split("::")[-1], float(v["success_rate"]), float(v["threshold"])) for k, v in props.items()
         if "success_rate" in v]
modes = {}
for pr in (props, props46):
    for k, v in pr.items():
        if "mode" in v:
            modes.setdefault(v["mode"], 0)
            modes[v["mode"]] += 1
reg_rows = []
for key, r53 in R["2.5.3"].items():
    r46 = R["2.4.6"][key]
    fl = r53["flips"]
    reg_rows.append(f"| {key} | {r46['ref']}/20 | {r46['got']}/20（{len(r46['flips'])}） | {r53['got']}/20 | "
                    f"{len(fl)}{'（' + ', '.join(map(str, fl)) + '）' if fl else ''} |")
reg_tab = "\n".join(reg_rows)
n_flip = sum(len(v["flips"]) for v in R["2.5.3"].values())
n_flip46 = sum(len(v["flips"]) for v in R["2.4.6"].values())
n_models_flip = sum(bool(v["flips"]) for v in R["2.5.3"].values())
net = sum(v["got"] - v["ref"] for v in R["2.5.3"].values())
max_flip = max(len(v["flips"]) for v in R["2.5.3"].values())
max_drop = max(v["ref"] - v["got"] for v in R["2.5.3"].values())
pyt_same = sum(json.loads(v["flips"]) == R["2.5.3"][k.split("[")[-1].rstrip("]")]["flips"]
               for k, v in props.items() if "flips" in v)
g46 = {k.split("::")[-1]: float(v["success_rate"]) for k, v in props46.items() if "success_rate" in v}
gate_tab = "\n".join(f"| `{n}` | {s:.2f} | {g46.get(n, float('nan')):.2f} | {t:.2f} | {min(s, g46.get(n, s)) - t:+.2f} |"
                      for n, s, t in sorted(gates))
model_mods = sorted({k.split("::")[0] for k, v in tiers.items() if v == "model"})
m46 = runs.get("model_np246")

scan_tab = "\n".join(f"| {thr:g}{'（採用）' if thr == SLOW_S else ''} | {nf} | {sf:.1f} | {ns} | {ss:.1f} |"
                     for thr, nf, sf, ns, ss in scan)
slow_fns = {_fn(k) for k, v in tiers.items() if v == "slow"}
mixed = {f: [t for t in fn_t[f] if t < SLOW_S] for f in slow_fns if f in fn_t and min(fn_t[f]) < SLOW_S}
mixed_s = sum(sum(v) for v in mixed.values())
env = D["env"]
o = base["outcomes"]

md = f"""# T401 測試分層：pytest 標記 fast／slow／model

日期：{DATE}（台北 14:37 排程，開發執行）｜相依：無｜狀態：完成 [x]

## 1. 目的

全套 pytest 已達 {base['n']} 項、單行程 {_mmss(base['wall_s'])}，每次開發與 QA 都要整套跑完才能推送，
日常修改缺少「幾分鐘內有回饋」的子集；已訓練模型的門檻測試也混在一般測試中，模型檔若日後移出 git（LFS／Releases）
就無法區分。本項把測試分成互斥的三層，並讓分層**可量測、可自我檢查**：

* `fast`：全層 < 5 分鐘（ROADMAP 完成條件）；
* `slow`：長時間的整合、班次、逐位元迴歸重播與訓練煙霧測試；
* `model`：讀取 `models/*.zip` 的已訓練模型門檻回歸——並補上「所有已提交模型 vs 報告逐回合紀錄」的同種子回歸。

## 2. 方法與參數

### 2.1 分層規則（`tests/conftest.py`）

| 項目 | 內容 |
|---|---|
| 標記註冊 | `pyproject.toml` `markers`（fast/slow/model）＋ `addopts = "--strict-markers"`（拼錯標記即報錯） |
| 互斥分層 `tier_of` | model > slow > fast；明確標 fast 又標 slow/model 視為錯誤（`UsageError`） |
| 自動 fast | `pytest_collection_modifyitems` 以 `tryfirst=True` 在 mark 外掛的 `-m` 選取**之前**替未標 slow/model 的項目加 `fast`，所以新測試預設進 fast 層 |
| slow 分界 | 未分層基準執行中，測試函式任一參數化項（setup＋call＋teardown）≥ **{SLOW_S:g} s** → 整個函式標 `@pytest.mark.slow`（同函式的參數化項不拆層） |
| model 判定 | 讀取 `models/*.zip` 的測試明確標 `@pytest.mark.model`；同時標 slow 歸 model |
| 自我檢查（guard） | `sys.addaudithook` 監看 `open` 事件：非 model 層測試在執行期間開啟 `models/*.zip` → teardown 報錯（`models/*_log.json` 等文字紀錄不算）。所以 `-m "not model"` 在沒有模型檔的 checkout 也能完整執行 |
| 終端摘要 | 每次執行結束列出「T401 測試分層」：各層項數、測試時間合計、最長；fast 單項 ≥ 5 s 提示改標 slow、fast 合計 > 300 s 警告 |
| 分層傾印 | 環境變數 `SIXAXIS_TIER_DUMP=<檔>` 時把 {{nodeid: tier}} 寫成 JSON（`scripts/t401_tiers.py` 與自我檢查測試使用） |

分界 3 s 的由來：fast 層總時間必須 < 300 s。以基準執行的逐項耗時（函式為單位、model 層另計）掃描分界：

| 分界 [s] | fast 項數 | fast 合計 [s] | slow 項數 | slow 合計 [s] |
|---|---|---|---|---|
{scan_tab}

10 s（常見的「慢測試」直覺分界）會讓 fast 合計 {scan[-1][2]:.0f} s，超過上限；5 s 也已 {scan[-2][2]:.0f} s。
3 s 的 fast 合計 {scan[2][2]:.0f} s，保留約 {(300 - scan[2][2]) / 300 * 100:.0f} % 餘裕給較慢或忙碌的機器
（QA 紀錄中全套在並行負載下比單獨執行慢 1.2–1.4 倍）。3 s 附近沒有明顯間隙（2.9 s 與 3.0 s 都有），
分界附近的抖動只影響少數項，所以提示門檻另設 5 s。

### 2.2 model 層

* **既有門檻測試**（各任務最佳模型、種子 1000–1019 成功率 ≥ 門檻）改標 model，並以 `record_property` 記錄實測成功率：
  `test_rltrain`（sac_ee、全部 `*_best.zip` 載入與大小）、`test_rlpick`、`test_rlplace`、`test_rlrand`、`test_rlobst`、`test_asym`（由 T205 模型建非對稱 SAC）。
* **新增同種子回歸 `tests/test_models.py`**：所有已提交且有 200 情境逐回合紀錄的模型（T207a 的 `compare.RL_MODELS` 14 個、T205 無 DR 組 3 個（DR 測試環境）、
  T302b 感知組 3 個（真值觀測 gt））在種子 1000–1019（報告 200 組測試情境的前 20 組）以 `compare.run_compare_episode` 重跑（推論單執行緒，結束後還原），
  與報告 JSON 的同種子成功旗標比較。判準依 numpy 版本：
  * **有快照的版本逐回合完全相同**：2.4.6＝報告原始版本（5.3：與報告 {n_flip46} 翻轉）；2.5.3（容器預裝）＝報告旗標在本項實測的翻轉種子上取反
    （快照存於本報告 JSON 的 `regress`，pytest 內與獨立執行 {pyt_same}/20 相同）；
  * 其他版本：成功數 ≥ 參考 − 2、翻轉 ≤ 4。依據是唯一的跨版本資料（2.4.6 → 2.5.3：每模型翻轉 ≤ {max_flip}、成功數最多少 {max_drop}），界限取兩倍。
  這檢驗的是「環境／控制／包裝程式改動後，已訓練模型的行為仍與報告一致」，不是能力門檻（例如 sac_pick_s1 的參考值本來就是 0/20）。
  參考資料與快照齊全性 `test_reference_rows_complete` 不讀模型檔，屬 fast 層。

### 2.3 自我檢查測試（`tests/test_tiers.py`，fast 層）

1. `tier_of` 規則（含衝突報錯）；2. 標記已註冊且 strict；3. 稽核 hook 只記錄 `models/*.zip`（暫存模型、訓練紀錄、檔案描述子、其他事件不記；真正的 `open` 呼叫經過 hook）；
4. 子行程 `--collect-only -m fast`＋分層傾印：每個測試恰屬一層、`-m fast` 選到的集合**等於** fast 層（驗證 `tryfirst` 自動標記在選取前生效）、
名稱含 trained／saved_models／same_seed／from_standard 的測試全在 model 層、三層皆非空。

另以臨時探針測試確認 guard 會攔截（未標 model 的測試直接開啟 `models/ppo_ee_best.zip` → teardown `ERROR`；標 model 者以 SB3 `load` 讀取 → 通過），
並確認 SB3 `load` 會觸發 `open` 稽核事件（探針檔已刪除，未入庫）。

## 3. 可重現指令

```bash
python3 -m pytest -q --junitxml=/tmp/full.xml                         # 未分層基準（本次在分層前的 {base['git']} 上執行）
PYTHONPATH=. python3 scripts/t401_tiers.py --baseline /tmp/full.xml --baseline-wall <牆鐘秒數>
PYTHONPATH=. python3 scripts/t401_tiers.py --propose /tmp/full.xml     # 列出 ≥ 3 s 卻在 fast 層的測試（分層檢查）
PYTHONPATH=. python3 scripts/t401_tiers.py --run fast model slow       # 依序單行程執行三層並量牆鐘（≈ {total_wall / 60:.0f} 分）
PYTHONPATH=<numpy 2.4.6 目錄>:. python3 scripts/t401_tiers.py --regress  # 同種子回歸（不經 pytest），以 numpy 版本為鍵寫入 regress
PYTHONPATH=. python3 scripts/t401_tiers.py --regress                   # 同上，numpy 2.5.3
PYTHONPATH=<numpy 2.4.6 目錄>:. python3 scripts/t401_tiers.py --run model --key model_np246
PYTHONPATH=. python3 scripts/t401_tiers.py --plots                     # 圖與動畫
PYTHONPATH=. python3 scripts/t401_write_md.py                          # 本報告＋README 分層表
python3 -m pytest -m fast        # 日常（{_mmss(runs['fast']['wall_s'])}）
python3 -m pytest -m slow        # {_mmss(runs['slow']['wall_s'])}
python3 -m pytest -m model       # {_mmss(runs['model']['wall_s'])}
python3 -m pytest -m "not model" # 無模型檔的 checkout
```

環境：Python {env['python']}、numpy {env['numpy']}、torch {env.get('torch', '?')}、{env['cpus']} 核容器；三層量測依序執行、期間無其他負載。
numpy 2.4.6 以 `python3 -m pip install --target <目錄> --no-deps numpy==2.4.6` 裝在獨立目錄，執行時以 `PYTHONPATH` 前置（其餘套件不變）。

## 4. 指令序列

1. 在未修改的 `{base['git']}` 上跑全套（`--durations=0 --junitxml`）：{o['passed']} passed、牆鐘 {_mmss(base['wall_s'])}、測試時間合計 {base['sum_s']:.1f} s。
2. 解析 junit（每項 setup＋call＋teardown），以函式為單位掃描分界 → 選 3 s，替 88 個函式加 `@pytest.mark.slow`（`test_shiftfault.py` 補 `import pytest`）。
3. 7 個讀模型檔的既有測試加 `@pytest.mark.model`；新增 `tests/test_models.py`（20 個同種子回歸＋1 個參考齊全性）、`tests/test_tiers.py`（4 項）。
4. `scripts/t401_tiers.py --propose` 對照基準：無 ≥ 3 s 的 fast 測試。
5. `--run fast model slow`：三層依序各自一個 pytest 行程，量牆鐘與逐項耗時（當時 model 層判準為「≥ 參考 − 1、翻轉 ≤ 2」，20/20 通過但 2.5.3 有翻轉）。
6. 追查翻轉：`--regress` 在 numpy 2.4.6 與 2.5.3 下各跑一次 400 回合 → 2.4.6 與報告 0 翻轉、2.5.3 與 pytest 內結果相同 → 翻轉全部來自 numpy 版本。
7. model 層改為版本快照逐回合精確比對（未知版本用容許值），在 2.5.3 與 2.4.6 下各重跑一次 `-m model`。

## 5. 量化結果

### 5.1 各層執行（{total_n} 項＝收集 {len(all_tiers)} 項：fast {cnt['fast']}／slow {cnt['slow']}／model {cnt['model']}）

| 層 | 項數 | passed | skipped | failed/error | 測試時間合計 [s] | 牆鐘 | 指令 |
|---|---|---|---|---|---|---|---|
{tier_tab}

* **fast 層牆鐘 {_mmss(runs['fast']['wall_s'])} < 5 分鐘**（含收集與匯入 torch/pybullet），佔全部 {runs['fast']['n'] / total_n * 100:.0f} % 的項目、
  {runs['fast']['wall_s'] / total_wall * 100:.0f} % 的時間；三層合計牆鐘 {_mmss(total_wall)}（基準全套 {_mmss(base['wall_s'])}，差異來自新增的 {len(all_tiers) - base['n']} 項與三次收集/匯入）。
* fast 層單獨執行時，基準中同一批 {len(same)} 項的時間 {fast_base_same:.1f} → {fast_run_same:.1f} s；最長單項 {max_fast:.1f} s，
  ≥ 5 s 的 fast 項：{len(over_hint)} 個{('（' + '、'.join(f'`{k}`' for k in over_hint) + '）') if over_hint else ''}。
  模組層 fixture 的建立成本在分層後會移到該模組第一個被選到的測試（下表為增加最多的 5 項）：

| 測試 | 基準 [s] | fast 單獨執行 [s] | 差 [s] |
|---|---|---|---|
{shift_tab}

### 5.2 各層最慢 10 項

fast：

| 耗時 [s] | 測試 |
|---|---|
{_top('fast')}

slow：

| 耗時 [s] | 測試 |
|---|---|
{_top('slow')}

model：

| 耗時 [s] | 測試 |
|---|---|
{_top('model')}

### 5.3 model 層：同種子回歸與 numpy 版本（種子 1000–1019，參考＝報告 JSON 同種子紀錄）

| 模型 | 報告 | numpy 2.4.6 重跑（翻轉） | numpy 2.5.3 重跑 | 2.5.3 翻轉（種子） |
|---|---|---|---|---|
{reg_tab}

* **numpy 2.4.6：400/400 回合與報告逐回合相同**（{n_flip46} 翻轉）——由此推定 T205／T207a／T302b 的報告是在 requirements.txt 釘的 2.4.6 下產生
  （這些報告的 JSON 沒有記錄 numpy 版本）。
* **numpy 2.5.3（容器預裝）：{n_flip}/400 翻轉**，分布在 {n_models_flip} 個模型（place／randplace／obstplace／感知組；reach 與 pick 0 翻轉），
  兩方向都有，淨成功數 {net:+d}；每模型翻轉 ≤ {max_flip}、成功數最多少 {max_drop}。20 回合子集的成功率差距在報告的種子間變異內，但逐回合不同。
  與 QA 2026-12-07 對工作站模擬的觀察（T304 完工時間對 numpy 版本敏感）同類；翻轉回合的分歧點未逐回合追查
  （推測為浮點差異在接觸／夾持判定附近累積，屬限制 4）。
* 2.5.3 的翻轉在 pytest 內與獨立執行（`--regress`）{pyt_same}/20 模型完全相同，所以同版本確定，可當快照做精確回歸。
* 改版後 model 層：2.5.3 下 {runs['model']['outcomes']['passed']} passed（{_mmss(runs['model']['wall_s'])}）{(f"、2.4.6 下 {m46['outcomes']['passed']} passed（{_mmss(m46['wall_s'])}）" if m46 else '')}；
  20 個同種子回歸都走精確模式（`record_property("mode")`：{'、'.join(f'{k} {v}' for k, v in sorted(modes.items()))}）。

### 5.4 model 層：既有門檻測試的實測成功率（種子 1000–1019）

| 測試 | numpy 2.5.3 | numpy 2.4.6 | 門檻 | 最小餘裕 |
|---|---|---|---|---|
{gate_tab}

既有門檻在兩個版本下都通過；`test_trained_obstplace_model`（T206 最佳模型，門檻 0.05）在 2.5.3 下剛好等於門檻
（20 回合 1 成功；2.4.6 下 2 成功＝報告值），是最接近失敗的門檻測試。

model 層的測試模組：{'、'.join(f'`{m}`' for m in model_mods)}。

## 6. 圖表與動畫

* 逐項耗時（基準執行，依層著色、3 s 分界）：![durations]({MEDIA}_durations.png)
* 各層牆鐘 vs 5 分鐘上限：![tiers]({MEDIA}_tiers.png)
* 耗時前 25 個模組的分層組成：![modules]({MEDIA}_modules.png)
* model 層同種子回歸：![model]({MEDIA}_model_regression.png)
* 分層執行重播動畫（三層以實測逐項耗時累積，fast 對照 5 分鐘線）：[{TAG}.mp4]({MEDIA}.mp4)、預覽 ![anim]({MEDIA}.gif)

本項是測試基礎設施，沒有新的物理模擬畫面；動畫呈現的是實測的執行時間軸。

## 7. 問題與限制

1. **分界依賴參考機器**：3 s 是在 {env['cpus']} 核容器、單行程、無其他負載下量的。較慢的機器 fast 層可能接近 5 分鐘；
   終端摘要會在 fast 合計 > 300 s 時警告，必要時以 `scripts/t401_tiers.py --propose` 重新量測調整。
2. **函式為單位**：參數化測試只要一項 ≥ 3 s 整個函式就歸 slow（{len(mixed)} 個函式含 < 3 s 的參數項：{'、'.join(f'`{f.split("::")[-1]}`' for f in sorted(mixed))}，
   合計 {mixed_s:.1f} s 被移到 slow），換取分層規則簡單。
3. **guard 只看本行程**：以 `multiprocessing` 在子行程讀模型檔不會被偵測（目前 tests/ 沒有這種用法）；稽核 hook 一經安裝無法移除，以旗標控制只在測試執行期間記錄。
4. **RL 回合對 numpy 版本敏感**：2.5.3 相對報告（2.4.6）{n_flip}/400 回合翻轉。既有 RL 報告的逐回合重現必須用 2.4.6；
   已知版本以快照精確比對，未知版本（例如日後升級 numpy）只能用容許值（≥ 參考 − 2、翻轉 ≤ 4），界限只由一次跨版本資料推估，
   升級後應以 `--regress` 重新量測並記錄該版本的快照。同種子回歸只保證行為與報告一致，能力結論仍以各報告的 200 情境 × 多種子統計為準。
5. 模組層 fixture 的成本歸屬會隨選取改變（5.1），所以單項時間只能當分層依據的近似值；分層以「層總時間」為準。

## 8. 結論

測試分成互斥的 fast／slow／model 三層：**fast {runs['fast']['n']} 項 {_mmss(runs['fast']['wall_s'])}（< 5 分鐘）**、
slow {runs['slow']['n']} 項 {_mmss(runs['slow']['wall_s'])}、model {runs['model']['n']} 項 {_mmss(runs['model']['wall_s'])}，三層全部通過。
分界由 fast 層時間預算反推（3 s），新測試預設進 fast 層並在過慢時提示；非 model 層讀模型檔會直接報錯，
所以 `-m "not model"` 不依賴模型檔。model 層新增 20 個模型的同種子回歸，把已提交模型接回報告的逐回合紀錄：
numpy 2.4.6 下 400/400 與報告相同、容器預裝的 2.5.3 下 {n_flip}/400 翻轉（淨成功數 {net:+d}；200 情境層級的結論未在 2.5.3 下重算）——RL 報告的逐回合重現須用 2.4.6，
兩個版本都以快照精確比對。README 寫明三種（＋全部／無模型）執行指令。下一步：T402 文件網站。
"""

out = ROOT / "docs" / "test-reports" / f"{TAG}.md"
out.write_text(md)
print("wrote", out)

# ---- README 分層表 ----
readme = ROOT / "README.md"
s = readme.read_text()
tab = f"""<!-- T401:tiers -->
| 層 | 內容 | 項數 | 參考牆鐘 | 指令 |
|---|---|---|---|---|
| `fast` | 單元測試與短模擬（未標記者自動歸入） | {runs['fast']['n']} | {_mmss(runs['fast']['wall_s'])} | `python3 -m pytest -m fast` |
| `slow` | 參考執行中單項 ≥ 3 s 的整合/班次/迴歸重播/訓練煙霧測試 | {runs['slow']['n']} | {_mmss(runs['slow']['wall_s'])} | `python3 -m pytest -m slow` |
| `model` | 已訓練模型（`models/*.zip`）門檻與同種子回歸 | {runs['model']['n']} | {_mmss(runs['model']['wall_s'])} | `python3 -m pytest -m model` |
<!-- /T401:tiers -->"""
s = re.sub(r"<!-- T401:tiers -->.*?<!-- /T401:tiers -->", lambda m: tab, s, flags=re.S)
s = s.replace("__NUMPY__", env["numpy"])
readme.write_text(s)
print("updated README")
