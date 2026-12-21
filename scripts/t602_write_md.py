"""T602 階段報告 Markdown（由 scripts/t602_report.py 的 JSON 產生，數字全部來自 JSON）。

PYTHONPATH=.:scripts python3 scripts/t602_write_md.py 2026-12-21_T602 1
（第二個參數＝輪次；同一天第二輪用 TAG 2026-12-21_T602_r2 之類）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
REP = ROOT / "docs" / "test-reports"
TASK_LAB = {"randplace": "T205 randplace（DR、SAC＋示範）", "place": "T204 place（SAC＋示範）"}


def f(x, n=1):
    return "—" if x is None else f"{x:,.{n}f}"


def main(tag: str, rnd: int) -> str:
    M = json.loads((DATA / f"{tag}.json").read_text())
    P, C = M["protocol"], M["chains"]
    L = []
    w = L.append
    w(f"# T602 RL 運算預算縮放——第 {rnd} 輪（階段報告）\n")
    w(f"日期：{tag[:10]}　狀態：進行中 `[~]`（多次執行接續）　資料：[data/{tag}.json](data/{tag}.json)\n")
    w("## 1. 目的\n")
    w("把 T207 採用的 RL 訓練預算（1×）放大到 2×／4×／8×，量測成功率／精度／週期 vs 核·時的縮放曲線，"
      "外推到傳統方法 99 % 所需預算，並檢查 T207「傳統全面勝出」在哪個預算點改變或維持（ROADMAP T602）。"
      "8× 需要每條鏈 12–16 段 ≈ 40 分鐘的訓練，必須跨多次執行接續；本輪建立可重現的分段協定並完成第一批訓練段。\n")
    w("## 2. 模型與參數（分段協定，`sixaxis/budget.py`）\n")
    w("| 任務 | 1× B₁（步／種子） | T207 模型平均（ledger） | 段長 R | 段數（到 8×） | 預算點（步） |")
    w("|---|---:|---:|---:|---:|---|")
    for task in ("randplace", "place"):
        p = P[task]
        w(f"| {TASK_LAB[task]} | {p['B1']:,d} | {p['ledger']:,d} | {p['R']:,d} | {p['sessions']} | "
          f"{'／'.join(f'{b:,d}' for b in p['budget_points'])} |")
    d = M["defaults"]
    w("")
    w(f"* 鏈＝（任務, 種子 0–2），共 6 條；SAC 超參數同 `rltrain.HPARAMS['sac']`（緩衝 300 000、批次 256、γ 0.98、"
      f"網路 256×256），每段開始預填 {d['demo_episodes']} 個加噪（σ {d['demo_noise']}）腳本示範（同舊協定）。")
    w(f"* 學習曲線：每 {d['eval_freq']:,d} 個全域步數與每個預算點，在固定評估集 {d['eval_seeds']}（50 回合）確定性評估；"
      "best 依（成功率, 平均回報）字典序。")
    w("* 跨段保存只含權重（actor＋critic＋log α）；新段：種子 σ = s + 100k、critic_target ← critic、Adam 動差歸零、"
      "回放緩衝清空後重新預填示範。舊協定另保留 Adam 與目標網路、且每段重設為同一種子（各段重複同一串情境）。")
    w("* 預算點快照：last@B（第 B 步）與 best≤B（B 以前評估最佳，T207 採用的選法），只存 actor。")
    w("* 第 0 段與 `rltrain.train` 從頭訓練逐位元相同（`tests/test_budget.py::test_first_session_equals_rltrain_from_scratch`）。\n")
    w("## 3. 可重現指令\n")
    w("```bash")
    w("PYTHONPATH=. python3 scripts/t602_train.py --status      # 進度與排程")
    w("PYTHONPATH=. python3 scripts/t602_train.py               # 依排程平行推進 4 條鏈各 1 段")
    w(f"PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim {tag} --anim")
    w(f"PYTHONPATH=.:scripts python3 scripts/t602_write_md.py {tag} {rnd}")
    w("```\n")
    v = M["versions"]
    w(f"環境：{M['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}、"
      f"gymnasium {v['gymnasium']}；每段 1 核（`torch.set_num_threads(1)`），4 段平行。\n")
    w("## 4. 本輪執行的訓練段\n")
    w("| 鏈 | 段 k | σ | 步數區間 | wall（s） | 每步（ms，不含評估） | 評估次數／耗時（s） | 示範轉移 | 段末 α |")
    w("|---|---:|---:|---|---:|---:|---|---:|---:|")
    for n, ch in C.items():
        for s in ch.get("sessions", []):
            w(f"| {n} | {s['k']} | {s['sigma']} | ({s['t0']:,d}, {s['t1']:,d}] | {f(s['wall_s'], 0)} | "
              f"{f(s['step_ms'], 2)} | {s['evals']}／{f(s['eval_s'], 0)} | {s['demo_transitions']:,d} | "
              f"{s['ent_coef']:.4f} |")
    w("")
    w("## 5. 量化結果\n")
    w("### 5.1 舊協定第一段的逐點重現\n")
    w("第 0 段與舊 `rltrain.train` 第一段同種子、同超參數、同示範，因此在兩者共同的評估步數上應完全相同。"
      "下表比對評估集成功率與平均回報（舊紀錄為當時的容器與套件版本）。\n")
    w("| 鏈 | 舊模型 | 舊第一段結束步數 | 共同評估點 | 完全相同 | 最大 \\|Δ回報\\| | 首次分歧步數 |")
    w("|---|---|---:|---:|---|---:|---:|")
    for n, ch in C.items():
        o = ch.get("old")
        if not o:
            continue
        w(f"| {n} | `{o['old_model']}` | {o['old_first_session_end']:,d} | {o['n_common']} | "
          f"{'是' if o['identical'] else '否'} | {f(o['max_abs_ret_diff'], 3)} | "
          f"{'—' if o['first_divergence_t'] is None else format(o['first_divergence_t'], ',d')} |")
    w("")
    w("### 5.2 學習曲線（評估集 5000–5049）\n")
    w("| 鏈 | 目前步數 | 目前／B₁ | 段末評估成功率 | 目前 best（步數） | 舊模型同步數成功率 | 舊模型最終 best（步數） |")
    w("|---|---:|---:|---:|---|---:|---|")
    for n, ch in C.items():
        st = ch["status"]
        if "curve" not in ch:
            w(f"| {n} | 0 | 0 | — | — | — | — |")
            continue
        last = ch["curve"][-1]
        b1 = P[ch["cfg"]["task"]]["B1"]
        o = ch.get("old")
        same = None
        if o:
            same = next((r["old_succ"] for r in o["rows"] if r["t"] == last["timesteps"]), None)
        ob = f"{o['old_best']['success_rate']:.2f}（{o['old_best']['timesteps']:,d}）" if o else "—"
        w(f"| {n} | {st['timesteps']:,d} | {st['timesteps'] / b1:.2f} | {last['success_rate']:.2f} | "
          f"{ch['best']['success_rate']:.2f}（{ch['best']['timesteps']:,d}） | {f(same, 2)} | {ob} |")
    w("")
    w("尚無鏈到達 1× 預算點；預算點的 200 情境測試評估（種子 1000–1199，Wilson／種子 t 區間）在各鏈到達後進行。\n"
      if not any(ch.get("budgets") for ch in C.values()) else "")
    pr = M["projection"]
    w("### 5.3 進度與預估\n")
    w("| 鏈 | 已完成段 | 總段數 | 剩餘段 | 累計核·時 |")
    w("|---|---:|---:|---:|---:|")
    for n, ch in C.items():
        st = ch["status"]
        w(f"| {n} | {st['sessions_done']} | {st['sessions_total']} | {st['remaining']} | {st['core_h']:.2f} |")
    w("")
    rt = M["rate"]
    w(f"* 已用 {pr['core_h_done']:.2f} 核·時；剩餘 {pr['remaining_total']} 段，以每次執行 4 核、每鏈每次 1 段排程"
      f"（剩餘段數最多者優先，`budget.project_runs`）還需 **{pr['runs_4core']} 次執行**；"
      f"依本輪實測每步時間外推剩餘約 {pr['core_h_remaining_est']:.1f} 核·時。")
    for task in ("randplace", "place"):
        if task in rt:
            w(f"* {TASK_LAB[task]}：每段 wall 平均 {rt[task]['session_wall_mean_s']:.0f} s"
              f"（{rt[task]['session_wall_mean_s'] / 60:.1f} 分鐘）、不含評估每步 {rt[task]['step_ms_mean']:.2f} ms。")
    w("")
    fb = M["files_bytes"]
    w("### 5.4 檔案大小（`models/t602/`）\n")
    tot = sum(fb.values())
    w(f"本輪後共 {len(fb)} 個檔、{tot / 1e6:.2f} MB：checkpoint 每個 "
      f"{max(v for k, v in fb.items() if k.endswith('_ckpt.pt')) / 1e6:.2f} MB、best actor 每個 "
      f"{max(v for k, v in fb.items() if k.endswith('_best.pt')) / 1e6:.2f} MB。\n")
    w("## 6. 圖表與動畫\n")
    for fig in M["figures"]:
        w(f"![{fig}](../media/{fig})\n")
    if "anim" in M:
        a = M["anim"]
        res = "成功" if any(t["success"] for t in a["tried"]) else "未成功（取第一個情境）"
        w(f"動畫：[{tag}.mp4](../media/{tag}.mp4)（預覽 [{tag}.gif](../media/{tag}.gif)、關鍵畫面 "
          f"[{tag}_key.png](../media/{tag}_key.png)）——`{a['chain']}` 第 {a['timesteps']:,d} 步的 checkpoint actor，"
          f"DR 測試情境 {a['seed']}（由 1000 起依序找第一個成功者，試 {len(a['tried'])} 個：{res}），左 45° 視角、右俯視。\n")
    w("## 7. 問題與限制\n")
    w("* 分段協定是運算環境的限制（每次執行 ≈ 40 分鐘、回放緩衝不入庫）：每段開始緩衝只剩示範，"
      "8× 的訓練不是一次連續的 SAC 訓練。舊 1× 模型也是這樣分兩段訓練，故 1× 可與 T207 直接比較；"
      "較大預算點的結論屬於「此分段協定下的縮放」，報告須註明。")
    w("* 舊協定續訓時保留 Adam 與目標網路，本協定不保留（只存權重以控制 repo 大小）；"
      "第 1 段起與舊模型第二段不再可逐位元比較，1× 的等價性以 200 情境測試成功率的統計比較檢查。")
    if "randplace" in rt:
        r = rt["randplace"]
        w(f"* randplace 一段實測 {r['session_wall_mean_s'] / 60:.1f} 分鐘（不含評估每步 {r['step_ms_mean']:.2f} ms，"
          "另含 13 次評估與示範收集），略高於 40 分鐘的單次訓練上限；段長是協定的一部分（改變會改變結果），"
          "故維持不變並如實記錄。")
    w("* 只有 3 個種子：縮放曲線的種子間 t 區間會很寬，結論以 Wilson 區間與配對比較補充。\n")
    w("## 8. 結論與下一步\n")
    ok = [n for n, ch in C.items() if ch.get("old") and ch["old"]["identical"]]
    w(f"* 分段協定可重現：{len(ok)} 條鏈的第 0 段逐點重現舊模型第一段的學習曲線（{', '.join(ok) if ok else '無'}）。")
    w(f"* 下一步：`PYTHONPATH=. python3 scripts/t602_train.py` 依排程繼續（還需 {pr['runs_4core']} 次執行）；"
      "各鏈到達 1× 後先做 1× 的 200 情境評估並與 T207 的 1× 結果比較，全部到 8× 後做縮放曲線、外推與最終報告。")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    tag, rnd = sys.argv[1], int(sys.argv[2])
    (REP / f"{tag}.md").write_text(main(tag, rnd))
    print(f"wrote {tag}.md")
