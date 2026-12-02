"""由 docs/test-reports/data/2026-12-02_T207a.json（＋ _narrative.md）產生 T207a 測試報告。

PYTHONPATH=. python3 scripts/t207a_write_md.py
"""

from __future__ import annotations

import json
from pathlib import Path

from sixaxis import compare as C

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-02_T207a"
TLAB = {"reach": "reach（T201/T202）", "pick": "pick（T203）", "place": "place（T204）",
        "randplace": "隨機姿態＋DR 取放（T205）", "obstplace": "有障礙取放（T206）"}
TRAD_LAB = {"planner_joint": "IK＋五次多項式", "scripted": "腳本 FSM", "planned": "T110 RRT*＋FSM"}


def f(x, fmt="{:.2f}", none="—"):
    return none if x is None else fmt.format(x)


def pct(x):
    return f(x, "{:.1f}") if x is None else f"{100 * x:.1f}"


def name(task, n):
    return f"**{TRAD_LAB[n]}**（傳統）" if n == C.TRAD[task] else f"`{n}`"


def main():
    M = json.loads((DATA / f"{TAG}.json").read_text(encoding="utf-8"))
    narr = (DATA / f"{TAG}_narrative.md").read_text(encoding="utf-8")
    parts = narr.split("<!-- SPLIT -->")
    L = [parts[0].strip(), ""]

    L += ["## 量化結果（200 組測試情境，種子 1000–1199）", "",
          "週期時間、精度、能耗、到成功為止的最大力矩使用率只統計**成功回合**；最大力矩使用率（整回合）與運算時間統計全部回合。"
          "能耗為到首次成功為止的 ∫|τ·q̇|dt（逐 2 ms 物理子步）；E_joint 為 Σ_i∫|τ_i q̇_i|dt（關節間不互相回收）。", ""]
    for task in C.TASKS:
        S = M["summary"][task]
        L += [f"### {TLAB[task]}", "",
              "| 方法 | 成功率 % [Wilson 95 %] | 碰撞 % | 週期 s 平均／p95 | 精度 mm 平均／p95 | 最大 τ 使用率 平均／最大 | "
              "能耗 J（E／E_joint） | 運算 ms/步 平均／最大 |",
              "|---|---|---|---|---|---|---|---|"]
        for n in [C.TRAD[task], *C.RL_MODELS[task]]:
            s = S[n]
            lo, hi = s["wilson"]
            L.append(f"| {name(task, n)} | {100 * s['success_rate']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] | "
                     f"{100 * s['collision_rate']:.1f} | {f(s['t_cycle_mean'])}／{f(s['t_cycle_p95'])} | "
                     f"{f(s['acc_mm_mean'], '{:.1f}')}／{f(s['acc_mm_p95'], '{:.1f}')} | "
                     f"{s['tau_max_mean']:.2f}／{s['tau_max_max']:.2f} | "
                     f"{f(s['E_cycle_mean'], '{:.1f}')}／{f(s['E_joint_cycle_mean'], '{:.1f}')} | "
                     f"{s['ms_mean']:.3f}／{s['ms_max']:.1f} |")
        g = M["rl_group"][task]
        sr = g["success_rate"]
        sd = f" ± {100 * sr['std']:.1f}" if sr["std"] is not None else ""
        lo, hi = g["pooled_wilson"]
        L += ["", f"RL 種子間：成功率 {100 * sr['mean']:.1f}{sd} %（{sr['n_seeds']} 個模型；合併 {g['pooled_k']}/"
              f"{g['pooled_n']}，Wilson [{100 * lo:.1f}, {100 * hi:.1f}] %）。", ""]
        L += ["配對比較（RL − 傳統；週期／能耗／精度只在兩者皆成功的情境）：", "",
              "| RL 模型 | McNemar（傳統成 RL 敗／傳統敗 RL 成，p） | 兩者皆成功 n | Δ週期 s（p_t／p_W）| 能耗比 RL/傳統 | Δ精度 mm |",
              "|---|---|---|---|---|---|"]
        for n in C.RL_MODELS[task]:
            P = M["paired"][task][n]
            mc = P["mcnemar"]
            tc, E, a = P["t_cycle"], P["E_cycle"], P["acc_mm"]
            L.append(f"| `{n}` | {mc['n10']}／{mc['n01']}（{mc['p']:.2g}） | {P['n_both']} | "
                     f"{f(tc['diff_mean'], '{:+.2f}')}（{f(tc['p_t'], '{:.2g}')}／{f(tc['p_wilcoxon'], '{:.2g}')}） | "
                     f"{f(E['ratio_of_means'], '{:.2f}')} | {f(a['diff_mean'], '{:+.1f}')} |")
        L.append("")

    L += ["### 與原報告的逐回合一致性（重現檢查）", "",
          "| 任務 | 方法 | 本次成功率 % | 原報告成功率 % | 逐回合成敗相同 |", "|---|---|---|---|---|"]
    for task in C.TASKS:
        for n, r in M["repro"][task].items():
            if r is None:
                L.append(f"| {task} | `{n}` | — | （原報告無此模型逐回合資料） | — |")
            else:
                L.append(f"| {task} | `{n}` | {100 * r['rate_now']:.1f} | {100 * r['rate_prior']:.1f} | "
                         f"{r['same']}/{r['n']} |")
    e = M["energy_check"]
    L += ["", f"能耗算法交叉檢查（obstplace 全部 {e['n']} 回合）：T206a 近似（每控制週期最後子步 × 50 ms）／逐子步積分 "
          f"= 平均 {e['ratio_mean']:.3f}（p5 {e['ratio_p05']:.3f}、p95 {e['ratio_p95']:.3f}），相關係數 {e['corr']:.4f}。", "",
          f"總評估牆鐘時間 {M['runtime_s'] / 60:.1f} 分鐘（4 行程）。", ""]
    if len(parts) > 1:
        L.append(parts[1].strip())
    (ROOT / "docs" / "test-reports" / f"{TAG}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
