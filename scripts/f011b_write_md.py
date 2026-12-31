"""F011b 測試報告（JSON → Markdown）。敘述在 f011b_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/f011b_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f011b_report as F

NL, MD = "\n", F.DATA.parent / f"{F.TAG}.md"
ENV = {"base": "原環境", "full": "轉子＋手指限速", "train": "訓練環境"}


def rt(e: dict) -> str:
    return f"{e['k']}/{e['n']}（{100 * e['rate']:.1f} %）"


def name(k: str) -> str:
    e, n = k.split("/")
    s = n.rsplit("_s", 1)[-1]
    nm = {"scr": "腳本基準", "new_last": f"新模型 種子 {s}，段末", "new_best": f"新模型 種子 {s}，段內最佳", "old_last": f"舊模型 種子 {s}，112 000 步", "t207_sac": f"T207 最終模型 s{s}"}
    return next(v for q, v in nm.items() if n.startswith(q)) + f"｜{ENV[e]}"


def eval_table(M: dict) -> str:
    rows = ["| 方法｜環境 | 成功 | 成功且沒有超限 | 關節超限的回合 | 力矩飽和的控制步 | 平均週期 [s] | 有效產能 [件/h] | 對同環境腳本的比值 | 嚴格判定的比值 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    G = M["groups"]
    for k, g in G.items():
        if "t602_" in k or k.split("/")[0] == "full" and "scripted" not in k or k.startswith("base/t207"):
            continue  # 探索性組別另列 §5.4
        b = G[k.split("/")[0] + "/scripted"]
        rows.append(f"| {name(k)} | {rt(g['success'])} | {100 * g['strict']['rate']:.1f} % | {rt(g['over'])} | {100 * g['sat_frac']:.2f} % | {'—' if g['t_cycle'] is None else format(g['t_cycle'], '.2f')} | "
                    f"{g['rate']:.0f} | {g['rate'] / b['rate']:.2f} | {g['rate_strict'] / b['rate_strict']:.2f} |")
    return NL.join(rows)


def transfer_table(M: dict) -> str:
    """舊環境訓練的策略：原環境與修正後環境的成功率、產能比（3 種子）。"""
    E1, E2 = M["explore"]["E1"], M["explore"]["E2"]
    rows = ["| 策略（舊環境訓練） | 成功率：原環境 → 訓練環境 | 差 [95 % 區間] | 產能比，原環境（不查超限） | 產能比，原環境（超限即失敗） | **產能比，訓練環境** | 訓練環境各種子 |", "|---|---:|---:|---:|---:|---:|---|"]
    f = lambda e: f"{e['ratio']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}]"  # noqa: E731
    for k, nm in (("old_last", "T602，112 000 步"), ("t602_b1", "T602，158 000 步"), ("t602_b2", "T602，316 000 步"), ("t602_ckpt", "T602 最新，560 000／560 000／448 000 步")):
        e, b, t = E1[f"base>train/{k}_all"], E2[f"base/{k}"], E2[f"train/{k}"]
        rows.append(f"| {nm} | {e['a']:.3f} → {e['b']:.3f} | {e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] | {f(b['rate'])} | {f(b['rate_strict'])} | **{f(t['rate_strict'])}** | "
                    f"{'／'.join(f'{x:.2f}' for x in t['rate_strict']['per'].values())} |")
    e = E1[f"base>train/t207_{F.T207[1]}"]
    rows.append(f"| T207 最佳模型（s1） | {e['a']:.3f} → {e['b']:.3f} | {e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] | {f(E2['base/t207_s1']['rate'])} | {f(E2['base/t207_s1']['rate_strict'])} | **{f(E2['train/t207_s1']['rate_strict'])}** | — |")
    return NL.join(rows)


def step_table(M: dict) -> str:
    """指令限制的影響：只有轉子＋手指限速（full）與再加指令限制（train）。"""
    G, E1 = M["groups"], M["explore"]["E1"]
    rows = ["| 策略 | 轉子＋手指限速：成功率 | 力矩飽和的控制步 | 再加指令限制：成功率 | 力矩飽和的控制步 | 成功率差 [95 % 區間] |", "|---|---:|---:|---:|---:|---:|"]
    for n, nm in [(f"t602_ckpt_s{s}", f"T602 最新，種子 {s}") for s in F.SEEDS] + [(f"t207_{F.T207[1]}", "T207 最佳模型（s1）")]:
        a, b, e = G[f"full/{n}"], G[f"train/{n}"], E1[f"full>train/{n}"]
        rows.append(f"| {nm} | {a['success']['rate']:.3f} | {100 * a['sat_frac']:.1f} % | {b['success']['rate']:.3f} | {100 * b['sat_frac']:.2f} % | {e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] |")
    return NL.join(rows)


def curve_table(M: dict) -> str:
    T = [p["timesteps"] for p in M["curve_new"]["0"]]
    rows = ["| 種子 | 環境 | " + " | ".join(f"{t // 1000}k" for t in T) + " | 50k–110k 平均 |", "|---:|---|" + "---:|" * (len(T) + 1)]
    for s in F.SEEDS:
        for k, nm, w in (("curve_old", "原環境（T602）", "window_old"), ("curve_new", "訓練環境（F011b）", "window_new")):
            c = {p["timesteps"]: p["success_rate"] for p in M[k][str(s)]}
            rows.append(f"| {s} | {nm} | " + " | ".join(f"{c[t]:.2f}" if t in c else "—" for t in T) + f" | **{M['T1'][w][s]:.3f}** |")
    return NL.join(rows)


def limit_table(M: dict) -> str:
    L = M["limits"]
    rows = ["| 關節 | 可用加速度的最小值 [rad/s²] | 採用上限 [rad/s²] | 占比 | 位置誤差夾限：原 → 新 [rad] |", "|---|---:|---:|---:|---:|"]
    for j in range(6):
        rows.append(f"| J{j + 1} | {L['acc_avail'][j]:.1f} | {L['acc_train'][j]:.0f} | {100 * L['ratio'][j]:.0f} % | {L['e_old']:.2f} → {L['e_train'][j]:.4f} |")
    return NL.join(rows)


def main() -> None:
    from f011b_text import body

    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
