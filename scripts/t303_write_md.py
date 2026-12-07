"""由 T303 JSON 產生報告表格片段（數字全部取自 docs/test-reports/data/2026-12-07_T303.json）。

PYTHONPATH=.:scripts python3 scripts/t303_write_md.py > /tmp/t303_tables.md
輸出 markdown 表格，供 docs/test-reports/2026-12-07_T303.md 引用（敘述文字另寫，數字以此為準）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from t303_report import GRID_S, GRID_WN, METHODS, curve_keys

from sixaxis import mismatch as X

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "docs/test-reports/data/2026-12-07_T303.json").read_text(encoding="utf-8"))
G, S, W, T, B = M["group"], M["summary"], M["welch"], M["theory"], M["boundary"]


def pct(x):
    return f"{100 * x:.1f}"


def grp(g, key):
    v = G[g][key]
    if v["seed"] and v["seed"]["std"] is not None:
        return f"{pct(v['mean'])} ± {pct(v['seed']['std'])}"
    return f"{pct(v['mean'])}"


def pfmt(p):
    if p is None or p != p:
        return "—"
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


UNIT = {"link_scale": ("s", 1, ""), "link_rand": ("±a", 1, ""), "friction": ("μ", 1, ""),
        "wn": ("ω_n", 1, " rad/s"), "delay": ("T_d", 1000, " ms")}
rho = {k: {r["x"]: r for r in v} for k, v in T["rho"].items()}

print("### 表 1 單因子掃描（200 情境；RL 為 3 種子平均 ± 標準差；來源 T207b 者標 †）\n")
print("| 因子 | 水準 | 腳本 FSM | RL DR 訓練 | RL 無 DR 訓練 | DR − 無 DR（Welch p） | 腳本夾限步 % | 腳本 τ 飽和回合 % | ρ（代理） |")
print("|---|---|---|---|---|---|---|---|---|")
for kind in X.LEVELS:
    lab, sc, u = UNIT[kind]
    for x, key, src in sorted(curve_keys(kind), key=lambda t: t[0]):
        w = W[key]["dr_vs_nodr"]
        clip = G["trad"][key]["clip_frac"]
        r_ = ""
        rk = "link_scale" if kind == "link_scale" else kind
        if rk in rho and x in rho[rk]:
            r_ = f"{rho[rk][x]['rho']:.3f}"
        nm = "標稱" if key == "nominal" else ""
        print(f"| {kind} | {lab} = {x * sc:g}{u}{' †' if src == 'T207b' else ''} {nm} | {pct(G['trad'][key]['mean'])} | "
              f"{grp('rl_dr', key)} | {grp('rl_nodr', key)} | {100 * w['diff']:+.1f}（{pfmt(w['p'])}） | "
              f"{'—' if clip is None else f'{100 * clip:.1f}'} | {100 * G['trad'][key]['sat_frac']:.1f} | {r_} |")

print("\n### 表 2 二維格點 s × ω_n（前 100 情境）與結構性邊界預測\n")
cp = M["clip"]
a = np.array([r["a"] for r in cp["rows"]])[: M["n_grid"]]
print("| ω_n | s | 理論預測腳本成功（s < s*） | 腳本 FSM | RL DR | RL 無 DR | 腳本夾限步 % |")
print("|---|---|---|---|---|---|---|")
for w in GRID_WN:
    for s in GRID_S:
        key = f"link_scale={s:g},wn={w:g}"
        pred = float(np.mean(s < 1 + 0.3 * w**2 / a))
        print(f"| {w:g} | {s:g} | {pct(pred)} | {pct(G['trad'][key]['mean'])} | {grp('rl_dr', key)} | "
              f"{grp('rl_nodr', key)} | {100 * G['trad'][key]['clip_frac']:.1f} |")
print("\ns*(ω_n) 於 200 情境：" + "；".join(
    f"ω_n = {w:g}：{cp[f's_star_wn{w:g}']['min']:.2f}–{cp[f's_star_wn{w:g}']['max']:.2f}"
    for w in (25.0, *GRID_WN)) + f"；靜態力矩飽和 s_τ 最小 {cp['s_tau']['min']:.2f}、中位 {cp['s_tau']['median']:.2f}")

print("\n### 表 3 失效邊界（沿標稱往外線性內插；b50 = 成功率首次 < 50 %，b90 = 首次 < 自身標稱的 90 %）\n")
print("| 因子（方向） | 腳本 b50 | 腳本 b90 | RL DR b50 | RL DR b90 | RL 無 DR b50 | RL 無 DR b90 |")
print("|---|---|---|---|---|---|---|")
for kind in X.LEVELS:
    for side in ("-", "+"):
        k50, k90 = f"{kind}{side}:b50", f"{kind}{side}:b90rel"
        if k50 not in B["trad"]:
            continue
        lab, sc, u = UNIT[kind]
        cells = []
        for g in METHODS:
            for k in (k50, k90):
                v = B[g].get(k)
                cells.append("未達" if v is None else f"{v * sc:.3g}{u}")
        print(f"| {kind}（{'增' if side == '+' else '減'}） | " + " | ".join(cells) + " |")

print("\n### 表 4 理論驗證\n")
print("| 項目 | 條件 | 理論 | PyBullet 量測 | 差 |")
print("|---|---|---|---|---|")
for r in T["sag"]:
    i = int(np.argmax(np.abs(r["pred"])))
    print(f"| 穩態下垂 e_ss（最大分量 q{i + 1}） | s = {r['s']:g}, ω_n = {r['wn']:g} | {1e3 * r['pred'][i]:+.2f} mrad | "
          f"{1e3 * r['meas'][i]:+.2f} mrad | 最大 {1e6 * r['max_abs_err']:.2f} µrad |")
for r in T["ramp"]:
    print(f"| 關節 1 斜坡超越量 | s = {r['s']:g}（ζ' = {r['zeta']:.3f}） | {100 * r['overshoot_model']:.2f} % | "
          f"{100 * r['overshoot_sim']:.2f} % | 軌跡最大差 {1e6 * r['max_abs_diff_rad']:.1f} µrad |")
print(f"| 外迴路延遲失穩邊界 | 代理模型 ρ = 1 | 連續時間 π/(2K_p) − Δt_c/2 = {1e3 * T['delay_boundary_ct']:.0f} ms | "
      f"取樣代理 {1e3 * T['delay_boundary']:.0f} ms | — |")

print("\n### 表 5 與 T207b 逐回合一致性（前 50 情境重跑）\n")
same = sum(v["same"] for v in M["check_t207b"].values())
tot = sum(v["n"] for v in M["check_t207b"].values())
dacc = max(v["max_dacc_mm"] for v in M["check_t207b"].values())
print(f"標稱＋延遲 100 ms × 7 模型：成敗一致 {same}/{tot}，放置誤差最大差 {dacc:.2e} mm。")

print("\n### 表 6 次要指標（成功回合放置誤差 mm／週期 s）\n")
print("| 條件 | 腳本 精度 | 腳本 週期 | RL DR 精度 | RL DR 週期 | RL 無 DR 精度 | RL 無 DR 週期 |")
print("|---|---|---|---|---|---|---|")
for key in ("nominal", "link_scale=0.8", "link_scale=1.2", "link_scale=3", "link_scale=5", "link_rand=0.2",
            "link_rand=0.4", "friction=0.3", "friction=1.2", "wn=4", "delay=0.125"):
    cells = []
    for g in METHODS:
        a_, t_ = G[g][key]["acc_mm"], G[g][key]["t_cycle"]
        cells += ["—" if a_ is None else f"{a_:.1f}", "—" if t_ is None else f"{t_:.2f}"]
    print(f"| {key} | " + " | ".join(cells) + " |")
print(f"\n評估牆鐘 {M['runtime_s'] / 60:.1f} 分鐘（4 行程）；理論驗證 {M['theory_runtime_s']:.0f} s。")
