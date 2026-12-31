"""F011b 圖表與動畫（讀 docs/test-reports/data/<TAG>.json）。

圖 1 `_curves.png`：三個種子的段內學習曲線（舊環境 vs 修正後環境）。
圖 2 `_eval.png`：200 情境的成功率、超限回合、力矩飽和、有效產能比。
動畫：左＝舊模型（原環境）、右＝同種子新模型（修正後環境）；情境選「兩者都成功而舊模型超限」的第一個
（沒有就取第一個兩者都成功的）與第一個「舊敗、新成」；重播的成敗與 200 情境評估核對。

PYTHONPATH=.:scripts python3 scripts/f011b_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import f011b_report as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = F.ROOT / "docs" / "media"
OLD, NEW, GRAY, INK = "#8a929c", "#2a78d6", "#c9ced6", "#22262b"


def style(a):
    a.grid(alpha=0.25)
    a.spines[["top", "right"]].set_visible(False)


def curves(M):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, constrained_layout=True)
    for s, a in zip(F.SEEDS, ax, strict=True):
        for k, c, lb in (("curve_old", OLD, "原環境（T602）"), ("curve_new", NEW, "修正後環境（F011b）")):
            x = M[k][str(s)] if str(s) in M[k] else M[k][s]
            a.plot([p["timesteps"] / 1e3 for p in x], [p["success_rate"] for p in x], color=c, lw=2, marker="o", ms=5, label=lb)
        a.axvspan(50, 110, color=GRAY, alpha=0.25, lw=0)
        a.set_title(f"種子 {s}：灰底區間平均 {M['T1']['window_old'][s]:.2f} → {M['T1']['window_new'][s]:.2f}", fontsize=11)
        a.set_xlabel("訓練步數 [千步]")
        a.set_ylim(-0.02, 1.02)
        style(a)
    ax[0].set_ylabel("成功率（固定 50 情境）")
    ax[0].legend(frameon=False, loc="upper left")
    fig.savefig(MEDIA / f"{F.TAG}_curves.png", dpi=120)


def bars(M):
    G = M["groups"]
    rows = ([("train/scripted", "腳本基準", INK)] + [(f"train/new_last_s{s}", f"新模型 種子 {s}（段末）", NEW) for s in F.SEEDS]
            + [(f"train/new_best_s{s}", f"新模型 種子 {s}（段內最佳）", NEW) for s in F.SEEDS]
            + [(f"base/old_last_s{s}", f"舊模型 種子 {s}（原環境）", OLD) for s in F.SEEDS]
            + [(f"train/old_last_s{s}", f"舊模型 種子 {s}（移植）", GRAY) for s in F.SEEDS]
            + [(f"train/t207_{m}", f"T207 最終模型 s{m[-1]}（移植）", GRAY) for m in F.T207])
    fig, ax = plt.subplots(1, 4, figsize=(15, 5.6), sharey=True, constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    for a, (ttl, fn, fmt) in zip(ax, (("成功率", lambda g, e: (g["success"]["rate"], g["success"]["lo"], g["success"]["hi"]), "{:.2f}"),
                                      ("關節超過 180 deg/s 的回合", lambda g, e: (g["over"]["rate"], g["over"]["lo"], g["over"]["hi"]), "{:.2f}"),
                                      ("力矩飽和的控制步比例", lambda g, e: (g["sat_frac"],) * 3, "{:.3f}"),
                                      ("有效產能／同環境腳本", lambda g, e: (g["rate"] / G[f"{e}/scripted"]["rate"],) * 3, "{:.2f}")), strict=True):
        for yy, (k, _, c) in zip(y, rows, strict=True):
            v, lo, hi = fn(G[k], k.split("/")[0])
            a.barh(yy, v, color=c, height=0.66)
            if hi > lo:
                a.plot([lo, hi], [yy, yy], color=INK, lw=1)
            a.text(max(v, hi) + 0.015 * max(1e-9, a.get_xlim()[1]), yy, fmt.format(v), va="center", fontsize=8.5)
        a.set_title(ttl, fontsize=11)
        a.set_xlim(0, a.get_xlim()[1] * 1.15)
        a.grid(alpha=0.25, axis="x")
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
    ax[3].axvline(1.0, color=INK, lw=1, ls="--")
    ax[0].set_yticks(y, [r[1] for r in rows])
    fig.savefig(MEDIA / f"{F.TAG}_eval.png", dpi=120)


def anim(M) -> dict:
    import t602_pair_anim as PA

    from sixaxis import budget as B
    from sixaxis.rlplace import run_place_episode

    s = max(F.SEEDS, key=lambda i: M["groups"][f"train/new_last_s{i}"]["success"]["rate"])
    A, N = M["rows"][f"base/old_last_s{s}"], M["rows"][f"train/new_last_s{s}"]
    P = list(zip(A, N, strict=True))
    pick = [next((a["seed"] for a, b in P if a["success"] and b["success"] and a["over"]), None)
            or next((a["seed"] for a, b in P if a["success"] and b["success"]), None),
            next((a["seed"] for a, b in P if not a["success"] and b["success"]), None)]
    seeds = [x for x in pick if x is not None]
    if not seeds:
        seeds = [A[0]["seed"]]
    names, eps = ["old model", "F011b model"], {}
    for sd in seeds:
        for j, (e, nm, rows) in enumerate((("base", f"old_last_s{s}", A), ("train", f"new_last_s{s}", N))):
            env = B.make_env("place", {**F.ENVS[e], "render_mode": "rgb_array", "render_size": (PA.W, PA.H)})
            pol, grab = F._policy(env, nm), []

            def render(env=env, grab=grab):
                a = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(PA.W, PA.H), supersample=1)
                b = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(PA.W, PA.H), supersample=1)
                grab.append(np.concatenate([a, b], axis=0))

            env.render = render
            r = run_place_episode(env, pol, sd, record=True, frames=True, frame_every=2)
            env.close()
            if r["success"] != next(x for x in rows if x["seed"] == sd)["success"]:
                raise RuntimeError(f"重播與評估不同：{nm} {sd}")
            eps[sd, j] = (r, grab)
    rates = [M["groups"][k]["success"]["rate"] for k in (f"base/old_last_s{s}", f"train/new_last_s{s}")]
    n = PA.write_media(F.TAG, f"place_s{s}", names, rates, seeds, eps)
    return {"seed_model": s, "scenarios": seeds, "frames": n, "episodes": PA.episode_rows(names, eps)}


if __name__ == "__main__":
    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    curves(M)
    bars(M)
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
        print(json.dumps(M["anim"], ensure_ascii=False))
