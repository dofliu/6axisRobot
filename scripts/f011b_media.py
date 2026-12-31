"""F011b 圖表與動畫（讀 docs/test-reports/data/<TAG>.json）。

圖 1 `_curves.png`：三個種子的段內學習曲線（舊環境 vs 修正後環境）。
圖 2 `_eval.png`：200 情境的成功率、超限回合、力矩飽和、有效產能比。
圖 3 `_transfer.png`：舊環境訓練的策略移植到修正後環境（探索性）。
動畫：三欄對照（見 `anim`），重播的成敗與 200 情境評估核對。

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
            + [(f"train/t602_ckpt_s{s}", f"T602 最新 種子 {s}（移植）", GRAY) for s in F.SEEDS]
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


def transfer(M):
    """訓練步數與有效產能比：原環境（不檢查超限／超限即失敗）與加了指令限制的修正後環境。"""
    E, G = M["explore"]["E2"], M["groups"]
    keys = [("old_last", "112"), ("t602_b1", "158"), ("t602_b2", "316"), ("t602_ckpt", "448–560")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    x = np.arange(len(keys))
    for (env, q, c, lb), dx in zip((("base", "rate", OLD, "原環境，不檢查超限"), ("base", "rate_strict", "#eda100", "原環境，超限即失敗"), ("train", "rate_strict", NEW, "修正後環境＋指令限制，超限即失敗")), (-0.1, 0.0, 0.1), strict=True):
        v = [E[f"{env}/{k}"][q] for k, _ in keys]
        y = np.array([e["ratio"] for e in v])
        ax[0].errorbar(x + dx, y, yerr=[y - [e["lo"] for e in v], [e["hi"] for e in v] - y], color=c, lw=2, marker="o", ms=7, capsize=3, label=lb)
        for i, e in enumerate(v):
            ax[0].plot(np.full(3, x[i] + dx + 0.05), list(e["per"].values()), ls="", marker="_", ms=9, color=c, alpha=0.7)
    ax[0].axhline(1, color=INK, lw=1, ls="--")
    ax[0].text(0.3, 1.04, "腳本基準", fontsize=9)
    ax[0].set_ylabel("有效產能／同環境腳本")
    ax[0].set_title("舊環境訓練的策略：圓點＝3 種子平均與情境抽樣區間，短橫線＝各種子", fontsize=10.5)
    ax[0].legend(frameon=False, fontsize=9)
    for env, c, lb, dx in (("base", OLD, "原環境", -0.08), ("train", NEW, "修正後環境＋指令限制", 0.08)):
        S = np.array([[G[f"{env}/{k}_s{s}"]["success"]["rate"] for s in F.SEEDS] for k, _ in keys])
        ax[1].plot(x + dx, S.mean(1), color=c, lw=2, marker="o", ms=7, label=lb)
        for j in range(3):
            ax[1].plot(x + dx, S[:, j], ls="", marker="_", ms=10, color=c, alpha=0.8)
    ax[1].set_ylim(0, 1.02)
    ax[1].set_ylabel("成功率（200 情境）")
    ax[1].legend(frameon=False, fontsize=9, loc="lower right")
    ax[1].set_title("移植後的成功率", fontsize=10.5)
    for a in ax:
        a.set_xticks(x, [k for _, k in keys])
        a.set_xlabel("在原環境的訓練步數 [千步]")
        style(a)
    fig.savefig(MEDIA / f"{F.TAG}_transfer.png", dpi=120)


def anim(M) -> dict:
    """三欄：舊模型（原環境）／F011b 新模型／T602 最新 checkpoint 移植（後兩者在修正後環境）。
    情境：第一個三者都成功的；第一個新模型把物件送到目標卻沒有放開、移植策略成功的。"""
    import imageio.v2 as imageio
    from PIL import Image
    from t201_report import label

    from sixaxis import budget as B
    from sixaxis.rlplace import run_place_episode

    s = max(F.SEEDS, key=lambda i: M["groups"][f"train/new_last_s{i}"]["success"]["rate"])
    col = (("base", f"old_last_s{s}", "old model, old env"), ("train", f"new_last_s{s}", "F011b: retrained"), ("train", f"t602_ckpt_s{s}", "T602 policy + command limit"))
    R = [M["rows"][f"{e}/{n}"] for e, n, _ in col]
    P = list(zip(*R, strict=True))
    seeds = [x for x in (next((a["seed"] for a, b, c in P if a["success"] and b["success"] and c["success"]), None),
                         next((a["seed"] for a, b, c in P if not b["success"] and b["acc_mm"] < 20 and c["success"]), None)) if x is not None]
    W, H = 320, 240
    frames, eps = [], {}
    for sd in seeds:
        for j, (e, nm, _) in enumerate(col):
            env = B.make_env("place", {**F.ENVS[e], "render_mode": "rgb_array", "render_size": (W, H)})
            pol, grab = F._policy(env, nm), []

            def render(env=env, grab=grab):
                a = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(W, H), supersample=1)
                b = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(W, H), supersample=1)
                grab.append(np.concatenate([a, b], axis=0))

            env.render = render
            r = run_place_episode(env, pol, sd, record=True, frames=True, frame_every=2)
            env.close()
            if r["success"] != next(x for x in R[j] if x["seed"] == sd)["success"]:
                raise RuntimeError(f"重播與評估不同：{nm} {sd}")
            eps[sd, j] = (r, grab)
        n = max(len(eps[sd, j][1]) for j in range(3))
        for i in range(n):
            row = []
            for j in range(3):
                r, gr = eps[sd, j]
                end = "" if i < len(gr) - 1 else (" SUCCESS" if r["success"] else " NOT RELEASED")
                row.append(label(gr[min(i, len(gr) - 1)], f"{col[j][2]} | {sd}{end}"))
            frames.append(np.concatenate(row, axis=1))
        if sd == seeds[-1]:
            Image.fromarray(frames[-1]).save(MEDIA / f"{F.TAG}_key.png", optimize=True)
        frames += [frames[-1]] * 8
    imageio.mimsave(MEDIA / f"{F.TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    pal = [Image.fromarray(x).resize((720, 360), Image.LANCZOS).quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in frames[::2]]
    pal[0].save(MEDIA / f"{F.TAG}.gif", save_all=True, append_images=pal[1:], duration=200, loop=0, optimize=True)
    fig, ax = plt.subplots(4, 3, figsize=(15, 9), sharex=True, sharey="row", constrained_layout=True)
    for j, (_, _, nm) in enumerate((("", "", "舊模型，原環境"), ("", "", "F011b 新模型"), ("", "", "T602 最新策略移植"))):
        L = eps[seeds[0], j][0]["log"]
        for i, y in enumerate((np.degrees(L["q"]), np.degrees(L["qd"]), L["tau"], 1e3 * np.asarray(L["e_goal"]))):
            ax[i, j].plot(L["t"], y, lw=1.1, color=INK if i == 3 else None)
            style(ax[i, j])
        ax[0, j].set_title(f"{nm}（種子 {s}，情境 {seeds[0]}）", fontsize=10.5)
        ax[3, j].set_xlabel("時間 [s]")
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]\n（控制步取樣）", "馬達力矩 [N·m]", "物件–目標距離 [mm]"), strict=True):
        a.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=7, frameon=False)
    fig.savefig(MEDIA / f"{F.TAG}_joint_curves.png", dpi=90)
    return {"seed_model": s, "scenarios": seeds, "frames": len(frames),
            "episodes": [{"seed": sd, "model": col[j][1], "env": col[j][0], "success": r["success"], "e_xy_mm": 1e3 * r["e_xy_final"], "steps": r["steps"]} for (sd, j), (r, _) in eps.items()]}


if __name__ == "__main__":
    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    curves(M)
    bars(M)
    transfer(M)
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
        print(json.dumps(M["anim"], ensure_ascii=False))
