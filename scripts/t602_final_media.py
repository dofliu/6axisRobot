"""T602 收尾：圖表與動畫（讀 docs/test-reports/data/<TAG>.json）。

圖 1 `_scaling.png`：成功率對訓練預算（段末存檔）——兩任務 × 兩環境，原判定與嚴格判定，另標協定 v3。
圖 2 `_fit.png`：四種曲線的擬合與外推到 99 %（base、原判定）；虛線＝只用前半段預算擬合的同一種曲線。
圖 3 `_cost.png`：對腳本的放置誤差比、週期比、有效產能比（段末存檔；產能用嚴格判定）對累計核·時。
動畫：同一條鏈在三個預算點與腳本，同一情境（base 環境，畫面為 45° 視角與俯視）。選法見 `choose`。

PYTHONPATH=.:scripts python3 scripts/t602_final_media.py [--plots]
"""

from __future__ import annotations

import json
import sys
from multiprocessing import get_context

import matplotlib
import t602_final as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = F.ROOT / "docs" / "media"
BLUE, ORANGE, AQUA, YELLOW, INK, SUB, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666", "#d9d9d9"
TNAME = {"place": "固定方塊取放（place）", "randplace": "隨機方位取放（randplace）"}
ENAME = {"base": "訓練環境", "train": "修正後環境（直接移植）"}
KNAME = {"plateau": "持平", "exp": "指數飽和", "power": "冪律", "power_floor": "冪律＋下限"}
KCOL = {"plateau": SUB, "exp": BLUE, "power": ORANGE, "power_floor": AQUA}
W, H = 300, 225


def style(a):
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(colors=SUB, labelsize=9)


def ends(M: dict, task: str) -> dict:
    """(鏈 → 依步數排序的段末存檔 key)。"""
    out: dict[str, list] = {}
    for k, v in sorted(M["policies"].items(), key=lambda x: x[1]["t"]):
        if v["set"] == "end" and v["task"] == task:
            out.setdefault(v["chain"], []).append(k)
    return out


def logx(a, hi=4.6):
    a.set_xscale("log", base=2)
    a.set_xticks([0.5, 1, 2, 4], ["0.5×", "1×", "2×", "4×"])
    a.set_xlim(0.44, hi)
    a.minorticks_off()


def scaling(M):
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8), sharex=True, sharey=True, constrained_layout=True)
    for j, task in enumerate(("place", "randplace")):
        C, b1 = ends(M, task), M["B1"][task]
        for i, e in enumerate(("base", "train")):
            a, G = ax[i, j], M["groups"]
            for q, c, lb in (("success", BLUE, "原判定"), ("strict", ORANGE, "超速視為失敗")):
                if e == "train" and q == "strict":  # 幾乎沒有超速，兩條線重合
                    a.text(0.46, 0.04, "幾乎沒有超速，兩種判定相同", fontsize=9, color=SUB)
                    continue
                for ks in C.values():
                    a.plot([M["policies"][k]["t"] / b1 for k in ks], [G[f"{e}/{k}"][q]["rate"] for k in ks], color=c, lw=0.8, alpha=0.45)
                P = M["S2"][task][f"{e}/{'raw' if q == 'success' else 'strict'}"]["mean"]
                full = [p for p in P if p[2] == 3]
                a.plot([p[0] for p in full], [p[1] for p in full], color=c, lw=2.2, marker="o", ms=6, mec="white", mew=1.2, label=f"{lb}（三鏈平均）")
                a.plot([p[0] for p in P if p[2] < 3], [p[1] for p in P if p[2] < 3], color=c, ls="none", marker="o", ms=6, mfc="white", mew=1.4)
            v3 = [k for k, v in M["policies"].items() if v["set"] == "v3" and v["task"] == task]
            a.plot(np.mean([M["policies"][k]["t"] for k in v3]) / b1, np.mean([G[f"{e}/{k}"]["success"]["rate"] for k in v3]),
                   color=INK, marker="D", ms=7, ls="none", mfc="none", mew=1.5, label="協定 v3，原判定（三鏈平均）")
            s = G[f"{e}/scripted/{task}"]["success"]["rate"]
            a.axhline(s, color=INK, lw=1, ls="--")
            a.text(0.46, s + 0.012, f"腳本 {s:.3f}", fontsize=9, color=INK)
            a.set_title(f"{TNAME[task]}｜{ENAME[e]}", fontsize=10.5, color=INK)
            logx(a)
            a.set_ylim(0, 1.09)
            style(a)
    for a in ax[1]:
        a.set_xlabel("訓練步數／B₁（B₁＝T207 採用的預算）", color=SUB)
    for a in ax[:, 0]:
        a.set_ylabel("成功率（200 測試情境）", color=SUB)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=3, fontsize=9.5)
    fig.savefig(MEDIA / f"{F.TAG}_scaling.png", dpi=120)
    plt.close(fig)


def fits(M):
    from sixaxis import scaling as S

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, constrained_layout=True)
    x = np.geomspace(0.35, 64, 400)
    for a, task in zip(ax, ("place", "randplace"), strict=True):
        s2, C, b1 = M["S2"][task]["base/raw"], ends(M, task), M["B1"][task]
        ks = [k for c in C.values() for k in c]
        m, y = np.array([M["policies"][k]["t"] / b1 for k in ks]), np.array([M["groups"][f"base/{k}"]["success"]["rate"] for k in ks])
        cut = m <= M["split"][task] / b1 + 1e-9
        for k in S.KINDS:
            f = S.fit_many(k, m, y)
            a.plot(x, S.predict(f, x)[0], color=KCOL[k], lw=2, label=KNAME[k] + ("（AICc 最佳）" if s2["fit"]["best"] == k else ""))
            if k in s2["hindcast"]["models"] and k != "plateau":
                a.plot(x, S.predict(S.fit_many(k, m[cut], y[cut]), x)[0], color=KCOL[k], lw=1.2, ls=(0, (4, 3)))
        a.plot(m[cut], y[cut], color=INK, ls="none", marker="o", ms=5, mec="white")
        a.plot(m[~cut], y[~cut], color=INK, ls="none", marker="o", ms=5, mfc="white")
        a.axhline(0.99, color=INK, lw=1, ls=":")
        a.text(0.37, 1.0, "99 %", fontsize=9, color=INK, va="bottom")
        a.set_xscale("log", base=2)
        a.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64], [f"{v:g}×" for v in (0.5, 1, 2, 4, 8, 16, 32, 64)])
        a.minorticks_off()
        a.set_ylim(0, 1.09)
        a.set_title(TNAME[task], fontsize=10.5, color=INK)
        a.set_xlabel("訓練步數／B₁", color=SUB)
        a.legend(frameon=False, fontsize=9, loc="lower right")
        style(a)
    ax[0].set_ylabel("成功率（200 測試情境，訓練環境）", color=SUB)
    fig.savefig(MEDIA / f"{F.TAG}_fit.png", dpi=120)
    plt.close(fig)


def cost(M):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True, constrained_layout=True)
    rows = (("acc_ratio", "放置誤差／腳本（對數）"), ("t_ratio", "成功時的週期／腳本"), ("thr", "有效產能／腳本（超速視為失敗）"))
    for i, task in enumerate(("place", "randplace")):
        for e, c in (("base", BLUE), ("train", ORANGE)):
            g = sorted((v for k, v in M["S3"][task][e].items() if k.startswith("end@")), key=lambda v: v["core_h"])
            x = [v["core_h"] for v in g]
            for a, (q, _) in zip(ax[i], rows, strict=True):
                y = [v[q]["ratio"] if q == "thr" else v[q] for v in g]
                a.plot(x, y, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=ENAME[e])
                if q == "thr":
                    a.vlines(x, [v["thr"]["lo"] for v in g], [v["thr"]["hi"] for v in g], color=c, lw=1.2)
        for a, (q, lb) in zip(ax[i], rows, strict=True):
            a.axhline(1, color=INK, lw=1, ls="--")
            a.set_title(f"{TNAME[task]}：{lb}", fontsize=10, color=INK)
            if q == "acc_ratio":
                a.set_yscale("log")
                a.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
                a.minorticks_off()
                a.set_ylim(0.8, 60)
            else:
                a.set_ylim(0, None)
            style(a)
    for a in ax[1]:
        a.set_xlabel("累計訓練時間 [核·時／鏈]", color=SUB)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=2, fontsize=9.5)
    fig.savefig(MEDIA / f"{F.TAG}_cost.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------- 動畫
def choose(M: dict) -> list[tuple[str, list[str], int]]:
    """每個任務一段：種子 0 的鏈取最少、1× 附近（place 1.4×）與目前最多的段末存檔；情境＝第一個「最少預算失敗、最多預算成功」者。
    另加 place 的一段：第一個「最多預算仍失敗」者。用來展示變化與剩下的失敗，不代表比例。"""
    out = []
    pick = {"place": (0, 1, -1), "randplace": (0, 1, -1)}
    for task in ("place", "randplace"):
        ks = [ends(M, task)[f"{F.SHORT[task]}_s0"][i] for i in pick[task]]
        a, b = M["succ"][f"base/{ks[0]}"], M["succ"][f"base/{ks[-1]}"]
        out.append((task, ks, F.C.SEEDS[next(i for i in range(200) if a[i] == "0" and b[i] == "1")]))
        if task == "place":
            out.append((task, ks, F.C.SEEDS[b.index("0")]))
    return out


def _episode(a):
    task, key, path, seed = a
    import t602_pair_anim as PA  # noqa: F401  （同一組視角）
    import torch

    from sixaxis import budget as B
    from sixaxis.rlplace import run_place_episode

    torch.set_num_threads(1)
    env = B.make_env(task, {**B.TEST_ENV[task], "render_mode": "rgb_array", "render_size": (W, H)})
    if key == "scripted":
        from sixaxis.rlplace import ScriptedPlacePolicy
        from sixaxis.rlrand import ScriptedRandPlacePolicy

        pol = (ScriptedPlacePolicy if task == "place" else ScriptedRandPlacePolicy)(env)
    else:
        from sixaxis.rltrain import SB3Policy

        model, _ = B._new_model(task, env, 0, {}, buffer_size=1)
        model.policy.actor.load_state_dict(F.actor_of(path))
        pol = SB3Policy(model)
    grab = []

    def render():
        a = env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.4, yaw=60, pitch=-30, size=(W, H), supersample=1)
        b = env.pbr.render(target=(0.475, 0.0, 0.1), distance=0.9, yaw=90, pitch=-80, size=(W, H), supersample=1)
        grab.append(np.concatenate([a, b], axis=0))

    env.render = render
    e = run_place_episode(env, pol, seed, record=True, frames=True, frame_every=2)
    env.close()
    e.pop("frames", None)
    return e, grab


def anim(M) -> dict:
    import imageio.v2 as imageio
    from PIL import Image
    from t201_report import label

    P, segs = F.policies(), choose(M)
    js = [(task, k, None if k == "scripted" else P[k]["path"], sd) for task, ks, sd in segs for k in [*ks, "scripted"]]
    with get_context("spawn").Pool(4) as p:
        res = p.map(_episode, js, chunksize=1)
    frames, info = [], []
    for n, (task, ks, sd) in enumerate(segs):
        eps = res[4 * n:4 * n + 4]
        names, rates = [], []
        for k, (e, _) in zip([*ks, "scripted"], eps, strict=True):
            g = M["groups"][f"base/{k}" if k != "scripted" else f"base/scripted/{task}"]["success"]["rate"]
            names.append("scripted" if k == "scripted" else f"{M['policies'][k]['t'] / M['B1'][task]:.1f}x budget")
            rates.append(g)
            exp = True if k == "scripted" else M["succ"][f"base/{k}"][F.C.SEEDS.index(sd)] == "1"
            if e["success"] != exp:
                raise RuntimeError(f"重播與評估不同：{task} {k} {sd}")
        for i in range(max(len(g) for _, g in eps)):
            col = []
            for (e, g), nm, r in zip(eps, names, rates, strict=True):
                end = (" OK" if e["success"] else " FAIL") if i >= len(g) - 1 else ""
                col.append(label(g[min(i, len(g) - 1)], f"{F.SHORT[task]} {nm}: {r:.3f} | {sd}{end}"))
            frames.append(np.concatenate(col, axis=1))
        frames += [frames[-1]] * 8
        info.append({"task": task, "keys": ks, "seed": sd, "names": names, "rates": rates,
                     "success": [bool(e["success"]) for e, _ in eps], "e_mm": [1e3 * e["e_xy_final"] for e, _ in eps]})
        if n == 0:
            curves(eps, names, sd)
    imageio.mimsave(MEDIA / f"{F.TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((800, 300), Image.LANCZOS) for x in frames[::3]]
    pal = [x.quantize(colors=48, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{F.TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)
    n0 = max(len(g) for _, g in res[:4])
    Image.fromarray(frames[n0 - 1]).save(MEDIA / f"{F.TAG}_key.png", optimize=True)
    return {"segments": info, "frames": len(frames)}


def curves(eps, names, sd):
    fig, ax = plt.subplots(4, 4, figsize=(15, 9), sharex=True, sharey="row", constrained_layout=True)
    for j, ((e, _), nm) in enumerate(zip(eps, names, strict=True)):
        L = e["log"]
        for i, y in enumerate((np.degrees(L["q"]), np.degrees(L["qd"]), L["tau"], 1e3 * np.asarray(L["e_goal"]))):
            ax[i, j].plot(L["t"], y, lw=1.1, color=INK if i == 3 else None)
            style(ax[i, j])
        ax[1, j].axhline(180, color=INK, lw=0.8, ls="--")
        ax[1, j].axhline(-180, color=INK, lw=0.8, ls="--")
        ax[0, j].set_title(f"{nm.replace('x budget', '× 預算').replace('scripted', '腳本')}，情境 {sd}：{'成功' if e['success'] else '失敗'}", fontsize=10)
        ax[3, j].set_xlabel("時間 [s]", color=SUB)
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]\n（虛線：上限 180）", "關節力矩 [N·m]", "物件–目標距離 [mm]"), strict=True):
        a.set_ylabel(lab, color=SUB)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=3, fontsize=7, frameon=False)
    fig.savefig(MEDIA / f"{F.TAG}_joint_curves.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    scaling(M)
    fits(M)
    cost(M)
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], ensure_ascii=False, indent=1))
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
