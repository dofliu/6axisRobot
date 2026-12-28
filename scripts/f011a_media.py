"""F011a 圖與動畫（資料：scripts/f011a_report.py --analyse 的 JSON＋F010 JSON）。

圖 1 sensitivity：轉子慣量倍率對（a）超限回合比例與力矩飽和、（b）最佳 RL／傳統 的有效產能比；
圖 2 methods：各方法每回合的關節速度峰值，原模型 vs 兩個選項都開；
圖 3 bench：偏心閉合的關節速度峰值對轉子慣量（PyBullet 近似 vs MuJoCo 原生 armature）；
圖 4 cells：工作站三項任務的關節速度峰值與馬達力矩需求；
圖 5 joint_curves：動畫情境的關節角、逐子步關節速度、馬達力矩、物件–目標距離。
動畫：同一 RL 策略、同一情境，左＝原模型、右＝轉子慣量＋手指限速；原模型閉合前後以 4 ms 間隔慢動作。

PYTHONPATH=.:scripts python3 scripts/f011a_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import f010_media as M10
import f011a_report as F
import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

INK, MUTED, BLUE, ORANGE, LIGHT, LIM = M10.INK, M10.MUTED, "#2a78d6", "#eb6834", "#7db0ea", 180.0
TCOL = {"pick": "#2a78d6", "place": "#eb6834", "randplace": "#1f9d6b"}
MEDIA, style, short = M10.MEDIA, M10.style, M10.short
W, H = 480, 340


def save(fig, name: str) -> str:
    f = f"{F.TAG}_{name}.png"
    fig.savefig(MEDIA / f, dpi=100)
    plt.close(fig)
    return f


def sensitivity(M: dict) -> str:
    gs, x = ["slow", *F.SENS], np.arange(5)
    lab = ["0\n（只限手指）", *[f"{s}\n（腕 {float(s) * DT.ROTOR_UR5[5]:.3f}）" for s in ("0.05", "0.2", "0.5", "1.0")]]
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.0))
    P = M["pooled"]
    e = [P[g]["over"] for g in gs]
    y = [100 * v["rate"] for v in e]
    ax[0].errorbar(x, y, yerr=[[a - 100 * v["lo"] for a, v in zip(y, e, strict=True)], [100 * v["hi"] - a for a, v in zip(y, e, strict=True)]],
                   color=BLUE, marker="o", ms=7, lw=2, capsize=3, label="關節速度超限的回合")
    s = [100 * P[g]["sat_ep"]["rate"] for g in F.SENS]
    ax[0].plot(x[1:], s, color=ORANGE, marker="s", ms=7, lw=2, label="馬達力矩曾飽和的回合")
    ax[0].axhline(100 * P["t207"]["over"]["rate"], color=MUTED, lw=1.2, ls="--")
    ax[0].text(4.2, 100 * P["t207"]["over"]["rate"] - 1.5, "原模型的超限比例", ha="right", va="top", fontsize=9.5, color=MUTED)
    for a, b in zip(x, y, strict=True):
        ax[0].text(a, b + 3 if b < 90 else b - 7, f"{b:.1f}", ha="center", fontsize=9.5, color=INK)
    ax[0].set_ylabel("7 個 RL 模型 × 200 情境 [%]")
    ax[0].set_title("超限減少的同時，力矩飽和變多", fontsize=11)
    ax[0].legend(frameon=False, fontsize=9.5, loc="center right")
    ax[0].set_ylim(-3, 108)
    ends: list = []  # [標籤 y, 任務, 數值]
    for t in F.GRASP:
        r = [M["judge"][g]["J4"][t]["ratio_strict"] for g in gs]
        ax[1].plot(x, r, color=TCOL[t], marker="o", ms=7, lw=2, label=t)
        ends.append([r[-1], t, r[-1]])
        ax[1].plot(4, M["judge"]["rotor"]["J4"][t]["ratio_strict"], color=TCOL[t], marker="D", ms=8, mfc="white", mew=2, lw=0)
        ends.append([M["judge"]["rotor"]["J4"][t]["ratio_strict"], t, M["judge"]["rotor"]["J4"][t]["ratio_strict"]])
        ax[1].plot(-0.55, M["judge"]["t207"]["J4"][t]["ratio_orig"], color=TCOL[t], marker="_", ms=16, mew=2.5)
    ends.sort()
    for a, b in zip(ends[:-1], ends[1:], strict=True):  # 標籤間距至少 0.075
        b[0] = max(b[0], a[0] + 0.075)
    for y1, t, v in ends:
        ax[1].text(4.12, y1, f"{t} {v:.2f}", color=TCOL[t], fontsize=9.5, va="center")
    ax[1].text(3.88, 1.56, "空心＝只加轉子，\n手指不限速", fontsize=9, color=MUTED, ha="right", va="center")
    ax[1].text(-0.55, 0.06, "短橫線＝\nT207 原判定", fontsize=8.5, color=MUTED, ha="center")
    ax[1].axhline(1.0, color=MUTED, lw=1.2, ls="--")
    ax[1].set_xlim(-0.9, 5.1)
    ax[1].set_ylim(0, None)
    ax[1].set_ylabel("最佳 RL／傳統 的有效產能比（超限即失敗）")
    ax[1].set_title("高於 1（虛線）＝ RL 的有效產能較高", fontsize=11)
    for a in ax:
        a.set_xticks(x, lab, fontsize=9.5)
        a.set_xlabel("轉子慣量倍率（1 ＝ UR5 文獻值；括號內 kg·m²），連線的條件手指皆限速 0.15 m/s")
        style(a)
    fig.tight_layout()
    return save(fig, "sensitivity")


def methods(M: dict, base: dict) -> str:
    w = [1 + len(C.RL_MODELS[t]) for t in C.TASKS]
    fig, ax = plt.subplots(1, 5, figsize=(16, 4.8), sharey=True, width_ratios=w)
    rng = np.random.default_rng(0)
    for a, t in zip(ax, C.TASKS, strict=True):
        ns = [C.TRAD[t], *C.RL_MODELS[t]]
        for i, n in enumerate(ns):
            for dx, rows, col in ((-0.2, base[t][n], ORANGE), (0.2, M["results"]["full"][t][n], BLUE)):
                pk = np.array([r["speed"]["peak"] for r in rows])
                a.scatter(i + dx + rng.uniform(-0.14, 0.14, len(pk)), pk, s=6, color=col, alpha=0.35, lw=0)
                a.plot([i + dx - 0.17, i + dx + 0.17], [np.median(pk)] * 2, color=INK, lw=1.8)
        a.axhline(LIM, color=MUTED, lw=1.3, ls="--")
        a.set_yscale("log")
        a.set_ylim(20, 6000)
        a.set_xticks(range(len(ns)), [short(n) for n in ns], rotation=40, ha="right", fontsize=8.5)
        a.set_title(M10.TLAB[t], fontsize=11)
        style(a)
    ax[0].set_ylabel("每回合關節速度峰值 [deg/s]（對數）")
    ax[0].set_yticks([20, 50, 100, 180, 500, 1000, 2000], ["20", "50", "100", "180", "500", "1000", "2000"])
    fig.suptitle("橘＝原模型、藍＝轉子慣量＋手指限速（200 情境）；虛線＝上限 180 deg/s；短橫線＝中位數", fontsize=10, y=0.985)
    fig.tight_layout()
    return save(fig, "methods")


def bench(M: dict) -> str:
    B = M["bench"]["close"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.9))
    ss = [s for s in F.BENCH_S if s is not None]
    for e, col, mk, nm in (("pb", BLUE, "o", "PyBullet（近似）"), ("mj:ell", ORANGE, "s", "MuJoCo（原生 armature）")):
        for a, rel in zip(ax, (False, True), strict=True):
            mid, lo, hi = [], [], []
            for s in ss:
                r = [x["peak"] / (next(b["peak"] for b in B if b["engine"] == e and b["scale"] is None and b["y_mm"] == x["y_mm"]) if rel else 1.0)
                     for x in B if x["engine"] == e and x["scale"] == s and x["y_mm"] >= 4.0]
                mid.append(np.median(r))
                lo.append(min(r))
                hi.append(max(r))
            a.fill_between(ss, lo, hi, color=col, alpha=0.15, lw=0)
            a.plot(ss, mid, color=col, marker=mk, ms=7, lw=2, label=nm)
    for e, col in (("pb", BLUE), ("mj:ell", ORANGE)):
        v = [x["peak"] for x in B if x["engine"] == e and x["scale"] is None and x["y_mm"] >= 4.0]
        ax[0].errorbar(0.0125, np.median(v), yerr=[[np.median(v) - min(v)], [max(v) - np.median(v)]], color=col, marker="_", ms=14, mew=2.5, capsize=4)
    ax[0].text(0.0125, 7.2, "無轉子", ha="center", fontsize=9.5, color=MUTED)
    ax[0].axhline(LIM, color=MUTED, lw=1.2, ls="--")
    ax[0].text(1.05, LIM * 1.06, "上限 180", ha="right", fontsize=9, color=MUTED)
    ax[0].set_ylabel("關節速度峰值 [deg/s]")
    ax[0].set_title("偏心 4–12 mm、手指不限速的閉合（線＝中位數，帶＝範圍）", fontsize=11)
    ax[1].set_ylabel("相對於無轉子的比值")
    ax[1].set_title("兩個引擎的相對降幅", fontsize=11)
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks(ss, [str(s) for s in ss])
        a.minorticks_off()
        a.set_xlabel("轉子慣量倍率（1 ＝ UR5 文獻值）")
        a.legend(frameon=False, fontsize=9.5)
        style(a, "both")
    ax[0].set_ylim(6, 600)
    ax[0].set_yticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    ax[1].set_yticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1"])
    fig.tight_layout()
    return save(fig, "bench")


def cells(M: dict) -> str:
    S = M["cells"]["summary"]
    names = {"t111": "T111 分類揀選", "t208a": "T208a 行為樹工作站", "t305b": "T305b 故障班次（600 s）"}
    cols = {"base": ORANGE, "finger": "#f2b48f", "rotor": LIGHT, "full": BLUE}
    zh = {"base": "原模型", "finger": "只限手指", "rotor": "只加轉子", "full": "兩者"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for i, (k, nm) in enumerate(names.items()):
        cs = [c for c in cols if c in S[k]]
        for j, c in enumerate(cs):
            x = i + 0.19 * (j - (len(cs) - 1) / 2)
            for a, v in ((ax[0], S[k][c]["peak"]), (ax[1], S[k][c]["tau"])):
                a.scatter([x] * len(v), v, s=46, color=cols[c], edgecolor=INK, lw=0.5, zorder=3, label=zh[c] if i == 0 else None)
    ax[0].axhline(LIM, color=MUTED, lw=1.2, ls="--")
    ax[0].text(2.45, LIM + 6, "上限 180", ha="right", fontsize=9, color=MUTED)
    ax[1].axhline(1.0, color=MUTED, lw=1.2, ls="--")
    ax[1].text(2.45, 1.02, "額定力矩", ha="right", fontsize=9, color=MUTED)
    ax[0].set_ylabel("整回合關節速度峰值 [deg/s]")
    ax[1].set_ylabel("馬達力矩需求 τ/τ_max 的最大值")
    ax[0].set_ylim(0, None)
    ax[1].set_ylim(0, 1.08 * max(max(x["tau"]) for by in S.values() for x in by.values()))
    for a in ax:
        a.set_xticks(range(3), list(names.values()))
        a.set_xlim(-0.5, 2.5)
        style(a)
    ax[0].legend(frameon=False, fontsize=9.5, ncol=4, loc="lower center")
    fig.suptitle("每點＝一個種子", fontsize=10)
    fig.tight_layout()
    return save(fig, "cells")


# ---------------------------------------------------------------- 動畫與關節曲線
ANIM = ("randplace", "sac_rand_demo_s2")


def overlay(img, title: str, t: float, v: float, vmax: float, tau: float, slow: bool):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(20, 24, 30))
    d.text((6, 3), f"{title} | t={t:5.3f}s" + (" | SLOW x12.5" if slow else ""), fill=(240, 240, 240))
    y0 = im.height - 58
    d.rectangle([0, y0, im.width, im.height], fill=(20, 24, 30))
    for i, (txt, val, lim, full) in enumerate(((f"max joint speed {v:5.0f} deg/s  (limit 180, episode peak {vmax:.0f})", v, LIM, 600.0),
                                               (f"max motor torque {100 * tau:4.0f} % of rated", tau, 1.0, 1.1))):
        y = y0 + 28 * i
        d.text((8, y + 2), txt, fill=(240, 240, 240))
        hot = v > lim if i == 0 else tau >= lim - 1e-9
        d.rectangle([8, y + 16, 8 + (im.width - 16) * min(val, full) / full, y + 25], fill=(235, 104, 52) if hot else (42, 120, 214))
        xl = 8 + (im.width - 16) * lim / full
        d.line([xl, y + 14, xl, y + 27], fill=(240, 240, 240), width=2)
    return np.asarray(im)


def replay(task: str, name: str, seed: int, cond: str) -> dict:
    from sixaxis.rlplace import run_place_episode

    env, pol = C.make(task, name, render_mode="rgb_array", render_size=(W, H), **F.COND[cond])
    m = A.SpeedMeter(env).attach()
    shots, st, tau = [], {"close": None, "vmax": 0.0}, []
    n_sub, dt, cb0 = env.n_sub, env.dt, env.substep_cb
    ap = env.pbr.apply_torques

    def apply(x):
        tau.append(np.abs(np.asarray(x) / env.robot.tau_max).max())
        ap(x)

    env.pbr.apply_torques = apply

    def cb(*a):
        cb0(*a)
        i = len(m.qd)
        v = np.degrees(np.abs(np.array(m.qd[-n_sub:]))).max(axis=1)
        st["vmax"] = max(st["vmax"], float(v[-1]))
        if env.grip_cmd > 0 and st["close"] is None:
            st["close"] = i - 1
        c = st["close"]
        if c is not None and i - c <= int(0.15 / dt):
            if (i - c) % 2 == 1:
                p = env.last["p"]
                shots.append((True, i * dt, float(v[-2:].max()), st["vmax"], max(tau[-2:]),
                              env.pbr.render(target=(p[0], p[1], 0.17), distance=0.6, yaw=35, pitch=-12, size=(W, H), supersample=1)))
        elif i % n_sub == 0:
            shots.append((False, i * dt, float(v.max()), st["vmax"], max(tau[-n_sub:]),
                          env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.3, yaw=60, pitch=-28, size=(W, H), supersample=1)))

    env.substep_cb = cb
    e = run_place_episode(env, pol, seed, record=True)
    s = m.summary(e["t_success"])
    qd = np.degrees(np.array(m.qd))
    m.detach()
    env.close()
    return {"e": e, "s": s, "qd": qd, "shots": shots, "dt": dt}


MODES = {"base": ("original model", "原模型"), "full": ("rotor inertia + finger speed limit", "轉子慣量＋手指限速")}


def anim(M: dict, base: dict) -> dict:
    task, name = ANIM
    src = {"base": base[task][name], "full": M["results"]["full"][task][name]}
    med = np.median([r["speed"]["peak"] for r in src["base"] if r["success"] and r["speed"]["over"]])
    # 選法（同 F010）：兩個條件都成功、原模型超限而新模型不超限的情境中，原模型峰值最接近「成功且超限回合」中位數者
    ok = [(abs(x["speed"]["peak"] - med), x["seed"]) for x, y in zip(*src.values(), strict=True)
          if x["success"] and x["speed"]["over"] and y["success"] and not y["speed"]["over"]]
    seed = min(ok)[1]
    E = {g: replay(task, name, seed, g) for g in MODES}
    for g, r in E.items():
        row = next(x for x in src[g] if x["seed"] == seed)
        if r["e"]["success"] != row["success"] or r["s"]["peak"] != row["speed"]["peak"]:
            raise RuntimeError(f"重播與 200 情境評估不同：{g} {seed}")
    parts = []
    for r in E.values():
        close = [s[0] for s in r["shots"]]
        k0, k1 = close.index(True), len(close) - close[::-1].index(True)
        parts.append((r["shots"][:k0], r["shots"][k0:k1], r["shots"][k1:]))
    frames = []
    for j in range(3):
        for i in range(max(len(p[j]) for p in parts)):
            row = []
            for p, (nm, _) in zip(parts, MODES.values(), strict=True):
                s = p[j][min(i, len(p[j]) - 1)]
                row.append(overlay(s[5], nm, s[1], s[2], s[3], s[4], s[0]))
            frames.append(np.concatenate(row, axis=1))
    frames += [frames[-1]] * 8
    imageio.mimsave(MEDIA / f"{F.TAG}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((720, 255), Image.LANCZOS) for x in frames[::3]]
    pal = [x.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{F.TAG}.gif", save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    k = len(parts[0][0]) + int(np.argmax([s[2] for s in parts[0][1]]))
    Image.fromarray(frames[k]).save(MEDIA / f"{F.TAG}_key.png", optimize=True)

    fig, ax = plt.subplots(4, 2, figsize=(14, 9.5), sharex=True, sharey="row")
    for j, (g, r) in enumerate(E.items()):
        L, ts = r["e"]["log"], np.arange(1, len(r["qd"]) + 1) * r["dt"]
        for i, (t, y) in enumerate(((L["t"], np.degrees(L["q"])), (ts, r["qd"]), (L["t"], L["tau"]), (L["t"], 1e3 * L["e_goal"]))):
            ax[i, j].plot(t, y, lw=1.1, color=INK if i == 3 else None)
            style(ax[i, j])
        ax[1, j].axhspan(-LIM, LIM, color=MUTED, alpha=0.12, lw=0)
        ax[0, j].set_title(f"{MODES[g][1]}（峰值 {r['s']['peak']:.0f} deg/s）", fontsize=11)
        ax[3, j].set_xlabel("時間 [s]")
    for a_, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]\n（2 ms 取樣；灰帶＝上限內）", "馬達力矩 [N·m]\n（控制步末）", "物件–目標距離 [mm]"), strict=True):
        a_.set_ylabel(lab)
    fig.suptitle(f"{name}，情境 {seed}", fontsize=11)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "joint_curves")
    return {"task": task, "name": name, "seed": seed, "frames": len(frames),
            "episodes": [{"mode": g, "success": r["e"]["success"], "peak": r["s"]["peak"], "t_success": r["e"]["t_success"],
                          "sat_steps": r["s"]["sat_steps"], "e_xy_mm": 1e3 * r["e"]["e_xy_final"], "steps": r["e"]["steps"]} for g, r in E.items()]}


if __name__ == "__main__":
    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    base = json.loads((F.DATA / f"{F.F010}.json").read_text())["results"]["t207"]
    M["figures"] = [sensitivity(M), methods(M, base), bench(M), cells(M)]
    if "--plots" not in sys.argv:
        M["anim"] = anim(M, base)
        print(json.dumps(M["anim"], indent=1, ensure_ascii=False))
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
