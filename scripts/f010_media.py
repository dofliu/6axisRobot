"""F010 圖與動畫（資料：scripts/f010_report.py 的 JSON）。

圖 1 peaks：各任務各方法每回合的關節速度峰值（2 ms 子步，200 情境）與 180 deg/s 上限；
圖 2 success：原成功率、超限即視為失敗、以及反事實（手指 ≤ 0.15 m/s）下超限即視為失敗的成功率（Wilson 95 %）；
圖 3 mechanism：受控試驗台（偏心量 × 手指速度）與 200 情境中第一次閉合的偏心量對關節速度峰值；
圖 4 joint_curves：動畫情境的關節角、逐子步關節速度、力矩、物件–目標距離（原模型、手指限速、腕部慣量）。
動畫：同一 RL 策略、同一情境，左＝原模型、中＝手指 ≤ 0.15 m/s、右＝腕部慣量 ＋0.1；閉合前後以 4 ms 間隔慢動作。

PYTHONPATH=.:scripts python3 scripts/f010_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import f010_report as F
import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = F.ROOT / "docs" / "media"
INK, MUTED, RL, SLOW = "#191919", "#777777", "#2a78d6", "#eb6834"
LIM = 180.0
TLAB = {"reach": "reach", "pick": "pick", "place": "place", "randplace": "randplace（DR）", "obstplace": "obstplace"}
ANIM = ("place", "sac_place_demo_s1")
W, H = 400, 300


def short(n: str) -> str:
    n = n.replace("t602:place_", "2×步數 ").replace("t602:rand_", "2×步數 ")
    return {"planner_joint": "IK＋五次", "scripted": "腳本 FSM", "planned": "RRT*＋FSM"}.get(
        n, n.replace("sac_", "SAC ").replace("ppo_", "PPO ").replace("place_demo_", "").replace("rand_demo_", "")
        .replace("obst_demo_", "").replace("pick_", ""))


def style(a, axis="y"):
    a.grid(alpha=0.25, axis=axis)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)


def save(fig, M, name: str) -> str:
    f = f"{M['tag']}_{name}.png"
    fig.savefig(MEDIA / f, dpi=100)
    plt.close(fig)
    return f


def rows_of(M, t):
    R = M["results"]
    return {**R["t207"][t], **R["t602"].get(t, {})}


def peaks(M: dict) -> str:
    w = [len(rows_of(M, t)) for t in C.TASKS]
    fig, ax = plt.subplots(1, 5, figsize=(16, 4.8), sharey=True, width_ratios=w)
    rng = np.random.default_rng(0)
    for a, t in zip(ax, C.TASKS, strict=True):
        by = rows_of(M, t)
        for i, (n, rows) in enumerate(by.items()):
            pk = np.array([r["speed"]["peak"] for r in rows])
            col = INK if n == C.TRAD[t] else RL
            a.scatter(i + rng.uniform(-0.3, 0.3, len(pk)), pk, s=7, color=col, alpha=0.35, lw=0)
            a.plot([i - 0.34, i + 0.34], [np.median(pk)] * 2, color=INK, lw=2)
            f = 100 * np.mean(pk > LIM)
            a.text(i, 4200, f"{f:.1f} %" if 0 < f < 2 else f"{f:.0f} %", ha="center", fontsize=9, color=INK)
        a.axhline(LIM, color=SLOW, lw=1.4)
        a.set_yscale("log")
        a.set_ylim(20, 6000)
        a.set_xticks(range(len(by)), [short(n) for n in by], rotation=40, ha="right", fontsize=8.5)
        a.set_title(TLAB[t], fontsize=11)
        style(a)
    ax[0].set_ylabel("每回合關節速度峰值 [deg/s]（對數）")
    ax[0].set_yticks([20, 50, 100, 180, 500, 1000, 2000], ["20", "50", "100", "180", "500", "1000", "2000"])
    fig.suptitle("橘線＝上限 180 deg/s；上方數字＝超限回合比例；黑＝傳統、藍＝RL；短橫線＝中位數", fontsize=10, y=0.985)
    fig.tight_layout()
    return save(fig, M, "peaks")


def success(M: dict) -> str:
    S = M["summary"]
    lab = [(t, n) for t in C.TASKS for n in rows_of(M, t)]
    fig, ax = plt.subplots(figsize=(15, 5.4))
    x, pos, last = 0.0, {}, None
    for t, n in lab:
        x += 1.0 + 0.9 * (last not in (None, t))
        pos[t, n], last = x, t
    series = [("t207", "success", MUTED, "o", "原判定（T207）"), ("t207", "strict", RL, "s", "超限即視為失敗"),
              ("slow", "strict", SLOW, "^", "反事實（手指 ≤ 0.15 m/s）：超限即視為失敗")]
    for k, (g, key, col, mk, name) in enumerate(series):
        first = True
        for (t, n), px in pos.items():
            s = S[g].get(t, {}).get(n) or (S["t602"].get(t, {}).get(n) if g == "t207" else None)
            if s is None:
                continue
            e = s[key]
            y = 100 * e["rate"]
            ax.errorbar(px + 0.25 * (k - 1), y, yerr=[[max(0, y - 100 * e["lo"])], [max(0, 100 * e["hi"] - y)]], color=col,
                        marker=mk, ms=7, lw=0, elinewidth=1.4, capsize=2.5, label=name if first else None)
            first = False
    ax.set_xticks(list(pos.values()), [short(n) for _, n in pos], rotation=40, ha="right", fontsize=9)
    for t in C.TASKS:
        px = [p for (tt, _), p in pos.items() if tt == t]
        ax.text(np.mean(px), 106, TLAB[t], ha="center", fontsize=11, color=INK)
    ax.set_ylim(-3, 113)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("成功率 [%]（200 情境，Wilson 95 %）")
    style(ax)
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, M, "success")


def mechanism(M: dict) -> str:
    B = M["bench"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.0), width_ratios=(1.15, 1, 0.95))
    vs = [None, 1.0, 0.5, 0.15]
    cols = {None: "#0d3f7a", 1.0: "#2a78d6", 0.5: "#7db0ea", 0.15: SLOW}
    for v in vs:
        r = [x for x in B["rows"] if x["v_max"] == v]
        ax[0].plot([x["y_mm"] for x in r], [x["peak"] for x in r], color=cols[v], marker="o", ms=6, lw=2)
        ax[0].text(14.3, r[-1]["peak"], f"{max(x['v_finger'] for x in r):.2g} m/s" + ("（原模型）" if v is None else ""), va="center", fontsize=9,
                   color=INK)
    ax[0].axhline(LIM, color=MUTED, lw=1.2, ls="--")
    ax[0].text(17.9, LIM - 6, "上限 180", fontsize=9, color=MUTED, ha="right", va="top")
    ax[0].set_xlim(-0.3, 18)
    ax[0].set_xticks(range(0, 15, 2))
    ax[0].set_ylim(0, 560)
    ax[0].set_xlabel("物件沿閉合方向的偏心量 [mm]")
    ax[0].set_ylabel("關節速度峰值 [deg/s]")
    ax[0].set_title("受控試驗台：手臂靜止、只閉合夾爪", fontsize=11)
    R = M["results"]
    for (g, t, n), col, name in ((("t207", "place", "scripted"), INK, "腳本 FSM"),
                                 (("t207", "place", ANIM[1]), RL, "RL（SAC s1），原模型"),
                                 (("slow", "place", ANIM[1]), SLOW, "RL（SAC s1），手指 ≤ 0.15 m/s")):
        c = [r["speed"]["closes"][0] for r in R[g][t][n] if r["speed"]["closes"]]
        ax[1].scatter([abs(x["y"]) for x in c], [x["peak"] for x in c], s=22, color=col, alpha=0.6, lw=0, label=name)
    ax[1].axhline(LIM, color=MUTED, lw=1.2, ls="--")
    ax[1].set_xlim(-0.3, 30)
    ax[1].set_ylim(0, None)
    ax[1].set_xlabel("第一次閉合指令當下的偏心量 |y| [mm]")
    ax[1].set_ylabel("閉合後 100 ms 內的峰值 [deg/s]")
    ax[1].set_title("place 的 200 情境", fontsize=11)
    ax[1].legend(fontsize=9, frameon=False)
    G = M["mechanism"]["groups"]
    names = {"t207": "原模型", "slow": "手指\n≤ 0.15 m/s", "inertia": "腕部慣量\n＋0.1 kg·m²", "both": "兩者"}
    for i, g in enumerate(names):
        base = 0.0
        n = G[g]["over"]["n"]
        for col, js, lab in (("#7db0ea", ("3", "4", "5"), "關節 3–5"), ("#0d3f7a", ("6",), "關節 6")):
            h = 100 * sum(G[g]["first_joint"][j] for j in js) / n
            ax[2].bar(i, h, 0.55, bottom=base, color=col, edgecolor="white", lw=1.5, label=lab if i == 0 else None)
            if h > 6:
                ax[2].text(i, base + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=10, color=INK if col == "#7db0ea" else "white")
            base += h
        ax[2].text(i, base + 1.5, f"{100 * G[g]['over']['rate']:.1f} %", ha="center", fontsize=10, color=INK)
    ax[2].set_xticks(range(4), list(names.values()), fontsize=9.5)
    ax[2].set_ylim(0, 108)
    ax[2].set_ylabel("超限回合比例 [%]")
    ax[2].set_title("7 個 RL 模型 × 200 情境，依最先超限的關節", fontsize=11)
    ax[2].legend(fontsize=9, frameon=False, loc="upper right")
    for a in ax:
        style(a)
    fig.tight_layout()
    return save(fig, M, "mechanism")


# ---------------------------------------------------------------- 動畫與關節曲線
def overlay(img, title: str, t: float, v: float, vmax: float, slow: bool):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(20, 24, 30))
    d.text((6, 3), f"{title} | t={t:5.3f}s" + (" | SLOW x12.5" if slow else ""), fill=(240, 240, 240))
    y0, full = im.height - 34, 600.0
    d.rectangle([0, y0, im.width, im.height], fill=(20, 24, 30))
    xl = 8 + (im.width - 16) * LIM / full
    d.rectangle([8, y0 + 17, 8 + (im.width - 16) * min(v, full) / full, y0 + 28], fill=(235, 104, 52) if v > LIM else (42, 120, 214))
    d.line([xl, y0 + 14, xl, y0 + 31], fill=(240, 240, 240), width=2)
    d.text((8, y0 + 3), f"max joint speed {v:5.0f} deg/s   (limit 180, episode peak {vmax:.0f})", fill=(240, 240, 240))
    return np.asarray(im)


def replay(task: str, name: str, seed: int, mode: str) -> dict:
    """重播一回合：每控制步一張畫面；第一次閉合前 1 步起 0.15 s 內每 4 ms 一張近拍。逐子步記錄關節速度。"""
    from sixaxis.rlplace import run_place_episode

    env, pol = F.make(task, name, render_mode="rgb_array", render_size=(W, H))
    if mode == "slow":
        A.limit_finger_speed(env)
    if mode == "inertia":
        A.add_wrist_inertia(env)
    m = A.SpeedMeter(env).attach()
    shots, state = [], {"close": None, "vmax": 0.0}
    n_sub, dt = env.n_sub, env.dt
    cb0 = env.substep_cb

    def top(k: int) -> float:  # 最近 k 個子步的峰值
        return float(np.degrees(np.abs(np.array(m.qd[-k:])).max()))

    def view(close: bool):
        if close:
            p = env.last["p"]
            return env.pbr.render(target=(p[0], p[1], 0.17), distance=0.55, yaw=35, pitch=-12, size=(W, H), supersample=1)
        return env.pbr.render(target=(0.45, 0.0, 0.25), distance=1.35, yaw=60, pitch=-28, size=(W, H), supersample=1)

    def cb(*a):
        cb0(*a)
        i = len(m.qd)
        state["vmax"] = max(state["vmax"], top(1))
        if env.grip_cmd > 0 and state["close"] is None:
            state["close"] = i - 1
        c = state["close"]
        if c is not None and i - c <= int(0.15 / dt):
            if (i - c) % 2 == 1:
                shots.append((True, i * dt, top(2), state["vmax"], view(True)))
        elif i % n_sub == 0:
            shots.append((False, i * dt, top(n_sub), state["vmax"], view(False)))

    env.substep_cb = cb
    e = run_place_episode(env, pol, seed, record=True)
    s = m.summary(e["t_success"])
    qd = np.degrees(np.array(m.qd))
    m.detach()
    env.close()
    return {"e": e, "s": s, "qd": qd, "shots": shots, "dt": dt}


MODES = {"t207": ("model as is", "原模型"), "slow": ("fingers <= 0.15 m/s", "手指 ≤ 0.15 m/s"),
         "inertia": ("wrist inertia +0.1 kg m2", "腕部慣量 ＋0.1 kg·m²")}


def anim(M: dict) -> dict:
    task, name = ANIM
    src = [M["results"][g][task][name] for g in MODES]
    med = np.median([r["speed"]["peak"] for r in src[0] if r["success"] and r["speed"]["over"]])
    # 選法：三個條件都成功、原模型超限而另兩個不超限的情境中，原模型峰值最接近「成功且超限回合」中位數者
    ok = [(abs(x["speed"]["peak"] - med), x["seed"]) for x, *o in zip(*src, strict=True)
          if x["success"] and x["speed"]["over"] and all(y["success"] and not y["speed"]["over"] for y in o)]
    seed = min(ok)[1]
    E = [replay(task, name, seed, g) for g in MODES]
    for r, rows in zip(E, src, strict=True):
        row = next(x for x in rows if x["seed"] == seed)
        if r["e"]["success"] != row["success"] or r["s"]["peak"] != row["speed"]["peak"]:
            raise RuntimeError("重播與 200 情境評估不同")
    names = [m[0] for m in MODES.values()]
    parts = []  # (閉合前, 慢動作, 之後)
    for r in E:
        close = [s[0] for s in r["shots"]]
        k0, k1 = close.index(True), len(close) - close[::-1].index(True)
        parts.append((r["shots"][:k0], r["shots"][k0:k1], r["shots"][k1:]))
    frames = []
    for j in range(3):
        for i in range(max(len(p[j]) for p in parts)):
            row = []
            for p, nm in zip(parts, names, strict=True):
                s = p[j][min(i, len(p[j]) - 1)]
                row.append(overlay(s[4], nm, s[1], s[2], s[3], s[0]))
            frames.append(np.concatenate(row, axis=1))
    frames += [frames[-1]] * 8
    tag = M["tag"]
    imageio.mimsave(MEDIA / f"{tag}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((780, 195), Image.LANCZOS) for x in frames[::3]]
    pal = [x.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{tag}.gif", save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    # 關鍵畫面：原模型在慢動作段的峰值
    k = len(parts[0][0]) + int(np.argmax([s[2] for s in parts[0][1]]))
    Image.fromarray(frames[k]).save(MEDIA / f"{tag}_key.png", optimize=True)

    fig, ax = plt.subplots(4, 3, figsize=(17, 9.5), sharex=True, sharey="row")
    for j, (r, (_, zh)) in enumerate(zip(E, MODES.values(), strict=True)):
        L = r["e"]["log"]
        ts = np.arange(1, len(r["qd"]) + 1) * r["dt"]
        for i, (t, y) in enumerate(((L["t"], np.degrees(L["q"])), (ts, r["qd"]), (L["t"], L["tau"]), (L["t"], 1e3 * L["e_goal"]))):
            ax[i, j].plot(t, y, lw=1.1, color=INK if i == 3 else None)
            style(ax[i, j])
        ax[1, j].axhspan(-LIM, LIM, color=MUTED, alpha=0.12, lw=0)
        ax[0, j].set_title(f"{zh}（峰值 {r['s']['peak']:.0f} deg/s）", fontsize=11)
        ax[3, j].set_xlabel("時間 [s]")
    for a_, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]\n（2 ms 取樣；灰帶＝上限內）", "關節力矩 [N·m]", "物件–目標距離 [mm]"),
                       strict=True):
        a_.set_ylabel(lab)
    fig.suptitle(f"{name}，情境 {seed}", fontsize=11)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, M, "joint_curves")
    return {"task": task, "name": name, "seed": seed, "frames": len(frames),
            "episodes": [{"mode": g, "success": r["e"]["success"], "peak": r["s"]["peak"], "t_success": r["e"]["t_success"],
                          "e_xy_mm": 1e3 * r["e"]["e_xy_final"], "steps": r["e"]["steps"], "event": (r["s"]["events"] or [None])[0]}
                         for g, r in zip(MODES, E, strict=True)]}


if __name__ == "__main__":
    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    M["figures"] = [peaks(M), success(M), mechanism(M)]
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], indent=1, ensure_ascii=False))
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
