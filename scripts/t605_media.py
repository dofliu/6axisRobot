"""T605 圖與動畫（資料：scripts/t605_report.py 的 JSON 與 data/t605_runs/ 快取）。

圖 1 roc：三類事件的事件層 ROC（誤報率 0–12 %），圓點＝由訓練種子選定的操作點；
圖 2 diff：主要模型對 T208b 門檻法與「同預算重新調整的門檻」的命中率差、誤報率差（種子群集拔靴 95 %）；
圖 3 general：拿掉一種故障、只用一種策略訓練、換到修正後的模型時的命中率；
圖 4 importance：特徵群組打亂後的 pAUC 下降，與訓練種子數的學習曲線；
圖 5 joint_curves：動畫情境的關節角、關節速度、力矩、觀測器殘差、指開口與兩種偵測器的分數。
動畫：兩個測試情境，各自並列環境畫面與兩種偵測器的分數；線上執行（`OnlineDetector`），不是事後重畫。

PYTHONPATH=.:scripts python3 scripts/t605_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import f010_media as M10
import matplotlib
import t605_report as R

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import detect as D  # noqa: E402
from sixaxis import learndetect as L  # noqa: E402

INK, MUTED, BLUE, ORANGE, GREEN, GREY = "#191919", "#777777", "#2a78d6", "#eb6834", "#1c8f6a", "#9aa0a6"
MEDIA, style = M10.MEDIA, M10.style
KN = {"grasp": "抓取失敗", "slip": "滑落", "collision": "碰撞"}
DN = {"t208b": "門檻法（T208b 原值）", "tuned": "門檻法（重新調整）", "phase": "門檻法（分階段）", "drive": "驅動器出力規則",
      "lr_A": "邏輯迴歸", "gbt_A": "梯度提升樹", "cnn_A": "1D-CNN", "lr_B": "邏輯迴歸＋驅動器出力", "gbt_B": "梯度提升樹＋驅動器出力",
      "cnn_B": "1D-CNN＋驅動器出力"}
PN = {"scripted": "腳本", "sac_place_demo_s1": "RL"}
FN = {"none": "標稱", "perception": "感知偏差", "slip": "夾持力下降", "bump": "放置後碰移", "obstacle": "未建模障礙物", "torque": "力矩降額"}


def save(fig, name: str) -> str:
    f = f"{R.TAG}_{name}.png"
    fig.savefig(MEDIA / f, dpi=100)
    plt.close(fig)
    return f


def roc(M: dict) -> str:
    T = M["test"]["test"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, k in zip(ax, L.KINDS, strict=True):
        c = T[k]["roc"]
        lines = [("tuned" if k == "slip" else "t208b", GREY, "-"), ("lr_A", ORANGE, "-"), ("cnn_A", GREEN, "-"), ("gbt_A", BLUE, "-")]
        if k == "slip":
            lines += [("drive", GREY, "--"), ("gbt_B", BLUE, "--")]
        for n, col, ls in lines:
            f, t = np.array(c[n]["fpr"]), np.maximum.accumulate(c[n]["tpr"])
            a.step(100 * f, 100 * t, where="post", color=col, ls=ls, lw=2, label="門檻法（掃描門檻）" if n in ("t208b", "tuned") else DN[n])
        for n, col, mk in (("t208b", INK, "s"), ("lr_A", ORANGE, "o"), ("cnn_A", GREEN, "o"), ("gbt_A", BLUE, "o")):
            r = T[k][n]
            a.plot(100 * r["fpr"], 100 * r["tpr"], mk, color=col, ms=8, mec="white", mew=1, zorder=5, label="T208b 的操作點" if n == "t208b" else None)
        a.axvline(100 * M["cv"]["alpha"][k], color=MUTED, lw=1, ls=":")
        a.set_xlim(-0.3, 12)
        a.set_ylim((0, 101) if k == "slip" else (60, 101))
        a.set_title(f"{KN[k]}（{T[k]['t208b']['n_event']} 個事件／{T['n_ep']:,} 回合）", fontsize=11)
        a.set_xlabel("誤報率 [%]（含過早報警）")
        a.set_ylabel("命中率 [%]")
        a.legend(frameon=False, fontsize=9, loc="lower right")
        style(a, "both")
    fig.suptitle("測試種子的事件層 ROC（曲線為可選門檻的上包絡）；圓點＝由訓練種子選定的門檻，點線＝誤報預算", fontsize=11)
    fig.tight_layout()
    return save(fig, "roc")


def diff(M: dict) -> str:
    T, p = M["test"]["test"], M["test"]["primary"] + "_A"
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    for a, key, t in zip(ax, ("tpr", "fpr"), ("命中率差（正值＝學習式較高）", "誤報率差（負值＝學習式較少）"), strict=True):
        y = 0
        ticks = []
        for k in L.KINDS:
            for base, col, mk in (("t208b", INK, "s"), ("tuned", BLUE, "o")):
                r = T[k][p]["vs"][base][key]
                a.errorbar(100 * r["diff"], -y, xerr=[[100 * (r["diff"] - r["lo"])], [100 * (r["hi"] - r["diff"])]], color=col, marker=mk, ms=7,
                           capsize=3, lw=1.8, label=None if y > 1 else {"t208b": "對 T208b 原值", "tuned": "對重新調整的門檻"}[base])
                a.annotate(f"{100 * r['diff']:+.1f}", (100 * r["diff"], -y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color=col)
                ticks.append((-y, KN[k] if base == "t208b" else ""))
                y += 1
            y += 0.6
        a.axvline(0, color=MUTED, lw=1)
        a.set_yticks([q[0] - 0.5 for q in ticks[::2]], [q[1] for q in ticks[::2]])
        a.tick_params(axis="y", length=0)
        a.set_xlabel(f"{t} [百分點]")
        style(a, "x")
    ax[0].legend(frameon=False, fontsize=9.5, loc="best")
    fig.suptitle(f"{DN[p]}（與 T208b 相同的感測器）；95 % 區間以情境種子為群集", fontsize=11)
    fig.tight_layout()
    return save(fig, "diff")


def general(M: dict) -> str:
    G, S, p = M["test"]["general"], M["test"]["shift"], M["test"]["primary"] + "_A"
    rows = [(f"沒看過「{FN[t.split('|')[1]]}」", G[t]) for t in G if t.startswith("lofo")]
    rows += [(f"只用{PN[t.split('|')[1]]}訓練，測{'RL' if 'scripted' in t else '腳本'}", G[t]) for t in G if t.startswith("only")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for a, k in zip(ax, L.KINDS, strict=True):
        lab = []
        for i, (n, g) in enumerate([*rows, ("修正後的模型（腳本）", {k: {"t208b": S[k]["t208b"], "full": S[k][p], "reduced": None}})]):
            q = g[k]
            if q["t208b"]["n_event"] < 20:
                a.text(50, -i, f"事件只有 {q['t208b']['n_event']} 個", ha="center", va="center", fontsize=9, color=MUTED)
            else:
                for nm, col, mk, dy in (("t208b", INK, "s", 0.0), ("full", "#7db0ea", "o", 0.17), ("reduced", BLUE, "D", -0.17)):
                    if q[nm] is not None:
                        x = 100 * q[nm]["tpr"]
                        a.plot(x, -i + dy, mk, color=col, ms=7)
                        if q[nm]["fpr"] > 0.1:  # 誤報率過高時，命中率沒有意義，直接標出
                            a.annotate(f"誤報 {100 * q[nm]['fpr']:.0f} %", (x, -i + dy), textcoords="offset points", xytext=(-8 if x > 40 else 8, 0),
                                       ha="right" if x > 40 else "left", va="center", fontsize=9, color=ORANGE)
            lab.append(n)
        for nm, col, mk, t in (("t208b", INK, "s", "T208b 門檻法"), ("full", "#7db0ea", "o", "學習式，完整訓練集"), ("reduced", BLUE, "D", "學習式，縮減訓練集")):
            a.plot([], [], mk, color=col, ms=7, label=t)
        a.set_yticks([-i for i in range(len(lab))], lab)
        a.set_xlim(0, 103)
        a.set_title(KN[k], fontsize=11)
        a.set_xlabel("命中率 [%]")
        style(a, "x")
    ax[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("誤報率超過 10 % 者以橘字標出", fontsize=11)
    fig.tight_layout()
    return save(fig, "general")


def importance(M: dict) -> str:
    im, lc = M["test"]["importance"], M["test"]["learning_curve"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for a, f, t in zip(ax[:2], "AB", ("特徵集 A（與 T208b 相同的感測器）", "特徵集 B（加上夾爪驅動器出力）"), strict=True):
        dr = im[f]["drop"]
        g = list(dr)
        for j, (k, col) in enumerate(zip(L.KINDS, (GREY, BLUE, ORANGE), strict=True)):
            m = [np.mean(dr[x][k]) for x in g]
            a.barh([-i - 0.26 * (j - 1) for i in range(len(g))], m, height=0.24, color=col, label=KN[k])
        a.set_yticks([-i for i in range(len(g))], g)
        a.set_title(t, fontsize=11)
        a.set_xlabel("打亂該組特徵後的 pAUC 下降")
        a.axvline(0, color=MUTED, lw=1)
        style(a, "x")
    ax[0].legend(frameon=False, fontsize=9.5, loc="lower right")
    for k, col in zip(L.KINDS, (GREY, BLUE, ORANGE), strict=True):
        n = sorted(int(x) for x in lc[k])
        v = [lc[k][str(x)] for x in n]
        ax[2].plot(n, [np.mean(x) for x in v], "-o", color=col, lw=2, label=KN[k])
        for x, y in zip(n, v, strict=True):
            ax[2].plot([x] * len(y), y, ".", color=col, alpha=0.5)
    ax[2].set_xlabel("訓練種子數（每個種子 12 回合）")
    ax[2].set_ylabel("測試 pAUC（誤報率 0–10 %）")
    ax[2].set_ylim(0, 1.02)
    ax[2].legend(frameon=False, fontsize=9.5, loc="lower right")
    style(ax[2], "both")
    fig.tight_layout()
    return save(fig, "importance")


# ---------------------------------------------------------------------- 動畫
def pick(M: dict) -> list:
    """情境的挑選規則：(1) 兩者都標為事件、T208b 漏報而學習式命中的滑落（腳本優先，種子最小）；
    (2) 沒有滑落事件、T208b 誤報滑落而學習式沒有報警的障礙物回合（腳本，種子最小）。"""
    ep = R.load("test", sig=False)
    p = M["test"]["primary"] + "_A"
    s = np.load(R.CACHE / "test_scores.npz")[f"test|{p}|slip"]
    a = L.outcomes(ep.scores("slip", s), M["cv"]["models"][p]["slip"]["thr"])
    b = L.outcomes(ep.scores("slip", L.threshold_scores(ep, "slip")), 1.0)
    pol, fl, sd, ok = ep.col("policy"), ep.col("fault"), ep.col("seed"), ep.col("success").astype(bool)
    q1 = np.flatnonzero(a["event"] & a["hit"] & ~b["hit"] & ~b["false"] & ~ok)
    q2 = np.flatnonzero(~a["event"] & b["false"] & ~a["false"] & (fl == "obstacle") & (pol == "scripted"))
    i1 = min(q1, key=lambda i: (pol[i] != "scripted", sd[i]))
    i2 = min(q2, key=lambda i: sd[i])
    return [{"policy": str(pol[i]), "fault": str(fl[i]), "seed": int(sd[i]), "why": w, "t_a": float(a["t_a"][i]), "t_thr": float(b["t_a"][i])}
            for i, w in ((i1, "門檻法漏報"), (i2, "門檻法誤報"))]


def replay(ev: dict, models: list, M: dict) -> dict:
    env, pol = C.make("place", ev["policy"], render_mode="rgb_array", render_size=(480, 360))
    cal = R.t208b()["calib"]
    cfg = D.DetectorConfig(th=np.asarray(cal["th"]))
    mon = D.FailureMonitor(env, cfg)
    tap = L.SignalTap(mon)
    gt = D.GroundTruth(env, cfg, e_sat=cal["e_sat"])
    f = D.Fault(env, ev["fault"])
    p = M["test"]["primary"] + "_A"
    det = L.OnlineDetector(tap, models, {k: M["cv"]["models"][p][k]["thr"] for k in L.KINDS})
    tap.reset(ev["seed"])
    shots, rec = [], []

    def on_step(e, m, g):
        det.step()
        q, qd = e.pbr.get_state()
        rec.append((*np.degrees(q), *np.degrees(qd), *np.asarray(e.robot.tau_max) * 0 + mon_tau[-1]))
        shots.append((e.render(), g.events.get("slip", {}).get("t")))

    mon_tau = [np.zeros(6)]
    orig = tap.substep

    def sub(m, js, qd8, tau_m, tau, *a):
        mon_tau[-1] = np.asarray(tau, float)
        return orig(m, js, qd8, tau_m, tau, *a)

    tap.substep = sub
    r = D.run_detect_episode(env, pol, ev["seed"], f, mon, gt, on_step=on_step)
    a = tap.arrays()
    n = len(a["frames"])
    ep = L.Episodes([{**r, "t_gt": r["t_gt"]}], a["frames"], a["thr"], np.array([0, n]), a["sig"])
    f.close()
    env.close()
    return {"shots": shots, "rec": np.array(rec), "frames": a["frames"], "score": np.array([x["slip"] for x in det.trace]),
            "thr_score": L.threshold_scores(ep, "slip"), "t_gt": r["t_gt"]["slip"], "t_a": det.t_alarm.get("slip"), "success": r["success"]}


def font(n):
    return ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", n)


def panel(ev: dict, e: dict, i: int, thr: float) -> np.ndarray:
    """上：環境畫面；下：兩種偵測器的滑落分數（各自除以門檻換成「距門檻」的刻度）與事件時刻。"""
    W, H, B = 480, 360, 150
    im = Image.new("RGB", (W, H + B), "white")
    im.paste(Image.fromarray(e["shots"][i][0]).resize((W, H)), (0, 0))
    d = ImageDraw.Draw(im)
    t = (i + 1) * L.DT_C
    d.text((8, 6), f"{PN[ev['policy']]}｜{FN[ev['fault']]}（種子 {ev['seed']}）  t = {t:.2f} s", font=font(15), fill=INK, stroke_width=2, stroke_fill="white")
    y = 28
    if e["t_gt"] is not None and t >= e["t_gt"]:
        d.text((8, y), f"真值：滑落 {e['t_gt']:.2f} s", font=font(15), fill=GREEN, stroke_width=2, stroke_fill="white")
        y += 20
    if t >= ev["t_thr"]:
        d.text((8, y), f"門檻法報警 {ev['t_thr']:.2f} s", font=font(15), fill=ORANGE, stroke_width=2, stroke_fill="white")
        y += 20
    if e["t_a"] is not None and t >= e["t_a"]:
        d.text((8, y), f"學習式報警 {e['t_a']:.2f} s", font=font(15), fill=BLUE, stroke_width=2, stroke_fill="white")
    n = len(e["score"])
    x = lambda k: 40 + (W - 55) * k / (n - 1)  # noqa: E731
    lo, hi = H + 12, H + B - 26
    mid = lo + 0.4 * (hi - lo)

    def ys(s, c, k):  # 門檻固定畫在同一條線上
        return float(np.clip(mid - (s - c) / k * (hi - lo) * 0.4, lo, hi))

    d.line([(40, mid), (W - 15, mid)], fill=MUTED, width=1)
    d.text((4, mid - 8), "門檻", font=font(12), fill=MUTED)
    if e["t_gt"] is not None:
        xx = x(e["t_gt"] / L.DT_C - 1)
        d.line([(xx, lo), (xx, hi)], fill=GREEN, width=2)
    for s, c, k, col in ((np.maximum(e["thr_score"], 0), 1.0, 2.0, ORANGE), (e["score"], thr, 8.0, BLUE)):
        pts = [(x(j), ys(s[j], c, k)) for j in range(i + 1)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
    d.text((40, H + B - 20), "滑落分數：", font=font(13), fill=INK)
    d.text((112, H + B - 20), "門檻法", font=font(13), fill=ORANGE)
    d.text((164, H + B - 20), "學習式", font=font(13), fill=BLUE)
    if e["t_gt"] is not None:
        d.text((216, H + B - 20), "｜真值滑落時刻", font=font(13), fill=GREEN)
    return np.asarray(im)


def anim(M: dict) -> dict:
    p = M["test"]["primary"]
    tr = R.load("train")
    models = [L.MODELS[p](feats="A", seed=s).fit(tr) for s in R.SEEDS]
    thr = M["cv"]["models"][p + "_A"]["slip"]["thr"]
    evs = pick(M)
    E = [replay(ev, models, M) for ev in evs]
    for ev, e in zip(evs, E, strict=True):  # 線上結果必須等於離線評估
        got = np.inf if e["t_a"] is None else e["t_a"]
        if not (np.isinf(got) and np.isinf(ev["t_a"])) and abs(got - ev["t_a"]) > 1e-6:
            raise RuntimeError(f"online {got} != offline {ev['t_a']}")
    n = max(len(e["shots"]) for e in E)
    fr = [np.concatenate([panel(ev, e, min(i, len(e["shots"]) - 1), thr) for ev, e in zip(evs, E, strict=True)], 1) for i in range(n)]
    fr += [fr[-1]] * 20
    imageio.mimsave(MEDIA / f"{R.TAG}.mp4", fr, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((720, 383), Image.LANCZOS) for x in fr[::4]]
    pal = [x.quantize(colors=80, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{R.TAG}.gif", save_all=True, append_images=pal[1:], duration=200, loop=0, optimize=True)
    k = int(round((E[0]["t_a"] or 4.0) / L.DT_C)) + 2
    Image.fromarray(fr[min(k, n - 1)]).save(MEDIA / f"{R.TAG}_key.png", optimize=True)
    fig, ax = plt.subplots(6, 2, figsize=(14, 13), sharex="col", sharey="row")
    for j, (ev, e) in enumerate(zip(evs, E, strict=True)):
        t = (np.arange(len(e["rec"])) + 1) * L.DT_C
        F = e["frames"]
        pk = F[:, :6].max(1)
        for i, y in enumerate((e["rec"][:, :6], e["rec"][:, 6:12], e["rec"][:, 12:], pk, F[:, L._I["w"]])):
            ax[i, j].plot(t, y, lw=1.3, color=INK if i > 2 else None)
        ax[3, j].axhline(1, color=MUTED, lw=1, ls="--")
        ax[3, j].set_yscale("symlog", linthresh=1)
        ax[5, j].plot(t, np.maximum(e["thr_score"], 0) - 1, color=ORANGE, lw=1.6, label="門檻法：統計量 − 1")
        ax[5, j].plot(t, (e["score"] - thr) / 4, color=BLUE, lw=1.6, label="學習式：（logit − 門檻）/4")
        ax[5, j].axhline(0, color=MUTED, lw=1, ls="--")
        ax[5, j].set_ylim(-3, 3)
        for a in ax[:, j]:
            if e["t_gt"] is not None:
                a.axvline(e["t_gt"], color=GREEN, lw=1.2, ls=":")
            style(a)
        ax[0, j].set_title(f"{ev['why']}：{PN[ev['policy']]}，{FN[ev['fault']]}，種子 {ev['seed']}（{'成功' if e['success'] else '任務失敗'}）", fontsize=11)
        ax[5, j].set_xlabel("時間 [s]")
    for a, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "力矩 [N·m]", "殘差／門檻（最大軸）", "指開口 [mm]", "滑落分數（0＝門檻）"), strict=True):
        a.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=8, frameon=False)
    ax[5, 1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, "joint_curves")
    evs = [{**ev, **{q: None if np.isinf(ev[q]) else ev[q] for q in ("t_a", "t_thr")}} for ev in evs]  # JSON 沒有 Infinity
    return {"episodes": [{**ev, "t_gt": e["t_gt"], "t_online": e["t_a"], "success": e["success"]} for ev, e in zip(evs, E, strict=True)], "frames": len(fr)}


if __name__ == "__main__":
    M = json.loads((R.DATA / f"{R.TAG}.json").read_text())
    figs = [roc(M), diff(M), general(M), importance(M)]
    kw = {"figures": figs}
    if "--plots" not in sys.argv:
        kw["anim"] = anim(M)
        print(json.dumps(kw["anim"], indent=1, ensure_ascii=False))
    R.save(**kw)
