"""F012 圖與動畫（資料：scripts/f012_report.py --analyse 的 JSON）。

圖 1 release：每次鬆爪的持物淨轉角 |Δψ| 對物件位移（關閉／開啟修正），與各組被帶走的比例；
圖 2 stop：搬運中急停（關節 1，90 deg/s）的行程與力矩需求（模擬 vs 單軸模型），以及停止行程對夾限水準；
圖 3 cells：班次與滑脫回合中實際發生的停止（TCP 速度對停止行程、對偏離原路徑的距離）；
圖 4 joint_curves：動畫情境鬆爪前後的關節角、關節速度、馬達力矩、指開口與物件高度。
動畫：T111 分類揀選的同一場景，左＝沒有鬆爪修正、右＝有；鬆爪前後慢動作。

PYTHONPATH=.:scripts python3 scripts/f012_media.py [--plots]
"""

from __future__ import annotations

import json
import sys

import f010_media as M10
import f012_report as F
import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

INK, MUTED, BLUE, ORANGE, LIGHT = M10.INK, M10.MUTED, "#2a78d6", "#eb6834", "#7db0ea"
MEDIA, style = M10.MEDIA, M10.style
W, H = 480, 360
GN = {"t111": "T111 場景\n原模型", "new_base": "新場景\n原模型", "new_rotor": "新場景\n轉子慣量", "new_full": "新場景\n轉子＋手指限速"}
MN = {"down": "下降 0.5 m/s", "up": "上升 0.5 m/s", "swing": "搬運 90 deg/s"}


def save(fig, name: str) -> str:
    f = f"{F.TAG}_{name}.png"
    fig.savefig(MEDIA / f, dpi=100)
    plt.close(fig)
    return f


def release(M: dict) -> str:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    off = [x for r in M["sort"]["rows"] for x in r["off"]["releases"]]
    on = [x for r in M["sort"]["rows"] if r["on"] for x in r["on"]["releases"] if x["n_stale"]]
    a = ax[0]
    for xs, c, mk, lab in (([x for x in off if not x["n_stale"]], "#b9bec5", "o", "沒有反向舊點"),
                           ([x for x in off if x["n_stale"]], ORANGE, "o", "有反向舊點，沒有修正"), (on, BLUE, "D", "有反向舊點，修正後")):
        a.scatter([abs(x["dpsi"]) for x in xs], [max(x["moved_mm"], 0.005) for x in xs], s=22, color=c, marker=mk, lw=0.4, edgecolor="white",
                  label=f"{lab}（{len(xs)}）")
    a.axhline(F.MOVED_MM, color=MUTED, lw=1.2, ls="--")
    a.text(2, F.MOVED_MM * 1.2, "被帶走的門檻 5 mm", fontsize=9.5, color=MUTED)
    a.axvline(90, color=MUTED, lw=1, ls=":")
    a.set_yscale("log")
    a.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    a.set_xticks(range(0, 181, 30))
    a.set_xlabel("持物期間夾爪的淨轉角 |Δψ| [deg]")
    a.set_ylabel("鬆爪到退離後物件的位移 [mm]")
    a.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    style(a, "both")
    a = ax[1]
    for i, k in enumerate(GN):
        for j, (kk, c, lab) in enumerate((("moved_off", ORANGE, "沒有修正"), ("moved_on", BLUE, "有修正"))):
            r = M["sort"]["summary"][k][kk]
            x, y = i + 0.3 * (j - 0.5), 100 * r["rate"]
            a.errorbar(x, y, yerr=[[y - 100 * r["lo"]], [100 * r["hi"] - y]], color=c, marker="o" if j == 0 else "D", ms=7, capsize=3, lw=1.8,
                       ls="", label=lab if i == 0 else None)
            a.text(x, 100 * r["hi"] + 0.25, f"{r['k']}/{r['n']}", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks(range(len(GN)), list(GN.values()))
    a.set_ylabel("被帶走（> 5 mm）的鬆爪 [%]（Wilson 95 %）")
    a.set_ylim(-0.3, 11.8)
    a.set_xlim(-0.5, len(GN) - 0.5)
    a.legend(frameon=False, fontsize=9.5, loc="upper right")
    style(a)
    fig.tight_layout()
    return save(fig, "release")


def stop(M: dict) -> str:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    S = {(r["motion"], round(r["v"], 3), r["stop"], r["rotor"], r["clip"]): r for r in M["stop"]}
    v = round(float(np.radians(90)), 3)
    for st, c, lab in (("ahead", BLUE, "預觸停止（設定點在前方）"), ("here", ORANGE, "失手急停（設定點＝目前姿態）")):
        for clip, ls, nm in ((None, "-", "不夾限"), (1.0, "--", "夾限在額定")):
            r = S["swing", v, st, 1.0, clip]
            t = np.arange(1, len(r["trace"]["along"]) + 1)
            ax[0].plot(t, np.degrees(r["trace"]["along"]), color=c, ls=ls, lw=2, label=f"{lab}，{nm}")
            ax[0].plot(t[::10], np.degrees(r["model"]["trace"])[::10], color=c, ls="", marker="." if clip is None else "x", ms=6)
            ax[1].plot(t, r["trace"]["need"], color=c, ls=ls, lw=2)
    ax[0].plot([], [], color=INK, ls="", marker="x", ms=6, label="單軸模型")
    ax[0].set_ylabel("關節 1 越過停止點的角度 [deg]")
    ax[1].axhline(1.0, color=MUTED, lw=1.2, ls="--")
    ax[1].text(118, 1.04, "額定力矩", ha="right", fontsize=9.5, color=MUTED)
    ax[1].set_ylabel("力矩需求／額定")
    for a in ax[:2]:
        a.set_xlim(0, 120)
        a.set_xlabel("下達停止後的時間 [ms]")
        style(a, "both")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    ax[0].set_ylim(-0.95, None)
    a = ax[2]
    lv = [None, 1.0, 0.75, 0.5]
    for (m, vv), mk in zip((("down", 0.5), ("up", 0.5), ("swing", v)), "osD", strict=True):
        for st, c in (("ahead", BLUE), ("here", ORANGE)):
            rs = [S[m, vv, st, 1.0, k] for k in lv]
            y = [1e3 * r["travel"] * (r["R0"] if m == "swing" else 1.0) for r in rs]
            a.plot(range(4), y, color=c, marker=mk, ms=6, lw=1.6, label=f"{MN[m]}，{'預觸' if st == 'ahead' else '失手'}")
    a.set_xticks(range(4), ["不夾限", "額定", "75 %", "50 %"])
    a.set_xlabel("力矩上限")
    a.set_ylabel("TCP 停止行程 [mm]")
    a.legend(frameon=False, fontsize=8.5)
    style(a)
    fig.suptitle("有轉子慣量（× 1）的受控停止", fontsize=11)
    fig.tight_layout()
    return save(fig, "stop")


def cells(M: dict) -> str:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for ah, c, nm in ((True, BLUE, "預觸停止"), (False, ORANGE, "失手急停等")):
        for clip, mk, cn in ((None, "o", "不夾限"), (1.0, "x", "夾限在額定")):
            xs = [x for x in M["cells"]["stops"] if x["ahead"] == ah and x["clip"] == clip and x["n"] >= 100]
            for a, k in ((ax[0], "travel_mm"), (ax[1], "dev_mm")):
                a.scatter([x["v"] for x in xs], [x[k] for x in xs], s=34, color=c, marker=mk, alpha=0.75, label=f"{nm}，{cn}（{len(xs)}）")
    vv = np.linspace(0, max(x["v"] for x in M["cells"]["stops"]) * 1.05, 50)
    ax[0].plot(vv, 1e3 * vv / 60, color=BLUE, lw=1, ls=":")
    ax[0].plot(vv, 1e3 * vv / 60 / np.e, color=ORANGE, lw=1, ls=":")
    ax[0].plot([], [], color=INK, lw=1, ls=":", label="不夾限的理論 v/ω_n、v/(e ω_n)")
    ax[0].set_ylabel("停止行程 [mm]")
    ax[1].axhline(5.0, color=MUTED, lw=1.2, ls="--")
    ax[1].text(0.98, 4.9, "規劃器的最小餘裕 5 mm", ha="right", va="top", fontsize=9.5, color=MUTED, transform=ax[1].get_yaxis_transform())
    ax[1].set_ylabel("偏離原運動方向 [mm]")
    for a in ax:
        a.set_xlabel("下達停止時的 TCP 速度 [m/s]")
        a.set_ylim(0, None)
        a.legend(frameon=False, fontsize=9)
        style(a, "both")
    fig.suptitle("工作站回合中實際發生的停止（T305b 6 種子、T208d drop 11 種子；轉子慣量＋手指限速）", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "cells")


# ---------------------------------------------------------------- 動畫與關節曲線
def pick_scene(M: dict) -> dict:
    """關閉修正時掉件的場景（場景失敗），優先原模型；同模型取組別、種子最小者。沒有掉件時取位移最大的鬆爪。"""
    rs = M["sort"]["moved"]
    bad = [r for r in rs if not r["success"]]
    order = {m: i for i, m in enumerate(F.MODEL)}
    return min(bad, key=lambda r: (order[r["model"]], r["group"], r["seed"])) if bad else max(rs, key=lambda r: r["moved_mm"])


def replay(ev: dict, fix: bool) -> dict:
    from sixaxis import sorting as SO
    from sixaxis.contactfix import pad_contacts

    c, _ = F.make_sort(ev["group"], ev["seed"], ev["model"], fix)
    s, t0 = c.s, ev["t"]
    cx, cy = SO.BIN_C["binA" if ev["cls"] == "blue" else "binB"] if ev["cls"] != "red" else (0.42, -0.2)
    win, slow = (t0 - 1.6, t0 + 3.2), (t0 - 0.05, t0 + 0.60)
    rec, shots, st = {k: [] for k in ("t", "q", "qd", "tau", "stroke", "z", "ang")}, [], {"k": 0, "last": -9.0, "body": None}
    ap = s.sim.apply_torques

    def apply(tau):
        ap(tau)
        if not win[0] <= s.t <= win[1]:
            return
        if st["body"] is None:
            st["body"] = s.g.obj
        st["k"] += 1
        body = st["body"]
        p = _pos(s.cid, body)
        in_slow = slow[0] <= s.t <= slow[1]
        if st["k"] % 4 == 0:
            q, qd = s.sim.get_state()
            pc = pad_contacts(s.cid, s.g.id, body)
            for k, v in (("t", s.t), ("q", q), ("qd", qd), ("tau", np.asarray(tau, float)), ("stroke", 1e3 * float(np.mean(s.g.finger_pos()))),
                         ("z", 1e3 * p[2]), ("ang", max((x["angle_deg"] for x in pc), default=0.0))):
                rec[k].append(v)
        if s.t - st["last"] >= (0.0125 if in_slow else 0.1) - 1e-9:
            st["last"] = s.t
            img = s.sim.render(target=(cx, cy, 0.17), eye=(cx - 0.35, cy - 0.40, 0.46), size=(W, H), fov=45, supersample=1)
            shots.append((s.t - t0, in_slow, rec["stroke"][-1] if rec["stroke"] else 0.0, rec["ang"][-1] if rec["ang"] else 0.0, 1e3 * p[2], img))

    s.sim.apply_torques = apply
    r = c.run()
    out = {"rec": rec, "shots": shots, "success": r["success"], "n_correct": r["n_correct"], "purges": len(r["release_purges"]),
           "where": [(f["cls"], f["where"]) for f in r["final"]]}
    c.close()
    return out


def _pos(cid: int, body: int):
    import pybullet as pb

    return pb.getBasePositionAndOrientation(body, physicsClientId=cid)[0]


def overlay(sh, fix: bool, z0: float):
    t, slow, stroke, ang, z, img = sh
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 18], fill=(20, 24, 30))
    d.text((6, 3), ("with release fix" if fix else "without release fix") + f" | t = release {t:+5.2f} s" + (" | SLOW x4" if slow else ""), fill=(240, 240, 240))
    d.rectangle([0, H - 20, W, H], fill=(20, 24, 30))
    lift = z - z0
    d.text((6, H - 16), f"finger stroke {stroke:4.1f} mm | max contact-normal angle {ang:5.1f} deg | object height {lift:+6.1f} mm",
           fill=(255, 150, 110) if lift > F.MOVED_MM or ang > 91 else (240, 240, 240))
    return np.asarray(im)


def anim(M: dict) -> dict:
    ev = pick_scene(M)
    E = {fix: replay(ev, fix) for fix in (False, True)}
    if E[False]["success"] != ev["success"] or E[True]["success"] != ev["success_on"]:
        raise RuntimeError("重播與評估不同")
    n = max(len(e["shots"]) for e in E.values())
    z0 = {f: next(s[4] for s in e["shots"] if s[0] >= -0.05) for f, e in E.items()}
    frames = [np.concatenate([overlay(e["shots"][min(i, len(e["shots"]) - 1)], f, z0[f]) for f, e in E.items()], axis=1) for i in range(n)]
    frames += [frames[-1]] * 10
    imageio.mimsave(MEDIA / f"{F.TAG}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((720, 270), Image.LANCZOS) for x in frames[::2]]
    pal = [x.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for x in gif]
    pal[0].save(MEDIA / f"{F.TAG}.gif", save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    ts = np.array([s[0] for s in E[False]["shots"]])
    k = int(np.argmin(np.abs(ts - 1.2)))
    Image.fromarray(np.concatenate([frames[int(np.argmin(np.abs(ts + 0.02)))], frames[k]], axis=0)).save(MEDIA / f"{F.TAG}_key.png", optimize=True)

    fig, ax = plt.subplots(5, 2, figsize=(14, 11), sharex=True, sharey="row")
    for j, (f, e) in enumerate(E.items()):
        L = {a: np.array(b) for a, b in e["rec"].items()}
        t = L["t"] - ev["t"]
        for i, y in enumerate((np.degrees(np.unwrap(L["q"], axis=0)), np.degrees(L["qd"]), L["tau"], L["stroke"], L["z"] - z0[f])):
            ax[i, j].plot(t, y, lw=1.2, color=INK if i > 2 else None)
            ax[i, j].axvline(0, color=MUTED, lw=1, ls=":")
            style(ax[i, j])
        ax[0, j].set_title(f"{'有' if f else '沒有'}鬆爪修正（{e['n_correct']}/{len(e['where'])} 件正確）", fontsize=11)
        ax[4, j].set_xlabel("相對於鬆爪指令的時間 [s]")
    for a_, lab in zip(ax[:, 0], ("關節角 [deg]", "關節速度 [deg/s]", "馬達力矩 [N·m]", "單指行程 [mm]\n（0＝全開）", "物件高度變化 [mm]"), strict=True):
        a_.set_ylabel(lab)
    ax[0, 0].legend([f"q{i + 1}" for i in range(6)], ncol=6, fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "joint_curves")
    return {"event": ev, "frames": len(frames), "episodes": [{"fix": f, "success": e["success"], "n_correct": e["n_correct"], "purges": e["purges"],
                                                              "where": e["where"]} for f, e in E.items()]}


if __name__ == "__main__":
    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    M["figures"] = [release(M), stop(M), cells(M)]
    if "--plots" not in sys.argv:
        M["anim"] = anim(M)
        print(json.dumps(M["anim"], indent=1, ensure_ascii=False))
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
