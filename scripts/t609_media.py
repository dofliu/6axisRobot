"""T609 圖表與動畫（讀 docs/test-reports/data/<TAG>.json；所有資料都是合成的，圖上註明）。

圖 1 `_verdicts.png`：物理演練 A（無偏差）與 B（注入偏差）的 95 % 區間相對容許帶的位置。
圖 2 `_power.png`：蒙地卡羅——真值在預期值、容許帶邊緣、注入偏差時，三種判定的比例。
圖 3 `_design.png`：樣本數與「判定正確」的機率。
圖 4 `_fits.png`：演練資料的擬合（伺服頻率響應、三種轉折、移動時間）。
圖 5 `_joint_curves.png`：演練 E4 一次取放的關節角、速度、力矩、TCP 誤差。
動畫：E1 位姿循環 → E3F 夾持力 0.9 倍與 1.6 倍 → E6Y 偏移 14 mm 與 17 mm。

PYTHONPATH=.:scripts python3 scripts/t609_media.py [--plots|--anim]
"""

from __future__ import annotations

import json
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import t609_report as P  # noqa: E402

from sixaxis import realrobot as R  # noqa: E402
from sixaxis import realtwin as T  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
MEDIA = P.ROOT / "docs" / "media"
BLUE, ORANGE, GREEN, INK, SUB, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#22262b", "#5b636d", "#c9ced6"
VCOL = {"agree": BLUE, "inconclusive": GRAY, "differ": ORANGE}
NAME = {
    "rp_mm": "重複精度 RP",
    "abs_rms_mm": "絕對精度",
    "td_ms": "伺服延遲",
    "wn": "伺服頻寬",
    "force_gain": "夾持力增益",
    "kappa": "夾持轉折 κ",
    "place_success": "取放成功率",
    "place_err_mm": "放置誤差",
    "time_beta": "時間尺度 β",
    "cycle_err_pct": "週期預測誤差",
    "jaw_half_mm": "偏移邊界",
    "delay50_ms": "延遲邊界",
}


def style(a, axis="both"):
    a.grid(alpha=0.25, axis=axis)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(MEDIA / f"{P.TAG}_{name}.png", dpi=110)
    plt.close(fig)


def verdicts(M):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, constrained_layout=True)
    ks = list(NAME)[::-1]
    for a, s, ttl in zip(ax, "AB", ("演練 A：沒有偏差", "演練 B：注入 9 個已知偏差"), strict=True):
        a.axvspan(0, 1, color=BLUE, alpha=0.08, lw=0)
        for y, k in enumerate(ks):
            e, (lo, hi) = M["rehearsal"][s]["metrics"][k], M["bands"][k]["band"]
            if e["value"] is None:
                a.text(0.5, y, "E2 未過關卡，不執行", ha="center", va="center", fontsize=9, color=SUB)
                continue
            f = (
                (lambda v, lo=lo, hi=hi: (v - lo) / (hi - lo))
                if hi is not None
                else (lambda v, lo=lo: 1 - lo / v)
            )
            raw = [f(e[q]) for q in ("lo", "value", "hi")]
            x = np.clip(raw, -0.75, 1.75)
            c = VCOL[e["verdict"]]
            a.plot(x[[0, 2]], [y, y], color=c, lw=4, solid_capstyle="round")
            a.plot(x[1], y, "o", color=c, ms=9, mec="white", mew=1.5)
            a.text(
                1.82,
                y,
                f"{e['value']:.3g}　{R.VERDICT_ZH[e['verdict']]}",
                va="center",
                fontsize=9.5,
                color=INK,
            )
            if x[1] != raw[1]:
                a.text(x[1], y + 0.22, "超出圖框", ha="center", fontsize=7.5, color=SUB)
        a.set_title(ttl, fontsize=11.5, color=INK, loc="left")
        a.set_xticks([0, 1], ["容許帶下限", "容許帶上限"])
        a.set_xlim(-0.85, 2.6)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
    ax[0].set_yticks(range(len(ks)), [NAME[k] for k in ks], fontsize=10)
    fig.suptitle("合成資料（PyBullet 虛擬實機），不是實機結果；右側為估計值與判定", fontsize=10, color=SUB)
    save(fig, "verdicts")


def power(M):
    at = (("center", "真值＝模擬預期"), ("edge", "真值在容許帶邊緣"), ("deviation", "真值為注入的偏差"))
    ks = list(NAME)[::-1]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 5), sharey=True, constrained_layout=True)
    for a, (w, ttl) in zip(ax, at, strict=True):
        for y, k in enumerate(ks):
            r = [x for x in M["mc"] if x["metric"] == k and x["at"].startswith(w)]
            for i, x in enumerate(r):
                h, y0, left = 0.72 / len(r), y - 0.36 + (i + 0.5) * 0.72 / len(r), 0.0
                for v in VCOL:
                    a.barh(y0, x[v], h * 0.92, left=left, color=VCOL[v], lw=0)
                    left += x[v]
        a.set_title(ttl, fontsize=11, color=INK, loc="left")
        a.set_xlim(0, 1)
        a.set_xlabel("蒙地卡羅比例")
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
    ax[0].set_yticks(range(len(ks)), [NAME[k] for k in ks], fontsize=10)
    h = [plt.Rectangle((0, 0), 1, 1, color=VCOL[v]) for v in VCOL]
    fig.legend(
        h, [f"判「{R.VERDICT_ZH[v]}」" for v in VCOL], loc="outside lower center", ncols=3, frameon=False
    )
    save(fig, "power")


def design(M):
    show = (("abs_rms_mm", "E1A 位姿數"), ("kappa", "E3F 每個比例的次數"), ("place_success", "E4 取放次數"),
            ("jaw_half_mm", "E6Y 每個偏移的次數"), ("delay50_ms", "E6D 每個延遲的次數"))  # fmt: skip
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.3), sharey=True, constrained_layout=True)
    for a, (k, xl) in zip(ax, show, strict=True):
        d = [x for x in M["design"] if x["metric"] == k]
        for w, v, c, lb in (("center", "agree", BLUE, "真值＝預期，判「一致」"), ("deviation", "differ", ORANGE, "真值有偏差，判「不同」")):  # fmt: skip
            q = [(x["n_opt"], x[v]) for x in d if x["at"] == w]
            a.plot(
                *zip(*q, strict=True),
                color=c,
                lw=2,
                marker="o" if v == "agree" else "s",
                ms=7,
                mec="white",
                label=lb,
            )
        a.axhline(0.8, color=SUB, lw=1, ls=":")
        a.axvline(R.N[d[0]["key"]], color=INK, lw=1, ls="--")
        a.set_title(NAME[k], fontsize=11, loc="left")
        a.set_xlabel(xl)
        a.set_ylim(-0.03, 1.05)
        style(a)
    ax[0].set_ylabel("判定正確的比例")
    h, lb = ax[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, ls="--", lw=1))
    fig.legend(h, [*lb, "協定採用的次數"], loc="outside lower center", ncols=3, frameon=False)
    save(fig, "design")


def _dose(a, f, k=1.0):
    x, n, s = (np.array(f[q], float) for q in ("levels", "n_level", "k_level"))
    return x * k, s / n


def fits(M):
    A, B = (M["rehearsal"][s]["extra"] for s in "AB")
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    w = 2 * np.pi * R.E2_F0 * np.asarray(R.E2_LINES, float)
    g = np.geomspace(w[0], w[-1], 200)
    for X, c, lb, mk in ((A, BLUE, "A", "o"), (B, ORANGE, "B", "s")):
        f = [q for q in X["servo"]["fits"] if q["joint"] == 1][0]
        H = R.servo_model(g, f["wn"], f["zeta"], f["td"])
        ax[0, 0].loglog(g, np.abs(H), color=c, lw=2)
        ax[0, 0].loglog(
            w,
            f["H_abs"],
            mk,
            color=c,
            ms=7,
            mec="white",
            label=f"{lb}：ω_n {f['wn']:.1f} rad/s，T_d {f['td'] * 1e3:.1f} ms",
        )
        ax[0, 1].semilogx(g, np.degrees(np.unwrap(np.angle(H))), color=c, lw=2)
        ax[0, 1].semilogx(w, np.degrees(f["H_arg"]), mk, color=c, ms=7, mec="white")
        t = np.array(X["time_points"])
        be, ce = M["rehearsal"][lb]["metrics"]["time_beta"]["value"], X["time_c_s"]["value"]
        ax[0, 2].plot(
            t[:, 0],
            t[:, 1] - t[:, 0],
            mk,
            color=c,
            ms=6,
            mec="white",
            label=f"{lb}：β = {be:.3f}，c = {ce * 1e3:.0f} ms",
        )
        q = np.array([t[:, 0].min(), t[:, 0].max()])
        ax[0, 2].plot(q, be * q + ce - q, color=c, lw=1.5)
        mu, gain = X["mu"]["value"], M["rehearsal"][lb]["metrics"]["force_gain"]["value"]
        k = gain / R.f_min_pred(M["setup"]["grip_mass"], mu)
        ax[1, 0].plot(
            *_dose(ax, X["F50_cmd_N"], k),
            mk + "-",
            color=c,
            lw=1.2,
            ms=7,
            mec="white",
            label=f"{lb}：κ = {X['F50_cmd_N']['value'] * k:.2f}",
        )
        for s in ("neg", "pos"):
            e = X["jaw_sides"][s]
            ax[1, 1].plot(*_dose(ax, e), mk + "-", color=c, lw=1.2, ms=7, mec="white",
                          label=f"{lb}：半寬 {M['rehearsal'][lb]['metrics']['jaw_half_mm']['value']:.1f} mm" if s == "pos" else None)  # fmt: skip
    d = A["delay50_added_ms"]
    ax[1, 2].plot(
        *_dose(ax, d), "o-", color=BLUE, lw=1.2, ms=7, mec="white", label=f"A：外加 {d['value']:.0f} ms"
    )
    ax[1, 2].text(0.03, 0.06, "B 因 E2 未過關卡而不執行", transform=ax[1, 2].transAxes, fontsize=9, color=SUB)
    for a, t, xl, yl in (
        (ax[0, 0], "E2 振幅比", "角頻率 [rad/s]", "|H|"), (ax[0, 1], "E2 相位", "角頻率 [rad/s]", "相位 [度]"),
        (ax[0, 2], "E5 移動時間", "模型時間 [s]", "實測 − 模型 [s]"),
        (ax[1, 0], "E3F 夾持轉折", "實際夾持力 ÷ Coulomb 下限", "成功比例"),
        (ax[1, 1], "E6Y 偏移邊界", "沿閉合方向的偏移 [mm]", "成功比例"),
        (ax[1, 2], "E6D 延遲邊界", "外加延遲 [ms]", "成功比例"),
    ):  # fmt: skip
        a.set_title(t, fontsize=11, loc="left")
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        style(a)
        if a.get_legend_handles_labels()[1]:
            a.legend(frameon=False, fontsize=9)
    fig.suptitle("合成資料（PyBullet 虛擬實機），不是實機結果", fontsize=10, color=SUB)
    for a in ax[0, :2]:
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    save(fig, "fits")


def joint_curves():
    st, tr = P.ST, T.TRUTH_A
    buf = []

    def cb(s):
        def rec(tw):
            if int(round(tw.t / tw.dt)) % 5 == 0:
                q, qd = tw.sim.get_state()
                e = np.linalg.norm((tw.r.fk(q) @ R.T_TCP)[:3, 3] - (tw.r.fk(tw.cmd[0]) @ R.T_TCP)[:3, 3])
                tau = tw.tau
                buf.append((tw.t, q, qd, tau, e * 1e3, tw.g.finger_pos().mean() * 1e3))

        s.frame_cb = rec

    T.run_place(st, tr, (0.40, 0.0), R.E4_PLACE[0], np.random.default_rng(0), scene_cb=cb)
    t = np.array([b[0] for b in buf])
    t = t - t[0]
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 6), sharex=True, constrained_layout=True)
    col = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
    q, qd, tau = (np.array([b[i] for b in buf]) for i in (1, 2, 3))
    for j in range(6):
        ls = "--" if j == 5 else "-"  # J6 抵消 J1（工具方位不變），兩條線重合
        ax[0, 0].plot(t, np.degrees(q[:, j] - q[0, j]), color=col[j], lw=1.5, ls=ls, label=f"J{j + 1}")
        ax[0, 1].plot(t, np.degrees(qd[:, j]), color=col[j], lw=1.5, ls=ls)
        ax[1, 0].plot(t, tau[:, j], color=col[j], lw=1.5, ls=ls)
    ax[1, 1].plot(t, [b[4] for b in buf], color=INK, lw=1.3)
    for a, n in zip(ax.flat, ("關節角相對起點 [度]", "關節速度 [度/s]", "馬達力矩 [N·m]", "TCP 追蹤誤差 [mm]"), strict=True):  # fmt: skip
        a.set_title(n, fontsize=10.5, loc="left")
        style(a)
    for a in ax[1]:
        a.set_xlabel("時間 [s]")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=6, frameon=False)
    save(fig, "joint_curves")
    return {
        "tcp_err_max_mm": float(max(b[4] for b in buf)),
        "qd_max_dps": float(np.degrees(np.abs(qd)).max()),
    }


# ---------------------------------------------------------------------- 動畫
SIZE, EVERY = (400, 320), 50


def _font(size):
    from matplotlib import font_manager
    from PIL import ImageFont

    return ImageFont.truetype(font_manager.findfont("WenQuanYi Zen Hei"), size)


def _label(img, title, sub):
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 27], fill=(20, 24, 32))
    d.text((8, 4), title, fill=(240, 242, 245), font=_font(16))
    d.rectangle([0, im.height - 25, im.width, im.height], fill=(20, 24, 32))
    d.text((8, im.height - 22), sub, fill=(190, 210, 245), font=_font(14))
    return np.asarray(im)


def _view(tw, target, dist, yaw, pitch):
    return tw.sim.render(target=target, distance=dist, yaw=yaw, pitch=pitch, size=SIZE, fov=40)


def _grab(run, cam, title, sub):
    """執行一段虛擬實機，每 EVERY 步擷取一張；sub(tw) 為畫面下方文字。"""
    out = []

    def cb(s):
        def f(tw):
            if int(round(tw.t / tw.dt)) % EVERY == 0:
                out.append(_label(_view(tw, *cam), title, sub(tw)))

        s.frame_cb = f

    return out, run(cb)


def _pair(a, b):
    n = max(len(a), len(b))
    a, b = a + [a[-1]] * (n - len(a)), b + [b[-1]] * (n - len(b))
    return [np.hstack([x, y]) for x, y in zip(a, b, strict=True)]


def anim():
    import imageio.v2 as imageio
    import pybullet as pb
    from PIL import Image

    st, tr = P.ST, T.TRUTH_A
    frames = []
    # 第 1 段：E1 位姿循環（只擷取移動，每 100 步一張）
    tw = T.Twin(st, tr, T.CUBE50)
    pb.removeBody(tw.obj, physicsClientId=tw.cid)
    ps = R.e1_poses(st)
    for p in ps:
        v = pb.createVisualShape(
            pb.GEOM_SPHERE, radius=0.008, rgbaColor=[0.92, 0.41, 0.2, 1], physicsClientId=tw.cid
        )
        pb.createMultiBody(0, -1, v, p["tcp"].tolist(), physicsClientId=tw.cid)
    now = ["P1"]

    def f(s):
        if int(round(s.t / s.dt)) % 100 == 0:
            a = _label(
                _view(s, (0.40, 0, 0.27), 1.15, 50, -18),
                "E1 重複精度：五個位姿循環",
                f"前往 {now[0]}（合成演練）",
            )
            b = _label(_view(s, (0.45, 0, 0.30), 0.8, 90, -8), "側視", "橘點＝ISO 9283 的五個量測點")
            frames.append(np.hstack([a, b]))

    tw.movej(ps[0]["q"], st.joint_speed, st.joint_acc)
    tw.frame_cb = f
    for p in (*ps[1:], ps[0]):
        now[0] = p["name"]
        tw.movej(p["q"], st.joint_speed, st.joint_acc)
        tw.wait(0.2)
    tw.close()
    n1 = len(frames)
    # 第 2 段：E3F
    F0 = R.f_min_pred(st.grip_mass, tr.mu)
    cam = ((0.40, 0, 0.17), 0.55, 62, -14)
    got = []
    for k in (0.9, 1.6):
        z = lambda s: f"工件高度 {(s.obj_xyz()[2] - s.z0) * 1e3:5.1f} mm"  # noqa: E731
        fr, r = _grab(
            lambda cb, k=k: T.run_grip(st, tr, k * F0, P.Quiet(), scene_cb=cb),
            cam,
            f"E3F 夾持力 {k:g} × 下限（{k * F0:.0f} N）",
            z,
        )
        got.append(fr)
        print("E3F", k, r)
    frames += _pair(*got)
    n2 = len(frames)
    # 第 3 段：E6Y
    got = []
    for y in (14.0, 17.0):
        txt = lambda s: f"指墊壓在工件上的力 {s.pressing():5.1f} N"  # noqa: E731
        fr, r = _grab(
            lambda cb, y=y: T.run_offset(st, tr, y, P.Quiet(), scene_cb=cb),
            cam,
            f"E6Y 取料點偏移 {y:g} mm（邊界 15 mm）",
            txt,
        )
        fr += [
            _label(
                fr[-1],
                f"E6Y 偏移 {y:g} mm → {'夾起' if r['success'] else '壓到工件，停止'}",
                "成功" if r["success"] else "失敗",
            )
        ] * 12
        got.append(fr)
        print("E6Y", y, r)
    frames += _pair(*got)
    name = MEDIA / P.TAG
    imageio.mimsave(f"{name}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((560, 224), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=80, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(f"{name}.gif", save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    for nm, i in (("key_e1", n1 // 2), ("key_e3f", n2 - 8), ("key_e6y", len(frames) - 1)):
        Image.fromarray(frames[i]).quantize(colors=200).save(f"{name}_{nm}.png", optimize=True)
    print(len(frames), "幀")


if __name__ == "__main__":
    if "--anim" not in sys.argv:
        M = json.loads((P.DATA / f"{P.TAG}.json").read_text(encoding="utf-8"))
        for fn in (verdicts, power, design, fits):
            fn(M)
        print(joint_curves())
    if "--plots" not in sys.argv:
        anim()
