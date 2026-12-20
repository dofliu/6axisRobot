"""T601b2 動畫：段 A 倒角滑入（MuJoCo 渲染，孔半透明）＋三種接觸的力比曲線；段 B 力控觸地：左 MuJoCo 原生接觸
（定值阻抗 d = 0.9、靜態剛性 = k_e）、右 PyBullet＋Winkler（原 T108），同一指令序列並排；下方為兩者法向力。
渲染用場景只為畫面；報告數值取自 t601b2_report.py 的無渲染執行（段 B 的雜訊與報告同設定）。
用法：PYTHONPATH=. python3 scripts/t601b2_media.py [YYYY-MM-DD]   （約 30 秒；需 libosmesa6）
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import mjforce as MF  # noqa: E402
from sixaxis.finishing import FinishParams, ForceParams, PadModel, Surface, line_on  # noqa: E402
from sixaxis.insertion import chamfer_ratio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
DATE = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y-%m-%d")
TAG = f"{DATE}_T601b2"
W, H = 400, 300
KE_B = 5e4
EYE_B, TGT_B = np.array([0.72, -0.30, 0.26]), np.array([0.45, 0.0, 0.17])
EYE_A, TGT_A = np.array([0.030, -0.045, 0.022]), np.array([0.004, 0.0, -0.001])


def label(img, text, sub=""):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 30 if sub else 16], fill=(20, 24, 30))
    d.text((5, 2), text, fill=(240, 240, 240))
    if sub:
        d.text((5, 16), sub, fill=(255, 200, 120))
    return np.asarray(im)


def plot_panel(draw, width, height, xlim):
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    draw(ax)
    ax.set_xlim(*xlim)
    ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.2)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    y0 = ax.get_ylim()[0]
    x0 = ax.transData.transform((xlim[0], y0))[0]
    x1 = ax.transData.transform((xlim[1], y0))[0]
    bb = ax.get_window_extent()
    plt.close(fig)
    return img, (lambda x: x0 + (x1 - x0) * (x - xlim[0]) / (xlim[1] - xlim[0])), (height - bb.y1, height - bb.y0)


def with_cursor(img, xf, yr, x):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).line([(xf(x), yr[0]), (xf(x), yr[1])], fill=(200, 30, 30), width=2)
    return np.asarray(im)


def segment_a(frames, keys, out):
    """MuJoCo 倒角台（預設金字塔錐），每 20 ms 一格；右側：三種接觸的 F_ax/F_lat vs 深度。"""
    M = json.loads((DATA / f"{TAG}.json").read_text(encoding="utf-8"))
    ser = {r["engine"] if r["engine"] == "penalty" else r["contact"]: r["series"]
           for r in M["rows"] if r.get("set") == "cham_e" and r["e_mm"] == 0.8 and "series" in r}

    def draw(ax):
        for k, col, lab in (("penalty", "#555555", "penalty (T109)"), ("pyr", "#2a6fdb", "MuJoCo pyr (default)"),
                            ("ell", "#d1495b", "MuJoCo ell"), ("ell_tc1", "#2e9e44", "MuJoCo ell, solref 1 ms")):
            d = np.array(ser[k]["depth"]) * 1e3
            fl, fa = np.array(ser[k]["F_lat"]), np.array(ser[k]["F_ax"])
            m = fl > 0.3
            ax.plot(d[m], fa[m] / fl[m], color=col, lw=1.2, label=lab)
        ax.axhline(chamfer_ratio(0.3), color="k", lw=0.8, ls="--", label="Coulomb (1+μ)/(1−μ)")
        ax.axvspan(0.2, 0.8, color="0.92")
        ax.set_ylim(1.5, 2.2)
        ax.set_xlabel("peg tip depth [mm]", fontsize=7)
        ax.set_title("chamfer force ratio F_ax/F_lat (e = 0.8 mm, μ = 0.3)", fontsize=8)
        ax.legend(fontsize=6, loc="upper right")

    pimg, xf, yr = plot_panel(draw, W, H, (0.0, 1.2))
    b = MF.MJChamferBench(0.8e-3, 0.3, "pyr", visual=True)
    for g in range(MF.N_SEC):
        b.m.geom_rgba[g] = (0.62, 0.64, 0.68, 0.45)
    rend = b.renderer(W, H)
    vv = np.array([0, 0, -MF.CH_V])
    nsub = int(round(1e-3 / b.dt))
    first = len(frames)
    try:
        for k in range(900):
            acc = np.zeros(3)
            for _ in range(nsub):
                acc += b.step(vv)
            if k % 20 == 0 and k >= 200:
                F = -acc / nsub
                fl, fa = -F[0], F[2] + MF.PEG.mass * 9.81
                dep = b.depth() * 1e3
                img = label(b.render(rend, EYE_A, TGT_A), f"A: MuJoCo {mujoco.__version__} chamfer bench (pyramidal, default solref)",
                            f"depth {dep:.2f} mm  F_lat {fl:.2f} N  F_ax {fa:.2f} N" + (f"  ratio {fa / fl:.3f}" if fl > 0.3 else ""))
                frames.append(np.concatenate([img, with_cursor(pimg, xf, yr, min(max(dep, 0.0), 1.2))], axis=1))
            if b.depth() > 0.0016:
                break
    finally:
        rend.close()
    keys["A"] = first + (len(frames) - first) // 2
    out["A"] = {"frames": len(frames) - first, "contact": "pyr"}


def segment_b(frames, keys, out):
    """觸地：MuJoCo 原生（d = 0.9、靜態剛性 = k_e）vs PyBullet＋Winkler，每 10 ms 一格（0.5 倍速）。"""
    caps = {}
    for contact in ("mj_m90", "pb_w"):
        c = MF.make_finish_cell(contact, pad=PadModel(k_e=KE_B), render=True)
        s = Surface((0.45, 0.0, 0.15), size=(0.16, 0.10))
        c.add_surface(s)
        rend = c.renderer(W, H) if contact != "pb_w" else None
        imgs, ts, fs = [], [], []
        step0 = c.step

        def _step(*a, c=c, rend=rend, imgs=imgs, ts=ts, fs=fs, step0=step0, contact=contact):
            step0(*a)
            if c.phase == "land" and len(c.frec["t"]) % 10 == 0:
                if contact == "pb_w":
                    imgs.append(c.sim.render(target=tuple(TGT_B), eye=tuple(EYE_B), size=(W, H)))
                else:
                    imgs.append(c.render(rend, EYE_B, TGT_B))
                ts.append(c.t)
                fs.append(c.frec["Fn"][-1])

        c.step = _step
        try:
            r = MF.touchdown_seq(c, line_on(s, -0.02, 0.02, 0.0), FinishParams(force=ForceParams()))
        finally:
            if rend is not None:
                rend.close()
            c.close()
        caps[contact] = (imgs, np.array(ts) - ts[0], np.array(fs), r)
    T = min(caps["mj_m90"][1][-1], caps["pb_w"][1][-1])

    def draw(ax):
        for contact, col, lab in (("mj_m90", "#2a6fdb", "MuJoCo native d=0.9 (k_static = k_e)"),
                                  ("pb_w", "#e07b39", "PyBullet + Winkler (T108)")):
            ax.plot(caps[contact][1], caps[contact][2], color=col, lw=1.3, label=lab)
        ax.axhline(20.0, color="k", lw=0.7, ls="--")
        ax.set_ylabel("normal force [N]", fontsize=7)
        ax.set_xlabel("t since landing phase [s]", fontsize=7)
        ax.set_title(f"Touchdown, k_e = {KE_B:.0e} N/m, D = 600 N·s/m, F_d = 20 N", fontsize=8)
        ax.legend(fontsize=6, loc="lower right")

    pimg, xf, yr = plot_panel(draw, 2 * W, 170, (0.0, T))
    first = len(frames)
    n = min(len(caps["mj_m90"][0]), len(caps["pb_w"][0]))
    for i in range(n):
        t = caps["pb_w"][1][i]
        a = label(caps["mj_m90"][0][i], "B: MuJoCo native contact (d = 0.9)", f"F = {caps['mj_m90'][2][i]:.1f} N  "
                  f"overshoot {caps['mj_m90'][3]['sim_os'] * 100:.1f} %")
        b = label(caps["pb_w"][0][i], "B: PyBullet + Winkler pad (T108)", f"F = {caps['pb_w'][2][i]:.1f} N  "
                  f"overshoot {caps['pb_w'][3]['sim_os'] * 100:.1f} %")
        frames.append(np.concatenate([np.concatenate([a, b], axis=1), with_cursor(pimg, xf, yr, t)], axis=0))
    keys["B"] = first + n // 3
    out["B"] = {c: {"sim_os": caps[c][3]["sim_os"], "land_s": caps[c][3]["land_s"]} for c in caps}
    out["B"]["frames"] = n


def main():
    t0 = time.perf_counter()
    fa, fb, keys, out = [], [], {}, {}
    segment_a(fa, keys, out)
    segment_b(fb, keys, out)
    # 兩段畫面大小不同 → 段 A 置中貼到段 B 的畫布
    Hb, Wb = fb[0].shape[:2]
    canvas = []
    for f in fa:
        c = np.full((Hb, Wb, 3), 245, np.uint8)
        y0, x0 = (Hb - f.shape[0]) // 2, (Wb - f.shape[1]) // 2
        c[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
        canvas.append(c)
    keys["B"] += len(canvas)
    frames = canvas + fb
    MEDIA.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2), Image.LANCZOS)) for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.2, loop=0)
    for nm, idx in keys.items():
        Image.fromarray(frames[idx]).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    out.update({"frames": len(frames), "fps": 10, "size": list(frames[0].shape[:2]), "wall_s": time.perf_counter() - t0,
                "mp4_MB": (MEDIA / f"{TAG}.mp4").stat().st_size / 1e6, "gif_MB": (MEDIA / f"{TAG}.gif").stat().st_size / 1e6})
    (DATA / f"{TAG}_media.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
