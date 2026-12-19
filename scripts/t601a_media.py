"""T601a 動畫：左 MuJoCo 內建渲染器、右 PyBullet TinyRenderer，同一模型並排；下方為兩引擎差異曲線（游標隨時間移動）。

段 A：同一個計算力矩控制器（robot.py 模型）驅動兩個引擎的受控體追蹤 T002 水平圓（5 s，1 kHz，半隱式歐拉 1 ms）。
段 B：零力矩自由擺動 2 s（0.5 倍速）：左 MuJoCo RK4 1 ms、右 PyBullet 0.1 ms（T002 設定）——兩者在 1.4 s 後分開；
      下方曲線顯示同一積分器時兩引擎只差 1e-10 rad，分開來自歐拉積分誤差被混沌放大。

需要 OpenGL：無 GPU 時 `apt-get install libosmesa6`（本腳本自動設 MUJOCO_GL=osmesa）。
用法：PYTHONPATH=.:scripts python3 scripts/t601a_media.py [YYYY-MM-DD]   （約 3 分鐘）
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import t601a_report as R  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import SixAxisRobot  # noqa: E402
from sixaxis.mjsim import MJRobot  # noqa: E402
from sixaxis.pbsim import PBRobot  # noqa: E402

DATE = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y-%m-%d")
TAG = f"{DATE}_{R.TASK}"
W, H = 400, 300
EYE, TGT = np.array([1.25, -1.05, 0.95]), np.array([0.05, 0.0, 0.32])
EYE_B, TGT_B = np.array([1.05, -0.9, 0.3]), np.array([0.0, 0.0, -0.3])  # 自由擺動會擺到基座平面以下


def cam_args(EYE=EYE, TGT=TGT):
    f = TGT - EYE
    dist = float(np.linalg.norm(f))
    return {"lookat": TGT, "distance": dist, "azimuth": float(np.degrees(np.arctan2(f[1], f[0]))),
            "elevation": float(np.degrees(np.arcsin(f[2] / dist)))}


def add_markers(rend, pts, rgba=(1.0, 0.15, 0.1, 1.0), size=0.006):
    scn = rend.scene
    for p in pts:
        if scn.ngeom >= scn.maxgeom:
            break
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], int(mujoco.mjtGeom.mjGEOM_SPHERE), np.array([size, 0, 0]),
                            np.asarray(p, float), np.eye(3).reshape(9), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def label(img, text, sub=""):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 30 if sub else 16], fill=(20, 24, 30))
    d.text((5, 2), text, fill=(240, 240, 240))
    if sub:
        d.text((5, 16), sub, fill=(255, 200, 120))
    return np.asarray(im)


def strip(curves, title, T, ylim, width=2 * W, height=180):
    """回傳 (影像, t → 像素 x 函式)。curves: [(t, y, 顏色, 標籤, 線型)]。"""
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    for t, y, col, lab, ls in curves:
        ax.semilogy(t, np.maximum(y, ylim[0]), color=col, lw=1.2, ls=ls, label=lab)
    ax.set_xlim(0, T)
    ax.set_ylim(*ylim)
    ax.set_xlabel("t [s]", fontsize=7, labelpad=1)
    ax.set_ylabel("max |Δq| [rad]", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8, pad=2)
    ax.legend(fontsize=6, loc="lower right", ncol=2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.24)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    x0 = ax.transData.transform((0, ylim[0]))[0]
    x1 = ax.transData.transform((T, ylim[0]))[0]
    bb = ax.get_window_extent()
    y_top, y_bot = height - bb.y1, height - bb.y0
    plt.close(fig)
    return img, (lambda t: x0 + (x1 - x0) * t / T), (y_top, y_bot)


def with_cursor(img, xf, yr, t):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    x = xf(t)
    d.line([(x, yr[0]), (x, yr[1])], fill=(200, 30, 30), width=2)
    return np.asarray(im)


def main():
    r = SixAxisRobot()
    mjv = MJRobot(r, visual=True, floor=True)
    rend = mjv.renderer(W, H)
    pbr = PBRobot(r, plane=True)
    ca = cam_args()
    frames, keys = [], {}
    t0 = time.perf_counter()

    # ---------------- 段 A：計算力矩控制，兩引擎
    ctc = {p: R.ctc_run(r, p, record_every=1) for p in ("PB", "MJ_euler")}
    path = ctc["PB"]["path"]
    for p in path[::2]:
        pbr.add_marker(p, radius=0.006)
    t = ctc["PB"]["t"]
    dq = np.abs(ctc["PB"]["q"] - ctc["MJ_euler"]["q"]).max(axis=1)
    curves = [(t, np.abs(ctc["PB"]["q"] - ctc["PB"]["qref"]).max(axis=1), "#e07b39", "tracking error (PyBullet)", "-"),
              (t, np.abs(ctc["MJ_euler"]["q"] - ctc["MJ_euler"]["qref"]).max(axis=1), "#2a6fdb",
               "tracking error (MuJoCo)", "--"),
              (t, dq, "k", "|q_PyBullet − q_MuJoCo|", "-")]
    simg, xf, yr = strip(curves, "Same computed-torque controller, 1 kHz, Euler 1 ms in both engines", 5.0, (1e-10, 1e-3))
    for k in range(0, len(t), 50):
        qm, qp = ctc["MJ_euler"]["q"][k], ctc["PB"]["q"][k]
        mjv._kin(qm)
        mujoco.mj_forward(mjv.m, mjv.d)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = ca["lookat"], ca["distance"], ca["azimuth"], ca["elevation"]
        rend.update_scene(mjv.d, camera=cam)
        add_markers(rend, path[::2])
        a = label(rend.render().copy(), f"MuJoCo {mujoco.__version__} | A: CTC circle | t={t[k]:.2f}s")
        pbr.set_state(qp)
        b = label(pbr.render(target=tuple(TGT), eye=tuple(EYE), size=(W, H)), f"PyBullet | A: CTC circle | t={t[k]:.2f}s",
                  f"max|q_PB - q_MJ| = {dq[k]:.1e} rad")
        frames.append(np.concatenate([np.concatenate([a, b], axis=1), with_cursor(simg, xf, yr, t[k])], axis=0))
    keys["A_mid"] = len(frames) // 2

    # ---------------- 段 B：自由擺動 2 s（0.5 倍速）
    # 數值比對不含地面，手臂會擺到基座平面以下 → 段 B 的兩個渲染場景都不放地面
    pbr2 = PBRobot(r, plane=False)
    rend.close()
    mjv = MJRobot(r, visual=True, floor=False)
    rend = mjv.renderer(W, H)
    ca = cam_args(EYE_B, TGT_B)
    mj = MJRobot(r)
    mju = MJRobot(r, source="urdf")
    tm, qm, _ = mj.free_swing(R.Q0, R.QD0, 1e-3, 2000, integrator="rk4")
    P = PBRobot(r)
    tp, qp, _ = P.free_swing(R.Q0, R.QD0, 1e-4, 20000, sample_every=10)
    P.close()
    tu, qu, _ = mju.free_swing(R.Q0, R.QD0, 1e-4, 20000, integrator="euler", sample_every=10)
    _, qc, _ = mj.free_swing(R.Q0 + 1e-9, R.QD0, 1e-4, 20000, integrator="rk4", sample_every=10)
    _, qr, _ = mj.free_swing(R.Q0, R.QD0, 1e-4, 20000, integrator="rk4", sample_every=10)
    sep = np.abs(qp - qm).max(axis=1)
    gap = np.array([np.linalg.norm(r.fk(a)[:3, 3] - r.fk(b)[:3, 3]) for a, b in zip(qp, qm)])
    curves = [(tm, sep, "k", "PyBullet 0.1 ms vs MuJoCo RK4 1 ms (shown)", "-"),
              (tu, np.abs(qp - qu).max(axis=1), "#e07b39", "PyBullet vs MuJoCo-URDF, both Euler 0.1 ms", "-"),
              (tm, np.abs(qc - qr).max(axis=1), "#8a8f98", "chaos: initial offset 1e-9 rad", "--")]
    simg, xf, yr = strip(curves, "Free swing (zero torque, no friction): engines agree; integrator error x chaos diverges",
                         2.0, (1e-16, 10))
    first = len(frames)
    for k in range(0, 2001, 25):
        mjv._kin(qm[k])
        mujoco.mj_forward(mjv.m, mjv.d)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = ca["lookat"], ca["distance"], ca["azimuth"], ca["elevation"]
        rend.update_scene(mjv.d, camera=cam)
        a = label(rend.render().copy(), f"MuJoCo RK4 1 ms | B: free swing | t={tm[k]:.3f}s (0.5x)")
        pbr2.set_state(qp[k])
        b = label(pbr2.render(target=tuple(TGT_B), eye=tuple(EYE_B), size=(W, H)),
                  f"PyBullet (Euler) 0.1 ms | B: free swing | t={tm[k]:.3f}s",
                  f"max|dq| = {sep[k]:.1e} rad, flange gap = {gap[k] * 1000:.1f} mm")
        frames.append(np.concatenate([np.concatenate([a, b], axis=1), with_cursor(simg, xf, yr, tm[k])], axis=0))
    keys["B_start"] = first
    keys["B_end"] = len(frames) - 1
    rend.close()

    R.MEDIA.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(R.MEDIA / f"{TAG}.mp4", frames, fps=20, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2), Image.LANCZOS)) for f in frames[::2]]
    imageio.mimsave(R.MEDIA / f"{TAG}.gif", small, duration=0.1, loop=0)
    for nm, idx in keys.items():
        Image.fromarray(frames[idx]).save(R.MEDIA / f"{TAG}_{nm}.png", optimize=True)
    out = {"frames": len(frames), "segment_A_frames": first, "segment_B_frames": len(frames) - first,
           "fps": 20, "size": list(frames[0].shape[:2]), "wall_s": time.perf_counter() - t0,
           "swing_sep_at_2s_rad": float(sep[-1]), "swing_flange_gap_at_2s_m": float(gap[-1]), "ctc_dq_max_rad": float(dq.max()),
           "mp4_MB": (R.MEDIA / f"{TAG}.mp4").stat().st_size / 1e6, "gif_MB": (R.MEDIA / f"{TAG}.gif").stat().st_size / 1e6}
    (R.DATA / f"{TAG}_media.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))



if __name__ == "__main__":
    main()
