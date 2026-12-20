"""T601b1 動畫：左 MuJoCo（預設金字塔錐）、右 PyBullet（原 T005/F003 場景），同一指令序列並排；下方為兩引擎量測曲線。

段 A：60 N 預夾 → 抬 5 cm → 夾持力降到 2.0 N（= 1.63 F_min）靜止 3 s：PyBullet 不動、MuJoCo 以等速蠕滑下滑。
段 B：F003 條件（藍柱 60 mm 面、偏角 0.8°）夾 → 抬 → 只轉 J6 180° → 放回 → 張開 50 N：PyBullet 兩指被反向舊接觸點鎖住、
      MuJoCo 正常張開。
渲染用場景（PyBullet 加地面、MuJoCo 加視覺 geom）只為畫面；報告數值取自 t601b1_report.py 的無渲染執行。
用法：PYTHONPATH=. python3 scripts/t601b1_media.py [YYYY-MM-DD]   （約 1 分鐘；需 libosmesa6）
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

from sixaxis import mjgrasp as MG  # noqa: E402
from sixaxis.contactfix import bench_spec  # noqa: E402
from sixaxis.gripper import CUBE, f_min  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
DATE = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y-%m-%d")
TAG = f"{DATE}_T601b1"
W, H = 400, 300
EYE, TGT = np.array([0.78, -0.42, 0.34]), np.array([0.45, 0.0, 0.17])
EVERY = 50  # 每 50 個 1 ms 子步一格（20 fps＝實時）
F_HOLD, T_HOLD = 2.0, 3.0
MJ_CONTACT = "pyr"


def label(img, text, sub=""):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 30 if sub else 16], fill=(20, 24, 30))
    d.text((5, 2), text, fill=(240, 240, 240))
    if sub:
        d.text((5, 16), sub, fill=(255, 200, 120))
    return np.asarray(im)


def strip(curves, title, T, ylabel, width=2 * W, height=170):
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    for t, y, col, lab in curves:
        ax.plot(t, y, color=col, lw=1.4, label=lab)
    ax.set_xlim(0, T)
    ax.set_xlabel("t [s]", fontsize=7, labelpad=1)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8, pad=2)
    ax.legend(fontsize=6, loc="upper left")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.25)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    y0 = ax.get_ylim()[0]
    x0 = ax.transData.transform((0, y0))[0]
    x1 = ax.transData.transform((T, y0))[0]
    bb = ax.get_window_extent()
    plt.close(fig)
    return img, (lambda t: x0 + (x1 - x0) * t / T), (height - bb.y1, height - bb.y0)


def with_cursor(img, xf, yr, t):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).line([(xf(t), yr[0]), (xf(t), yr[1])], fill=(200, 30, 30), width=2)
    return np.asarray(im)


def capture(engine, spec, run, metric):
    """執行 run(scene)，每 EVERY 子步渲染一格；回傳 (影像, 時間, 量測, run 的結果)。"""
    s = MG.make_scene(engine, spec, contact=MJ_CONTACT, render=True)
    rend = s.renderer(W, H) if engine == "mj" else None
    imgs, ts, ys = [], [], []
    step0, k = s.step, [0]

    def snap():
        if engine == "mj":
            imgs.append(s.render(rend, EYE, TGT))
        else:
            imgs.append(s.sim.render(target=tuple(TGT), eye=tuple(EYE), size=(W, H)))
        ts.append(s.t)
        ys.append(metric(s))

    def _step(n: int = 1):
        for _ in range(n):
            step0()
            k[0] += 1
            if k[0] % EVERY == 0:
                snap()

    s.step = _step
    try:
        res = run(s)
    finally:
        if rend is not None:
            rend.close()
        s.close()
    return imgs, np.array(ts), np.array(ys), res


def main():
    t0 = time.perf_counter()
    fmin = f_min(CUBE.mass, MG.MU)
    frames, keys, out = [], {}, {}

    # ---------------- 段 A：靜態夾持 2.0 N
    ref = {}

    def rel(s):
        return float(s.g.obj_pose()[0][2] - s.g.tcp_pos()[2])

    def run_a(s):
        ref[id(s)] = None
        return MG.hold_slip(s, F_HOLD, hold_T=T_HOLD)

    A = {e: capture(e, CUBE, run_a, rel) for e in ("mj", "pb")}
    curves = []
    for e, col, nm in (("mj", "#2a6fdb", f"MuJoCo ({MJ_CONTACT})"), ("pb", "#e07b39", "PyBullet")):
        ts, ys = A[e][1], A[e][2]
        y = (ys[0] - ys) * 1e3  # 相對首格的下滑（正＝下滑）
        curves.append((ts, y, col, nm))
        A[e] = (*A[e][:2], y, A[e][3])
    T_A = float(A["pb"][1][-1])
    t_rel = T_A - T_HOLD
    simg, xf, yr = strip(curves, f"Grip force reduced to {F_HOLD} N = {F_HOLD / fmin:.2f} F_min at t = {t_rel:.1f} s: "
                         "object slip relative to TCP", T_A, "slip [mm]")
    n = min(len(A["mj"][0]), len(A["pb"][0]))
    for i in range(n):
        t = A["pb"][1][i]
        ph = "pre-grip 60 N / lift" if t < t_rel else f"hold {F_HOLD} N"
        a = label(A["mj"][0][i], f"MuJoCo {mujoco.__version__} ({MJ_CONTACT}) | A: {ph} | t={t:.2f}s",
                  f"slip {A['mj'][2][i]:.2f} mm")
        b = label(A["pb"][0][i], f"PyBullet | A: {ph} | t={t:.2f}s", f"slip {A['pb'][2][i]:.2f} mm")
        frames.append(np.concatenate([np.concatenate([a, b], axis=1), with_cursor(simg, xf, yr, t)], axis=0))
    keys["A_end"] = len(frames) - 1
    out["A"] = {"F_N": F_HOLD, "T_hold_s": T_HOLD, "slip_mm": {e: float(A[e][2][-1]) for e in A},
                "hold_slip_mm": {e: A[e][3]["slip_mm"] for e in A}}

    # ---------------- 段 B：F003 鬆爪
    spec = bench_spec("block60")

    def run_b(s):
        return MG.release_seq(s, 180.0, yaw_off_deg=0.8)

    def stroke(s):
        return float(np.mean(s.g.finger_pos()) * 1e3)

    B = {e: capture(e, spec, run_b, stroke) for e in ("mj", "pb")}
    T_B = float(B["pb"][1][-1])
    curves = [(B["mj"][1] - B["mj"][1][0], B["mj"][2], "#2a6fdb", f"MuJoCo ({MJ_CONTACT})"),
              (B["pb"][1] - B["pb"][1][0], B["pb"][2], "#e07b39", "PyBullet")]
    tb0 = B["pb"][1][0]
    simg, xf, yr = strip(curves, "Finger closing stroke: grip 40 N, lift, rotate J6 by 180 deg, place, open 50 N "
                         "(last 0.4 s)", T_B - tb0, "stroke [mm]")
    first = len(frames)
    n = min(len(B["mj"][0]), len(B["pb"][0]))
    for i in range(n):
        t = B["pb"][1][i] - tb0
        ph = "open" if t > T_B - tb0 - 0.4 else "grip / lift / rotate / place"
        rb = B["pb"][3]
        rm = B["mj"][3]
        a = label(B["mj"][0][i], f"MuJoCo | B: F003 block 60 mm, dpsi 180 | {ph}",
                  f"stroke {B['mj'][2][i]:.1f} mm" + (f"  -> locked={rm['locked']}" if ph == "open" else ""))
        b = label(B["pb"][0][i], f"PyBullet | B: F003 block 60 mm, dpsi 180 | {ph}",
                  f"stroke {B['pb'][2][i]:.1f} mm" + (f"  -> locked={rb['locked']} (stale pts {rb['n_stale']})"
                                                     if ph == "open" else ""))
        frames.append(np.concatenate([np.concatenate([a, b], axis=1), with_cursor(simg, xf, yr, t)], axis=0))
    keys["B_end"] = len(frames) - 1
    out["B"] = {e: {k: B[e][3][k] for k in ("locked", "n_stale", "max_angle_deg", "stroke_open_mm", "obj_dxy_mm")}
                for e in B}

    MEDIA.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=20, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2), Image.LANCZOS)) for f in frames[::2]]
    imageio.mimsave(MEDIA / f"{TAG}.gif", small, duration=0.1, loop=0)
    for nm, idx in keys.items():
        Image.fromarray(frames[idx]).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    out.update({"frames": len(frames), "segment_A_frames": first, "segment_B_frames": len(frames) - first, "fps": 20,
                "size": list(frames[0].shape[:2]), "wall_s": time.perf_counter() - t0, "mj_contact": MJ_CONTACT,
                "mp4_MB": (MEDIA / f"{TAG}.mp4").stat().st_size / 1e6,
                "gif_MB": (MEDIA / f"{TAG}.gif").stat().st_size / 1e6})
    (DATA / f"{TAG}_media.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
