"""F003 圖表與動畫：鬆爪時指墊–物件接觸鎖死（PyBullet 持久流形過期法向）——舊接觸 vs 鬆爪前清除反向舊點。

1. `--anim`：
   A. 受控試驗（`contactfix.release_trial`）：藍柱以 60 mm 方向夾持、持物轉 180°、放回台面張開。
      左：舊（兩指各 2 個反向舊點 → 鎖死）；右：新（清除一次 → 正常張開）。
   B. 受控試驗：綠圓柱持物轉 135°。左：舊（單指反向舊點 → 張開時圓柱被拖走）；右：新。
   C. T208d 推移 seed 51 實際回合：整回合照常模擬，只渲染取藍柱 → 料箱鬆爪的時間窗。
      左：F003 前（鎖死 → no_open → gripper_fault）；右：F003（清除 → 張開 → 繼續）。
   同時記錄 seed 51 兩臂的夾爪偏航、指行程、有號驅動器出力、指墊力、指墊接觸最大法向夾角、
   關節角/速度/力矩/追蹤誤差 → 曲線圖。
   → docs/media/2026-12-09_F003.mp4/.gif、關鍵畫面 PNG、曲線 PNG、data/2026-12-09_F003_demo.json。
2. `--plots`：讀 data/2026-12-09_F003.json 畫受控掃描（鎖死/拖走 vs Δψ）、法向夾角 vs Δψ、工作站普查。

用法：PYTHONPATH=.:scripts python3 scripts/f003_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402
import pybullet as pb  # noqa: E402
from f001_media import _label, _title  # noqa: E402
from PIL import Image  # noqa: E402

TAG = "2026-12-09_F003"
MEDIA = Path("docs/media")
DATA = Path("data")
SIZE = (560, 420)
MODE_EN = {False: "OLD contact (pre-F003)", True: "NEW: purge stale points at release"}


def _yaw(cid, gid):
    from sixaxis.contactfix import pad_frame
    from sixaxis.gripper import BASE_LINK

    R = pad_frame(cid, gid, BASE_LINK)[1]
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def _contact_state(cid, gid):
    from sixaxis.contactfix import COS_STALE, pad_contacts

    pc = pad_contacts(cid, gid)
    st = [c for c in pc if c["cos"] <= COS_STALE]
    return (max((c["angle_deg"] for c in pc), default=0.0), len(st))


# ====================================================================== A/B 受控試驗
def bench_case(kind, dpsi, yaw_off, fix):
    from sixaxis.contactfix import release_trial
    from sixaxis.graspsim import PED_TOP, PED_X

    frames = []

    def cb(s, phase):
        if phase == "grip" and s.t < 0.25:
            return
        ang, n_st = _contact_state(s.cid, s.g.id)
        fp = s.g.finger_pos() * 1e3
        img = s.sim.render(target=(PED_X, 0.0, PED_TOP + 0.06), eye=(PED_X + 0.30, -0.26, PED_TOP + 0.22),
                           size=SIZE, fov=45)
        col = (255, 120, 120) if n_st else (150, 190, 255)
        frames.append(_label(img, f"{MODE_EN[fix]}  {phase}  t={s.t:4.2f}s",
                             f"yaw {_yaw(s.cid, s.g.id):+6.1f}°  stroke {fp.mean():4.1f} mm  "
                             f"max normal angle {ang:5.1f}°  stale {n_st}", col))

    out = release_trial(kind, dpsi, yaw_off_deg=yaw_off, fix=fix, frame_cb=cb, every=50, t_open=0.6)
    tag = "LOCKED (fingers stay closed)" if out["locked"] else f"opened, object moved {out['obj_dxy_mm']:.1f} mm"
    frames += [_label(frames[-1], MODE_EN[fix], tag, (255, 120, 120) if out["locked"] or out["obj_dxy_mm"] > 1
                      else (120, 220, 140))] * 8
    return frames, out


def _pair(a, b, head):
    n = max(len(a), len(b))
    return [np.vstack([head, np.hstack([a[min(i, len(a) - 1)], b[min(i, len(b) - 1)]])]) for i in range(n)]


# ====================================================================== C. seed 51 實際回合
def real_case(f003: bool, window=(11.0, 19.5)):
    from sixaxis.guard import GuardCell, GuardConfig, scenarios
    from sixaxis.taskcell import CellConfig, bin_slot

    cell = GuardCell(ccfg=CellConfig(policy="bt", seed=51, T_m=15.0, t_limit=40.0, release_fix=f003, ban_fix=False, seg_fix=False, contact_fix=False),
                     gcfg=GuardConfig(guard=True, jam_detect=f003), inject=tuple(scenarios(51)["move"]),
                     inject_static=False)  # F005 前的注入器（seed 51 落點與治具重疊，重現 F003 報告）
    s = cell.s
    cid, gid = s.cid, s.sim.id
    x, y = bin_slot("binA", 0)
    frames, rec = [], {k: [] for k in ("t", "yaw", "stroke", "eff", "fL", "fR", "ang", "n_stale", "q", "qd", "tau",
                                       "err")}
    st = {"last": -1.0, "k": 0}
    pre0 = s.wc.pre_step

    def pre():
        pre0()
        st["k"] += 1
        if not (window[0] <= s.t <= window[1]):
            return
        if st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            js = pb.getJointStates(gid, s.g.fingers, physicsClientId=cid)
            fl, fr = cell.pad_forces()
            ang, n_st = _contact_state(cid, gid)
            rec["t"].append(s.t)
            rec["yaw"].append(_yaw(cid, gid))
            rec["stroke"].append(float(np.mean(s.g.finger_pos())) * 1e3)
            rec["eff"].append(float(np.mean([j[3] for j in js])))
            rec["fL"].append(fl)
            rec["fR"].append(fr)
            rec["ang"].append(ang)
            rec["n_stale"].append(n_st)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(s._arm_torque().tolist())
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
        if s.t - st["last"] >= 0.1 - 1e-9:
            st["last"] = s.t
            img = s.sim.render(target=(x, y - 0.03, 0.22), eye=(x + 0.42, y - 0.40, 0.52), size=SIZE, fov=45)
            fp = float(np.mean(s.g.finger_pos())) * 1e3
            ang, n_st = _contact_state(cid, gid)
            al = cell.alarms[-1]["kind"] if cell.alarms and cell.alarms[-1]["kind"] != "pretouch" else ""
            op = cell.operator[-1]["why"] if cell.operator else ""
            txt = f"stroke {fp:4.1f} mm  angle {ang:5.1f}°  stale {n_st}"
            right = (f"ALARM {al}" + (f" → {op}" if op else "")) if al else ("purged" if f003 and
                                                                             s.g.release_fix.log else "")
            frames.append(_label(img, f"{'F003' if f003 else 'pre-F003'} t={s.t:5.2f}s  {txt}", right,
                                 (255, 120, 120) if al else (120, 220, 140)))

    s.wc.pre_step = pre
    m = cell.run()
    cell.close()
    summ = {k: m[k] for k in ("outcome", "n_correct", "n_items", "gripper_fault", "release_purges")}
    summ.update(alarms=[a["kind"] for a in m["alarms"]], operator=[o["why"] for o in m["operator"]])
    return frames, rec, summ


def animate():
    MEDIA.mkdir(exist_ok=True, parents=True)
    W = 2 * SIZE[0]
    demo = {}
    A = {f: bench_case("block60", 180.0, 0.8, f) for f in (False, True)}
    demo["A"] = {str(f): A[f][1] for f in A}
    partA = _pair(A[False][0], A[True][0], _title(
        "A. Blue column gripped across 60 mm, wrist yaw +180° while holding, put down, open.  OLD | NEW", W))
    B = {f: bench_case("cyl", 135.0, 0.0, f) for f in (False, True)}
    demo["B"] = {str(f): B[f][1] for f in B}
    partB = _pair(B[False][0], B[True][0], _title(
        "B. Green cylinder, wrist yaw +135° while holding: stale normals (~136°) drag it on opening.  OLD | NEW", W))
    C = {f: real_case(f) for f in (False, True)}
    demo["C"] = {str(f): C[f][2] for f in C}
    partC = _pair(C[False][0], C[True][0], _title(
        "C. T208d push seed 51: blue column to bin A (world yaw -90° -> +90° while holding).  pre-F003 | F003", W))
    Image.fromarray(partA[-1]).save(MEDIA / f"{TAG}_key_bench_lock.png", optimize=True)
    Image.fromarray(partB[-1]).save(MEDIA / f"{TAG}_key_bench_drag.png", optimize=True)
    tC = np.array(C[False][1]["t"])
    iC = min(len(partC) - 1, int(round((15.2 - 11.0) / 0.1)))
    Image.fromarray(partC[iC]).save(MEDIA / f"{TAG}_key_seed51_release.png", optimize=True)
    Image.fromarray(partC[-1]).save(MEDIA / f"{TAG}_key_seed51_end.png", optimize=True)
    frames = partA + partB + partC
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((W // 2, frames[0].shape[0] // 2), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)

    # seed 51 曲線
    fig, ax = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    for j, f in enumerate((False, True)):
        r = C[f][1]
        t = np.array(r["t"])
        a0 = ax[0, j]
        a0.plot(t, r["yaw"], color="#1c7ed6", label="夾爪世界偏航 ψ [deg]")
        a0.plot(t, r["ang"], color="#e03131", label="指墊內面接觸最大法向夾角 [deg]")
        a0.axhline(90, color="k", ls=":", lw=0.8)
        a0.legend(fontsize=8, loc="upper left")
        a0.set_title("F003 前（舊接觸）" if not f else "F003（鬆爪前清除反向舊點）")
        a1 = ax[1, j]
        a1.plot(t, r["stroke"], color="k", label="指行程 s [mm]（0＝全開）")
        a1.set_ylabel("[mm]")
        a1b = a1.twinx()
        a1b.plot(t, r["eff"], color="#f08c00", lw=1, label="有號驅動器出力 [N]（＋閉合）")
        a1b.plot(t, r["fL"], color="#2b8a3e", lw=0.8, label="左指墊力 [N]")
        a1b.plot(t, r["fR"], color="#5f3dc4", lw=0.8, label="右指墊力 [N]")
        a1b.set_ylabel("[N]")
        h1, l1 = a1.get_legend_handles_labels()
        h2, l2 = a1b.get_legend_handles_labels()
        a1.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
        q = np.degrees(np.array(r["q"]))
        qd = np.degrees(np.array(r["qd"]))
        tau = np.array(r["tau"])
        for k in range(6):
            ax[2, j].plot(t, qd[:, k], lw=1, label=f"J{k + 1}")
            ax[3, j].plot(t, tau[:, k], lw=1)
        ax[2, j].set_ylabel("關節速度 [deg/s]")
        ax[2, j].legend(ncol=6, fontsize=7)
        ax2b = ax[2, j].twinx()
        ax2b.plot(t, q[:, 5], color="k", ls="--", lw=0.8)
        ax2b.set_ylabel("J6 角 [deg]（虛線）")
        ax[3, j].set_ylabel("力矩 [N·m]")
        ax[3, j].set_xlabel("時間 [s]")
        a3b = ax[3, j].twinx()
        a3b.plot(t, np.degrees(np.array(r["err"])), color="k", lw=0.8, ls=":")
        a3b.set_ylabel("max|q_cmd − q| [deg]（點線）")
    fig.suptitle("T208d 推移 seed 51：取藍柱 → 料箱 A 鬆爪（左：F003 前；右：F003）", fontsize=12)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_seed51_curves.png", dpi=110)
    plt.close(fig)
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1, default=float))
    print("frames", len(frames), len(partA), len(partB), len(partC), json.dumps(demo, default=float)[:1500])
    _ = tC


# ====================================================================== 圖表
def plots():
    D = json.loads((DATA / f"{TAG}.json").read_text())
    import sys

    sys.path.insert(0, "scripts")
    from f003_report import BENCH_CACHE, DPSI, KINDS

    rows = json.loads(Path(BENCH_CACHE).read_text())["rows"]
    off = [r for r in rows if not r["fix"]]
    on = [r for r in rows if r["fix"]]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    xs = sorted(set(DPSI))
    segs = [[d for d in xs if d < 0], [d for d in xs if d >= 0]]  # 負/正轉向分段畫（中間沒有取樣）

    def seg_plot(a, f, fmt, label=None, color=None):
        for i, sg in enumerate(segs):
            a.plot(sg, [f(d) for d in sg], fmt, label=label if i == 1 else None, color=color)

    colors = dict(zip(KINDS, ("#1c7ed6", "#f08c00", "#2b8a3e", "#e03131")))
    for kind in KINDS:
        seg_plot(ax[0], lambda d, kind=kind: np.mean([r["locked"] for r in off if r["kind"] == kind
                                                      and r["dpsi_deg"] == d]), "o-", label=kind,
                 color=colors[kind])
    ax[0].axvline(90, color="k", ls=":", lw=0.8)
    ax[0].axvline(-90, color="k", ls=":", lw=0.8)
    ax[0].set_xlabel("持物淨轉角 Δψ [deg]")
    ax[0].set_ylabel("鎖死比例（舊接觸；每點 12 試驗）")
    ax[0].set_title("A. 鎖死 vs Δψ（修正後 0/{}）".format(len(on)))
    ax[0].legend(fontsize=8)
    for kind in KINDS:
        seg_plot(ax[1], lambda d, kind=kind: max(r["obj_dxy_mm"] for r in off if r["kind"] == kind
                                                 and r["dpsi_deg"] == d and r["z_rel_mm"] <= 0
                                                 and not r["locked"]), "o-", label=f"{kind} 舊",
                 color=colors[kind])
    seg_plot(ax[1], lambda d: max(r["obj_dxy_mm"] for r in on if r["dpsi_deg"] == d and r["z_rel_mm"] <= 0),
             "^--", label="全部 新（修正）", color="k")
    ax[1].set_yscale("symlog", linthresh=0.5)
    ax[1].set_xlabel("持物淨轉角 Δψ [deg]")
    ax[1].set_ylabel("張開期間物件水平位移最大值 [mm]（台面/下壓，未鎖死）")
    ax[1].set_title("B. 拖走（放置誤差）vs Δψ")
    ax[1].legend(fontsize=7, ncol=2)
    cen = D["cell"]["census"]["rows"]
    bx = [r["dpsi_deg"] for r in off]
    by = [r["max_angle_deg"] for r in off]
    ax[2].scatter(np.abs(bx), by, s=10, alpha=0.4, label="受控試驗（舊）")
    cx = [abs(c["dpsi"]) for c in cen if c["dpsi"] is not None]
    cy = [c["max_angle"] for c in cen if c["dpsi"] is not None]
    cs = [c["n_stale"] > 0 for c in cen if c["dpsi"] is not None]
    ax[2].scatter(np.array(cx)[~np.array(cs, bool)], np.array(cy)[~np.array(cs, bool)], s=18, marker="x",
                  color="#2b8a3e", label="工作站鬆爪（無反向點）")
    ax[2].scatter(np.array(cx)[np.array(cs, bool)], np.array(cy)[np.array(cs, bool)], s=40, marker="*",
                  color="#e03131", label="工作站鬆爪（有反向點→清除）")
    ax[2].plot([0, 180], [0, 180], "k:", lw=0.8)
    ax[2].axhline(90, color="k", ls="--", lw=0.8)
    ax[2].set_xlabel("|Δψ| [deg]")
    ax[2].set_ylabel("指墊內面接觸最大法向夾角 [deg]")
    ax[2].set_title("C. 舊點法向夾角 ≤ |Δψ|（過期法向不隨轉動更新）")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_bench.png", dpi=110)
    plt.close(fig)
    print("plots ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
