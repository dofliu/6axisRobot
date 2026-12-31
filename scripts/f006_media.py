"""F006 圖表與動畫：俯視相機合併判別與分割（舊偵測 vs F006）。

1. `--anim`：兩個迴歸案例，各跑 F006 關（seg_fix=False, contact_fix=False＝F005 預設）與開，整回合照常模擬（不加地面，與評估相同），
   渲染「手臂視角｜相機影像＋偵測輪廓」：
   * T304 P7 s61（F005 唯一變差回合：藍柱被推到綠柱旁 2.09 mm → 合併 → pretouch_blocked）：6 s 到結束；
   * T305b λ_f = 20 seed 1（F004 迴歸案例：紅#75 被輸送帶帶到藍#68 旁 2.43 mm）：150–240 s。
   → docs/media/<TAG>.mp4/.gif、`_key_*.png`（合併當下相機偵測對照、終態）、`_joint_curves.png`（P7 F006 臂）；
   紀錄 data/<TAG>_demo.json（含與評估快取的完工時間比對）。
2. `--gallery`：受控試驗台 6 個代表情境的相機偵測對照（舊/新）→ `_gallery.png`。
3. `--plots`：讀 data/<TAG>.json 畫受控掃描（合併率、找到率 vs 間隙）、位置誤差、回合普查。

用法：PYTHONPATH=.:scripts python3 scripts/f006_media.py --anim --gallery --plots
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402
from f001_media import FONT, _label, _title  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

TAG = "2026-12-10_F006"
MEDIA = Path("docs/media")
DATA = Path("data")
SIZE = (400, 300)
CAM_PX = 300
MODE_EN = {False: "OLD camera (F005)", True: "F006: merge split"}
MODE = {False: "舊偵測（F005）", True: "F006 分割"}
CLS_RGB = {"red": (255, 90, 90), "blue": (90, 150, 255), "green": (90, 220, 120)}


# ====================================================================== 相機影像＋偵測輪廓
def _project(cam, pts3):
    PV = np.array(cam.proj).reshape(4, 4).T @ np.array(cam.view).reshape(4, 4).T
    X = np.c_[np.asarray(pts3, float), np.ones(len(pts3))] @ PV.T
    ndc = X[:, :3] / X[:, 3:4]
    n = cam.size
    return np.c_[(ndc[:, 0] + 1) * n / 2 - 0.5, (1 - ndc[:, 1]) * n / 2 - 0.5]


def overlay(cam, rgb, dets, head: str, sub: str = "", size: int = CAM_PX) -> np.ndarray:
    """相機 RGB（裁到 ROI）上畫偵測輪廓：一致零件＝類別色實線、不一致＝灰、未知障礙＝橘。"""
    from sixaxis import scene as S

    x0, x1, y0, y1 = cam.roi
    box = _project(cam, [(x0, y0, S.BENCH_TOP), (x1, y0, S.BENCH_TOP), (x1, y1, S.BENCH_TOP), (x0, y1, S.BENCH_TOP)])
    u0, v0 = np.floor(box.min(axis=0)).astype(int) - 4
    u1, v1 = np.ceil(box.max(axis=0)).astype(int) + 4
    u0, v0 = max(u0, 0), max(v0, 0)
    im = Image.fromarray(np.asarray(rgb, np.uint8)[v0:v1, u0:u1].copy())
    d = ImageDraw.Draw(im)
    for k, det in enumerate(dets):
        P = np.asarray(det.poly)
        uv = _project(cam, np.c_[P, np.full(len(P), S.BENCH_TOP + det.height)]) - [u0, v0]
        if det.source == "unknown":
            col, w = (255, 160, 40), 2
        elif not det.consistent:
            col, w = (170, 170, 170), 2
        else:
            col, w = CLS_RGB.get(det.cls, (255, 255, 255)), 3
        d.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=col, width=w)
        c = uv.mean(axis=0)
        tag = "?" if det.source == "unknown" else det.cls[0].upper()
        d.text((c[0] - 4, c[1] - 7), f"{tag}{k + 1}", fill=(255, 255, 255), font=FONT)
    W, H = im.size
    sc = size / max(W, H)
    im = im.resize((max(1, int(W * sc)), max(1, int(H * sc))), Image.LANCZOS)
    out = Image.new("RGB", (SIZE[0], SIZE[1]), (14, 16, 22))
    out.paste(im, ((SIZE[0] - im.width) // 2, 24 + max(0, (SIZE[1] - 24 - im.height) // 2)))
    return _label(np.asarray(out), head, sub)


# ====================================================================== 動畫
CASES = {
    "p7": {"title": "T304 P7 seed 61 (move nth 1)", "win": (6.0, None), "dt": 0.4,
           "view": {"target": (0.47, 0.03, 0.12), "eye": (0.80, -0.15, 0.55), "fov": 50}},
    "shift": {"title": "T305b rate 20/h seed 1 (belt)", "win": (150.0, 240.0), "dt": 0.4,
              "view": {"target": (0.46, 0.46, 0.12), "eye": (0.72, 0.74, 0.48), "fov": 45}},
}


def episode(a):
    case, f6 = a
    spec = CASES[case]
    if case == "p7":
        from sixaxis.guard import CellFault, GuardConfig
        from sixaxis.ordercell import OrderCell
        from sixaxis.taskcell import CellConfig

        cfg = CellConfig(policy="bt", seed=61, T_m=15.0, n_tray=3, t_limit=600.0, low_release=True, pretouch=True,
                         release_fix=True, ban_fix=True, seg_fix=f6, contact_fix=False)
        cell = OrderCell(ccfg=cfg, gcfg=GuardConfig(guard=True, recount=True, jam_detect=True),
                         inject=(CellFault("move", nth=1),), program="Sort all objects while machining 4 parts",
                         inject_static=True)
    else:
        from sixaxis.shift import ShiftConfig
        from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

        cell = ShiftFaultCell(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=spec["win"][1], ban_fix=True, seg_fix=f6, contact_fix=False, deadlock_fix=False),
                              fcfg=FaultConfig(rate_h=20.0))
    s = cell.s
    cam = cell.cam
    det0 = cam.detect
    last = {"img": None, "t": None, "caps": []}

    def detect(cid, robot_id=None, min_px=150, out=None):
        o = {} if out is None else out
        dets = det0(cid, robot_id, min_px, o)
        if o.get("occluded_px", 0) <= 50:
            last["img"] = overlay(cam, o["rgb"], dets, MODE_EN[f6], f"cam t={cell.t:5.1f}s  {len(dets)} det")
            last["caps"].append({"t": float(cell.t), "dets": [(d.cls, d.source, bool(d.consistent),
                                                               round(float(d.xy[0]), 4), round(float(d.xy[1]), 4))
                                                              for d in dets], "frame": last["img"]})
        return dets

    cam.detect = detect
    frames, rec = [], {k: [] for k in ("t", "q", "qd", "tau", "err")}
    S_ = {"last": -1.0, "k": 0, "tau": [0.0] * 6}
    ot = s._arm_torque

    def tau_rec():
        tau = ot()
        S_["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec
    pre0 = s.wc.pre_step
    t_lo, t_hi = spec["win"]

    def pre():
        pre0()
        S_["k"] += 1
        if S_["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(S_["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
            rec["t"].append(s.t)
        if s.t >= t_lo and (t_hi is None or s.t <= t_hi) and s.t - S_["last"] >= spec["dt"] - 1e-9:
            S_["last"] = s.t
            v = s.sim.render(size=SIZE, yaw=0, **spec["view"])
            op = [o["why"] for o in getattr(cell, "operator", [])]
            sub = f"t = {s.t:5.1f} s" + (f"  operator: {op[-1]}" if op else "")
            right = last["img"] if last["img"] is not None else np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            frames.append(np.hstack([_label(v, MODE_EN[f6], sub, (255, 200, 90) if op else (150, 190, 255)),
                                     right]))

    s.wc.pre_step = pre
    m = cell.run()
    final = s.sim.render(size=(560, 420), yaw=0, **spec["view"])
    cell.close()
    if case == "p7":
        ev = DATA / "f006_runs" / f"t304_P7_s61_n1_f{int(f6)}.json"
        out = {"outcome": m["outcome"], "makespan": m["makespan"], "operator": [o["why"] for o in m["operator"]],
               "alarms": [x["kind"] for x in m["alarms"]]}
        if ev.exists():
            e = json.loads(ev.read_text())
            out["same_as_eval"] = e["makespan"] == m["makespan"] and e["outcome"] == m["outcome"]
    else:
        out = {"finished": m["finished"], "sorted": m["sorted"], "operator": [o["why"] for o in m["operator"]],
               "alarms": [(x["kind"], round(x["t"], 2)) for x in m["alarms"]]}
    caps = [{k: v for k, v in c.items() if k != "frame"} for c in last["caps"]]
    return frames, final, out, rec, [(c["t"], c["frame"]) for c in last["caps"]], caps


def _pair(a, b, head):
    n = max(len(a), len(b))
    return [np.vstack([head, np.vstack([a[min(i, len(a) - 1)], b[min(i, len(b) - 1)]])]) for i in range(n)]


def _cap_at(caps, t):
    """t 之前最後一張相機影像。"""
    sel = [c for c in caps if c[0] <= t + 1e-6]
    return sel[-1][1] if sel else caps[0][1]


def animate():
    MEDIA.mkdir(exist_ok=True, parents=True)
    jobs = [(c, f6) for c in CASES for f6 in (False, True)]
    with Pool(4) as p:
        res = dict(zip(jobs, p.map(episode, jobs), strict=True))
    W = 2 * SIZE[0]
    parts, demo = [], {}
    # 推移後第一張未遮擋影像：P7 s61 推移 8.06 s（8.46 s 那張手臂遮擋、丟棄重拍）、班次首次合併 154.8 s
    merge_t = {"p7": 9.5, "shift": 160.0}
    for case in CASES:
        o, n = res[(case, False)], res[(case, True)]
        oo = o[2].get("outcome", f"finished {o[2].get('finished')}")
        nn = n[2].get("outcome", f"finished {n[2].get('finished')}")
        head = _title(f"{CASES[case]['title']}: top = OLD camera -> {oo}   |   bottom = F006 -> {nn}", W)
        part = _pair(o[0], n[0], head)
        parts.append(part)
        t = merge_t[case]
        key = np.hstack([_cap_at(o[4], t), _cap_at(n[4], t)])
        Image.fromarray(np.vstack([_title(f"{CASES[case]['title']}: camera at t ~ {t:.0f} s  (left OLD, right "
                                          "F006)", key.shape[1]), key])).save(MEDIA / f"{TAG}_key_{case}_camera.png",
                                                                               optimize=True)
        Image.fromarray(np.hstack([o[1], n[1]])).save(MEDIA / f"{TAG}_key_{case}_end.png", optimize=True)
        for f6 in (False, True):
            demo[f"{case}_{'new' if f6 else 'old'}"] = {**res[(case, f6)][2], "captures": res[(case, f6)][5]}
    frames = parts[0] + [parts[0][-1]] * 10 + parts[1] + [parts[1][-1]] * 10
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    h, w = frames[0].shape[:2]
    gif = [Image.fromarray(x).resize((w // 2, h // 2), Image.LANCZOS) for x in frames[::6]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=400, loop=0, optimize=True)

    r = res[("p7", True)][3]
    t = np.array(r["t"])
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    q, qd, tau = np.array(r["q"]), np.array(r["qd"]), np.array(r["tau"])
    for k in range(6):
        ax[0].plot(t, np.degrees(q[:, k]), lw=1, label=f"J{k + 1}")
        ax[1].plot(t, np.degrees(qd[:, k]), lw=1)
        ax[2].plot(t, tau[:, k], lw=1)
    ax[3].plot(t, np.degrees(np.array(r["err"])), color="k", lw=0.8)
    ax[0].legend(ncol=6, fontsize=8)
    for a, lab in zip(ax, ("關節角 [deg]", "關節速度 [deg/s]", "力矩 [N·m]", "max|q_cmd − q| [deg]"), strict=True):
        a.set_ylabel(lab)
        a.axvline(8.46, color="#f08c00", lw=0.8, ls="--")
    ax[3].set_xlabel("模擬時間 [s]（橘虛線＝推移後兩件相距 2.09 mm、相機首次合併）")
    fig.suptitle("F006 臂 T304 P7 seed 61：關節角/速度/力矩/追蹤誤差（整回合）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1, default=float))
    print("frames", len(frames), {k: {k2: v2 for k2, v2 in v.items() if k2 != "captures"} for k, v in demo.items()})


# ====================================================================== 受控情境圖庫
GALLERY = [
    ("bench", ("red", 0.3), ("blue", -0.4), 0.8, 0.0005, (0.44, 0.02), "red cube 0.5 mm from blue block"),
    ("bench", ("green", 0.0), ("blue", 0.4), 2.6, 0.002, (0.46, 0.02), "blue 2 mm from green (T304 P7 s61)"),
    ("belt", ("blue", 0.1), ("red", -0.2), 0.1, 0.0024, (0.44, 0.45), "belt: red 2.4 mm from blue (T305b)"),
    ("bench", ("blue", 0.3), ("blue", -0.4), 0.6, 0.0005, (0.46, 0.01), "two blue blocks 0.5 mm"),
    ("bench", ("green", 0.0), ("green", 0.0), 0.2, 0.0, (0.45, 0.02), "two green cylinders touching"),
    ("bench", None, None, 0.0, 0.001, (0.44, 0.02), "cylinder lying next to blue block"),
]


def gallery():
    import pybullet as pb

    from sixaxis.segment import PairBench, pair_offset

    B = PairBench()
    tiles = []
    rows = []
    for cam, A, Bp, phi, gap, c, lab in GALLERY:
        B.clear()
        if A is None:
            qc = pb.getQuaternionFromEuler((np.pi / 2, 0, 0.0))
            B.place("green", c, 0.0, quat=qc, z=0.125)
            B.place("blue", (c[0] + 0.046, c[1]), 0.0)
        else:
            r = pair_offset(A[0], A[1], Bp[0], Bp[1], phi, gap)
            B.place(A[0], c, A[1])
            B.place(Bp[0], (c[0] + r * np.cos(phi), c[1] + r * np.sin(phi)), Bp[1])
        C = B.cams[cam]
        img = C.capture(B.s.cid)
        o0, o1 = {}, {}
        old = C.detect_image(*img, None, 150, o0, segment=False)
        new = C.detect_image(*img, None, 150, o1, segment=True)
        tiles.append(np.hstack([overlay(C, img[0], old, f"OLD: {len(old)} det", lab[:30]),
                                overlay(C, img[0], new, f"F006: {len(new)} det",
                                        "+".join(sorted({d.source for d in new})))]))
        rows.append({"case": lab, "old": [(d.cls, d.source, bool(d.consistent)) for d in old],
                     "new": [(d.cls, d.source, bool(d.consistent)) for d in new],
                     "flags": o1.get("segment")})
    B.close()
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    head = _title("F006 controlled cases: camera image with detections (left OLD, right F006; "
                  "?=unknown obstacle, grey=inconsistent)", grid.shape[1])
    Image.fromarray(np.vstack([head, grid])).save(MEDIA / f"{TAG}_gallery.png", optimize=True)
    (DATA / f"{TAG}_gallery.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    print("gallery", [(r["case"], len(r["old"]), len(r["new"])) for r in rows])


# ====================================================================== 圖表
def plots():
    D = json.loads((DATA / f"{TAG}.json").read_text())
    C = D["control"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for cam, col in (("bench", "#1971c2"), ("belt", "#7048e8")):
        T = [r for r in C["pairs"] if r["cam"] == cam]
        g = [r["gap_mm"] for r in T]
        ax[0].plot(g, [100 * r["merged"] / r["n"] for r in T], "o-", color=col,
                   label=f"{'取料區' if cam == 'bench' else '輸送帶末端'}相機（每點 {T[0]['n']} 組）")
        fo = [100 * r["old_found"] / r["parts"] if r["parts"] else np.nan for r in T]
        fn = [100 * r["new_found"] / r["parts"] if r["parts"] else np.nan for r in T]
        ax[1].plot(g, fo, "x--", color=col, label=f"舊（{cam}）")
        ax[1].plot(g, fn, "o-", color=col, label=f"F006（{cam}）")
    ax[0].set_xlabel("兩件俯視輪廓間隙 [mm]")
    ax[0].set_ylabel("合併率 [%]（舊偵測兩件同一連通區）")
    ax[0].legend(fontsize=8)
    ax[0].set_title("受控：合併率 vs 間隙（9 種類別序對 × 5 位姿）")
    ax[1].set_xlabel("兩件俯視輪廓間隙 [mm]")
    ax[1].set_ylabel("合併影像中零件被找到的比例 [%]")
    ax[1].set_ylim(-3, 103)
    ax[1].legend(fontsize=8)
    ax[1].set_title("找到＝類別相符、一致、位置誤差 ≤ 5 mm")
    err = C["pairs_total"]["err_mm"]
    ax[2].hist(err, bins=np.linspace(0, max(5.0, max(err) if err else 1), 26), color="#495057")
    ax[2].set_xlabel("分割後零件位置誤差 [mm]（頂面質心 vs 真值中心）")
    ax[2].set_ylabel("零件數")
    ax[2].set_title(f"合併影像中被找到的 {len(err)} 件：中位 {np.median(err):.2f} mm、最大 {max(err):.2f} mm")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_control.png", dpi=110)
    plt.close(fig)

    if "cells" in D:
        X = D["cells"]
        cen = X["census"]
        fig, ax = plt.subplots(1, 3, figsize=(19, 4.6))
        labs = ["舊偵測找到", "F006 找到", "F006 覆蓋（找到或障礙）"]
        vals = [cen["old_found"], cen["new_found"], cen["new_covered"]]
        ax[0].bar(range(3), [100 * v / max(cen["parts"], 1) for v in vals], color=["#adb5bd", "#1971c2", "#74c0fc"])
        for i, v in enumerate(vals):
            ax[0].text(i, 2, f"{v}/{cen['parts']}", ha="center")
        ax[0].set_xticks(range(3), labs)
        ax[0].set_ylabel("%")
        ax[0].set_title(f"回合普查：{cen['merged_comps']} 個真值合併連通區中的零件（{cen['captures']} 張影像）")
        rows = [r for r in X["rows"] if "f005_success" in r]
        groups = [("T208d", [r for r in rows if r["kind"] == "t208d"]), ("T304", [r for r in rows if r["kind"] == "t304"])]
        for i, (lab, sel) in enumerate(groups):
            a = sum(r["f005_success"] for r in sel)
            b = sum(r["success"] for r in sel)
            ax[1].bar(i - 0.18, 100 * a / len(sel), 0.36, color="#adb5bd", label="F005（舊偵測）" if i == 0 else None)
            ax[1].bar(i + 0.18, 100 * b / len(sel), 0.36, color="#1971c2", label="F006" if i == 0 else None)
            ax[1].text(i - 0.18, 3, f"{a}/{len(sel)}", ha="center", fontsize=8)
            ax[1].text(i + 0.18, 3, f"{b}/{len(sel)}", ha="center", color="w", fontsize=8)
        ax[1].set_xticks(range(len(groups)), [g[0] for g in groups])
        ax[1].set_ylim(0, 105)
        ax[1].set_ylabel("成功率 [%]")
        ax[1].legend(fontsize=8)
        ax[1].set_title("同一組推移回合（F005 的 80 回合）")
        g = [x for x in cen["gaps_mm"] if x is not None]
        ax[2].hist(g, bins=np.arange(-1, 7, 0.5), color="#f08c00", label=f"回合普查（{len(g)} 個合併連通區）")
        ax[2].set_xlabel("合併的兩件俯視輪廓間隙 [mm]（解析）")
        ax[2].set_ylabel("連通區數")
        ax[2].set_title("回合中合併發生時的間隙（遮擋影像不計）")
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(MEDIA / f"{TAG}_census.png", dpi=110)
        plt.close(fig)
    print("plots done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.gallery:
        gallery()
    if a.plots:
        plots()
