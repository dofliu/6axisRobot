"""F001 圖表與動畫：置中檢查失敗時「搬運高度張爪」（舊）vs「下降到台面上方 3 mm 再張爪」（新）。

1. `--anim`：
   A. 控制情境（同 tests/test_f001.py）：紅方塊繞夾爪閉合軸傾斜 25°（固定約束撐住，抬升時解除）→ 夾穩但置中失敗；
      舊/新各跑一次，近景兩視角並排；同時記錄關節角/速度/力矩/追蹤誤差。
   B. 實際故障回合（data/2026-12-08_F001.json 中舊/新結果不同的一例）：整回合照常模擬（不加地面，與評估逐位元相同），
      只在置中失敗前後的時間窗渲染。
   → docs/media/2026-12-08_F001.mp4/.gif、關鍵畫面 PNG、關節曲線。
2. `--plots`：讀 data/2026-12-08_F001.json 畫配對結果與張爪高度/重拍狀態。

用法：PYTHONPATH=. python3 scripts/f001_media.py --anim --plots [--case t208d:move:4]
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
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

TAG = "2026-12-08_F001"
MEDIA = Path("docs/media")
DATA = Path("data")
SIZE = (400, 300)
OUT_COL = {"success": "#2b8a3e", "escalated": "#f08c00", "halted": "#868e96", "silent": "#e03131"}
MODE = {False: "舊：搬運高度張爪", True: "新：下降到 3 mm 再張爪"}
MODE_EN = {False: "OLD: open at transport height", True: "NEW: lower to 3 mm, then open"}


def _font(sz):
    for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            continue
    return ImageFont.load_default()


FONT, FS = _font(14), _font(12)


def _views(s, xy, size=SIZE):
    x, y = xy
    v0 = s.sim.render(target=(x, y, 0.17), eye=(x + 0.36, y + 0.46, 0.42), size=size, fov=50, yaw=40)
    v1 = s.sim.render(target=(x, y, 0.17), eye=(x + 0.60, y - 0.04, 0.20), size=size, fov=40, yaw=0)
    return v0, v1


def _label(img, left, right="", col=(150, 190, 255)):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 24], fill=(20, 24, 32))
    d.text((8, 3), left, fill=(235, 238, 242), font=FONT)
    if right:
        d.text((im.width - 8 - d.textlength(right, font=FONT), 3), right, fill=col, font=FONT)
    return np.asarray(im)


def _title(text, width, h=30, col=(255, 220, 120)):
    im = Image.new("RGB", (width, h), (14, 16, 22))
    d = ImageDraw.Draw(im)
    d.text((10, 6), text, fill=col, font=FONT)
    return np.asarray(im)


def _state_text(cell):
    r = cell.pick_release[-1] if cell.pick_release else None
    if r is None:
        return "", (150, 190, 255)
    if r["mode"] == "low":
        return f"FAIL tilt {r['tilt_deg']:.0f}° → lowered, open at {r.get('gap_mm', 0):.1f} mm", (120, 220, 140)
    if not r["grip_ok"]:
        return "grip MISS → open in place", (255, 200, 90)
    return f"FAIL tilt {r['tilt_deg']:.0f}° → open at {r['z_low_mm']:.0f} mm", (255, 120, 120)


# ====================================================================== A. 控制情境
def controlled(low: bool):
    import pybullet as pb
    from scipy.spatial.transform import Rotation as Rot

    from sixaxis import scene as S
    from sixaxis.robot import rotz
    from sixaxis.sorting import CLASSES, grasp_candidates
    from sixaxis.taskcell import CellConfig, TaskCell, lowest_offset

    c = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0, low_release=low, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False))
    s = c.s
    bb: dict = {}
    c.observe(bb)
    det = next(d for d in bb["dets"] if d.cls == "red")
    it = c._item(bb, det)
    g = grasp_candidates(det, [(o.poly, o.top) for o in c.dets if o is not det])[0]
    cid = s.cid
    pos, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
    R0 = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
    Rt = Rot.from_rotvec(np.radians(25.0) * rotz(g.psi)[:, 1]).as_matrix() @ R0
    zc = S.BENCH_TOP + lowest_offset(CLASSES["red"].spec, Rt) + 0.001
    qt = Rot.from_matrix(Rt).as_quat()
    pb.resetBasePositionAndOrientation(it.body, [pos[0], pos[1], zc], qt, physicsClientId=cid)
    cons = pb.createConstraint(it.body, -1, -1, -1, pb.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [pos[0], pos[1], zc],
                               childFrameOrientation=qt, physicsClientId=cid)
    orig = c._lin_z

    def lin_z(z, tag):
        if tag == "lift":
            pb.removeConstraint(cons, physicsClientId=cid)
        return orig(z, tag)

    c._lin_z = lin_z
    frames, rec = [], {"t": [], "q": [], "qd": [], "tau": [], "err": [], "z_obj": [], "z_tcp": [], "stroke": []}
    st = {"last": -1.0, "k": 0, "tau": [0.0] * 6}
    ot = s._arm_torque

    def tau_rec():
        tau = ot()
        st["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec
    xy = (pos[0], pos[1])

    def grab():
        v0, v1 = _views(s, xy)
        txt, col = _state_text(c)
        frames.append(np.hstack([_label(v0, MODE_EN[low], f"t = {s.t - t0:4.1f} s"), _label(v1, txt[:46], "", col)]))

    pre0 = s.wc.pre_step

    def pre():
        pre0()
        st["k"] += 1
        if st["k"] % 5 == 0:
            qq, qd = s.sim.get_state()
            rec["t"].append(s.t - t0)
            rec["q"].append(qq.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(st["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - qq))))
            rec["z_obj"].append(pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)[0][2])
            rec["z_tcp"].append(float(c.tcp()[2]))
            rec["stroke"].append(float(np.mean(s.g.finger_pos())))
        if s.t - st["last"] >= 0.1 - 1e-9:
            st["last"] = s.t
            grab()

    t0 = s.t
    s.wc.pre_step = pre
    ok, _ = c._pick_bench(det, it)
    s.wait(1.5)
    s.wc.pre_step = pre0
    p2, q2 = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
    R2 = np.array(pb.getMatrixFromQuaternion(q2)).reshape(3, 3)
    out = {"low": low, "ok": ok, "rec": c.pick_release[-1], "final_tilt_deg":
           float(np.degrees(np.arccos(np.clip(R2[2, 2], -1, 1)))),
           "final_shift_mm": float(np.hypot(p2[0] - pos[0], p2[1] - pos[1]) * 1e3), "final_z": p2[2]}
    final = np.hstack(_views(s, xy, (560, 420)))
    c.close()
    return frames, rec, out, final


# ====================================================================== B. 實際故障回合
def real_case(case: dict, low: bool, window: tuple, xy: tuple):
    """case：{"kind","name","seed","nth"}。整回合模擬，只在 window=(t_a, t_b) 內每 0.1 s 渲染。"""
    from sixaxis.guard import CellFault, GuardCell, GuardConfig
    from sixaxis.taskcell import CellConfig

    if case["kind"] == "t304":
        from sixaxis.ordercell import OrderCell

        progs = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}
        cell = OrderCell(ccfg=CellConfig(policy="bt", seed=case["seed"], T_m=15.0, n_tray=3, t_limit=600.0,
                                         low_release=low, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False),
                         gcfg=GuardConfig(guard=True, recount=low, jam_detect=False), inject=(CellFault("move", nth=case["nth"]),),
                         program=progs[case["name"]], inject_static=False)
    else:
        from sixaxis.guard import scenarios

        cell = GuardCell(ccfg=CellConfig(policy="bt", seed=case["seed"], T_m=15.0, t_limit=300.0, low_release=low,
                                         pretouch=False, release_fix=False, seg_fix=False, contact_fix=False),
                         gcfg=GuardConfig(guard=True, recount=low, jam_detect=False), inject=tuple(scenarios(case["seed"])["move"]),
                         inject_static=False)
    s = cell.s
    frames, times = [], []
    st = {"last": -1.0, "xy": tuple(xy)}
    pre0 = s.wc.pre_step

    def grab():
        v0, v1 = _views(s, st["xy"])
        txt, col = _state_text(cell)
        frames.append(np.hstack([_label(v0, MODE_EN[low], f"t = {s.t:5.1f} s"), _label(v1, txt[:46], "", col)]))
        times.append(s.t)

    def pre():
        pre0()
        if window[0] <= s.t <= window[1] and s.t - st["last"] >= 0.1 - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
    m = cell.run()
    end_xy = st["xy"]
    final = np.hstack(_views(s, end_xy, (560, 420)))
    cell.close()
    return frames, times, m, final


# ====================================================================== 動畫
def animate(case_key: str | None):
    MEDIA.mkdir(exist_ok=True, parents=True)
    demo = {"controlled": {}, "case": None}
    W = 2 * SIZE[0]
    clips = {}
    for low in (False, True):
        fr, rec, out, final = controlled(low)
        clips[low] = (fr, rec, final)
        demo["controlled"][str(low)] = out
    n = max(len(clips[False][0]), len(clips[True][0]))
    partA = []
    head = _title("A. Controlled: red cube held 25° tilted → centering check fails.  Left two views: OLD  |  right two views: NEW", 2 * W)
    for i in range(n):
        a = clips[False][0][min(i, len(clips[False][0]) - 1)]
        b = clips[True][0][min(i, len(clips[True][0]) - 1)]
        partA.append(np.vstack([head, np.hstack([a, b])]))
    # 關鍵畫面：張爪瞬間
    for low in (False, True):
        fr, rec, final = clips[low]
        Image.fromarray(final).save(MEDIA / f"{TAG}_key_ctrl_{'new' if low else 'old'}.png", optimize=True)
    # 關節曲線
    fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex="col")
    for j, low in enumerate((False, True)):
        rec = clips[low][1]
        t = np.array(rec["t"])
        ax[0, j].plot(t, np.array(rec["z_tcp"]) * 1e3, label="TCP z")
        ax[0, j].plot(t, np.array(rec["z_obj"]) * 1e3, label="物件中心 z")
        ax[0, j].axhline(100, color="k", lw=0.8, ls=":")
        ax[0, j].set_ylabel("高度 [mm]（台面 100）")
        ax2 = ax[0, j].twinx()
        ax2.plot(t, np.array(rec["stroke"]) * 1e3, color="#868e96", lw=1, ls="--", label="指行程")
        ax2.set_ylabel("指行程 [mm]")
        ax[0, j].legend(loc="upper right", fontsize=8)
        ax[0, j].set_title(MODE[low])
        q = np.array(rec["q"])
        qd = np.array(rec["qd"])
        for k in range(6):
            ax[1, j].plot(t, np.degrees(qd[:, k]), lw=1, label=f"J{k + 1}")
        ax[1, j].set_ylabel("關節速度 [deg/s]")
        ax[1, j].legend(ncol=6, fontsize=7)
        tau = np.array(rec["tau"])
        for k in range(6):
            ax[2, j].plot(t, tau[:, k], lw=1)
        ax[2, j].set_ylabel("力矩 [N·m]")
        ax[2, j].set_xlabel("時間 [s]（_pick_bench 開始起算）")
        axe = ax[2, j].twinx()
        axe.plot(t, np.degrees(np.array(rec["err"])), color="k", lw=0.8, ls=":")
        axe.set_ylabel("max|q_cmd − q| [deg]")
        demo["controlled"][str(low)]["q_range_deg"] = np.degrees(np.ptp(q, axis=0)).round(2).tolist()
    fig.suptitle("F001 控制情境：紅方塊傾斜 25° 夾持 → 置中檢查失敗後的處置（物件高度、指行程、關節速度/力矩/追蹤誤差）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)

    # B. 實際故障回合
    partB = []
    D = json.loads((DATA / f"{TAG}.json").read_text())
    res = D["results"]
    if case_key:
        kind, name, seed = case_key.split(":")
        pick = [r for r in res if r["kind"] == kind and r["name"] == name and r["seed"] == int(seed)]
    else:
        pick = []
        by = {}
        for r in res:
            if r["kind"] != "nominal":
                by.setdefault((r["kind"], r["name"], r["seed"]), {})[r["low_release"]] = r
        for k, v in sorted(by.items()):
            if v[False]["outcome"] != v[True]["outcome"] and any(x["grip_ok"] for x in v[True]["pick_release"]):
                pick = [v[False], v[True]]
                break
    if pick:
        a0 = next(r for r in pick if not r["low_release"])
        case = {"kind": a0["kind"], "name": a0["name"], "seed": a0["seed"], "nth": a0.get("nth")}
        ev = [x for r in pick for x in r["pick_release"] if x["grip_ok"]] or [x for r in pick for x in r["pick_release"]]
        ev.sort(key=lambda x: x["t0"])
        t_e = ev[0]["t0"]
        win = (t_e - 4.0, t_e + 9.0)
        runs = {}
        for low in (False, True):
            fr, times, m, final = real_case(case, low, win, ev[0]["xy_grip"])
            runs[low] = (fr, times, m, final)
        demo["case"] = {"case": case, "window": win,
                        "outcome": {str(low): runs[low][2]["outcome"] for low in (False, True)},
                        "operator": {str(low): [o["why"] for o in runs[low][2]["operator"]] for low in (False, True)},
                        "pick_release": {str(low): runs[low][2]["pick_release"] for low in (False, True)}}
        n = max(len(runs[False][0]), len(runs[True][0]))
        lbl = f"{case['kind']} {case['name']} seed {case['seed']}" + (f" nth {case['nth']}" if case.get("nth") else "")
        head = _title(f"B. Fault episode ({lbl}, move fault): left OLD → {runs[False][2]['outcome']} / "
                      f"right NEW → {runs[True][2]['outcome']}", 2 * W)
        for i in range(n):
            a = runs[False][0][min(i, len(runs[False][0]) - 1)]
            b = runs[True][0][min(i, len(runs[True][0]) - 1)]
            partB.append(np.vstack([head, np.hstack([a, b])]))
        for low in (False, True):
            if runs[low][3] is not None:
                Image.fromarray(runs[low][3]).save(MEDIA / f"{TAG}_key_case_{'new' if low else 'old'}.png",
                                                   optimize=True)
        # 置中失敗後 2 s 的並排畫面
        tt = np.array(runs[True][1])
        if len(tt):
            i = int(min(len(partB) - 1, np.searchsorted(tt, t_e + 6.0)))
            Image.fromarray(partB[i]).save(MEDIA / f"{TAG}_key_case_pair.png", optimize=True)
    frames = partA + [partA[-1]] * 10 + partB + ([partB[-1]] * 10 if partB else [])
    Image.fromarray(partA[min(len(partA) - 1, 30)]).save(MEDIA / f"{TAG}_key_ctrl_pair.png", optimize=True)
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((800, 165), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1, default=str))
    print("frames", len(frames), "partA", len(partA), "partB", len(partB))


# ====================================================================== 圖表
def plots():
    import f001_report as R

    S_ = R.summary(DATA / f"{TAG}.json")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    outs = ["success", "escalated", "silent", "halted"]
    for a, kind, ttl in ((ax[0], "t208d", "T208d 推移 seed 1–22（整合版）"), (ax[1], "t304", "T304 move 故障 P1/P7")):
        rows = S_[kind]["rows"]
        for j, key in enumerate(("legacy", "low")):
            cnt = [sum(r[key] == o for r in rows) for o in outs]
            left = 0
            for o, c in zip(outs, cnt, strict=True):
                a.barh(j, c, left=left, color=OUT_COL[o], label=o if j == 0 else None)
                if c:
                    a.text(left + c / 2, j, str(c), ha="center", va="center", color="w", fontsize=10)
                left += c
        a.set_yticks([0, 1], ["舊（搬運高度張爪）", "新（3 mm 張爪）"])
        a.set_title(f"{ttl}\n配對 n = {len(rows)}，逐位元相同 {S_[kind]['identical']}")
        a.set_xlabel("回合數")
        a.legend(fontsize=8, loc="lower right")
    ev = S_["events"]
    a = ax[2]
    for k, col, lab in (("clear", "#e03131", "舊：張爪時最低點高度"), ("low", "#2b8a3e", "新：張爪時最低點高度")):
        h = ev[k]["release_h_mm"]
        tl = ev[k]["tilt_in_hand"]
        a.scatter(tl, h, color=col, label=f"{lab}（n = {len(h)}）", s=40, alpha=0.8)
    a.set_yscale("symlog", linthresh=5)
    a.set_xlabel("抬升後物件傾角 [deg]（> 5° 置中失敗）")
    a.set_ylabel("張爪當下物件最低點離台面 [mm]")
    a.set_title("置中失敗且物件在指間（grip_ok）的事件")
    a.axhline(3, color="k", lw=0.8, ls=":")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_results.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--case", default=None, help="kind:name:seed，例如 t208d:move:4")
    a = ap.parse_args()
    if a.anim:
        animate(a.case)
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
