"""F007 圖表與動畫：抓取幾何死結的偵測與升級（F006 行為 vs F007）。

1. `--anim`：T305b λ_f = 20 seed 1（F004/F006 迴歸案例：紅#75 被推到藍#68 旁、紅件卡在護欄＋擋料板角落），
   F007 關（deadlock_fix=False＝F006）與開各跑 150–330 s（不加地面，與評估相同），渲染
   「手臂視角｜末端相機影像＋偵測輪廓（依閉包狀態著色：ok＝類別色、暫時阻擋＝黃、永久阻擋 R＝紅粗線＋R）」
   （關的那臂同樣以只讀分析標出 R，顯示「看得到卻不升級」）。
   → docs/media/<TAG>.mp4/.gif、`_key_*.png`、`_joint_curves.png`（F007 臂關節角/速度/力矩/誤差），
   紀錄 data/<TAG>_demo.json（含與評估快取的成品數/人員呼叫比對）。
2. `--plots`：讀 data/<TAG>.json：受控相機掃描（並排間隙 → 狀態、靜態角落邊界、一致率）、試驗台時間軸、
   班次 seed 1 累積成品與停機。

用法：PYTHONPATH=.:scripts python3 scripts/f007_media.py --anim --plots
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
from f006_media import _project  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

TAG = "2026-12-10_F007"
MEDIA = Path("docs/media")
DATA = Path("data")
SIZE = (400, 300)
CAM_PX = 300
WIN = (150.0, 330.0)
DT = 0.5
VIEW = {"target": (0.46, 0.46, 0.12), "eye": (0.72, 0.74, 0.48), "fov": 45}
MODE_EN = {False: "F006 (no deadlock check)", True: "F007: deadlock -> escalate"}
CLS_RGB = {"red": (255, 90, 90), "blue": (90, 150, 255), "green": (90, 220, 120)}
ST_RGB = {"temporary": (255, 220, 60), "static": (255, 40, 40), "mutual": (255, 40, 40), "obstacle": (255, 40, 40)}


def overlay(cam, rgb, dets, status: dict, head: str, sub: str = "") -> np.ndarray:
    from sixaxis import scene as S

    x0, x1, y0, y1 = cam.roi
    box = _project(cam, [(x0, y0, S.BENCH_TOP), (x1, y0, S.BENCH_TOP), (x1, y1, S.BENCH_TOP), (x0, y1, S.BENCH_TOP)])
    u0, v0 = np.floor(box.min(axis=0)).astype(int) - 4
    u1, v1 = np.ceil(box.max(axis=0)).astype(int) + 4
    u0, v0 = max(u0, 0), max(v0, 0)
    im = Image.fromarray(np.asarray(rgb, np.uint8)[v0:v1, u0:u1].copy())
    d = ImageDraw.Draw(im)
    for det in dets:
        P = np.asarray(det.poly)
        uv = _project(cam, np.c_[P, np.full(len(P), S.BENCH_TOP + det.height)]) - [u0, v0]
        st = status.get(id(det), "ok")
        if not det.consistent:
            col, w = (170, 170, 170), 2
        elif st == "ok":
            col, w = CLS_RGB.get(det.cls, (255, 255, 255)), 2
        else:
            col, w = ST_RGB[st], 4
        d.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=col, width=w)
        c = uv.mean(axis=0)
        tag = {"temporary": " temp", "static": " static", "mutual": " mutual", "obstacle": " obst"}.get(st, "")
        txt = f"{det.cls[0].upper()}{tag}"
        d.text((c[0] - 4 * len(txt), c[1] - 7), txt, fill=(255, 255, 255), font=FONT)
    W, H = im.size
    sc = CAM_PX / max(W, H)
    im = im.resize((max(1, int(W * sc)), max(1, int(H * sc))), Image.LANCZOS)
    out = Image.new("RGB", (SIZE[0], SIZE[1]), (14, 16, 22))
    out.paste(im, ((SIZE[0] - im.width) // 2, 24 + max(0, (SIZE[1] - 24 - im.height) // 2)))
    return _label(np.asarray(out), head, sub)


def episode(fix: bool):
    from sixaxis.deadlock import analyse
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

    cell = ShiftFaultCell(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=WIN[1], deadlock_fix=fix, contact_fix=False),
                          fcfg=FaultConfig(rate_h=20.0))
    s, cam = cell.s, cell.cam
    det0 = cam.detect
    last = {"img": None, "caps": []}
    obs0 = cell.observe

    def observe(bb):
        obs0(bb)
        # 只讀：兩臂都以同一分析標示狀態（F006 臂不據此行動）
        tg = [d for d, _ in cell._dl_targets(bb)] if "acc" in bb else []
        key = (id(cell.dets), tuple(id(d) for d in tg))
        if last.get("akey") != key:  # 同一張影像＋同一可取集合不重算（與 `_check_deadlock` 相同快取）
            tid = {id(d) for d in tg}
            last["akey"], last["a"], last["keep"] = key, analyse(tg, [d for d in cell.dets if id(d) not in tid],
                                                                 cell._static_fp()), cell.dets
        a = last["a"]
        if last.get("rgb") is not None and last.get("t_img") == cell._t_cam:
            nR = len(a.R)
            last["img"] = overlay(cam, last["rgb"], cell.dets, a.status, MODE_EN[fix],
                                  f"cam t={cell.t:5.1f}s  R={nR}")
            if not last["caps"] or last["caps"][-1]["t_img"] != cell._t_cam:
                last["caps"].append({"t_img": cell._t_cam, "t": float(cell.t), "R": nR,
                                     "status": sorted(a.status.values()), "frame": last["img"]})

    def detect(cid, robot_id=None, min_px=150, out=None):
        o = {} if out is None else out
        dets = det0(cid, robot_id, min_px, o)
        if o.get("occluded_px", 0) <= 50:
            last["rgb"] = o["rgb"]
            last["t_img"] = None  # `_camera` 結束後才更新 _t_cam
        return dets

    cam.detect = detect
    cam0 = cell._camera

    def camera():
        cam0()
        if last.get("rgb") is not None and last["t_img"] is None:
            last["t_img"] = cell._t_cam

    cell._camera = camera
    cell.observe = observe
    frames, rec = [], {k: [] for k in ("t", "q", "qd", "tau", "err")}
    S_ = {"last": -1.0, "k": 0, "tau": [0.0] * 6}
    ot = s._arm_torque

    def tau_rec():
        tau = ot()
        S_["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec
    pre0 = s.wc.pre_step

    def pre():
        pre0()
        if s.t < WIN[0]:
            return
        S_["k"] += 1
        if S_["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(S_["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
            rec["t"].append(s.t)
        if s.t - S_["last"] >= DT - 1e-9:
            S_["last"] = s.t
            v = s.sim.render(size=SIZE, yaw=0, **VIEW)
            op = [o["why"] for o in cell.operator]
            iv = bool(cell.interventions) and cell.interventions[-1]["t1"] + cell.t0 >= s.t - 1e-6
            sub = f"t = {s.t:5.1f} s" + (f"  operator: {op[-1]}" if op else "")
            right = last["img"] if last["img"] is not None else np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
            frames.append(np.hstack([_label(v, MODE_EN[fix], sub, (255, 200, 90) if op or iv else (150, 190, 255)),
                                     right]))

    s.wc.pre_step = pre
    m = cell.run()
    final = s.sim.render(size=(560, 420), yaw=0, **VIEW)
    cell.close()
    out = {"finished": m["finished"], "sorted": m["sorted"], "operator": [o["why"] for o in m["operator"]],
           "operator_t": [round(o["t"] - m["t0"], 3) for o in m["operator"]],
           "removed": [(x["cls"], x["why"], round(x["t"], 3)) for x in m["removed"]],
           "deadlocks": m.get("deadlocks", []), "final_audit": m["final_audit"],
           "alarms": [(x["kind"], round(x["t"], 3)) for x in m["alarms"]]}
    ev = DATA / "f007_runs" / f"shift_1_{fix}.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        out["same_prefix_as_eval"] = (e["operator"][:len(out["operator"])] == out["operator"]
                                      and e["alarms"][:len(out["alarms"])] == [list(a) for a in out["alarms"]])
    caps = [{k: v for k, v in c.items() if k != "frame"} for c in last["caps"]]
    return frames, final, out, rec, [(c["t"], c["frame"]) for c in last["caps"]], caps


def _cap_at(caps, t):
    sel = [c for c in caps if c[0] <= t + 1e-6]
    return sel[-1][1] if sel else caps[0][1]


def animate():
    MEDIA.mkdir(exist_ok=True, parents=True)
    with Pool(2) as p:
        res = dict(zip((False, True), p.map(episode, (False, True)), strict=True))
    W = 2 * SIZE[0]
    o, n = res[False], res[True]
    head = _title(f"T305b rate 20/h seed 1: top = F006 (finished {o[2]['finished']}, operator {len(o[2]['operator'])})"
                  f"   |   bottom = F007 (finished {n[2]['finished']}, operator {n[2]['operator']})", W)
    L = max(len(o[0]), len(n[0]))
    frames = [np.vstack([head, np.vstack([o[0][min(i, len(o[0]) - 1)], n[0][min(i, len(n[0]) - 1)]])])
              for i in range(L)]
    frames += [frames[-1]] * 10
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    h, w = frames[0].shape[:2]
    gif = [Image.fromarray(x).resize((w // 2, h // 2), Image.LANCZOS) for x in frames[::6]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)
    # 關鍵畫面：進入 R、升級、人員移走後、終態
    dl = n[2]["deadlocks"]
    t_in = next((e["t"] for e in dl if e["ev"] == "enter"), WIN[0])
    t_esc = next((e["t"] for e in dl if e["ev"] == "escalate"), t_in)
    t_out = next((e["t"] for e in dl if e["ev"] == "exit"), WIN[1])
    key = np.hstack([_cap_at(n[4], t_in + 1.0), _cap_at(n[4], t_esc), _cap_at(n[4], t_out + 0.5)])
    Image.fromarray(np.vstack([_title(f"F007 camera: enter R t={t_in:.1f}s | escalate t={t_esc:.1f}s | "
                                      f"after operator t={t_out:.1f}s", key.shape[1]), key])).save(
        MEDIA / f"{TAG}_key_camera.png", optimize=True)
    Image.fromarray(np.hstack([o[1], n[1]])).save(MEDIA / f"{TAG}_key_end.png", optimize=True)
    r = n[3]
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
        for tt, c in ((t_in, "#f08c00"), (t_esc, "#e03131"), (t_out, "#2f9e44")):
            a.axvline(tt, color=c, lw=0.8, ls="--")
    ax[3].set_xlabel("模擬時間 [s]（橘＝兩件進入不動點 R、紅＝升級 grasp_deadlock（保護停止＋人員）、綠＝人員移走紅件後藍件被分類）")
    fig.suptitle("F007 臂 T305b λ_f = 20 seed 1（150–330 s）：關節角/速度/力矩/追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    demo = {"f006": {**o[2], "captures": o[5]}, "f007": {**n[2], "captures": n[5]}, "frames": len(frames)}
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1, default=float))
    print("frames", len(frames), {k: {k2: v2 for k2, v2 in v.items() if k2 not in ("captures", "deadlocks")}
                                  for k, v in demo.items() if isinstance(v, dict)})


# ====================================================================== 圖表
def plots():
    D = json.loads((DATA / f"{TAG}.json").read_text())
    C = D.get("control")
    if C:
        fig, ax = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [3, 1.3]})
        pairs = sorted(C["side_bound"])
        code = {"ok/ok": 0, "ok/temporary": 1, "temporary/ok": 1, "mutual/mutual": 2}
        gaps = sorted({float(g) for p in pairs for g in C["side_bound"][p]["status_by_gap"]})
        M = np.full((len(pairs), len(gaps)), np.nan)
        for i, p in enumerate(pairs):
            for j, g in enumerate(gaps):
                st = C["side_bound"][p]["status_by_gap"][f"{g:.1f}"]
                vals = [code.get(s, 3) for s in st]
                M[i, j] = max(vals) if vals else np.nan
        cm = matplotlib.colors.ListedColormap(["#69db7c", "#ffd43b", "#fa5252", "#868e96"])
        ax[0].imshow(M, aspect="auto", cmap=cm, vmin=-0.5, vmax=3.5)
        ax[0].set_xticks(range(len(gaps)), [f"{g:g}" for g in gaps], fontsize=8)
        ax[0].set_yticks(range(len(pairs)), pairs)
        ax[0].set_xlabel("並排兩件俯視間隙 [mm]（兩件前緣皆離擋料板 19 mm＝ZPA 停止位置）")
        ax[0].set_title("真值幾何閉包分析：綠＝皆可抓、黃＝一件暫時阻擋、紅＝互相阻擋（R）、灰＝含靜態阻擋件（離護欄過近）")
        s = C["side"]
        ax[0].text(0.01, -0.16, f"相機 vs 真值：每件狀態一致 {s['status_agree']}/{s['n_parts']}、"
                   f"是否有永久阻擋一致 {s['decision_agree']}/{s['n']}", transform=ax[0].transAxes)
        cb = C["corner_bound"]
        cls = list(cb)
        ax[1].barh(range(len(cls)), [cb[c]["max_static"] or 0 for c in cls], color="#fa5252", label="static（最大）")
        ax[1].barh(range(len(cls)), [((cb[c]["min_free"] or 0) - cb[c]["max_static"]) if cb[c]["max_static"] else 0
                                     for c in cls],
                   left=[cb[c]["max_static"] or 0 for c in cls], color="#dee2e6", label="邊界區間（取樣 2 mm）")
        for i, c in enumerate(cls):
            if cb[c]["max_static"] is None:
                ax[1].text(1, i, f"{c}：離護欄 ≥ {cb[c]['min_free']:g} mm 皆可抓\n（高 70 mm，夾持時指墊在護欄/擋料板之上）",
                           va="center", fontsize=8)
            else:
                ax[1].text(cb[c]["max_static"] / 2, i, f"≤ {cb[c]['max_static']:g} mm static", va="center",
                           ha="center", color="w", fontsize=9)
        ax[1].set_yticks(range(len(cls)), cls)
        ax[1].set_xlabel("離護欄距離 [mm]（同時靠擋料板）")
        ax[1].set_title("單件角落靜態阻擋邊界")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(MEDIA / f"{TAG}_control.png", dpi=110)
        plt.close(fig)
    B = D.get("bench", {})
    if B:
        fig, ax = plt.subplots(figsize=(13, 4.8))
        rows = sorted(B)
        for i, k in enumerate(rows):
            r = B[k]
            off = next((o["t"] for o in r["operator"]), None)
            esc = next((e["t"] for e in r["deadlocks"] if e["ev"] == "escalate"), None)
            t0 = (esc - off) if (off is not None and esc is not None) else 0.6  # 絕對時間 − 班次時間
            for e in r["deadlocks"]:
                if e["ev"] == "enter":
                    rm = next((x["t"] + t0 for x in r["removed"] if x["body"] == e["body"]), None)  # 被人員移走
                    t1 = next((x["t"] for x in r["deadlocks"] if x["ev"] == "exit" and x["body"] == e["body"]
                               and x["t"] >= e["t"]), rm if rm is not None else 260.0 + t0)
                    ax.plot([e["t"] - t0, t1 - t0], [i, i], color="#fa5252", lw=6, alpha=0.5,
                            solid_capstyle="butt")
            for iv in r["interventions"]:
                ax.plot([iv["t0"], iv["t1"]], [i + 0.18, i + 0.18], color="#f08c00", lw=4)
            for sk in r["skills"]:
                if sk[0] in ("sort", "refill"):
                    ax.plot(sk[3], i - 0.18, "v" if sk[0] == "sort" else "D", color="#1971c2", ms=8)
            for o in r["operator"]:
                ax.plot(o["t"], i, "*", color="k", ms=12)
        ax.set_yticks(range(len(rows)), [f"{k}（{B[k]['sorted']} 分類、{len(B[k]['operator'])} 呼叫"
                                         f"{'、不追蹤 R' if k.endswith('off') else ''}）" for k in rows])
        ax.set_xlabel("時間 [s]（紅帶＝在不動點 R、★＝grasp_deadlock 呼叫、橘＝人員介入、▼＝分類完成、◆＝補料完成）")
        ax.set_title("班次工作站受控試驗台：A＝seed 1 位姿、B＝並排互相阻擋、C＝暫時阻擋、D＝單件角落靜態阻擋")
        ax.set_xlim(0, 260)
        fig.tight_layout()
        fig.savefig(MEDIA / f"{TAG}_bench.png", dpi=110)
        plt.close(fig)
    shifts = D.get("shifts", [])
    s1 = next((r for r in shifts if r["seed"] == 1 and r["fix"]), None)
    s5 = {f: next((r for r in shifts if r["seed"] == 5 and r["fix"] is f), None) for f in (True, False)}
    if s1 is not None and "f006" in s1 and all(s5.values()):
        fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
        t7 = np.sort(np.array(s1["fin_times"]))
        ax[0].step(t7, np.arange(1, len(t7) + 1), where="post", color="#1971c2", label=f"F007（成品 {s1['finished']}）")
        ax[0].axhline(s1["f006"]["finished"], color="#adb5bd", ls="--",
                      label=f"F006 班末成品 {s1['f006']['finished']}（2 件靜默滯留）")
        for iv in s1["interventions"]:
            ax[0].axvspan(iv["t0"], iv["t1"], color="#f08c00", alpha=0.25)
        ax[0].set_title(f"seed 1（迴歸）：F007 人員呼叫 {s1['operator']}")
        sh5 = D.get("shadow", {}).get("5") or D.get("shadow", {}).get(5)
        for f, col in ((True, "#1971c2"), (False, "#868e96")):
            r = s5[f]
            t = np.sort(np.array(r["fin_times"]))
            ax[1].step(t, np.arange(1, len(t) + 1), where="post", color=col,
                       label=f"{'F007' if f else 'F007 關（F006）'}：成品 {r['finished']}、分類 {r['sorted']}")
            for iv in r["interventions"]:
                ax[1].axvspan(iv["t0"], iv["t1"], ymin=0.0 if f else 0.5, ymax=0.5 if f else 1.0,
                              color="#f08c00" if f else "#ced4da", alpha=0.35)
        if sh5:
            t_in = min(e["t"] for e in sh5["dl"] if e["ev"] == "enter") - sh5["t0"]
            ax[1].axvspan(t_in, 1800, ymin=0.5, ymax=1.0, color="#fa5252", alpha=0.12)
            ax[1].text(t_in + 10, ax[1].get_ylim()[1] * 0.95 if ax[1].get_ylim()[1] > 0 else 30,
                       "F007 關：紅#76/#82 靜默死結到班末（影子分析）", color="#c92a2a", va="top", fontsize=9)
        ax[1].set_title("seed 5（新種子）：上半帶＝F007 關的介入、下半帶＝F007 的介入")
        for a in ax:
            a.set_xlabel("班次時間 [s]（橘＝人員介入停機）")
            a.set_ylabel("累積成品")
            a.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(MEDIA / f"{TAG}_shift.png", dpi=110)
        plt.close(fig)
    print("plots done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()
