"""F004 圖表與動畫。

1. `--anim`：迴歸案例（T305b λ_f = 20 次/h、seed 1）兩臂多視角離屏渲染（不開 render=True：加地面會改變軌跡，
   T305b 報告 §5.6；本腳本在不加地面的模擬中直接取影像，數值與評估回合相同），t = 145 s 起：
   * 舊（F004 關＝T305b）：紅色件推移 → 同一 tick 以舊影像規劃藍色件 → 預觸停止 → 0 s「無候選」失敗 ×2 → pick_failed
     → 人員報廢藍色件；
   * 新（F004 開）：中止後重拍 → 藍色件下降仍停止（被推移的紅色件已被輸送帶帶到它旁邊）→ 排除以命中表面為證據保持
     （相機把兩件合併成一個偵測）→ 選件不再選它、手臂做其他工作 → 60 s 後 pretouch_blocked → 人員移除命中點上的紅色件
     → 表面已移走、排除失效 → 藍色件正常分類。
   串接為 docs/media/<TAG>.mp4/.gif；關鍵畫面 PNG、相機合併偵測＋預觸命中點圖、新臂關節角/速度/力矩/追蹤誤差曲線、
   兩臂事件時間軸；示範紀錄存 data/<TAG>_demo.json。
2. `--plots`：讀 data/<TAG>.json（`scripts/f004_report.py`）畫班次 KPI 配對比較與 T208d/T304 配對結果。

用法：PYTHONPATH=.:scripts python3 scripts/f004_media.py --anim --camera --plots
      （--camera：相機合併偵測圖，F004 開到 t = 200 s 不渲染動畫；報告的圖由這一步產生）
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

TAG = "2026-12-09_F004"
MEDIA = Path("docs/media")
DATA = Path("data")
SEED, RATE = 1, 20.0
T_FROM = 145.0
FRAME_DT, FRAME_DT_INT = 0.5, 4.0
ARM_COL = {"old": "#f47230", "new": "#257de0"}
ARM_LAB = {"old": "F004 關（T305b）", "new": "F004 開"}
BLUE, RED75 = 68, 75  # 迴歸案例的藍色件與被推移的紅色件（body id；兩臂相同，見 data/<TAG>_demo.json 驗證）


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def clip(fix: bool, T: float, title: str, rec_curves: bool = False, snap_t: float | None = None,
         frames_on: bool = True):
    import pybullet as pb

    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell
    from sixaxis.sorting import OCCL_PX

    font, fs = _font(13), _font(11)
    SIZE = (400, 300)
    frames, ftimes = [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "phase": "", "tau": [0.0] * 6, "k": 0, "int": None, "snap": None}
    cell = ShiftFaultCell(scfg=ShiftConfig(seed=SEED, T_a=15.0, T_shift=T, ban_fix=fix, seg_fix=False, contact_fix=False, deadlock_fix=False), fcfg=FaultConfig(rate_h=RATE))
    s = cell.s
    orig_torque = s._arm_torque

    def tau_rec():
        tau = orig_torque()
        st["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec

    def lab(img, left, right, col=(150, 190, 255)):
        im_ = Image.fromarray(img)
        d_ = ImageDraw.Draw(im_)
        d_.rectangle([0, 0, im_.width, 24], fill=(20, 24, 32))
        d_.text((8, 4), left, fill=(235, 238, 242), font=font)
        d_.text((im_.width - 8 - d_.textlength(right, font=font), 4), right, fill=col, font=font)
        if st["int"] is not None:
            d_.rectangle([0, im_.height - 30, im_.width, im_.height], fill=(150, 30, 30))
            d_.text((8, im_.height - 24), f"OPERATOR INTERVENTION  ({max(st['int'] - s.t, 0):4.0f} s left)",
                    fill=(255, 240, 240), font=font)
        return np.asarray(im_)

    def events(t):
        ev = []
        for f in cell.inj.states:
            if f.fired and f.t_fire <= t:
                ev.append((f.t_fire, f"FAULT {f.spec.label}", (255, 140, 120)))
        for a in cell.alarms:
            if a["kind"] in ("pretouch", "pick_fail"):
                ev.append((a["t"], f"alarm {a['kind']} ({a.get('cls')})", (255, 210, 120)))
        for o in cell.operator:
            ev.append((o["t"], f"CALL operator: {o['why']}", (255, 120, 120)))
        for r in cell.interventions:
            rm = ",".join(f"{x['cls']}" for x in r["removed"]) or "-"
            ev.append((cell.t0 + r["t1"], f"resume; removed {rm}", (150, 200, 255)))
        for b in cell.ban_log:
            if b["ev"] in ("expire", "skip"):
                ev.append((b["t"], f"ban {b['ev']} ({b['cls']})", (150, 220, 150)))
        ev.sort(key=lambda x: x[0])
        return [e for e in ev if e[0] - cell.t0 > 100][-8:]

    def live_blue():
        """存活物件登錄表（PyBullet 會重用 body id：items 中可能有更早、已完成的 #68）。"""
        return cell._live.get(BLUE, (None, None))[0] if BLUE in s.wc.parts else None

    def blue_state():
        it = live_blue()
        if it is None or it.done:
            return "sorted/removed"
        if not it.bad_psi:
            return f"fails {it.fails}  no ban"
        return f"fails {it.fails}  ban x{len(it.bad_psi)}" + (
            f"  blocked {s.t - it.ban_since:4.0f} s" if it.ban_since is not None else "")

    def panel(t):
        im = Image.new("RGB", (300, 300), (24, 28, 36))
        d = ImageDraw.Draw(im)
        state, t_rem = cell.machine_state()
        d.text((10, 6), f"F004 {'ON' if fix else 'OFF (T305b)'}  seed {SEED}, {RATE:.0f} faults/h",
               fill=(255, 220, 120), font=font)
        d.text((10, 28), f"machine: {state}", fill=(230, 232, 236), font=fs)
        fin = sum(1 for x in cell.done_log if x["where"] == "pallet")
        srt = sum(1 for x in cell.done_log if x["where"] in ("binA", "binB"))
        d.text((160, 28), f"fin {fin}  sorted {srt}", fill=(150, 220, 150), font=fs)
        d.text((10, 46), "blue #68: " + blue_state(), fill=(140, 190, 255), font=fs)
        d.text((10, 64), "skill: " + st["phase"][:30], fill=(150, 220, 150), font=fs)
        d.text((10, 86), "event log:", fill=(180, 185, 195), font=fs)
        for i, (te, txt, col) in enumerate(events(t)):
            d.text((10, 104 + 16 * i), f"{te - cell.t0:6.1f}  {txt}"[:46], fill=col, font=fs)
        return np.asarray(im)

    def grab():
        t = s.t
        v0 = s.sim.render(target=(0.44, 0.46, 0.12), eye=(0.95, 0.95, 0.75), size=SIZE, fov=40, yaw=40)
        v1 = s.sim.render(target=(0.30, 0.25, 0.10), eye=(-0.55, -0.15, 1.25), size=SIZE, fov=60, yaw=-150)
        frames.append(np.hstack([lab(v0, title, f"t = {t - cell.t0:5.1f} s"),
                                 lab(v1, "belt / machine / pallet / bins", st["phase"][:24]), panel(t)]))
        ftimes.append(t - cell.t0)

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        tt = s.t - cell.t0
        if tt < T_FROM:
            return
        if rec_curves and st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(tt)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(st["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
        dt = FRAME_DT_INT if st["int"] is not None else FRAME_DT
        if frames_on and s.t - st["last"] >= dt - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
    cam_detect = cell.cam.detect

    def detect(*a, **k):
        """行為樹自己的拍照（`_camera`）：藍色件被排除期間第一張無遮擋影像存下來作圖（只讀）。"""
        dets = cam_detect(*a, **k)
        info = k.get("out")
        it = live_blue()
        if (snap_t is not None and st["snap"] is None and info is not None and s.t - cell.t0 >= snap_t
                and info["occluded_px"] <= OCCL_PX and it is not None and it.bad_psi):
            st["snap"] = {"t": s.t - cell.t0, "rgb": info["rgb"].astype(np.uint8), "labels": info["labels"],
                          "dets": [(d.cls, d.xy.tolist(), d.yaw, d.w, d.l, d.n_px) for d in dets],
                          "view": cell.cam.view, "proj": cell.cam.proj, "size": cell.cam.size,
                          "truth": {b: pb.getBasePositionAndOrientation(b, physicsClientId=s.cid)[0][:2]
                                    for b in (BLUE, RED75) if b in s.wc.parts}}
        return dets

    cell.cam.detect = detect
    for nm in ("sk_load", "sk_unload", "sk_sort", "sk_refill", "sk_wait", "sk_intervene"):
        f = getattr(cell, nm)

        def wrap(*a, _f=f, _nm=nm, **k):
            st["phase"] = _nm.replace("sk_", "do_")
            if _nm == "sk_intervene":
                calls = cell.operator[cell._op_seen:]
                st["int"] = s.t + cell.fcfg.operator.duration([c["why"] for c in calls] or ["gripper_fault"])
            try:
                return _f(*a, **k)
            finally:
                st["int"] = None

        setattr(cell, nm, wrap)
    m = cell.run()
    for _ in range(6 if frames_on else 0):
        grab()
    out = {"frames": frames, "ftimes": np.array(ftimes), "rec": rec, "m": m, "t0": cell.t0, "snap": st["snap"],
           "skills": [{"action": r["action"], "t0": r["t0"] - cell.t0, "t1": r["t1"] - cell.t0, "ok": r["ok"]}
                      for r in cell.skill_log],
           "pretouch": [dict(p, t=p["t"] - cell.t0) for p in cell.pretouch_log if p["stopped"]]}
    cell.close()
    return out


def title_card(text, sub, n=20):
    im = Image.new("RGB", (1100, 300), (18, 22, 30))
    d = ImageDraw.Draw(im)
    d.text((40, 110), text, fill=(255, 220, 120), font=_font(26))
    d.text((40, 160), sub, fill=(220, 224, 230), font=_font(15))
    return [np.asarray(im)] * n


def _project(p, view, proj, n):
    V = np.array(view).reshape(4, 4).T
    P = np.array(proj).reshape(4, 4).T
    x = P @ V @ np.array([p[0], p[1], p[2], 1.0])
    x = x[:3] / x[3]
    return (x[0] + 1) * n / 2 - 0.5, (1 - x[1]) * n / 2 - 0.5


def camera_figure(new: dict):
    """相機合併偵測：藍色件與被帶到旁邊的紅色件連成一塊（像素數 ≈ 2 倍），頂面矩形只框到藍色件；
    疊上 F004 排除的預觸命中點（指墊會落上的表面）。"""
    snap = new["snap"]
    if snap is None:
        return None
    ban = next((b for b in new["m"]["bans"] if b["ev"] == "add" and b["body"] == BLUE), None)
    n = snap["size"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    ax[0].imshow(snap["rgb"])
    ax[1].imshow(snap["labels"] > 0, cmap="gray")
    from sixaxis import scene as S
    from sixaxis.sorting import rect_poly

    for cls, xy, yaw, w, l_, npx in snap["dets"]:
        poly = rect_poly(np.array(xy), yaw, w / 2, l_ / 2)
        z = S.BENCH_TOP + 0.07 if cls == "blue" else S.BENCH_TOP + 0.05
        uv = np.array([_project((*p, z), snap["view"], snap["proj"], n) for p in poly])
        for a in ax:
            a.plot(*np.vstack([uv, uv[:1]]).T, color="#ffd43b", lw=1.5)
            a.text(uv[:, 0].mean(), uv[:, 1].mean(), f"偵測 {cls}\n{npx} px", color="#ffd43b", fontsize=9,
                   ha="center", va="center", bbox={"fc": (0, 0, 0, 0.55), "ec": "none", "pad": 1.5})
    if ban is not None:
        uv = np.array([_project(p, snap["view"], snap["proj"], n) for p in ban["pts"]])
        for a in ax:
            a.plot(uv[:, 0], uv[:, 1], "x", color="#ff3b3b", ms=8, mew=2, label="預觸命中點（排除證據）")
    for b, xy in snap["truth"].items():
        u, v = _project((*xy, S.BENCH_TOP + 0.02), snap["view"], snap["proj"], n)
        ax[1].text(u, v, {BLUE: "真值 藍 #68", RED75: "真值 紅 #75"}[b], color="#4dabf7", fontsize=9, ha="center",
                   bbox={"fc": (1, 1, 1, 0.8), "ec": "none", "pad": 1.5})
    ax[0].set_title(f"輸送帶末端相機 RGB（t = {snap['t']:.1f} s，F004 開）", fontsize=10)
    ax[1].set_title("前景連通區（白）：藍色件與紅色件 #75 連成一塊\n頂面矩形（黃）只框到藍色件，紅色件不在偵測清單中", fontsize=10)
    c_uv = np.mean([_project((*xy, S.BENCH_TOP + 0.05), snap["view"], snap["proj"], n)
                    for xy in snap["truth"].values()], axis=0)  # 藍色件與紅色件 #75 中點
    for a in ax:
        a.set_xlim(c_uv[0] - 120, c_uv[0] + 120)
        a.set_ylim(c_uv[1] + 120, c_uv[1] - 120)
        a.axis("off")
    ax[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_camera_merge.png", dpi=110)
    plt.close(fig)
    return ban


def timeline(arms: dict):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for k, (nm, c) in enumerate(arms.items()):
        y = 1 - k
        for r in c["skills"]:
            if r["t1"] < T_FROM - 5 or r["action"] == "wait":
                continue
            col = {"intervene": "#495057", "sort": "#f08c00", "refill": "#e03131", "load": "#1971c2",
                   "unload": "#4dabf7"}.get(r["action"], "#adb5bd")
            ax.barh(y, max(r["t1"] - r["t0"], 0.6), left=r["t0"], color=col, height=0.5,
                    edgecolor="k" if not r["ok"] else "none", lw=0.8)
        for p in c["pretouch"]:
            if p["t"] > T_FROM - 5:
                ax.plot(p["t"], y + 0.38, "v", color="#c92a2a", ms=8)
        for o in c["m"]["operator"]:
            ax.annotate(o["why"], (o["t"] - c["t0"], y - 0.3), fontsize=8, ha="left", color="#c92a2a")
        for b in c["m"].get("bans", []):
            if b["ev"] == "expire":
                ax.plot(b["t"] - c["t0"], y + 0.38, "o", color="#2f9e44", ms=7)
    ax.set_yticks([1, 0], [ARM_LAB["old"], ARM_LAB["new"]])
    ax.set_xlim(T_FROM - 5, max(c["skills"][-1]["t1"] for c in arms.values()))
    ax.set_xlabel("t [s]（橘＝分類、紅＝補料、藍＝上下料、深灰＝人員介入；黑框＝失敗；▼＝預觸停止；●＝排除失效）")
    ax.set_title(f"迴歸案例 T305b λ_f = {RATE:.0f}/h seed {SEED}：技能時間軸（兩臂）", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_timeline.png", dpi=110)
    plt.close(fig)


def joint_curves(c: dict):
    rec = c["rec"]
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for k, (key, yl) in enumerate((("q", "q [rad]"), ("qd", "q̇ [rad/s]"), ("tau", "τ [N·m]"))):
        Y = np.array(rec[key])
        for j in range(6):
            ax[k].plot(t, Y[:, j], lw=0.6, label=f"J{j + 1}")
        ax[k].set_ylabel(yl)
        ax[k].grid(alpha=0.3)
    ax[3].semilogy(t, np.maximum(np.array(rec["err"]) * 1e3, 1e-4), lw=0.6, color="k")
    ax[3].set_ylabel("max |q_cmd − q| [mrad]")
    ax[3].grid(alpha=0.3)
    ax[0].legend(ncol=6, fontsize=8, loc="upper right")
    for p in c["pretouch"]:
        for a in ax:
            a.axvline(p["t"], color="#c92a2a", lw=1, ls="--")
    for r in c["m"]["interventions"]:
        for a in ax:
            a.axvspan(r["t0"], r["t1"], color="#495057", alpha=0.15, lw=0)
    ax[3].set_xlabel("t [s]（紅虛線＝預觸停止；灰底＝人員介入）")
    fig.suptitle("F004 迴歸案例（F004 開）關節角／速度／力矩／追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)


def animate():
    T_old, T_new = 270.0, 345.0
    old = clip(False, T_old, "F004 OFF (T305b behaviour)")
    new = clip(True, T_new, "F004 ON", rec_curves=True, snap_t=157.4)
    frames = (title_card("F004 regression case: T305b 20 faults/h, seed 1 (from t = 145 s)",
                         "OFF: stale-image plan -> pre-touch stop -> 2 instant 'no candidate' fails -> pick_failed -> blue scrapped")
              + old["frames"]
              + title_card("F004 ON",
                           "re-shoot after abort -> stop (hidden red) -> ban kept by hit-surface evidence -> "
                           "pretouch_blocked -> red removed -> ban expires -> blue sorted")
              + new["frames"])
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=15, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((550, 150), Image.LANCZOS) for x in frames[::6]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=250, loop=0, optimize=True)

    def at(c, tt):
        return c["frames"][int(min(len(c["frames"]) - 1, np.searchsorted(c["ftimes"], tt)))]

    keys = {}
    if new["pretouch"]:
        p = next((x for x in new["pretouch"] if x.get("body") == BLUE), new["pretouch"][0])
        keys["key_stop"] = (new, p["t"] + 0.05)
    if new["m"]["interventions"]:
        iv = new["m"]["interventions"][0]
        keys["key_intervention"] = (new, iv["t0"] + 40.0)
        keys["key_resume"] = (new, iv["t1"] + 2.0)
    if old["m"]["interventions"]:
        keys["key_old_intervention"] = (old, old["m"]["interventions"][0]["t0"] + 40.0)
    for nm, (c, tt) in keys.items():
        Image.fromarray(at(c, tt)).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    ban = camera_figure(new)
    timeline({"old": old, "new": new})
    joint_curves(new)
    from sixaxis.robot import SixAxisRobot

    demo = {}
    for nm, c in (("old", old), ("new", new)):
        m = c["m"]
        demo[nm] = {k: m[k] for k in ("finished", "sorted", "scrapped", "n_interventions", "downtime", "operator",
                                      "interventions", "removed", "bans", "t0", "t_end")}
        demo[nm]["alarms"] = [a for a in m["alarms"] if a["t"] - m["t0"] > 100]
        demo[nm].update(n_frames=len(c["frames"]), pretouch=c["pretouch"], skills=c["skills"])
    demo["new"]["max_err_mrad"] = float(np.max(new["rec"]["err"]) * 1e3)
    demo["new"]["max_tau_ratio"] = float(np.max(np.abs(np.array(new["rec"]["tau"]))
                                                / np.asarray(SixAxisRobot().tau_max)))
    snap = new["snap"]
    demo["camera"] = None if snap is None else {"t": snap["t"], "dets": snap["dets"], "truth": snap["truth"],
                                                 "ban_pts": ban["pts"] if ban else None}
    demo["keys"] = {k: v[1] for k, v in keys.items()}
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, default=float))
    print("demo", {nm: {k: demo[nm][k] for k in ("finished", "sorted", "n_interventions", "downtime", "n_frames")}
                   for nm in ("old", "new")}, demo["new"]["max_err_mrad"], demo["new"]["max_tau_ratio"])


# ====================================================================== 圖
def plots():
    res = json.loads((DATA / f"{TAG}.json").read_text())
    rows = res["shift"]["rows"]
    labels = [f"{r['cond']}\ns{r['seed']}" for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (key, yl) in enumerate((("finished", "成品（碼垛）數"), ("downtime", "人員介入停機 [s]"),
                                   ("pick_fail", "取料失敗警報數"))):
        for j, arm in enumerate(("old", "new")):
            v = [r[arm][key] for r in rows]
            ax[k].bar(x + (j - 0.5) * 0.38, v, 0.36, color=ARM_COL[arm], label=ARM_LAB[arm])
            for xi, vi in zip(x, v, strict=True):
                ax[k].text(xi + (j - 0.5) * 0.38, vi, f"{vi:.0f}", ha="center", va="bottom", fontsize=7)
        ax[k].set_xticks(x, labels, fontsize=8)
        ax[k].set_ylabel(yl)
        ax[k].grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("T305b 故障班次（30 分鐘、飽和 T_a 15 s）：F004 關 vs 開（同種子、同故障序列）", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_shift_kpi.png", dpi=110)
    plt.close(fig)
    # T208d / T304 配對
    P = res["cells"]["pairs"]
    fig, ax = plt.subplots(figsize=(13, 2.8))
    for i, p in enumerate(P):
        for j, arm in enumerate(("old", "new")):
            ok = p[arm]["success"]
            ax.scatter(i, 1 - j, marker="o" if ok else "X", s=40, color=ARM_COL[arm] if ok else "#212529")
        if not p["identical"]:
            ax.axvspan(i - 0.4, i + 0.4, color="#ffe066", alpha=0.25, lw=0, zorder=0)
    ax.set_yticks([1, 0], ["F004 關（F002 報告 JSON）", "F004 開"])
    ax.set_xticks(range(len(P)), [f"{'d' if p['kind'] == 't208d' else p['name']}{p['seed']}" for p in P],
                  rotation=90, fontsize=6)
    ax.set_ylim(-0.6, 1.6)
    ax.set_title(f"T208d/T304 推移回合（○＝成功、×＝升級/失敗；黃底＝兩臂軌跡不同）：成功 {res['cells']['success_old']} → "
                 f"{res['cells']['success_new']} / {res['cells']['n']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_cells.png", dpi=110)
    plt.close(fig)


def camera_only():
    """相機合併偵測圖（不渲染動畫；F004 開、到 t = 200 s，與 --anim 新臂同一模擬）→ 寫入 demo JSON 的 camera 欄。"""
    new = clip(True, 200.0, "", snap_t=157.4, frames_on=False)
    ban = camera_figure(new)
    p = DATA / f"{TAG}_demo.json"
    demo = json.loads(p.read_text()) if p.exists() else {}
    snap = new["snap"]
    demo["camera"] = None if snap is None else {"t": snap["t"], "dets": snap["dets"],
                                                 "truth": {str(k): list(v) for k, v in snap["truth"].items()},
                                                 "ban_pts": ban["pts"] if ban else None}
    p.write_text(json.dumps(demo, ensure_ascii=False, default=float))
    print("camera", demo["camera"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.camera:
        camera_only()
    if a.plots:
        plots()
