"""T208a 圖表與動畫。

1. `--anim`：示範情境（seed 1、T_m = 15 s、行為樹 `bt`）多視角離屏渲染 → docs/media/<TAG>.mp4/.gif、關鍵畫面 PNG、
   關節角/速度/力矩/追蹤誤差曲線、決策軌跡（JSON 存 data/<TAG>_demo.json）。
2. `--plots`：讀 data/<TAG>.json（`scripts/t208a_report.py` 產出）畫完工時間/機台稼動/等待、甘特圖、時間估計誤差。

用法：PYTHONPATH=. python3 scripts/t208a_media.py --anim --plots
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

TAG = "2026-12-04_T208a"
MEDIA = Path("docs/media")
DATA = Path("data")
POL = ("bt", "bt_strict", "greedy", "tend_first", "sort_first")
COL = {"bt": "#2b8a3e", "bt_strict": "#74b816", "greedy": "#f08c00", "tend_first": "#1971c2", "sort_first": "#ae3ec9"}
SK_COL = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#ced4da"}


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


# ====================================================================== 動畫
def animate():
    from sixaxis import bt
    from sixaxis.taskcell import CellConfig, TaskCell

    font, fs = _font(13), _font(11)
    SIZE = (400, 300)
    frames, ftimes = [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "phase": "", "tau": [0.0] * 6, "k": 0}
    cell = TaskCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False), render=True)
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
        return np.asarray(im_)

    def panel(t):
        im = Image.new("RGB", (300, 300), (24, 28, 36))
        d = ImageDraw.Draw(im)
        m = cell.m
        state, t_rem = cell.machine_state()
        d.text((10, 6), "Task layer (behavior tree)", fill=(255, 220, 120), font=font)
        d.text((10, 28), f"machine: {state}", fill=(230, 232, 236), font=fs)
        if state in ("BUSY", "STARTING"):
            d.text((150, 28), f"t_rem {t_rem:5.1f} s", fill=(230, 232, 236), font=fs)
        tray = cell.tray_presence()
        d.text((10, 46), "tray: " + " ".join("■" if v else "□" for v in tray), fill=(230, 232, 236), font=fs)
        done = sum(1 for p in cell.out_parts if p.finished)
        nbin = sum(cell.bin_used.values())
        d.text((150, 46), f"out {done}/{cell.n_raw}  bins {nbin}", fill=(230, 232, 236), font=fs)
        d.text((10, 66), "decision:", fill=(180, 185, 195), font=fs)
        d.text((80, 66), st["phase"][:30], fill=(150, 220, 150), font=fs)
        # 最近決策
        y = 88
        for r in [r for r in cell.skill_log][-5:]:
            txt = f"{r['t0']:6.1f}s {r['action']}"
            if r["action"] in ("sort", "refill") and r.get("machine0") in ("BUSY", "STARTING"):
                txt += f" est {r['est']:.1f}≤{r['t_rem0']:.1f}"
            d.text((10, y), txt, fill=(220, 222, 226), font=fs)
            y += 15
        # 甘特（最近 60 s）
        y0, t0 = 185, t - 60

        def X(tt):
            return 10 + (tt - t0) / 60 * 280

        d.text((10, y0 - 16), "last 60 s: machine / arm", fill=(180, 185, 195), font=fs)
        ev = m.events
        sts = [e["t"] for e in ev if e["event"] == "CYCLE_START"]
        dns = [e["t"] for e in ev if e["event"] == "CYCLE_DONE"] + ([t] if m.cycle is not None else [])
        for a, b in zip(sts, dns, strict=False):
            if b > t0:
                d.rectangle([X(max(a, t0)), y0, X(b), y0 + 14], fill=(47, 158, 68))
        for r in cell.skill_log + ([{"action": st["cur"], "t0": st["t_cur"], "t1": t}] if st.get("cur") else []):
            if r["t1"] > t0:
                c = SK_COL.get(r["action"], "#888888")
                d.rectangle([X(max(r["t0"], t0)), y0 + 22, X(r["t1"]), y0 + 36], fill=c)
        for i, (k, c) in enumerate(SK_COL.items()):
            d.rectangle([10 + 58 * i, y0 + 48, 20 + 58 * i, y0 + 58], fill=c)
            d.text((24 + 58 * i, y0 + 46), k, fill=(200, 202, 206), font=fs)
        d.text((10, 270), "green = spindle cycle", fill=(120, 200, 120), font=fs)
        return np.asarray(im)

    def grab():
        t = s.t
        v0 = s.sim.render(target=(0.20, 0.0, 0.15), eye=(1.15, 0.85, 1.05), size=SIZE, fov=50, yaw=30)
        v1 = s.sim.render(target=(0.22, 0.05, 0.10), eye=(-0.55, -0.05, 1.30), size=SIZE, fov=60, yaw=-150)
        frames.append(np.hstack([lab(v0, "T208a task layer: tend + sort", f"t = {t:5.1f} s"),
                                 lab(v1, "view: machine / bench / bins", st["phase"][:24]), panel(t)]))
        ftimes.append(t)

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        if st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(s.t)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(st["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
        if s.t - st["last"] >= 0.25 - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
    # 決策名稱顯示：包裝技能
    for nm in ("sk_load", "sk_unload", "sk_sort", "sk_refill", "sk_wait"):
        f = getattr(cell, nm)

        def wrap(*a, _f=f, _nm=nm, **k):
            st["phase"] = _nm.replace("sk_", "do_")
            st["cur"], st["t_cur"] = _nm.replace("sk_", ""), s.t
            try:
                return _f(*a, **k)
            finally:
                st["cur"] = None

        setattr(cell, nm, wrap)
    m = cell.run()
    for _ in range(8):
        grab()
    cell.close()
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=12, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((550, 150), Image.LANCZOS) for x in frames[::4]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=333, loop=0, optimize=True)
    ft = np.array(ftimes)

    def at(t):
        return int(min(len(frames) - 1, np.searchsorted(ft, t)))

    side = [r for r in m["skills"] if r["action"] in ("sort", "refill") and r["machine0"] in ("BUSY", "STARTING")]
    keys = {"key_load": m["skills"][0]["t0"] + 4.0,
            "key_side": (side[0]["t0"] + 4.0) if side else 30.0,
            "key_unload": next(r["t0"] for r in m["skills"] if r["action"] == "unload") + 5.0,
            "key_end": 1e9}
    for nm, tt in keys.items():
        Image.fromarray(frames[at(tt)]).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    # 關節曲線
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for k, (key, yl) in enumerate((("q", "q [rad]"), ("qd", "q̇ [rad/s]"), ("tau", "τ [N·m]"))):
        Y = np.array(rec[key])
        for j in range(6):
            ax[k].plot(t, Y[:, j], lw=0.8, label=f"J{j + 1}")
        ax[k].set_ylabel(yl)
        ax[k].grid(alpha=0.3)
    ax[3].semilogy(t, np.maximum(np.array(rec["err"]) * 1e3, 1e-4), lw=0.8, color="k")
    ax[3].set_ylabel("max |q_cmd − q| [mrad]")
    ax[3].grid(alpha=0.3)
    ax[0].legend(ncol=6, fontsize=8, loc="upper right")
    for r in m["skills"]:
        c = SK_COL.get(r["action"], "#888")
        for a in ax:
            a.axvspan(r["t0"], r["t1"], color=c, alpha=0.12, lw=0)
    ax[3].set_xlabel("t [s]（底色 = 技能：藍 上料／淺藍 下料／橘 分類／紅 補料／灰 等待）")
    fig.suptitle("T208a 示範（seed 1, T_m = 15 s, bt）關節角／速度／力矩／追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)
    demo = {k: m[k] for k in ("success", "makespan", "utilization", "starve", "starve_total", "arm_wait",
                              "skills", "decisions", "C_final", "est_log", "n_ticks", "torque_util", "final")}
    demo.update(n_frames=len(frames), max_err_mrad=float(np.max(rec["err"]) * 1e3),
                tick_ms=[float(np.median(m["tick_ms"])), float(np.max(m["tick_ms"]))] if m["tick_ms"] else None,
                trace=[tk for tk in cell.trace.ticks][:40] if cell.trace else [])
    with open(DATA / f"{TAG}_demo.json", "w") as f:
        json.dump(demo, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    _ = bt
    print("anim", len(frames), m["success"], m["makespan"])


# ====================================================================== 圖表
def plots():
    from sixaxis.tending import door_time

    D = json.load(open(DATA / f"{TAG}.json"))
    runs = [r for r in D["runs"] if "exception" not in r]
    T_MS = sorted({r["T_m"] for r in runs})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    w = 0.16
    for i, p in enumerate(POL):
        for k, key in enumerate(("makespan", "utilization", "arm_wait")):
            mu, sd = [], []
            for T in T_MS:
                v = [r[key] for r in runs if r["policy"] == p and r["T_m"] == T]
                mu.append(np.mean(v))
                sd.append(np.std(v, ddof=1))
            x = np.arange(len(T_MS)) + (i - 2) * w
            ax[k].bar(x, mu, w, yerr=sd, color=COL[p], label=p, capsize=3)
    for a, yl in zip(ax, ("完工時間 makespan [s]", "機台稼動率 n·T_m / makespan", "手臂等待時間 [s]"), strict=True):
        a.set_xticks(range(len(T_MS)), [f"T_m = {T:.0f} s" for T in T_MS])
        a.set_ylabel(yl)
        a.grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=9)
    fig.suptitle("T208a 決策策略比較（10 情境平均 ± 標準差；3 胚料＋4 分類物件）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_metrics.png", dpi=110)
    plt.close(fig)
    # 甘特圖：seed 1 兩種 T_m
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.5))
    for a, T in zip(ax, T_MS, strict=True):
        for i, p in enumerate(POL):
            r = next(r for r in runs if r["policy"] == p and r["T_m"] == T and r["seed"] == 1)
            y = len(POL) - 1 - i
            for sk in r["skills"]:
                a.barh(y + 0.18, sk["t1"] - sk["t0"], left=sk["t0"], height=0.34,
                       color=SK_COL.get(sk["action"], "#888"), edgecolor="none")
            # 加工開始 = 上料技能結束（關門命令）＋門全關時間（PLC 預約啟動）
            for sk in r["skills"]:
                if sk["action"] == "load" and sk["ok"]:
                    a.barh(y - 0.2, T, left=sk["t1"] + door_time(), height=0.3, color="#2f9e44")
            t_end = r["skills"][-1]["t1"]
            a.text(t_end + 1, y, f"{r['makespan']:.0f} s", va="center", fontsize=8)
        a.set_yticks(range(len(POL)), POL[::-1])
        a.set_title(f"seed 1, T_m = {T:.0f} s（上：手臂技能；下：主軸加工）", fontsize=10)
        a.grid(axis="x", alpha=0.3)
    ax[1].set_xlabel("t [s]")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SK_COL.values()] + [plt.Rectangle((0, 0), 1, 1,
                                                                                          color="#2f9e44")]
    ax[0].legend(h, list(SK_COL) + ["加工"], ncol=6, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_gantt.png", dpi=110)
    plt.close(fig)
    # 時間估計
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for kind, c in (("sort", "#f08c00"), ("refill", "#e03131")):
        e = [x for r in runs for x in r["est_log"] if x["kind"] == kind]
        if e:
            ax[0].scatter([x["est"] for x in e], [x["actual"] for x in e], s=10, color=c, alpha=0.6, label=kind)
    lim = ax[0].get_xlim()
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set_xlabel("估計 T̂ [s]")
    ax[0].set_ylabel("實測 [s]")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ov = {p: [x for r in runs if r["policy"] == p for x in r["side_overrun"]] for p in POL[:3]}
    ax[1].boxplot([ov[p] for p in POL[:3]], tick_labels=list(POL[:3]))
    ax[1].set_ylabel("加工中側工作超出剩餘時間 max(0, T − t_rem) [s]")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_estimate.png", dpi=110)
    plt.close(fig)
    print("plots ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()
