"""T305a 圖表與動畫。

1. `--anim`：示範班次（seed 1、T_a = 15 s 飽和條件、T_m = 30 s、6 分鐘）多視角離屏渲染 → docs/media/<TAG>.mp4/.gif、
   關鍵畫面 PNG、關節角/速度/力矩/追蹤誤差曲線、甘特圖；KPI 存 data/<TAG>_demo.json。
2. `--plots`：讀 data/<TAG>.json（`scripts/t305a_report.py`）畫累積產出（含產能模型斜率）、在製品/輸送帶/上游積壓時間序列、
   流程時間分佈、模型 vs 量測。

用法：PYTHONPATH=. python3 scripts/t305a_media.py --anim --plots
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

TAG = "2026-12-08_T305a"
MEDIA = Path("docs/media")
DATA = Path("data")
SK_COL = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#ced4da"}
COND_COL = {"balanced": "#2b8a3e", "saturated": "#c92a2a"}
DEMO_T = 360.0
FRAME_DT = 0.5


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


# ====================================================================== 動畫
def animate():
    from sixaxis.shift import PALLET_N, ShiftCell, ShiftConfig

    font, fs = _font(13), _font(11)
    SIZE = (400, 300)
    frames, ftimes = [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "phase": "", "tau": [0.0] * 6, "k": 0, "cur": None, "t_cur": 0.0}
    cell = ShiftCell(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=DEMO_T, release_fix=False, jam_detect=False,
                                                      ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False), render=True)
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
        tt = t - cell.t0
        state, t_rem = cell.machine_state()
        d.text((10, 6), "Shift cell KPI (T305a)", fill=(255, 220, 120), font=font)
        d.text((10, 28), f"machine: {state}", fill=(230, 232, 236), font=fs)
        if state in ("BUSY", "STARTING"):
            d.text((160, 28), f"t_rem {t_rem:5.1f} s", fill=(230, 232, 236), font=fs)
        tray = cell.tray_presence()
        d.text((10, 46), "tray: " + " ".join("#" if v else "." for v in tray), fill=(230, 232, 236), font=fs)
        belt = len(cell._belt_boxes())
        d.text((160, 46), f"belt queue: {belt}", fill=(230, 232, 236), font=fs)
        pal = f"pallet {cell.pallet_n}/{PALLET_N}" + (" (swap)" if cell.pallet_swap is not None else "")
        d.text((10, 64), pal, fill=(230, 232, 236), font=fs)
        bins = "  ".join(f"{k[-1]}:{v}" + ("*" if cell.bin_swap[k] is not None else "")
                         for k, v in cell.bin_used.items())
        d.text((160, 64), f"bins {bins}", fill=(230, 232, 236), font=fs)
        fin = sum(1 for x in cell.done_log if x["where"] == "pallet")
        srt = len(cell.done_log) - fin
        arr = sum(1 for a in cell.arr_log if not a["initial"])
        back = sum(1 for a in cell.schedule[cell.arr_i:] if cell.t0 + a["t"] <= t)
        d.text((10, 84), f"finished {fin}   sorted {srt}", fill=(150, 220, 150), font=font)
        d.text((10, 104), f"arrived {arr}   upstream backlog {back}", fill=(230, 232, 236), font=fs)
        d.text((10, 122), "skill:", fill=(180, 185, 195), font=fs)
        d.text((60, 122), st["phase"][:30], fill=(150, 220, 150), font=fs)
        y0, ta = 160, t - 60

        def X(x):
            return 10 + (x - ta) / 60 * 280

        d.text((10, y0 - 16), "last 60 s: spindle / arm", fill=(180, 185, 195), font=fs)
        ev = cell.m.events
        sts = [e["t"] for e in ev if e["event"] == "CYCLE_START"]
        dns = [e["t"] for e in ev if e["event"] == "CYCLE_DONE"] + ([t] if cell.m.cycle is not None else [])
        for a, b in zip(sts, dns, strict=False):
            if b > ta:
                d.rectangle([X(max(a, ta)), y0, X(b), y0 + 14], fill=(47, 158, 68))
        cur = [{"action": st["cur"], "t0": st["t_cur"], "t1": t}] if st["cur"] else []
        for r in cell.skill_log + cur:
            if r["t1"] > ta:
                d.rectangle([X(max(r["t0"], ta)), y0 + 22, X(r["t1"]), y0 + 36],
                            fill=SK_COL.get(r["action"], "#888888"))
        for i, (k, c) in enumerate(SK_COL.items()):
            d.rectangle([10 + 58 * i, y0 + 48, 20 + 58 * i, y0 + 58], fill=c)
            d.text((24 + 58 * i, y0 + 46), k, fill=(200, 202, 206), font=fs)
        # 累積產出曲線
        gx0, gy0, gw, gh = 10, 285, 280, 60
        d.rectangle([gx0, gy0 - gh, gx0 + gw, gy0], outline=(70, 75, 85))
        d.text((gx0 + 4, gy0 - gh + 2), "cumulative output", fill=(160, 165, 175), font=fs)
        ts = sorted(x["t"] - cell.t0 for x in cell.done_log)
        if ts:
            pts = [(gx0 + gw * min(x / DEMO_T, 1), gy0 - gh * min((i + 1) / 30, 1)) for i, x in enumerate(ts)]
            pts = [(gx0, gy0)] + pts + [(gx0 + gw * min(tt / DEMO_T, 1), pts[-1][1])]
            d.line(pts, fill=(150, 220, 150), width=2)
        return np.asarray(im)

    def grab():
        t = s.t
        v0 = s.sim.render(target=(0.22, 0.10, 0.12), eye=(1.20, 1.05, 1.00), size=SIZE, fov=50, yaw=40)
        v1 = s.sim.render(target=(0.30, 0.15, 0.10), eye=(-0.60, -0.10, 1.25), size=SIZE, fov=60, yaw=-150)
        frames.append(np.hstack([lab(v0, "T305a shift: belt -> sort/tend -> pallet", f"t = {t - cell.t0:5.1f} s"),
                                 lab(v1, "view: belt / machine / pallet / bins", st["phase"][:24]), panel(t)]))
        ftimes.append(t - cell.t0)

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        if st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(s.t - cell.t0)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(st["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
        if s.t - st["last"] >= FRAME_DT - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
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
    skills = [{"action": r["action"], "t0": r["t0"] - cell.t0, "t1": r["t1"] - cell.t0, "ok": r["ok"]}
              for r in cell.skill_log]
    cyc = [(e["t"] - cell.t0, e["event"]) for e in cell.m.events if e["event"] in ("CYCLE_START", "CYCLE_DONE")]
    cell.close()
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=15, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((550, 150), Image.LANCZOS) for x in frames[::6]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=250, loop=0, optimize=True)
    ft = np.array(ftimes)

    def at(t):
        return int(min(len(frames) - 1, np.searchsorted(ft, t)))

    def first(act, pred=lambda r: True):
        return next((r for r in skills if r["action"] == act and pred(r)), None)

    keys = {}
    r = first("sort")
    keys["key_belt_pick"] = r["t0"] + 2.5 if r else 20.0
    r = first("unload")
    keys["key_pallet"] = r["t1"] - 2.0 if r else 60.0
    r = first("load", lambda r: r["t0"] > 30)
    keys["key_load"] = r["t0"] + 4.0 if r else 90.0
    keys["key_end"] = 1e9
    for nm, tt in keys.items():
        Image.fromarray(frames[at(tt)]).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    # 關節曲線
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
    for r in skills:
        for a in ax:
            a.axvspan(r["t0"], r["t1"], color=SK_COL.get(r["action"], "#888"), alpha=0.12, lw=0)
    ax[3].set_xlabel("t [s]（底色 = 技能：藍 上料／淺藍 下料＋碼垛／橘 分類／紅 補料／灰 等待）")
    fig.suptitle(f"T305a 示範班次（seed 1, T_a = 15 s, T_m = 30 s, {DEMO_T:.0f} s）關節角／速度／力矩／追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
    plt.close(fig)
    # 甘特圖
    fig, ax = plt.subplots(figsize=(11, 2.6))
    sts = [x for x, e in cyc if e == "CYCLE_START"]
    dns = [x for x, e in cyc if e == "CYCLE_DONE"]
    for a, b in zip(sts, dns + [DEMO_T] * (len(sts) - len(dns)), strict=False):
        ax.barh(1, b - a, left=a, color="#2f9e44", height=0.6)
    for r in skills:
        ax.barh(0, r["t1"] - r["t0"], left=r["t0"], color=SK_COL.get(r["action"], "#888"), height=0.6,
                edgecolor="none" if r["ok"] else "k")
    ax.set_yticks([0, 1], ["手臂技能", "主軸加工"])
    ax.set_xlabel("t [s]")
    ax.set_xlim(0, DEMO_T)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SK_COL.values()]
    ax.legend(hs, list(SK_COL), ncol=5, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.35))
    ax.set_title("T305a 示範班次甘特圖（飽和條件：機台為瓶頸，加工中手臂做補料/分類）", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_gantt.png", dpi=110)
    plt.close(fig)
    demo = {k: m[k] for k in ("finished", "sorted", "output", "n_arrived", "n_sched", "n_blocked", "machine_util",
                              "cycle_interval", "arm_util", "n_exchange", "pallet_err_xy_max", "torque_util",
                              "alarms", "operator", "errors", "pretouch_stops")}
    demo.update(skills=skills, cycles=cyc, n_frames=len(frames), frame_dt=FRAME_DT, T=DEMO_T,
                max_err_mrad=float(np.max(rec["err"]) * 1e3),
                max_tau_ratio=float(np.max(np.abs(np.array(rec["tau"])) / _tau_max())), keys=keys)
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, default=float))
    print("demo", {k: demo[k] for k in ("finished", "sorted", "n_frames", "max_err_mrad", "max_tau_ratio")})


def _tau_max():
    from sixaxis.robot import SixAxisRobot

    return np.asarray(SixAxisRobot().tau_max, float)


# ====================================================================== 圖
def plots():
    res = json.loads((DATA / f"{TAG}.json").read_text())
    runs, summ = res["runs"], res["summary"]
    T = res["T_shift"]
    # 1. 累積產出＋模型斜率
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, cond in zip(axs, ("balanced", "saturated"), strict=True):
        sm = summ.get(cond)
        if sm is None:
            continue
        for r in [r for r in runs if r["cond"] == cond]:
            ft = np.sort(r["fin_times"])
            ax.step(np.r_[0, ft, T], np.r_[0, np.arange(1, len(ft) + 1), len(ft)], where="post",
                    color=COND_COL[cond], lw=1.2, alpha=0.8, label=f"成品 seed {r['seed']}")
        md = sm["model"]
        t0 = res["steady_from"]
        n0 = np.mean([sum(1 for x in r["fin_times"] if x <= t0) for r in runs if r["cond"] == cond])
        ax.plot([t0, T], [n0, n0 + md["X_r"] * (T - t0)], "k--", lw=1.2,
                label=f"模型 X_r = {md['X_r'] * 60:.2f}/min（瓶頸：{md['bottleneck']}）")
        ax.set_title(f"{cond}：T_a = {res['conds'][cond]['T_a']:.0f} s", fontsize=10)
        ax.set_xlabel("班次時間 [s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axs[0].set_ylabel("累積碼垛成品數")
    fig.suptitle("T305a 30 分鐘班次累積產出 vs 產能模型（虛線：穩態斜率 min(λ_r, 1/T_c, 手臂)）", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_output.png", dpi=110)
    plt.close(fig)
    # 2. 時間序列（每條件 seed 1）
    fig, axs = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    for ax, cond in zip(axs, ("balanced", "saturated"), strict=True):
        r = next((r for r in runs if r["cond"] == cond and r["seed"] == 1), None)
        if r is None:
            continue
        se = r["series"]
        t = [x["t"] for x in se]
        for key, c, lb in (("wip", "k", "在製品"), ("belt", "#1971c2", "輸送帶上件數"),
                           ("tray", "#e03131", "料盤胚料"), ("backlog", "#f08c00", "上游積壓（未能入料）")):
            ax.step(t, [x[key] for x in se], where="post", color=c, lw=1.1, label=lb)
        ax.set_ylabel(cond)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=4, loc="upper left")
    axs[1].set_xlabel("班次時間 [s]")
    fig.suptitle("T305a 在製品／輸送帶／料盤緩衝／上游積壓（seed 1，5 s 取樣）", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_series.png", dpi=110)
    plt.close(fig)
    # 3. 流程時間分佈
    fig, ax = plt.subplots(figsize=(9, 3.8))
    data, labels, cols = [], [], []
    for cond in ("balanced", "saturated"):
        for c in ("red", "blue", "green"):
            v = [x for r in runs if r["cond"] == cond for x in r["flow"][c]]
            if v:
                data.append(v)
                labels.append(f"{cond[:3]}\n{c}")
                cols.append(COND_COL[cond])
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True)
    for p, c in zip(bp["boxes"], cols, strict=True):
        p.set_facecolor(c)
        p.set_alpha(0.35)
    ax.set_ylabel("流程時間（入料 → 完成）[s]")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("T305a 流程時間分佈（紅＝輸送帶 → 料盤/機台 → 碼垛；藍/綠＝輸送帶 → 料箱）", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_flow.png", dpi=110)
    plt.close(fig)
    # 4. 模型 vs 量測
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    conds = [c for c in ("balanced", "saturated") if c in summ]
    x = np.arange(len(conds))
    meas = [summ[c]["agg"]["steady_rate_fin"]["mean"] * 60 for c in conds]
    err = [summ[c]["agg"]["steady_rate_fin"]["sd"] * 60 for c in conds]
    pred = [np.mean([q["X_r_model_real"] for q in summ[c]["per_seed"]]) * 60 for c in conds]
    axs[0].bar(x - 0.18, meas, 0.36, yerr=err, color="#495057", label="量測（300–1800 s）")
    axs[0].bar(x + 0.18, pred, 0.36, color="#adb5bd", label="模型（實際到達序列）")
    axs[0].set_title("穩態成品產出率 [件/min]", fontsize=10)
    mc = [summ[c]["agg"]["cycle_interval"]["mean"] for c in conds]
    mce = [summ[c]["agg"]["cycle_interval"]["sd"] for c in conds]
    axs[1].bar(x - 0.18, mc, 0.36, yerr=mce, color="#495057", label="量測平均完工間隔")
    axs[1].bar(x + 0.18, [summ[c]["T_c_model"] for c in conds], 0.36, color="#adb5bd", label="T_c 元件模型")
    axs[1].set_title("機台週期 [s]", fontsize=10)
    li = [summ[c]["agg"]["lam_in_meas"]["mean"] * 60 for c in conds]
    lie = [summ[c]["agg"]["lam_in_meas"]["sd"] * 60 for c in conds]
    axs[2].bar(x - 0.18, li, 0.36, yerr=lie, color="#495057", label="量測入料率（300–1800 s）")
    axs[2].bar(x + 0.18, [summ[c]["model"]["lam_in"] * 60 for c in conds], 0.36, color="#adb5bd",
               label="模型 λ_in = min(1/T_a, X_r/p_r)")
    axs[2].set_title("輸送帶入料率 [件/min]", fontsize=10)
    for a in axs:
        a.set_xticks(x, conds)
        a.grid(alpha=0.3, axis="y")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_model.png", dpi=110)
    plt.close(fig)
    print("plots done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if a.anim:
        animate()
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
