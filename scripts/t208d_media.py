"""T208d 圖表與動畫。

1. `--anim`：整合示範（seed 1、T_m = 15 s、守護工作站）同一回合注入 4 個故障：
   第 1 次閉合 no_close 1.2 s、第 4 次抬升（下料）立即失電掉落（δ = 0）、第 3 次取料區下降時物件被推移、第 10 次張開 no_open 1.5 s；
   多視角離屏渲染 → docs/media/<TAG>.mp4/.gif、關鍵畫面 PNG、關節曲線（標出故障/警報/恢復）；
   同一組故障再跑 T208a 原樣（guard=False）只取最終畫面對照。紀錄 data/<TAG>_demo.json。
2. `--plots`：讀 data/<TAG>.json（`scripts/t208d_report.py`）畫結果分類、完工時間代價、理論對照、偵測延遲。

用法：PYTHONPATH=. python3 scripts/t208d_media.py --anim --plots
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

TAG = "2026-12-06_T208d"
MEDIA = Path("docs/media")
DATA = Path("data")
SCEN = ("nominal", "no_close_tr", "no_close_perm", "drop", "no_open_tr", "move")
SC_LABEL = {"nominal": "標稱", "no_close_tr": "暫態 no_close", "no_close_perm": "永久 no_close",
            "drop": "抬升掉落", "no_open_tr": "暫態 no_open", "move": "取料前推移"}
OUT_COL = {"success": "#2b8a3e", "escalated": "#f08c00", "halted": "#868e96", "silent": "#e03131"}
SK_COL = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#ced4da"}


def demo_faults():
    from sixaxis.guard import CellFault

    return (CellFault("no_close", nth=1, duration=1.2), CellFault("drop", nth=4, level=0.0),
            CellFault("move", nth=3, level=0.04), CellFault("no_open", nth=10, duration=1.5))


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def _views(s, size):
    v0 = s.sim.render(target=(0.20, 0.0, 0.15), eye=(1.15, 0.85, 1.05), size=size, fov=50, yaw=30)
    v1 = s.sim.render(target=(0.22, 0.05, 0.10), eye=(-0.55, -0.05, 1.30), size=size, fov=60, yaw=-150)
    return v0, v1


# ====================================================================== 動畫
def animate():
    from sixaxis.guard import GuardCell, GuardConfig
    from sixaxis.taskcell import CellConfig

    font, fs = _font(13), _font(11)
    SIZE = (400, 300)
    frames, ftimes = [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "tau": [0.0] * 6, "k": 0, "cur": None, "t_cur": 0.0}
    cell = GuardCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0, low_release=False, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False), gcfg=GuardConfig(guard=True, recount=False, jam_detect=False),
                     inject=demo_faults(), render=True, inject_static=False)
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

    def events(t):
        ev = []
        for f in cell.inj.stats():
            if f["fired"] and f["t_fire"] <= t:
                ev.append((f["t_fire"], (255, 120, 120), f"FAULT {f['kind']}"))
        for a in cell.alarms:
            if a["kind"] != "no_close" or a.get("attempt") == 1:
                ev.append((a["t"], (255, 200, 90), f"alarm {a['kind']}"))
        for r in cell.recoveries:
            ev.append((r["t"], (120, 220, 140), f"recover {r['kind']}" + (f" ({r['src']})" if "src" in r else "")))
        for o in cell.operator:
            ev.append((o["t"], (255, 90, 90), f"OPERATOR {o['why']}"))
        return sorted(e for e in ev if e[0] <= t)

    def panel(t):
        im = Image.new("RGB", (300, 300), (24, 28, 36))
        d = ImageDraw.Draw(im)
        state, t_rem = cell.machine_state()
        d.text((10, 6), "Task layer + monitors + recovery", fill=(255, 220, 120), font=font)
        d.text((10, 28), f"machine: {state}", fill=(230, 232, 236), font=fs)
        if state in ("BUSY", "STARTING"):
            d.text((150, 28), f"t_rem {t_rem:5.1f} s", fill=(230, 232, 236), font=fs)
        tray = cell.tray_presence()
        d.text((10, 46), "tray: " + " ".join("■" if v else "□" for v in tray), fill=(230, 232, 236), font=fs)
        done = sum(1 for p in cell.out_parts if p.finished)
        nbin = sum(cell.bin_used.values())
        d.text((150, 46), f"out {done}/{cell.n_raw}  bins {nbin}", fill=(230, 232, 236), font=fs)
        sk = f"do_{st['cur']}" if st["cur"] else "-"
        d.text((10, 66), "skill:", fill=(180, 185, 195), font=fs)
        d.text((60, 66), sk, fill=(150, 220, 150), font=fs)
        hs = cell._hold_s
        d.text((150, 66), f"finger s {cell.stroke() * 1e3:4.1f} mm" + (" [hold]" if hs is not None else ""),
               fill=(200, 205, 215), font=fs)
        y = 88
        d.text((10, y), "events (fault / alarm / recovery):", fill=(180, 185, 195), font=fs)
        y += 16
        for te, col, txt in events(t)[-7:]:
            d.text((10, y), f"{te:6.1f}s {txt}"[:44], fill=col, font=fs)
            y += 15
        y0, t0 = 228, t - 60

        def X(tt):
            return 10 + (tt - t0) / 60 * 280

        d.text((10, y0 - 16), "last 60 s: arm skills", fill=(180, 185, 195), font=fs)
        cur = [{"action": st["cur"], "t0": st["t_cur"], "t1": t}] if st["cur"] else []
        for r in cell.skill_log + cur:
            if r["t1"] > t0:
                c = SK_COL.get(r["action"], "#888888")
                d.rectangle([X(max(r["t0"], t0)), y0, X(r["t1"]), y0 + 14], fill=c)
        for te, col, _ in events(t):
            if te > t0:
                d.line([X(te), y0 - 3, X(te), y0 + 17], fill=col, width=2)
        for i, (k, c) in enumerate(SK_COL.items()):
            d.rectangle([10 + 58 * i, y0 + 26, 20 + 58 * i, y0 + 36], fill=c)
            d.text((24 + 58 * i, y0 + 24), k, fill=(200, 202, 206), font=fs)
        d.text((10, 280), "lines: red fault / yellow alarm / green recovery", fill=(170, 175, 185), font=fs)
        return np.asarray(im)

    def grab():
        t = s.t
        v0, v1 = _views(s, SIZE)
        ev = events(t)
        flash = next(((col, txt) for te, col, txt in reversed(ev) if t - te < 2.0), None)
        right = flash[1][:24] if flash else (f"do_{st['cur']}" if st["cur"] else "")
        frames.append(np.hstack([lab(v0, "T208d integrated cell (guarded)", f"t = {t:5.1f} s"),
                                 lab(v1, "view: machine / bench / bins", right,
                                     flash[0] if flash else (150, 190, 255)), panel(t)]))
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
    for nm in ("sk_load", "sk_unload", "sk_sort", "sk_refill"):
        f = getattr(cell, nm)

        def wrap(*a, _f=f, _nm=nm, **k):
            st["cur"], st["t_cur"] = _nm.replace("sk_", ""), s.t
            try:
                return _f(*a, **k)
            finally:
                st["cur"] = None

        setattr(cell, nm, wrap)
    m = cell.run()
    for _ in range(8):
        grab()
    final_guard = _views(s, (640, 480))
    cell.close()
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=12, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((550, 150), Image.LANCZOS) for x in frames[::4]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=333, loop=0, optimize=True)
    ft = np.array(ftimes)

    def at(t):
        return int(min(len(frames) - 1, np.searchsorted(ft, t)))

    fl = {f["kind"]: f for f in m["faults"]}
    keys = {"key_noclose": fl["no_close"]["t_fire"] + 0.9, "key_drop": fl["drop"]["t_fire"] + 0.1,
            "key_reclamp": next((r["t"] for r in m["recoveries"] if r.get("src") == "machine"), 40.0) - 0.2,
            "key_move": (fl["move"]["t_fire"] + 0.2) if fl["move"]["fired"] else 50.0,
            "key_noopen": (fl["no_open"]["t_fire"] + 1.0) if fl["no_open"]["fired"] else 90.0, "key_end": 1e9}
    for nm, tt in keys.items():
        Image.fromarray(frames[at(tt)]).save(MEDIA / f"{TAG}_{nm}.png", optimize=True)
    # 對照：T208a 原樣在同一組故障下的最終畫面
    base = GuardCell(ccfg=CellConfig(policy="bt", seed=1, T_m=15.0, t_limit=300.0, low_release=False, pretouch=False, release_fix=False, seg_fix=False, contact_fix=False), gcfg=GuardConfig(guard=False, recount=False, jam_detect=False),
                     inject=demo_faults(), render=True, inject_static=False)
    mb = base.run()
    final_base = _views(base.s, (640, 480))
    base.close()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for a, img, ttl, mm in ((ax[0], final_base[1], "T208a 原樣（guard=False）", mb),
                            (ax[1], final_guard[1], "T208d 整合（guard=True）", m)):
        a.imshow(img)
        a.axis("off")
        a.set_title(f"{ttl}：結果 {mm['outcome']}、正確 {mm['n_correct']}/{mm['n_items']}、"
                    f"完工 {mm['makespan']:.1f} s", fontsize=10)
    fig.suptitle("同一組 4 個故障（seed 1）的最終狀態")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_final_compare.png", dpi=100)
    plt.close(fig)
    # 關節曲線
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True)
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
    for f in m["faults"]:
        if f["fired"]:
            for a in ax:
                a.axvline(f["t_fire"], color="r", lw=1.2, ls="--")
            ax[0].text(f["t_fire"], ax[0].get_ylim()[1], f["kind"], color="r", fontsize=8, va="top")
    for r in m["recoveries"]:
        for a in ax:
            a.axvline(r["t"], color="g", lw=1.0, ls=":")
    ax[3].set_xlabel("t [s]（紅虛線＝故障、綠點線＝恢復完成；底色＝技能）")
    fig.suptitle("T208d 整合示範（seed 1、4 個故障）關節角／速度／力矩／追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)
    keep = ("outcome", "tree_status", "makespan", "n_correct", "n_items", "faults", "alarms", "recoveries", "operator",
            "skills", "final", "torque_util", "counts")
    demo = {"guard": {k: m[k] for k in keep}, "baseline": {k: mb[k] for k in keep},
            "n_frames": len(frames), "max_err_mrad": float(np.max(rec["err"]) * 1e3),
            "decisions": m["decisions"]}
    with open(DATA / f"{TAG}_demo.json", "w") as f:
        json.dump(demo, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("anim", len(frames), m["outcome"], m["makespan"], "baseline", mb["outcome"], mb["makespan"])


# ====================================================================== 圖表
def plots():
    from sixaxis.guard import open_wait, reclose_needed

    D = json.load(open(DATA / f"{TAG}.json"))
    runs = [r for r in D["runs"] if "exception" not in r]
    # 1. 結果分類
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    w = 0.38
    for i, sc in enumerate(SCEN):
        for j, g in enumerate((False, True)):
            rr = [r for r in runs if r["scenario"] == sc and r["guard"] == g]
            b = 0
            x = i + (j - 0.5) * w
            for oc, c in OUT_COL.items():
                n = sum(r["outcome"] == oc for r in rr)
                ax[0].bar(x, n, w * 0.92, bottom=b, color=c, edgecolor="white", lw=0.5,
                          hatch="//" if g else None, label=oc if (i == 0 and j == 1) else None)
                b += n
            ax[0].text(x, b + 0.15, "G" if g else "A", ha="center", fontsize=8)
            nc = [r["n_correct"] / r["n_items"] for r in rr]
            ax[1].scatter(np.full(len(nc), x) + np.linspace(-0.08, 0.08, len(nc)), nc, s=12,
                          color="#2b8a3e" if g else "#868e96")
            ax[1].plot([x - 0.15, x + 0.15], [np.mean(nc)] * 2, color="k", lw=1.5)
    for a in ax:
        a.set_xticks(range(len(SCEN)), [SC_LABEL[s] for s in SCEN])
        a.grid(axis="y", alpha=0.3)
    ax[0].set_ylabel("回合數（每格 11）")
    ax[0].legend(fontsize=9, loc="upper right", title="A = T208a, G = 整合（斜線）", title_fontsize=8)
    ax[1].set_ylabel("正確完成物件比例（每回合 7 件；橫線 = 平均）")
    fig.suptitle("T208d 結果分類：success／escalated（明確升級）／halted（停住無診斷）／silent（自認完成但錯）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_outcomes.png", dpi=110)
    plt.close(fig)
    # 2. 完工時間代價（相對同 seed 整合標稱）
    nom = {r["seed"]: r["makespan"] for r in runs if r["scenario"] == "nominal" and r["guard"]}
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, sc in enumerate(SCEN[1:]):
        for j, g in enumerate((False, True)):
            v = [r["makespan"] - nom[r["seed"]] for r in runs if r["scenario"] == sc and r["guard"] == g
                 and r["outcome"] == "success"]
            x = i + (j - 0.5) * 0.38
            if v:
                ax.scatter(np.full(len(v), x), v, s=14, color="#2b8a3e" if g else "#868e96",
                           label=("整合" if g else "T208a") if i == 0 else None)
                ax.plot([x - 0.15, x + 0.15], [np.median(v)] * 2, color="k")
    ax.set_xticks(range(len(SCEN) - 1), [SC_LABEL[s] for s in SCEN[1:]])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("完工時間 − 同 seed 標稱 [s]（只計 success）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_overhead.png", dpi=110)
    plt.close(fig)
    # 3. 理論對照
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    rr = [r for r in runs if r["scenario"] == "no_close_tr" and r["guard"] and r["faults"][0]["fired"]]
    Dg = np.linspace(0.3, 3.2, 300)
    ax[0].step(Dg, [reclose_needed(d) for d in Dg], where="post", color="k", lw=1, label="模型 ⌈(D − 0.5 + t_cl)/0.7⌉")
    ax[0].scatter([r["faults"][0]["duration"] for r in rr],
                  [len([a for a in r["alarms"] if a["kind"] == "no_close"]) for r in rr], color="#1971c2", zorder=3,
                  label="實測（失敗閉合數）")
    ax[0].set_xlabel("no_close 持續 D [s]")
    ax[0].set_ylabel("重新閉合次數")
    ax[0].legend(fontsize=8)
    rr = [r for r in runs if r["scenario"] == "no_open_tr" and r["guard"] and r["faults"][0]["fired"]]
    ax[1].step(Dg, [open_wait(d) for d in Dg], where="post", color="k", lw=1, label="模型 ⌈(D − 0.4 + t_op)/0.5⌉·0.5")
    xs, ys = [], []
    for r in rr:
        w_ = [x["waited"] for x in r["recoveries"] if x["kind"] == "wait_open"]
        xs.append(r["faults"][0]["duration"])
        ys.append(w_[0] if w_ else 0.0)
    ax[1].scatter(xs, ys, color="#f08c00", zorder=3, label="實測")
    ax[1].set_xlabel("no_open 持續 D [s]")
    ax[1].set_ylabel("放置點額外等待 [s]")
    ax[1].legend(fontsize=8)
    lat = []
    for r in runs:
        if r["scenario"] == "drop" and r["guard"] and r["faults"][0]["fired"]:
            a = [x["t"] for x in r["alarms"] if x["kind"] == "lost" and x["t"] >= r["faults"][0]["t_fire"] - 1e-9]
            if a:
                lat.append((a[0] - r["faults"][0]["t_fire"]) * 1e3)
    ax[2].hist(lat, bins=np.arange(0, 16, 1), color="#e03131")
    ax[2].set_xlabel("掉落偵測延遲 [ms]（失電張開 → 指行程警報）")
    ax[2].set_ylabel("回合數")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_theory.png", dpi=110)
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
