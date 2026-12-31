"""F002 圖表與動畫：取料最後下降段的「指尖預觸防護下降＋閉合前指間檢查」（新）vs F001 行為（舊）。

1. `--anim`：
   A. 受控推移（`push_trial`）：綠圓柱在指墊下緣離其頂面 30 mm 時被推到指墊正下方。舊：指墊落在圓柱上把它壓倒；
      新：9 ms 內停止、上升。近景兩視角並排；同時記錄 TCP 高度/速度、指墊–物件間隙、接觸力、關節速度/力矩/追蹤誤差。
   B. 受控推移：T208d move seed 4 的推移幾何（沿指墊寬 18 mm、沿閉合軸 13 mm，不在指墊正下方）。
      舊：閉合時先接觸的指墊邊角把圓柱推倒；新：閉合前指間檢查拒絕、上升。
   C. 實際故障回合（T208d move，預設 seed 2）：整回合照常模擬（不加地面，與評估逐位元相同），只渲染推移前後的時間窗。
   → docs/media/2026-12-08_F002.mp4/.gif、關鍵畫面 PNG、關節曲線。
2. `--plots`：讀 data/2026-12-08_F002.json 與 _control.json 畫配對結果、停止距離掃描、指間判據掃描。

用法：PYTHONPATH=.:scripts python3 scripts/f002_media.py --anim --plots [--case 2]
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
from f001_media import _label, _title  # noqa: E402
from PIL import Image  # noqa: E402

TAG = "2026-12-08_F002"
MEDIA = Path("docs/media")
DATA = Path("data")
SIZE = (400, 300)
OUT_COL = {"success": "#2b8a3e", "escalated": "#f08c00", "halted": "#868e96", "silent": "#e03131"}
MODE = {False: "舊（F001）：下降不監控", True: "新（F002）：預觸＋指間檢查"}
MODE_EN = {False: "OLD: unguarded descent", True: "NEW: pre-touch + jaw check"}


def _views(s, xy, size=SIZE):
    x, y = xy
    v0 = s.sim.render(target=(x, y, 0.15), eye=(x + 0.34, y + 0.44, 0.36), size=size, fov=50, yaw=40)
    v1 = s.sim.render(target=(x, y, 0.15), eye=(x + 0.55, y - 0.04, 0.17), size=size, fov=40, yaw=0)
    return v0, v1


def _status(st: dict, c) -> tuple[str, tuple]:
    log = c.pretouch_log[-1] if getattr(c, "pretouch_log", None) else None
    if log and log.get("stopped"):
        if log.get("stage", "descent") == "descent":
            return f"PRE-TOUCH STOP: pad {st['pad_gap'] * 1e3:.0f} mm above object, up", (120, 220, 140)
        return f"JAW CHECK REJECT ({log.get('stage')}): no close, up", (120, 220, 140)
    if st.get("f", 0.0) > 0 and not st.get("closing"):
        return f"PAD ON OBJECT: contact {st['f']:.0f} N", (255, 120, 120)
    if st.get("fired"):
        return f"object pushed at pad gap {st['h_push'] * 1e3:.0f} mm", (255, 200, 90)
    return "descending", (150, 190, 255)


# ====================================================================== A/B 受控推移
def controlled(pretouch: bool, push, h, cls="green"):
    import pybullet as pb

    from sixaxis.pretouch import push_trial

    frames, rec = [], {k: [] for k in ("t", "q", "qd", "tau", "err", "z_tcp", "gap", "f")}
    S = {"last": -1.0, "k": 0, "xy": None, "t0": None, "tau": [0.0] * 6}

    def on_step(c, st):
        s = c.s
        if S["t0"] is None:
            S["t0"] = s.t
            ot = s._arm_torque

            def tau_rec():
                tau = ot()
                S["tau"] = tau.tolist()
                return tau

            s._arm_torque = tau_rec
        if S["xy"] is None:
            S["xy"] = pb.getBasePositionAndOrientation(st["body"], physicsClientId=s.cid)[0][:2]
        S["k"] += 1
        if S["k"] % 5 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(s.t - S["t0"])
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(S["tau"])
            rec["err"].append(float(np.max(np.abs(s._q_cmd - q))))
            rec["z_tcp"].append(float(s.g.tcp_pos()[2]))
            rec["gap"].append(st["pad_gap"])
            rec["f"].append(st["f"])
        # 只渲染最後下降前後（TCP 低於 0.26 m 起）
        if s.g.tcp_pos()[2] < 0.262 and s.t - S["last"] >= 0.05 - 1e-9:
            S["last"] = s.t
            v0, v1 = _views(s, S["xy"])
            txt, col = _status(st, c)
            frames.append(np.hstack([_label(v0, MODE_EN[pretouch], f"t = {s.t - S['t0']:4.2f} s"),
                                     _label(v1, txt[:48], "", col)]))

    out = push_trial(cls, h=h, push=push, pretouch=pretouch, settle=1.0, on_step=on_step)
    rec["t0_abs"] = S["t0"]
    return frames, rec, out


def _pair(a_frames, b_frames, head):
    n = max(len(a_frames), len(b_frames))
    return [np.vstack([head, np.hstack([a_frames[min(i, len(a_frames) - 1)], b_frames[min(i, len(b_frames) - 1)]])])
            for i in range(n)]


# ====================================================================== C. 實際故障回合
def real_case(seed: int, f002: bool, window: tuple, xy: tuple):
    from sixaxis.guard import GuardCell, GuardConfig, scenarios
    from sixaxis.taskcell import CellConfig

    cell = GuardCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0, pretouch=f002, release_fix=False,
                                         ban_fix=False, seg_fix=False, contact_fix=False),
                     gcfg=GuardConfig(guard=True, jam_detect=False), inject=tuple(scenarios(seed)["move"]),
                     inject_static=False)
    s = cell.s
    frames, times = [], []
    st = {"last": -1.0}
    pre0 = s.wc.pre_step

    def pre():
        pre0()
        if window[0] <= s.t <= window[1] and s.t - st["last"] >= 0.1 - 1e-9:
            st["last"] = s.t
            v0, v1 = _views(s, xy)
            log = cell.pretouch_log[-1] if cell.pretouch_log else None
            pr = cell.pick_release[-1] if cell.pick_release else None
            if log and log.get("stopped") and s.t - log["t"] < 3.0:
                txt, col = f"STOP ({log.get('stage')}) → up, re-photograph, re-plan", (120, 220, 140)
            elif pr and s.t - pr["t1"] < 3.0:
                txt, col = (f"grip {'MISS' if not pr['grip_ok'] else 'TILTED'}: tilt {pr['tilt_deg']:.0f}°",
                            (255, 120, 120))
            else:
                txt, col = "", (150, 190, 255)
            frames.append(np.hstack([_label(v0, MODE_EN[f002], f"t = {s.t:5.1f} s"), _label(v1, txt[:48], "", col)]))
            times.append(s.t)

    s.wc.pre_step = pre
    m = cell.run()
    final = np.hstack(_views(s, xy, (560, 420)))
    cell.close()
    return frames, times, m, final


def animate(case_seed: int):
    MEDIA.mkdir(exist_ok=True, parents=True)
    W = 2 * SIZE[0]
    demo = {}
    A, recs = {}, {}
    for f2 in (False, True):
        fr, rec, out = controlled(f2, (0.0, 0.045), 0.03)
        A[f2], recs[f2] = fr, rec
        demo[f"A_{f2}"] = {k: v for k, v in out.items() if k != "pick_release"}
    partA = _pair(A[False], A[True], _title(
        "A. Controlled push UNDER a pad at pad-gap 30 mm (green cylinder).  Left: OLD  |  Right: NEW", 2 * W))
    B = {}
    for f2 in (False, True):
        fr, rec, out = controlled(f2, (0.018, 0.013), 0.05)
        B[f2] = fr
        demo[f"B_{f2}"] = {k: v for k, v in out.items() if k != "pick_release"}
    partB = _pair(B[False], B[True], _title(
        "B. Controlled push INTO the jaw off-centre (18 mm along pad width, 13 mm along closing axis).  OLD | NEW",
        2 * W))
    Image.fromarray(partA[min(len(partA) - 1, 12)]).save(MEDIA / f"{TAG}_key_stop_pair.png", optimize=True)
    Image.fromarray(partA[-1]).save(MEDIA / f"{TAG}_key_stop_end.png", optimize=True)
    Image.fromarray(partB[-1]).save(MEDIA / f"{TAG}_key_jaw_end.png", optimize=True)

    # 關節曲線（A 段）
    fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex="col")
    for j, f2 in enumerate((False, True)):
        rec = recs[f2]
        t = np.array(rec["t"])
        ax[0, j].plot(t, np.array(rec["z_tcp"]) * 1e3, label="TCP z")
        ax[0, j].plot(t, np.array(rec["gap"]) * 1e3, label="指墊下緣 − 圓柱頂（推移後為真值）")
        ax[0, j].axhline(0, color="k", lw=0.8, ls=":")
        ax[0, j].set_ylabel("[mm]")
        ax2 = ax[0, j].twinx()
        ax2.plot(t, rec["f"], color="#e03131", lw=1, label="指墊–圓柱接觸力")
        ax2.set_ylabel("接觸力 [N]", color="#e03131")
        ax[0, j].legend(loc="upper right", fontsize=8)
        ax[0, j].set_title(MODE[f2])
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
        tp = demo[f"A_{f2}"].get("t_stop")
        tf = demo[f"A_{f2}"].get("t_push")
        for a in ax[:, j]:
            if tf is not None:
                a.axvline(tf - rec["t0_abs"], color="#f08c00", lw=0.8, ls="--")
            if tp is not None:
                a.axvline(tp - rec["t0_abs"], color="#2b8a3e", lw=0.8, ls="--")
    fig.suptitle("F002 受控推移 A：推到指墊正下方（指墊下緣離圓柱頂 30 mm 時）——TCP 高度、間隙、接觸力、關節速度/力矩/追蹤誤差")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)

    # C. 實際回合
    D = json.loads((DATA / f"{TAG}.json").read_text())
    by = {r["f002"]: r for r in D["results"] if r["kind"] == "t208d" and r["seed"] == case_seed}
    flt = by[True]["faults"][0]
    t_f = flt["t_fire"]
    win = (t_f - 3.0, t_f + 9.0)
    xy = tuple(flt["from"])
    runs = {}
    for f2 in (False, True):
        runs[f2] = real_case(case_seed, f2, win, xy)
    demo["C"] = {"seed": case_seed, "window": win, "outcome": {str(f): runs[f][2]["outcome"] for f in runs},
                 "same_as_eval": {str(f): runs[f][2]["makespan"] == by[f]["makespan"] for f in runs}}
    partC = _pair(runs[False][0], runs[True][0], _title(
        f"C. T208d move seed {case_seed}: OLD → {runs[False][2]['outcome']}  |  NEW → {runs[True][2]['outcome']}",
        2 * W))
    for f2 in (False, True):
        Image.fromarray(runs[f2][3]).save(MEDIA / f"{TAG}_key_case_{'new' if f2 else 'old'}.png", optimize=True)
    tt = np.array(runs[True][1])
    if len(tt):
        i = int(min(len(partC) - 1, np.searchsorted(tt, t_f + 1.5)))
        Image.fromarray(partC[i]).save(MEDIA / f"{TAG}_key_case_pair.png", optimize=True)

    frames = partA + [partA[-1]] * 8 + partB + [partB[-1]] * 8 + partC + [partC[-1]] * 8
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=10, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((800, 165), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=300, loop=0, optimize=True)
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1, default=str))
    print("frames", len(frames), len(partA), len(partB), len(partC), demo["C"])


# ====================================================================== 圖表
def plots():
    from f002_report import summary

    S = summary()
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    groups = [("t208d_dev", "T208d 推移\nseed 1–22（開發）"), ("t208d_hold", "T208d 推移\nseed 23–44（保留）"),
              ("t304_report_f001", "T304 move\n報告＋F001 保留"), ("t304_hold", "T304 move\nseed+24（保留）")]
    x = np.arange(len(groups))
    for k, (arm, off) in enumerate((("old", -0.2), ("new", 0.2))):
        bottom = np.zeros(len(groups))
        for oc in ("success", "escalated", "silent", "halted"):
            v = np.array([S[g][arm]["outcome"].get(oc, 0) for g, _ in groups], float)
            ax[0].bar(x + off, v, 0.38, bottom=bottom, color=OUT_COL[oc], edgecolor="white",
                      label=oc if k == 0 else None, alpha=1.0 if arm == "new" else 0.55)
            bottom += v
    ax[0].set_xticks(x, [g[1] for g in groups], fontsize=8)
    ax[0].set_ylabel("回合數（左淡＝舊 F001、右深＝新 F002）")
    ax[0].legend(fontsize=8)
    ax[0].set_title("配對結果")
    # 停止距離掃描
    C = S.get("control", {})
    rows = [r for r in C.get("stop", []) if r["pretouch"]]
    for cls, col in (("green", "#2b8a3e"), ("blue", "#1c7ed6"), ("red", "#e03131")):
        rr = sorted([r for r in rows if r["cls"] == cls], key=lambda r: r["h"])
        hh = [r["h_push"] * 1e3 for r in rr]
        gap = [r["gap_true_mm"] if r.get("gap_true_mm") is not None else 0.0 for r in rr]
        ax[1].plot(hh, gap, "o-", color=col, label=f"{cls}：停止後真值間隙")
        for r in rr:
            if r["contact"]:
                ax[1].plot(r["h_push"] * 1e3, 0, "x", color=col, ms=10, mew=2)
        if rr:
            ax[1].fill_between(hh, [r.get("sd_lo_mm", np.nan) for r in rr], [r.get("sd_hi_mm", np.nan) for r in rr],
                               color=col, alpha=0.12)
    hgrid = np.linspace(0, 52, 2)
    ax[1].plot(hgrid, hgrid, "k:", lw=0.8, label="間隙 = h（未前進）")
    ax[1].set_xlabel("推移當下指墊下緣離物件頂 h [mm]")
    ax[1].set_ylabel("[mm]")
    ax[1].set_title("停止距離：真值間隙（點）、預測停止距離帶 s(h)（陰影）、× 接觸", fontsize=10)
    ax[1].legend(fontsize=7)
    # 指間判據
    jr = C.get("jaw", [])
    mk = {"ok": "o", "offcenter": "s", "empty": "^", "knocked": "X"}
    for cls, dx in (("green", -1.2), ("blue", 0.0), ("red", 1.2)):
        for r in [r for r in jr if r["cls"] == cls]:
            ax[2].scatter(r["x_mm"] + dx, r["y_mm"], marker=mk[r["truth"]], s=60,
                          facecolors="none" if r["new_aborted"] else {"green": "#2b8a3e", "blue": "#1c7ed6",
                                                                       "red": "#e03131"}[cls],
                          edgecolors={"green": "#2b8a3e", "blue": "#1c7ed6", "red": "#e03131"}[cls])
    for t, m in mk.items():
        ax[2].scatter([], [], marker=m, color="k", label=f"舊行為閉合結果：{t}")
    ax[2].scatter([], [], marker="o", facecolors="none", edgecolors="k", label="空心＝新行為拒絕（不閉合）")
    ax[2].set_xlabel("推移 x_g（沿指墊寬）[mm]（綠/藍/紅略錯開）")
    ax[2].set_ylabel("推移 y_g（沿閉合軸）[mm]")
    ax[2].set_title("閉合前指間檢查 vs 舊行為閉合結果", fontsize=10)
    ax[2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax[2].set_ylim(-1.5, 16.5)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_results.png", dpi=110)
    plt.close(fig)
    print("plots done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--case", type=int, default=2)
    a = ap.parse_args()
    if a.plots:
        plots()
    if a.anim:
        animate(a.case)


if __name__ == "__main__":
    main()
