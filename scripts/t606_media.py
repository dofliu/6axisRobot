"""T606 圖表與動畫。

--anim ：試驗台三欄並排（ssm／dir／dirn）離屏渲染 → docs/media/<TAG>.mp4/.gif、關鍵畫面、關節曲線：
  (a) 闖入：人員以 1.6 m/s 由 270° 方位直線走向基座（dirn 的反例）；(b) 相鄰工位作業（near，v_h = 1.2 m/s、停留 12 s）。
--pose ：班次工作站中人員站在料箱 B／棧板站位時，手臂在門外點與等待姿態的俯視圖。
--plots：由 docs/test-reports/data/<TAG>.json 與 data/t606_runs/ 畫圖。

用法：PYTHONPATH=.:scripts python3 scripts/t606_media.py [--anim] [--pose] [--plots]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402
import t606_report as T  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sixaxis import ssm  # noqa: E402

TAG, MEDIA = T.TAG, Path("docs/media")
SIZE, FRAME_DT = (400, 300), 0.1
COL = {"ssm": "#4263eb", "tight": "#868e96", "dir": "#2b8a3e", "dirn": "#c92a2a", "dirc": "#e67700", "none": "#adb5bd"}
NAME = {"ssm": "ssm（不分方向，T306b）", "tight": "ssm＋不重複計入反應位移", "dir": "dir（沿路徑驗證）", "dirn": "dirn（最近點速度分量）",
        "dirc": "dir＋等待姿態", "none": "none（不減速）"}
SEG = {"intrude": ("in270", 1.6, 1.3, 2), "near": ("near", 1.2, 0.0, 4)}
EYE = {"intrude": ((-1.2, 1.7, 1.5), (0.2, -0.1, 0.3)), "near": ((-1.4, 1.3, 1.4), (0.35, -0.25, 0.3))}


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def episode(arg):
    seg, policy = arg
    scen, v_h, t0, n = SEG[seg]
    cfg = replace(ssm.SSMConfig(), v_max=0.95)
    humans = [ssm.intrude_path(np.radians(float(scen[2:])), v_h, t0=t0) if scen.startswith("in")
              else ssm.SCENARIOS[scen](v_h, t0)]
    b = ssm.SSMBench(policy, humans, cfg, seed=0, render=True)
    s, lay, font = b.s, b.layer, _font(13)
    frames, st, worst = [], {"next": 0.0}, {"S": 9.0}
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    pre, orig = s.wc.pre_step, s._arm_torque

    def pre_cb():
        pre()
        worst["S"] = min(worst["S"], lay.min_S_moving)
        if s.t + 1e-9 < st["next"]:
            return
        st["next"] += FRAME_DT
        im = Image.fromarray(s.sim.render(eye=EYE[seg][0], target=EYE[seg][1], size=SIZE, fov=50, yaw=20))
        dr = ImageDraw.Draw(im)
        bad = lay.min_S_moving < cfg.C
        dr.rectangle([0, 0, SIZE[0], 38], fill=(120, 20, 20) if bad else (20, 22, 26))
        dr.text((6, 3), f"{policy}   t = {s.t:4.1f} s   transfers {len(b.t_done)}/{n}   speed x{lay.alpha:4.2f}",
                fill=(255, 255, 255), font=font)
        m = f"{lay.min_S_moving:5.2f} m" if np.isfinite(lay.min_S_moving) else "-"
        dr.text((6, 20), f"distance {lay._last_S:5.2f} m   min while moving {m}" + ("  < C" if bad else ""),
                fill=(235, 235, 235), font=font)
        frames.append(np.asarray(im))

    def tau_rec():
        tau = orig()
        if policy == "dir" and seg == "near" and int(round(s.t / s.dt)) % 5 == 0:
            q, qd = s.sim.get_state()
            for k, v in (("q", q), ("qd", qd), ("tau", tau), ("err", s._q_cmd - q)):
                rec[k].append(np.asarray(v).tolist())
            rec["t"].append(s.t)
        return tau

    s.wc.pre_step, s._arm_torque = pre_cb, tau_rec
    try:
        out = b.run(n, 120.0)
        log = {k: list(map(float, v)) for k, v in lay.log.items()}
        return {"seg": seg, "policy": policy, "frames": frames, "log": log, "rec": rec if rec["t"] else None,
                "out": {k: out[k] for k in ("ok", "t_done", "min_S_moving", "n_contact_moving", "t_end")}}
    finally:
        b.close()


def animate():
    pols = ("ssm", "dir", "dirn")
    with Pool(3) as p:
        R = {(r["seg"], r["policy"]): r for r in p.map(episode, [(s, q) for s in SEG for q in pols], chunksize=1)}
    allf, keys = [], {}
    for seg in SEG:
        F = [R[(seg, q)]["frames"] for q in pols]
        L = max(len(f) for f in F)
        txt = {"intrude": "person walks 1.6 m/s straight at the robot base",
               "near": "person works 12 s at the neighbouring station"}[seg]
        head = Image.new("RGB", (3 * SIZE[0], 26), (12, 14, 18))
        ImageDraw.Draw(head).text((6, 5), f"T606 SSM directed motion | {txt}   (ssm: undirected, dir: path-verified, "
                                  "dirn: naive nearest-point component)", fill=(255, 255, 255), font=_font(14))
        fr = [np.vstack([np.asarray(head), np.hstack([f[min(i, len(f) - 1)] for f in F])]) for i in range(L)]
        keys[seg] = fr
        allf += fr + [fr[-1]] * 10
    imageio.mimsave(MEDIA / f"{TAG}.mp4", allf, fps=10, macro_block_size=None, quality=6)
    h, w = allf[0].shape[:2]
    gif = [Image.fromarray(x).resize((w * 2 // 3, h * 2 // 3), Image.LANCZOS) for x in allf[::4]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=400, loop=0, optimize=True)
    # 關鍵畫面：dirn 運動中距離最小的時刻；near 段人員停留中
    L = R[("intrude", "dirn")]["log"]
    S, mv = np.array(L["S"]), np.array(L["moving"]) > 0.5
    k = int(np.array(L["t"])[int(np.argmin(np.where(mv, S, 9.0)))] / FRAME_DT) + 1
    Image.fromarray(keys["intrude"][min(k, len(keys["intrude"]) - 1)]).quantize(128).save(
        MEDIA / f"{TAG}_key_counterexample.png", optimize=True)
    Image.fromarray(keys["near"][min(110, len(keys["near"]) - 1)]).quantize(128).save(MEDIA / f"{TAG}_key_near.png",
                                                                                      optimize=True)
    T.dump("demo", {f"{a}_{q}": {k: R[(a, q)][k] for k in ("out", "log", "rec")} for a, q in R})


def pose():
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssmshift import ACCESS, Q_CLEAR, CobotShiftCell, CrewConfig

    c = CobotShiftCell(scfg=ShiftConfig(seed=0, T_shift=10.0), fcfg=FaultConfig(rate_h=0.0),
                       crew=CrewConfig(policy="ssm", visible=True))
    ims = []
    try:
        q_out = c._q()
        for st in ("binB", "pallet"):
            for nm, q in (("door point (T306b)", q_out), ("clear pose (T606)", np.array(Q_CLEAR))):
                c.s.sim.set_state(q)
                c.layer.place(0, ACCESS[st].stand)
                c.layer._t_sync = -1.0
                S = ssm.separation(c.layer.wcid, c.layer.warm, c.layer.humans[0].body, c.layer._sync())
                im = Image.fromarray(c.s.sim.render(eye=(0.2, -0.05, 9.0), target=(0.2, 0.05, 0.0), size=(480, 400),
                                                    fov=17))
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, 480, 24], fill=(20, 22, 26))
                dr.text((6, 4), f"person at {st}, arm at {nm}: distance {S:.3f} m", fill=(255, 255, 255), font=_font(13))
                ims.append(np.asarray(im))
    finally:
        c.close()
    im = np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])])
    Image.fromarray(im).quantize(128).save(MEDIA / f"{TAG}_pose.png", optimize=True)


# ====================================================================== 圖
def save(fig, nm):
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_{nm}.png", dpi=110)
    plt.close(fig)


def plots():
    M = json.loads(T.OUT.read_text())
    C, S0 = M["C"], M["S0"]
    # 1. 證偽試驗：最小分離距離的累積分布
    rows = T.load("kin")["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for p in T.POL_KIN:
        m = np.sort([r[f"{p}_{h}"][0] for r in rows for h in ("chase", "line") if np.isfinite(r[f"{p}_{h}"][0])])
        for a in ax:
            a.plot(m, np.arange(1, len(m) + 1) / len(m), color=COL[p], lw=1.8, label=NAME[p],
                   ls="--" if p == "tight" else "-")
    for a in ax:
        a.axvline(C, color="k", ls=":", lw=1)
        a.set_xlabel("運動中最小真值分離距離 [m]")
    ax[0].text(C + 0.01, 0.03, f"C = {C:.3f} m", fontsize=9)
    ax[0].set(ylabel="累積比例", title="證偽試驗：人員追趕或直衝（1.6 m/s，量測恆高估 50 mm）", xlim=(-0.3, 1.0))
    ax[1].set(title="放大：C 附近", xlim=(0.19, 0.32), ylim=(0, 0.6))
    ax[0].legend(fontsize=8, loc="lower right")
    save(fig, "falsify")

    # 2. 速度上限與幾何
    V, B = M["table"]["vlim"], M["table"]["S"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})
    from sixaxis.ssmdir import directed_limit

    cfg = ssm.SSMConfig(v_max=T.V_MAX)
    x = np.linspace(0.3, 2.5, 111)
    ax[0].plot(x, [ssm.v_limit(s, cfg) for s in x], color=COL["ssm"], lw=2, label="不分方向（T306a）")
    for s, c, nm in ((1.0, "#d9480f", "正對人員"), (0.0, "#2b8a3e", "切向"), (-1.0, "#5f3dc4", "遠離")):
        ax[0].plot(x, [directed_limit(q, cfg, s) for q in x], color=c, lw=1.5, label=f"方向性：{nm}")
    ax[0].axvline(S0, color="k", ls=":", lw=1)
    ax[0].text(S0 + 0.02, 2.3, f"S₀ = {S0:.3f} m", fontsize=9)
    ax[0].set(ylim=(0, 2.6), xlabel="分離距離 S [m]", ylabel="允許的機器人速度上限 [m/s]", title="速度上限（等速直線近似）")
    ax[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.12, 0.88))
    st, po = list(B), list(next(iter(B.values())))
    A = np.array([[min(B[s][p]["L1"], B[s][p]["L2+"]) for p in po] for s in st])
    im = ax[1].imshow(A, cmap="RdYlGn", vmin=0.1, vmax=0.8, aspect="auto")
    zh = {"pallet": "棧板", "belt": "輸送帶", "binA": "料箱 A", "binB": "料箱 B", "machine": "機台"}
    for i, s in enumerate(st):
        for j, p in enumerate(po):
            b = B[s][p]
            l1 = b["L1"] <= b["L2+"]
            ax[1].text(j, i, f"{A[i, j]:.2f}" + ("*" if l1 else ""), ha="center", va="center", fontsize=10,
                       weight="bold" if A[i, j] < S0 else "normal")
    ax[1].set_xticks(range(len(po)), po, fontsize=9)
    ax[1].set_yticks(range(len(st)), [f"{zh[s]}\n（L1 {B[s]['門外點']['L1']:.2f}）" for s in st], fontsize=9)
    ax[1].set(xlabel="手臂位置", ylabel="人員站位（與肩部外殼的距離）",
              title=f"分離距離 [m]；粗體＜ S₀ = {S0:.3f}（不能啟動）；*＝最近的是肩部外殼")
    fig.colorbar(im, ax=ax[1], shrink=0.9)
    save(fig, "geometry")

    # 3. 試驗台
    V = M["bench"]["visits"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    zs = {"A_visit": "共用工作點 A", "B_visit": "共用工作點 B", "near": "相鄰工位", "pass": "路過"}
    for i, p in enumerate(("ssm", "dir", "dirn")):
        for j, sc in enumerate(T.SCEN):
            v = V[f"{sc}_{p}"]
            ax.bar(j + (i - 1) * 0.26, v["mean"], 0.24, color=COL[p], label=NAME[p] if j == 0 else None,
                   alpha=0.45 if p == "dirn" else 0.9)
            ax.plot([j + (i - 1) * 0.26] * len(v["loss"]), v["loss"], "k.", ms=4)
            ax.text(j + (i - 1) * 0.26, max(v["loss"]) + 0.25, f"{v['min_S_moving']:.2f} m", ha="center", fontsize=7.5,
                    color="#c92a2a" if v["min_S_moving"] < C else "k")
    ax.set_xticks(range(4), [zs[s] for s in T.SCEN])
    ax.set(ylabel="完成 8 次搬運的時間損失 [s]", title="試驗台（點＝4 個相位；柱上數字＝運動中最小分離距離，紅字 < C）")
    ax.legend(fontsize=8)
    save(fig, "bench")

    # 4. 班次
    if "cells" in M:
        R = {(r["cond"], r["seed"]): r for r in M["cells"]["runs"]}
        seeds = sorted({s for _, s in R})
        fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4))
        cs = ("ssm", "dir", "dirc")
        for i, c in enumerate(cs):
            X = [R[(c, s)] for s in seeds if (c, s) in R]
            l1 = np.mean([x["t_lost_L1"] for x in X])
            s0 = np.mean([x["t_lost_S0"] for x in X])
            tot = np.mean([x["t_lost"] for x in X])
            bt = 0.0
            for v, cc, nm in ((l1, "#495057", "連肩部外殼都 < S₀（與姿態無關）"), (s0 - l1, "#adb5bd", "其他連桿 < S₀"),
                              (tot - s0, COL["dir"], "S ≥ S₀ 的降速")):
                ax[0].bar(i, v, 0.6, bottom=bt, color=cc, label=nm if i == 0 else None)
                ax[0].text(i, bt + v / 2, f"{v:.0f}", ha="center", va="center", color="w" if cc != "#adb5bd" else "k")
                bt += v
        ax[0].set_xticks(range(3), [NAME[c].split("（")[0] for c in cs])
        ax[0].set(ylabel="機器人損失時間 [s／30 分鐘班次]", title="損失時間的組成（種子平均）", ylim=(0, None))
        ax[0].legend(fontsize=8, loc="lower center")
        for k, (key, nm) in enumerate((("t_lost", "損失時間 [s]"), ("output", "總產出 [件]"))):
            for s in seeds:
                ax[k + 1].plot(range(3), [R[(c, s)][key] if (c, s) in R else np.nan for c in cs], "o-", lw=1, ms=5,
                               label=f"種子 {s}")
            ax[k + 1].set_xticks(range(3), [NAME[c].split("（")[0] for c in cs])
            ax[k + 1].set(ylabel=nm, title=f"{nm.split(' ')[0]}：同種子連線")
        ax[1].legend(fontsize=8, ncol=2)
        save(fig, "shift")

    # 5. 時間序列（near）與關節曲線
    D = T.load("demo")
    if D:
        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        for p in ("ssm", "dir"):
            L = D[f"near_{p}"]["log"]
            ax[0].plot(L["t"], L["S"], color=COL[p], lw=1.2, label=NAME[p])
            ax[1].plot(L["t"], L["alpha"], color=COL[p], lw=1.2)
            ax[2].plot(L["t"], L["v"], color=COL[p], lw=1.2)
        ax[0].axhline(S0, color="k", ls=":", lw=0.8)
        ax[0].set(ylabel="分離距離 [m]", ylim=(0, 2.6), title="相鄰工位：同樣的人員路徑，方向性位移讓手臂在遠離或橫向移動時不必降速")
        ax[1].set(ylabel="速度倍率 α")
        ax[2].set(ylabel="機器人速度上界 [m/s]", xlabel="t [s]")
        ax[0].legend(fontsize=8)
        save(fig, "series")
        r = D["near_dir"]["rec"]
        fig, ax = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True)
        for k, (key, lab, sc) in enumerate((("q", "關節角 [rad]", 1), ("qd", "關節速度 [rad/s]", 1),
                                            ("tau", "力矩 [N·m]", 1), ("err", "追蹤誤差 [mrad]", 1e3))):
            Y = np.array(r[key]) * sc
            for j in range(6):
                ax[k].plot(r["t"], Y[:, j], lw=0.8, label=f"J{j + 1}")
            ax[k].set_ylabel(lab)
        ax[0].legend(ncol=6, fontsize=8)
        ax[0].set_title("dir，相鄰工位：關節角／速度／力矩／追蹤誤差")
        ax[3].set_xlabel("t [s]")
        save(fig, "joint_curves")


def main():
    ap = argparse.ArgumentParser()
    for k in ("anim", "pose", "plots"):
        ap.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if a.anim:
        animate()
    if a.pose:
        pose()
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
