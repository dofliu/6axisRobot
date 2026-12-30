"""T607 圖表與動畫。

1. `--anim`：示範段（加工 15 s、無故障、連續 SSM、seed 2、0–330 s；由快速模型挑出人員進場多的一段）基準（每箱走入、原站位）與改善情境
   （每 4 箱走入一次＋站位外移 0.25 m）兩個物理模擬並排離屏渲染，下方為累積產出：實線＝物理模擬、
   虛線＝快速模型（同一組來料與故障序列，事先算好）。人員以物理世界的視覺副本顯示（會改變求解順序，
   示範段與評估班次的軌跡不逐位元相同）。改善情境的關節角／速度／力矩／追蹤誤差存到 CACHE/demo.json。
2. `--plots`：讀 docs/test-reports/data/<TAG>.json 畫圖。

用法：PYTHONPATH=.:scripts python3 scripts/t607_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import t607_whatif as T  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

plt.rcParams.update({"font.sans-serif": ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8bcc2", "axes.grid": True,
                     "grid.color": "#e8eaed", "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": "#191919",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 10})
MEDIA, CACHE, TAG = Path("docs/media"), T.CACHE, T.TAG
PHY, FAST, CLOSED = "#191919", "#257de0", "#f47230"  # 物理＝墨色、快速模型＝藍、解析式＝橘
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eef5fd", "#8bbcf0", "#257de0", "#0f3f78"])
SIZE, FRAME_DT, DEMO_T, DEMO_SEED = (480, 400), 0.5, 330.0, 2
DEMO_KW = {"rate_h": 0.0, "safety": "ssm", "T_m": 15.0, "T_shift": DEMO_T}
DEMO = {"C0": {}, "C_both": {"swap_batch": 4, "stand_off": 0.25}}
CASE_LAB = {"base": "基準（來料 15 s、加工 30 s）", "A_Tm15": "加工 15 s", "A_Tm60": "加工 60 s", "A_Ta10Tm10": "來料 10 s、加工 10 s",
            "A_Ta30": "來料 30 s", "B0": "基準（故障 20 次/h、回應 60 s）", "B_tr15": "回應 15 s", "B_tr180": "回應 180 s",
            "B_r40": "故障 40 次/h", "C0": "基準（SSM、每箱走入）", "C_k4": "每 4 箱走入一次", "C_d25": "站位外移 0.25 m",
            "C_both": "每 4 箱＋外移 0.25 m", "D0": "加工 15 s：SSM、每箱走入", "D_both": "加工 15 s：每 4 箱＋外移 0.25 m"}


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", sz)
    except OSError:
        return ImageFont.load_default()


# ====================================================================== 動畫
def clip(name: str) -> dict:
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssm import SSMConfig
    from sixaxis.ssmshift import CobotShiftCell, CrewConfig
    from sixaxis.whatif import V_MAX, Scenario, shift_config

    font, fs = _font(15), _font(13)
    sc = Scenario(**DEMO_KW, **DEMO[name])
    cell = CobotShiftCell(scfg=shift_config(sc, DEMO_SEED), fcfg=FaultConfig(rate_h=sc.rate_h),
                          crew=CrewConfig(policy="ssm", ssm=SSMConfig(v_max=V_MAX), visible=True, **DEMO[name]), render=True)
    s, L = cell.s, cell.layer
    frames, ft, out_n = [], [], []
    rec = {k: [] for k in ("t", "q", "qd", "tau", "err", "alpha")}
    st = {"last": -1.0, "k": 0, "tau": [0.0] * 6}
    orig, wc_pre = s._arm_torque, s.wc.pre_step

    def tau_rec():
        tau = orig()
        st["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec
    lab = "每箱走入、原站位" if name == "C0" else "每 4 箱走入一次、站位外移 0.25 m"

    def grab():
        t = s.t - cell.t0
        im = Image.fromarray(s.sim.render(target=(0.22, 0.12, 0.1), eye=(0.22, -0.9, 9.0), size=SIZE, fov=15.5, yaw=0))
        d = ImageDraw.Draw(im)
        a = L.target
        col = (46, 160, 67) if a >= 0.999 else ((240, 140, 0) if a > 0 else (201, 42, 42))
        n = sum(1 for x in cell.done_log if x["where"] in ("pallet", "binA", "binB"))
        d.rectangle([0, 0, SIZE[0], 48], fill=(20, 22, 26))
        d.rectangle([SIZE[0] - 18, 6, SIZE[0] - 6, 42], fill=col)
        d.text((8, 4), lab, fill=(255, 220, 120), font=font)
        d.text((8, 26), f"t = {t:5.1f} s   產出 {n} 件   人員進場 {len(cell.hjobs)} 次   手臂損失 {L.t_lost:4.1f} s", fill=(235, 238, 242), font=fs)
        frames.append(np.asarray(im))
        ft.append(t)
        out_n.append(n)

    def pre():
        wc_pre()
        st["k"] += 1
        if name == "C_both" and st["k"] % 10 == 0:
            q, qd = s.sim.get_state()
            for k, v in (("t", s.t - cell.t0), ("q", q.tolist()), ("qd", qd.tolist()), ("tau", st["tau"]),
                         ("err", float(np.max(np.abs(s._q_cmd - q)))), ("alpha", L.alpha)):
                rec[k].append(v)
        if s.t - st["last"] >= FRAME_DT - 1e-9:
            st["last"] = s.t
            grab()

    s.wc.pre_step = pre
    try:
        m = cell.run()
    finally:
        cell.close()
    return {"name": name, "frames": frames, "t": ft, "n": out_n, "rec": rec, "finished": m["finished"], "sorted": m["sorted"],
            "n_entries": m["n_entries"], "jobs": m["jobs"], "t_lost": m["ssm"]["t_lost"], "min_S_moving": m["ssm"]["min_S_moving"]}


def fast_curve(name: str) -> np.ndarray:
    """快速模型的累積產出時刻（成品＋分類；多次抽樣的平均曲線）。"""
    from sixaxis.whatif import Components, Scenario, fast_shift

    sc = Scenario(**DEMO_KW, **DEMO[name])
    c, tg = Components.load(), np.arange(0.0, DEMO_T + 1e-9, 1.0)
    R = [fast_shift(sc, DEMO_SEED, c, i) for i in range(20)]
    return np.mean([np.searchsorted(np.sort(r["fin_times"] + r["sort_times"]), tg, side="right") for r in R], axis=0)


def strip(R: dict, F: dict, w: int, h: int = 190) -> tuple:
    """下方累積產出圖（靜態底圖＋回傳座標換算，逐格加時間線）。"""
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    tg = np.arange(0.0, DEMO_T + 1e-9, 1.0)
    for k, col in (("C0", "#8a8f98"), ("C_both", FAST)):
        ax.plot(tg, F[k], "--", color=col, lw=1.4)
        ax.step(R[k]["t"], R[k]["n"], where="post", color=col, lw=2)
        up = R[k]["n"][-1] >= R["C0" if k == "C_both" else "C_both"]["n"][-1] if k == "C_both" else False
        ax.annotate("改善" if k == "C_both" else "基準", (DEMO_T, R[k]["n"][-1]), xytext=(6, 3 if up else -11), textcoords="offset points",
                    fontsize=11, color=col if k == "C_both" else "#444444")
    ax.plot([], [], "-", color="#444444", lw=2, label="物理模擬")
    ax.plot([], [], "--", color="#444444", lw=1.4, label="快速模型（事先算好）")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    top = max(max(r["n"]) for r in R.values())
    ax.set(xlim=(0, DEMO_T), ylim=(-1, 1.18 * top), ylabel="累積產出 [件]", xlabel="班次時間 [s]")
    fig.subplots_adjust(left=0.065, right=0.955, top=0.96, bottom=0.25)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = (ax.transData.transform((t, 0))[0] for t in (0.0, DEMO_T))
    y1, y0 = (h - ax.transAxes.transform((0, u))[1] for u in (0, 1))
    plt.close(fig)
    return img, x0, x1, int(y0), int(y1)


def animate():
    MEDIA.mkdir(parents=True, exist_ok=True)
    with Pool(2) as p:
        R = {r["name"]: r for r in p.map(clip, list(DEMO))}
    F = {k: fast_curve(k) for k in DEMO}
    base, x0, x1, y0, y1 = strip(R, F, 2 * SIZE[0])
    n = max(len(r["frames"]) for r in R.values())
    allf = []
    for i in range(n):
        a = np.hstack([R[k]["frames"][min(i, len(R[k]["frames"]) - 1)] for k in DEMO])
        b = base.copy()
        x = int(x0 + (x1 - x0) * min(R["C0"]["t"][min(i, len(R["C0"]["t"]) - 1)] / DEMO_T, 1.0))
        b[y0:y1, x + 1:int(x1) + 1] = (0.35 * b[y0:y1, x + 1:int(x1) + 1] + 0.65 * 255).astype(np.uint8)
        b[y0:y1, x:x + 2] = (201, 42, 42)
        allf.append(np.vstack([a, b]))
    imageio.mimsave(MEDIA / f"{TAG}.mp4", allf, fps=14, macro_block_size=None, quality=6)
    h, w = allf[0].shape[:2]
    gif = [Image.fromarray(x).resize((int(w * 0.6), int(h * 0.6)), Image.LANCZOS) for x in allf[::7]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=250, loop=0, optimize=True)
    for nm, tk in (("visit", next((j["t_arrive"] + 1.0 for j in R["C0"]["jobs"]), 80.0)), ("end", DEMO_T - 1.0)):
        k = int(min(n - 1, np.searchsorted(R["C0"]["t"], tk)))
        Image.fromarray(allf[k]).save(MEDIA / f"{TAG}_key_{nm}.png", optimize=True)
    out = {k: {x: R[k][x] for x in ("finished", "sorted", "n_entries", "t_lost", "min_S_moving", "t", "n")} | {"fast": F[k].tolist()} for k in R}
    (CACHE / "demo.json").write_text(json.dumps(out | {"rec": R["C_both"]["rec"]}, default=float))
    print({k: {x: out[k][x] for x in ("finished", "sorted", "n_entries", "t_lost", "min_S_moving")} for k in R}, {k: float(F[k][-1]) for k in F})


# ====================================================================== 圖表
def save(fig, nm):
    f = MEDIA / f"{TAG}_{nm}.png"
    fig.savefig(f, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    Image.open(f).convert("RGB").quantize(colors=128).save(f, optimize=True)


def dots(ax, names, M, key, ref=None):
    """水平點圖：物理平均＋95 % t 區間（截到圖框）、快速模型、解析式。"""
    for i, k in enumerate(names):
        x = M["compare"][k][key] if key == "output" else M["compare"][k]["delta"]
        ax.plot([x["sim"] - x["half"], x["sim"] + x["half"]], [i, i], color="#b8bcc2", lw=5, solid_capstyle="round", zorder=1)
        ax.plot(x["vals"], [i] * len(x["vals"]), "|", color=PHY, ms=9, zorder=2)
        ax.plot(x["sim"], i, "o", color=PHY, ms=9, mec="white", mew=1.5, zorder=3)
        ax.plot(x["fast"], i + 0.24, "D", color=FAST, ms=8, mec="white", mew=1.2, zorder=4)
        ax.plot(x["closed"], i - 0.24, "s", color=CLOSED, ms=7.5, mec="white", mew=1.2, zorder=4)
    ax.set_yticks(range(len(names)), [CASE_LAB[k] for k in names])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)


def legend(ax, **kw):
    ax.plot([], [], "o", color=PHY, ms=8, label="物理模擬（3 種子平均；灰色＝95 % t 區間、短線＝各種子）")
    ax.plot([], [], "D", color=FAST, ms=7, label="快速模型")
    ax.plot([], [], "s", color=CLOSED, ms=7, label="解析式")
    ax.legend(frameon=False, **kw)


def plots():
    M = json.loads(T.OUT.read_text())
    K = list(M["compare"])
    # 1. 總產出：物理 vs 預測
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    dots(ax, K, M, "output")
    ax.set(xlabel="30 分鐘班次的總產出 [件]", xlim=(18, 134))
    for y in (4.5, 8.5):
        ax.axhline(y, color="#d5d8dc", lw=1)
    legend(ax, loc="upper center", bbox_to_anchor=(0.36, -0.1), ncol=3, fontsize=9)
    save(fig, "output")
    # 2. 相對基準的變化
    D = [k for k in K if "delta" in M["compare"][k]]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    dots(ax, D, M, "delta")
    ax.axvline(0, color="#8a8f98", lw=1)
    ax.set(xlabel="總產出相對該組基準的變化 [件]", xlim=(-60, 44))
    legend(ax, loc="upper center", bbox_to_anchor=(0.36, -0.12), ncol=3, fontsize=9)
    save(fig, "delta")
    # 3. 來料 × 加工時間：總產出與瓶頸
    S = M["sweeps"]
    Ta, Tm = S["Ta"], S["Tm"]
    G = {(r["T_a"], r["T_m"]): r for r in S["map"]}
    Z = np.array([[G[a, m]["output"] for a in Ta] for m in Tm])
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    im = ax.imshow(Z, cmap=SEQ, aspect="auto", origin="lower")
    for i, m in enumerate(Tm):
        for j, a in enumerate(Ta):
            ax.text(j, i, f"{Z[i, j]:.0f}\n{T.LABEL[G[a, m]['bottleneck']]}", ha="center", va="center", fontsize=8.5,
                    color="white" if Z[i, j] > 0.62 * Z.max() else "#191919")
    ax.set_xticks(range(len(Ta)), Ta)
    ax.set_yticks(range(len(Tm)), Tm)
    ax.grid(visible=False)
    ax.set(xlabel="平均來料間隔 [s]", ylabel="加工時間 [s]")
    fig.colorbar(im, ax=ax, label="總產出 [件/30 分鐘]（快速模型）", fraction=0.045, pad=0.02).outline.set_visible(False)
    save(fig, "map")
    # 4. 故障率 × 人員回應
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
    lam = sorted({r["rate_h"] for r in S["fault"]})
    trs = sorted({r["t_response"] for r in S["fault"]})
    for tr, col in zip(trs, ("#8bbcf0", "#4b97e6", "#1c62b3", "#0f3f78"), strict=True):
        for ax, q in zip(axs, ("availability", "output"), strict=True):
            y = [next(r[q] for r in S["fault"] if r["rate_h"] == x and r["t_response"] == tr) for x in lam]
            ax.plot(lam, y, "-o", color=col, lw=2, ms=6, mec="white")
            ax.annotate(f"{tr} s", (lam[-1], y[-1]), xytext=(7, -4), textcoords="offset points", fontsize=9)
    axs[0].set(xlabel="故障到達率 [次/h]", ylabel="可用率", xlim=(0, 46))
    axs[1].set(xlabel="故障到達率 [次/h]", ylabel="總產出 [件]", xlim=(0, 46))
    axs[0].set_title("線旁數字＝人員回應時間", fontsize=10, loc="left", color="#666666")
    fig.tight_layout()
    save(fig, "fault")
    # 5. 換箱批量與站位
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.0))
    ks = sorted({r["swap_batch"] for r in S["ssm"]})
    for d, col in zip((0.0, 0.1, 0.25, 0.4), ("#8bbcf0", "#4b97e6", "#1c62b3", "#0f3f78"), strict=True):
        y = [next(r["t_lost"] for r in S["ssm"] if r["swap_batch"] == k and r["stand_off"] == d) for k in ks]
        axs[0].plot(ks, y, "-o", color=col, lw=2, ms=6, mec="white", label=f"站位外移 {d:g} m")
    axs[0].legend(frameon=False, fontsize=9)
    axs[0].set(xlabel="人員每幾箱走入一次", ylabel="手臂損失時間 [s/班]", ylim=(0, None), title="(a) 損失時間（快速模型）")
    c = M["components"]["ssm"]
    for k, lab, col in (("belt", "輸送帶端介入", "#f47230"), ("pallet", "棧板", "#257de0"), ("binB", "料箱 B", "#00b894"), ("binA", "料箱 A", "#6a4ce2")):
        axs[1].plot(c["stand_off"], c["L"][k], "-o", color=col, lw=2, ms=5, mec="white", label=lab)
    axs[1].legend(frameon=False, fontsize=9, loc="upper right")
    axs[1].set(xlabel="站位外移 [m]", ylabel="每次進場手臂損失的時間 [s]", ylim=(0, 33), title="(b) 每次進場的損失（重播）")
    tms = sorted({r["T_m"] for r in S["ssm_tm"]})
    for k, lab, col in ((1, "基準", "#8a8f98"), (4, "每 4 箱＋外移 0.25 m", FAST)):
        axs[2].plot(tms, [next(r["output"] for r in S["ssm_tm"] if r["T_m"] == x and r["swap_batch"] == k) for x in tms], "-o", color=col, lw=2, ms=6,
                    mec="white", label=lab)
    X = M.get("extra") or {}
    for k, col, dx in (("D0", "#8a8f98", -0.35), ("D_both", FAST, 0.35)):
        if k in X:
            axs[2].plot([15 + dx] * 3, X[k]["output"], "_", color=col, ms=12, mew=2)
            axs[2].plot(15 + dx, np.mean(X[k]["output"]), "s", color=col, ms=8, mec="#191919", mew=1.2)
    axs[2].plot([], [], "s", color="white", mec="#191919", mew=1.2, label="物理（平均；短線＝3 個種子）")
    axs[2].legend(frameon=False, fontsize=9, loc="lower left")
    axs[2].set(xlabel="加工時間 [s]", ylabel="總產出 [件]", ylim=(50, 104), title="(c) 減少進場的效果 vs 加工時間")
    for ax in axs:
        ax.title.set_fontsize(10)
    fig.tight_layout()
    save(fig, "ssm")
    # 6. 示範段關節曲線（改善情境）
    f = CACHE / "demo.json"
    if f.exists():
        r = json.loads(f.read_text())["rec"]
        t = np.array(r["t"])
        k0 = np.flatnonzero(np.array(r["alpha"]) < 0.999)  # 人員走入、SSM 減速的時刻
        tc = t[k0[0]] if len(k0) else 95.0
        m = (t > tc - 35) & (t < tc + 35)
        fig, axs = plt.subplots(5, 1, figsize=(9.2, 9.0), sharex=True)
        cols = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
        for ax, q, lab, g in ((axs[0], "q", "關節角 [rad]", 1.0), (axs[1], "qd", "關節速度 [rad/s]", 1.0), (axs[2], "tau", "力矩 [N·m]", 1.0)):
            Y = np.array(r[q])[m] * g
            for j in range(6):
                ax.plot(t[m], Y[:, j], color=cols[j], lw=1.1, label=f"關節 {j + 1}")
            ax.set_ylabel(lab)
        axs[0].legend(frameon=False, ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.3))
        axs[3].plot(t[m], np.array(r["err"])[m] * 1e3, color=PHY, lw=1.0)
        axs[3].set_ylabel("最大追蹤誤差 [mrad]")
        axs[4].plot(t[m], np.array(r["alpha"])[m], color=PHY, lw=1.2)
        axs[4].set(ylabel="SSM 速度比例 α", xlabel="班次時間 [s]", ylim=(-0.05, 1.08))
        save(fig, "joints")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()
