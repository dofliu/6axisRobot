"""T306a 圖表與動畫。

1. `--anim`：兩段 2×2 多策略並排（none / stop / zone / ssm）離屏渲染 → docs/media/<TAG>.mp4/.gif、關鍵畫面 PNG：
   (a) 最壞情況闖入：人員以 1.6 m/s 從 +x 筆直走向基座（穿過工作台，只測控制器）；
   (b) 相鄰工位作業（near）：人員走到離基座 1.2 m 的工位停留 12 s。
   同時記錄各策略時間序列與 ssm 闖入回合的關節角/速度/力矩/追蹤誤差 → data/<TAG>_demo.json。
2. `--plots`：讀 data/<TAG>.json（`scripts/t306a_report.py`）與 _demo.json 畫時間序列、速度–分離相圖、停止性能、
   闖入最小分離距離、產能損失、關節曲線。

用法：PYTHONPATH=. python3 scripts/t306a_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
import math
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
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sixaxis import ssm  # noqa: E402

TAG = "2026-12-11_T306a"
MEDIA = Path("docs/media")
DATA = Path("data")
FULL = DATA / "t306a_runs" / "demo_full.json"
SIZE = (320, 240)
FRAME_DT = 0.1
POL_COL = {"none": "#868e96", "stop": "#c92a2a", "zone": "#f08c00", "ssm": "#2b8a3e"}
SEGMENTS = {"intrude": ("in0", 1.6, 0.0, 3), "near": ("near", 1.2, 0.0, 6)}
EYE = {"intrude": ((-0.9, -1.6, 1.25), (0.45, 0.1, 0.3)), "near": ((-1.4, 1.3, 1.4), (0.35, -0.25, 0.3))}


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def _cfg() -> ssm.SSMConfig:
    d = json.loads((DATA / f"{TAG}.json").read_text())
    return replace(ssm.SSMConfig(), v_max=d["calib"]["v_max"])


def episode(arg):
    seg, policy = arg
    scen, v_h, t0, n = SEGMENTS[seg]
    cfg = _cfg()
    font = _font(12)
    frames, st = [], {"next": 0.0}
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    humans = [ssm.intrude_path(0.0, v_h, t0=t0)] if scen.startswith("in") else [ssm.SCENARIOS[scen](v_h, t0)]
    eye, target = EYE[seg]
    bench = None

    def cb(sc):
        lay = bench.layer if bench is not None else None
        if lay is None or sc.t + 1e-9 < st["next"]:
            return
        st["next"] += FRAME_DT
        img = sc.sim.render(eye=eye, target=target, size=SIZE, fov=50, yaw=20)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        S = lay._last_S
        col = (46, 160, 67) if lay.target >= 0.999 else ((240, 140, 0) if lay.target > 0 else (201, 42, 42))
        dr.rectangle([0, 0, SIZE[0], 34], fill=(20, 22, 26))
        dr.rectangle([SIZE[0] - 14, 4, SIZE[0] - 4, 30], fill=col)
        dr.text((4, 2), f"{policy}   t = {sc.t:5.1f} s   done {len(bench.t_done)}/{n}", fill=(255, 255, 255), font=font)
        dr.text((4, 18), f"S = {S:4.2f} m   alpha = {lay.alpha:4.2f}   v <= {lay.log['v'][-1] if lay.log['v'] else 0:4.2f} m/s",
                fill=(230, 230, 230), font=font)
        frames.append(np.asarray(im))

    bench = ssm.SSMBench(policy, humans, cfg, seed=0, render=True)
    s = bench.s
    pre = s.wc.pre_step

    def pre_cb():  # 每個子步（含夾持/釋放等待）以固定模擬時間間隔取畫面
        pre()
        cb(s)

    s.wc.pre_step = pre_cb
    orig = s._arm_torque

    def tau_rec():
        tau = orig()
        if policy == "ssm" and seg == "intrude" and len(rec["t"]) < 200000 and int(round(s.t / s.dt)) % 5 == 0:
            q, qd = s.sim.get_state()
            rec["t"].append(s.t)
            rec["q"].append(q.tolist())
            rec["qd"].append(qd.tolist())
            rec["tau"].append(tau.tolist())
            rec["err"].append((s._q_cmd - q).tolist())
        return tau

    s._arm_torque = tau_rec
    try:
        out = bench.run(n, 120.0)
        log = {k: list(map(float, v)) for k, v in bench.layer.log.items()}
        out = {k: v for k, v in out.items() if k not in ("fields", "rho")}
        return {"seg": seg, "policy": policy, "frames": frames, "out": out, "log": log, "rec": rec if rec["t"] else None}
    finally:
        bench.close()


def _title(text, w, h=26):
    im = Image.new("RGB", (w, h), (12, 14, 18))
    ImageDraw.Draw(im).text((6, 5), text, fill=(255, 255, 255), font=_font(14))
    return np.asarray(im)


def animate():
    MEDIA.mkdir(parents=True, exist_ok=True)
    jobs = [(seg, p) for seg in SEGMENTS for p in ssm.POLICIES]
    with Pool(4) as pool:
        res = pool.map(episode, jobs)
    R = {(r["seg"], r["policy"]): r for r in res}
    allf, keys, demo = [], {}, {}
    for seg in SEGMENTS:
        F = [R[(seg, p)]["frames"] for p in ssm.POLICIES]
        L = max(len(f) for f in F)
        scen, v_h, _, n = SEGMENTS[seg]
        what = (f"worst-case intrusion, person {v_h} m/s straight at robot" if seg == "intrude"
                else f"person works 12 s at neighbour station, {n} transfers")
        head = _title(f"T306a SSM | {what}", 2 * SIZE[0])
        seg_frames = []
        for i in range(L):
            g = [f[min(i, len(f) - 1)] for f in F]
            seg_frames.append(np.vstack([head, np.hstack(g[:2]), np.hstack(g[2:])]))
        seg_frames += [seg_frames[-1]] * 10
        allf += seg_frames
        keys[seg] = seg_frames
        for p in ssm.POLICIES:
            r = R[(seg, p)]
            demo[f"{seg}_{p}"] = {"out": r["out"], "log": r["log"]}
            if r["rec"] is not None:
                demo["rec"] = r["rec"]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", allf, fps=10, macro_block_size=None, quality=6)
    h, w = allf[0].shape[:2]
    gif = [Image.fromarray(x).resize((w // 2, h // 2), Image.LANCZOS) for x in allf[::5]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=500, loop=0, optimize=True)
    # 關鍵畫面：闖入段 ssm 停止事件時刻；鄰近工位段人員停留中
    ev = demo["intrude_ssm"]["out"]["events"]
    t_k = ev[0]["t_still"] if ev else 3.0
    k = min(int(t_k / FRAME_DT), len(keys["intrude"]) - 1)
    Image.fromarray(keys["intrude"][k]).save(MEDIA / f"{TAG}_key_intrude.png", optimize=True)
    k2 = min(int(12.0 / FRAME_DT), len(keys["near"]) - 1)
    Image.fromarray(keys["near"][k2]).save(MEDIA / f"{TAG}_key_near.png", optimize=True)
    FULL.parent.mkdir(parents=True, exist_ok=True)
    FULL.write_text(json.dumps(demo, default=float))  # 完整時間序列（plots 用；不入庫）
    summ = {k: {"out": {kk: vv for kk, vv in v["out"].items() if kk != "log"}} for k, v in demo.items() if k != "rec"}
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(summ, indent=1, default=float))


# ====================================================================== 圖表
def plots():
    d = json.loads((DATA / f"{TAG}.json").read_text())
    demo = json.loads(FULL.read_text())
    cfg = replace(ssm.SSMConfig(), v_max=d["calib"]["v_max"])
    F = ssm.static_fields(cfg)

    # 1. 時間序列（near）
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for p in ssm.POLICIES:
        L = demo[f"near_{p}"]["log"]
        t = np.array(L["t"])
        ax[0].plot(t, L["S"], color=POL_COL[p], lw=1.2, label=p)
        ax[1].plot(t, L["alpha"], color=POL_COL[p], lw=1.2)
        ax[2].plot(t, L["v"], color=POL_COL[p], lw=1.0)
        td = demo[f"near_{p}"]["out"]["t_done"]
        ax[3].step([0, *td], range(len(td) + 1), where="post", color=POL_COL[p])
    Ls = demo["near_ssm"]["log"]
    ax[0].plot(Ls["t"], Ls["Sp"], color=POL_COL["ssm"], ls=":", lw=1, label="ssm 需求 S_p(α v̄)")
    for nm, ls in (("R_stop", "--"), ("R_prot", "-.")):
        ax[0].axhline(F[nm], color="k", ls=ls, lw=0.8)
        ax[0].text(0.3, F[nm] + 0.03, f"{nm} = {F[nm]:.2f} m", fontsize=8)
    ax[0].axhline(cfg.S0, color="#5c7cfa", ls=":", lw=0.8)
    ax[0].text(0.3, cfg.S0 - 0.12, f"S0 = v_h T_r + C + Z = {cfg.S0:.3f} m", fontsize=8, color="#5c7cfa")
    ax[0].set_ylim(0, 3.6)
    ax[0].set_ylabel("真值分離距離 S [m]")
    ax[0].legend(ncol=5, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.0), framealpha=0.95)
    ax[1].set_ylabel("速度覆寫 α")
    ax[2].axhline(cfg.v_red, color=POL_COL["zone"], ls=":", lw=0.8)
    ax[2].set_ylabel("速度上界 v [m/s]")
    ax[3].set_ylabel("完成搬運次數")
    ax[3].set_xlabel("t [s]")
    ax[0].set_title("相鄰工位作業（near，人員 1.2 m/s、停留 12 s）：各策略時間序列")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_series.png", dpi=110)
    plt.close(fig)

    # 2. 速度–分離相圖（ssm）：控制器樣本 (S_est, α·v̄_W)；減速中（α > α*）與穩態分開標示
    fig, ax = plt.subplots(figsize=(7, 5))
    phase = {}
    for seg, mk in (("intrude", "o"), ("near", "s")):
        L = demo[f"{seg}_ssm"]["log"]
        S_ = np.array(L["S_est"])
        v = np.array(L["alpha"]) * np.array(L["vbar"])
        brk = np.array(L["alpha"]) > np.array(L["target"]) + 1e-9
        over = v > np.array([ssm.v_limit(x, cfg) for x in S_]) + 1e-6
        exc = v - np.array([ssm.v_limit(x, cfg) for x in S_])
        phase[seg] = {"n": int(len(v)), "n_brake": int(brk.sum()), "over_steady": int((over & ~brk).sum()),
                      "over_brake": int((over & brk).sum()), "max_excess": float(exc[over].max()) if over.any() else 0.0}
        ax.scatter(S_[~brk], v[~brk], s=5, marker=mk, alpha=0.4,
                   label=f"ssm {seg} 穩態（超出 v_lim：{int((over & ~brk).sum())}/{int((~brk).sum())}）")
        ax.scatter(S_[brk], v[brk], s=9, marker="x", alpha=0.6,
                   label=f"ssm {seg} 減速中 α > α*（超出 v_lim：{int((over & brk).sum())}/{int(brk.sum())}）")
    S = np.linspace(0, 3, 300)
    ax.plot(S, [ssm.v_limit(x, cfg) for x in S], "k-", lw=1.5, label="v_lim(S)（S_p(v) = S）")
    ax.axvline(cfg.S0, color="#5c7cfa", ls=":", lw=0.8)
    ax.text(cfg.S0 + 0.01, 1.02, "S0", color="#5c7cfa")
    ax.axvline(cfg.C, color="r", ls="--", lw=0.8)
    ax.text(cfg.C + 0.01, 0.02, "C", color="r")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("控制器分離距離 S_est [m]")
    ax.set_ylabel("機器人速度上界 α·v̄_W [m/s]")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("速度–分離相圖（控制器 10 ms 樣本）：超出 v_lim 者皆在減速中")
    summ = json.loads((DATA / f"{TAG}_demo.json").read_text())
    summ["phase"] = phase
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(summ, indent=1, default=float))
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_phase.png", dpi=110)
    plt.close(fig)

    # 3. 停止性能
    rows = [r for r in d["stop"]["rows"] if "T_stop" in r and r["v0"] > 0.05]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(d["stop"]["summary"])))
    for c_, a in zip(cols, sorted({r["a_s"] for r in rows}), strict=False):
        R = [r for r in rows if r["a_s"] == a]
        v = np.array([r["vW0"] for r in R])
        ax[0].scatter(v, [r["T_stop"] for r in R], color=c_, s=12, label=f"a_s = {a:g}")
        ax[1].scatter(v, [1e3 * r["disp"] for r in R], color=c_, s=12)
        vv = np.linspace(0, v.max() * 1.05, 50)
        ax[0].plot(vv, vv / a, color=c_, lw=1)
        ax[1].plot(vv, 1e3 * vv**2 / (2 * a), color=c_, lw=1)
    ax[0].set_xlabel("觸發時速度上界 α·v̄_W [m/s]")
    ax[0].set_ylabel("停止時間 [s]（線：v/a_s）")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("觸發時速度上界 α·v̄_W [m/s]")
    ax[1].set_ylabel("包絡角點最大位移 [mm]（線：v²/2a_s）")
    sm = d["stop"]["summary"]
    xs = [float(k) for k in sm]
    ax[2].plot(xs, [sm[k]["tau_max"] for k in sm], "o-", label="最大力矩使用率 max|τ_i|/τ_max,i")
    ax[2].plot(xs, [sm[k]["err_max_rad"] * 100 for k in sm], "s-", label="最大追蹤誤差 ×100 [rad]")
    ax[2].axhline(1.0, color="r", ls="--", lw=0.8)
    ax[2].set_xlabel("a_s [m/s²]")
    ax[2].legend(fontsize=8)
    fig.suptitle("停止性能試驗（一個搬運循環內 40 個觸發時刻 × a_s）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_stop.png", dpi=110)
    plt.close(fig)

    # 4. 闖入：運動中最小分離距離
    rows = d["intrude"]["rows"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    V = sorted({r["v_h"] for r in rows})
    for i, p in enumerate(ssm.POLICIES):
        for j, v in enumerate(V):
            m = [r["min_S_moving"] for r in rows if r["policy"] == p and r["v_h"] == v]
            x = i * (len(V) + 1) + j + np.random.default_rng(j).uniform(-0.25, 0.25, len(m))
            ax.scatter(x, np.clip(m, -0.3, 3.0), s=10, color=POL_COL[p], alpha=0.7)
    ax.set_xticks([i * (len(V) + 1) + j for i in range(len(ssm.POLICIES)) for j in range(len(V))])
    ax.set_xticklabels([f"{p}\n{v:g}" for p in ssm.POLICIES for v in V], fontsize=7)
    ax.axhline(cfg.C, color="r", ls="--", lw=0.8)
    ax.text(0, cfg.C + 0.03, f"C = {cfg.C:.3f} m", color="r", fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("運動中最小真值分離距離 [m]（< 0 = 運動中接觸，裁切 −0.3）")
    ax.set_title("最壞情況闖入（8 方位 × 2 相位）：策略 × 人員速度 v_h [m/s]")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_intrude.png", dpi=110)
    plt.close(fig)

    # 5. 產能損失
    sm = d["visits"]["summary"]
    scen = sorted({k.rsplit("_", 1)[0] for k in sm}, key=["A_visit", "B_visit", "near", "pass"].index)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.2
    for i, p in enumerate(ssm.POLICIES):
        m = [sm[f"{s_}_{p}"]["loss_mean"] or 0 for s_ in scen]
        e = [sm[f"{s_}_{p}"]["loss_sd"] or 0 for s_ in scen]
        ax.bar(np.arange(len(scen)) + (i - 1.5) * w, m, w, yerr=e, color=POL_COL[p], label=p, capsize=3)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels(scen)
    ax.set_ylabel(f"完成 8 次搬運的時間損失 [s]（標稱 {d['visits']['T_nom']:.1f} s）")
    ax.legend()
    ax.set_title("產能損失（v_h = 1.2 m/s，4 相位平均 ± 標準差）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_productivity.png", dpi=110)
    plt.close(fig)

    # 6. 關節曲線（ssm 闖入回合）
    rec = demo["rec"]
    t = np.array(rec["t"])
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for k, (key, lab, sc) in enumerate((("q", "關節角 [rad]", 1), ("qd", "關節速度 [rad/s]", 1),
                                        ("tau", "力矩 [N·m]", 1), ("err", "追蹤誤差 [mrad]", 1e3))):
        A = np.array(rec[key]) * sc
        for j in range(6):
            ax[k].plot(t, A[:, j], lw=0.9, label=f"J{j + 1}")
        ax[k].set_ylabel(lab)
    ev = demo["intrude_ssm"]["out"]["events"]
    for e in ev:
        for a in ax:
            a.axvspan(e["t_trig"], e["t_still"], color="r", alpha=0.15)
    ax[0].legend(ncol=6, fontsize=8)
    ax[3].set_xlabel("t [s]")
    ax[0].set_title("ssm 闖入回合（1.6 m/s）：關節角/速度/力矩/追蹤誤差（紅底＝保護停止減速段）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.anim:
        animate()
    if a.plots:
        plots()
    if not (a.anim or a.plots):
        print(math.nan)


if __name__ == "__main__":
    main()
