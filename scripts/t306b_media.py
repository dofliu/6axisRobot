"""T306b 圖表與動畫。

1. `--anim`：示範段（評估條件：T_a = 15 s、λ_f = 20 次/h、seed 1、0–330 s）以 stop 與 ssm 兩種策略並排離屏渲染
   → docs/media/<TAG>.mp4/.gif、關鍵畫面 PNG。人員以物理世界的視覺副本顯示（`CrewConfig.visible=True`：
   會改變物體 id → 接觸求解順序，示範段與評估回合的軌跡不逐位元相同）。
   段內：料箱 B/A 換箱人員走入（≈ 73 s 起）、F007 抓取死結升級後人員於 t_call + 60 s 走到輸送帶末端、30 s 後移走建議件。
   同時記錄 ssm 的關節角/速度/力矩/追蹤誤差 → data/<TAG>_demo.json（摘要）。
2. `--plots`：讀 data/<TAG>.json（`scripts/t306b_report.py`）與 data/t306b_runs/ 畫 KPI、損失時間分解、
   每次人員作業的運動中最小分離距離分布、ssm 時間序列（換箱前後）、累積成品、關節曲線。

用法：PYTHONPATH=. python3 scripts/t306b_media.py --anim --plots
"""

from __future__ import annotations

import argparse
import json
import math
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

TAG = "2026-12-11_T306b"
MEDIA = Path("docs/media")
DATA = Path("data")
CACHE = DATA / "t306b_runs"
SIZE = (480, 400)
FRAME_DT = 0.5
DEMO_T, DEMO_SEED = 330.0, 1
# 條件色（dataviz 參考色票 1–5 固定順序；圖中另附文字標籤）
COND_COL = {"legacy": "#7a7f87", "none": "#257de0", "stop": "#f47230", "zone": "#f2a600", "ssm": "#00b894"}
COND_LAB = {"legacy": "T305b（計時換箱、全線停止）", "none": "人員走入・不監控", "stop": "stop 固定保護區",
            "zone": "zone 降速＋停止", "ssm": "ssm 連續"}
KIND_COL = {"binA": "#257de0", "binB": "#ee7fac", "pallet": "#f2a600", "intervene": "#e03131"}


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", sz)
    except OSError:
        return ImageFont.load_default()


def _ssm_cfg():
    from sixaxis.ssm import SSMConfig

    return SSMConfig(v_max=json.loads((CACHE / "calib.json").read_text())["v_max"])


# ====================================================================== 動畫
def clip(policy: str):
    from sixaxis.shift import PALLET_N, ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssmshift import CobotShiftCell, CrewConfig

    font, fs = _font(14), _font(12)
    frames, ftimes = [], []
    rec = {"t": [], "q": [], "qd": [], "tau": [], "err": []}
    st = {"last": -1.0, "k": 0, "tau": [0.0] * 6, "phase": ""}
    cell = CobotShiftCell(scfg=ShiftConfig(seed=DEMO_SEED, T_a=15.0, T_shift=DEMO_T, contact_fix=False),
                          fcfg=FaultConfig(rate_h=20.0), crew=CrewConfig(policy=policy, ssm=_ssm_cfg(), visible=True),
                          render=True)
    s, L = cell.s, cell.layer
    orig = s._arm_torque

    def tau_rec():
        tau = orig()
        st["tau"] = tau.tolist()
        return tau

    s._arm_torque = tau_rec

    def grab():
        t = s.t - cell.t0
        # 高處近俯視（人員 1.8 m 高：斜視角時近處人員遮住手臂；上方 = +y）
        img = s.sim.render(target=(0.22, 0.12, 0.1), eye=(0.22, -0.9, 9.0), size=SIZE, fov=15.5, yaw=0)
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        col = (46, 160, 67) if L.target >= 0.999 else ((240, 140, 0) if L.target > 0 else (201, 42, 42))
        d.rectangle([0, 0, SIZE[0], 50], fill=(20, 22, 26))
        d.rectangle([SIZE[0] - 18, 6, SIZE[0] - 6, 44], fill=col)
        fin = sum(1 for x in cell.done_log if x["where"] == "pallet")
        srt = sum(1 for x in cell.done_log if x["where"] in ("binA", "binB"))
        n_h = len(L.active())
        d.text((6, 4), f"{policy}   t = {t:5.1f} s   finished {fin}  sorted {srt}  pallet {cell.pallet_n}/{PALLET_N}",
               fill=(255, 255, 255), font=font)
        S = L.S_est if n_h else float("nan")
        d.text((6, 26), f"people in cell {n_h}   S_est = {S:4.2f} m   alpha = {L.alpha:4.2f}   "
                        f"lost {L.t_lost:5.1f} s", fill=(225, 228, 232), font=fs)
        y = SIZE[1] - 20
        for k, j in L.active():
            what = {"binA": "bin A swap", "binB": "bin B swap", "pallet": "pallet swap",
                    "intervene": "operator: " + ",".join(j.causes)}[j.kind]
            d.rectangle([0, y - 2, SIZE[0], y + 18], fill=(110, 60, 20))
            d.text((6, y), f"H{k}: {what}", fill=(255, 235, 210), font=fs)
            y -= 22
        frames.append(np.asarray(im))
        ftimes.append(t)

    wc_pre = s.wc.pre_step

    def pre():
        wc_pre()
        st["k"] += 1
        if policy == "ssm" and st["k"] % 10 == 0:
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
    try:
        m = cell.run()
    finally:
        log = {k: [float(x) for x in v] for k, v in L.log.items()}
        cell.close()
    keep = ("finished", "sorted", "n_entries", "presence", "t_await", "operator")
    return {"policy": policy, "frames": frames, "ftimes": ftimes, "rec": rec if rec["t"] else None,
            "m": {k: m[k] for k in keep} | {"ssm": {k: v for k, v in m["ssm"].items() if k != "fields"},
                                             "jobs": m["jobs"], "iv_log": [{k: v for k, v in x.items()
                                                                            if k != "calls"} for x in m["iv_log"]]},
            "log": log}


def _title(text, w, h=30):
    im = Image.new("RGB", (w, h), (12, 14, 18))
    ImageDraw.Draw(im).text((8, 6), text, fill=(255, 220, 120), font=_font(16))
    return np.asarray(im)


def animate():
    MEDIA.mkdir(parents=True, exist_ok=True)
    with Pool(2) as p:
        R = {r["policy"]: r for r in p.map(clip, ["stop", "ssm"])}
    F = [R["stop"]["frames"], R["ssm"]["frames"]]
    n = max(len(f) for f in F)
    head = _title("T306b | shift (T_a 15 s, 20 faults/h, seed 1): people walk in for bin swaps / operator call  "
                  "- left: stop field, right: continuous SSM", 2 * SIZE[0])
    allf = [np.vstack([head, np.hstack([f[min(i, len(f) - 1)] for f in F])]) for i in range(n)]
    imageio.mimsave(MEDIA / f"{TAG}.mp4", allf, fps=12, macro_block_size=None, quality=6)
    h, w = allf[0].shape[:2]
    gif = [Image.fromarray(x).resize((w // 2, h // 2), Image.LANCZOS) for x in allf[::6]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=250, loop=0, optimize=True)
    # 關鍵畫面：第一次換箱人員停留中、介入人員停留中
    ft = np.asarray(R["ssm"]["ftimes"])
    jobs = R["ssm"]["m"]["jobs"]
    for nm, kind in (("swap", ("binA", "binB")), ("operator", ("intervene",))):
        js = [j for j in jobs if j["kind"] in kind]
        if js:
            tk = (js[0]["t_arrive"] + js[0]["t_done"]) / 2
            k = int(min(len(allf) - 1, np.searchsorted(ft, tk)))
            Image.fromarray(allf[k]).save(MEDIA / f"{TAG}_key_{nm}.png", optimize=True)
    demo = {p: {"m": R[p]["m"], "n_frames": len(R[p]["frames"])} for p in R}
    (DATA / f"{TAG}_demo.json").write_text(json.dumps(demo, indent=1, default=float))
    (CACHE / "demo_full.json").write_text(json.dumps({"rec": R["ssm"]["rec"], "log": R["ssm"]["log"],
                                                      "log_stop": R["stop"]["log"]}, default=float))
    print("demo", {p: (R[p]["m"]["finished"], R[p]["m"]["sorted"], R[p]["m"]["ssm"]["t_lost"]) for p in R})


# ====================================================================== 圖表
def _runs():
    d = json.loads((DATA / f"{TAG}.json").read_text())
    runs = {}
    for c in d["conds"]:
        for s in d["seeds"]:
            f = CACHE / f"{c}_s{s}.json"
            if f.exists():
                runs[(c, s)] = json.loads(f.read_text())
    return d, runs


def plots():
    d, runs = _runs()
    conds, seeds = d["conds"], d["seeds"]
    S = d["summary"]
    # 1. KPI：成品 / 分類（平均 ± 標準差＋各種子點）
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, lab in zip(axs, ("finished", "sorted", "output"), ("成品（碼垛）", "分類", "總產出"), strict=True):
        for i, c in enumerate(conds):
            v = [r[key] for r in S[c]["per_seed"]]
            ax.bar(i, np.mean(v), color=COND_COL[c], alpha=0.85, width=0.65)
            ax.errorbar(i, np.mean(v), yerr=np.std(v, ddof=1) if len(v) > 1 else 0, color="k", capsize=4)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, color="k", s=12, zorder=3)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds)
        ax.set_title(f"{lab}（30 分鐘班次，{len(seeds)} 種子）")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_kpi.png", dpi=110)
    plt.close(fig)
    # 2. 安全層損失時間（∫(1 − α) dt）依人員作業種類分解
    pol = [c for c in conds if c in ("stop", "zone", "ssm")]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, c in enumerate(pol):
        base = 0.0
        for kd in ("binA", "binB", "pallet", "intervene"):
            v = np.mean([r["by_kind"].get(kd, {}).get("t_lost", 0.0) for r in S[c]["per_seed"]])
            ax.bar(i, v, bottom=base, color=KIND_COL[kd], label=kd if i == 0 else None, width=0.6)
            base += v
        tot = np.mean([r["t_lost"] for r in S[c]["per_seed"]])
        ax.text(i, tot + 3, f"{tot:.0f} s", ha="center")
    ax.set_xticks(range(len(pol)))
    ax.set_xticklabels([COND_LAB[c] for c in pol])
    ax.set_ylabel("機器人損失時間 ∫(1−α)dt [s]（種子平均）")
    ax.legend(title="人員在場時的作業", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_lost.png", dpi=110)
    plt.close(fig)
    # 3. 每次人員作業的運動中最小分離距離
    from sixaxis.ssm import SSMConfig

    C = SSMConfig().C
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, c in enumerate([c for c in conds if c != "legacy"]):
        v = [j["min_S_moving"] for r in S[c]["per_seed"] for j in r["jobs"] if math.isfinite(j["min_S_moving"])
             and j["min_S_moving"] < 4.0]
        if v:
            ax.boxplot([v], positions=[i], widths=0.5, showfliers=False)
            ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.18, 0.18, len(v)), v, s=8,
                       color=COND_COL[c], alpha=0.7)
    ax.axhline(C, color="#c92a2a", ls="--", lw=1)
    ax.text(-0.45, C + 0.02, f"C = {C * 1e3:.0f} mm", color="#c92a2a", fontsize=8)
    ax.axhline(0.0, color="k", lw=0.8)
    xs = [c for c in conds if c != "legacy"]
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([COND_LAB[c] for c in xs], fontsize=8)
    ax.set_ylabel("運動中最小分離距離 [m]（每次人員作業）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_separation.png", dpi=110)
    plt.close(fig)
    # 4. 累積成品（seed 1）
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for c in conds:
        r = runs.get((c, seeds[0]))
        if r is None:
            continue
        ft = sorted(r["fin_times"])
        ax.step([0] + ft, list(range(len(ft) + 1)), where="post", color=COND_COL[c], label=COND_LAB[c])
    ax.set_xlabel("班次時間 [s]")
    ax.set_ylabel("累積成品")
    ax.set_title(f"seed {seeds[0]}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_cumulative.png", dpi=110)
    plt.close(fig)
    # 5. ssm 時間序列（評估回合 seed 1 的安全層紀錄：人員在場時）
    r = runs.get(("ssm", seeds[0]))
    if r is not None and r.get("ssm_log"):
        lg = {k: np.asarray(v) for k, v in r["ssm_log"].items()}
        # 損失最大的換箱/換棧板作業（人員在場時手臂仍有工作、被減速/停止）
        j = max((j for j in r["jobs"] if j["kind"] != "intervene"), key=lambda j: j["t_lost"])
        a, b = r["t0"] + j["t_appear"] - 1.0, r["t0"] + j["t_gone"] + 1.0
        k = (lg["t"] >= a) & (lg["t"] <= b)
        fig, axs = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
        tt = lg["t"][k] - r["t0"]
        axs[0].plot(tt, lg["S"][k], label="S（真值）")
        axs[0].plot(tt, lg["S_est"][k], label="S_est（感測）", alpha=0.8)
        axs[0].plot(tt, lg["Sp"][k], label="S_p(α v̄)", ls="--")
        axs[0].axhline(SSMConfig().S0, color="#c92a2a", lw=0.8, ls=":")
        axs[0].set_ylabel("距離 [m]")
        axs[0].legend(fontsize=8)
        axs[1].plot(tt, lg["alpha"][k], label="α")
        axs[1].plot(tt, lg["target"][k], label="α*", ls="--")
        axs[1].set_ylabel("時間縮放")
        axs[1].legend(fontsize=8)
        axs[2].plot(tt, lg["v"][k], label="速度上界 v")
        axs[2].plot(tt, lg["alpha"][k] * lg["vbar"][k], label="α·v̄_W", ls="--")
        axs[2].set_ylabel("[m/s]")
        axs[2].set_xlabel("班次時間 [s]")
        axs[2].legend(fontsize=8)
        for ax in axs:
            ax.axvspan(j["t_arrive"], j["t_done"], color="#f2a600", alpha=0.15)
            ax.grid(alpha=0.3)
        axs[0].set_title(f"ssm seed {seeds[0]}：{j['kind']} 人員走入（黃底＝停留）")
        fig.tight_layout()
        fig.savefig(MEDIA / f"{TAG}_series.png", dpi=110)
        plt.close(fig)
    # 6. 關節曲線（示範段 ssm）
    f = CACHE / "demo_full.json"
    if f.exists():
        rec = json.loads(f.read_text())["rec"]
        if rec:
            t = np.asarray(rec["t"])
            fig, axs = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
            for ax, key, lab in zip(axs[:3], ("q", "qd", "tau"), ("關節角 [rad]", "關節速度 [rad/s]", "力矩 [N·m]"),
                                    strict=True):
                ax.plot(t, np.asarray(rec[key]), lw=0.7)
                ax.set_ylabel(lab)
                ax.grid(alpha=0.3)
            axs[3].plot(t, np.asarray(rec["err"]) * 1e3, lw=0.7, color="k")
            axs[3].set_ylabel("追蹤誤差 max|e| [mrad]")
            axs[3].set_xlabel("班次時間 [s]")
            axs[3].grid(alpha=0.3)
            axs[0].legend([f"J{i + 1}" for i in range(6)], ncol=6, fontsize=7)
            axs[0].set_title("示範段 ssm（seed 1，0–330 s）")
            fig.tight_layout()
            fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=100)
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


if __name__ == "__main__":
    main()
