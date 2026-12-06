"""T302b 第二輪（最終）圖表與動畫：讀 `t302b_report.py` 的 2026-12-07 JSON／summary、T302a JSON、models/ 訓練紀錄；
動畫重新模擬一個情境（渲染 RGB-D 相機＋預拍，與 2026-12-06 第一輪動畫同畫面配置）。

PYTHONPATH=.:scripts python3 scripts/t302b_final_media.py            # 圖＋動畫＋關節曲線
PYTHONPATH=.:scripts python3 scripts/t302b_final_media.py --plots    # 只做統計圖
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import t302_media as M2  # noqa: E402
import t302b_media as M3  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import perception as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG2 = "2026-12-07_T302b"
OLD, PER, ASYM = M3.OLD, M3.PER, M3.ASYM
C_OLD, C_PER, C_ASYM = M3.C_OLD, M3.C_PER, M3.C_ASYM
CONDS = ["gt", "cam", "model0", "bias10"]
CL = {"gt": "GT + i.i.d. noise\n(T205 test)", "cam": "rendered RGB-D\n+ estimator (prelook)",
      "model0": "error model\n(no bias)", "bias10": "ideal cam\n+ 10 mm bias"}
GROUP = {"old": ("T205 DR s0–s2 (GT+noise obs)", C_OLD), "percept": ("T302b percept s0–s2 (error-model obs)", C_PER)}


def load():
    M = json.loads((DATA / f"{TAG2}.json").read_text())
    A = json.loads((DATA / f"{TAG2}_summary.json").read_text())
    return M, A


def fig_curves(A):
    """兩輪學習曲線：誤差模型環境從頭訓練 vs T205 DR（同配方、同評估集 5000–5049；各自訓練環境中評估）。"""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    tr = A["training"]
    for names, col, lab in ((OLD, C_OLD, GROUP["old"][0]), (PER, C_PER, GROUP["percept"][0]),
                            (ASYM, C_ASYM, "T302b percept + asym critic (round 1 only)")):
        for k, n in enumerate(names):
            if n not in tr:
                continue
            c = np.array(tr[n]["curve"], float)
            for a, x in ((ax[0], c[:, 0] / 1e3), (ax[1], c[:, 1] / 60)):
                a.plot(x, 100 * c[:, 2], "-", color=col, alpha=0.45 + 0.2 * k, lw=1.3, label=lab if k == 0 else None)
    ax[1].axvline(35.6, color="k", ls=":", lw=1)
    ax[1].text(35.6, 52, " round 1 | round 2", fontsize=8)
    ax[0].set_xlabel("env steps [k]")
    ax[1].set_xlabel("training wall time [min] (1 core per run; two 35-min rounds each)")
    for a in ax:
        a.set_ylabel("eval success [%] (50 tasks 5000–5049, own training env)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="upper left")
        a.set_ylim(0, 100)
    fig.suptitle("T302b: training from scratch with the estimator error model vs T205 DR (same recipe, ≈ 70 min each)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG2}_curves.png", dpi=110)
    plt.close(fig)


def fig_results(A):
    """左：四種觀測條件的成功率（種子平均 ± 標準差、各種子點）；右：落差 gt − 條件（種子平均 ± 標準差）。"""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.35, 1, 0.8]})
    G = A["groups"]
    for j, (g, (lab, col)) in enumerate(GROUP.items()):
        for i, c in enumerate(CONDS):
            s = G[c][g]["seed"]
            x = i + (j - 0.5) * 0.36
            ax[0].bar(x, 100 * s["mean"], 0.34, color=col, alpha=0.8, label=lab if i == 0 else None)
            ax[0].errorbar(x, 100 * s["mean"], 100 * (s["std"] or 0), color="k", capsize=3, lw=1)
            ax[0].scatter([x] * len(s["values"]), 100 * np.array(s["values"]), color="k", s=10, zorder=3)
            ax[0].text(x, 3, f"{100 * s['mean']:.1f}", ha="center", fontsize=7.5, color="w")
    for i, c in enumerate(CONDS):
        w = A["welch"][c]
        ax[0].text(i, 98, f"Welch p = {w['p']:.1g}", ha="center", fontsize=7.5)
    ax[0].set_xticks(range(len(CONDS)))
    ax[0].set_xticklabels([CL[c] for c in CONDS], fontsize=8)
    ax[0].set_ylabel("success [%] (200 test tasks 1000–1199, DR test env)")
    ax[0].set_ylim(0, 105)
    ax[0].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.94))
    ax[0].grid(alpha=0.3, axis="y")
    keys = ["gt-cam", "gt-model0", "gt-bias10"]
    for j, (g, (lab, col)) in enumerate(GROUP.items()):
        for i, k in enumerate(keys):
            s = A["gap"][k][g]
            x = i + (j - 0.5) * 0.36
            ax[1].bar(x, 100 * s["mean"], 0.34, color=col, alpha=0.8)
            ax[1].errorbar(x, 100 * s["mean"], 100 * (s["std"] or 0), color="k", capsize=3, lw=1)
            ax[1].scatter([x] * len(s["values"]), 100 * np.array(s["values"]), color="k", s=10, zorder=3)
    for i, k in enumerate(keys):
        t = A["gap_test"][k]
        ax[1].text(i, ax[1].get_ylim()[1] * 0.92, f"Δgap {100 * t['mean']:+.1f} pt\nWilcoxon p = {t['p_wilcoxon']:.2g}",
                   ha="center", fontsize=7.5, va="top")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(range(len(keys)))
    ax[1].set_xticklabels(["GT − RGB-D cam", "GT − error model", "GT − 10 mm bias"], fontsize=8)
    ax[1].set_ylabel("success drop vs GT obs [percentage points]")
    ax[1].grid(alpha=0.3, axis="y")
    ax[1].set_title("Δgap = gap(percept) − gap(T205 DR), 600 paired tasks", fontsize=9)
    R = A["relative"]["cam"]
    for j, (g, (lab, col)) in enumerate(GROUP.items()):
        for i, m in enumerate(("keep", "rescue")):
            s = R["groups"][g][m]
            x = i + (j - 0.5) * 0.36
            ax[2].bar(x, 100 * s["mean"], 0.34, color=col, alpha=0.8)
            ax[2].errorbar(x, 100 * s["mean"], 100 * (s["std"] or 0), color="k", capsize=3, lw=1)
            ax[2].scatter([x] * len(s["values"]), 100 * np.array(s["values"]), color="k", s=10, zorder=3)
        pc = 100 * A["groups"]["cam"][g]["seed"]["mean"]
        ax[2].axhline(pc, color=col, ls="--", lw=1)
        ax[2].text(1.5, pc + 1, f"P(cam ok) {pc:.0f} %", color=col, fontsize=7, ha="right")
    for i, m in enumerate(("keep", "rescue")):
        ax[2].text(i, 92, f"Welch p = {R['welch'][m]['p']:.2g}", ha="center", fontsize=7.5)
    ax[2].set_xticks([0, 1])
    ax[2].set_xticklabels(["P(cam ok | GT ok)", "P(cam ok | GT fail)"], fontsize=8)
    ax[2].set_ylim(0, 100)
    ax[2].set_ylabel("[%] (per-seed, paired tasks)")
    ax[2].set_title(f"ratio cam/GT: T205 {R['groups']['old']['ratio']['mean']:.2f} vs percept "
                    f"{R['groups']['percept']['ratio']['mean']:.2f} (p = {R['welch']['ratio']['p']:.2f})", fontsize=9)
    ax[2].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG2}_results.png", dpi=110)
    plt.close(fig)


def fig_failure(A):
    """相機條件下的回合分類：成功／閉合前估測誤差 > 5 mm（推到物件、估測凍結）／從未閉合／估測正常但失敗。"""
    fc = A["failure_cam"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    cats = [("success", "#2a9d55"), ("fail_frozen", "#d1495b"), ("fail_noclose", "#edae49"), ("fail_other", "#888888")]
    labels = {"success": "success", "fail_frozen": "fail: grasp on stale estimate (|e_xy| > 5 mm before closing)",
              "fail_noclose": "fail: never closed gripper", "fail_other": "fail: estimate fine, policy failed"}
    names = [*OLD, *PER]
    for i, n in enumerate(names):
        b = 0.0
        for c, col in cats:
            v = 100 * fc[n][c]
            ax.barh(i, v, left=b, color=col, label=labels[c] if i == 0 else None)
            if v > 4:
                ax.text(b + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="w")
            b += v
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.replace("sac_rand_demo_", "T205 DR ").replace("sac_percept_", "percept ") for n in names])
    ax.set_xlabel("[%] of 200 test tasks, rendered RGB-D camera + estimator (prelook)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG2}_failure.png", dpi=110)
    plt.close(fig)


def animate(name, seed):
    """渲染相機（cam、預拍）條件下的一個情境：左＝場景、中＝俯視、右＝相機影像＋射線遮擋網格。"""
    import pybullet  # noqa: F401
    import torch

    torch.set_num_threads(2)
    env, pol, hook = P.make(name, "camera", prelook=True)
    mc = P.ModelCamera(env, noise=False)
    obs, _ = env.reset(seed=seed)
    pol.reset()
    frames = []
    log = {k: [] for k in ("t", "q", "qd", "tau", "exy", "src", "real", "model")}
    term = trunc = False
    info = {}
    while True:
        m = env.last
        sc = env.pbr.render(target=(0.47, 0.0, 0.2), eye=(1.25, -0.85, 0.95), size=(400, 300), supersample=1,
                            fov=45, yaw=-30)
        top = env.pbr.render(target=(0.47, 0.0, 0.1), eye=(0.30, -0.02, 1.0), size=(300, 300), supersample=1,
                             fov=40, yaw=0)
        lv = hook.cam.last_view
        det = lv["det"] if lv else None
        real = det is None or det.partial
        occ = mc.occluded(env.cid, env.body)
        exy = 1e3 * np.linalg.norm(env.obs_m["po"][:2] - m["po"][:2])
        cp = M3.grid_panel(hook, mc, env, 300, f"rendered:{'OCCL' if real else 'clear'} "
                           f"model:{'OCCL' if occ else 'clear'} |e|={exy:.1f}")
        fr = Image.fromarray(np.concatenate([sc, top, cp], axis=1))
        dd = ImageDraw.Draw(fr)
        dd.rectangle([0, 0, 400, 22], fill=(0, 0, 0))
        dd.text((6, 4), f"{name} | RGB-D prelook | seed {seed} | t = {env.k * env.dt_c:4.2f} s"
                f"{' | SUCCESS' if info.get('success') else ''}", fill=(255, 255, 255), font=M2._font(12))
        frames.append(np.asarray(fr))
        if term or trunc:
            break
        a = pol(obs)
        obs, r, term, trunc, info = env.step(a)
        q, qd = env.pbr.get_state()
        log["t"].append(env.k * env.dt_c)
        log["q"].append(q)
        log["qd"].append(qd)
        log["tau"].append(info["tau"])
        log["exy"].append(1e3 * np.linalg.norm(env.obs_m["po"][:2] - env.last["po"][:2]))
        log["src"].append(hook.est.src)
        log["real"].append(bool(real))
        log["model"].append(bool(occ))
    ok = bool(info.get("success"))
    env.close()
    return frames, log, ok


def save_anim(frames, eps):
    imageio.mimsave(MEDIA / f"{TAG2}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((500, 150), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG2}.gif", save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    f1, f2 = eps[0][2], eps[1][2]
    for i, f in enumerate((f1[len(f1) // 3], f1[-1], f2[len(f2) // 3])):
        Image.fromarray(f).save(MEDIA / f"{TAG2}_key{i + 1}.png", optimize=True)
    fig, axs = plt.subplots(4, len(eps), figsize=(7 * len(eps), 9), sharex="col", squeeze=False)
    for c, (name, seed, _fr, log, ok) in enumerate(eps):
        t = np.array(log["t"])
        for i in range(6):
            axs[0, c].plot(t, np.degrees(np.array(log["q"])[:, i]), label=f"q{i + 1}")
            axs[1, c].plot(t, np.degrees(np.array(log["qd"])[:, i]))
            axs[2, c].plot(t, np.array(log["tau"])[:, i])
        axs[3, c].plot(t, log["exy"], color="k", label="|e_xy| of estimate")
        r, mm = np.array(log["real"]), np.array(log["model"])
        for i in range(len(t)):
            col = "#f8c8c8" if (r[i] and mm[i]) else ("#d0e8ff" if not (r[i] or mm[i]) else "#ffd27f")
            axs[3, c].axvspan(t[i] - 0.025, t[i] + 0.025, color=col, lw=0)
        axs[3, c].set_yscale("symlog", linthresh=1)
        axs[3, c].set_xlabel("time [s]  (shading: red = rendered & model both occluded, blue = both clear, "
                             "orange = disagree)", fontsize=7.5)
        axs[0, c].set_title(f"{name}, seed {seed}, RGB-D prelook ({'success' if ok else 'fail'}); "
                            f"occlusion agreement {np.mean(r == mm) * 100:.1f} % of steps", fontsize=9)
        axs[0, c].legend(ncol=6, fontsize=7)
        axs[3, c].legend(fontsize=8)
    for a, lab in zip(axs[:, 0], ("joint angle [deg]", "joint velocity [deg/s]", "joint torque [Nm]", "|e_xy| [mm]"),
                      strict=True):
        a.set_ylabel(lab)
    for a in axs.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG2}_joint_curves.png", dpi=100)
    plt.close(fig)
    return len(frames)


ANIM = [("sac_percept_s0", 1013), ("sac_percept_s0", 1003)]
# percept s0（相機條件最佳 20.5 %）：一個成功情境＋第一輪動畫情境 1003（T205 DR s2 推到物件、估測凍結 65 mm；
# 本模型閉合前估測誤差 0.3 mm、仍放置失敗＝「估測正常、策略失敗」的典型）


def main():
    M, A = load()
    fig_curves(A)
    fig_results(A)
    fig_failure(A)
    if "--plots" in sys.argv:
        return
    eps = [(name, seed, *animate(name, seed)) for name, seed in ANIM]
    frames = [f for e in eps for f in e[2] + [e[2][-1]] * 10]
    n = save_anim(frames, eps)
    out = {"episodes": [{"model": e[0], "seed": e[1], "success": e[4], "frames": len(e[2]),
                         "exy_max": float(max(e[3]["exy"]))} for e in eps], "frames": n}
    (DATA / f"{TAG2}_media.json").write_text(json.dumps(out))
    print(out)


if __name__ == "__main__":
    main()
