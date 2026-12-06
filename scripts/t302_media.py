"""T302 圖表與動畫（讀 `t302_report.py` 產生的 JSON；動畫與相機視圖重新模擬一個情境）。

PYTHONPATH=. python3 scripts/t302_media.py           # 圖＋相機視圖＋動畫＋關節曲線
PYTHONPATH=. python3 scripts/t302_media.py --plots   # 只做統計圖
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
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sixaxis import perception as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-06_T302"
GL = {"trad": "scripted FSM", "rl_dr": "RL trained with DR (3 seeds)", "rl_nodr": "RL trained w/o DR (3 seeds)"}
GC = {"trad": "#333333", "rl_dr": "#1f6fb4", "rl_nodr": "#e8a33d"}
CL = {"gt": "GT+noise\n(T205 test)", "clean": "GT clean", "ideal": "ideal cam\n+estimator", "cam": "RGB-D\nprelook",
      "cam_live": "RGB-D\nlive only", "cam_obl": "RGB-D oblique\nlive only"}


def load():
    M = json.loads((DATA / f"{TAG}.json").read_text())
    A = json.loads((DATA / f"{TAG}_summary.json").read_text())
    return M, A


def _font(sz):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def _gerr(g):
    if g["seed"] is not None:
        return g["mean"], g["seed"]["std"]
    lo, hi = g["pooled_wilson"]
    return g["mean"], None, (g["mean"] - lo, hi - g["mean"])


# ====================================================================== 統計圖
def fig_success(A):
    conds = [c for c in CL if c in A["groups"]]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    W = 0.26
    for j, g in enumerate(GC):
        xs, ys, es = [], [], []
        for i, c in enumerate(conds):
            G = A["groups"][c].get(g)
            if G is None:
                continue
            xs.append(i + (j - 1) * W)
            ys.append(100 * G["mean"])
            if G["seed"] is not None:
                es.append([100 * G["seed"]["std"]] * 2)
            else:
                lo, hi = G["pooled_wilson"]
                es.append([max(0.0, 100 * (G["mean"] - lo)), max(0.0, 100 * (hi - G["mean"]))])
        ax.bar(xs, ys, W, color=GC[g], label=GL[g], yerr=np.array(es).T, capsize=3, error_kw={"lw": 1})
        for x, y in zip(xs, ys, strict=True):
            ax.text(x, y + 2, f"{y:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(conds)), [CL[c] for c in conds], fontsize=8)
    ax.set_ylabel("success rate [%] (200 test scenarios)")
    ax.set_ylim(0, 112)
    ax.set_title("T302: place success when the object pose comes from perception instead of simulator truth\n"
                 "(error bars: RL = std over 3 training seeds, scripted = Wilson 95 %)", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_success.png", dpi=120)
    plt.close(fig)


def fig_bias(A):
    levels = [0.0, *[float(k) for k in A["theory"]["by_level"]]]
    conds = ["ideal"] + [f"bias{int(b * 1e3)}" for b in levels[1:]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    for g in ("trad", "rl_dr"):
        m = [100 * A["groups"][c][g]["mean"] for c in conds]
        e = [100 * (A["groups"][c][g]["seed"]["std"] if A["groups"][c][g]["seed"] else 0) for c in conds]
        ax.errorbar(np.array(levels) * 1e3, m, yerr=e, color=GC[g], marker="o", capsize=3, label=GL[g])
    pred = [100 * A["groups"]["ideal"]["trad"]["mean"]] + \
        [100 * A["theory"]["by_level"][k]["pred"] for k in A["theory"]["by_level"]]
    ax.plot(np.array(levels) * 1e3, pred, "k--", lw=1, label="scripted: geometric prediction\n"
            "(|b_perp| < (80-w)/2 and |b_par| + e_ideal < 20 mm)")
    ax.set_xlabel("constant calibration bias |b| [mm] (ideal camera + estimator)")
    ax.set_ylabel("success rate [%]")
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("error -> success: bias sweep", fontsize=9)
    ax = axs[1]
    th = [t for t in A["theory"]["rows"] if t["actual"] and t["acc_mm"] is not None]
    for b, col in zip(sorted({t["level"] for t in th}), ("#1b9e77", "#d95f02", "#7570b3", "#e7298a"), strict=False):
        tt = [t for t in th if t["level"] == b]
        ax.scatter([t["e_pred_mm"] for t in tt], [t["acc_mm"] for t in tt], s=9, color=col,
                   label=f"|b| = {b * 1e3:.0f} mm")
    ax.plot([0, 22], [0, 22], "k:", lw=1)
    ax.set_xlabel("predicted placement error |b_par| + e_ideal [mm]")
    ax.set_ylabel("measured placement error [mm]")
    ax.set_title("scripted FSM, successful episodes: finger-axis bias is re-centred by the gripper", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_bias.png", dpi=120)
    plt.close(fig)


def fig_bins(A):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for j, g in enumerate(("trad", "rl_dr", "rl_nodr")):
        B = A["bins"][g]["bins"]
        xs = np.arange(len(B)) + (j - 1) * 0.22
        for x, b in zip(xs, B, strict=True):
            if not b["n"]:
                continue
            lo, hi = b["wilson"]
            ax.errorbar(x, 100 * b["rate"], yerr=[[max(0.0, 100 * (b["rate"] - lo))], [max(0.0, 100 * (hi - b["rate"]))]],
                        color=GC[g], marker="o", capsize=3, label=GL[g] if x == xs[0] or b is B[0] else None)
            ax.text(x, 100 * hi + 2, f"n={b['n']}", fontsize=6, ha="center", color=GC[g])
    labs = [f"[{b['lo']:g}, {b['hi']:g})" if b["hi"] < 1e8 else f">= {b['lo']:g}" for b in A["bins"]["trad"]["bins"]]
    ax.set_xticks(range(len(labs)), labs)
    ax.set_xlabel("position estimate error at gripper-close command |e_xy| [mm] (all camera conditions pooled)")
    ax.set_ylabel("success rate [%] (Wilson 95 %)")
    ax.set_ylim(-3, 115)
    ax.grid(alpha=0.3)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[:3], lab[:3], fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_bins.png", dpi=120)
    plt.close(fig)


def fig_errors(M, A):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    for c, col in (("cam", "#1f6fb4"), ("cam_live", "#c0392b"), ("cam_obl", "#27ae60"), ("ideal", "#777777")):
        x = np.sort([r["eclose_xy"] for n in M["results"][c] for r in M["results"][c][n] if r["closed"]])
        ax.step(np.maximum(x, 1e-2), np.arange(1, len(x) + 1) / len(x), where="post", color=col,
                label=CL[c].replace("\n", " ") + f" (n={len(x)})")
    ax.set_xscale("log")
    ax.set_xlabel("|e_xy| at gripper-close command [mm]")
    ax.set_ylabel("cumulative fraction")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    ax.set_title("estimate error at grasp (all methods pooled)", fontsize=9)
    ax = axs[1]
    for key, col in (("overhead_pre_ideal", "#1f6fb4"), ("oblique_pre_ideal", "#27ae60"),
                     ("overhead_pre", "#7fb3e0")):
        rows = [r for r in M["static"][key] if r["found"] and not r["partial"]]
        e = np.r_[[r["ex"] for r in rows], [r["ey"] for r in rows]]
        S = A["static"][key]
        ax.hist(e, bins=np.linspace(-2.5, 2.5, 41), histtype="step", color=col, density=True,
                label=f"{key}: std {np.std(e):.2f} mm (theory s/sqrt24 = {S['theory_center_sigma']:.2f})")
    ax.set_xlabel("static position error per axis [mm] (robot out of view, 200 scenarios)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_errors.png", dpi=120)
    plt.close(fig)


# ====================================================================== 相機視圖與動畫
def _corners(xy, yaw, L, w, z):
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.array([c, s]), np.array([-s, c])
    pts = [xy + a * L / 2 * u + b * w / 2 * v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return np.c_[np.array(pts), np.full(4, z)]


def cam_panel(cam, env, hook, size=360, label=""):
    """相機最後一張影像＋前景（藍）／機器人遮罩（紅）＋估測矩形（黃）＋真值（青）；綠色方塊為目標標記（真實外觀）。"""
    lv = cam.last_view
    img = lv["rgb"].astype(np.float32).copy()
    img[lv["robot"]] = 0.55 * img[lv["robot"]] + 0.45 * np.array([230, 60, 60])
    img[lv["fg"]] = 0.5 * img[lv["fg"]] + 0.5 * np.array([70, 110, 255])
    im = Image.fromarray(img.astype(np.uint8)).resize((size, size), Image.NEAREST)
    d = ImageDraw.Draw(im)
    k = size / cam.size
    m = env.last
    Lt, wt, ht = env.part.size
    from sixaxis.rlrand import short_axis_yaw

    tr = _corners(m["po"][:2], short_axis_yaw(m["qo"]) - np.pi / 2, Lt, wt, m["po"][2] + ht / 2)
    d.polygon([tuple(p * k) for p in cam.project(tr)], outline=(0, 230, 255))
    em = env.obs_m
    R = np.array(__import__("pybullet").getMatrixFromQuaternion(em["qo"])).reshape(3, 3)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    Le, we = hook.est.L or Lt, hook.est.w or wt
    es = _corners(em["po"][:2], yaw, Le, we, em["po"][2] + (hook.est.h or ht) / 2)
    d.polygon([tuple(p * k) for p in cam.project(es)], outline=(255, 220, 0))
    f = _font(13)
    d.rectangle([0, 0, size, 20], fill=(0, 0, 0))
    d.text((4, 3), label, fill=(255, 255, 255), font=f)
    return np.asarray(im)


def fig_views(M):
    """同一情境：俯視 live（手臂在 home 遮住物件）、俯視 prelook、斜視 live。"""
    from sixaxis.rlrand import RandPlaceEnv

    rows = M["static"]["overhead_live"]
    # 被遮擋而估測明顯偏移（> 5 mm）的 partial 情境；沒有就取完全看不到的情境
    pick = next((r["seed"] for r in rows if r["found"] and r["partial"] and np.hypot(r["ex"], r["ey"]) > 5),
                next((r["seed"] for r in rows if not r["found"]), rows[0]["seed"]))
    env = RandPlaceEnv(dr=True)
    panels = []
    for name, hide, lab in (("overhead", False, "overhead, robot at home (live)"),
                            ("overhead", True, "overhead, prelook (robot out of view)"),
                            ("oblique", False, "oblique, robot at home (live)")):
        hook = P.PerceptionHook(env, "camera", camera=name, prelook=hide)
        env.reset(seed=pick)
        d = hook.cam.last_view["det"]
        st = "no detection" if d is None else ("PARTIAL" if d.partial else "clean")
        exy = 1e3 * np.linalg.norm(env.obs_m["po"][:2] - env.last["po"][:2])
        panels.append(cam_panel(hook.cam, env, hook, 400, f"{lab}: {st}, |e|={exy:.1f} mm"))
        hook.close()
    scene = env.pbr.render(target=(0.47, 0.0, 0.2), eye=(1.25, -0.85, 0.95), size=(533, 400), supersample=2,
                           fov=45, yaw=-30)
    env.close()
    img = np.concatenate([scene, *panels], axis=1)
    Image.fromarray(img).save(MEDIA / f"{TAG}_camera_views.png", optimize=True)
    return pick


def animate(M, A):
    """RL（DR s2）同一情境：live only（被手臂遮住）vs prelook；左＝場景、右＝相機影像疊估測。"""
    import torch

    torch.set_num_threads(2)
    name = "sac_rand_demo_s2"
    live = {r["seed"]: r for r in M["results"]["cam_live"][name]}
    pre = {r["seed"]: r for r in M["results"]["cam"][name]}
    cand = [s for s in sorted(live) if not live[s]["success"] and live[s]["src0"] in ("prior", "partial")
            and pre[s]["success"]]
    seed = cand[0] if cand else sorted(pre)[0]
    frames, logs = [], {}
    for cond, prelook in (("live only", False), ("prelook", True)):
        env, pol, hook = P.make(name, "camera", prelook=prelook)
        obs, _ = env.reset(seed=seed)
        pol.reset()
        log = {k: [] for k in ("t", "q", "qd", "tau", "exy", "src", "grip")}
        term = trunc = False
        info = {}
        while True:
            m = env.last
            sc = env.pbr.render(target=(0.47, 0.0, 0.2), eye=(1.25, -0.85, 0.95), size=(480, 360), supersample=1,
                                fov=45, yaw=-30)
            exy = 1e3 * np.linalg.norm(env.obs_m["po"][:2] - m["po"][:2])
            cp = cam_panel(hook.cam, env, hook, 360, f"camera ({cond}) est: {hook.est.src}  |e|={exy:.1f} mm")
            fr = Image.fromarray(np.concatenate([sc, cp], axis=1))
            dd = ImageDraw.Draw(fr)
            ok = info.get("success", False)
            dd.rectangle([0, 0, 480, 22], fill=(0, 0, 0))
            dd.text((6, 4), f"{name} | seed {seed} | {cond} | t = {env.k * env.dt_c:4.2f} s"
                    f"{' | SUCCESS' if ok else ''}", fill=(255, 255, 255), font=_font(13))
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
            log["grip"].append(env.grip_cmd)
        for _ in range(10):
            frames.append(frames[-1])
        logs[cond] = (log, bool(info.get("success")))
        env.close()
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((560, 240), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    for i, f in enumerate((frames[5], frames[len(frames) // 2 - 40], frames[-1])):
        Image.fromarray(f).save(MEDIA / f"{TAG}_key{i + 1}.png", optimize=True)
    fig_joint_curves(logs, seed, name)
    return seed, {k: v[1] for k, v in logs.items()}


def fig_joint_curves(logs, seed, name):
    log, ok = logs["prelook"]
    t = np.array(log["t"])
    fig, axs = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for i in range(6):
        axs[0].plot(t, np.degrees(np.array(log["q"])[:, i]), label=f"q{i + 1}")
        axs[1].plot(t, np.degrees(np.array(log["qd"])[:, i]))
        axs[2].plot(t, np.array(log["tau"])[:, i])
    axs[0].set_ylabel("joint angle [deg]")
    axs[0].legend(ncol=6, fontsize=7)
    axs[1].set_ylabel("joint velocity [deg/s]")
    axs[2].set_ylabel("joint torque [Nm]")
    for cond, col in (("prelook", "#1f6fb4"), ("live only", "#c0392b")):
        lg, ok2 = logs[cond]
        axs[3].plot(lg["t"], lg["exy"], color=col, label=f"{cond} ({'success' if ok2 else 'fail'})")
    src = log["src"]
    cols = {"camera": "#d0e8ff", "hand": "#ffe2b0", "released": "#e0f0d0", "partial": "#f8c8c8", "prior": "#f0b0b0"}
    for i in range(len(t)):
        axs[3].axvspan(t[i] - 0.025, t[i] + 0.025, color=cols.get(src[i], "#eeeeee"), lw=0)
    axs[3].set_yscale("symlog", linthresh=1)
    axs[3].set_ylabel("|e_xy| estimate [mm]")
    axs[3].set_xlabel("time [s]  (shading = estimate source in prelook run: blue camera, orange in-hand, "
                      "green released)")
    axs[3].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.suptitle(f"{name}, seed {seed}, RGB-D prelook ({'success' if ok else 'fail'})", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)


def main():
    M, A = load()
    fig_success(A)
    fig_bias(A)
    fig_bins(A)
    fig_errors(M, A)
    if "--plots" in sys.argv:
        return
    pick = fig_views(M)
    if "--views" in sys.argv:
        print(pick)
        return
    seed, ok = animate(M, A)
    out = {"views_seed": pick, "anim_seed": seed, "anim_success": ok}
    (DATA / f"{TAG}_media.json").write_text(json.dumps(out))
    print(out)


if __name__ == "__main__":
    main()
