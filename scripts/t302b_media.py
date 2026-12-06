"""T302b 圖表與動畫（讀 `t302b_report.py --fidelity` 的 JSON、models/ 訓練紀錄、微調試驗 JSON；動畫重新模擬一個情境）。

PYTHONPATH=.:scripts python3 scripts/t302b_media.py           # 圖＋動畫＋關節曲線
PYTHONPATH=.:scripts python3 scripts/t302b_media.py --plots   # 只做統計圖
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
import pybullet as pb  # noqa: E402
import t302_media as M2  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sixaxis import perception as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TAG = "2026-12-06_T302b"
OLD = ["sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2"]
PER = ["sac_percept_s0", "sac_percept_s1", "sac_percept_s2"]
ASYM = ["sac_percept_asym_s0"]
C_OLD, C_PER, C_ASYM = "#1f6fb4", "#2a9d55", "#8e44ad"


def load():
    F = json.loads((DATA / f"{TAG}_fidelity.json").read_text())
    A = json.loads((DATA / f"{TAG}_fidelity_summary.json").read_text())
    FT = json.loads((DATA / f"{TAG}_finetune.json").read_text())
    return F, A, FT


def _attempt1():
    runs = {}
    for line in (DATA / f"{TAG}_attempt1.log").read_text().splitlines():
        if not line.startswith("["):
            continue
        name = line[1:line.index("]")]
        t = int(line.split("t=")[1].split()[0])
        s = float(line.split("succ=")[1].split()[0])
        runs.setdefault(name, []).append((t, s))
    return runs


def fig_finetune(FT):
    """微調試驗：感知環境（綠）vs 原環境（藍）；評估集 5000–5049（左，T205 選模集）／7000–7049（右）。"""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for name, c in _attempt1().items():
        c = np.array(sorted(c), float)
        per = "percept" in name
        ax[0].plot(c[:, 0] / 1e3, 100 * c[:, 1], "-o", ms=3, color=C_PER if per else C_OLD, alpha=0.7,
                   label=("percept env" if per else "original env") + " (no warm-up, lr 3e-4)"
                   if name.endswith("s0") else None)
    lab1 = {"A": "pilot1 original env, warm-up 20k, lr 3e-4", "C": "pilot1 original env, no warm-up, lr 3e-4",
            "D": "pilot1 percept env, warm-up 20k, lr 3e-4"}
    for k, r in FT["pilot1"]["runs"].items():
        if k[0] not in lab1:  # B 與 A 逐位元相同（學習率覆寫當時未生效）
            continue
        c = np.array(r, float)
        per = "percept" in k
        ax[0].plot(c[:, 0] / 1e3, 100 * c[:, 1], "--s", ms=4, color=C_PER if per else C_OLD, label=lab1[k[0]])
    for p, ls in (("pilot2", "-"), ("pilot3", ":")):
        for k, r in FT[p]["runs"].items():
            c = np.array(r["curve"], float)
            per = r["task"] == "perceptplace" and r["env_kwargs"].get("percept", "model") is not None
            lab = f"{'percept' if per else 'original'} env, warm-up 20k, lr {r['learning_rate']:.0e}" + \
                  (", asym critic" if r["asym"] else "") + (f", start s{r['seed']}" if r["seed"] else "")
            ax[1].plot(c[:, 0] / 1e3, 100 * c[:, 1], ls, marker="o", ms=4, lw=1.6,
                       color=C_PER if per else C_OLD, alpha=1.0 if r["learning_rate"] < 2e-4 else 0.45, label=lab)
    ax[0].set_title("fine-tuning T205 DR models, eval tasks 5000–5049 (T205 selection set)", fontsize=9)
    ax[1].set_title("pilots with fresh eval tasks 7000–7049 (solid: symmetric SAC, dotted: asymmetric)", fontsize=9)
    for a in ax:
        a.set_xlabel("fine-tuning env steps [k]")
        a.grid(alpha=0.3)
        a.legend(fontsize=6.5, loc="lower left")
        a.set_ylim(0, 100)
    ax[0].set_ylabel("eval success [%] (50 tasks)")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_finetune.png", dpi=110)
    plt.close(fig)


def fig_curves(A):
    """第一輪：誤差模型環境從頭訓練 vs T205 DR（同配方、同評估集 5000–5049；T205 為其訓練環境評估）。"""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    tr = A["training"]
    for names, col, lab in ((OLD, C_OLD, "T205 DR (GT+noise obs)"), (PER, C_PER, "T302b percept (error-model obs)"),
                            (ASYM, C_ASYM, "T302b percept + asym critic")):
        for k, n in enumerate(names):
            if n not in tr:
                continue
            c = np.array(tr[n]["curve"], float)
            ax[0].plot(c[:, 0] / 1e3, 100 * c[:, 2], "-", color=col, alpha=0.45 + 0.2 * k, lw=1.3,
                       label=lab if k == 0 else None)
            ax[1].plot(c[:, 1] / 60, 100 * c[:, 2], "-", color=col, alpha=0.45 + 0.2 * k, lw=1.3,
                       label=lab if k == 0 else None)
    xmax = max(tr[n]["timesteps"] for n in PER + ASYM if n in tr) / 1e3
    ax[0].axvline(xmax, color="k", ls=":", lw=1)
    ax[0].text(xmax, 95, " end of round 1", fontsize=8)
    ax[0].set_xlabel("env steps [k]")
    ax[1].set_xlabel("training wall time [min] (1 core per run; T205: round 2 resumed at ≈ 35 min)")
    for a in ax:
        a.set_ylabel("eval success [%] (50 tasks 5000–5049, own training env)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
        a.set_ylim(0, 100)
    fig.suptitle("T302b round 1: training from scratch in the estimator error-model environment", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_curves.png", dpi=110)
    plt.close(fig)


def fig_fidelity(A):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for n, col, lab in [(n, C_OLD, "T205 DR s0–s2") for n in OLD] + [("scripted", "#333333", "scripted FSM")]:
        v = A["vs_cam"][n]
        ax[0].scatter(100 * v["cam"], 100 * v["model0"], color=col, s=50, label=lab if n in ("sac_rand_demo_s0",
                                                                                             "scripted") else None)
        ax[0].annotate(n.replace("sac_rand_demo_", "DR "), (100 * v["cam"], 100 * v["model0"]), fontsize=7,
                       xytext=(4, -10), textcoords="offset points")
    ax[0].plot([50, 101], [50, 101], "k--", lw=1)
    ax[0].set_xlabel("success, rendered RGB-D camera (T302a cam) [%]")
    ax[0].set_ylabel("success, error model (no render, model0) [%]")
    g = A["old_group"]
    ax[0].set_title(f"policy outcome: DR cam {100 * g['cam']['mean']:.1f} vs model0 {100 * g['model0']['mean']:.1f} %"
                    f" (pooled McNemar p = {g['mcnemar_cam_vs_model0']['p']:.2f})", fontsize=9)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    names = [n for n in A["occlusion"] if n != "all"]
    for i, n in enumerate(names + ["all"]):
        o = A["occlusion"][n]
        ax[1].bar(i - 0.2, 100 * o["agree"], 0.4, color="#2a9d55", label="agreement" if i == 0 else None)
        ax[1].bar(i + 0.2, 100 * o["real_frac"], 0.4, color="#cccccc",
                  label="frames occluded (rendered)" if i == 0 else None)
        ax[1].text(i - 0.2, 100 * o["agree"] + 1, f"{100 * o['agree']:.1f}", ha="center", fontsize=7)
        ax[1].text(i, 3, f"FN {o['occ_fn']}\nFP {o['occ_fp']}\nn={o['occ_frames']}", ha="center", fontsize=6.5)
    ax[1].set_xticks(range(len(names) + 1))
    ax[1].set_xticklabels([n.replace("sac_rand_demo_", "DR ") for n in names] + ["all"], fontsize=8)
    ax[1].set_ylim(0, 110)
    ax[1].set_ylabel("[%] of camera frames (not prelook, not holding)")
    ax[1].set_title("ray-test occlusion vs rendered detector partial/none", fontsize=9)
    ax[1].legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_fidelity.png", dpi=110)
    plt.close(fig)


def grid_panel(hook, mc, env, size=300, label=""):
    """渲染相機影像（T302a cam_panel：前景藍、機器人紅、估測黃、真值青）＋射線網格點（被機器人擋＝紅、通＝綠）。"""
    img = Image.fromarray(M2.cam_panel(hook.cam, env, hook, size, label))
    d = ImageDraw.Draw(img)
    po, qo = pb.getBasePositionAndOrientation(env.obj, physicsClientId=env.cid)
    R = np.array(pb.getMatrixFromQuaternion(qo)).reshape(3, 3)
    pts = P.occlusion_grid(po, R, env.part.size)
    hits = pb.rayTestBatch([mc.eye.tolist()] * len(pts), pts.tolist(), physicsClientId=env.cid)
    uv = hook.cam.project(pts) * size / hook.cam.size
    for (u, v), h in zip(uv, hits, strict=True):
        col = (255, 40, 40) if h[0] == env.body else (40, 230, 90)
        d.ellipse([u - 1.5, v - 1.5, u + 1.5, v + 1.5], fill=col)
    return np.asarray(img)


def animate(F, A):
    """T205 DR s2 在渲染相機（cam、預拍）條件下的一個情境：左＝場景、中＝俯視、右＝相機影像＋射線遮擋網格。"""
    import torch

    torch.set_num_threads(2)
    name, seed = "sac_rand_demo_s2", P_SEED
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
        cp = grid_panel(hook, mc, env, 300, f"rendered:{'OCCL' if real else 'clear'} model:{'OCCL' if occ else 'clear'}"
                        f" |e|={exy:.1f}")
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
    for _ in range(10):
        frames.append(frames[-1])
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=20, macro_block_size=None, quality=6)
    gif = [Image.fromarray(x).resize((500, 150), Image.LANCZOS) for x in frames[::3]]
    pal = [g.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(MEDIA / f"{TAG}.gif", save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    n = len(frames)
    for i, f in enumerate((frames[8], frames[n // 3], frames[n - 12])):
        Image.fromarray(f).save(MEDIA / f"{TAG}_key{i + 1}.png", optimize=True)
    fig_joint_curves(log, name, seed, ok)
    return {"anim_seed": seed, "anim_model": name, "anim_success": ok, "frames": n}


P_SEED = 1003


def fig_joint_curves(log, name, seed, ok):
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
    axs[3].plot(t, log["exy"], color="k", label="|e_xy| of estimate")
    r, mm = np.array(log["real"]), np.array(log["model"])
    for i in range(len(t)):
        col = "#f8c8c8" if (r[i] and mm[i]) else ("#d0e8ff" if not (r[i] or mm[i]) else "#ffd27f")
        axs[3].axvspan(t[i] - 0.025, t[i] + 0.025, color=col, lw=0)
    axs[3].set_yscale("symlog", linthresh=1)
    axs[3].set_ylabel("|e_xy| [mm]")
    axs[3].set_xlabel("time [s]  (shading: red = rendered & model both occluded, blue = both clear, "
                      "orange = disagree)")
    axs[3].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.suptitle(f"{name}, seed {seed}, RGB-D prelook ({'success' if ok else 'fail'}); "
                 f"occlusion agreement {np.mean(r == mm) * 100:.1f} % of steps", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_joint_curves.png", dpi=110)
    plt.close(fig)


def main():
    F, A, FT = load()
    fig_finetune(FT)
    fig_curves(A)
    fig_fidelity(A)
    if "--plots" in sys.argv:
        return
    out = animate(F, A)
    (DATA / f"{TAG}_media.json").write_text(json.dumps(out))
    print(out)


if __name__ == "__main__":
    main()
